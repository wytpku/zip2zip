"""Time two complete, already available requests through one batched generation."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from contextlib import ExitStack
import json
import os
import subprocess
from time import perf_counter

import torch
from transformers import AutoTokenizer, StoppingCriteria

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.batch_prefill import digest
from tokenization.phi_incremental import PhiIncremental
from tokenization.run_model_eval import (DEFAULT_MODEL_DIR, diagnostic_cases, load_model, render,
                            score_answer, set_arm, synchronize, tiny_model)
from runtime.request_state_probes import _reset_checks


ARMS = ("original", "trim_only", "combined", "combined_hf_fast")


class ObserveRows(StoppingCriteria):
    def __init__(self, manager, budget, eos, pad, batch):
        self.manager, self.budget, self.eos, self.pad = manager, budget, eos, pad
        self.units = [[] for _ in range(batch)]
        self.expanded = [[] for _ in range(batch)]
        self.active_updates = [[] for _ in range(batch)]
        self.reason = [None] * batch
        self.finish = [None] * batch
        self.shapes = []
        self.first = None

    def __call__(self, ids, scores, **kwargs):
        new = ids[:, -1].tolist()
        stopping_now = []
        self.shapes.append(list(self.manager.updates.shape))
        for i, unit in enumerate(new):
            if self.reason[i] is not None:
                if unit != self.pad:
                    raise ValueError(f"Unexpected ID {unit} after row {i} stopped")
                continue
            span = self.manager.internal_codebook_manager.get_subtokens(unit, i)
            if not span:
                raise ValueError(f"No expansion for row {i}, unit {unit}")
            self.units[i].append(unit)
            self.active_updates[i].append(len(self.manager.updates_indices[i]))
            self.expanded[i].extend(span)
            if unit in self.eos:
                self.reason[i] = "eos"
            elif len(self.expanded[i]) >= self.budget:
                self.reason[i] = "expanded_budget"
            if self.reason[i] is not None:
                stopping_now.append(i)
        if self.first is None or stopping_now:
            synchronize(ids.device)
            ready = perf_counter()
            if self.first is None:
                self.first = ready
            for i in stopping_now:
                self.finish[i] = ready
        return torch.tensor([r is not None for r in self.reason], device=ids.device, dtype=torch.bool)


def swap_pages():
    if not Path("/usr/bin/vm_stat").exists():
        return {}
    stat = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True)
    counts = {}
    for line in stat.stdout.splitlines():
        key, sep, value = line.partition(":")
        if sep and key in ("Swapins", "Swapouts", "Pageouts"):
            counts[key] = int(value.strip().removesuffix("."))
    return counts


@torch.inference_mode()
def run_batch(model, codec, tok, cases, frontend, budget, inspect):
    manager = model.codebook_manager
    device = model.base_model.get_input_embeddings().weight.device
    pad = manager.pad_token_id
    eos = model.base_model.generation_config.eos_token_id
    meter = ObserveRows(manager, budget, set(eos if isinstance(eos, list) else [eos]), pad, len(cases))
    observed_shapes = {"input": [], "output": []}
    with ExitStack() as hooks:
        if inspect:
            for name, module in (("input", model.input_encoder), ("output", model.output_encoder)):
                def capture(_module, args, side=name):
                    observed_shapes[side].append(list(args[0].shape))
                hooks.callback(module.register_forward_pre_hook(capture).remove)
        synchronize(device)
        start = perf_counter()
        texts = [render(tok, c["prompt"]) for c in cases]
        rendered = perf_counter()
        source = frontend(texts)
        encoded = perf_counter()
        rows, masks, books = codec.batch_encode(source, padding="longest", truncation=False)
        compressed = perf_counter()
        out = model.generate(input_ids=torch.tensor(rows, device=device), attention_mask=torch.tensor(masks, device=device),
                             max_new_tokens=budget, do_sample=False, num_beams=1, use_cache=True,
                             pad_token_id=pad, stopping_criteria=[meter])
        decoded = tok.batch_decode([r[:budget] for r in meter.expanded], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        synchronize(device)
        end = perf_counter()

    if not all(_reset_checks(manager).values()):
        raise ValueError("The batch retained request-local state after generate")
    full = out.tolist()
    valid = list(map(sum, masks))
    pad_counts = [len(rows[i]) - n for i, n in enumerate(valid)]
    steps = len(meter.shapes)
    records = []
    for i, case in enumerate(cases):
        left = pad_counts[i]
        if masks[i] != [0] * left + [1] * valid[i] or rows[i][:left] != [pad] * left:
            raise ValueError(f"Invalid left padding in row {i}")
        if meter.reason[i] is None or meter.active_updates[i][0] != len(books[i].to_dict()):
            raise ValueError(f"Invalid stop or prefill update count in row {i}")
        if full[i] != rows[i] + meter.units[i] + [pad] * (steps - len(meter.units[i])):
            raise ValueError(f"Output prefix or padding mismatch in row {i}")
        replay = codec.batch_decode([rows[i][left:] + meter.units[i]])[0][0]
        if replay != source[i] + meter.expanded[i]:
            raise ValueError(f"Per-row online expansion differs from replay in row {i}")
        records.append(dict(case=case["id"], source_sha256=digest(source[i]), input_base=len(source[i]),
                            valid_units=valid[i], left_pad=left, book_sha256=digest(books[i].to_dict()),
                            stop=meter.reason[i], output_units=meter.units[i], expanded_output_ids=meter.expanded[i],
                            active_updates_by_forward=meter.active_updates[i], text=decoded[i],
                            correct=score_answer(decoded[i], case["answer"], case["metric"])))
    return dict(rows=records, padded_shape=[len(cases), len(rows[0])], padded_ids_sha256=digest(rows),
                mask_sha256=digest(masks), update_shapes=meter.shapes,
                audited_encoder_input_shapes=observed_shapes if inspect else None,
                template_ms=(rendered-start)*1000, base_tokenizer_ms=(encoded-rendered)*1000,
                prompt_codec_ms=(compressed-encoded)*1000, batch_first_ready_ms=(meter.first-start)*1000,
                row_finish_ms=[(t-start)*1000 for t in meter.finish], batch_e2e_ms=(end-start)*1000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--properized", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--length", default=512, type=int)
    p.add_argument("--budget", default=32, type=int)
    p.add_argument("--warmup", default=1, type=int)
    p.add_argument("--repeats", default=4, type=int)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    require_model(p, args.model_dir)
    require_file(p, args.library, "Build the native library and pass --library.")
    require_file(p, args.properized, "Generate a properized tokenizer and pass --properized.")
    if min(args.length, args.budget, args.repeats) < 1 or args.warmup < 0 or args.output.exists():
        p.error("Need positive length/budget/repeats, nonnegative warmup and a new output.")
    path = args.model_dir.resolve()
    tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    cfg = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    inc = PhiIncremental(path / "tokenizer.json", args.library.resolve(), args.properized)
    fixtures = {c["id"]: c for c in diagnostic_cases(tok, [args.length])}
    cases = [fixtures[f"{domain}-{args.length}"] for domain in ("en-repeat", "code-number")]
    def hf(texts):
        return tok(texts, add_special_tokens=False, padding=False, truncation=False,
                   return_attention_mask=False)["input_ids"]
    fronts = {"original": hf, "trim_only": hf, "combined": lambda ss: [inc.encode_native(s) for s in ss],
              "combined_hf_fast": inc.encode_batch_fast}

    def record(kind, **fields):
        print(json.dumps(dict(kind=kind, **fields), ensure_ascii=False, allow_nan=False), file=file, flush=True)

    with args.output.open("x", encoding="utf-8") as file:
        record("loading", device=args.device, tiny=args.tiny)
        model, env = ((tiny_model(path), {"device":"cpu", "model":"random tiny Phi3"}) if args.tiny
                      else load_model(path, device=args.device, dtype=args.dtype))
        record("config", environment=env, batch=2, arms=ARMS, budget=args.budget, length=args.length,
               cases=[c["id"] for c in cases], repeats=args.repeats, warmups=args.warmup,
               mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
               tokenizer_parallelism=os.getenv("TOKENIZERS_PARALLELISM"), rayon_threads=os.getenv("RAYON_NUM_THREADS"))
        reference = None
        for rep in range(-args.warmup, args.repeats):
            order = ARMS if rep < 0 else ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
            for arm in order:
                record("begin", repeat=rep, arm=arm)
                before = swap_pages()
                codec = set_arm(model, cfg, "native" if arm == "original" else "trim")
                row = run_batch(model, codec, tok, cases, fronts[arm], args.budget, inspect=rep < 0)
                after = swap_pages()
                fields = {k: row[k] for k in ("rows", "padded_shape", "padded_ids_sha256", "mask_sha256")}
                if reference is None:
                    reference = fields
                record("warmup" if rep < 0 else "measurement", repeat=rep, arm=arm, order=order,
                       swap_pages_delta={k: after[k]-v for k,v in before.items() if k in after}, **row)
                if fields != reference:
                    mismatches = [k for k in fields if fields[k] != reference[k]]
                    record("divergence", repeat=rep, arm=arm, keys=mismatches)
                    raise ValueError(f"Batch divergence in {arm}: {mismatches}")
                expected_width = (cfg["max_codebook_size"] if arm == "original" else
                                  max(r["active_updates_by_forward"][0] for r in row["rows"]))
                expected_shape = [len(cases), expected_width, cfg["max_subtokens"]]
                if row["update_shapes"][0] != expected_shape:
                    raise ValueError(f"Unexpected first update shape in {arm}: {row['update_shapes'][0]}")
                if rep < 0:
                    shapes = row["audited_encoder_input_shapes"]
                    if shapes["input"] != shapes["output"] or shapes["input"][:1] != [expected_shape]:
                        raise ValueError(f"Unexpected instrumented encoder inputs in {arm}: {shapes}")
            record("pair_verified", repeat=rep)
        record("complete")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
