"""Paired B=4 latency from four available messages to four expanded first units."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import AutoTokenizer, StoppingCriteria

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.run_model_eval import DEFAULT_MODEL_DIR, diagnostic_cases, load_model, render, set_arm, synchronize, tiny_model
from runtime.request_state_probes import _cpu_float, _reset_checks


INSPECT_ROW = 3  # code-number, fourth input in diagnostic_cases
INSPECT_BASE_ID = 518


class FirstUnits(StoppingCriteria):
    def __init__(self, manager):
        self.manager = manager

    def __call__(self, ids, scores, **kwargs):
        self.units = ids[:, -1].tolist()
        self.spans = [self.manager.internal_codebook_manager.get_subtokens(u, b) for b, u in enumerate(self.units)]
        synchronize(ids.device)
        self.ready = perf_counter()
        return True


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def release_mps_cache():
    def allocated_bytes():
        return {"driver": torch.mps.driver_allocated_memory(),
                "current": torch.mps.current_allocated_memory()}

    started = perf_counter()
    torch.mps.synchronize()
    before = allocated_bytes()
    torch.mps.empty_cache()
    torch.mps.synchronize()
    elapsed_ms = (perf_counter() - started) * 1000
    return dict(release_ms=elapsed_ms, before_bytes=before, after_bytes=allocated_bytes())


def first_logit_difference(reference, observed, atol, rtol):
    good = ((reference.isfinite() & observed.isfinite() & torch.isclose(
        observed, reference, atol=atol, rtol=rtol)) | (reference.isneginf() & observed.isneginf()))
    if good.all():
        return None
    row, token = (~good).nonzero()[0].tolist()
    return dict(row=row, token=token, reference=str(reference[row, token].item()),
                observed=str(observed[row, token].item()))


def save_verify_logits(path, logits):
    """Publish complete CPU audit logits under a new name before comparing arms."""
    import numpy as np

    if logits.device.type != "cpu" or logits.dtype != torch.float32 or logits.ndim != 2 or logits.shape[0] != 4:
        raise ValueError(f"Expected four CPU float32 logit rows, got {logits.device}/{logits.dtype}/{logits.shape}")
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / "logits.npy"
        np.save(staged, logits.numpy(), allow_pickle=False)
        digest_hex = hashlib.sha256(staged.read_bytes()).hexdigest()
        os.link(staged, path)  # Atomic publication of a closed file; refuse an existing destination.
    return dict(logits_path=path.name, logits_sha256=digest_hex, logits_shape=list(logits.shape),
                logits_dtype="float32", raw_head_argmax=logits.argmax(-1).tolist())


@torch.inference_mode()
def run_batch(model, codec, tokenizer, cases, method, audit=False, event=None, inspect_vectors=None):
    manager = model.codebook_manager
    first = FirstUnits(manager)
    device = model.base_model.get_input_embeddings().weight.device
    obs = {"encoder_shapes": {"input": [], "output": []}}

    def before_forward(_module, _args, kwargs):
        obs["positions"] = kwargs["position_ids"].tolist()
        obs["mask"] = kwargs["attention_mask"].tolist()
        obs["backbone_ids"] = kwargs["input_ids"].tolist()
        obs["internal_books"] = [b.to_dict() for b in manager.internal_codebook_manager.get_codebooks()]
        obs["updates"] = [len(row) for row in manager.updates_indices]
        obs["update_slots"] = [list(row) for row in manager.updates_indices]
        if inspect_vectors is not None:
            # Read the active definition rows on CPU after generate, from this exact forward.
            obs["update_tensor"] = manager.updates
        if event:
            event("backbone_entry", updates_per_row=obs["updates"], max_updates=max(obs["updates"]),
                  update_tensor_shape=list(manager.updates.shape), observed_positions=obs["positions"],
                  observed_ids_sha256=digest(obs["backbone_ids"]), observed_mask_sha256=digest(obs["mask"]))

    def observe_encoder(side):
        def hook(_module, args):
            shape = list(args[0].shape)
            obs["encoder_shapes"][side].append(shape)
            if event:
                event("encoder_entry", side=side, shape=shape, rows=shape[0] * shape[1])
        return hook

    def after_head(head, args, logits):
        obs["logits"] = _cpu_float(logits[:, -1, :])
        if inspect_vectors is not None:
            obs["head_dtype"] = str(logits.dtype)
            slots = obs["update_slots"][INSPECT_ROW]
            idx = torch.tensor(slots, device=head.weight.device, dtype=torch.long)
            inspect_vectors["slots"] = idx.cpu()
            for name, cache in (("input_vectors", manager.hyper_embedding_weight_cache),
                                ("output_vectors", manager.hyper_linear_weight_cache)):
                inspect_vectors[name] = _cpu_float(cache[INSPECT_ROW].index_select(0, idx.to(cache.device)))
            inspect_vectors["last_hidden"] = _cpu_float(args[0][:, -1, :])
            inspect_vectors["base_weight"] = _cpu_float(head.weight[INSPECT_BASE_ID])
            if head.bias is not None:
                inspect_vectors["base_bias"] = _cpu_float(head.bias[INSPECT_BASE_ID])

    with ExitStack() as hooks:
        if audit:
            hooks.callback(model.base_model.register_forward_pre_hook(before_forward, with_kwargs=True).remove)
            hooks.callback(model.base_model.get_output_embeddings().register_forward_hook(after_head).remove)
            for side, encoder in (("input", model.input_encoder), ("output", model.output_encoder)):
                hooks.callback(encoder.register_forward_pre_hook(observe_encoder(side)).remove)
        synchronize(device)
        start = perf_counter()
        raw = [render(tokenizer, c["prompt"]) for c in cases]
        rendered = perf_counter()
        if method == "hf":
            source = tokenizer(raw, add_special_tokens=False, padding=False, truncation=False,
                               return_attention_mask=False)["input_ids"]
        else:
            source = [enc.ids for enc in tokenizer.backend_tokenizer.encode_batch_fast(raw, add_special_tokens=False)]
        encoded = perf_counter()
        rows, masks, books = codec.batch_encode(source, padding="longest", truncation=False)
        compressed = perf_counter()
        if audit and event:
            event("prepared", rendered_sha256=digest(raw), base_ids=source, mixed_ids=rows,
                  attention_mask=masks, source_lengths=list(map(len, source)), padded_width=len(rows[0]))
        output = model.generate(input_ids=torch.tensor(rows, device=device),
                                attention_mask=torch.tensor(masks, device=device),
                                stopping_criteria=[first], do_sample=False, num_beams=1,
                                max_new_tokens=1, use_cache=True)
    if not all(_reset_checks(manager).values()):
        raise ValueError("A completed batch retained request-local dictionary or vector state")
    if output.tolist() != [row + [unit] for row, unit in zip(rows, first.units)]:
        raise ValueError("Output prefix or first generated compressed unit mismatch")
    valid_lengths = list(map(sum, masks))
    width = len(rows[0])
    pad = manager.pad_token_id
    for i, (src, ids, mask, book) in enumerate(zip(source, rows, masks, books)):
        n = valid_lengths[i]
        left = width - n
        if pad in src or mask != [0] * left + [1] * n or ids[:left] != [pad] * left:
            raise ValueError(f"Expected unpadded source and left-padded mixed IDs in row {i}")
        decoded = codec.batch_decode([ids[left:] + [first.units[i]]])[0][0]
        if not first.spans[i] or decoded != src + first.spans[i]:
            raise ValueError(f"Expanded output disagrees with codec replay in row {i}")
        if audit:
            defs = book.to_dict()
            expected = [0] * left
            pos = -1
            for unit in ids[left:]:
                pos += len(defs.get(unit, [unit]))
                expected.append(pos)
            reference_slots = [code - manager.initial_vocab_size for code in sorted(defs)]
            dynamic = obs["logits"][i, manager.initial_vocab_size:]
            finite_slots = dynamic.isfinite().nonzero().flatten().tolist()
            checks = {"positions": obs["positions"][i] == expected and pos == len(src) - 1,
                      "mask": obs["mask"][i] == mask, "backbone_ids": obs["backbone_ids"][i] == ids,
                      "definitions": obs["internal_books"][i] == defs, "updates": obs["updates"][i] == len(defs),
                      "slots": obs["update_slots"][i] == reference_slots,
                      "visible_dynamic_slots": finite_slots == reference_slots}
            if not all(checks.values()):
                if event:
                    event("row_mismatch", row=i, case=cases[i]["id"], checks=checks,
                          observed_slots=obs["update_slots"][i], visible_slots=finite_slots,
                          expected_slots=reference_slots, expected_positions=expected)
                raise ValueError(f"Row {i}: failed {[k for k, ok in checks.items() if not ok]}")
    facts = dict(base_sha256=digest(source), padded_ids_sha256=digest(rows), mask_sha256=digest(masks),
                 first_units=first.units, first_expansions=first.spans)
    times = dict(base_tokenizer_ms=(encoded-rendered)*1000, prompt_codec_ms=(compressed-encoded)*1000,
                 batch_first_ready_ms=(first.ready-start)*1000)
    result = dict(input_base=list(map(len, source)), valid_units=valid_lengths, padded_width=width,
                  padding=[width-n for n in valid_lengths], **facts, **times)
    if audit:
        shapes = obs["encoder_shapes"]
        max_updates = max(obs["updates"])
        if shapes["input"] != shapes["output"] or len(shapes["input"]) != int(max_updates > 0):
            raise ValueError(f"Unexpected encoder calls: U={obs['updates']}, shapes={shapes}")
        result["audit"] = dict(updates_per_row=obs["updates"], max_updates=max_updates,
                               encoder_input_shapes=shapes,
                               encoder_rows_per_side={s: sum(x[0]*x[1] for x in calls)
                                                      for s, calls in shapes.items()},
                               position_sha256=digest(obs["positions"]),
                               update_slots_sha256=digest(obs["update_slots"]),
                               dictionary_sha256=digest(obs["internal_books"]))
    if inspect_vectors is not None:
        result["raw_head_dtype"] = obs["head_dtype"]
        result["inspection_rows"] = []
        for i, case in enumerate(cases):
            slots = obs["update_slots"][i]
            active = obs["update_tensor"][i, :len(slots)].detach().cpu().tolist()
            result["inspection_rows"].append(dict(
                case=case["id"], row=i, raw_text_sha256=hashlib.sha256(raw[i].encode()).hexdigest(),
                base_ids_sha256=digest(source[i]), padded_mixed_ids_sha256=digest(rows[i]),
                mixed_ids_sha256=digest(rows[i][width-valid_lengths[i]:]),
                mask_sha256=digest(masks[i]), positions=obs["positions"][i],
                dictionary=obs["internal_books"][i], update_slots=slots, valid_update_rows=active,
                initial_vocab_size=manager.initial_vocab_size, pad_token_id=pad,
                first_unit=first.units[i], first_expansion=first.spans[i],
                raw_head_argmax=obs["logits"][i].argmax().item()))
    return result, facts, obs.get("logits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--codec-arms", choices=("native", "trim"), nargs="+", default=["native", "trim"])
    parser.add_argument("--methods", choices=("hf", "backend_fast"), nargs="+")
    parser.add_argument("--skip-native-fast", action="store_true",
                        help="omit the native codec with the backend_fast tokenizer")
    parser.add_argument("--release-mps-cache", action="store_true",
                        help="synchronize and release the MPS allocator cache before every request, outside its timer")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cuda:0", help="weight device, e.g. mps or cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--tiny-check", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-first-step", action="store_true",
                      help="run one audited B=4 forward and export all four raw last-position logits")
    mode.add_argument("--verify-only", action="store_true",
                      help="save CPU logits for each ordinary B=4 verification and exit; HF tokenizer by default")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL file")
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    if args.methods is None:
        args.methods = ["hf"] if args.verify_only else ["hf", "backend_fast"]
    audit_only = args.inspect_first_step or args.verify_only
    if (min(args.lengths) <= 0 or args.repeats < (0 if audit_only else 1) or args.warmup < 0
            or len(args.codec_arms) != len(set(args.codec_arms))):
        parser.error("Use distinct codec arms, positive lengths and repeats, and nonnegative warmup.")
    if args.inspect_first_step:
        if len(args.lengths) != 1 or len(args.codec_arms) != 1 or len(args.methods) != 1:
            parser.error("--inspect-first-step requires exactly one length, one codec arm and one tokenizer method.")
        logits_path = args.output.with_suffix(".logits.npy")
        vectors_path = args.output.with_suffix(".vectors.npz")
        for sidecar in (logits_path, vectors_path):
            if sidecar.exists() or sidecar == args.output:
                parser.error(f"Expected a new, distinct sidecar at {sidecar}")
    if len(args.methods) != len(set(args.methods)):
        parser.error("Each tokenizer method must occur only once.")
    if args.release_mps_cache and (args.tiny_check or torch.device(args.device).type != "mps"):
        parser.error("--release-mps-cache requires an MPS model.")
    arms = list(product(args.codec_arms, args.methods))
    if args.skip_native_fast:
        arms = [pair for pair in arms if pair != ("native", "backend_fast")]
    if not arms:
        parser.error("No codec/tokenizer combination remains after --skip-native-fast.")
    if args.verify_only:
        if len(args.lengths) != len(set(args.lengths)):
            parser.error("--verify-only requires distinct lengths for its per-arm sidecar names.")
        verify_paths = {(size, arm, method): args.output.with_suffix(f".{arm}.{method}.{size}.logits.npy")
                        for size in args.lengths for arm, method in arms}
        for sidecar in verify_paths.values():
            if sidecar.exists() or sidecar == args.output:
                parser.error(f"Expected a new, distinct logits sidecar at {sidecar}")
    path = args.model_dir.resolve()
    cfg = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    tokenizer.backend_tokenizer.no_truncation()
    tokenizer.backend_tokenizer.no_padding()
    with args.output.open("x", encoding="utf-8") as file:
        def record(kind, **fields):
            print(json.dumps(dict(kind=kind, **fields), ensure_ascii=False), file=file, flush=True)
        if args.tiny_check:
            model, env = tiny_model(path), dict(weights="random tiny Phi3", device="cpu")
        else:
            record("loading", device=args.device, dtype=args.dtype, lengths=args.lengths)
            model, env = load_model(path, device=args.device, dtype=args.dtype)
        record("config", environment=env, arms=arms, warmup=0 if audit_only else args.warmup,
               repeats=0 if audit_only else args.repeats, batch=4, **({"verify_only": True} if args.verify_only else {}),
               lengths=args.lengths, torch_version=torch.__version__, methods=args.methods,
               skip_native_fast=args.skip_native_fast, release_mps_cache=args.release_mps_cache,
               tokenizer_parallelism=os.getenv("TOKENIZERS_PARALLELISM"), rayon_threads=os.getenv("RAYON_NUM_THREADS"))

        def observed(arm, method, batch_cases, stage, audit=False, repeat=None, inspect_vectors=None):
            context = dict(size=size, arm=arm, method=method, stage=stage, repeat=repeat,
                           case_ids=[case["id"] for case in batch_cases])
            record("begin", utc=datetime.now(timezone.utc).isoformat(), **context)
            def event(name, **fields):
                if torch.device(env["device"]).type == "mps":
                    fields["mps_memory_bytes"] = {
                        "tensor": torch.mps.current_allocated_memory(),
                        "driver": torch.mps.driver_allocated_memory(),
                        "recommended": torch.mps.recommended_max_memory(),
                    }
                record("audit", event=name, **context, **fields)
            try:
                if args.release_mps_cache:
                    record("cache_release", utc=datetime.now(timezone.utc).isoformat(), **context, **release_mps_cache())
                return run_batch(model, set_arm(model, cfg, arm), tokenizer, batch_cases, method,
                                 audit=audit, event=event if audit else None, inspect_vectors=inspect_vectors)
            except Exception as exc:
                memory = {}
                if torch.device(env["device"]).type == "mps":
                    for name in ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory"):
                        reader = getattr(torch.mps, name, None)
                        if reader:
                            try:
                                memory[name] = reader()
                            except RuntimeError:
                                pass
                record("failure", **context, error_type=type(exc).__name__, message=str(exc), mps_bytes=memory)
                raise

        for size in args.lengths:
            cases = diagnostic_cases(tokenizer, [size])
            if len(cases) != 4:
                raise ValueError("Expected exactly four input domains")
            if args.inspect_first_step:
                import numpy as np

                arm, method = arms[0]
                if cases[INSPECT_ROW]["id"] != f"code-number-{size}":
                    raise ValueError("Expected code-number as the fourth input")
                vectors = {}
                row, _, logits = observed(arm, method, cases, "inspect_first_step", audit=True,
                                          inspect_vectors=vectors)
                if logits.ndim != 2 or logits.shape[0] != 4 or logits.dtype != torch.float32:
                    raise ValueError(f"Expected four raw float32 logit rows, got {logits.shape}/{logits.dtype}")
                with logits_path.open("xb") as sidecar:
                    np.save(sidecar, logits.numpy(), allow_pickle=False)
                with vectors_path.open("xb") as sidecar:
                    np.savez(sidecar, **{name: value.numpy() for name, value in vectors.items()})
                source_files = [Path(__file__), Path(__file__).with_name("run_model_eval.py")]
                record("first_step_inspection", size=size, arm=arm, method=method, **row,
                       logits_path=logits_path.name, logits_shape=list(logits.shape), logits_dtype="float32",
                       logits_sha256=hashlib.sha256(logits_path.read_bytes()).hexdigest(),
                       logits_source="base_model.get_output_embeddings() forward hook, output[:, -1, :]",
                       vectors_path=vectors_path.name, vectors_sha256=hashlib.sha256(vectors_path.read_bytes()).hexdigest(),
                       vectors_row=INSPECT_ROW, vectors_case=cases[INSPECT_ROW]["id"], vectors_base_id=INSPECT_BASE_ID,
                       vectors_slots=vectors["slots"].tolist(),
                       vectors_arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                                       for name, value in vectors.items()},
                       code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                       argv=sys.argv, compression=cfg, numpy_version=np.__version__,
                       pytorch_enable_mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
                       pytorch_mps_fast_math=os.getenv("PYTORCH_MPS_FAST_MATH"))
                print(args.output.resolve())
                return
            reference = ref_logits = None
            measurements = {}
            batch_reference_audit = None
            for arm, method in arms:
                row, facts, logits = observed(arm, method, cases, "verify", audit=True)
                if args.verify_only:
                    saved = save_verify_logits(verify_paths[size, arm, method], logits)
                    record("verify_logits", size=size, arm=arm, method=method, case_ids=[c["id"] for c in cases],
                           first_units=facts["first_units"], first_expansions=facts["first_expansions"], **saved)
                if reference is None:
                    reference, ref_logits = facts, logits
                    batch_reference_audit = row["audit"]
                    reference_padded_width = row["padded_width"]
                mask = torch.isfinite(ref_logits)
                masks_ok = torch.equal(mask, logits.isfinite()) and (mask | ref_logits.isneginf()).all() and (mask | logits.isneginf()).all()
                atol, rtol = (1e-5, 1e-5) if args.tiny_check else (.125, .01)
                close = masks_ok and torch.allclose(logits[mask], ref_logits[mask], atol=atol, rtol=rtol)
                equal_argmax = torch.equal(logits.argmax(-1), ref_logits.argmax(-1))
                fields = [k for k in facts if facts[k] != reference[k]]
                fields += [k for k in ("updates_per_row", "position_sha256", "update_slots_sha256", "dictionary_sha256")
                           if row["audit"][k] != batch_reference_audit[k]]
                if fields or not close or not equal_argmax:
                    record("failure", stage="verify", arm=arm, method=method, size=size, mismatched_fields=fields,
                           reference=reference, observed=facts, same_candidate_mask=bool(masks_ok),
                           first_logit_difference=first_logit_difference(ref_logits, logits, atol, rtol),
                           reference_argmax=ref_logits.argmax(-1).tolist(), observed_argmax=logits.argmax(-1).tolist(),
                           audit=row["audit"])
                    raise ValueError(f"B=4 equivalence failed for {size}/{arm}/{method}")
                record("verified", arm=arm, method=method, size=size, input_base=row["input_base"],
                       padding=row["padding"], valid_units=row["valid_units"], **facts, **row["audit"],
                       instrumented_first_ready_ms=row["batch_first_ready_ms"],
                       atol=atol, rtol=rtol, max_abs=(logits[mask] - ref_logits[mask]).abs().max().item(),
                       case_ids=[c["id"] for c in cases])
            if args.verify_only:
                continue
            # Batch-shape roundoff is separate from same-B=4 front-end equivalence.
            for i, case in enumerate(cases):
                row, _, logits = observed(*arms[0], [case], "solo", audit=True)
                mask = ref_logits[i].isfinite()
                masks_equal = torch.equal(mask, logits[0].isfinite())
                record("solo_check", size=size, case=case["id"], same_logit_mask=masks_equal,
                       same_first_expansion=row["first_expansions"][0] == reference["first_expansions"][i],
                       same_first_unit=row["first_units"][0] == reference["first_units"][i],
                       max_abs_batch_vs_solo=(logits[0, mask]-ref_logits[i, mask]).abs().max().item() if masks_equal else None,
                       solo_units=row["padded_width"], batch_padded_width=reference_padded_width,
                       solo_audit=row["audit"], batch_encoder_shapes=batch_reference_audit["encoder_input_shapes"])
            for turn in range(args.warmup + args.repeats):
                shift = turn % len(arms)
                for arm, method in arms[shift:] + arms[:shift]:
                    row, facts, _ = observed(arm, method, cases, "warmup" if turn < args.warmup else "measurement",
                                             repeat=turn-args.warmup)
                    if facts != reference:
                        record("failure", stage="timed_equivalence", arm=arm, method=method, size=size, turn=turn,
                               reference=reference, observed=facts)
                        raise ValueError(f"B=4 output changed at repeat {turn}/{size}/{arm}/{method}")
                    if turn >= args.warmup:
                        record("measurement", arm=arm, method=method, size=size, repeat=turn-args.warmup, **row)
                        measurements.setdefault((arm, method), []).append(row)
            for arm in args.codec_arms:
                if (arm, "hf") not in measurements or (arm, "backend_fast") not in measurements:
                    continue
                hf, fast = (measurements[arm, m] for m in ("hf", "backend_fast"))
                gains = [100*(1-f["batch_first_ready_ms"]/h["batch_first_ready_ms"]) for h, f in zip(hf, fast)]
                record("paired", arm=arm, size=size, baseline="hf", candidate="backend_fast",
                       repeats=len(gains), median_batch_saving_pct=median(gains), saving_pct_range=[min(gains), max(gains)],
                       hf_base_share_pct=median(100*h["base_tokenizer_ms"]/h["batch_first_ready_ms"] for h in hf))
            if {"native", "trim"}.issubset(args.codec_arms):
                for method in ("hf", "backend_fast"):
                    if ("native", method) not in measurements or ("trim", method) not in measurements:
                        continue
                    base, candidate = (measurements[a, method] for a in ("native", "trim"))
                    savings = [100*(1-b["batch_first_ready_ms"]/a["batch_first_ready_ms"])
                               for a, b in zip(base, candidate, strict=True)]
                    record("paired_codec", method=method, size=size, baseline="native", candidate="trim",
                           repeats=len(savings), native_batch_first_ready_ms=median(r["batch_first_ready_ms"] for r in base),
                           trim_batch_first_ready_ms=median(r["batch_first_ready_ms"] for r in candidate),
                           paired_saving_pct=savings, median_batch_saving_pct=median(savings),
                           saving_pct_range=[min(savings), max(savings)])
    print(args.output.resolve())


if __name__ == "__main__":
    main()
