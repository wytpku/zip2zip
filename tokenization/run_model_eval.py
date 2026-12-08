"""B=1 paired Zip2Zip++ generation with an expanded Phi-token budget."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from contextlib import ExitStack
import hashlib
import itertools
from importlib.metadata import version
import json
import os
import random
import re
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, StoppingCriteria
from zip2zip_compression import CodebookManager as RustManager
from zip2zip_compression import CompressionConfig, LZWCompressor

from runtime.request_state_setup import DEFAULT_MODEL_DIR, load_model
from tokenization.paths import require_model

DEFAULT_ARMS = ("native", "trim", "cap128")
ARMS = (*DEFAULT_ARMS, "q1ref", "q2")
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def render(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def base_ids(tokenizer, raw):
    return tokenizer(raw, add_special_tokens=False, return_attention_mask=False)["input_ids"]


def edge_cases():
    return [
        dict(id="edge-chat-repeat", prompt="Write red cat eight times, separated by spaces. Example: red cat red cat.",
             answer=" ".join(["red cat"] * 8), metric="exact", template=True, expect_updates=True),
        dict(id="edge-raw-digits", prompt="12345678901234567890", answer="", metric="diagnostic",
             template=False, expect_updates=False),
    ]


def diagnostic_cases(tokenizer, targets):
    """Build text once, count *after* the same template used by the timed path."""
    rng = random.Random(667)
    mixed = "".join(f"记录{i} 校验字段 {rng.randbytes(6).hex()} 已核对。\n" for i in range(400))
    items = "blanket broom chair cup desk frame glove ladder lamp mirror mug pen plate radio rope rug shoe sink stool table towel tray vase wheel".split()
    colors = "amber beige black blue brown copper cream gold gray green ivory orange pink purple red silver white yellow".split()
    varied = "".join(f"The {rng.choice(colors)} {rng.choice(items)} was next to the "
                     f"{rng.choice(colors)} {rng.choice(items)}.\n" for _ in range(400))
    bodies = {
        "en-repeat": ("The depot keeps the blue crates beside the main gate.\n" * 400, "blue"),
        "en-varied": (varied, "silver"),
        "zh-hex": (mixed, "晴天"),
        "code-number": ("\n".join(f"check(row_{i:04}, 0x{rng.getrandbits(32):08x});"
                                  for i in range(400)), "row_ok"),
    }
    cases = []
    for target, (domain, (body, answer)) in itertools.product(targets, bodies.items()):
        tail = f"\nThe final status field reads [{answer}]. Return only the value inside the brackets."
        def length(end):
            return len(base_ids(tokenizer, render(tokenizer, body[:end] + tail)))
        lo, hi = 0, len(body)
        while lo < hi:
            mid = (lo + hi) // 2
            if length(mid) < target:
                lo = mid + 1
            else:
                hi = mid
        # BPE length need not be monotone in the final few characters.
        for end in range(max(0, lo - 12), min(len(body), lo + 12) + 1):
            if length(end) == target:
                cases.append(dict(id=f"{domain}-{target}", prompt=body[:end] + tail,
                                  answer=answer, metric="exact"))
                break
        else:
            raise ValueError(f"No exact {target}-token prompt in {domain}")
    return cases


def gsm_cases(path, start, limit):
    if not path.is_file():
        raise SystemExit(f"GSM8K data not found: {path}. Download the official test.jsonl and pass --gsm8k.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != GSM_SHA256:
        raise ValueError(f"Expected official GSM8K test.jsonl from {GSM_REV}")
    cases = []
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(itertools.islice(file, start, start + limit), start):
            item = json.loads(line)
            cases.append(dict(id=f"gsm8k/test/{i}", metric="gsm8k",
                              prompt=item["question"] + "\nShow your work and finish with #### followed by the final number.",
                              answer=item["answer"].rsplit("####", 1)[1].strip().replace(",", "")))
    if len(cases) != limit:
        raise ValueError(f"Expected {limit} GSM8K test questions, found {len(cases)}")
    return cases


class TrimUpdates:
    """Rust pads the first update buffer to capacity. Keep real rows for both encoders."""
    def __init__(self, rust, width):
        self.rust = rust
        self.width = width

    def __getattr__(self, name):
        return getattr(self.rust, name)

    def update_codebooks(self, ids):
        flat_rows, indices = self.rust.update_codebooks(ids)
        size = self.width * max(map(len, indices), default=0)
        if flat_rows and len(flat_rows[0]) > size:
            flat_rows = [row[:size] for row in flat_rows]
        return flat_rows, indices


def set_arm(model, compression, arm):
    # The same Python manager is referenced by the generation hook, input and output heads.
    cfg = dict(compression, pad_token_id=model.codebook_manager.pad_token_id)
    if arm == "cap128":
        cfg["max_codebook_size"] = 128
    manager = model.codebook_manager
    manager.reset()
    manager.max_codebook_size = cfg["max_codebook_size"]
    model.zip2zip_config.compression.max_codebook_size = cfg["max_codebook_size"]
    if arm in ("q1ref", "q2"):
        from tokenization.admission_probe import model_adapters
        codec, manager.internal_codebook_manager = model_adapters(cfg, 1 if arm == "q1ref" else 2)
        return codec
    rust = RustManager(CompressionConfig(**cfg))
    manager.internal_codebook_manager = TrimUpdates(rust, cfg["max_subtokens"]) if arm == "trim" else rust
    return LZWCompressor(**cfg)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class ExpandedBudget(StoppingCriteria):
    """Observe each emitted unit before the next forward changes the live dictionary."""
    def __init__(self, manager, limit):
        self.manager = manager
        self.limit = limit
        self.units = []
        self.expanded = []
        self.first_ready = None
        self.updates = []
        self.encoder_rows = []

    def __call__(self, input_ids, scores, **kwargs):
        unit = input_ids[0, -1].item()
        span = self.manager.internal_codebook_manager.get_subtokens(unit, 0)
        if not span:
            raise ValueError(f"No expansion for predicted unit {unit}")
        self.expanded.extend(span)
        if self.first_ready is None:
            synchronize(input_ids.device)
            self.first_ready = perf_counter()
        self.units.append(unit)
        self.updates.append(len(self.manager.updates_indices[0]))
        rows = self.manager.updates.shape[1] if self.updates[-1] else 0
        self.encoder_rows.append(rows)
        return len(self.expanded) >= self.limit


def score_answer(text, gold, metric):
    if metric == "gsm8k":
        # Match grade_school_math/dataset.py extract_answer/is_correct at GSM_REV.
        match = re.search(r"#### (\-?[0-9.,]+)", text)
        return bool(match and match.group(1).replace(",", "") == gold)
    return text.strip() == gold


@torch.inference_mode()
def run_case(model, codec, tok, case, budget, *, encode=base_ids):
    device = model.base_model.get_input_embeddings().weight.device
    meter = ExpandedBudget(model.codebook_manager, budget)
    synchronize(device)
    start = perf_counter()
    raw = render(tok, case["prompt"]) if case.get("template", True) else case["prompt"]
    rendered = perf_counter()
    source = encode(tok, raw)
    encoded = perf_counter()
    rows, masks, books = codec.batch_encode([source], padding="do_not_pad", truncation=False)
    compressed = perf_counter()
    ids = torch.tensor(rows, device=device)
    output = model.generate(input_ids=ids, attention_mask=torch.tensor(masks, device=device),
                            stopping_criteria=[meter], max_new_tokens=budget,
                            use_cache=True, num_beams=1, do_sample=False)
    scored = meter.expanded[:budget]
    text = tok.decode(scored, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    synchronize(device)
    end = perf_counter()

    full = output[0].tolist()
    decoded, _ = codec.batch_decode([full])[0]
    if full != rows[0] + meter.units or decoded != source + meter.expanded:
        raise ValueError("Compressed IDs or streaming expansion disagree with full codec replay")
    if masks[0] != [1] * len(rows[0]):
        raise ValueError("Unpadded evaluation fixture contains a masked input position")
    eos = model.base_model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    entries = len(books[0].to_dict())
    if entries != meter.updates[0]:
        raise ValueError(f"Prompt dictionaries disagree: tokenizer {entries} vs manager updates {meter.updates[0]}")
    if "expect_updates" in case and bool(entries) != case["expect_updates"]:
        raise ValueError(f"Edge case {case['id']} expected positive updates={case['expect_updates']}, saw {entries}")
    return dict(case=case["id"], metric=case["metric"], gold=case["answer"], text=text,
                correct=score_answer(text, case["answer"], case["metric"]),
                input_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                input_base_sha256=hashlib.sha256(json.dumps(source).encode()).hexdigest(),
                input_units_sha256=hashlib.sha256(json.dumps(rows[0]).encode()).hexdigest(),
                input_base=len(source), input_units=len(rows[0]), input_entries=entries,
                prefill_encoder_rows_per_side=meter.encoder_rows[0], actual_updates_by_forward=meter.updates,
                encoder_rows_per_side_by_forward=meter.encoder_rows,
                output_units=meter.units, expanded_output_ids=meter.expanded,
                output_base_actual=len(meter.expanded), output_base_scored=len(scored),
                overshoot=len(meter.expanded) - len(scored),
                stop="eos" if meter.units[-1] in eos else "expanded_budget",
                first_is_eos=meter.units[0] in eos,
                template_ms=(rendered-start)*1000, base_tokenizer_ms=(encoded-rendered)*1000,
                prompt_codec_ms=(compressed-encoded)*1000,
                ttft_ms=(meter.first_ready-start)*1000, e2e_ms=(end-start)*1000)


def verify_equivalent(model, compression, tokenizer, case, budget, atol, rtol, candidate,
                      progress=None, before_arm=None):
    """Untimed separate generation; retain only last-position raw logits per step."""
    traces = []
    state_traces = []
    results = []
    for arm in ("native", candidate):
        trace = []
        states = []
        if before_arm is not None:
            before_arm("gate", case=case["id"], arm=arm)
        if progress is not None:
            progress("gate_arm_start", case=case["id"], arm=arm)
            arm_start = perf_counter()
        def capture(_module, _args, logits):
            # Copy offset BF16 views to CPU before widening on MPS.
            trace.append(logits[0, -1].detach().to(device="cpu", copy=True).float())
            manager = model.codebook_manager
            slots = list(manager.updates_indices[0])
            live_rows = manager.updates[0, :len(slots)].tolist()
            states.append((slots, live_rows, manager.position_ids[0].tolist()))
            if progress is not None and len(trace) % 32 == 0:
                memory = {}
                if logits.device.type == "mps":
                    memory["mps_bytes"] = dict(current=torch.mps.current_allocated_memory(),
                                               driver=torch.mps.driver_allocated_memory(),
                                               recommended=torch.mps.recommended_max_memory())
                progress("gate_arm_progress", case=case["id"], arm=arm, forwards=len(trace),
                         arm_wall_s=round(perf_counter() - arm_start, 3), **memory)
        hook = model.base_model.get_output_embeddings().register_forward_hook(capture)
        try:
            result = run_case(model, set_arm(model, compression, arm), tokenizer, case, budget)
        except Exception as exc:
            last = states[-1] if states else None
            if progress is not None:
                progress("gate_arm_done", case=case["id"], arm=arm, forwards=len(trace),
                         arm_wall_s=round(perf_counter() - arm_start, 3), error=type(exc).__name__)
            return dict(case=case["id"], candidate=candidate, passed=False, atol=atol, rtol=rtol,
                        error=f"{type(exc).__name__}: {exc}",
                        first_divergence=dict(arm=arm, phase="generate_or_replay", forwards_observed=len(states),
                                              last_updates_and_positions=last))
        finally:
            hook.remove()
        if progress is not None:
            progress("gate_arm_done", case=case["id"], arm=arm, forwards=len(trace),
                     arm_wall_s=round(perf_counter() - arm_start, 3), stop=result["stop"],
                     output_base_actual=result["output_base_actual"])
        results.append(result)
        traces.append(trace)
        state_traces.append(states)

    if progress is not None:
        compare_start = perf_counter()
    left, right = results
    keys = ("input_sha256", "input_base_sha256", "input_units_sha256", "input_units", "input_entries", "actual_updates_by_forward",
            "output_units", "expanded_output_ids", "text", "stop")
    same = {key: left[key] == right[key] for key in keys}
    same["step_count"] = len(traces[0]) == len(traces[1])
    same["slots_definitions_and_positions_by_step"] = state_traces[0] == state_traces[1]
    same["logit_masks"] = same["logits_close"] = same["argmax"] = True
    max_diff = 0.0
    first_divergence = None
    for step, (a, b) in enumerate(zip(*traces)):
        fa, fb = a.isfinite(), b.isfinite()
        masks_ok = bool((fa | a.isneginf()).all() and (fb | b.isneginf()).all() and torch.equal(fa, fb))
        shared = fa & fb
        close = bool(torch.allclose(b[shared], a[shared], atol=atol, rtol=rtol))
        native_id, candidate_id = a.argmax().item(), b.argmax().item()
        same["logit_masks"] &= masks_ok
        same["argmax"] &= native_id == candidate_id
        same["logits_close"] &= close
        if shared.any():
            diff = (a[shared] - b[shared]).abs()
            max_diff = max(max_diff, diff.max().item())
        chosen = [row["output_units"][step] for row in results]
        issues = dict(mask=not masks_ok, tolerance=not close, argmax=native_id != candidate_id,
                      emitted_id=chosen[0] != chosen[1],
                      slots_or_positions=state_traces[0][step] != state_traces[1][step])
        if first_divergence is None and any(issues.values()):
            unexpected = (~torch.isclose(b, a, atol=atol, rtol=rtol) | ~(fa | a.isneginf()) |
                          ~(fb | b.isneginf())).nonzero().flatten().tolist()
            ids = list(dict.fromkeys([native_id, candidate_id, *chosen, *unexpected[:12]]))
            if shared.any():
                worst = (a - b).abs().masked_fill(~shared, -1).argmax().item()
                if worst not in ids:
                    ids.append(worst)
            def value(tensor, i):
                return tensor[i].item() if tensor[i].isfinite() else str(tensor[i].item())
            def state_snapshot(side):
                slots, rows, positions = state_traces[side][step]
                installed = {}
                for ix, definitions, _ in state_traces[side][:step+1]:
                    installed.update((compression["initial_vocab_size"] + s, phrase)
                                     for s, phrase in zip(ix, definitions))
                return dict(new_slots=slots, new_definitions=rows, positions=positions,
                            installed_count=len(installed),
                            relevant_dynamic_rows={i: installed.get(i) for i in ids
                                                   if i >= compression["initial_vocab_size"]})
            first_divergence = dict(step_0based=step, reasons=[k for k, v in issues.items() if v],
                                    emitted_ids=chosen, raw_argmax_ids=[native_id, candidate_id],
                                    previous_emitted_ids=[r["output_units"][max(0,step-4):step] for r in results],
                                    native_state=state_snapshot(0), candidate_state=state_snapshot(1),
                                    logit_anomaly_count=len(unexpected),
                                    logits=[dict(id=i, native=value(a,i), candidate=value(b,i)) for i in ids])
    if first_divergence is None and not all(same.values()):
        first_divergence = dict(phase="sequence_or_stop", first_missing_step=min(map(len, traces)),
                                reasons=[k for k, v in same.items() if not v],
                                native_units=left["output_units"], candidate_units=right["output_units"],
                                stop=[left["stop"], right["stop"]])
    if progress is not None:
        progress("gate_compare_done", case=case["id"], candidate=candidate, passed=all(same.values()),
                 compare_wall_s=round(perf_counter() - compare_start, 3))
    return dict(case=case["id"], candidate=candidate, passed=all(same.values()), checks=same, atol=atol, rtol=rtol,
                max_abs_finite_logit_error=max_diff, steps=len(traces[0]),
                first_divergence=first_divergence,
                native_prefill_rows=left["prefill_encoder_rows_per_side"],
                candidate_prefill_rows=right["prefill_encoder_rows_per_side"])


def profile_case(model, codec, tokenizer, case, budget, path):
    """Export one independent request with CPU annotations and CUDA kernel timestamps."""
    stages = [(model.codebook_manager, "prepare_input_ids", "codec_update_and_positions"),
              (model.input_encoder, "forward", "input_hyper_encoder"),
              (model.output_encoder, "forward", "output_hyper_encoder"),
              (model.base_model.get_output_embeddings(), "forward", "output_head_inclusive")]
    def marked(function, name):
        def wrapped(*args, **kwargs):
            with torch.profiler.record_function(name):
                return function(*args, **kwargs)
        return wrapped
    activities = [torch.profiler.ProfilerActivity.CPU]
    if model.base_model.get_input_embeddings().weight.is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with ExitStack() as stack:
        for instance, method, name in stages:
            stack.enter_context(patch.object(instance, method, marked(getattr(instance, method), name)))
        with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
            run_case(model, codec, tokenizer, case, budget)
    trace.export_chrome_trace(str(path))


def tiny_model(path):
    """Random, one-layer CPU Phi3; reads tokenizer/config files only."""
    from transformers import Phi3Config, Phi3ForCausalLM
    from zip2zip import Zip2ZipModel
    from zip2zip.config import Zip2ZipConfig

    torch.manual_seed(1941)
    torch.set_num_threads(1)
    cfg = Zip2ZipConfig.from_pretrained(str(path), local_files_only=True)
    cfg.base_model_name_or_path = str(path)
    cfg.encoder.hidden_size, cfg.encoder.intermediate_size, cfg.encoder.num_heads = 32, 64, 4
    cfg.encoder.num_hidden_layers = 1
    backbone = Phi3ForCausalLM(Phi3Config(
        vocab_size=32064, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=32000,
        bos_token_id=1, eos_token_id=[32007, 32001, 32000], _attn_implementation="eager",
    )).eval()
    return Zip2ZipModel(cfg, backbone, tokenizer_kwargs={"local_files_only": True}).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--tiny-check", action="store_true", help="CPU random-model plumbing test")
    parser.add_argument("--edge-smoke", action="store_true", help="short chat with updates and raw digits with none")
    parser.add_argument("--diagnose-all", action="store_true", help="collect all equivalence failures before exiting; skip timing if any gate fails")
    parser.add_argument("--device", default="cuda:0", help="real weights on cuda[:N], mps, cpu or auto")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--gsm8k", type=Path, help="official test.jsonl, in source order")
    parser.add_argument("--start", type=int, default=0, help="zero-based GSM8K test row")
    parser.add_argument("--limit", type=int, default=16, help="GSM8K sample count")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--budget", type=int, default=128, help="expanded base IDs, including any EOS")
    parser.add_argument("--warmup", type=int, default=3, help="requests per arm on first fixture")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trace-dir", type=Path, help="also profile first fixture per arm in a new directory")
    parser.add_argument("--atol", type=float, default=0.125)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--output", required=True, type=Path, help="new JSONL output")
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    if min(args.limit, args.budget, args.repeats, *args.lengths) <= 0 or min(args.warmup, args.start) < 0:
        parser.error("Lengths, sample count, repeats and budget must be positive; start and warmup >= 0.")
    if len(set(args.arms)) != len(args.arms) or min(args.atol, args.rtol) < 0:
        parser.error("Use distinct arms and nonnegative tolerances.")
    path = args.model_dir.resolve()
    compression = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    if (compression["initial_vocab_size"], compression["max_codebook_size"], compression["max_subtokens"]) != (32064, 4096, 4):
        parser.error("Expected the project's Phi-3.5 Zip2Zip++ HF export.")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if args.edge_smoke and args.gsm8k:
        parser.error("--edge-smoke and --gsm8k select different fixtures.")
    if args.edge_smoke:
        cases = edge_cases()
    elif args.gsm8k:
        cases = gsm_cases(args.gsm8k, args.start, args.limit)
    else:
        cases = diagnostic_cases(tok, args.lengths)
    with args.output.open("x", encoding="utf-8") as out:
        def record(kind, **fields):
            print(json.dumps(dict(kind=kind, **fields), ensure_ascii=False, allow_nan=False), file=out, flush=True)
        if args.tiny_check:
            model, env = tiny_model(path), dict(device="cpu", weights="random tiny Phi3")
        else:
            model, env = load_model(path, device=args.device, dtype=args.dtype)
        env["requested_device"] = args.device
        env["requested_dtype"] = args.dtype
        env["pytorch_enable_mps_fallback_env"] = os.getenv("PYTORCH_ENABLE_MPS_FALLBACK")
        env["pytorch_mps_fast_math_env"] = os.getenv("PYTORCH_MPS_FAST_MATH")
        env["tokenizers_version"] = version("tokenizers")
        env["rayon_num_threads_env"] = os.getenv("RAYON_NUM_THREADS")
        env["tokenizers_parallelism_env"] = os.getenv("TOKENIZERS_PARALLELISM")
        record("config", environment=env, warmup=args.warmup, repeats=args.repeats, arms=args.arms,
               compression=compression, expanded_budget=args.budget, batch=1, attention="eager",
               edge_smoke=args.edge_smoke, diagnose_all=args.diagnose_all, atol=args.atol, rtol=args.rtol,
               torch_version=torch.__version__, cuda_version=torch.version.cuda,
               gsm_source_revision=GSM_REV if args.gsm8k else None,
               gsm_file_sha256=hashlib.sha256(args.gsm8k.read_bytes()).hexdigest() if args.gsm8k else None,
               case_ids=[case["id"] for case in cases])
        candidates = [arm for arm in ("trim", "q1ref") if arm in args.arms]
        if "q2" in args.arms and "q1ref" not in candidates:
            candidates.append("q1ref")
        failures = 0
        for candidate in candidates:
            for case in cases:
                check = verify_equivalent(model, compression, tok, case, args.budget, args.atol, args.rtol,
                                          candidate)
                record("verification", **check)
                if not check["passed"]:
                    failures += 1
                    if not args.diagnose_all:
                        raise ValueError(f"{candidate} failed the numerical gate for {case['id']}. See {args.output}")
        if failures:
            raise SystemExit(f"{failures} numerical gates failed. Timings skipped. See {args.output}")
        for warm in range(args.warmup):
            for arm in args.arms:
                run_case(model, set_arm(model, compression, arm), tok, cases[0], args.budget)
        for rep in range(args.repeats):
            for index, case in enumerate(cases):
                shift = (rep + index) % len(args.arms)
                for arm in args.arms[shift:] + args.arms[:shift]:
                    result = run_case(model, set_arm(model, compression, arm), tok, case, args.budget)
                    record("measurement", arm=arm, repeat=rep, **result)
        if args.trace_dir:
            args.trace_dir.mkdir(parents=True, exist_ok=False)
            for arm in args.arms:
                profile_case(model, set_arm(model, compression, arm), tok, cases[0], args.budget,
                             args.trace_dir / f"{arm}.json")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
