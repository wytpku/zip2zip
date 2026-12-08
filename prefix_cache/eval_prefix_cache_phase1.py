"""Paired Phase 1 prefix-snapshot evaluation on Apple MPS, BF16.

The timing
is per request and excludes snapshot construction; construction is reported
separately. The model and GSM8K test file are local and no downloads are made.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from runtime.request_state_setup import DEFAULT_MODEL_DIR, load_model, require_model_dir
from prefix_cache.prefix_snapshot import PrefixCacheEngine

GSM = REPO_ROOT / "data/gsm8k-test.jsonl"
GSM_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
END = 32007


def chat_ids(tokenizer, messages, generation=False):
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation))


def split_chat(tokenizer, history, questions):
    """Cut precisely after the final template <|end|>, dropping trailing EOS."""
    rendered_history = chat_ids(tokenizer, history)
    ends = [i for i, token in enumerate(rendered_history) if token == END]
    if not ends:
        raise ValueError("History contains no template <|end|> token")
    prefix = rendered_history[:ends[-1] + 1]
    cases = []
    for name, question in questions:
        full = chat_ids(tokenizer, history + [{"role": "user", "content": question}], True)
        if full[:len(prefix)] != prefix:
            raise ValueError(f"Chat template changed prefix for {name}")
        cases.append({"id": name, "full_base_ids": full})
    return prefix, cases


def load_gsm(path=GSM):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"GSM8K test data not found at {path}. Download the GSM8K test JSONL at revision {GSM_REV} and pass --gsm8k, or place it at {GSM}.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != GSM_SHA256:
        raise ValueError(f"Unexpected GSM8K test data at {path}")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in itertools.islice(f, 68)]
    if len(rows) < 68:
        raise ValueError("GSM8K test file has fewer than 68 rows")
    return rows


def measured_history(tokenizer, builder, lower, upper, target):
    """Choose an actual template-tokenized history, not a word-count estimate."""
    best = None
    for count in range(1, 201):
        messages = builder(count)
        history = chat_ids(tokenizer, messages)
        end = max(i for i, token in enumerate(history) if token == END)
        n = end + 1
        if best is None or abs(n - target) < abs(best[0] - target):
            best = (n, messages)
        if n > upper:
            break
    if best is None or not lower <= best[0] <= upper:
        raise ValueError(f"Could not construct history in [{lower}, {upper}] tokens: {best and best[0]}")
    return best[1]


def build_scenarios(tokenizer, gsm_path=GSM):
    gsm = load_gsm(gsm_path)
    a_history = [{"role": "system", "content": "Solve each math problem carefully and finish with #### followed by the final number."}]
    for item in gsm[64:68]:
        a_history += [{"role": "user", "content": item["question"]},
                      {"role": "assistant", "content": item["answer"]}]
    a_questions = [(f"gsm8k/test/{i}", gsm[i]["question"] + "\nShow your work and finish with #### followed by the final number.") for i in range(5)]
    paragraph = ("The Atlas service processes requests through three stages: admission, execution, and audit. "
                 "Admission assigns a request identifier and checks a quota. Execution writes immutable events "
                 "to the journal before updating the materialized view. Audit compares the journal with the view "
                 "and reports discrepancies to an operator. On a transient failure the worker retries with bounded "
                 "exponential backoff; a permanent failure is placed in the review queue. Each deployment records "
                 "its version, owner, and rollback procedure. The service protects customer data by granting the "
                 "minimum access required and by retaining logs for a fixed period.\n")
    b_history = measured_history(tokenizer, lambda n: [
        {"role": "system", "content": "Answer questions using only the following technical document.\n\n" + "".join(f"Section {i + 1}. {paragraph}" for i in range(n))}], 1500, 1800, 1650)
    b_questions = [(f"document/{i}", q) for i, q in enumerate([
        "What are the three processing stages?", "What happens before the materialized view is updated?",
        "How are transient and permanent failures handled?", "What does each deployment record?",
        "How does the service protect customer data?"])]
    answer = ("For a reliable deployment, first record the current version and identify the owner. "
              "Next check the quota, verify permissions, and inspect the event journal. "
              "During execution write immutable events before updating the view. "
              "If a transient error occurs, retry with a bounded exponential backoff; "
              "send permanent errors to the review queue. Finally compare the journal against "
              "the view, document any discrepancy, and keep a tested rollback procedure.\n")
    c_history = measured_history(tokenizer, lambda n: [
        {"role": "user", "content": "Explain an operational checklist for a reliable service deployment, including audit and failure recovery."},
        {"role": "assistant", "content": "".join(f"Checklist pass {i + 1}: {answer}" for i in range(n))}], 600, 800, 700)
    c_questions = [(f"conversation/{i}", q) for i, q in enumerate([
        "Which checks should happen before execution?", "How should the team handle permanent errors?",
        "Why should the team compare the journal with the view?"])]
    result = []
    for name, history, questions, budget in (("A_few_shot_gsm8k", a_history, a_questions, 128),
                                               ("B_shared_document", b_history, b_questions, 64),
                                               ("C_multi_turn", c_history, c_questions, 64)):
        prefix, cases = split_chat(tokenizer, history, questions)
        result.append({"name": name, "prefix": prefix, "cases": cases, "budget": budget})
    return result


def tensor_digest(h, tensor):
    t = tensor.detach().contiguous().cpu()
    h.update(str((tuple(t.shape), str(t.dtype))).encode())
    h.update(t.view(torch.uint8).numpy().tobytes())


def snapshot_digest(snapshot):
    """Include all cache data and scalar/ID metadata; work is outside timings."""
    h = hashlib.sha256()
    for value in (snapshot.prefix_base_ids, snapshot.prefix_unit_ids, snapshot.U_P,
                  snapshot.base_offset_P, snapshot.prefix_entries, snapshot.kv_bytes,
                  snapshot.combiner_bytes, snapshot.uncompressed_kv_bytes,
                  snapshot.prefix_position_ids, snapshot.prefix_codebook):
        h.update(repr(value).encode())
    for pair in snapshot.kv_cache_layers:
        for t in pair:
            tensor_digest(h, t)
    for t in (snapshot.hyper_embed_prefix, snapshot.hyper_lm_head_prefix, snapshot.hyper_spans_prefix):
        tensor_digest(h, t)
    return h.hexdigest()


def compare_logits(left, right, atol, min_cosine):
    a, b = left.detach().float().cpu().reshape(-1), right.detach().float().cpu().reshape(-1)
    if a.shape != b.shape:
        raise AssertionError(f"Logits shapes differ: {a.shape} vs {b.shape}")
    if not torch.equal(torch.isneginf(a), torch.isneginf(b)):
        raise AssertionError("Negative infinity candidate mask differs")
    if not torch.equal(torch.isfinite(a), torch.isfinite(b)) or torch.isnan(a).any() or torch.isnan(b).any() or torch.isposinf(a).any() or torch.isposinf(b).any():
        raise AssertionError("Invalid or mismatched finite logits")
    valid = torch.isfinite(a)
    if not valid.any():
        raise AssertionError("No finite logits")
    a, b = a[valid].double(), b[valid].double()
    delta = float((a - b).abs().max())
    if a.norm() == 0 and b.norm() == 0:
        cosine = 1.0
    elif a.norm() == 0 or b.norm() == 0:
        cosine = 0.0
    else:
        cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    if delta > atol or cosine < min_cosine:
        raise AssertionError(f"First logits exceed tolerance: max_abs_diff={delta}, cosine={cosine}")
    return {"negative_inf_mask_equal": True, "finite_count": int(valid.sum()),
            "max_abs_diff": delta, "cosine_similarity": cosine,
            "max_abs_diff_limit": atol, "cosine_minimum": min_cosine}


def savings(cold, cached):
    return None if cold == 0 else 1.0 - cached / cold


def compare_results(snapshot, cold, cached, atol, min_cosine):
    units_equal = cold["prefill_unit_ids"] == cached["prefill_unit_ids"]
    prefix_equal = tuple(cold["prefill_unit_ids"][:snapshot.U_P]) == snapshot.prefix_unit_ids
    books_equal = cold["prefill_codebook"] == cached["prefill_codebook"]
    prefix_book_equal = all(cold["prefill_codebook"].get(k) == v for k, v in snapshot.prefix_codebook.items())
    positions_equal = cold["prefill_position_ids"] == cached["prefill_position_ids"]
    units_generated_equal = cold["generated_unit_ids"] == cached["generated_unit_ids"]
    bases_generated_equal = cold["generated_base_ids"] == cached["generated_base_ids"]
    first_unit_equal = (
        bool(cold["generated_unit_ids"])
        and bool(cached["generated_unit_ids"])
        and cold["generated_unit_ids"][0] == cached["generated_unit_ids"][0]
    )
    first_div_step = next(
        (i for i, (a, b) in enumerate(zip(cold["generated_unit_ids"], cached["generated_unit_ids"])) if a != b),
        None if units_generated_equal else min(len(cold["generated_unit_ids"]), len(cached["generated_unit_ids"])),
    )
    hard_checks = {"compressed_prefix_equal": prefix_equal, "prefill_units_equal": units_equal,
                   "dictionary_slots_equal": books_equal, "prefix_dictionary_slots_equal": prefix_book_equal,
                   "rope_position_ids_equal": positions_equal}
    checks = dict(hard_checks,
                  first_unit_equal=first_unit_equal,
                  generated_unit_ids_equal=units_generated_equal,
                  generated_base_ids_equal=bases_generated_equal,
                  first_divergence_step=first_div_step)
    if not all(hard_checks.values()):
        raise AssertionError(f"Structural equivalence failure: {hard_checks}")
    if cold["combiner_rows"] != cold["full_combiner_rows"]:
        raise AssertionError("Cold combiner rows do not match prompt dictionary size")
    if cached["full_combiner_rows"] != cold["full_combiner_rows"]:
        raise AssertionError("Full prompt dictionary size differs")
    if cached["combiner_rows"] + snapshot.prefix_entries != cold["combiner_rows"]:
        raise AssertionError("Suffix combiner rows do not equal full rows minus prefix entries")
    checks["first_logits"] = compare_logits(cold["first_logits"], cached["first_logits"], atol, min_cosine)
    return checks


def serializable_run(run):
    return {key: value for key, value in run.items() if key != "first_logits"}


def aggregate(rows, arm):
    selected = [r for r in rows if arm in r["arms"]]
    if not selected:
        return None
    cold_ttft = statistics.mean(r["arms"]["cold"]["ttft_ms"] for r in selected)
    cache_ttft = statistics.mean(r["arms"][arm]["ttft_ms"] for r in selected)
    cold_e2e = statistics.mean(r["arms"]["cold"]["e2e_s"] for r in selected)
    cache_e2e = statistics.mean(r["arms"][arm]["e2e_s"] for r in selected)
    cold_rows = sum(r["arms"]["cold"]["combiner_rows"] for r in selected)
    cache_rows = sum(r["arms"][arm]["combiner_rows"] for r in selected)
    return {"requests": len(selected), "mean_cold_ttft_ms": cold_ttft,
            "mean_cached_ttft_ms": cache_ttft, "ttft_saving_fraction": savings(cold_ttft, cache_ttft),
            "mean_cold_e2e_s": cold_e2e, "mean_cached_e2e_s": cache_e2e,
            "e2e_saving_fraction": savings(cold_e2e, cache_e2e),
            "cold_combiner_rows_total": cold_rows, "cached_combiner_rows_total": cache_rows,
            "combiner_rows_saving_fraction": savings(cold_rows, cache_rows)}


def processor_name():
    import subprocess
    return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gsm8k", type=Path, default=GSM, help="GSM8K test JSONL at the pinned revision")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/phase1_mps_results.json")
    parser.add_argument("--logits-atol", type=float, default=0.25,
                        help="Maximum permitted absolute finite-logit difference (default 0.25)")
    parser.add_argument("--min-cosine", type=float, default=0.999,
                        help="Minimum finite-logit cosine similarity (default 0.999)")
    args = parser.parse_args()
    if args.logits_atol < 0 or not -1 <= args.min_cosine <= 1:
        parser.error("Invalid logits tolerance")
    if not torch.backends.mps.is_available():
        raise SystemExit("Apple MPS is unavailable; this formal evaluation requires MPS BF16.")
    chip = processor_name()
    if not chip.startswith("Apple M5"):
        raise SystemExit(f"Formal evaluation requires Apple M5; detected {chip!r}")
    path = require_model_dir(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    config = json.loads((path / "zip2zip_config.json").read_text(encoding="utf-8"))["compression"]
    config = dict(config, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    scenarios = build_scenarios(tokenizer, args.gsm8k)
    for s in scenarios:
        if s["prefix"][-1] not in set(config["disabled_ids"]) or s["prefix"][-1] == 32000:
            raise ValueError(f"Unsafe prefix boundary for {s['name']}")
    print(f"Loading {path} on {chip}, MPS BF16...", flush=True)
    model, environment = load_model(path, device="mps", dtype="bfloat16")
    environment.update(chip=chip, mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
                       mps_fast_math=os.getenv("PYTORCH_MPS_FAST_MATH"),
                       machine=platform.machine())
    engine = PrefixCacheEngine(model, config)
    report = {"status": "running", "environment": environment, "compression": config,
              "protocol": {"gsm8k_revision": GSM_REV, "gsm8k_sha256": GSM_SHA256,
                           "warmup": "one 8-base-token run per arm per scenario",
                           "timing": "request-paired; cold and deep order alternates; shallow rotates in B; MPS synchronized",
                           "diagnostics_excluded_from_timing": "prefill dictionary, positions and logits are collected after first output and before decode; e2e is TTFT plus decode time",
                           "snapshot_build_excluded_from_request_timing": True,
                           "verification_capture_excluded_from_decode_and_e2e": True,
                           "base_token_budget": "stop at EOS or when expanded base-token count reaches budget; final unit may overshoot",
                           "logits_atol": args.logits_atol, "min_cosine": args.min_cosine},
              "scenarios": []}
    try:
        for scenario in scenarios:
            name, prefix, cases, budget = (scenario[k] for k in ("name", "prefix", "cases", "budget"))
            torch.mps.synchronize()
            started = perf_counter()
            snapshot = engine.build_snapshot(prefix)
            if len(snapshot.kv_cache_layers) != 32:
                raise ValueError(f"Expected 32 Phi-3.5 prefix KV layers, found {len(snapshot.kv_cache_layers)}")
            torch.mps.synchronize()
            build_ms = (perf_counter() - started) * 1000
            before = snapshot_digest(snapshot)
            row = {"name": name, "max_new_base_tokens": budget, "prefix_base_tokens": len(prefix),
                   "prefix_units": snapshot.U_P, "prefix_boundary_id": prefix[-1],
                   "prefix_entries": snapshot.prefix_entries, "snapshot_build_ms": build_ms,
                   "snapshot": {"kv_bytes": snapshot.kv_bytes, "combiner_bytes": snapshot.combiner_bytes,
                                "uncompressed_kv_bytes": snapshot.uncompressed_kv_bytes,
                                "kv_saving_fraction": savings(snapshot.uncompressed_kv_bytes, snapshot.kv_bytes),
                                "initial_sha256": before}, "requests": []}
            report["scenarios"].append(row)
            arms = ["cold", "cached_deep"] + (["cached_shallow"] if name == "B_shared_document" else [])
            def run(arm, full, limit):
                return engine.run_cold(full, limit) if arm == "cold" else engine.run_with_snapshot(
                    snapshot, full, limit, kv_copy_mode=arm.removeprefix("cached_"))
            # Warm up each arm before timed requests. Snapshot digest verifies warmup too.
            for arm in arms:
                print(f"Warmup {name}: {arm}", flush=True)
                run(arm, cases[0]["full_base_ids"], 8)
            if snapshot_digest(snapshot) != before:
                raise AssertionError(f"Snapshot mutated during warmup: {name}")
            for i, case in enumerate(cases):
                # Alternate the paired cold/deep order and place shallow in each of
                # three positions over consecutive B requests.
                order = ["cold", "cached_deep"] if i % 2 == 0 else ["cached_deep", "cold"]
                if "cached_shallow" in arms:
                    order.insert(i % 3, "cached_shallow")
                outputs = {}
                for arm in order:
                    print(f"{name} {case['id']} {arm} ({i + 1}/{len(cases)})", flush=True)
                    outputs[arm] = run(arm, case["full_base_ids"], budget)
                checks, failures = {}, []
                for arm in arms:
                    if arm == "cold":
                        continue
                    try:
                        checks[arm] = compare_results(snapshot, outputs["cold"], outputs[arm],
                                                      args.logits_atol, args.min_cosine)
                    except AssertionError as exc:
                        checks[arm] = {"passed": False, "failure": str(exc)}
                        failures.append(f"{arm}: {exc}")
                digest = snapshot_digest(snapshot)
                if digest != before:
                    failures.append("snapshot mutated")
                request = {"id": case["id"], "execution_order": order,
                           "input_base_tokens": len(case["full_base_ids"]),
                           "input_base_sha256": hashlib.sha256(json.dumps(case["full_base_ids"]).encode()).hexdigest(),
                           "equivalence": checks, "snapshot_sha256_after": digest,
                           "snapshot_unchanged": digest == before,
                           "savings": {arm: {
                               "ttft_fraction": savings(outputs["cold"]["ttft_ms"], outputs[arm]["ttft_ms"]),
                               "e2e_fraction": savings(outputs["cold"]["e2e_s"], outputs[arm]["e2e_s"]),
                               "combiner_rows_fraction": savings(outputs["cold"]["combiner_rows"], outputs[arm]["combiner_rows"]),
                           } for arm in arms if arm != "cold"},
                           "arms": {arm: serializable_run(outputs[arm]) for arm in order}}
                row["requests"].append(request)
                write_report(args.output, report)
                if failures:
                    raise AssertionError(f"{case['id']}: {'; '.join(failures)}")
            row["summary"] = {arm: aggregate(row["requests"], arm) for arm in arms if arm != "cold"}
            row["snapshot"]["final_sha256"] = snapshot_digest(snapshot)
            row["snapshot"]["unchanged"] = row["snapshot"]["final_sha256"] == before
            if not row["snapshot"]["unchanged"]:
                raise AssertionError(f"Snapshot mutated after scenario {name}")
            write_report(args.output, report)
            del snapshot
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_report(args.output, report)
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
