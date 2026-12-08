"""Paired end-to-end B1 inference with the original, trim-only and combined paths."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import hashlib
import json
from importlib.metadata import version
import os
import random

from transformers import AutoTokenizer

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.phi_incremental import PhiIncremental
from tokenization.run_model_eval import (DEFAULT_MODEL_DIR, base_ids, diagnostic_cases, gsm_cases,
                            load_model, render, run_case, set_arm, tiny_model)


GSM_TEST = REPO_ROOT / "data/gsm8k-test.jsonl"
ARMS = ("original", "trim_only", "combined", "combined_hf_fast", "trim_hf_fast")
CHECKS = ("input_sha256", "input_base_sha256", "input_units_sha256", "input_base", "input_units",
          "input_entries", "actual_updates_by_forward", "output_units", "expanded_output_ids",
          "text", "stop", "correct")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new JSONL result file")
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--properized", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--gsm8k", type=Path, default=GSM_TEST, help="Official GSM8K test.jsonl")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tiny", action="store_true", help="random one-layer CPU model for a plumbing test")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:4]))
    p.add_argument("--lengths", type=int, nargs="*", default=[512], help="four short-answer domains per length")
    p.add_argument("--gsm-indices", type=int, nargs="*", default=[0], help="zero-based official test rows")
    p.add_argument("--short-budget", type=int, default=128)
    p.add_argument("--long-budget", type=int, default=512)
    p.add_argument("--short-repeats", type=int, default=3)
    p.add_argument("--long-repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1, help="up to four generated base IDs per arm/fixture per warmup")
    p.add_argument("--seed", type=int, default=667)
    args = p.parse_args()
    require_model(p, args.model_dir)
    require_file(p, args.library, "Build the native library and pass --library.")
    require_file(p, args.properized, "Generate a properized tokenizer and pass --properized.")
    if (not args.lengths and not args.gsm_indices) or len(set(args.arms)) != len(args.arms):
        p.error("Supply at least one fixture and distinct arms.")
    if (len(set(args.lengths)) != len(args.lengths) or len(set(args.gsm_indices)) != len(args.gsm_indices)
            or min(args.lengths + [args.short_budget, args.long_budget, args.short_repeats, args.long_repeats]) < 1
            or min(args.gsm_indices + [args.warmup]) < 0):
        p.error("Invalid or duplicate fixtures or nonpositive budgets/repeats.")
    if args.output.exists():
        p.error("Choose a new --output.")

    path = args.model_dir.resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    inc = PhiIncremental(path / "tokenizer.json", args.library.resolve(), args.properized)
    encoders = {
        "original": base_ids,
        "trim_only": base_ids,
        "combined": lambda _tok, raw: inc.encode_native(raw),
        "combined_hf_fast": lambda _tok, raw: inc.encode_batch_fast([raw])[0],
        "trim_hf_fast": lambda tokenizer, raw: tokenizer.backend_tokenizer.encode_batch_fast(
            [raw], add_special_tokens=False)[0].ids,
    }
    config = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    short = diagnostic_cases(tok, args.lengths) if args.lengths else []
    long = [gsm_cases(args.gsm8k, i, 1)[0] for i in args.gsm_indices]
    groups = [
        ("short", short, args.short_repeats, args.short_budget),
        ("long", long, args.long_repeats, args.long_budget),
    ]
    expected_ids = {}
    for case in [*short, *long]:
        raw = render(tok, case["prompt"])
        expected = base_ids(tok, raw)
        if any(encoders[a](tok, raw) != expected for a in args.arms):
            raise ValueError(f"Input ID divergence for {case['id']}")
        expected_ids[case["id"]] = hashlib.sha256(json.dumps(expected).encode()).hexdigest()

    model, env = ((tiny_model(path), {"device": "cpu", "model": "random tiny Phi3"})
                  if args.tiny else load_model(path, device=args.device, dtype=args.dtype))
    env.update(tokenizers_version=version("tokenizers"), mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
               rayon_num_threads=os.getenv("RAYON_NUM_THREADS"), tokenizers_parallelism=os.getenv("TOKENIZERS_PARALLELISM"))

    def run(arm, case, budget):
        mode = "native" if arm == "original" else "trim"
        codec = set_arm(model, config, mode)
        return run_case(model, codec, tok, case, budget, encode=encoders[arm])

    with args.output.open("x", encoding="utf-8") as out:
        def record(kind, **fields):
            print(json.dumps({"kind": kind, **fields}, ensure_ascii=False, allow_nan=False), file=out, flush=True)

        record("config", environment=env, arguments=vars(args) | {
            key: str(value) for key, value in vars(args).items() if isinstance(value, Path)
        }, compression=config, batch=1, equality_checks=CHECKS, input_base_sha256=expected_ids,
               library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
               tokenizer_frontends={"original": "project HF", "trim_only": "project HF",
                                    "combined": "native Phi ID-only + incremental BPE, one pass",
                                    "combined_hf_fast": "HF zero-merge encode_batch_fast([text]) + incremental BPE",
                                    "trim_hf_fast": "HF encode_batch_fast([text])"})
        rng = random.Random(args.seed)
        for group, cases, repeats, budget in groups:
            for iteration in range(args.warmup):
                for case in cases:
                    for arm in args.arms:
                        warm = run(arm, case, min(budget, 4))
                        record("warmup", group=group, repeat=iteration, arm=arm, case=case["id"],
                               forwards=len(warm["output_units"]))
            base_order = args.arms.copy()
            rng.shuffle(base_order)
            priori = {}
            for repeat in range(repeats):
                case_order = list(enumerate(cases))
                rng.shuffle(case_order)
                for index, case in case_order:
                    shift = (repeat + index) % len(base_order)
                    order = base_order[shift:] + base_order[:shift]
                    pair = [group, case["id"], repeat]
                    for ordinal, arm in enumerate(order):
                        row = run(arm, case, budget)
                        record("measurement", group=group, arm=arm, repeat=repeat, ordinal=ordinal,
                               arm_order=order, pair=pair, expanded_budget=budget, **row)
                        reference = priori.setdefault(case["id"], {k: row[k] for k in CHECKS})
                        mismatches = [k for k in CHECKS if reference[k] != row[k]]
                        if row["input_base_sha256"] != expected_ids[case["id"]]:
                            mismatches.append("direct_HF_expected_ids")
                        # Trimmed forwards materialize exactly the actual number of update rows.
                        if arm != "original" and row["encoder_rows_per_side_by_forward"] != row["actual_updates_by_forward"]:
                            mismatches.append("trim_encoder_rows_per_side")
                        if mismatches:
                            record("divergence", pair=pair, arm=arm, keys=mismatches)
                            raise ValueError(f"Divergence for {pair} {arm}: {mismatches}")
                    record("pair_verified", group=group, case=case["id"], repeat=repeat, pair=pair)
        record("complete")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
