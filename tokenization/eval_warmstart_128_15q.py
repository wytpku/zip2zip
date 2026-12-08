"""Expanded 15-question MPS BF16 paired evaluation: baseline_q1 vs warmstart_ngram_128.

Reuses SeededCodec, SeedWeights, load_seeds, and model helpers from eval_warmstart_model.py,
adds first-question answer extraction (avoiding hallucinated follow-up questions after the first
\\boxed{...}), and evaluates GSM8K test indices [start, start + count) with alternating arm order.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
import os
import random
import re
from importlib.metadata import version
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

HERE = REPO_ROOT / "tokenization"

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.eval_warmstart_model import (  # noqa: E402
    BUDGET,
    DEFAULT_MODEL_DIR,
    GSM_REV,
    GSM_SHA256,
    GSM_TEST,
    SEED_FILE,
    SeedWeights,
    SeededCodec,
    WARMUP_BUDGET,
    json_number,
    load_seeds,
    measured_row,
    parse_number,
)
from tokenization.run_model_eval import gsm_cases, load_model, run_case, set_arm  # noqa: E402

ARMS = {"baseline_q1": 0, "warmstart_ngram_128": 128}
FIRST_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
FIRST_HASH_RE = re.compile(r"####\s*([^\n]+)")
NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?")
FOLLOWUP_MARKERS = (
    "\nGiven the function",
    "\nGiven that",
    "\nFind the value",
    "\nSolve the",
    "\nQuestion:",
    "\nProblem:",
)


def _norm_num(raw: str):
    cleaned = raw.strip().replace("\\$", "").replace("$", "").replace("%", "").strip()
    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) == 2:
            try:
                a, b = parse_number(parts[0]), parse_number(parts[1])
                if b != 0:
                    return json_number(a / b)
            except Exception:
                return None
    try:
        return json_number(parse_number(cleaned))
    except Exception:
        return None


def extract_first_question_answer(text: str, gold):
    """Extract the answer for the actual first question before any hallucinated follow-up."""
    cut = len(text)
    for marker in FOLLOWUP_MARKERS:
        pos = text.find(marker)
        if pos != -1 and pos < cut:
            cut = pos
    first_part = text[:cut]

    m_box = FIRST_BOXED_RE.search(first_part)
    if m_box:
        raw = m_box.group(1).strip()
        num = _norm_num(raw)
        if num is not None:
            return num, "first_boxed", raw
        m_num = NUMBER_RE.search(raw)
        if m_num:
            num = _norm_num(m_num.group(0))
            if num is not None:
                return num, "first_boxed_num", raw

    m_hash = FIRST_HASH_RE.search(first_part)
    if m_hash:
        raw = m_hash.group(1).strip()
        num = _norm_num(raw)
        if num is not None:
            return num, "first_hash", raw
        m_num = NUMBER_RE.search(raw)
        if m_num:
            num = _norm_num(m_num.group(0))
            if num is not None:
                return num, "first_hash_num", raw

    nums = NUMBER_RE.findall(first_part)
    if nums:
        raw = nums[-1]
        num = _norm_num(raw)
        if num is not None:
            return num, "first_part_last_num", raw

    return None, "none", ""


def summarize_paired(rows):
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    summary = {}
    for arm, group in by_arm.items():
        n = len(group)
        total_steps = sum(r["decode_steps"] for r in group)
        total_base = sum(r["expanded_base_tokens"] for r in group)
        summary[arm] = dict(
            questions=n,
            mean_ttft_ms=sum(r["ttft_ms"] for r in group) / n,
            median_ttft_ms=sorted(r["ttft_ms"] for r in group)[n // 2],
            mean_e2e_s=sum(r["e2e_s"] for r in group) / n,
            median_e2e_s=sorted(r["e2e_s"] for r in group)[n // 2],
            total_prefill_units=sum(r["input_units"] for r in group),
            total_decode_steps=total_steps,
            total_expanded_base_tokens=total_base,
            mean_base_per_step=total_base / max(1, total_steps),
            total_prefill_seed_hits=sum(r["prefill_seed_hits"] for r in group),
            total_decode_seed_hits=sum(r["decode_seed_hits"] for r in group),
            correct_first_q=sum(r["first_q_correct"] for r in group),
            correct_legacy_last=sum(r["correct"] for r in group),
        )
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gsm8k", type=Path, default=GSM_TEST, help="Official GSM8K test.jsonl")
    parser.add_argument("--seed-file", type=Path, default=OUTPUT_DIR / "warmstart_screen_results.json")
    parser.add_argument("--start", type=int, default=5, help="Start GSM8K test index (default 5, non-overlapping with 0-4 pilot)")
    parser.add_argument("--count", type=int, default=15, help="Number of GSM8K questions (default 15 -> indices 5..19)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/warmstart_128_15q.json")
    args = parser.parse_args()
    if args.output.parent == OUTPUT_DIR:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_model(parser, args.model_dir)
    require_file(parser, args.seed_file, "Provide screening results with --seed-file.")

    if args.start + args.count > 64:
        parser.error("Evaluation indices must stay strictly within [0, 64) to keep zero leakage from seed set [64, 1318].")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not torch.backends.mps.is_available():
        raise SystemExit("Apple MPS is unavailable in this process.")

    path = args.model_dir.resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    compression = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    config = dict(compression, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    seeds, provenance = load_seeds(args.seed_file, path, config)
    seeds = {0: [], 128: seeds[128]}
    cases = gsm_cases(args.gsm8k, args.start, args.count)

    print(f"Loading formal model on MPS BF16 for GSM8K [{args.start}, {args.start + args.count}).", flush=True)
    model, env = load_model(path, device="mps", dtype="bfloat16")
    env.update(
        tokenizers_version=version("tokenizers"),
        mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
        mps_fast_math=os.getenv("PYTORCH_MPS_FAST_MATH"),
        rayon_num_threads=os.getenv("RAYON_NUM_THREADS"),
        tokenizers_parallelism=os.getenv("TOKENIZERS_PARALLELISM"),
    )
    manager = model.codebook_manager
    base = manager.initial_vocab_size

    codec_128 = SeededCodec(config, seeds[128], provenance["delimiter_id"])
    cache_128 = SeedWeights(model, seeds[128], codec_128)
    seed_rows = {
        0: [],
        128: [
            dict(
                slot=slot,
                dynamic_id=base + slot,
                base_ids=list(phrase),
                text=tok.decode(list(phrase), skip_special_tokens=False, clean_up_tokenization_spaces=False),
            )
            for slot, phrase in enumerate(seeds[128])
        ],
    }
    precompute_ms = {"baseline_q1": 0.0, "warmstart_ngram_128": cache_128.precompute_ms}
    print(f"One-time seed precompute (ms): {precompute_ms}", flush=True)

    def run(arm, case, budget):
        if arm == "warmstart_ngram_128":
            manager.reset()
            manager.internal_codebook_manager = codec_128.new_manager()
            with patch.object(manager, "init_codebooks_and_hyper_weight_cache", cache_128.install):
                result = run_case(model, codec_128, tok, case, budget)
            return result, codec_128
        codec = set_arm(model, compression, "trim")
        result = run_case(model, codec, tok, case, budget)
        return result, codec

    # Short warmup on first 2 cases to stabilize MPS kernels
    for case in cases[:2]:
        for arm in ("baseline_q1", "warmstart_ngram_128"):
            run(arm, case, WARMUP_BUDGET)
        print(f"Warmed both arms on {case['id']}.", flush=True)

    arm_order = ["baseline_q1", "warmstart_ngram_128"]
    rng = random.Random(2026)
    rng.shuffle(cases)
    rows = []
    for idx, case in enumerate(cases):
        pair = arm_order if idx % 2 == 0 else list(reversed(arm_order))
        for arm in pair:
            print(f"[{idx + 1}/{len(cases)}] Measuring {case['id']} / {arm}...", flush=True)
            result, codec = run(arm, case, BUDGET)
            row = measured_row(result, arm, codec, seed_rows[ARMS[arm]], base)
            ans, method, ev = extract_first_question_answer(row["text"], row["gold_answer"])
            row["first_q_answer"] = ans
            row["first_q_method"] = method
            row["first_q_evidence"] = ev
            row["first_q_correct"] = (ans == row["gold_answer"])
            rows.append(row)
            print(
                f"  ttft={row['ttft_ms']:.1f}ms e2e={row['e2e_s']:.2f}s "
                f"steps={row['decode_steps']} base={row['expanded_base_tokens']} "
                f"pf_seed={row['prefill_seed_hits']} dec_seed={row['decode_seed_hits']} "
                f"first_q={ans} (gold={row['gold_answer']}, ok={row['first_q_correct']})",
                flush=True,
            )

    report = dict(
        environment=env,
        compression=config,
        batch=1,
        trim=True,
        greedy=True,
        expanded_budget=BUDGET,
        question_indices=list(range(args.start, args.start + args.count)),
        gsm_revision=GSM_REV,
        gsm8k_sha256=GSM_SHA256,
        seed_source=provenance,
        seed_precompute_ms=precompute_ms,
        summary=summarize_paired(rows),
        measurements=rows,
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
