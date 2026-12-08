"""Measure one ready batch of four complete prompts, from rendered text to Python ID lists."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
import os
from statistics import median

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["RAYON_NUM_THREADS"] = "4"

from transformers import AutoTokenizer

from tokenization.benchmark_incremental_prompt import DATA, distribution, file_hash, measure
from tokenization.paths import DATA_DIR, require_file, require_model
from tokenization.incremental_bpe_probe import EXPORT
from tokenization.phi_incremental import PhiIncremental
from tokenization.run_model_eval import gsm_cases, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=EXPORT)
    parser.add_argument("--gsm8k", type=Path, default=DATA)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--properized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    require_file(parser, args.gsm8k, "Download official GSM8K test.jsonl and pass --gsm8k.")
    require_file(parser, args.library, "Build the native library and pass --library.")
    require_file(parser, args.properized, "Generate a properized tokenizer and pass --properized.")
    if args.output.exists():
        parser.error("Choose a new --output path")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
    backend = tokenizer.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()
    inc = PhiIncremental(args.model_dir / "tokenizer.json", args.library.resolve(), args.properized)
    cases = gsm_cases(args.gsm8k, 0, 4)
    prompts = [render(tokenizer, c["prompt"]) for c in cases]
    methods = {
        "project_batch": lambda texts: tokenizer(texts, add_special_tokens=False, padding=False,
                truncation=False, return_attention_mask=False)["input_ids"],
        "hf_batch": lambda texts: [row.ids for row in backend.encode_batch(texts, add_special_tokens=False)],
        "hf_batch_fast": lambda texts: [row.ids for row in backend.encode_batch_fast(texts, add_special_tokens=False)],
        "hf_atoms_then_incr": lambda texts: [inc.merge(row.ids) for row in
                inc._atomizer.encode_batch(texts, add_special_tokens=False)],
        "hf_fast_atoms_then_incr": inc.encode_batch_fast,
        "native_id_only_heap": lambda texts: [inc.encode_native_heap(s) for s in texts],
        "native_id_only_incr": lambda texts: [inc.encode_native(s) for s in texts],
    }
    expected = methods["project_batch"](prompts)
    for name, fn in methods.items():
        assert fn(prompts) == expected, name
    for name, obj in [("hf tokenizer", backend), ("hf atomizer", inc._atomizer)]:
        fast = obj.encode_batch_fast(prompts, add_special_tokens=False)
        default = obj.encode_batch(prompts, add_special_tokens=False)
        for u, v in zip(default, fast):
            assert u.ids == v.ids and all(off == (0, 0) for off in v.offsets), name
            assert any(off != (0, 0) for off in u.offsets), name
    rounds, loops, warmup = 35, 64, 15
    measured = measure(methods, prompts, loops, rounds, warmup)
    records = [{"order": row["order"], "us_per_batch": row["microseconds_per_prompt"]} for row in measured]
    stats = {k: distribution([r["us_per_batch"][k] for r in records]) for k in methods}
    ratios = {k: median(r["us_per_batch"]["project_batch"] / r["us_per_batch"][k] for r in records)
              for k in methods}
    result = {
        "batch": 4, "cases": [c["id"] for c in cases], "base_ids": expected,
        "ids_per_prompt": [len(row) for row in expected], "rendered_texts": prompts,
        "gsm8k_dataset_sha256": file_hash(args.gsm8k), "library_sha256": file_hash(args.library),
        "warmup_batches_per_method": warmup, "rounds": rounds, "batches_per_method_per_round": loops,
        "rayon_threads": 4, "all_methods_id_equal": True, "hf_fast_offsets_all_zero": True,
        "timing": "Full batch of four rendered strings to four Python ID lists, warm CPU. "
                  "Native ID-only routes loop over the four texts serially. HF batch APIs enable Rayon.",
        "us_per_batch": stats, "paired_speedup_over_project": ratios, "round_data": records,
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({"ids": result["ids_per_prompt"], "us_per_batch": stats, "speedups": ratios}, indent=2))


if __name__ == "__main__":
    main()
