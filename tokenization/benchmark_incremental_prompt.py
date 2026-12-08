"""Time text to Phi IDs on one complete GSM8K evaluation prompt."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import gc
import hashlib
import json
import platform
import random
import subprocess
from importlib.metadata import version
from statistics import median, quantiles
from time import perf_counter_ns

from transformers import AutoTokenizer

from tokenization.paths import DATA_DIR, require_file, require_model
from tokenization.incremental_bpe_probe import AUTHOR_COMMIT, EXPORT, boundary_cases
from tokenization.phi_incremental import PhiIncremental
from tokenization.run_model_eval import base_ids, gsm_cases, render


HERE = REPO_ROOT / "tokenization"
DATA = REPO_ROOT / "data/gsm8k-test.jsonl"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    first, middle, third = quantiles(values, n=4, method="inclusive")
    return {"p25": first, "median": middle, "p75": third}


def cpu_name():
    if platform.system() == "Darwin":
        info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if info.returncode == 0:
            return info.stdout.strip()
    return platform.machine()


def measure(methods, text, loops, rounds, warmup):
    # Within every five blocks each implementation occurs once at each position.
    names = list(methods)
    rng = random.Random(667)
    records = []
    for _ in range(warmup):
        for fn in methods.values():
            fn(text)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for index in range(rounds):
            shift = index % len(names)
            if shift == 0:
                rng.shuffle(names)
            order = names[shift:] + names[:shift]
            averages = {}
            for name in order:
                fn = methods[name]
                start = perf_counter_ns()
                for _ in range(loops):
                    fn(text)
                averages[name] = (perf_counter_ns() - start) / (loops * 1000)
            records.append({"order": order, "microseconds_per_prompt": averages})
    finally:
        if was_enabled:
            gc.enable()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=EXPORT)
    parser.add_argument("--gsm8k", type=Path, default=DATA)
    parser.add_argument("--samples", type=Path, default=DATA_DIR / "cpu_samples.json")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--properized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON output path")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--loops", type=int, default=250)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    require_file(parser, args.gsm8k, "Download the official GSM8K test.jsonl and pass --gsm8k.")
    require_file(parser, args.samples, "Provide original fixed samples with --samples.")
    require_file(parser, args.library, "Build the native library and pass --library.")
    require_file(parser, args.properized, "Generate a properized tokenizer and pass --properized.")
    if args.rounds < 5 or args.rounds % 5 or args.loops < 1 or args.warmup < 1:
        parser.error("rounds must be a positive multiple of five; loops and warmup must be positive")
    if args.output.exists():
        parser.error("Choose a new --output path")

    tokfile = args.model_dir / "tokenizer.json"
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
    backend = tok.backend_tokenizer
    inc = PhiIncremental(tokfile, args.library.resolve(), args.properized)
    methods = {
        "project_hf": lambda s: base_ids(tok, s),
        "hf_backend": lambda s: backend.encode(s, add_special_tokens=False).ids,
        "native_incremental": inc.encode_native,
        "native_heap": inc.encode_native_heap,
        "hf_atoms_incremental": inc.encode,
    }
    # Choose test/0 before examining any timings; keep the same instruction and template as model evaluation.
    with args.gsm8k.open(encoding="utf-8") as src:
        count = sum(1 for _ in src)
    cases = gsm_cases(args.gsm8k, 0, count)
    text = render(tok, cases[0]["prompt"])
    fixed = [(r["id"], r["text"]) for r in json.loads(args.samples.read_text())]
    edges = boundary_cases(json.loads(tokfile.read_text())["added_tokens"])
    groups = {"gsm8k_chat_prompts": [(c["id"], render(tok, c["prompt"])) for c in cases],
              "fixed_texts": fixed, "boundary_cases": edges}
    checks = {}
    for group, inputs in groups.items():
        tokens = 0
        for label, sample in inputs:
            expected = methods["project_hf"](sample)
            for key, fn in methods.items():
                if key != "project_hf" and fn(sample) != expected:
                    raise ValueError(f"ID mismatch on {label} for {key}")
            tokens += len(expected)
        checks[group] = {"inputs": len(inputs), "total_ids": tokens}

    records = measure(methods, text, args.loops, args.rounds, args.warmup)
    timings = [r["microseconds_per_prompt"] for r in records]
    times = {name: distribution([r[name] for r in timings]) for name in methods}
    comparisons = {}
    for baseline in ("hf_backend", "native_heap", "project_hf"):
        paired = [r[baseline] / r["native_incremental"] for r in timings]
        differences = [r[baseline] - r["native_incremental"] for r in timings]
        comparisons[baseline] = {"paired_speedup": distribution(paired),
                                 "paired_us_saved": median(differences)}

    data = {
        "case": cases[0]["id"], "rendered_prompt": text,
        "utf8_bytes": len(text.encode()), "characters": len(text), "ids": methods["project_hf"](text),
        "equal_id_checks": checks, "source_commit": AUTHOR_COMMIT,
        "sha256": {"gsm8k_test": file_hash(args.gsm8k), "tokenizer": file_hash(tokfile),
                   "properized": file_hash(args.properized), "native_library": file_hash(args.library)},
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu": cpu_name(),
        "versions": {p: version(p) for p in ("tokenizers", "transformers")},
        "benchmark": {"rounds": args.rounds, "encodes_per_round_per_method": args.loops,
                      "warmup_encodes_per_method": args.warmup, "batch": 1,
                      "scope": "Same complete rendered string -> fresh Python list of IDs, one request per call. "
                               "No template rendering, model, decoding, or tokenizer/dictionary construction in timed region. "
                               "Per-round mean in us, reported median and quartiles across rounds. Default HF cache."},
        "microseconds_per_prompt": times, "native_incremental_vs": comparisons, "round_data": records,
    }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({"times_us": times, "comparisons": comparisons, "equal_ids": checks}, indent=2))


if __name__ == "__main__":
    main()
