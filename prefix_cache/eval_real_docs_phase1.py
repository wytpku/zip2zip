"""Realistic non-synthetic shared-prefix benchmark on Apple M5 MPS BF16.

Replaces the synthetic Scenario B document with two 100% real local long-context prefixes
of matched base-token length (~1,600 base tokens):
  1. B_real_paper_prose : Real English academic prose extracted from Zip2Zip++-v1.pdf (pages 1-3).
  2. B_real_python_code : Real Python source code from installed zip2zip/codebook.py.

Both prefixes end strictly at the protected special token <|end|> (32007), ensuring zero
cross-boundary LZW merges. Evaluates cold vs cached_deep vs cached_shallow (paired order),
verifies full structural/logits equivalence & zero snapshot mutation, and computes amortized
TTFT savings across reuse counts N = 1, 2, 5, 10.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prefix_cache.eval_prefix_cache_phase1 import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    aggregate,
    compare_results,
    load_model,
    processor_name,
    savings,
    serializable_run,
    snapshot_digest,
    write_report,
)
from prefix_cache.prefix_snapshot import PrefixCacheEngine  # noqa: E402
from runtime.request_state_setup import require_model_dir  # noqa: E402

PAPER_PDF = REPO_ROOT / "data/Zip2Zip++-v1.pdf"


def default_code_file():
    spec = importlib.util.find_spec("zip2zip")
    if spec and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))) / "codebook.py"
    return REPO_ROOT / "data/codebook.py"


def slice_text_to_target_tokens(tok, text: str, target_tokens: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= target_tokens:
        return text
    return tok.decode(ids[:target_tokens], skip_special_tokens=False, clean_up_tokenization_spaces=False)


def build_chat_prefix_and_cases(tok, system_doc: str, questions: list[str], prefix_tag: str):
    prefix_text = tok.apply_chat_template(
        [{"role": "system", "content": system_doc}],
        tokenize=False,
        add_generation_prompt=False,
    )
    prefix_ids = tok.encode(prefix_text, add_special_tokens=False)
    # Trim trailing newline after <|end|> (32007) if present so prefix ends strictly on <|end|>
    while prefix_ids and prefix_ids[-1] != 32007:
        prefix_ids.pop()
    if not prefix_ids or prefix_ids[-1] != 32007:
        raise ValueError(f"{prefix_tag}: failed to align prefix boundary to <|end|> (32007)")

    cases = []
    for idx, q in enumerate(questions):
        full_text = tok.apply_chat_template(
            [{"role": "system", "content": system_doc}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_ids = tok.encode(full_text, add_special_tokens=False)
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError(f"{prefix_tag} case {idx}: full_ids do not share exact prefix_ids")
        cases.append({"id": f"{prefix_tag}/{idx}", "question": q, "full_base_ids": full_ids})
    return prefix_ids, cases


def build_real_scenarios(tok, target_doc_tokens: int = 1600, paper_pdf=PAPER_PDF, code_file=None):
    paper_pdf = Path(paper_pdf).expanduser()
    code_file = Path(code_file or default_code_file()).expanduser()
    if not paper_pdf.is_file():
        raise FileNotFoundError(f"Paper PDF not found at {paper_pdf}. Download Zip2Zip++-v1.pdf and pass --paper-pdf, or place it at {PAPER_PDF}.")
    if not code_file.is_file():
        raise FileNotFoundError(f"Zip2Zip source file not found at {code_file}. Install zip2zip or pass --code-file with the path to codebook.py.")
    if shutil.which("pdftotext") is None:
        raise FileNotFoundError("pdftotext is required to read the paper PDF. Install Poppler and ensure pdftotext is on PATH.")
    # 1. Real English academic prose from Zip2Zip++-v1.pdf
    raw_pdf = subprocess.check_output(
        ["pdftotext", "-f", "1", "-l", "4", str(paper_pdf), "-"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    # Clean form feeds and excessive blank lines while preserving authentic academic prose
    clean_prose = "\n".join(line.rstrip() for line in raw_pdf.replace("\x0c", "\n").splitlines())
    prose_excerpt = slice_text_to_target_tokens(tok, clean_prose, target_doc_tokens)
    prose_sys = (
        "You are a research assistant. Answer questions concisely using only the following paper excerpt.\n\n"
        + prose_excerpt
    )
    prose_questions = [
        "What are the four key issues with LZW token compression identified in the abstract?",
        "How does the paper address the conflict between input and output embeddings?",
        "Why does naive RoPE fail on LZW-compressed token sequences?",
        "Which category of tokens disproportionately hurts downstream accuracy when merged?",
        "What overall quality improvement does the paper report across the evaluated models?",
    ]
    prose_prefix, prose_cases = build_chat_prefix_and_cases(tok, prose_sys, prose_questions, "real_paper")

    # 2. Real Python source code from zip2zip/codebook.py
    raw_code = code_file.read_text(encoding="utf-8")
    code_excerpt = slice_text_to_target_tokens(tok, raw_code, target_doc_tokens)
    code_sys = (
        "You are a software engineer. Answer questions concisely using only the following Python source file.\n\n"
        "```python\n"
        + code_excerpt
        + "\n```"
    )
    code_questions = [
        "What class manages the dynamic codebook and hyper-token weight caches in this file?",
        "How does prepare_input_ids compute position_ids for compressed sequences?",
        "What fields are cleared when reset() is called?",
        "How are new hyper-token embeddings written into hyper_embedding_weight_cache?",
        "What determines which dynamic slots are valid in the output projection?",
    ]
    code_prefix, code_cases = build_chat_prefix_and_cases(tok, code_sys, code_questions, "real_code")

    return [
        {
            "name": "B1_real_paper_prose",
            "source": str(paper_pdf),
            "prefix": prose_prefix,
            "cases": prose_cases,
            "budget": 64,
        },
        {
            "name": "B2_real_python_code",
            "source": str(code_file),
            "prefix": code_prefix,
            "cases": code_cases,
            "budget": 64,
        },
    ]


def amortized_ttft_table(mean_cold_ms: float, build_ms: float, mean_cached_ms: float):
    """Compute amortized mean TTFT over N requests sharing the same prefix:
    Req 1 pays build_ms + mean_cached_ms (conservative: build prefix once + first suffix),
    Req 2..N each pay mean_cached_ms.
    """
    out = {}
    for n in (1, 2, 5, 10, 20):
        amortized = (build_ms + n * mean_cached_ms) / n
        out[f"N={n}"] = {
            "amortized_ttft_ms": amortized,
            "saving_fraction": savings(mean_cold_ms, amortized),
        }
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--paper-pdf", type=Path, default=PAPER_PDF, help="Zip2Zip++ paper PDF")
    parser.add_argument("--code-file", type=Path, default=default_code_file(), help="Zip2Zip codebook.py source")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/phase1_real_docs_mps.json")
    parser.add_argument("--logits-atol", type=float, default=0.5)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--target-doc-tokens", type=int, default=1600)
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("Apple MPS is unavailable.")

    path = require_model_dir(args.model_dir)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    compression = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    config = dict(compression, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    print(f"Loading {path} on {processor_name()}, MPS BF16...", flush=True)
    model, env = load_model(path, device="mps", dtype="bfloat16")
    engine = PrefixCacheEngine(model, config)
    scenarios = build_real_scenarios(tok, target_doc_tokens=args.target_doc_tokens,
                                     paper_pdf=args.paper_pdf, code_file=args.code_file)

    report = {
        "status": "running",
        "environment": env,
        "target_doc_tokens": args.target_doc_tokens,
        "logits_atol": args.logits_atol,
        "min_cosine": args.min_cosine,
        "scenarios": [],
    }

    arms = ("cold", "cached_deep", "cached_shallow")
    try:
        for sc in scenarios:
            name = sc["name"]
            prefix_ids = sc["prefix"]
            cases = sc["cases"]
            budget = sc["budget"]

            t0 = time.perf_counter()
            snapshot = engine.build_snapshot(prefix_ids)
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            build_ms = (time.perf_counter() - t0) * 1000.0
            before = snapshot_digest(snapshot)

            def run(arm, full_ids, max_toks):
                if arm == "cold":
                    return engine.run_cold(full_ids, max_new_base_tokens=max_toks)
                mode = "deep" if arm == "cached_deep" else "shallow"
                return engine.run_with_snapshot(snapshot, full_ids, max_new_base_tokens=max_toks, kv_copy_mode=mode)

            # Warmup on first case (short budget=8)
            for arm in arms:
                print(f"Warmup {name}: {arm}", flush=True)
                run(arm, cases[0]["full_base_ids"], 8)
            if snapshot_digest(snapshot) != before:
                raise AssertionError(f"Snapshot mutated during warmup: {name}")

            row = {
                "name": name,
                "source": sc["source"],
                "prefix_base_tokens": len(prefix_ids),
                "prefix_compressed_units": snapshot.U_P,
                "prefix_entries": snapshot.prefix_entries,
                "snapshot_build_ms": build_ms,
                "snapshot": {
                    "kv_bytes": snapshot.kv_bytes,
                    "combiner_bytes": snapshot.combiner_bytes,
                    "uncompressed_kv_bytes": snapshot.uncompressed_kv_bytes,
                    "kv_saving_fraction": 1.0 - snapshot.kv_bytes / snapshot.uncompressed_kv_bytes,
                    "initial_sha256": before,
                },
                "requests": [],
            }
            report["scenarios"].append(row)

            for i, case in enumerate(cases):
                order = ["cold", "cached_deep"] if i % 2 == 0 else ["cached_deep", "cold"]
                order.insert(i % 3, "cached_shallow")
                outputs = {}
                for arm in order:
                    print(f"{name} {case['id']} {arm} ({i + 1}/{len(cases)})", flush=True)
                    outputs[arm] = run(arm, case["full_base_ids"], budget)

                checks, failures = {}, []
                for arm in ("cached_deep", "cached_shallow"):
                    try:
                        checks[arm] = compare_results(
                            snapshot, outputs["cold"], outputs[arm], args.logits_atol, args.min_cosine
                        )
                    except AssertionError as exc:
                        checks[arm] = {"passed": False, "failure": str(exc)}
                        failures.append(f"{arm}: {exc}")

                digest = snapshot_digest(snapshot)
                if digest != before:
                    failures.append("snapshot mutated")

                req_row = {
                    "id": case["id"],
                    "execution_order": order,
                    "input_base_tokens": len(case["full_base_ids"]),
                    "equivalence": checks,
                    "snapshot_unchanged": digest == before,
                    "savings": {
                        arm: {
                            "ttft_fraction": savings(outputs["cold"]["ttft_ms"], outputs[arm]["ttft_ms"]),
                            "e2e_fraction": savings(outputs["cold"]["e2e_s"], outputs[arm]["e2e_s"]),
                            "combiner_rows_fraction": savings(
                                outputs["cold"]["combiner_rows"], outputs[arm]["combiner_rows"]
                            ),
                        }
                        for arm in ("cached_deep", "cached_shallow")
                    },
                    "arms": {arm: serializable_run(outputs[arm]) for arm in order},
                }
                row["requests"].append(req_row)
                write_report(args.output, report)
                if failures:
                    raise AssertionError(f"{case['id']}: {'; '.join(failures)}")

            row["summary"] = {}
            for arm in ("cached_deep", "cached_shallow"):
                agg = aggregate(row["requests"], arm)
                agg["amortized_ttft"] = amortized_ttft_table(
                    agg["mean_cold_ttft_ms"], build_ms, agg["mean_cached_ttft_ms"]
                )
                row["summary"][arm] = agg
            row["snapshot"]["final_sha256"] = snapshot_digest(snapshot)
            row["snapshot"]["unchanged"] = row["snapshot"]["final_sha256"] == before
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
