"""Check Phi IDs using mtc-inc-bpe's published Python reference and rule conversion."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import hashlib
import json
from importlib.metadata import version
import runpy
import subprocess
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

HERE = REPO_ROOT / "tokenization"
from runtime.request_state_setup import DEFAULT_MODEL_DIR
from tokenization.paths import DATA_DIR, require_file

EXPORT = DEFAULT_MODEL_DIR
AUTHOR_COMMIT = "6fcbe980ebb77c0e840169eefe9a368fae547bab"
HELPER_SHA256 = "1442a6a51bb8ec3741bc43b14bbb9978b0dbcfac5fbf37eec85563a3270ebe12"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def boundary_cases(added):
    texts = [
        "", " ", "\t\n", "  red", "red cat", "red", " cat", "red  cat",
        "red\tcat", "red\ncat", "red\r\ncat", "a<|end|>b", "red<|endoftext|>cat",
        "<|user|>中文123<|end|>", "<unk></s><s>", "<0xE4>", "１２３１２３", "١٢٣١٢٣",
        "中文english🙂🧑🏽‍🎓", "a\u0301", "á", "\u200d", "a\x00b", "▁red▁cat",
        "🇨🇳", "一二三", "\u00a0\u3000、", "A" * 500, " " * 33 + "()\n",
    ]
    return [(f"edge{i}", s) for i, s in enumerate(texts)] + [
        (f"added{token['id']}", "x " + token["content"] + " y") for token in added
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools-dir", type=Path, required=True, help="mtc-inc-bpe v0.9.2 tools directory")
    parser.add_argument("--tokenizer", type=Path, default=EXPORT / "tokenizer.json")
    parser.add_argument("--samples", type=Path, default=DATA_DIR / "cpu_samples.json")
    parser.add_argument("--output", type=Path, required=True, help="new JSON output file")
    args = parser.parse_args()
    require_file(parser, args.tokenizer, "Download the model tokenizer and pass --tokenizer or set ZIP2ZIP_MODEL_DIR.")
    require_file(parser, args.samples, "Provide the original fixed samples with --samples.")
    require_file(parser, args.tools_dir / "properize.py", "Provide the expected mtc-inc-bpe tools with --tools-dir.")

    helper = args.tools_dir / "properize.py"
    if sha256(helper.read_bytes()) != HELPER_SHA256:
        raise ValueError(f"Expected tools/properize.py from mtc-inc-bpe commit {AUTHOR_COMMIT}")
    official = runpy.run_path(str(helper))
    rules = official["rules_from_merges"]
    naive = official["bpe_naive"]
    original = Tokenizer.from_file(str(args.tokenizer))
    config = json.loads(original.to_str())
    vocab = config["model"]["vocab"]
    original_rules = rules(vocab, config["model"]["merges"])

    with TemporaryDirectory(prefix="flashzip-bpe-") as temp:
        converted = Path(temp) / "properized.json"
        subprocess.run([sys.executable, "-B", str(helper), str(args.tokenizer), str(converted)], check=True)
        properized = Tokenizer.from_file(str(converted))
        proper_config = json.loads(properized.to_str())
    proper_rules = rules(vocab, proper_config["model"]["merges"])

    # Retain HF's added-token matching, normalization and byte fallback at the input boundary.
    config["model"]["merges"] = []
    atomizer = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
    fixed = [(row["id"], row["text"]) for row in json.loads(args.samples.read_bytes())]
    groups = {}
    for group, cases in (("fixed", fixed), ("boundary", boundary_cases(config["added_tokens"]))):
        records = []
        for name, text in cases:
            expected = original.encode(text, add_special_tokens=False).ids
            atoms = atomizer.encode(text, add_special_tokens=False).ids
            candidates = {
                "hf_properized": properized.encode(text, add_special_tokens=False).ids,
                "author_naive_original": naive(original_rules, atoms.copy(), return_seq=True),
                "author_naive_properized": naive(proper_rules, atoms.copy(), return_seq=True),
            }
            for method, actual in candidates.items():
                if expected != actual:
                    raise ValueError(f"ID mismatch in {group}/{name} for {method}:\n{actual}\n{expected}")
            records.append((name, expected))
        groups[group] = {
            "samples": len(records), "base_ids": sum(len(ids) for _, ids in records),
            "named_id_lists_sha256": sha256(json.dumps(records, separators=(",", ":")).encode()),
        }
    result = {
        "check": "Full ID array equality against HF for each input; Python reference and properized rules",
        "incremental_rust_core_executed": False,
        "source": f"https://github.com/ModelTC/mtc-inc-bpe/blob/{AUTHOR_COMMIT}/tools/properize.py",
        "helper_sha256": HELPER_SHA256, "tokenizer_sha256": sha256(args.tokenizer.read_bytes()),
        "fixed_samples_sha256": sha256(args.samples.read_bytes()),
        "tokenizers": version("tokenizers"), "networkx": version("networkx"),
        "vocab_pieces": len(vocab), "original_rules": len(original_rules),
        "properized_rules": len(proper_rules), "verified_groups": groups,
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
