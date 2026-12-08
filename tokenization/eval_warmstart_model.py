"""Measure static ngram seeds with the formal B=1 Zip2Zip++ MPS evaluator."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
import os
import random
import re
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from zip2zip_compression import CodebookManager as RustManager
from zip2zip_compression import CompressionConfig, LZWCompressor

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.admission_probe import ProbeBook
from tokenization.run_model_eval import (DEFAULT_MODEL_DIR, GSM_REV, GSM_SHA256, TrimUpdates, gsm_cases,
                            load_model, run_case, set_arm, synchronize)


HERE = REPO_ROOT / "tokenization"
GSM_TEST = REPO_ROOT / "data/gsm8k-test.jsonl"
SEED_FILE = REPO_ROOT / "outputs/warmstart_screen_results.json"
ARMS = {"baseline_q1": 0, "warmstart_ngram_64": 64, "warmstart_ngram_128": 128}
BUDGET = 512
WARMUP_BUDGET = 4  # Same per-fixture warmup as bench_combined.py.
CASE_COUNT = 5


def load_seeds(path, model_dir, config):
    data = path.read_bytes()
    source = json.loads(data)
    valid_provenance = (
        source["gsm8k_sha256"] == GSM_SHA256
        and source["training"]["gsm_indices_inclusive"] == [64, 1318]
        and source["training"]["questions"] == 1255
        and source["evaluation"]["gsm_indices_inclusive"] == [0, 63]
        and source["evaluation"]["seed_sets_fixed_before_evaluation"] is True
        and source["tokenizer_sha256"] == hashlib.sha256(
            (model_dir / "tokenizer.json").read_bytes()).hexdigest()
        and source["config"] == config
    )
    if not valid_provenance:
        raise ValueError("Seed provenance does not match the held-out split, tokenizer or codec.")

    base = config["initial_vocab_size"]
    disabled = set(config["disabled_ids"])
    seed_sets = {0: ()}
    for k in (64, 128):
        [run] = [run for run in source["runs"] if run["method"] == "ngram" and run["k"] == k]
        if len(run["seeds"]) != k or k > config["max_codebook_size"]:
            raise ValueError(f"Invalid ngram_{k} seed count.")
        phrases = {}
        for slot, entry in enumerate(run["seeds"]):
            phrase = tuple(entry["base_ids"])
            if (entry["slot"] != slot or entry["dynamic_id"] != base + slot
                    or not 2 <= len(phrase) <= config["max_subtokens"]
                    or any(not 0 <= token < base or token in disabled for token in phrase)
                    or phrase in phrases or (len(phrase) > 2 and phrase[:-1] not in phrases)
                    or entry["mining_ngram"] <= 0):
                raise ValueError(f"Invalid ngram_{k} seed at slot {slot}.")
            phrases[phrase] = None
        seed_sets[k] = tuple(phrases)
    delimiter = source["delimiter_id"]
    if delimiter not in disabled or delimiter == config["pad_token_id"]:
        raise ValueError("Seed priming needs a disabled delimiter distinct from PAD.")
    return seed_sets, dict(file=str(path), sha256=hashlib.sha256(data).hexdigest(), delimiter_id=delimiter,
                           mining_indices_inclusive=source["training"]["gsm_indices_inclusive"],
                           tokenizer_sha256=source["tokenizer_sha256"])


class SeededCodec:
    """Initialize the native encoder and decoder via a hidden codec-only prefix."""

    def __init__(self, config, seeds, delimiter):
        self.native = LZWCompressor(**config)
        self.rust_config = CompressionConfig(**config)
        self.width = config["max_subtokens"]
        self.slots = list(range(len(seeds)))
        self.first_online = config["initial_vocab_size"] + len(self.slots)
        self.prompt_units = None
        # Shorter prefixes already exist when each seed arrives. The protected
        # delimiter commits that phrase and clears the pending buffer.
        self.prime_base = [base for phrase in seeds for base in (*phrase, delimiter)]
        self.prime_units, _, book = self.native.encode(self.prime_base)
        expected = {unit: list(phrase) for unit, phrase in enumerate(seeds, config["initial_vocab_size"])}
        if book.to_dict() != expected:
            raise ValueError("Native encoder priming did not install exactly the ordered seed book.")
        manager = self.new_manager()
        self.prime(manager)
        if any(manager.get_subtokens(unit, 0) != phrase for unit, phrase in expected.items()):
            raise ValueError("Native online manager priming differs from the seed book.")

    def new_manager(self):
        return TrimUpdates(RustManager(self.rust_config), self.width)

    def prime(self, manager):
        _, slots = manager.update_codebooks([self.prime_units])
        if slots != [self.slots]:
            raise ValueError("Native online manager did not reserve the first K slots.")

    def batch_encode(self, rows, padding, truncation):
        if len(rows) != 1 or padding != "do_not_pad" or truncation:
            raise ValueError("Expected a single unpadded, untruncated request.")
        rows, masks, books = self.native.batch_encode(
            [self.prime_base + rows[0]], padding=padding, truncation=truncation)
        prefix_size = len(self.prime_units)
        if rows[0][:prefix_size] != self.prime_units:
            raise ValueError("Codec priming changed when followed by the actual prompt.")
        self.prompt_units = rows[0][prefix_size:]
        # run_case checks the reported book size against the first real update count.
        online = {unit: phrase for unit, phrase in books[0].to_dict().items() if unit >= self.first_online}
        return [self.prompt_units], [masks[0][prefix_size:]], [ProbeBook(online)]

    def batch_decode(self, rows):
        if len(rows) != 1:
            raise ValueError("Expected one sequence for replay.")
        [(expanded, book)] = self.native.batch_decode([self.prime_units + rows[0]])
        prefix_size = len(self.prime_base)
        if expanded[:prefix_size] != self.prime_base:
            raise ValueError("Native replay changed the codec priming prefix.")
        return [(expanded[prefix_size:], book)]


class SeedWeights:
    """Combine both heads once and install their rows after generate resets its state."""

    def __init__(self, model, seeds, codec):
        manager = model.codebook_manager
        self.manager = manager
        self.codec = codec
        self.k = len(seeds)
        embedding = model.base_model.get_input_embeddings()
        head = model.base_model.get_output_embeddings()
        device = embedding.weight.device
        pad = manager.pad_token_id
        padded = [list(phrase) + [pad] * (manager.max_subtokens - len(phrase)) for phrase in seeds]

        synchronize(device)
        start = perf_counter()
        rows = torch.tensor([padded], dtype=torch.long, device=device)
        self.input_rows = embedding.encoder_fn(rows, embedding.weight, pad)
        self.output_rows = head.encoder_fn(rows, head.weight, pad)
        self.spans = torch.tensor([list(map(len, seeds))], dtype=torch.long, device=device)
        synchronize(device)
        self.precompute_ms = (perf_counter() - start) * 1000
        expected = (1, self.k, manager.embedding_dim)
        for weights, layer in ((self.input_rows, embedding), (self.output_rows, head)):
            if (weights.shape != expected or weights.dtype != layer.weight.dtype
                    or weights.device != layer.weight.device or not torch.isfinite(weights).all().item()):
                raise ValueError("Invalid seed vectors from a model combiner.")

    def install(self, batch_size, codebooks=None):
        if batch_size != 1 or codebooks is not None:
            raise ValueError("Expected one fresh unpadded request.")
        manager = self.manager
        # Only the Rust dictionary sees this prefix. Torch positions, KV, and
        # trim update tensors start at the real prompt.
        self.codec.prime(manager.internal_codebook_manager)
        capacity = manager.max_codebook_size
        shape = (batch_size, capacity, manager.embedding_dim)
        # These writes target the same dynamic weights consumed by HyperEmbedding
        # and HyperLinear. Online updates are emitted starting at slot K.
        manager.hyper_embedding_weight_cache = self.input_rows.new_zeros(shape)
        manager.hyper_linear_weight_cache = self.output_rows.new_zeros(shape)
        manager.hyper_embedding_weight_cache[:, :self.k].copy_(self.input_rows)
        manager.hyper_linear_weight_cache[:, :self.k].copy_(self.output_rows)
        manager.hyper_token_spans = self.spans.new_zeros((batch_size, capacity))
        manager.hyper_token_spans[:, :self.k].copy_(self.spans)


NUMBER = r"(?<![\w.,])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d,])"
NUMBER_RE = re.compile(NUMBER)
EXPLICIT_NUMBER = re.compile(
    r"[\s$*\\:+]*(" + NUMBER + r")")
MARKER_RE = re.compile(r"####|\\(?:boxed|fbox)\s*\{")
ANSWER_CUE_RE = re.compile(
    r"\b(?:the\s+)?(?:final\s+answer|answer)\s*(?:is\b|=|:)", re.IGNORECASE)


def extract_answer(text):
    """Use explicit answers first, then answer cues, then a last-number fallback."""
    for pattern, method in ((MARKER_RE, "explicit_marker"), (ANSWER_CUE_RE, "answer_cue")):
        for marker in reversed(list(pattern.finditer(text))):
            match = EXPLICIT_NUMBER.match(text, marker.end())
            if match:
                return parse_number(match[1]), method, text[marker.start():match.end()]
    # Calculator annotations within a line are intermediate arithmetic.
    clean = re.sub(r"<<[^>]*>>", "", text)
    numbers = list(NUMBER_RE.finditer(clean))
    if numbers:
        match = numbers[-1]
        line = clean.splitlines()
        evidence = next((part.strip() for part in reversed(line) if NUMBER_RE.search(part)), match[0])
        return parse_number(match[0]), "last_number", evidence[-240:]
    return None, "missing", None


def parse_number(text):
    return Decimal(text.replace(",", "").replace("−", "-"))


def json_number(number):
    if number is None:
        return None
    return int(number) if number == number.to_integral_value() else float(number)


def seed_hits(units, seed_rows, base):
    counts = Counter(unit - base for unit in units if base <= unit < base + len(seed_rows))
    return [dict(**seed_rows[slot], count=count) for slot, count in sorted(counts.items())]


def measured_row(result, arm, codec, seed_rows, base):
    decode_hits = seed_hits(result["output_units"], seed_rows, base)
    prefill_hits = seed_hits(codec.prompt_units, seed_rows, base) if seed_rows else []
    model_answer, extraction, evidence = extract_answer(result["text"])
    gold = parse_number(result["gold"])
    steps = len(result["output_units"])
    expanded = result["output_base_actual"]
    return dict(result, arm=arm, gold_answer=json_number(gold), model_answer=json_number(model_answer),
                correct=(model_answer == gold), answer_extraction=extraction, answer_evidence=evidence,
                answer_summary=result["text"][-320:], e2e_s=result["e2e_ms"] / 1000,
                decode_steps=steps, expanded_base_tokens=expanded, base_tokens_per_step=expanded / steps,
                prefill_seed_hits=sum(row["count"] for row in prefill_hits), prefill_seed_words=prefill_hits,
                decode_seed_hits=sum(row["count"] for row in decode_hits), decode_seed_words=decode_hits)


def summarize(rows):
    summary = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary[arm] = dict(
            questions=len(group),
            **{f"mean_{field}": mean(row[field] for row in group)
               for field in ("ttft_ms", "e2e_s", "decode_steps", "expanded_base_tokens")},
            **{f"total_{field}": sum(row[field] for row in group)
               for field in ("decode_steps", "expanded_base_tokens", "prefill_seed_hits", "decode_seed_hits")},
            correct=sum(row["correct"] for row in group))
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gsm8k", type=Path, default=GSM_TEST, help="Official GSM8K test.jsonl")
    parser.add_argument("--seed-file", type=Path, default=OUTPUT_DIR / "warmstart_screen_results.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/warmstart_model_pilot.json")
    args = parser.parse_args()
    if args.output.parent == OUTPUT_DIR:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_model(parser, args.model_dir)
    require_file(parser, args.seed_file, "Provide the warmstart screening result with --seed-file.")
    if args.output.exists():
        parser.error("Choose a new --output path.")
    if not torch.backends.mps.is_available():
        raise SystemExit("Apple MPS is unavailable in this process. The pilot requires native MPS BF16.")

    path = args.model_dir.resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    compression = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    config = dict(compression, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    seeds, provenance = load_seeds(args.seed_file, path, config)
    cases = gsm_cases(args.gsm8k, 0, CASE_COUNT)
    print("Loading formal model on MPS BF16.", flush=True)
    model, env = load_model(path, device="mps", dtype="bfloat16")
    env.update(tokenizers_version=version("tokenizers"),
               mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
               mps_fast_math=os.getenv("PYTORCH_MPS_FAST_MATH"),
               rayon_num_threads=os.getenv("RAYON_NUM_THREADS"),
               tokenizers_parallelism=os.getenv("TOKENIZERS_PARALLELISM"))
    manager = model.codebook_manager
    base = manager.initial_vocab_size
    if (manager.pad_token_id != config["pad_token_id"] or base != config["initial_vocab_size"]
            or env["device"] != "mps:0" or env["dtype"] != "bfloat16"):
        raise ValueError("Loaded model does not match the expected device, dtype or codec.")

    codecs = {k: SeededCodec(config, seeds[k], provenance["delimiter_id"]) for k in seeds if k}
    caches = {k: SeedWeights(model, seeds[k], codec) for k, codec in codecs.items()}
    seed_rows = {
        k: [dict(slot=slot, dynamic_id=base + slot, base_ids=list(phrase),
                 text=tok.decode(list(phrase), skip_special_tokens=False, clean_up_tokenization_spaces=False))
            for slot, phrase in enumerate(phrases)]
        for k, phrases in seeds.items()
    }
    precompute_ms = {arm: caches[k].precompute_ms if k else 0.0 for arm, k in ARMS.items()}
    print(f"One-time seed precompute (ms) {precompute_ms}", flush=True)

    def run(arm, case, budget):
        k = ARMS[arm]
        if k:
            manager.reset()
            codec = codecs[k]
            manager.internal_codebook_manager = codec.new_manager()
            with patch.object(manager, "init_codebooks_and_hyper_weight_cache", caches[k].install):
                result = run_case(model, codec, tok, case, budget)
        else:
            codec = set_arm(model, compression, "trim")
            result = run_case(model, codec, tok, case, budget)
        return result, codec

    arm_order = list(ARMS)
    for case in cases:
        for arm in arm_order:
            run(arm, case, WARMUP_BUDGET)
        print(f"Warmed all arms for {case['id']}.", flush=True)

    # Match the paired ordering rule in bench_combined.py.
    rng = random.Random(667)
    rng.shuffle(arm_order)
    rng.shuffle(cases)
    rows = []
    for index, case in enumerate(cases):
        shift = index % len(arm_order)
        for arm in arm_order[shift:] + arm_order[:shift]:
            print(f"Measuring {case['id']} / {arm}.", flush=True)
            result, codec = run(arm, case, BUDGET)
            row = measured_row(result, arm, codec, seed_rows[ARMS[arm]], base)
            rows.append(row)
            print(f"  {row['e2e_s']:.2f} s, {row['decode_steps']} steps, "
                  f"{row['decode_seed_hits']} seed hits, answer={row['model_answer']}", flush=True)

    report = dict(
        environment=env, compression=config, batch=1, trim=True, greedy=True,
        expanded_budget=BUDGET, measured_rounds=1, warmup_rounds=1,
        warmup_expanded_budget=WARMUP_BUDGET, question_indices=list(range(CASE_COUNT)),
        ordering_seed=667, gsm_revision=GSM_REV, gsm8k_sha256=GSM_SHA256,
        seed_source=provenance, seed_precompute_ms=precompute_ms,
        arms={arm: dict(k=k, seeds=seed_rows[k]) for arm, k in ARMS.items()},
        metric_notes=dict(
            ttft_ms="Template start through first emitted unit expansion and MPS sync.",
            e2e_s="Template start through budgeted text decoding and MPS sync.",
            seed_precompute_ms="One input and one output combiner call per seed set, timed separately. "
                               "Request timings include installing the cached rows and spans.",
            codec_priming="The native sender, online manager and replay decoder install seeds through "
                          "a codec-only prefix. Timings include the sender and manager priming. "
                          "The model sees only the actual request IDs.",
            decode_steps="All greedy emitted unit IDs, including the first and any EOS.",
            expanded_base_tokens="All IDs in emitted units, including any EOS and the atomic final span. "
                                 "Text and scoring use the first 512 expanded IDs.",
            answer_extraction="Last numeric explicit marker or box, then numeric answer cue, "
                              "then last numeric value outside calculator annotations."),
        summary=summarize(rows), measurements=rows)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
