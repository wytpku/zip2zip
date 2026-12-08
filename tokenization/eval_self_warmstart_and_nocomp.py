"""Compare self-sampled Zip2Zip++ seeds and direct base-token inference."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
import random
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.eval_warmstart_model import (
    BUDGET, CASE_COUNT, GSM_TEST, HERE, WARMUP_BUDGET, SeededCodec, SeedWeights, measured_row,
)
from tokenization.run_model_eval import (
    DEFAULT_MODEL_DIR, GSM_REV, GSM_SHA256, base_ids, gsm_cases, load_model, render,
    run_case, set_arm, synchronize, tiny_model,
)
from tokenization.screen_warmstart import select_seeds


ARMS = {"no_compression": 0, "self_ngram_64": 64, "self_ngram_128": 128}
SHARDS = (
    ("gsm-pilot-64-65-shards", range(64, 66)),
    ("gsm-smoke-66-79-shards", range(66, 80)),
    ("gsm-confirm-shards", range(80, 93)),
)
PRIOR_PILOT = REPO_ROOT / "outputs/warmstart_model_pilot.json"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/self_warmstart_nocomp_pilot.json"
BASE_VOCAB = 32064
DELIMITER = 32007  # Phi's <|end|>, protected by the native codec.
ORDER_SEED = 667
TINY_BUDGET = 8


def load_self_outputs(source_dir, compression):
    """Read one completed native-equivalent q1 measurement per mining question."""
    outputs = []
    for directory, indices in SHARDS:
        for index in indices:
            relative = f"{directory}/gsm-{index:04d}-{index:04d}.jsonl"
            path = source_dir / relative
            if not path.is_file():
                raise SystemExit(f"Experiment shard not found: {path}. Provide the original shards with --shards-dir.")
            with path.open(encoding="utf-8") as stream:
                header = json.loads(next(stream))
                rows = [(line, json.loads(raw)) for line, raw in enumerate(stream, 2)]
            case = f"gsm8k/test/{index}"
            if (header.get("kind") != "config" or header.get("case_ids") != [case]
                    or header.get("gsm_file_sha256") != GSM_SHA256
                    or header.get("gsm_source_revision") != GSM_REV
                    or header.get("compression") != compression
                    or header.get("expanded_budget") != BUDGET):
                raise ValueError(f"Unexpected GSM8K shard provenance in {path}")
            native_verified = any(
                row.get("kind") == "verification" and row.get("case") == case
                and row.get("candidate") == "q1ref" and row.get("passed") is True
                and all(row.get("checks", {}).get(key) is True
                        for key in ("text", "expanded_output_ids"))
                for _, row in rows
            )
            chosen = [(line, row) for line, row in rows
                      if row.get("kind") == "measurement" and row.get("case") == case
                      and row.get("metric") == "gsm8k" and row.get("arm") == "q1ref"
                      and row.get("repeat") == 0]
            if len(chosen) != 1 or not native_verified:
                raise ValueError(f"Expected one verified q1ref repeat=0 measurement for {case} in {path}")
            line, row = chosen[0]
            generated = row.get("text")
            if not isinstance(generated, str) or not generated.strip():
                raise ValueError(f"Missing generated text at {path}:{line}")
            outputs.append((generated, dict(case=case, question_index=index, file=relative, line=line,
                                            arm="q1ref", repeat=0,
                                            text_sha256=hashlib.sha256(generated.encode()).hexdigest())))
    return outputs


def ngram_counts(sequences, config):
    """Count overlapping contiguous ngrams within a completion."""
    counts = Counter()
    disabled = set(config["disabled_ids"])
    base = config["initial_vocab_size"]
    for ids in sequences:
        if any(not 0 <= token < base for token in ids):
            raise ValueError("The completion tokenizer returned a non-base token.")
        for start in range(len(ids)):
            for end in range(start, min(start + config["max_subtokens"], len(ids))):
                if ids[end] in disabled:
                    break
                if end > start:
                    counts[tuple(ids[start:end + 1])] += 1
    return counts


def build_seeds(counts, k, config):
    ranked = sorted(counts, key=lambda phrase: (-counts[phrase], phrase))
    return select_seeds(ranked, k, config)


@torch.inference_mode()
def run_no_compression(model, tokenizer, case, budget):
    """Run the unchanged Phi decoder with only its base embedding and head weights."""
    causal_lm = model.base_model
    decoder = causal_lm.model
    embedding = causal_lm.get_input_embeddings()
    head = causal_lm.get_output_embeddings()
    device = embedding.weight.device
    base = model.zip2zip_config.compression.initial_vocab_size
    if base != BASE_VOCAB or min(embedding.num_embeddings, head.out_features) < base:
        raise ValueError("Expected the Phi base embedding and output head to cover [0, 32064).")
    eos = causal_lm.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if budget < 1 or any(token is None or not 0 <= token < base for token in eos_ids):
        raise ValueError("Expected a positive budget and base-vocabulary EOS IDs.")
    input_weight = embedding.weight[:base]
    head_weight = head.weight[:base]
    head_bias = None if head.bias is None else head.bias[:base]

    synchronize(device)
    start = perf_counter()
    raw = render(tokenizer, case["prompt"]) if case.get("template", True) else case["prompt"]
    rendered = perf_counter()
    source = base_ids(tokenizer, raw)
    encoded = perf_counter()
    if not source or any(not 0 <= token < base for token in source):
        raise ValueError("The uncompressed prompt must contain only base IDs.")
    current_ids = torch.tensor([source], dtype=torch.long, device=device)
    positions = torch.arange(len(source) + budget - 1, device=device)
    current_positions = positions[:len(source)]
    emitted = []
    cache = None
    for step in range(budget):
        # Phi3Model accepts inputs_embeds directly. This skips HyperEmbedding
        # and the Zip2Zip generate hook that would prepare/update the dictionary.
        output = decoder(
            inputs_embeds=F.embedding(current_ids, input_weight, padding_idx=embedding.padding_idx),
            position_ids=current_positions.unsqueeze(0), cache_position=current_positions,
            past_key_values=cache, use_cache=True,
        )
        cache = output.past_key_values
        # Project the latest hidden state directly, without HyperLinear's dynamic logits.
        logits = F.linear(output.last_hidden_state[:, -1:, :], head_weight, head_bias)
        current_ids = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
        token = current_ids.item()
        emitted.append(token)
        if step == 0:
            synchronize(device)
            first_ready = perf_counter()
        if token in eos_ids:
            break
        offset = len(source) + step
        current_positions = positions[offset:offset + 1]
    decoded = tokenizer.decode(emitted, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    synchronize(device)
    end = perf_counter()

    count = len(emitted)
    input_ids_hash = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    return dict(case=case["id"], metric=case["metric"], gold=case["answer"], text=decoded,
                input_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                input_base_sha256=input_ids_hash, input_units_sha256=input_ids_hash,
                input_base=len(source), input_units=len(source), input_entries=0,
                prefill_encoder_rows_per_side=0, actual_updates_by_forward=[0] * count,
                encoder_rows_per_side_by_forward=[0] * count, output_units=emitted,
                expanded_output_ids=emitted, output_base_actual=count, output_base_scored=count,
                overshoot=0, stop="eos" if emitted[-1] in eos_ids else "expanded_budget",
                first_is_eos=emitted[0] in eos_ids, template_ms=(rendered - start) * 1000,
                base_tokenizer_ms=(encoded - rendered) * 1000, prompt_codec_ms=0.0,
                ttft_ms=(first_ready - start) * 1000, e2e_ms=(end - start) * 1000)


def summarize(rows, arms):
    summary = {}
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        summary[arm] = dict(
            questions=len(group),
            **{f"mean_{field}": mean(row[field] for row in group)
               for field in ("ttft_ms", "e2e_s", "decode_steps", "expanded_base_tokens")},
            **{f"total_{field}": sum(row[field] for row in group)
               for field in ("decode_steps", "expanded_base_tokens", "prefill_seed_hits", "decode_seed_hits")},
            correct=sum(row["correct"] for row in group))
    return summary


def load_prior_baseline(config, tokenizer_sha256, prior_pilot):
    data = prior_pilot.read_bytes()
    prior = json.loads(data)
    protocol = dict(batch=1, trim=True, greedy=True, expanded_budget=BUDGET, measured_rounds=1,
                    warmup_rounds=1, warmup_expanded_budget=WARMUP_BUDGET,
                    question_indices=list(range(CASE_COUNT)), gsm8k_sha256=GSM_SHA256,
                    gsm_revision=GSM_REV, compression=config)
    env = prior["environment"]
    if (any(prior.get(key) != value for key, value in protocol.items())
            or prior["seed_source"]["tokenizer_sha256"] != tokenizer_sha256
            or (env["device"], env["dtype"], env["attention_backend"], env["position_mode"])
            != ("mps:0", "bfloat16", "eager", "base_token_end")):
        raise ValueError(f"Historical baseline protocol differs from the current pilot: {prior_pilot}")
    return dict(file=str(prior_pilot), sha256=hashlib.sha256(data).hexdigest(),
                environment=env, summary=prior["summary"]["baseline_q1"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gsm8k", type=Path, default=GSM_TEST, help="Official GSM8K test.jsonl")
    parser.add_argument("--shards-dir", type=Path, default=DATA_DIR / "experiment-results", help="Directory containing GSM8K experiment shards")
    parser.add_argument("--prior-pilot", type=Path, default=OUTPUT_DIR / "warmstart_model_pilot.json")
    parser.add_argument("--output", type=Path, help=f"New JSON file (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--include-baseline", action="store_true", help="Measure baseline_q1 in this run.")
    parser.add_argument("--tiny-check", action="store_true", help="Use a random CPU Phi model and an 8-ID budget.")
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    if not args.tiny_check:
        require_file(parser, args.prior_pilot, "Provide the earlier pilot result with --prior-pilot.")
    if args.output is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.tiny_check and args.output is None:
        parser.error("--tiny-check requires an explicit --output for the CPU results.")
    output_path = args.output or DEFAULT_OUTPUT
    if output_path.exists():
        parser.error("Choose a new --output path.")
    if not args.tiny_check and not torch.backends.mps.is_available():
        parser.error("Apple MPS is unavailable. Use --tiny-check for a CPU plumbing test.")

    path = args.model_dir.resolve()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    compression = json.loads((path / "zip2zip_config.json").read_text(encoding="utf-8"))["compression"]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    config = dict(compression, pad_token_id=pad)
    base = config["initial_vocab_size"]
    if (base, config["max_codebook_size"], config["max_subtokens"]) != (BASE_VOCAB, 4096, 4):
        raise ValueError("Expected the project's Phi-3.5 Zip2Zip++ codec.")
    if DELIMITER not in config["disabled_ids"] or DELIMITER == pad:
        raise ValueError("Codec priming needs a protected non-pad delimiter.")
    tokenizer_sha = hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest()

    # Fix the seed book before loading any evaluation cases or starting the model.
    sources = load_self_outputs(args.shards_dir, compression)
    encoded_sources = [(base_ids(tokenizer, generated), origin) for generated, origin in sources]
    counts = ngram_counts((ids for ids, _ in encoded_sources), config)
    seeds = {k: build_seeds(counts, k, config) for k in ARMS.values() if k}
    seed_rows = {0: []}
    for k, phrases in seeds.items():
        seed_rows[k] = [
            dict(slot=slot, dynamic_id=base + slot, base_ids=list(phrase), frequency=counts[phrase],
                 text=tokenizer.decode(phrase, skip_special_tokens=False, clean_up_tokenization_spaces=False))
            for slot, phrase in enumerate(phrases)
        ]
    provenance = dict(
        directory=str(args.shards_dir), mining_indices_inclusive=[64, 92], questions=len(sources),
        sources=[dict(origin, retokenized_base_tokens=len(ids)) for ids, origin in encoded_sources],
        tokenizer_sha256=tokenizer_sha, delimiter_id=DELIMITER, seed_sets_fixed_before_evaluation=True,
        ngram="Retokenized generated text only, with no added special tokens. Disabled IDs break windows.",
        selection="Count descending, then base ID tuple ascending. Insert missing prefixes shortest-first "
                  "within the same K-slot budget.",
    )

    historical = None if args.tiny_check else load_prior_baseline(config, tokenizer_sha, args.prior_pilot)
    cases = gsm_cases(args.gsm8k, 0, CASE_COUNT)
    budget = TINY_BUDGET if args.tiny_check else BUDGET
    arms = dict(ARMS)
    if args.include_baseline:
        arms["baseline_q1"] = 0
    if args.tiny_check:
        print("Loading one-layer random Phi3 on CPU.", flush=True)
        model = tiny_model(path)
        env = dict(device="cpu", dtype="float32", weights="random one-layer Phi3", model_dir=str(path))
    else:
        print("Loading formal model on MPS BF16.", flush=True)
        model, env = load_model(path, device="mps", dtype="bfloat16")
        if (env["device"], env["dtype"]) != ("mps:0", "bfloat16"):
            raise ValueError("Expected the formal MPS BF16 model.")
    env.update(tokenizers_version=version("tokenizers"),
               mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
               mps_fast_math=os.getenv("PYTORCH_MPS_FAST_MATH"),
               rayon_num_threads=os.getenv("RAYON_NUM_THREADS"),
               tokenizers_parallelism=os.getenv("TOKENIZERS_PARALLELISM"))

    manager = model.codebook_manager
    if ((manager.initial_vocab_size, manager.pad_token_id) != (base, pad)
            or not model.uses_base_token_positions):
        raise ValueError("Loaded model does not match the tokenizer or base_token_end position mode.")
    codecs = {k: SeededCodec(config, phrases, DELIMITER) for k, phrases in seeds.items()}
    weights = {k: SeedWeights(model, seeds[k], codec) for k, codec in codecs.items()}

    def run(arm, case, limit):
        if arm == "no_compression":
            return run_no_compression(model, tokenizer, case, limit), None
        k = arms[arm]
        if k == 0:
            codec = set_arm(model, compression, "trim")
            return run_case(model, codec, tokenizer, case, limit), codec
        codec = codecs[k]
        manager.reset()
        manager.internal_codebook_manager = codec.new_manager()
        with patch.object(manager, "init_codebooks_and_hyper_weight_cache", weights[k].install):
            return run_case(model, codec, tokenizer, case, limit), codec

    arm_order = list(arms)
    for case in cases:
        for arm in arm_order:
            run(arm, case, WARMUP_BUDGET)
        print(f"Warmed all arms for {case['id']}.", flush=True)
    rng = random.Random(ORDER_SEED)
    rng.shuffle(arm_order)
    rng.shuffle(cases)
    rows = []
    for index, case in enumerate(cases):
        shift = index % len(arm_order)
        for arm in arm_order[shift:] + arm_order[:shift]:
            print(f"Measuring {case['id']} / {arm}.", flush=True)
            result, codec = run(arm, case, budget)
            row = measured_row(result, arm, codec, seed_rows[arms[arm]], base)
            rows.append(row)
            print(f"  {row['e2e_s']:.2f} s, {row['decode_steps']} steps, "
                  f"{row['decode_seed_hits']} seed hits, answer={row['model_answer']}", flush=True)

    summary = summarize(rows, arms)
    if historical is not None and "baseline_q1" not in arms:
        summary["baseline_q1"] = historical["summary"]
    report = dict(
        environment=env, evaluation_mode="cpu_tiny_check" if args.tiny_check else "mps_pilot",
        compression=config, batch=1, trim=True, greedy=True, expanded_budget=budget,
        measured_rounds=1, warmup_rounds=1, warmup_expanded_budget=WARMUP_BUDGET,
        question_indices=list(range(CASE_COUNT)), ordering_seed=ORDER_SEED,
        gsm_revision=GSM_REV, gsm8k_sha256=GSM_SHA256, seed_source=provenance,
        seed_precompute_ms={arm: weights[k].precompute_ms if k else 0.0 for arm, k in arms.items()},
        arms={arm: dict(k=k, seeds=seed_rows[k],
                        codec="base_tokens" if arm == "no_compression" else "native_lzw_trim")
              for arm, k in arms.items()},
        historical_baseline_q1=historical, summary=summary, measurements=rows,
        metric_notes=dict(
            ttft_ms="Template start through first emitted token or unit expansion and device sync.",
            e2e_s="Template start through budgeted text decoding and device sync.",
            seed_precompute_ms="One input and one output combiner call per seed set, timed separately. "
                               "Request timings include installing the cached rows and spans.",
            decode_steps="Greedy emitted IDs including the first and any EOS. Base IDs for no_compression.",
            expanded_base_tokens="All IDs in emitted units, including any EOS and the atomic final span. "
                                 "Text and scoring use at most expanded_budget IDs.",
            answer_extraction="Last numeric explicit marker or box, then numeric answer cue, "
                              "then last numeric value outside calculator annotations.",
        ),
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with output_path.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(output_path.resolve())


if __name__ == "__main__":
    main()
