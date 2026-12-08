"""Screen static Zip2Zip++ seed dictionaries on fixed ID streams, using only CPU."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import hashlib
import json
from collections import Counter

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.vocab_strategy_screen import (
    GSM,
    GSM_SHA,
    HERE,
    MODEL,
    POLICIES,
    LZWCompressor,
    ReplayState,
    Tokenizer,
    answer_replay,
    check_native,
    checked_text,
    digest,
    prefill,
    reachable_answer,
)


EVAL_END = 64
GSM_SIZE = 1319
SIZES = (64, 128, 256, 512)
PREFILL_Q, DECODE_Q, STOP_POLICY = POLICIES["q1"]
assert STOP_POLICY == "none"
STOPS = (set(), set())
FIXED_FIELDS = ("prefill_new", "prefill_units")
GSM_FIELDS = (*FIXED_FIELDS, "decode_new", "decode_steps", "decode_new_before_final")
EXPECTED_FIXED = dict(prefill_new=1585, prefill_units=3555)
EXPECTED_GSM = dict(prefill_new=3176, prefill_units=3953, decode_new=2459, decode_steps=7025)


def encode_gsm(tokenizer, rows, boundary, pad):
    pairs = []
    for row in rows:
        question, answer = [tokenizer.encode(row[key], add_special_tokens=False).ids
                            for key in ("question", "answer")]
        assert all(boundary not in sequence and pad not in sequence for sequence in (question, answer))
        pairs.append((question + [boundary], answer))
    return pairs


def mine_scores(pairs, config):
    lzw_hit, ngram = Counter(), Counter()
    protected = set(config["disabled_ids"])
    base_size, span = config["initial_vocab_size"], config["max_subtokens"]
    for prompt, answer in pairs:
        units, state = prefill(prompt, config, PREFILL_Q, STOPS)
        lzw_hit.update(state.expansions[unit] for unit in units if unit >= base_size)
        transcript = []
        answer_replay(state, answer, transcript)
        lzw_hit.update(phrase for unit, _, phrase in transcript if unit >= base_size)

        for sequence in (prompt, answer):
            for start in range(len(sequence)):
                for end in range(start + 1, min(start + span, len(sequence)) + 1):
                    base = sequence[end - 1]
                    assert 0 <= base < base_size
                    if base in protected:
                        break
                    if end - start >= 2:
                        ngram[tuple(sequence[start:end])] += 1
    assert lzw_hit.keys() <= ngram.keys()
    return {"lzw_hit": lzw_hit, "ngram": ngram}


def select_seeds(ranked, k, config):
    # Insertion order is slot order. Prefixes consume the same budget as ranked phrases.
    selected = {}
    for phrase in ranked:
        missing = [phrase[:width] for width in range(2, len(phrase) + 1)
                   if phrase[:width] not in selected]
        if len(selected) + len(missing) <= k:
            selected.update(dict.fromkeys(missing))
        if len(selected) == k:
            break
    assert len(selected) == k <= config["max_codebook_size"]
    protected = set(config["disabled_ids"])
    earlier = set()
    for phrase in selected:
        assert 2 <= len(phrase) <= config["max_subtokens"] and protected.isdisjoint(phrase)
        assert all(0 <= base < config["initial_vocab_size"] for base in phrase)
        assert all(phrase[:width] in earlier for width in range(2, len(phrase)))
        earlier.add(phrase)
    return tuple(selected)


def warm_prefill(ids, config, seeds):
    sender = ReplayState(config, PREFILL_Q, STOPS)
    receiver = ReplayState(config, PREFILL_Q, STOPS)
    seed_book = dict(enumerate(seeds, sender.base_size))
    for state in (sender, receiver):
        state.expansions.update(seed_book)
        state.id_for.update((phrase, entry) for entry, phrase in seed_book.items())

    # Same sender/receiver loop as vocab_strategy_screen.prefill, with the initialized books.
    stream = [unit for base in ids for unit in sender.observe(base)]
    if sender.buffer:
        stream.append(sender.code(sender.buffer))
    expanded = [base for unit in stream for base in receiver.receive(unit)]
    assert expanded == ids
    assert (sender.expansions, sender.pending) == (receiver.expansions, receiver.pending)
    return stream, receiver


def seed_hits(units, base_size, k):
    return Counter(unit - base_size for unit in units if base_size <= unit < base_size + k)


def check_book(state, seeds):
    assert len(state.expansions) == len(state.id_for) <= state.capacity
    assert list(state.expansions) == list(range(state.base_size, state.base_size + len(state.expansions)))
    assert all(state.id_for[phrase] == entry for entry, phrase in state.expansions.items())
    assert all(state.expansions[state.base_size + slot] == phrase for slot, phrase in enumerate(seeds))
    assert all(2 <= len(phrase) <= state.span_limit and state.protected.isdisjoint(phrase)
               and (len(phrase) == 2 or phrase[:-1] in state.id_for) for phrase in state.id_for)


def replay_request(prompt, answer, config, seeds, native=None):
    if seeds:
        units, state = warm_prefill(prompt, config, seeds)
    else:
        units, state = prefill(prompt, config, PREFILL_Q, STOPS)
        check_native(prompt, units, state, native, config)
    row = dict(prefill_new=len(state.id_for) - len(seeds), prefill_units=len(units))
    prompt_hits = seed_hits(units, state.base_size, len(seeds))
    decode_hits = Counter()
    if answer is not None:
        state.threshold = DECODE_Q
        state.pending.clear()
        transcript = []
        row.update(answer_replay(state, answer, transcript))
        chosen = [unit for unit, _, _ in transcript]
        decode_hits = seed_hits(chosen, state.base_size, len(seeds))
        if native is not None:
            counts, native_chosen = reachable_answer(prompt, answer, config, native, False)
            assert chosen == native_chosen
            assert row["decode_new"] == counts["continuation_updates_including_final_receive"]
            assert row["decode_new_before_final"] == counts["continuation_updates_before_final_receive"]
        assert len(state.expansions) == len(seeds) + row["prefill_new"] + row["decode_new"]
    check_book(state, seeds)
    return row, prompt_hits, decode_hits


def evaluate(requests, config, seeds, *, gsm, native=None):
    rows, prefill_hits, decode_hits = [], Counter(), Counter()
    k = len(seeds)
    for label, prompt, answer in requests:
        row, pre_hits, dec_hits = replay_request(prompt, answer, config, seeds, native)
        prefill_hits.update(pre_hits)
        decode_hits.update(dec_hits)
        hit_slots = len(pre_hits.keys() | dec_hits.keys())
        rows.append({"index" if gsm else "id": label, "prompt_base": len(prompt), **row,
                     "answer_base": len(answer) if gsm else None,
                     "prefill_seed_hits": pre_hits.total(), "decode_seed_hits": dec_hits.total(),
                     "seed_hit_slots": hit_slots, "seed_slot_hit_fraction": hit_slots / k if k else None})

    totals = {field: sum(row[field] for row in rows) for field in (GSM_FIELDS if gsm else FIXED_FIELDS)}
    hit_slots = len(prefill_hits.keys() | decode_hits.keys())
    totals.update(prefill_seed_hits=prefill_hits.total(), decode_seed_hits=decode_hits.total(),
                  seed_hits=prefill_hits.total() + decode_hits.total(), seed_hit_slots=hit_slots,
                  seed_slot_hit_fraction=hit_slots / k if k else None)
    if gsm:
        delta = totals["decode_steps"] - EXPECTED_GSM["decode_steps"]
        totals.update(decode_steps_delta=delta, decode_steps_delta_pct=100 * delta / EXPECTED_GSM["decode_steps"],
                      mean_per_question_seed_slot_hit_fraction=(
                          sum(row["seed_hit_slots"] for row in rows) / (len(rows) * k) if k else None))
    return {"totals": totals, "rows": rows}, prefill_hits, decode_hits


def check_baseline(baseline, original):
    for group, label, expected in (("fixed", "id", EXPECTED_FIXED), ("gsm", "index", EXPECTED_GSM)):
        assert all(baseline[group]["totals"][field] == value for field, value in expected.items()), group
        for row, old in zip(baseline[group]["rows"], original[group], strict=True):
            assert row[label] == old[label], (group, row[label])
            assert row["prompt_base"] == old["prompt_base" if group == "gsm" else "base"]
            if group == "gsm":
                assert row["answer_base"] == old["answer_base"]
            for field, value in old["policies"]["q1"].items():
                if value is not None:
                    assert row[field] == value, (group, row[label], field)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, default=GSM)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing CPU samples and previous results")
    parser.add_argument("--baseline", type=Path, default=OUTPUT_DIR / "vocab_strategy_screen_results.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/warmstart_screen_results.json")
    args = parser.parse_args()
    if args.output.parent == OUTPUT_DIR:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_model(parser, args.model_dir)
    require_file(parser, args.gsm8k, "Download official GSM8K test.jsonl and pass --gsm8k.")
    require_file(parser, args.data_dir / "cpu_samples.json", "Provide original CPU samples using --data-dir.")
    require_file(parser, args.baseline, "Run vocab_strategy_screen or pass --baseline.")

    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    config = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    config["pad_token_id"] = tokenizer.token_to_id("<|endoftext|>")
    base_size = config["initial_vocab_size"]
    assert (base_size, config["max_codebook_size"], config["max_subtokens"]) == (32064, 4096, 4)
    boundary = tokenizer.token_to_id("<|end|>")
    assert boundary in config["disabled_ids"] and boundary != config["pad_token_id"]

    source = checked_text(args.gsm8k, GSM_SHA).splitlines()
    assert len(source) == GSM_SIZE
    mining_pairs = encode_gsm(tokenizer, [json.loads(line) for line in source[EVAL_END:]],
                             boundary, config["pad_token_id"])
    scores = mine_scores(mining_pairs, config)
    seed_sets = {}
    for method, counts in scores.items():
        ranked = sorted(counts, key=lambda phrase: (-counts[phrase], phrase))
        for k in SIZES:
            seeds = select_seeds(ranked, k, config)
            assert all(scores["ngram"][phrase] > 0 for phrase in seeds)
            seed_sets[method, k] = seeds

    # Read evaluation texts only after all eight seed dictionaries are fixed.
    fixed_path = args.data_dir / "cpu_samples.json"
    fixed = [(row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids, None)
             for row in json.loads(fixed_path.read_text())]
    gsm_pairs = encode_gsm(tokenizer, [json.loads(line) for line in source[:EVAL_END]],
                          boundary, config["pad_token_id"])
    gsm = [(index, prompt, answer) for index, (prompt, answer) in enumerate(gsm_pairs)]
    original = json.loads(args.baseline.read_text())
    answer_hash = digest([answer for _, _, answer in gsm])
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    fixed_hash = hashlib.sha256(fixed_path.read_bytes()).hexdigest()
    assert (config, boundary, answer_hash) == (
        original["config"], original["delimiter_id"], original["reference_answer_ids_sha256"])
    assert (tokenizer_hash, fixed_hash) == (original["tokenizer_sha256"], original["fixed_samples_sha256"])
    native = LZWCompressor(**config)
    baseline = {"fixed": evaluate(fixed, config, (), gsm=False, native=native)[0],
                "gsm": evaluate(gsm, config, (), gsm=True, native=native)[0]}
    check_baseline(baseline, original)

    runs = []
    for (method, k), seeds in seed_sets.items():
        fixed_result, fixed_hits, _ = evaluate(fixed, config, seeds, gsm=False)
        gsm_result, gsm_prefill_hits, gsm_decode_hits = evaluate(gsm, config, seeds, gsm=True)
        seed_rows = [dict(slot=slot, dynamic_id=base_size + slot, base_ids=list(phrase),
                          text=tokenizer.decode(list(phrase), skip_special_tokens=False),
                          mining_lzw_hit=scores["lzw_hit"][phrase], mining_ngram=scores["ngram"][phrase],
                          fixed_hits=fixed_hits[slot], gsm_prefill_hits=gsm_prefill_hits[slot],
                          gsm_decode_hits=gsm_decode_hits[slot],
                          gsm_hits=gsm_prefill_hits[slot] + gsm_decode_hits[slot])
                     for slot, phrase in enumerate(seeds)]
        runs.append(dict(method=method, k=k, fixed=fixed_result, gsm=gsm_result, seeds=seed_rows))

    best = min(runs, key=lambda run: (run["gsm"]["totals"]["decode_steps"],
                                     run["gsm"]["totals"]["prefill_units"], run["k"], run["method"]))
    top = sorted((seed for seed in best["seeds"] if seed["gsm_hits"]),
                 key=lambda seed: (-seed["gsm_hits"], seed["slot"]))[:15]
    result = dict(
        config=config, delimiter_id=boundary, gsm8k_sha256=GSM_SHA, reference_answer_ids_sha256=answer_hash,
        tokenizer_sha256=tokenizer_hash, fixed_samples_sha256=fixed_hash,
        training=dict(gsm_indices_inclusive=[EVAL_END, GSM_SIZE - 1], questions=len(mining_pairs),
                      candidate_counts={method: len(counts) for method, counts in scores.items()},
                      lzw_hit="Emitted dynamic units in cold q1 Prefill and installed-only longest-match Decode.",
                      ngram="Overlapping 2–4-ID windows within each question or answer, excluding disabled IDs.",
                      selection="Descending method count, then ascending base-ID tuple. Add missing prefixes in "
                                "length order before the phrase. Skip a group that would exceed K."),
        evaluation=dict(gsm_indices_inclusive=[0, EVAL_END - 1], fixed_texts=len(fixed),
                        baseline_checked_per_request_against_original_q1=True,
                        baseline_checked_against_native_codec_and_manager=True,
                        all_warm_prefills_roundtrip_and_match_books=True,
                        seed_sets_fixed_before_evaluation=True),
        metric_notes=dict(prefill_new="Online installs beyond the initial K slots.",
                          decode_new="Online installs including the final receive.",
                          decode_steps="Emitted units in greedy replay of reference answers.",
                          seed_hits="Each emitted seed ID counts once. GSM includes Prefill and Decode.",
                          seed_slot_hit_fraction="Distinct seed slots emitted at least once, divided by K. "
                                                 "Group totals use the union across requests.",
                          mean_per_question_seed_slot_hit_fraction="Arithmetic mean of per-question fractions."),
        baseline=baseline, runs=runs,
        best=dict(method=best["method"], k=best["k"],
                  rule="Fewest GSM Decode steps, then fewest GSM Prefill units, then smaller K, then method name.",
                  top_15_gsm_seed_hits=top),
    )
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Baseline and all eight warm-start replays passed. Wrote {args.output}")


if __name__ == "__main__":
    main()
