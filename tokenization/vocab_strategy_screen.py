"""CPU-only Zip2Zip++ vocabulary screen over fixed token streams."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import hashlib
import json
from collections import Counter

from tokenizers import Tokenizer
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.admission_probe import AdmissionState, HERE, MODEL
from tokenization.holdout_probe import GSM_SHA, checked_text, reachable_answer


GSM = REPO_ROOT / "data/gsm8k-test.jsonl"
FIELDS = ("prefill_new", "prefill_units", "decode_new", "decode_steps")
POLICIES = {
    "q1": (1, 1, "none"),
    "q2": (2, 2, "none"),
    "q2_q1": (2, 1, "none"),
    "q1_q2": (1, 2, "none"),
    "newline_template": (1, 1, "newline_template"),
    "sentence_end": (1, 1, "sentence_end"),
    "common_punct": (1, 1, "common_punct"),
}


class ReplayState(AdmissionState):
    def __init__(self, config, threshold, stops, eviction=None):
        super().__init__(config, threshold)
        self.left_stops, self.right_stops = stops
        self.eviction = eviction
        self.children = Counter()
        self.hits = Counter()
        self.last_use = {}
        self.versions = Counter()
        self.stats = Counter()
        self.clock = 0
        self.incoming = ()

    def record_miss(self, extension):
        if extension[-2] in self.left_stops or extension[-1] in self.right_stops:
            self.stats["boundary_rejections"] += 1
            return
        if not self.eviction:
            before = len(self.id_for)
            super().record_miss(extension)
            if len(self.id_for) > before:
                self.last_use[self.id_for[extension]] = self.clock
            return

        parent = extension[:-1]
        if len(parent) > 1 and parent not in self.id_for:
            self.stats["missing_parent_rejections"] += 1
            return
        entry = self.base_size + len(self.id_for)
        if len(self.id_for) == self.capacity:
            pinned = (parent, self.incoming)
            candidates = (slot for slot, phrase in self.expansions.items()
                          if not self.children[phrase] and phrase not in pinned)
            entry = min(candidates, key=self.eviction_key, default=None)
            if entry is None:
                self.stats["no_victim"] += 1
                return
            victim = self.expansions.pop(entry)
            del self.id_for[victim]
            if len(victim) > 2:
                self.children[victim[:-1]] -= 1
            self.stats["evictions"] += 1
            self.stats["zero_hit_evictions"] += self.hits[entry] == 0
        self.id_for[extension] = entry
        self.expansions[entry] = extension
        if len(parent) > 1:
            self.children[parent] += 1
        self.hits[entry] = 0
        self.last_use[entry] = self.clock
        self.versions[entry] += 1
        self.stats["installs"] += 1

    def eviction_key(self, entry):
        return (self.eviction == "zero_first" and self.hits[entry] > 0,
                self.last_use[entry], entry)

    def enable_eviction(self, policy, prefill_units):
        self.eviction = policy
        for index, unit in enumerate(prefill_units, 1):
            if unit >= self.base_size:
                self.hits[unit] += 1
                self.last_use[unit] = index
        self.clock = len(prefill_units)
        for extension, entry in self.id_for.items():
            if len(extension) > 2:
                assert extension[:-1] in self.id_for
                self.children[extension[:-1]] += 1
            self.last_use.setdefault(entry, 0)
        self.check_book()

    def check_book(self):
        assert len(self.id_for) == len(self.expansions) <= self.capacity
        assert all(self.expansions[entry] == phrase for phrase, entry in self.id_for.items())
        prefixes = Counter(phrase[:-1] for phrase in self.id_for if len(phrase) > 2)
        assert prefixes == +self.children and prefixes.keys() <= self.id_for.keys()

    def receive(self, unit):
        if self.threshold == 2:
            return super().receive(unit)
        self.clock += 1
        if unit in self.protected:
            self.buffer = ()
            return (unit,)
        if unit < self.base_size:
            phrase = (unit,)
        elif unit in self.expansions:
            phrase = self.expansions[unit]
        elif len(self.buffer) == self.span_limit:
            assert not self.eviction
            phrase = self.buffer
        else:
            assert not self.eviction and self.buffer
            assert unit == self.base_size + len(self.id_for)
            self.buffer += self.buffer[:1]
            self.record_miss(self.buffer)
            assert self.expansions[unit] == self.buffer
            return self.buffer

        if self.eviction and unit >= self.base_size:
            self.hits[unit] += 1
            self.last_use[unit] = self.clock
        if len(self.id_for) == self.capacity and not self.eviction:
            self.buffer = ()
        elif not self.buffer or len(self.buffer) == self.span_limit:
            self.buffer = phrase
        else:
            self.incoming = phrase
            for index, base in enumerate(phrase):
                self.buffer += (base,)
                if self.buffer not in self.id_for:
                    self.record_miss(self.buffer)
                    self.buffer = phrase[index:]
                    break
                if len(self.buffer) == self.span_limit:
                    self.buffer = phrase[index + 1:]
                    break
            self.incoming = ()
        if self.eviction and len(self.buffer) > 1 and self.buffer not in self.id_for:
            self.stats["buffer_suffix_repairs"] += 1
            while len(self.buffer) > 1 and self.buffer not in self.id_for:
                self.buffer = self.buffer[1:]
        assert not self.eviction or unit < self.base_size or self.expansions[unit] == phrase
        return phrase


def token_stops(tokenizer, config):
    """Add conservative token-seam cuts using actual decoded base tokens."""
    special = {token_id for token_id, token in tokenizer.get_added_tokens_decoder().items()
               if token.special}
    text = {token_id: tokenizer.decode([token_id], skip_special_tokens=False)
            for token_id in tokenizer.get_vocab().values()}
    template_newline = special | {token_id for token_id, value in text.items()
                                 if "\n" in value or "\r" in value}
    result = {"none": (set(), set())}
    punctuation = {"newline_template": "", "sentence_end": ".!?。！？…",
                   "common_punct": ".!?。！？…,;:，、；："}
    for name, marks in punctuation.items():
        marks = set(marks)
        left = template_newline | {token_id for token_id, value in text.items()
                                   if value.rstrip()[-1:] in marks}
        right = template_newline | {token_id for token_id, value in text.items()
                                    if value.lstrip()[:1] in marks}
        result[name] = (left, right)
    return result, {"special_ids": sorted(special),
                    "new_special_ids": sorted(special - set(config["disabled_ids"])),
                    "punctuation": punctuation,
                    "examples": {value: tokenizer.encode(value, add_special_tokens=False).ids
                                 for value in ("<|assistant|>", "\n", "\n\n", ".", ",", "。", "，", "!\n")},
                    "seam_id_counts": {name: [len(left), len(right)]
                                       for name, (left, right) in result.items()}}


def prefill(ids, config, threshold, stops):
    sender = ReplayState(config, threshold, stops)
    stream = [unit for base in ids for unit in sender.observe(base)]
    if sender.buffer:
        stream.append(sender.code(sender.buffer))
    receiver = ReplayState(config, threshold, stops)
    expanded = [base for unit in stream for base in receiver.receive(unit)]
    assert expanded == ids
    assert (sender.expansions, sender.pending) == (receiver.expansions, receiver.pending)
    return stream, receiver


def answer_replay(state, answer, transcript=None):
    counts = Counter(decode_steps=0, decode_new=0, decode_new_before_final=0)
    offset = 0
    while offset < len(answer):
        unit = answer[offset]
        for width in range(min(len(answer) - offset, state.span_limit), 1, -1):
            candidate = state.id_for.get(tuple(answer[offset:offset + width]))
            if candidate is not None:
                unit = candidate
                break
        version = state.versions[unit]
        before = len(state.expansions) + state.stats["evictions"]
        phrase = state.receive(unit)
        offset += len(phrase)
        assert phrase == tuple(answer[offset - len(phrase):offset])
        new = len(state.expansions) + state.stats["evictions"] - before
        counts.update(decode_steps=1, decode_new=new,
                      decode_new_before_final=new if offset < len(answer) else 0)
        if transcript is not None:
            transcript.append((unit, version, phrase))
    return dict(counts)


def check_native(ids, units, state, native, config):
    original, _, book = native.encode(ids)
    assert units == original and state.expansions == {
        entry: tuple(phrase) for entry, phrase in book.to_dict().items()}
    manager = CodebookManager(CompressionConfig(**config))
    _, slots = manager.update_codebooks([units])
    assert len(slots[0]) == len(state.id_for)
    assert manager.get_codebooks()[0].to_dict() == book.to_dict()


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def summarize(rows, policies):
    totals = {policy: {field: sum(row["policies"][policy][field] for row in rows)
                       if rows[0]["policies"][policy][field] is not None else None
                       for field in FIELDS} for policy in policies}
    return {policy: dict(totals=metrics, delta_vs_q1={field: value - totals["q1"][field]
                                                     if value is not None else None
                                                     for field, value in metrics.items()})
            for policy, metrics in totals.items()}


def evaluate_fixed(samples, questions, answers, boundary, config, stops, native, admission_results, holdout_counts):
    old_fixed = json.loads(admission_results.read_text())["rows"]
    old_gsm = json.loads(holdout_counts.read_text())
    assert digest(answers[:64]) == old_gsm["reference_answer_ids_sha256"]
    assert boundary == old_gsm["prompt_answer_delimiter_id"]
    fixed, gsm = [], []
    for sample, existing in zip(samples, old_fixed, strict=True):
        sample_id, ids = sample
        assert sample_id == existing["id"] and len(ids) == existing["base"]
        rows = {}
        for name, (threshold, _, stop) in POLICIES.items():
            units, state = prefill(ids, config, threshold, stops[stop])
            rows[name] = dict(prefill_new=len(state.id_for), prefill_units=len(units),
                              decode_new=None, decode_steps=None)
            if name in ("q1", "q2"):
                old = existing["native_q1" if name == "q1" else "second_miss_q2"]
                assert (len(state.id_for), len(units)) == (old["installed_updates"], old["positions"])
                if name == "q1":
                    check_native(ids, units, state, native, config)
        fixed.append(dict(id=sample_id, base=len(ids), policies=rows))

    old_fields = dict(prefill_new="prefill_updates", prefill_units="prompt_units",
                      decode_new="continuation_updates_including_final_receive",
                      decode_new_before_final="continuation_updates_before_final_receive",
                      decode_steps="answer_units")
    for index in range(64):
        prompt, answer = questions[index] + [boundary], answers[index]
        rows = {}
        for name, (pre, dec, stop) in POLICIES.items():
            units, state = prefill(prompt, config, pre, stops[stop])
            row = dict(prefill_new=len(state.id_for), prefill_units=len(units))
            if name == "q1":
                check_native(prompt, units, state, native, config)
            state.threshold = dec
            if dec == 1:
                state.pending.clear()
            transcript = [] if name in ("q1", "q2") else None
            row.update(answer_replay(state, answer, transcript))
            if transcript is not None:
                counts, chosen = reachable_answer(prompt, answer, config, native, name == "q2")
                assert chosen == [unit for unit, _, _ in transcript], (index, name, "chosen units")
                assert all(row[key] == counts[original] for key, original in old_fields.items()), (index, name)
            rows[name] = row
        gsm.append(dict(index=index, prompt_base=len(prompt), answer_base=len(answer), policies=rows))
    for name, old_name in (("q1", "native"), ("q2", "second_miss")):
        expected = old_gsm["installed_only_longest_match_reference_answers"][old_name]
        assert all(sum(row["policies"][name][field] for row in gsm) == expected[original]
                   for field, original in old_fields.items())
    return fixed, gsm


def joined(rows, boundary):
    return [item for row in rows for item in (*row, boundary)]


def check_eviction_fallback(config, stops):
    state = ReplayState(dict(config, max_codebook_size=3), 1, stops)
    parent, child, victim = (3, 4), (3, 4, 5), (6, 7)
    for phrase in (parent, child, victim):
        state.record_miss(phrase)
    victim_slot = state.id_for[victim]
    state.enable_eviction("zero_first", [victim_slot, state.id_for[child]])
    state.incoming = child
    replacement = (8, 9)
    state.record_miss(replacement)
    assert state.id_for[replacement] == victim_slot and {parent, child} <= state.id_for.keys()
    assert state.stats["evictions"] == 1 and state.stats["zero_hit_evictions"] == 0
    assert state.versions[victim_slot] == 1
    state.check_book()


def evaluate_pressure(questions, answers, boundary, config, stops, native):
    pairs = [question + [boundary] + answer for question, answer in zip(questions, answers, strict=True)]
    single_counts = [(len(native.encode(ids)[2].to_dict()), index) for index, ids in enumerate(pairs)]
    rows = []
    for start in (0, 256, 512):
        split, end = start + 160, start + 256
        prompt = joined(pairs[start:split], boundary) + joined(questions[split:end], boundary)
        answer = joined(answers[split:end], boundary)
        units, state = prefill(prompt, config, 1, stops)
        check_native(prompt, units, state, native, config)
        cap = config["max_codebook_size"]
        assert len(state.id_for) == cap
        scanner = AdmissionState(dict(config, max_codebook_size=len(prompt)), 1)
        first_full_at = None
        for offset, base in enumerate(prompt, 1):
            scanner.observe(base)
            if first_full_at is None and len(scanner.id_for) == cap:
                first_full_at = offset
        assert len(scanner.id_for) > cap

        rows_by_policy = {}
        for name in ("q1", "zero_first", "lru"):
            _, state = prefill(prompt, config, 1, stops)
            if name != "q1":
                state.enable_eviction(name, units)
            transcript = []
            result = answer_replay(state, answer, transcript)
            if name == "q1":
                counts, chosen = reachable_answer(prompt, answer, config, native, False)
                assert chosen == [unit for unit, _, _ in transcript]
                assert counts["continuation_updates_including_final_receive"] == result["decode_new"] == 0
            else:
                assert state.stats["evictions"] == state.stats["installs"] == result["decode_new"] > 0
                assert state.stats["missing_parent_rejections"] == state.stats["no_victim"] == 0
                state.check_book()
                _, receiver = prefill(prompt, config, 1, stops)
                receiver.enable_eviction(name, units)
                restored = []
                for unit, version, expansion in transcript:
                    assert receiver.versions[unit] == version
                    phrase = receiver.receive(unit)
                    assert phrase == expansion
                    restored.extend(phrase)
                assert restored == answer and receiver.expansions == state.expansions
            assert len(state.expansions) == cap
            rows_by_policy[name] = dict(prefill_new=cap, prefill_units=len(units), **result,
                                        final_live=len(state.expansions), **state.stats,
                                        transcript_sha256=digest(transcript))
        rows.append(dict(prefill_qa_indices=[start, split - 1],
                         prefill_question_and_decode_answer_indices=[split, end - 1],
                         prompt_base=len(prompt), answer_base=len(answer), first_full_at=first_full_at,
                         uncapped_prefill_new=len(scanner.id_for), policies=rows_by_policy))
    maximum, index = max(single_counts)
    return rows, dict(num_gsm_single_pairs=len(single_counts), max_gsm_single_pair_new=maximum,
                      max_gsm_single_pair_index=index, gsm_single_pairs_at_cap=sum(
                          count == config["max_codebook_size"] for count, _ in single_counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, default=GSM)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing CPU samples and earlier results")
    parser.add_argument("--admission-results", type=Path, default=OUTPUT_DIR / "admission_results.json")
    parser.add_argument("--holdout-counts", type=Path, default=OUTPUT_DIR / "holdout_counts.json")
    parser.add_argument("--previous-runs", type=Path, default=DATA_DIR / "experiment-results")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/vocab_strategy_screen_results.json")
    args = parser.parse_args()
    if args.output.parent == OUTPUT_DIR:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_model(parser, args.model_dir)
    require_file(parser, args.gsm8k, "Download official GSM8K test.jsonl and pass --gsm8k.")
    require_file(parser, args.data_dir / "cpu_samples.json", "Provide original CPU samples using --data-dir.")
    require_file(parser, args.admission_results, "Run admission_probe with --output or pass --admission-results.")
    require_file(parser, args.holdout_counts, "Run holdout_probe or pass --holdout-counts.")
    for name in ("b4-cross-process2048.json", "b1-long-audit.json"):
        require_file(parser, args.previous_runs / name, "Provide original experiment data using --previous-runs.")
    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    config = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    config["pad_token_id"] = tokenizer.token_to_id("<|endoftext|>")
    assert (config["initial_vocab_size"], config["max_codebook_size"], config["max_subtokens"]) == (32064, 4096, 4)
    native = LZWCompressor(**config)
    boundary = tokenizer.token_to_id("<|end|>")
    assert boundary in config["disabled_ids"] and boundary != config["pad_token_id"]
    samples_path = args.data_dir / "cpu_samples.json"
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    samples = [(row["id"], encode(row["text"])) for row in json.loads(samples_path.read_text())]
    source = [json.loads(line) for line in checked_text(args.gsm8k, GSM_SHA).splitlines()]
    questions, answers = [[encode(row[key]) for row in source] for key in ("question", "answer")]
    assert all(boundary not in row and config["pad_token_id"] not in row for row in questions + answers)
    stops, boundaries = token_stops(tokenizer, config)
    check_eviction_fallback(config, stops["none"])
    fixed, gsm = evaluate_fixed(samples, questions, answers, boundary, config, stops, native, args.admission_results, args.holdout_counts)
    pressure, capacity_scan = evaluate_pressure(questions, answers, boundary, config, stops["none"], native)
    capacity_scan["max_fixed_text_new"] = max(row["policies"]["q1"]["prefill_new"] for row in fixed)
    previous_runs = args.previous_runs
    b4 = json.loads((previous_runs / "b4-cross-process2048.json").read_text())["rows"]
    long_gsm = json.loads((previous_runs / "b1-long-audit.json").read_text())["cases"]
    capacity_scan["existing_b4_2048_max_prefill_new"] = max(row["updates"] for row in b4)
    capacity_scan["existing_long_gsm_max_total_new"] = max(row["baseline"]["actual_updates"] for row in long_gsm)
    result = dict(config=config, delimiter_id=boundary,
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  fixed_samples_sha256=hashlib.sha256(samples_path.read_bytes()).hexdigest(),
                  gsm8k_sha256=GSM_SHA, reference_answer_ids_sha256=digest(answers[:64]),
                  checks=dict(fixed_per_sample_vs_admission_results=True,
                              gsm_per_question_units_and_counts_vs_holdout_probe=True,
                              gsm_totals_vs_holdout_counts=True,
                              native_prefill_units_and_book_vs_rust=True,
                              leaf_and_current_unit_safety_with_lru_fallback=True,
                              pressure_eviction_independent_versioned_receive=True),
                  policies=POLICIES, boundaries=boundaries, capacity_scan=capacity_scan,
                  metric_notes=dict(fixed="Prefill only: no reference continuations",
                                    decode_new="Includes last receive; slot replacements count as installs",
                                    decode_steps="Emitted greedy units, not timed model forwards",
                                    pressure="Shared native prefill; eviction starts only in decode. "
                                             "A hit is an emitted hypertoken; LRU uses install time until first hit."),
                  summary=dict(fixed=summarize(fixed, POLICIES), gsm=summarize(gsm, POLICIES),
                               pressure=summarize(pressure, pressure[0]["policies"])),
                  fixed=fixed, gsm=gsm, pressure=pressure)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Baseline and round-trip checks passed; wrote {args.output}")


if __name__ == "__main__":
    main()
