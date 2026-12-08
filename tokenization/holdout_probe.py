"""Count native and two-miss compression on a fixed external holdout, without a model."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import argparse
import ast
import hashlib
import json
import statistics
from collections import Counter, defaultdict

from tokenizers import Tokenizer
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor

from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.admission_probe import HERE, MODEL, check_reference, measure, model_adapters

GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
STAT_REV = "v3.12.13"
GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
STAT_SHA = "5845851a5833a1436bfdfd19001f7cd6b4d95a438b76c47162897106d29449c6"


def checked_text(path, digest):
    if not path.is_file():
        raise SystemExit(f"Required input not found: {path}. Supply the original data via the matching command-line option.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected hash for {path}, expected {digest}")
    return data.decode("utf-8")


def fixed_inputs(gsm, stats):
    tagged = []
    for index, line in enumerate(gsm.splitlines()[:64]):
        example = json.loads(line)
        for key in ("question", "answer"):
            tagged.append((key, str(index), example[key]))
        tagged.append(("question_then_answer", str(index),
                       example["question"] + "<|end|>" + example["answer"]))
    assert len(tagged) == 192
    lines = stats.splitlines(keepends=True)
    defs = [node for node in ast.parse(stats).body if isinstance(node, ast.FunctionDef)][:8]
    for node in defs:
        text = "".join(lines[node.lineno - 1:node.end_lineno])
        tagged.append(("cpython", node.name, text))
    return tagged, [n.name for n in defs]


def native(ids, cfg, comp):
    # Cross-check the canonical Python q=1 reference on both capacities.
    check_reference(ids, comp, cfg)
    units, _, book = comp.encode(ids)
    restored, dec_book = comp.batch_decode([units])[0]
    manager = CodebookManager(CompressionConfig(**cfg))
    _, slots = manager.update_codebooks([units])
    book = book.to_dict()
    assert restored == ids and book == dec_book.to_dict() == manager.get_codebooks()[0].to_dict()
    assert len(slots[0]) == len(book)
    return units, set(book), len(slots[0])


def inspect(ids, cfg, comp, q2):
    if q2:
        units, sender, stats = measure(ids, cfg, 2)
        keys = set(sender.expansions)
        updates = stats["installed_updates"]
        pending = stats["peak_pending_candidates"]
    else:
        units, keys, updates = native(ids, cfg, comp)
        pending = 0
    used = keys.intersection(units)
    result = dict(n=1, base=len(ids), positions=len(units), installed_updates=updates,
                  distinct_used=len(used), never_emitted_in_input=len(keys - used))
    return units, keys - used, result, pending


def reachable_answer(prompt, answer, cfg, comp, q2):
    """Teacher-force a fixed answer with the longest currently installed match.

    Only the chooser looks ahead by up to max_subtokens. The manager only sees
    the prompt and the sequence of chosen units, just as on an autoregressive
    path. Per-side encoder row counts represent work, not model wall time.
    """
    if q2:
        codec, manager = model_adapters(cfg, 2)
    else:
        codec = comp
        manager = CodebookManager(CompressionConfig(**cfg))
    width = cfg["max_subtokens"]
    protected = set(cfg["disabled_ids"])
    reverse = {}

    def commit(units):
        packed, slots = manager.update_codebooks([units])
        for j, slot in enumerate(slots[0]):
            unit = cfg["initial_vocab_size"] + slot
            row = packed[0][j * width:(j + 1) * width]
            phrase = tuple(x for x in row if x != cfg["pad_token_id"])
            assert tuple(manager.get_subtokens(unit, 0)) == phrase
            assert 2 <= len(phrase) <= width and protected.isdisjoint(phrase)
            assert phrase not in reverse
            reverse[phrase] = unit
        actual = len(slots[0])
        # The Python model skips both encoders for a batch with no updates.
        rows_per_side = len(packed[0]) // width if actual else 0
        return actual, rows_per_side

    prompts, masks, books = codec.batch_encode([prompt], padding="do_not_pad", truncation=False)
    prompt_units = prompts[0]
    assert all(masks[0])
    pre_u, pre_rows = commit(prompt_units)
    assert books[0].to_dict() == {k: list(v) for v, k in reverse.items()}
    dormant = set(reverse.values()).difference(prompt_units)
    counts = Counter(documents=1, prompt_base=len(prompt), prompt_units=len(prompt_units),
                     answer_base=len(answer), prefill_updates=pre_u, prefill_rows_per_side=pre_rows)
    begin = 0
    chosen = []
    while begin < len(answer):
        unit = answer[begin]
        stop = min(begin + width, len(answer))
        for length in range(stop - begin, 1, -1):
            candidate = reverse.get(tuple(answer[begin:begin + length]))
            if candidate is not None:
                unit = candidate
                break
        # Validate against the live manager before delivering the chosen unit.
        span = manager.get_subtokens(unit, 0)
        assert span == answer[begin:begin + len(span)] and span
        if unit >= cfg["initial_vocab_size"]:
            assert reverse[tuple(span)] == unit
            counts["answer_hyper_occurrences"] += 1
        chosen.append(unit)
        begin += len(span)
        added, rows = commit([unit])
        counts["continuation_updates_including_final_receive"] += added
        if begin < len(answer):
            counts["continuation_updates_before_final_receive"] += added
            counts["continuation_rows_per_side_before_final_receive"] += rows
            counts["continuation_nonempty_forwards_before_final_receive"] += bool(added)
    restored, book = codec.batch_decode([prompt_units + chosen])[0]
    assert restored == prompt + answer
    assert book.to_dict() == {k: list(v) for v, k in reverse.items()}
    counts["answer_units"] = len(chosen)
    counts["prefill_dormant_ids_used_in_answer"] = len(dormant.intersection(chosen))
    counts["prefill_dormant_id_occurrences_in_answer"] = sum(unit in dormant for unit in chosen)
    counts["documents_with_dormant_hit"] = bool(dormant.intersection(chosen))
    return counts, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--statistics", type=Path, default=Path(statistics.__file__))
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/holdout_counts.json")
    args = parser.parse_args()
    if args.output.parent == OUTPUT_DIR:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_model(parser, args.model_dir)
    require_file(parser, args.gsm8k, "Download official GSM8K test.jsonl and pass --gsm8k.")
    require_file(parser, args.statistics, "Pass CPython statistics.py at the expected revision with --statistics.")
    tagged, function_names = fixed_inputs(checked_text(args.gsm8k, GSM_SHA),
                                          checked_text(args.statistics, STAT_SHA))
    tk = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    cfg = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    cfg["pad_token_id"] = tk.token_to_id("<|endoftext|>")
    boundary = tk.token_to_id("<|end|>")
    assert boundary in cfg["disabled_ids"]
    totals = defaultdict(lambda: defaultdict(Counter))
    later = defaultdict(Counter)
    reachable = defaultdict(Counter)
    native_answer_units = {}
    answer_ids = {}
    native_positions = {}
    peaks = defaultdict(Counter)
    for arm, cap, q2 in [("native", 4096, False), ("cap128", 128, False), ("second_miss", 4096, True)]:
        options = dict(cfg, max_codebook_size=cap)
        comp = LZWCompressor(**options)
        question_prefixes = {}
        for group, record, raw in tagged:
            ids = tk.encode(raw, add_special_tokens=False).ids
            mixed, unmentioned, result, pending = inspect(ids, options, comp, q2)
            totals[group][arm].update(result)
            peaks[group][arm] = max(peaks[group][arm], pending)
            if group == "question":
                question_prefixes[record] = (mixed, unmentioned)
            elif group == "answer":
                if arm == "native":
                    answer_ids[record] = ids
                assert ids == answer_ids[record]
            elif group == "question_then_answer":
                prefix, unused = question_prefixes[record]
                boundary_at = mixed.index(boundary)
                assert mixed[:boundary_at] == prefix and mixed.count(boundary) == 1
                answer_stream = mixed[boundary_at + 1:]
                reused = unused.intersection(answer_stream)
                later[arm].update(documents=1, documents_with_hit=bool(reused),
                                  distinct_per_document_sum=len(reused),
                                  occurrences=sum(unit in reused for unit in answer_stream))
                base_boundary = ids.index(boundary) + 1
                assert ids[base_boundary:] == answer_ids[record]
                replay, reached_units = reachable_answer(ids[:base_boundary], answer_ids[record],
                                                          options, comp, q2)
                assert replay["prompt_units"] == boundary_at + 1
                replay["canonical_answer_units"] = len(answer_stream)
                replay["documents_matching_canonical_answer_ids"] = reached_units == answer_stream
                if arm == "native":
                    native_answer_units[record] = replay["answer_units"]
                difference = replay["answer_units"] - native_answer_units[record]
                replay["documents_with_more_answer_units_than_native"] = difference > 0
                replay["documents_with_fewer_answer_units_than_native"] = difference < 0
                reachable[arm].update(replay)
            if arm == "native":
                native_positions[group, record] = result["positions"]
            if q2:
                delta = result["positions"] - native_positions[group, record]
                totals[group][arm]["documents_with_more_positions"] += delta > 0
                totals[group][arm]["documents_with_fewer_positions"] += delta < 0
    output = dict(sources={
        "gsm8k": f"https://github.com/openai/grade-school-math/blob/{GSM_REV}/grade_school_math/data/test.jsonl",
        "gsm8k_sha256": GSM_SHA, "gsm8k_indices_inclusive": [0, 63],
        "statistics": f"https://github.com/python/cpython/blob/{STAT_REV}/Lib/statistics.py",
        "statistics_sha256": STAT_SHA, "function_names": function_names},
        groups=totals, max_pending_candidates=peaks,
        question_installed_unemitted_but_used_in_reference_answer=later,
        installed_only_longest_match_reference_answers=reachable,
        reference_answer_ids_sha256=hashlib.sha256(json.dumps(
            [answer_ids[str(i)] for i in range(64)], separators=(",", ":")).encode()).hexdigest(),
        prompt_answer_delimiter_id=boundary)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {len(tagged)} fixed streams × 3 arms to {args.output}")


if __name__ == "__main__":
    main()
