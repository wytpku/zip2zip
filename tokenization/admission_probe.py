"""CPU-only counterfactual: admit a phrase on its q-th LZW extension miss.

Use the native Rust compressor and incremental manager as q=1 references.
For q=2 use two independent Python states with the same admission counter.
This is a design probe, not a replacement for the trained model's codec.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import itertools
import json
import random
from statistics import median
from time import perf_counter_ns
from collections import Counter

from tokenizers import Tokenizer
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor


HERE = REPO_ROOT / "tokenization"
from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from runtime.request_state_setup import DEFAULT_MODEL_DIR

MODEL = DEFAULT_MODEL_DIR


class AdmissionState:
    def __init__(self, options, threshold):
        self.base_size = options["initial_vocab_size"]
        self.capacity = options["max_codebook_size"]
        self.span_limit = options["max_subtokens"]
        self.protected = set(options["disabled_ids"])
        self.threshold = threshold
        self.pending = Counter()
        self.peak_pending = 0
        self.buffer = ()
        self.id_for = {}
        self.expansions = {}

    def code(self, phrase):
        return phrase[0] if len(phrase) == 1 else self.id_for[phrase]

    def record_miss(self, extension):
        if len(self.id_for) == self.capacity:
            return
        hits = self.pending[extension] + 1
        if hits < self.threshold:
            self.pending[extension] = hits
            self.peak_pending = max(self.peak_pending, len(self.pending))
            return
        entry = self.base_size + len(self.id_for)
        self.id_for[extension] = entry
        self.expansions[entry] = extension
        self.pending.pop(extension, None)
        if len(self.id_for) == self.capacity:
            self.pending.clear()

    def observe(self, token):
        """Consume one base ID, returning any now-committed units."""
        if token in self.protected:
            emitted = [self.code(self.buffer)] if self.buffer else []
            self.buffer = ()
            return emitted + [token]

        extension = self.buffer + (token,)
        if len(extension) == 1 or extension in self.id_for:
            self.buffer = extension
            if len(extension) == self.span_limit:
                self.buffer = ()
                return [self.code(extension)]
            return []

        self.record_miss(extension)
        emitted = self.code(self.buffer)
        self.buffer = (token,)
        return [emitted]

    def receive(self, unit):
        """FT-LZW guarded loop: on a novel extension, keep the unconsumed suffix."""
        if unit in self.protected:
            self.buffer = ()
            return (unit,)
        if unit < self.base_size:
            phrase = (unit,)
        elif unit in self.expansions:
            phrase = self.expansions[unit]
        else:
            assert unit == self.base_size + len(self.expansions)
            assert self.buffer
            if len(self.buffer) == self.span_limit:
                phrase = self.buffer
            else:
                phrase = self.buffer + self.buffer[:1]
                assert self.pending[phrase] == self.threshold - 1
                self.record_miss(phrase)
                assert self.expansions[unit] == phrase
                self.buffer = phrase
                return phrase
        if len(self.expansions) == self.capacity:
            self.buffer = ()
        elif not self.buffer or len(self.buffer) == self.span_limit:
            self.buffer = phrase
        else:
            for k, token in enumerate(phrase):
                self.buffer += (token,)
                if self.buffer not in self.id_for:
                    self.record_miss(self.buffer)
                    self.buffer = phrase[k:]
                    break
                if len(self.buffer) == self.span_limit:
                    self.buffer = phrase[k + 1:]
                    break
        return phrase


def measure(ids, options, threshold):
    sender = AdmissionState(options, threshold)
    stream = []
    for token in ids:
        stream.extend(sender.observe(token))
    if sender.buffer:
        stream.append(sender.code(sender.buffer))
    receiver = AdmissionState(options, threshold)
    decoded = []
    self_definitions = 0
    for unit in stream:
        self_definitions += unit >= sender.base_size and unit not in receiver.expansions
        decoded.extend(receiver.receive(unit))
    assert decoded == ids
    assert (sender.expansions, sender.pending) == (receiver.expansions, receiver.pending)
    assert all(sender.protected.isdisjoint(phrase) for phrase in sender.expansions.values())
    used = {unit for unit in stream if unit >= sender.base_size}
    return stream, sender, {
        "positions": len(stream),
        "installed_updates": len(sender.id_for),
        "distinct_used": len(used),
        "peak_pending_candidates": sender.peak_pending,
        "self_defining_occurrences": self_definitions,
    }


def check_reference(ids, compressor, options):
    units, _, book = compressor.encode(ids)
    stream, sender, stats = measure(ids, options, 1)
    assert stream == units
    assert sender.expansions == {k: tuple(v) for k, v in book.to_dict().items()}
    return stats


class ProbeBook:
    def __init__(self, expansions):
        self.expansions = expansions

    def to_dict(self):
        return {k: list(v) for k, v in self.expansions.items()}


class ProbeCompressor:
    """B=1, unpadded inference adapter; encoder and decoder own separate states."""
    def __init__(self, options, threshold):
        self.options = options
        self.threshold = threshold

    def batch_encode(self, rows, padding, truncation):
        if len(rows) != 1 or padding != "do_not_pad" or truncation:
            raise ValueError("The admission experiment supports one unpadded, untruncated prompt")
        state = AdmissionState(self.options, self.threshold)
        units = []
        for base in rows[0]:
            units.extend(state.observe(base))
        if state.buffer:
            units.append(state.code(state.buffer))
        mask = [int(unit != self.options["pad_token_id"]) for unit in units]
        return [units], [mask], [ProbeBook(state.expansions)]

    def batch_decode(self, rows):
        if len(rows) != 1:
            raise ValueError("Expected batch size 1")
        state = AdmissionState(self.options, self.threshold)
        expanded = [base for unit in rows[0] for base in state.receive(unit)]
        return [(expanded, ProbeBook(state.expansions))]


class ProbeManager:
    """Model-side receiver. Slots beyond the real updates remain in the dense head."""
    def __init__(self, options, threshold):
        self.options = options
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.state = AdmissionState(self.options, self.threshold)

    def update_codebooks(self, rows):
        if len(rows) != 1:
            raise ValueError("Expected batch size 1")
        # The upstream manager treats one PAD as an inactive generation row.
        # Whole-prompt decode still treats an interior literal PAD as a barrier.
        if rows[0] == [self.options["pad_token_id"]]:
            return [[]], [[]]
        state = self.state
        old_size = len(state.expansions)
        for unit in rows[0]:
            state.receive(unit)
        slots = list(range(old_size, len(state.expansions)))
        updates = []
        for slot in slots:
            phrase = state.expansions[state.base_size + slot]
            updates.extend(phrase)
            updates.extend([self.options["pad_token_id"]] * (state.span_limit - len(phrase)))
        return [updates], [slots]

    def get_subtokens(self, unit, batch_index):
        if batch_index != 0:
            raise ValueError("Expected batch size 1")
        if unit < self.state.base_size:
            return [unit]
        return list(self.state.expansions[unit])


def model_adapters(options, threshold):
    return ProbeCompressor(options, threshold), ProbeManager(options, threshold)


def timings(ids, options, thresholds, rounds, rng):
    """Unpadded B1, identical Python adapter on both sides, without a model."""
    measurements = {}
    routes = []
    for q in thresholds:
        codec, _ = model_adapters(options, q)
        mixed, _, books = codec.batch_encode([ids], "do_not_pad", False)
        check = ProbeManager(options, q)
        _, slots = check.update_codebooks(mixed)
        assert len(slots[0]) == len(books[0].expansions)
        encode = lambda codec=codec: codec.batch_encode([ids], "do_not_pad", False)
        replay = lambda q=q, mixed=mixed: ProbeManager(options, q).update_codebooks(mixed)
        for name, fn in [(f"q{q}_encode", encode), (f"q{q}_prefill_update", replay)]:
            routes.append((name, fn))
            measurements[name] = []
            for _ in range(3):
                fn()
    for _ in range(rounds):
        rng.shuffle(routes)
        for name, fn in routes:
            t = perf_counter_ns()
            fn()
            measurements[name].append((perf_counter_ns() - t) / 1000)
    return {name: round(median(values), 2) for name, values in measurements.items()}


def codec_sensitivity(ids, options, vocab, legacy=None):
    """Offline P/U diagnostics. All configurations use the same installed Rust codec."""
    lf = {i for piece, i in vocab.items() if "\n" in piece or piece == "<0x0A>"}
    spaces = {i for piece, i in vocab.items() if len(piece) > 1 and set(piece) == {"▁"}}
    routes = {f"M{m}": dict(options, max_subtokens=m) for m in (3, 4, 5, 8)}
    for name, extra in [("protect_LF", lf), ("protect_LF_spaces", lf | spaces)]:
        routes[name] = dict(options, disabled_ids=sorted(set(options["disabled_ids"]) | extra))
    if legacy is not None:
        routes["legacy_config"] = legacy
        routes["legacy_with_pp_protection"] = dict(legacy, disabled_ids=options["disabled_ids"])
        routes["pp_with_legacy_protection"] = dict(options, disabled_ids=legacy["disabled_ids"])
    result = {}
    for name, cfg in routes.items():
        protected = set(cfg["disabled_ids"])
        codec = LZWCompressor(**cfg)
        mixed, _, book = codec.encode(ids)
        restored, decoded = codec.decode(mixed)
        manager = CodebookManager(CompressionConfig(**cfg))
        _, slots = manager.update_codebooks([mixed])
        definitions = book.to_dict()
        assert restored == ids and manager.get_codebooks()[0].to_dict() == decoded.to_dict() == definitions
        assert all(protected.isdisjoint(phrase) for phrase in definitions.values())
        assert len(slots[0]) == len(definitions)
        result[name] = {"positions": len(mixed), "installed_updates": len(slots[0])}
    return result


def run_checks():
    # Exhaust all short raw strings, including reset on a protected symbol.
    total = 0
    for capacity, span_limit in [(1, 2), (3, 3), (10, 4)]:
        options = dict(initial_vocab_size=8, max_codebook_size=capacity,
                       max_subtokens=span_limit, disabled_ids=[0], pad_token_id=0)
        compressor = LZWCompressor(**options)
        for length in range(8):
            for raw in itertools.product([0, 1, 2], repeat=length):
                ids = list(raw)
                check_reference(ids, compressor, options)
                measure(ids, options, 2)
                total += 1

    # An autoregressive sender may choose any installed ID, including spelling a
    # known phrase in smaller units. Update the two parties independently.
    rng = random.Random(7331)
    options = dict(initial_vocab_size=8, max_codebook_size=32, max_subtokens=4,
                   disabled_ids=[0], pad_token_id=0)
    for threshold in (1, 2):
        for _ in range(64):
            receiver = AdmissionState(options, threshold)
            online = ProbeManager(options, threshold)
            native = CodebookManager(CompressionConfig(**options))
            history, expected = [], []
            for _ in range(128):
                # Use regular base or installed IDs; never sample PAD from a live row.
                unit = rng.choice([1, 2, 3, *receiver.expansions])
                phrase = receiver.expansions.get(unit, (unit,))
                history.append(unit)
                expected.extend(phrase)
                assert receiver.receive(unit) == phrase
                indexed, slots = online.update_codebooks([[unit]])
                assert online.state.expansions == receiver.expansions
                if threshold == 1:
                    rows, ref_slots = native.update_codebooks([[unit]])
                    assert ref_slots == slots
                    assert rows[0][:len(indexed[0])] == indexed[0]
            decoded, book = ProbeCompressor(options, threshold).batch_decode([history])[0]
            assert decoded == expected
            assert book.expansions == online.state.expansions
    return {"exhaustive_raw_cases": total, "installed_only_steps_per_threshold": 64 * 128}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--legacy-dir", type=Path, default=MODEL.parent / "zip2zip-Phi-3.5-mini-instruct-v0.1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=31, help="timed B1 trials per CPU route")
    parser.add_argument("--samples", type=Path, default=DATA_DIR / "cpu_samples.json", help="Fixed CPU sample JSON")
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    require_file(parser, args.samples, "Supply the original CPU samples with --samples.")
    options = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    tk = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    options["pad_token_id"] = tk.token_to_id("<|endoftext|>")
    legacy_file = args.legacy_dir / "zip2zip_config.json"
    legacy = None
    if legacy_file.is_file():
        legacy = json.loads(legacy_file.read_text())["compression"]
        legacy["pad_token_id"] = options["pad_token_id"]
    compressor = LZWCompressor(**options)
    if args.rounds < 1:
        parser.error("rounds must be positive")
    rng = random.Random(2003)
    vocab = tk.get_vocab()
    result = {"checks": run_checks(), "timing_rounds": args.rounds, "legacy_config": legacy, "rows": []}
    for sample in json.loads(args.samples.read_text()):
        ids = tk.encode(sample["text"], add_special_tokens=False).ids
        native = check_reference(ids, compressor, options)
        _, _, second = measure(ids, options, 2)
        result["rows"].append({"id": sample["id"], "base": len(ids),
                               "native_q1": native, "second_miss_q2": second,
                               "python_p50_us": timings(ids, options, (1, 2), args.rounds, rng),
                               "native_codec_sensitivity": codec_sensitivity(ids, options, vocab, legacy)})
    report = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
