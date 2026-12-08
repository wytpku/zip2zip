"""Check serial reset and batch isolation with the fixed Zip2Zip++ Phi fixtures."""

import argparse
from datetime import datetime
from functools import partial
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from tokenizers import Tokenizer
from zip2zip_compression import LZWCompressor

from runtime.request_state_inputs import build_long_sources, MANIFEST_LENGTHS
from runtime.request_state_probes import observe_generate
from runtime.request_state_setup import DEFAULT_MODEL_DIR, load_model, require_model_dir


SOURCES = {"A": [2654, 6635] * 2, "B": [2654, 11203] * 2, "long_A": [2654, 6635] * 8}


def prepare_inputs(model_dir, source_tokens=None):
    config = json.loads((model_dir / 'zip2zip_config.json').read_text())['compression']
    pad = json.loads((model_dir / 'config.json').read_text())['pad_token_id']
    codec = LZWCompressor(**config, pad_token_id=pad)
    target = config['initial_vocab_size']
    fixtures = {}
    sources = SOURCES
    tokenizer = None
    if source_tokens is not None:
        tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        sources = build_long_sources(tokenizer, source_tokens)
    for name, source in sources.items():
        rows, masks, books = codec.batch_encode([source], padding='do_not_pad', truncation=False)
        ids, book = rows[0], books[0].to_dict()
        if codec.batch_decode(rows)[0][0] != source or masks[0] != [1] * len(ids):
            raise ValueError(f'{name}: invalid codec round-trip or attention mask')
        if name in ('A', 'B'):
            if ids[-1] != target or book.get(target) != SOURCES[name][:2]:
                raise ValueError(f'{name}: expected the designated colliding phrase at the final input')
            if source_tokens is None and ids != [*source[:2], target]:
                raise ValueError(f'{name}: unexpected compression of the original short request')
        offset = -1
        positions = []
        for token in ids:
            offset += len(book.get(token, [token]))
            positions.append(offset)
        case = dict(source_ids=source, input_ids=ids, definitions=book, positions=positions,
                    source_tokens=len(source), compressed_positions=len(ids))
        if tokenizer is not None:
            case['text'] = tokenizer.decode(source)
            if tokenizer.encode(case['text'], add_special_tokens=False).ids != source:
                raise ValueError(f'{name}: request text does not reproduce source IDs')
            expected_length = source_tokens + 128 if name == 'long_A' else source_tokens
            if len(source) != expected_length or len(ids) <= 200:
                raise ValueError(f'{name}: unexpected long request length')
        fixtures[name] = case
    if fixtures['A']['compressed_positions'] != fixtures['B']['compressed_positions']:
        raise ValueError('Isolation requires equal-length compressed inputs with no padding')
    return codec, fixtures, target


def reset_marker(fixtures, target):
    used = set(fixtures['long_A']['input_ids'])
    unique = sorted(token for token in used if token >= target and token not in fixtures['B']['definitions'])
    if not unique:
        raise ValueError('No dynamic token used by long_A is absent from the B dictionary')
    # Keep the original short experiment's 32068 marker when applicable.
    return target + 4 if target + 4 in unique else unique[0]


def tolerance(dtype_name):
    # Allow batch-shape rounding relative to the reference vector's peak magnitude.
    return {'bfloat16': 0.02, 'float16': 0.003, 'float32': 0.00002}[dtype_name]


def inspect_call(model, codec, fixtures, target, names, budget, label, relative_tol, log, marker):
    print(f'  {label}: {names}, max_new_tokens={budget}', flush=True)
    cases = [fixtures[n] for n in names]
    device = model.base_model.get_input_embeddings().weight.device
    ids = torch.tensor([case['input_ids'] for case in cases], device=device)
    with torch.inference_mode():
        sequences, obs = observe_generate(
            model, target, input_ids=ids, attention_mask=torch.ones_like(ids),
            use_cache=True, do_sample=False, num_beams=1, max_new_tokens=budget,
            return_dict_in_generate=False,
        )
    manager = model.codebook_manager
    gen_config = model.base_model.generation_config
    eos = gen_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    checks = {'empty_initial_kv': obs.kv_length == 0,
              'prefill_kv_length': obs.kv_length_after_prefill == ids.shape[1],
              'reset_after_return': all(obs.reset_checks.values())}
    rows = []
    for i, (name, case, seq) in enumerate(zip(names, cases, sequences.tolist(), strict=True)):
        expected = case['definitions']
        raw = obs.logits[i]
        dynamic = raw[target:target + manager.max_codebook_size]
        scored_ids = (torch.isfinite(dynamic).nonzero().flatten() + target).tolist()
        raw_target, target_dot = raw[target].item(), obs.target_dot[i].item()
        # Finite values and -inf are the two valid raw score states.
        valid_logits = bool((torch.isfinite(raw) | torch.isneginf(raw)).all())
        checks.update({
            f'{name}/prefix': seq[:len(case['input_ids'])] == case['input_ids'],
            f'{name}/last_input_id': obs.last_input_ids[i] == case['input_ids'][-1],
            f'{name}/positions': obs.position_ids[i] == case['positions'],
            f'{name}/dictionary': obs.definitions[i] == expected,
            f'{name}/installed_ids': obs.installed_ids[i] == sorted(expected),
            f'{name}/candidate_mask': valid_logits and scored_ids == sorted(expected),
            f'{name}/output_dot': math.isclose(raw_target, target_dot, rel_tol=relative_tol, abs_tol=relative_tol),
        })
        suffix = seq[len(case['input_ids']):]
        stop = 'length'
        for j, token in enumerate(suffix):
            if token in eos:
                suffix = suffix[:j + 1]
                stop = 'eos'
                break
        # An output hypertoken may depend on a dictionary built from the prompt.
        expanded, _ = codec.batch_decode([case['input_ids'] + suffix])[0]
        checks[f'{name}/expanded_prefix'] = expanded[:len(case['source_ids'])] == case['source_ids']
        rows.append(dict(request=name, positions=obs.position_ids[i], definitions=obs.definitions[i],
                         installed_ids=obs.installed_ids[i], finite_dynamic_ids=scored_ids,
                         reset_marker_visible=marker in scored_ids,
                         target_logit=raw_target, target_dot_fp32=target_dot,
                         generated_ids=suffix, expanded_ids=expanded[len(case['source_ids']):], stop=stop))
    evidence = dict(kv_before=obs.kv_length, kv_after_prefill=obs.kv_length_after_prefill,
                    reset_checks=obs.reset_checks, rows=rows, checks=checks)
    log[label] = evidence
    return obs, rows


def logit_difference(reference, observed):
    finite = torch.isfinite(reference)
    if not finite.any() or not torch.equal(finite, torch.isfinite(observed)):
        return None
    return (reference[finite] - observed[finite]).abs().max().item()


def serial_test(run, rtol):
    # B1 starts on the freshly loaded model. B_repeat measures same-shape repeatability.
    first, rows = run(['B'], 8, 'B1')
    repeat, repeat_rows = run(['B'], 8, 'B_repeat')
    run(['long_A'], 8, 'long_A')
    after, after_rows = run(['B'], 8, 'B_after_A')
    ref = first.logits[0]
    baseline = logit_difference(ref, repeat.logits[0])
    measured = logit_difference(ref, after.logits[0])
    finite_reference = ref[torch.isfinite(ref)]
    scale = finite_reference.abs().max().item() if finite_reference.numel() else 0.0
    cap = rtol * max(1., scale)
    threshold = max(1e-6, baseline or 0.)
    checks = {'bounded_baseline': baseline is not None and baseline <= cap,
              'logits_repeatable_after_A': measured is not None and measured <= threshold}
    for key in ('generated_ids', 'expanded_ids', 'stop'):
        checks[key] = rows[0][key] == repeat_rows[0][key] == after_rows[0][key]
    vector_errors = {}
    for field in ('input_vectors', 'output_vectors'):
        original = getattr(first, field)
        limit = 1e-6 + rtol * original.abs().max().item()
        repeat_error = (getattr(repeat, field) - original).abs().max().item()
        after_error = (getattr(after, field) - original).abs().max().item()
        vector_errors[field] = dict(repeat=repeat_error, after_A=after_error, tolerance=limit)
        checks[field] = repeat_error <= limit and after_error <= limit
    return dict(checks=checks, repeated_B_max_abs=baseline, B_after_A_max_abs=measured,
                repeatability_cap=cap, measured_tolerance=threshold, vector_errors=vector_errors)


def isolation_test(run, rtol):
    refs = {}
    for name in ('A', 'B'):
        refs[name], _ = run([name], 1, name + '_solo')
    batches = []
    for order in (['A', 'B'], ['B', 'A']):
        batch, _ = run(order, 1, ''.join(order))
        batches.append((order, batch))
    checks, separable, values = {}, {}, {}
    for field in ('input_vectors', 'output_vectors'):
        single = {n: getattr(o, field)[0] for n, o in refs.items()}
        thresholds = {n: 1e-6 + rtol * v.abs().max().item() for n, v in single.items()}
        separation = (single['A'] - single['B']).abs().max().item()
        errors = {}
        for order, batch in batches:
            for i, name in enumerate(order):
                key = f'{"".join(order)}/row{i}_{name}'
                actual = getattr(batch, field)[i]
                other = 'B' if name == 'A' else 'A'
                error = (actual - single[name]).abs().max().item()
                errors[key] = error
                equals_wrong_reference = separation > 0 and torch.equal(actual, single[other])
                checks[f'{field}/{key}'] = (
                    math.isfinite(error) and error <= thresholds[name] and not equals_wrong_reference
                )
        # Two different vectors at the stored dtype are distinguishable when
        # all four rows exactly reproduce their own reference. For approximate
        # matches, require the two tolerance regions to be disjoint.
        exact = separation > 0 and all(error == 0 for error in errors.values())
        separable[field] = exact or separation > sum(thresholds.values())
        values[field] = dict(reference_gap=separation, tolerance=thresholds,
                             exact_matches_to_distinct_references=exact, max_abs_errors=errors)
    return dict(checks=checks, distinguishable_references=separable, measurements=values)


def result_status(result):
    checks = list(result['checks'].values())
    for call in result['calls'].values():
        checks.extend(call['checks'].values())
    if not all(checks):
        return 'FAIL'
    if not all(result.get('distinguishable_references', {}).values()):
        return 'INCONCLUSIVE'
    return 'PASS'


def json_safe(value):
    # Preserve the diagnostic report if a model ever produces NaN or infinite scores.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=('inputs', 'reset', 'isolation', 'all'), default='all')
    parser.add_argument('--source-tokens', type=int, choices=MANIFEST_LENGTHS,
                        help='use shipment manifests with this many base tokens for A/B (default: original short case)')
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--device', default='auto', help='auto, cpu, mps, cuda, or cuda:N')
    parser.add_argument('--dtype', choices=('auto', 'float32', 'float16', 'bfloat16'), default='auto')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'runs' / 'request-state')
    args = parser.parse_args()
    try:
        args.model_dir = require_model_dir(args.model_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    codec, fixtures, target = prepare_inputs(args.model_dir, args.source_tokens)
    marker = reset_marker(fixtures, target)
    if args.experiment == 'inputs':
        print(json.dumps(fixtures, indent=2))
        return 0
    folder = args.output_dir / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    path = folder / 'results.json'
    print(f'Results: {path.resolve()}\nLoading {args.model_dir} ...', flush=True)
    report = dict(model_dir=str(args.model_dir.resolve()), status='ERROR', target_id=target,
                  reset_marker_id=marker, fixtures=fixtures, experiments={})
    for name, case in fixtures.items():
        print(f"{name}: {case['source_tokens']} base tokens, {case['compressed_positions']} compressed positions",
              flush=True)
    try:
        model, metadata = load_model(args.model_dir, device=args.device, dtype=args.dtype)
        report['environment'] = metadata
        print(f"Device: {metadata['device']}, dtype: {metadata['dtype']}, attention: {metadata['attention_backend']}", flush=True)
        rtol = tolerance(metadata['dtype'])
        for name, test in [('reset', serial_test), ('isolation', isolation_test)]:
            if args.experiment not in (name, 'all'):
                continue
            print(name, flush=True)
            result = {'calls': {}}
            report['experiments'][name] = result
            run = partial(inspect_call, model, codec, fixtures, target,
                          relative_tol=rtol, log=result['calls'], marker=marker)
            result.update(test(run, rtol))
            result['status'] = result_status(result)
            print(f"{name}: {result['status']}", flush=True)
            groups = {key: call['checks'] for key, call in result['calls'].items()}
            groups['comparison'] = result['checks']
            groups['distinguishable_references'] = result.get('distinguishable_references', {})
            for label, checks in groups.items():
                for key, passed in checks.items():
                    if not passed:
                        print(f'    {label} / {key}', flush=True)
        statuses = [r['status'] for r in report['experiments'].values()]
        report['status'] = next((s for s in ('FAIL', 'INCONCLUSIVE') if s in statuses), 'PASS')
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        path.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        print(f'{report["status"]}: {path.resolve()}', flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
