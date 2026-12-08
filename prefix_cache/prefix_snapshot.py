"""Isolated, single-request Zip2Zip++ prefix snapshots.

The Rust compressor still encodes the complete prompt; snapshot reuse skips the
prefix backbone and both prefix combiner passes. A cache object belongs to one
request and is never reset. The engine itself is stateful and not thread safe.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from zip2zip_compression import CodebookManager as RustManager, CompressionConfig, LZWCompressor


class TrimUpdates:
    """Remove Rust's unused padded update rows before running the combiners."""
    def __init__(self, rust, width):
        self.rust, self.width = rust, width

    def __getattr__(self, name):
        return getattr(self.rust, name)

    def update_codebooks(self, ids):
        rows, indices = self.rust.update_codebooks(ids)
        size = self.width * max(map(len, indices), default=0)
        if rows and len(rows[0]) > size:
            rows = [row[:size] for row in rows]
        return rows, indices


def _bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class PrefixSnapshot:
    prefix_base_ids: tuple
    prefix_unit_ids: tuple
    U_P: int
    base_offset_P: int
    prefix_entries: int
    kv_cache_layers: tuple
    hyper_embed_prefix: torch.Tensor
    hyper_lm_head_prefix: torch.Tensor
    hyper_spans_prefix: torch.Tensor
    kv_bytes: int
    combiner_bytes: int
    uncompressed_kv_bytes: int
    prefix_position_ids: tuple
    prefix_codebook: dict


class PrefixCacheEngine:
    """Run unpadded batch-size-one requests against one Zip2Zip++ model."""
    def __init__(self, model, compression_config):
        self.model = model.eval()
        if not model.uses_base_token_positions:
            raise ValueError('Prefix snapshots require base_token_end positions')
        self.manager = model.codebook_manager
        self.config = dict(compression_config)
        self.config['pad_token_id'] = self.manager.pad_token_id
        self.device = model.base_model.get_input_embeddings().weight.device
        self.codec = LZWCompressor(**self.config)
        self.eos_id = model.base_model.config.eos_token_id
        self.eos_ids = set(self.eos_id if isinstance(self.eos_id, (list, tuple)) else [self.eos_id])

    def _reset(self):
        self.manager.reset()
        self.manager.internal_codebook_manager = TrimUpdates(
            RustManager(CompressionConfig(**self.config)), self.config['max_subtokens'])

    def _encode(self, ids):
        rows, _, books = self.codec.batch_encode([list(ids)], padding='do_not_pad', truncation=False)
        return list(rows[0]), books[0].to_dict()

    def _book(self):
        books = self.manager.internal_codebook_manager.get_codebooks()
        return {int(k): list(v) for k, v in books[0].to_dict().items()} if books else {}

    def _forward(self, units, total_length, cache=None):
        ids = torch.tensor([units], device=self.device, dtype=torch.long)
        mask = torch.ones((1, total_length), device=self.device, dtype=torch.long)
        return self.model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True)

    @torch.inference_mode()
    def build_snapshot(self, prefix_base_ids):
        base = tuple(map(int, prefix_base_ids))
        if not base or base[-1] not in set(self.config['disabled_ids']) or base[-1] in {self.manager.pad_token_id, 32000}:
            raise ValueError('Prefix must end in a protected disabled ID other than pad/EOS 32000')
        units, _ = self._encode(base)
        self._reset()
        out = self._forward(units, len(units))
        manager = self.manager
        book = self._book()
        m = len(book)
        if sorted(book) != list(range(manager.initial_vocab_size, manager.initial_vocab_size + m)):
            raise ValueError('Prefix codebook does not occupy consecutive slots')
        layers = tuple((layer.keys.detach().clone(), layer.values.detach().clone()) for layer in out.past_key_values.layers)
        if any(k.shape[-2] != len(units) or v.shape[-2] != len(units) for k, v in layers):
            raise ValueError('Prefix cache does not retain the full prefix (sliding cache unsupported)')
        embed = manager.hyper_embedding_weight_cache[0, :m].detach().clone()
        head = manager.hyper_linear_weight_cache[0, :m].detach().clone()
        spans = manager.hyper_token_spans[0, :m].detach().clone()
        offset = int(manager.base_position_offset.item())
        if offset != len(base):
            raise ValueError('Prefix base position offset does not match input length')
        kv_bytes = sum(_bytes(k) + _bytes(v) for k, v in layers)
        return PrefixSnapshot(base, tuple(units), len(units), offset, m, layers, embed, head, spans,
                              kv_bytes, _bytes(embed) + _bytes(head) + _bytes(spans),
                              kv_bytes * len(base) // len(units),
                              tuple(manager.position_ids[0].tolist()), book)

    def _restore(self, snapshot, mode):
        if mode not in ('deep', 'shallow'):
            raise ValueError("kv_copy_mode must be 'deep' or 'shallow'")
        self._reset()
        _, indices = self.manager.internal_codebook_manager.update_codebooks([list(snapshot.prefix_unit_ids)])
        if indices != [list(range(snapshot.prefix_entries))] or self._book() != snapshot.prefix_codebook:
            raise ValueError('Prefix dictionary replay differs from snapshot')
        m, capacity = snapshot.prefix_entries, self.manager.max_codebook_size
        shape = (1, capacity, self.manager.embedding_dim)
        self.manager.hyper_embedding_weight_cache = snapshot.hyper_embed_prefix.new_zeros(shape)
        self.manager.hyper_linear_weight_cache = snapshot.hyper_lm_head_prefix.new_zeros(shape)
        self.manager.hyper_token_spans = snapshot.hyper_spans_prefix.new_zeros((1, capacity))
        self.manager.hyper_embedding_weight_cache[0, :m].copy_(snapshot.hyper_embed_prefix)
        self.manager.hyper_linear_weight_cache[0, :m].copy_(snapshot.hyper_lm_head_prefix)
        self.manager.hyper_token_spans[0, :m].copy_(snapshot.hyper_spans_prefix)
        self.manager.base_position_offset = torch.tensor([[snapshot.base_offset_P]], dtype=torch.long, device=self.device)
        self.manager.runtime_batch_size = 1
        # DynamicCache(ddp_cache_data=...) calls update() and therefore cats
        # even an empty cache, silently copying the tensors in shallow mode.
        # Give every request independent layer objects with explicit ownership.
        cache = DynamicCache()
        for key, value in snapshot.kv_cache_layers:
            layer = DynamicLayer()
            layer.keys = key.clone() if mode == 'deep' else key
            layer.values = value.clone() if mode == 'deep' else value
            layer.dtype, layer.device = key.dtype, key.device
            layer.is_initialized = True
            cache.layers.append(layer)
        return cache

    @torch.inference_mode()
    def run_cold(self, full_base_ids, max_new_base_tokens):
        return self._run(None, full_base_ids, max_new_base_tokens, 'deep')

    @torch.inference_mode()
    def run_with_snapshot(self, snapshot, full_base_ids, max_new_base_tokens, kv_copy_mode='deep'):
        return self._run(snapshot, full_base_ids, max_new_base_tokens, kv_copy_mode)

    def _run(self, snapshot, full_base_ids, budget, mode):
        if budget <= 0:
            raise ValueError('max_new_base_tokens must be positive')
        base = tuple(map(int, full_base_ids))
        if not base:
            raise ValueError('Prompt must not be empty')
        if snapshot is not None and base[:len(snapshot.prefix_base_ids)] != snapshot.prefix_base_ids:
            raise ValueError('Full prompt does not start with snapshot prefix')
        _sync(self.device)
        start = perf_counter()
        units, _ = self._encode(base)
        encoded = perf_counter()
        if snapshot is not None:
            if tuple(units[:snapshot.U_P]) != snapshot.prefix_unit_ids:
                raise ValueError('Compressed prefix differs from snapshot')
            suffix = units[snapshot.U_P:]
            if not suffix:
                raise ValueError('Snapshot request must have a nonempty compressed suffix')
            cache = self._restore(snapshot, mode)
            _sync(self.device)
            restored = perf_counter()
            out = self._forward(suffix, len(units), cache)
        else:
            self._reset()
            restored = perf_counter()
            out = self._forward(units, len(units))
        _sync(self.device)
        prefilled = perf_counter()
        next_id = int(torch.argmax(out.logits[0, -1]).item())
        expansion = self.manager.internal_codebook_manager.get_subtokens(next_id, 0)
        if not expansion:
            raise ValueError(f'No expansion for generated unit {next_id}')
        _sync(self.device)
        first_ready = perf_counter()
        # Save verification evidence before decode mutates the manager. This
        # diagnostic work is excluded from both TTFT and decode/E2E timings.
        rows = len(self.manager.updates_indices[0])
        positions = self.manager.position_ids[0].tolist()
        if snapshot is not None:
            positions = list(snapshot.prefix_position_ids) + positions
        book = self._book()
        first_logits = out.logits[0, -1].detach().float().cpu().clone()
        _sync(self.device)
        decode_start = perf_counter()
        result_units, result_base = [], []
        cache = out.past_key_values
        cache_length = len(units)
        while True:
            result_units.append(next_id)
            result_base.extend(expansion)
            if next_id in self.eos_ids or len(result_base) >= budget:
                break
            cache_length += 1
            out = self._forward([next_id], cache_length, cache)
            cache = out.past_key_values
            next_id = int(torch.argmax(out.logits[0, -1]).item())
            expansion = self.manager.internal_codebook_manager.get_subtokens(next_id, 0)
            if not expansion:
                raise ValueError(f'No expansion for generated unit {next_id}')
        _sync(self.device)
        end = perf_counter()
        return dict(encode_ms=(encoded-start)*1000, restore_ms=(restored-encoded)*1000,
                    prefill_ms=(prefilled-restored)*1000 if snapshot is None else None,
                    suffix_prefill_ms=(prefilled-restored)*1000 if snapshot is not None else None,
                    ttft_ms=(first_ready-start)*1000, decode_ms=(end-decode_start)*1000,
                    e2e_s=(first_ready-start)+(end-decode_start), combiner_rows=rows,
                    full_combiner_rows=len(book), prefill_unit_ids=units,
                    prefill_position_ids=positions, prefill_codebook=book,
                    first_logits=first_logits, generated_unit_ids=result_units,
                    generated_base_ids=result_base)


def cpu_self_test(model_dir=None):
    """Strict random Phi-3 CPU checks; requires the local export's tokenizer/config."""
    import json
    # The existing helper constructs random weights and reads only local configuration.
    sys.dont_write_bytecode = True
    from runtime.request_state_setup import DEFAULT_MODEL_DIR, require_model_dir
    from tokenization.run_model_eval import tiny_model

    model_dir = require_model_dir(model_dir or DEFAULT_MODEL_DIR)
    config = json.loads((model_dir / 'zip2zip_config.json').read_text())['compression']
    model = tiny_model(model_dir)
    engine = PrefixCacheEngine(model, config)
    prefix = [42, 43, 42, 43, 42, 43, 32007]
    snapshot = engine.build_snapshot(prefix)
    assert snapshot.prefix_entries == 3
    original = [tensor.clone() for pair in snapshot.kv_cache_layers for tensor in pair]
    original += [snapshot.hyper_embed_prefix.clone(), snapshot.hyper_lm_head_prefix.clone(),
                 snapshot.hyper_spans_prefix.clone()]
    original_book = dict(snapshot.prefix_codebook)

    # Check the physical aliasing policy as well as subsequent snapshot immutability.
    shallow = engine._restore(snapshot, 'shallow')
    deep = engine._restore(snapshot, 'deep')
    for index, (k, v) in enumerate(snapshot.kv_cache_layers):
        assert shallow.layers[index].keys.data_ptr() == k.data_ptr()
        assert shallow.layers[index].values.data_ptr() == v.data_ptr()
        assert deep.layers[index].keys.data_ptr() != k.data_ptr()
        assert deep.layers[index].values.data_ptr() != v.data_ptr()

    cases = [('no_new', [9]), ('reuse_prefix_only', [42, 43]),
             ('multiple_new', [50, 51, 50, 51, 52, 53, 52, 53]),
             ('single_suffix', [32010])]
    cold_results = {}
    for label, suffix in cases:
        cold = engine.run_cold(prefix + suffix, 8)
        cold_results[label] = cold
        assert cold['prefill_unit_ids'][:snapshot.U_P] == list(snapshot.prefix_unit_ids)
        assert all(cold['prefill_codebook'].get(k) == v for k, v in snapshot.prefix_codebook.items())
        codec_units, codec_book = engine._encode(prefix + suffix)
        assert cold['prefill_unit_ids'] == codec_units
        assert cold['prefill_codebook'] == codec_book
        position = 0
        expected_positions = []
        for unit in codec_units:
            position += len(codec_book[unit]) if unit in codec_book else 1
            expected_positions.append(position - 1)
        assert position == len(prefix + suffix)
        assert cold['prefill_position_ids'] == expected_positions
        new_entries = len(cold['prefill_codebook']) - snapshot.prefix_entries
        if label in ('no_new', 'reuse_prefix_only', 'single_suffix'):
            assert new_entries == 0, (label, new_entries)
        if label == 'reuse_prefix_only':
            assert cold['prefill_unit_ids'][snapshot.U_P:] == [32064]
            assert cold['prefill_codebook'][32064] == [42, 43]
        if label == 'multiple_new':
            assert new_entries >= 2, new_entries

    for label, mode in [('no_new', 'deep'), ('multiple_new', 'shallow'),
                        ('reuse_prefix_only', 'deep'), ('single_suffix', 'shallow'),
                        ('multiple_new', 'deep'), ('no_new', 'shallow'),
                        ('reuse_prefix_only', 'shallow'), ('multiple_new', 'shallow')]:
        suffix = dict(cases)[label]
        cold = cold_results[label]
        cached = engine.run_with_snapshot(snapshot, prefix + suffix, 8, mode)
        assert cold['prefill_unit_ids'] == cached['prefill_unit_ids'], (label, mode, 'units')
        assert cold['prefill_codebook'] == cached['prefill_codebook'], (label, mode, 'dictionary')
        assert cold['prefill_position_ids'] == cached['prefill_position_ids'], (label, mode, 'positions')
        assert cold['generated_unit_ids'] == cached['generated_unit_ids'], (label, mode, 'generated units')
        assert cold['generated_base_ids'] == cached['generated_base_ids'], (label, mode, 'generated base IDs')
        assert cached['combiner_rows'] == len(cold['prefill_codebook']) - snapshot.prefix_entries
        a, b = cold['first_logits'], cached['first_logits']
        assert torch.equal(torch.isneginf(a), torch.isneginf(b)), (label, mode, 'mask')
        finite = torch.isfinite(a) & torch.isfinite(b)
        assert torch.equal(torch.isfinite(a), torch.isfinite(b)), (label, mode, 'finite mask')
        torch.testing.assert_close(a[finite], b[finite], atol=1e-5, rtol=1e-5)
        current = [tensor for pair in snapshot.kv_cache_layers for tensor in pair]
        current += [snapshot.hyper_embed_prefix, snapshot.hyper_lm_head_prefix, snapshot.hyper_spans_prefix]
        assert all(torch.equal(a, b) for a, b in zip(original, current)), (label, mode, 'snapshot mutation')
        assert snapshot.prefix_codebook == original_book
        diff = float((a[finite] - b[finite]).abs().max())
        print(f'PASS {label} {mode}: new_rows={cached["combiner_rows"]}, max_abs_diff={diff:.9g}', flush=True)

    for unsafe in ([42], [42, 32000]):
        try:
            engine.build_snapshot(unsafe)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Unsafe boundary accepted: {unsafe}')
    try:
        engine.run_with_snapshot(snapshot, [41] + prefix[1:] + [9], 8)
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatched base prefix accepted')
    print('PASS unsafe boundaries and mismatched prefix rejected', flush=True)
    print('PASS all CPU prefix snapshot checks', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='Run strict random-model CPU self-test')
    parser.add_argument('--model-dir', type=Path, help='Local Zip2Zip++ model export (or set ZIP2ZIP_MODEL_DIR)')
    args = parser.parse_args()
    if not args.self_test:
        parser.error('pass --self-test to run the CPU self-test')
    cpu_self_test(args.model_dir)
