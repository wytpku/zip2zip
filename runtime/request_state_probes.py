"""Read-only observations of one Zip2Zip++ generate call on an unpadded prompt."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch


@dataclass
class PrefillObservation:
    kv_length: int
    kv_length_after_prefill: int
    position_ids: list[list[int]]
    last_input_ids: list[int]
    definitions: list[dict[int, list[int]]]
    installed_ids: list[list[int]]
    input_vectors: torch.Tensor
    output_vectors: torch.Tensor
    logits: torch.Tensor
    target_dot: torch.Tensor
    reset_checks: dict[str, bool]


def _cpu_float(tensor):
    # Moving and casting together misreads offset BF16 views on PyTorch 2.5.1 MPS.
    # The explicit copy also keeps CPU snapshots independent of mutable caches.
    return tensor.detach().to(device="cpu", copy=True).float()


def _reset_checks(manager):
    fields = (
        "updates", "updates_indices", "runtime_batch_size",
        "hyper_embedding_weight_cache", "hyper_linear_weight_cache",
        "hyper_token_spans", "base_position_offset", "position_ids",
    )
    checks = {field: getattr(manager, field) is None for field in fields}
    checks["embedding_preparation_cleared"] = not manager._prepared_for_embedding
    checks["rust_codebooks_empty"] = len(manager.internal_codebook_manager.get_codebooks()) == 0
    return checks


def observe_generate(model, target_id, **generate_kwargs):
    """Return the usual generation result and CPU snapshots of its first forward.

    The last input unit and last logit row must correspond to a real prompt
    token in every row. This experiment uses equal lengths and no padding.
    """
    manager = model.codebook_manager
    base = model.base_model
    vocab_size = manager.initial_vocab_size
    slot = target_id - vocab_size
    if not 0 <= slot < manager.max_codebook_size:
        raise ValueError(f"target_id {target_id} is outside the dynamic vocabulary")
    mask = generate_kwargs.get("attention_mask")
    if mask is None or not bool((mask == 1).all()):
        raise ValueError("This prefill probe requires an explicit all-ones attention_mask")

    state = {}

    def capture_before_forward(module, args, kwargs):
        if "kv_length" in state:
            return
        cache = kwargs.get("past_key_values")
        state["kv_length"] = 0 if cache is None else int(cache.get_seq_length())
        state["position_ids"] = kwargs["position_ids"].detach().tolist()

    def capture_embedding(module, args, output):
        if "input_vectors" in state:
            return
        state["last_input_ids"] = args[0][:, -1].detach().tolist()
        state["input_vectors"] = _cpu_float(output[:, -1])

    def capture_head(module, args, output):
        if "logits" in state:
            return
        books = manager.internal_codebook_manager.get_codebooks()
        state["definitions"] = [book.to_dict() for book in books]
        state["installed_ids"] = [
            (row.nonzero().flatten() + vocab_size).tolist()
            for row in manager.installed_slots.detach().cpu()
        ]
        weights = _cpu_float(manager.hyper_linear_weight_cache[:, slot])
        hidden = _cpu_float(args[0][:, -1])
        state["output_vectors"] = weights
        state["target_dot"] = (hidden * weights).sum(dim=-1)
        state["logits"] = _cpu_float(output[:, -1])

    def capture_after_forward(module, args, output):
        if "kv_length_after_prefill" in state:
            return
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("The model did not return a KV cache for prefill")
        state["kv_length_after_prefill"] = int(cache.get_seq_length())

    with ExitStack() as hooks:
        hooks.callback(base.register_forward_pre_hook(capture_before_forward, with_kwargs=True).remove)
        hooks.callback(base.get_input_embeddings().register_forward_hook(capture_embedding).remove)
        hooks.callback(base.get_output_embeddings().register_forward_hook(capture_head).remove)
        hooks.callback(base.register_forward_hook(capture_after_forward).remove)
        result = model.generate(**generate_kwargs)

    state["reset_checks"] = _reset_checks(manager)
    return result, PrefillObservation(**state)
