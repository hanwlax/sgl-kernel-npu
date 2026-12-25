"""Host-side helpers to copy alongside SGLang's graph and pool factories."""

from dataclasses import dataclass

import torch


def lexus25_shared_kv_bytes_per_token(
    *, num_kv_heads, head_dim, num_layers, element_size
):
    if min(num_kv_heads, head_dim, num_layers, element_size) <= 0:
        raise ValueError(
            "positive head, dimension, layer count and element size required"
        )
    return num_kv_heads * head_dim * num_layers * element_size


def layer_split_bytes_per_token(
    *, num_layers, cp_size, head_dim, element_size, shared_kv
):
    if not 1 < cp_size <= num_layers:
        raise ValueError("expected 1 < cp_size <= num_layers")
    owned = (num_layers + cp_size - 1) // cp_size
    buffers = (1 if shared_kv else 2) * owned + 1
    return lexus25_shared_kv_bytes_per_token(
        num_kv_heads=1, head_dim=head_dim, num_layers=buffers, element_size=element_size
    )


def use_lexus25_shared_kv_pool(
    *,
    model_config,
    kv_cache_dtype,
    is_draft_worker,
    modelslim_cache_layout,
    kv_shard_rank,
):
    from sglang.srt.configs.model_config import is_lexus25_flash
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import (
        get_disagg,
        get_memory,
        get_parallel,
        get_spec,
    )
    from sglang.srt.utils import is_npu

    if (
        not is_npu()
        or not is_lexus25_flash(model_config.hf_config)
        or getattr(model_config, "num_key_value_heads", None) != 1
        or kv_cache_dtype not in (torch.float16, torch.bfloat16)
        or is_draft_worker
        or modelslim_cache_layout is not None
        or kv_shard_rank is not None
        or envs.SGLANG_USE_HND_KVCACHE.get()
        or get_memory().enable_hierarchical_cache
    ):
        return False
    pd = get_disagg()
    if pd.disaggregation_mode != "null" and (
        pd.disaggregation_transfer_backend != "ascend"
        or get_memory().enable_unified_memory
        or get_parallel().attn_dcp_size > 1
        or envs.SGLANG_DISAGG_STAGING_BUFFER.get()
    ):
        return False
    return str(get_spec().speculative_algorithm).upper() in ("", "NONE")


@dataclass(frozen=True)
class MobaGraphVariants:
    window_tokens: int
    capture_labels: tuple[str, ...] = ("dense", "sparse")

    def select(self, forward_batch):
        if len(self.capture_labels) == 1:
            return self.capture_labels[0]
        mode = getattr(forward_batch, "_original_forward_mode", None) or getattr(
            forward_batch, "forward_mode", None
        )
        if mode is not None and mode.is_idle():
            return "dense"
        lengths = forward_batch.seq_lens_cpu
        if (
            lengths is not None
            and lengths.device.type == "cpu"
            and lengths.numel()
            and int(lengths.max()) <= self.window_tokens
        ):
            return "dense"
        return "sparse"


def moba_graph_variants(mode, context_length, *, block_size=4, topk=512):
    """A non-None result also disables prefill graphs and enables route upkeep."""
    if mode not in ("dense", "auto", "sparse"):
        raise ValueError("expected dense, auto or sparse")
    if mode == "dense":
        return None
    if block_size <= 0 or topk != 512:
        raise ValueError("GBSA MoBA needs a positive block size and topk=512")
    window = block_size * topk
    if mode == "sparse":
        return MobaGraphVariants(window, ("sparse",))
    if context_length > window:
        return MobaGraphVariants(window)
    return None


def can_run_decode_cuda_graph(
    forward_batch, *, mode, context_length, pd_decode, block_size=4, topk=512
):
    variants = moba_graph_variants(
        mode, context_length, block_size=block_size, topk=topk
    )
    if mode == "dense":
        return True
    selector = variants or MobaGraphVariants(block_size * topk)
    if selector.select(forward_batch) == "dense":
        return True
    return variants is not None and not pd_decode
