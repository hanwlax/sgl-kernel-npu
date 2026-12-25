"""Packed KDA prefill with a slot-indexed, V-first recurrent pool."""

import torch

from ...utils.registry import get_impl_by_name, register_impl, register_operator
from .chunk_kda_fwd import chunk_kda_fwd
from .kda_head_padding import kda_k_padding_target, slice_kda_state

_OP = "attention.kda.kda_extend"


def _extend(
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    return_intermediate_states=False,
    total_chunks=None,
):
    from ....implementation.triton.attention.kda.head_padding import (
        boundaries,
        normalize,
        transfer,
    )

    n = query_start_loc.numel() - 1
    if (
        query_start_loc.ndim != 1
        or n <= 0
        or cache_indices.ndim != 1
        or cache_indices.numel() < n
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected N slot indices and N+1 sequence boundaries")
    if (
        q.ndim != 4
        or q.size(0) != 1
        or v.ndim != 4
        or ssm_states.ndim != 4
        or ssm_states.shape[1:] != (v.size(2), v.size(-1), q.size(-1))
        or ssm_states.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected BSND inputs and FP32/BF16 [slots,H,V,K] state")
    if any(
        t.device != q.device
        for t in (k, v, g, beta, ssm_states, cache_indices, query_start_loc)
    ):
        raise ValueError("all KDA inputs must be on the same device")
    kd = q.size(-1)
    if (
        kd <= 0
        or kd % 16
        or q.shape != k.shape
        or q.shape[:2] != v.shape[:2]
        or g.shape != (*v.shape[:-1], kd)
        or q.size(2) <= 0
        or v.size(2) % q.size(2)
    ):
        raise ValueError(
            "expected matching q/k, K a positive multiple of 16 and g per value head"
        )
    target = kda_k_padding_target(kd, v.size(-1)) or kd
    slots = cache_indices[:n]
    initial = transfer(ssm_states, slots, target)
    qn, kn, gn = normalize(q, k, g, target)
    outputs = chunk_kda_fwd(
        qn,
        kn,
        v.contiguous(),
        gn,
        beta.contiguous(),
        initial_state=initial,
        cu_seqlens=boundaries(query_start_loc),
        scale=q.size(-1) ** -0.5,
        chunk_size=64,
        layout="BSND",
        state_v_first=True,
        output_final_state=True,
        output_h=return_intermediate_states,
        total_chunks=total_chunks,
        impl="ascendc",
    )
    transfer(ssm_states, slots, target, outputs[1])
    if return_intermediate_states:
        h = outputs[10]
        if target != kd:
            h = slice_kda_state(h, kd, state_v_first=True)
        return outputs[0], h
    return outputs[0]


register_impl(_OP, "auto")(_extend)
register_impl(_OP, "ascendc")(_extend)


@register_operator(_OP)
def kda_extend(
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    return_intermediate_states=False,
    total_chunks=None,
    impl="auto",
):
    """Normalize packed BSND q/k, run prefill, and update valid [slot,H,V,K] states.

    g and beta must already be activated. auto uses Triton normalization and
    scatter around AscendC prefill. Valid destinations must be distinct.
    Returns output or (output, entering chunk states) when requested.
    """
    return get_impl_by_name(_OP, impl)(
        q,
        k,
        v,
        g,
        beta,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        return_intermediate_states=return_intermediate_states,
        total_chunks=total_chunks,
    )
