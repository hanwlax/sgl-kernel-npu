# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 CCE bindings. All device work runs on the caller's NPU stream."""

import torch

from ..utils.moba import select_tiles

_ops = torch.ops.npu


def _dense(x):
    return None if x is None else x.contiguous()


def route_mean(keys, cache, ids, block_size, positions=None, lengths=None, graph=False):
    _ops.lexus25_route(
        keys,
        cache,
        ids.contiguous(),
        block_size,
        _dense(positions),
        _dense(lengths),
        graph,
    )


def validate(pos, slots, capacity, block):
    errors = _ops.lexus25_validate(
        pos.contiguous(), slots.contiguous(), capacity, block
    )
    if any(errors.tolist()):
        raise RuntimeError(
            "MoBA requires in-range block-aligned KV slots at block ends"
        )


def select(q, pos, lengths, ids, keys, block, topk, width, out):
    return select_tiles(
        q,
        pos,
        lengths,
        ids,
        keys,
        block,
        topk,
        width,
        out,
        _ops.lexus25_scores,
        _ops.lexus25_pack,
    )


def table(x, ids, width, step, capacity, columns=None):
    return _ops.lexus25_table(
        x, ids.contiguous(), width, step, capacity or 2147483647, _dense(columns)
    )


def reorder(x, h, m, t):
    if x.size(1) != h * (m + t):
        raise ValueError("invalid packed query shape")
    return _ops.lexus25_reorder(x.contiguous(), h, m)


def pool(q, divisor):
    return _ops.lexus25_pool(q if q.stride(-1) == 1 else q.contiguous(), divisor)


def shard(x, start, valid, size):
    return _ops.lexus25_shard(x.contiguous(), start, valid, size)


def positive(x):
    return _ops.lexus25_positive(x.contiguous())


def resize(x, dim, axis=-1):
    return _ops.lexus25_resize(x.contiguous(), dim, axis)


def normalize(q, k, g, target):
    return _ops.lexus25_normalize(
        q.contiguous(), k.contiguous(), g.contiguous(), target
    )


def transfer(pool, slots, target, final=None):
    cap, h, v, _ = pool.shape
    if cap < 1 or not pool[0].is_contiguous():
        raise ValueError("expected contiguous [H,V,K] per pool slot")
    packed = (
        pool.new_empty((slots.numel(), h, v, target), dtype=torch.float32)
        if final is None
        else final.contiguous()
    )
    _ops.lexus25_state(pool, slots.contiguous(), packed, final is not None)
    return packed


def boundaries(x):
    if x.dtype == torch.int64:
        return x.contiguous()
    return _ops.lexus25_boundaries(x.contiguous())


def dequant(weight, scales, dtype):
    if weight.dtype != torch.float8_e4m3fn or dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("expected E4M3FN weights and FP16, BF16 or FP32 output")
    return _ops.lexus25_dequant(
        weight.contiguous().view(torch.uint8), scales.contiguous(), dtype
    )


def qsa_sort_count_groups(indices):
    if (
        indices.ndim != 2
        or indices.shape[1] != 512
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
    ):
        raise ValueError("indices must be a contiguous int32 [rows, 512] tensor")
    return _ops.lexus25_sort(indices)
