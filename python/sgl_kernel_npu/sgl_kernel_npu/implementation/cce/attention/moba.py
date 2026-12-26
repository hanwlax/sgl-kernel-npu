# SPDX-License-Identifier: Apache-2.0
"""Shared-KV MoBA routing and decode metadata."""

import torch

from ...utils.moba import select_tiles

_ops = torch.ops.npu


def _dense(x):
    return None if x is None else x.contiguous()


def route_mean(keys, cache, ids, block_size, positions=None, lengths=None, graph=False):
    _ops.cce_moba_route_mean(
        keys,
        cache,
        ids.contiguous(),
        block_size,
        _dense(positions),
        _dense(lengths),
        graph,
    )


def validate(pos, slots, capacity, block):
    errors = _ops.cce_moba_validate_slots(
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
        _ops.cce_moba_route_scores,
        _ops.cce_moba_pack_topk,
    )


def table(x, ids, width, step, capacity, columns=None):
    return _ops.cce_moba_gather_table(
        x, ids.contiguous(), width, step, capacity or 2147483647, _dense(columns)
    )


def reorder(x, h, m, t):
    if x.size(1) != h * (m + t):
        raise ValueError("invalid packed query shape")
    return _ops.cce_moba_reorder_query(x.contiguous(), h, m)


def pool(q, divisor):
    return _ops.cce_moba_pool_query(q if q.stride(-1) == 1 else q.contiguous(), divisor)


def positive(x):
    return _ops.cce_moba_clamp_lengths(x.contiguous())


def decode_boundaries(ids):
    return _ops.cce_moba_decode_boundaries(ids)
