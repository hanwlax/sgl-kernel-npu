# SPDX-License-Identifier: Apache-2.0
"""Shared-KV MoBA routing and decode metadata."""

import torch

from .. import HAS_MOBA_ROUTING
from ..data_move import row_transfer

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
    """Bound score tiles to 4M elements, then reduce long rows in two stages."""
    if not q.size(0):
        return out
    chunk = 8192
    split = width > 65536 and topk <= chunk
    pitch = ((width + chunk - 1) // chunk) * chunk if split else width
    k = min(topk - 1, width)
    if k and not keys.size(0):
        raise ValueError("empty route cache")
    tile = max(1, (4 << 20) // max(pitch, 1))
    pos = pos.contiguous()
    if lengths is not None:
        lengths = lengths.contiguous()
    if ids.stride(-1) != 1:
        ids = ids.contiguous()
    for lo in range(0, q.size(0), tile):
        x = q[lo : lo + tile].contiguous()
        rows = x.size(0)
        positions = pos[lo : lo + rows]
        lens = None if lengths is None else lengths[lo : lo + rows]
        indices = ranks = None
        if k:
            table = ids if lens is None else ids[lo : lo + rows]
            scores = _ops.cce_moba_route_scores(
                x, keys, table, positions, lens, block, width, pitch
            )
            values, indices = _ops.moba_topk(
                scores.view(-1, chunk) if split else scores, k
            )
            if split:
                candidates = pitch // chunk * k
                _, ranks = _ops.moba_topk(values.view(rows, candidates), k)
        _ops.cce_moba_pack_topk(
            positions, lens, indices, ranks, out[lo : lo + rows], width, k, block, chunk
        )
    return out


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
    if not HAS_MOBA_ROUTING:
        raise RuntimeError("Rebuild the wheel with cce_moba_routing")
    return _ops.cce_moba_decode_boundaries(ids)


def mapped_rows(x, ids, dst=None, scale=None):
    """Contiguous row gather or masked scatter with optional scalar conversion."""
    write = dst is not None
    if ids.device != x.device or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected device row indices")
    if not write:
        dst = x.new_empty((ids.numel(), *x.shape[1:]))
    if (
        dst.device != x.device
        or not dst.is_contiguous()
        or dst.shape[1:] != x.shape[1:]
        or (write and ids.numel() != x.size(0))
    ):
        raise ValueError("expected compatible source and destination rows")
    if not ids.numel():
        return dst
    pointer = scale if isinstance(scale, torch.Tensor) else None
    if pointer is not None and (pointer.numel() != 1 or pointer.device != x.device):
        raise ValueError("expected a scalar scale on the cache device")
    scalar = float(scale) if pointer is None and scale is not None else None
    return row_transfer.mapped_rows(x, ids, dst, pointer, scalar, write)
