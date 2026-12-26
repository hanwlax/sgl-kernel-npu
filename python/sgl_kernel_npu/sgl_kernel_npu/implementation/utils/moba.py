# SPDX-License-Identifier: Apache-2.0
"""Bounded MoBA score workspace and CANN TopK shared by CCE and Triton."""

import torch


def select_tiles(
    q, pos, lengths, ids, keys, block, topk, width, out, score_fn, pack_fn
):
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
            scores = score_fn(x, keys, table, positions, lens, block, width, pitch)
            values, indices = torch.ops.npu.moba_topk(
                scores.view(-1, chunk) if split else scores, k
            )
            if split:
                candidates = pitch // chunk * k
                _, ranks = torch.ops.npu.moba_topk(values.view(rows, candidates), k)
        pack_fn(
            positions, lens, indices, ranks, out[lo : lo + rows], width, k, block, chunk
        )
    return out
