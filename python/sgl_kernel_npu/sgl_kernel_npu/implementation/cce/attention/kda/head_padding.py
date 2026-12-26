# SPDX-License-Identifier: Apache-2.0
"""KDA head padding, normalization and V-first state transfers."""

import torch


def resize(x, dim, axis=-1):
    return torch.ops.npu.cce_kda_resize_heads(x.contiguous(), dim, axis)


def normalize(q, k, g, target):
    return torch.ops.npu.cce_kda_normalize_heads(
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
    torch.ops.npu.cce_kda_transfer_state(
        pool, slots.contiguous(), packed, final is not None
    )
    return packed


def boundaries(x):
    if x.dtype == torch.int64:
        return x.contiguous()
    return torch.ops.npu.cce_kda_cast_boundaries(x.contiguous())
