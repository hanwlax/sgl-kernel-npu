# SPDX-License-Identifier: Apache-2.0
"""Pad MoE row shards and transfer indexed rows."""

import torch

from .. import HAS_ROW_TRANSFER


def _require_row_transfer():
    if not HAS_ROW_TRANSFER:
        raise RuntimeError("Rebuild the wheel with cce_row_transfer")


def shard(x, start, valid, size):
    _require_row_transfer()
    return torch.ops.npu.cce_pad_moe_row_shard(x.contiguous(), start, valid, size)


def mapped_rows(x, ids, dst, pointer, scalar, write):
    _require_row_transfer()
    torch.ops.npu.cce_mapped_rows(
        x.contiguous(),
        ids.contiguous(),
        dst,
        pointer,
        1.0 if scalar is None else scalar,
        write,
    )
    return dst
