# SPDX-License-Identifier: Apache-2.0
"""Pad MoE row shards and transfer indexed rows."""

import torch


def shard(x, start, valid, size):
    return torch.ops.npu.cce_pad_moe_row_shard(x.contiguous(), start, valid, size)


def mapped_rows(x, ids, dst, pointer, scalar, write):
    torch.ops.npu.cce_mapped_rows(
        x.contiguous(),
        ids.contiguous(),
        dst,
        pointer,
        1.0 if scalar is None else scalar,
        write,
    )
    return dst
