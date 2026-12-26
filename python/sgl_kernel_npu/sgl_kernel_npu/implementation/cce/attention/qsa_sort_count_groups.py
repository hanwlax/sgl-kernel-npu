# SPDX-License-Identifier: Apache-2.0
"""Sort GBSA block IDs and count valid entries."""

import torch


def qsa_sort_count_groups(indices):
    if (
        indices.ndim != 2
        or indices.shape[1] != 512
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
    ):
        raise ValueError("indices must be a contiguous int32 [rows, 512] tensor")
    return torch.ops.npu.cce_qsa_sort_count_groups(indices)
