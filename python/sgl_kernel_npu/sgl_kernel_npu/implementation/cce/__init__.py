# SPDX-License-Identifier: Apache-2.0
"""Detect independently built CCE operators from the loaded Torch library."""

import torch

HAS_MOBA_ROUTING = hasattr(torch.ops.npu, "cce_moba_route_scores")
HAS_KDA_HEAD_PADDING = hasattr(torch.ops.npu, "cce_kda_resize_heads")
HAS_ROW_TRANSFER = hasattr(torch.ops.npu, "cce_mapped_rows")
HAS_QSA_SORT_COUNT_GROUPS = hasattr(torch.ops.npu, "cce_qsa_sort_count_groups")
HAS_DEQUANT_MXFP8_WEIGHT = hasattr(torch.ops.npu, "cce_dequant_mxfp8_weight")
