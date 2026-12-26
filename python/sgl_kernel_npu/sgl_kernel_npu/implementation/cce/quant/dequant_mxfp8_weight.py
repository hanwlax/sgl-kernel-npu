# SPDX-License-Identifier: Apache-2.0
"""Decode E4M3FN weights using raw UE8M0 exponent bytes."""

import torch


def dequant(weight, scales, dtype):
    if weight.dtype != torch.float8_e4m3fn or dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("expected E4M3FN weights and FP16, BF16 or FP32 output")
    return torch.ops.npu.cce_dequant_mxfp8_weight(
        weight.contiguous().view(torch.uint8), scales.contiguous(), dtype
    )
