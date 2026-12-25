# SPDX-License-Identifier: Apache-2.0
"""Expand E4M3FN checkpoint weights with raw biased exponent bytes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant(w, scales, out, groups, B: tl.constexpr):
    g = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    i = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = g < groups
    bits = tl.load(w + i, valid[:, None], 0).to(tl.int32) & 255
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    sign = (bits & 128) << 24
    normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
    subnormal = (mantissa.to(tl.float32) * (2.0**-9)).to(tl.int32, bitcast=True) | sign
    value = tl.where(exponent == 0, subnormal, normal).to(tl.float32, bitcast=True)
    value = tl.where((bits & 127) == 127, float("nan"), value)
    scale = tl.load(scales + g, valid, 0).to(tl.int32) & 255
    multiplier = (scale << 23).to(tl.float32, bitcast=True)
    tl.store(out + i, value * multiplier[:, None], valid[:, None])


def dequant(weight, scales, dtype):
    if weight.dtype != torch.float8_e4m3fn or dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("expected E4M3FN weights and FP16, BF16 or FP32 output")
    out = weight.new_empty(weight.shape, dtype=dtype)
    if scales.numel():
        _dequant[(triton.cdiv(scales.numel(), 64),)](
            weight.contiguous().view(torch.uint8),
            scales.contiguous(),
            out,
            scales.numel(),
            64,
        )
    return out
