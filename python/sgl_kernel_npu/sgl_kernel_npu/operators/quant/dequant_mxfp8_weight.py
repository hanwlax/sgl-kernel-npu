"""Checkpoint MXFP8 weight expansion with raw UE8M0 scales."""

import torch

from ...implementation.cce import HAS_DEQUANT_MXFP8_WEIGHT
from ...implementation.cce.quant.dequant_mxfp8_weight import dequant
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "quant.dequant_mxfp8_weight"


@register_impl(_OP, "auto", supported_generations=[Generation.ARCH35])
@register_impl(_OP, "cce", supported_generations=[Generation.ARCH35])
def _decode(weight, weight_scale, out_dtype):
    if not HAS_DEQUANT_MXFP8_WEIGHT:
        raise RuntimeError("Rebuild the wheel with cce_dequant_mxfp8_weight")
    return dequant(weight, weight_scale, out_dtype)


@register_operator(_OP)
def dequant_mxfp8_weight(
    weight, weight_scale, out_dtype=torch.bfloat16, *, impl="auto"
):
    """Decode [..., K] MXFP8 weights with [..., K/32] uint8 exponent bytes."""
    if (
        weight.size(-1) % 32
        or weight_scale.shape != (*weight.shape[:-1], weight.size(-1) // 32)
        or weight_scale.dtype != torch.uint8
        or weight.device != weight_scale.device
    ):
        raise ValueError(
            "expected one raw uint8 scale per 32 weights on the same device"
        )
    return get_impl_by_name(_OP, impl)(weight, weight_scale, out_dtype)
