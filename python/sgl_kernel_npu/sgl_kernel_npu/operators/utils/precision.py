"""Explicit, opt-in precision routing for the existing automatic interfaces."""

import os

import torch


def fp32_requested(operator):
    name = f"SGL_KERNEL_NPU_{operator}_PRECISION"
    value = os.environ.get(name, "fast").lower()
    if value not in ("fast", "fp32"):
        raise ValueError(f"{name} must be 'fast' or 'fp32', got {value!r}")
    return value == "fp32"


def require_fp32(device, operator):
    """Reject reduced-precision matrix multiplication."""
    if device.type != "npu":
        raise ValueError(f"{operator} impl='fp32' requires NPU tensors")
    if torch.npu.matmul.allow_hf32:
        raise RuntimeError(
            f"{operator} impl='fp32' requires torch.npu.matmul.allow_hf32=False"
        )
