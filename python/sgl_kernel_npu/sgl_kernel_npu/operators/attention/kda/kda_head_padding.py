"""Zero-pad asymmetric KDA heads before AscendC prefill."""

from __future__ import annotations

import torch

from ....implementation.cce import HAS_KDA_HEAD_PADDING


def _padding_kernels():
    if HAS_KDA_HEAD_PADDING:
        from ....implementation.cce.attention.kda import head_padding
    else:
        from ....implementation.triton.attention.kda import head_padding

    return head_padding


def _resize(x, dim, axis=-1):
    return _padding_kernels().resize(x, dim, axis)


def kda_k_padding_target(head_k_dim: int, head_v_dim: int) -> int | None:
    """Return the padded K dimension, or ``None`` when no padding is needed.

    Padding is intentionally limited to the shape the Ascend kernel fast path
    supports (``K == V == 128``).  Other asymmetric shapes keep the existing
    generic path instead of being silently approximated.
    """

    if head_k_dim < head_v_dim and head_v_dim == 128:
        return head_v_dim
    return None


def pad_last_dim(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Right-pad ``tensor``'s last dimension with zeros to ``target_dim``."""

    pad = target_dim - tensor.shape[-1]
    if pad < 0:
        raise ValueError(
            f"cannot pad last dimension {tensor.shape[-1]} down to {target_dim}"
        )
    if pad == 0:
        return tensor
    return _resize(tensor, target_dim)


def pad_kda_state(
    state: torch.Tensor, target_k_dim: int, *, state_v_first: bool
) -> torch.Tensor:
    """Pad the K dimension of a KDA recurrent state with zeros."""

    if state_v_first:
        return pad_last_dim(state, target_k_dim)
    pad = target_k_dim - state.shape[-2]
    if pad < 0:
        raise ValueError(
            f"cannot pad K dimension {state.shape[-2]} down to {target_k_dim}"
        )
    if pad == 0:
        return state
    return _resize(state, target_k_dim, -2)


def slice_kda_state(
    state: torch.Tensor, target_k_dim: int, *, state_v_first: bool
) -> torch.Tensor:
    """Drop the K padding from a KDA recurrent state or intermediate state."""

    axis = -1 if state_v_first else -2
    if not 0 <= target_k_dim <= state.size(axis):
        raise ValueError("invalid K slice")
    return _resize(state, target_k_dim, axis)
