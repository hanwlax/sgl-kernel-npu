from typing import Optional

import torch

from ...utils.generation import Generation
from ...utils.precision import fp32_requested
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from .kda_head_padding import (
    kda_k_padding_target,
    pad_kda_state,
    pad_last_dim,
    slice_kda_state,
)

_torch_native_fn = None


def store_kda_state_(pool, source_indices, final_state):
    """Write [N,H,V,K] states to distinct active slots, skipping negative IDs.

    Use the device-masked scatter for a single layer and a single step.
    It preserves slot zero when padding and a real slot zero share a batch.
    """
    from ...mamba.speculative_state_scatter import speculative_state_scatter

    if (
        pool.ndim != 4
        or final_state.ndim != 4
        or source_indices.ndim != 1
        or source_indices.numel() != final_state.size(0)
        or source_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected [slots,H,V,K], integer [N] and [N,H,V,K]")
    rows = torch.arange(final_state.size(0), dtype=torch.int32, device=pool.device)
    speculative_state_scatter(
        pool.unsqueeze(0),
        final_state.to(pool.dtype).unsqueeze(0).unsqueeze(2),
        source_indices,
        rows,
        torch.zeros_like(rows),
    )
    return pool


@register_impl("attention.kda.chunk_kda_fwd", "ascendc")
def _ascendc_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
    total_chunks: Optional[int] = None,
):
    # Preserve the public shape contract, including optional diagnostics.
    # Padding must not hide malformed K dimensions from the native checks.
    kd = q.size(-1)
    target = kda_k_padding_target(kd, v.size(-1))
    if target is not None:
        if kd <= 0 or kd % 16:
            raise RuntimeError("chunk_kda_fwd: K/V must be multiples of 16")
        if k.shape != q.shape or g.size(-1) != kd:
            raise RuntimeError("chunk_kda_fwd: q, k and g must agree on K")
        q, k, g = (pad_last_dim(x, target) for x in (q, k, g))
        heads = v.size(-2 if layout in ("BSND", "TND") else -3)
        if initial_state is None:
            # On Ascend 950 the implicit-zero path loses parts of the final
            # state for short sequences with 64 heads. Give the padded path
            # an explicit zero seed, also for packed batches.
            sequences = q.size(0) if layout in ("BSND", "BNSD") else 1
            if cu_seqlens is not None:
                sequences = max(0, cu_seqlens.numel() - 1)
            initial_state = q.new_zeros(
                (sequences, heads, target, target), dtype=torch.float32
            )
        else:
            if initial_state.size(-1 if state_v_first else -2) != kd:
                raise RuntimeError(
                    "chunk_kda_fwd: initial_state has the wrong K dimension"
                )
            initial_state = pad_kda_state(
                initial_state, target, state_v_first=state_v_first
            )
        if dt_bias is not None:
            dt_bias = pad_last_dim(dt_bias.reshape(heads, kd), target).flatten()

    outputs = torch.ops.npu.chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
        # The legacy FLA binding predates this optional argument.
        **({"total_chunks": total_chunks} if total_chunks is not None else {}),
    )

    if target is None:
        return outputs
    result = list(outputs)
    for i in (1, 10):  # final and entering chunk states
        if result[i] is not None:
            result[i] = slice_kda_state(result[i], kd, state_v_first=state_v_first)
    for i in (2, 5, 7, 8):  # gk, w, qg, kg
        if result[i] is not None:
            result[i] = slice_kda_state(result[i], kd, state_v_first=True)
    return tuple(result)


@register_impl("attention.kda.chunk_kda_fwd", "torch_native")
def _torch_native_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
    total_chunks: Optional[int] = None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.kda.chunk_kda_fwd import (
            chunk_kda_fwd,
        )

        _torch_native_fn = chunk_kda_fwd
    return _torch_native_fn(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
        total_chunks=total_chunks,
    )


@register_impl(
    "attention.kda.chunk_kda_fwd", "fp32", supported_generations={Generation.ARCH35}
)
def _fp32_impl(*args, **kwargs):
    from ....implementation.triton.attention.kda.recurrent_fp32 import (
        chunk_kda_fwd_fp32,
    )

    return chunk_kda_fwd_fp32(*args, **kwargs)


@register_impl("attention.kda.chunk_kda_fwd", "auto")
def _auto_impl(*args, **kwargs):
    implementation = "fp32" if fp32_requested("KDA") else "ascendc"
    return get_impl_by_name("attention.kda.chunk_kda_fwd", implementation)(
        *args, **kwargs
    )


@register_operator("attention.kda.chunk_kda_fwd")
def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    layout: str = "BSND",
    scale: float = 1.0,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float = -5.0,
    use_gate_in_kernel: bool = False,
    state_v_first: bool = False,
    output_final_state: bool = True,
    output_gk: bool = False,
    output_w: bool = False,
    output_u: bool = False,
    output_qg: bool = False,
    output_kg: bool = False,
    output_v_new: bool = False,
    output_h: bool = False,
    total_chunks: Optional[int] = None,
    impl="auto",
):
    """Run fused per-channel KDA prefill; auto selects AscendC.

    For K < V = 128, AscendC pads K internally and restores all output
    widths. Pass the original K**-0.5 as scale for normalized attention.

    Args:
        q: (B, S, H, K) bfloat16 (layout-dependent, see ``layout``).
        k: (B, S, H, K) bfloat16, same shape as q.
        v: (B, S, HV, V) bfloat16.
        g: (B, S, HV, K) float32 or bfloat16 log decay, or raw gate when activated internally.
        beta: (B, S, HV) float32 or bfloat16 delta coefficient.
        a_log: (HV,) float32 gate decay parameter, required when use_gate_in_kernel.
        dt_bias: (HV*K,) float32 gate bias.
        initial_state: (N, HV, K, V) [or (N, HV, V, K) when state_v_first] float32.
        cu_seqlens: (N+1,) int64 varlen sequence boundaries.
        chunk_indices: (2*NC,) int64 canonical (seq_id, chunk_id) pairs.
        layout: one of "BSND", "BNSD", "TND", "NTD".
        scale: query scaling factor, usually K^(-0.5).
        chunk_size: 64 or 128.
        safe_gate: whether to use a bounded gate.
        lower_bound: safe gate lower bound in [-5, 0).
        use_gate_in_kernel: whether to compute the activated gate in-kernel.
        state_v_first: whether the state tensors have (V, K) last two dims.
        output_final_state: return the FP32 final recurrent state; default True.
        output_gk: return chunk-local cumulative log2 decay; default False.
        output_w: return transformed keys; default False.
        output_u: return transformed values; default False.
        output_qg: return gated queries; default False.
        output_kg: return keys decayed to each chunk end; default False.
        output_v_new: return values corrected by the entering state; default False.
        output_h: return entering chunk states; default False.
        total_chunks: optional precomputed total chunk count across packed
            sequences. When supplied with ``cu_seqlens``, skips the host D2H
            sync used to derive and validate ``total_chunks``.
        impl: "auto" (AscendC), "ascendc", "torch_native", or arch35 "fp32".
            SGL_KERNEL_NPU_KDA_PRECISION=fp32 routes auto to the graph-compatible precision
            backend. It retains all eleven outputs and requires HF32 matmul to be disabled.
            For packed graph capture with output_h and multiple sequences,
            specify a fixed total_chunks or pass fixed-size chunk_indices. The default remains fast.

    Returns:
        A tuple of length 11:
        (attn_out, final_state?, gk?, aqk_out, akk_out, w?, u?, qg?, kg?, v_new?, h?).
        attn_out: (B, S, HV, V) [or (T, HV, V) for rank-3 layouts].
        final_state: (N, HV, K, V) [or (N, HV, V, K) when state_v_first] float32.
        gk: (B, HV, S, K) [or (HV, S, K)] float32.
        aqk_out/akk_out: (B, HV, S, C) [or (HV, S, C)].
        w/qg/kg: (B, HV, S, K) [or (HV, S, K)].
        u/v_new: (B, HV, S, V) [or (HV, S, V)].
        h: (B, NC, HV, K, V) [or (NC, HV, K, V)]; K/V swap when
            state_v_first=True. Unrequested optional outputs are None.

    Example:
        >>> from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd
        >>> q = torch.randn(1, 64, 1, 128, device="npu", dtype=torch.bfloat16)
        >>> k, v = torch.randn_like(q), torch.randn_like(q)
        >>> g = torch.full(q.shape, -0.01, device=q.device, dtype=torch.float32)
        >>> beta = torch.full(q.shape[:-1], 0.5, device=q.device, dtype=torch.float32)
        >>> outputs = chunk_kda_fwd(q, k, v, g, beta, scale=128**-0.5)
        >>> outputs[0].shape
        torch.Size([1, 64, 1, 128])
    """
    return get_impl_by_name("attention.kda.chunk_kda_fwd", impl)(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=scale,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        state_v_first=state_v_first,
        output_final_state=output_final_state,
        output_gk=output_gk,
        output_w=output_w,
        output_u=output_u,
        output_qg=output_qg,
        output_kg=output_kg,
        output_v_new=output_v_new,
        output_h=output_h,
        total_chunks=total_chunks,
    )
