"""FP32 recurrent KDA precision backend.

The recurrent state update is a fused vector reduction/rank-one update, like
the existing recurrent GDN backend. It intentionally avoids BF16 chunk factors.
Auxiliary chunk diagnostics retain the public eleven-output contract; they
are computed separately and do not feed rounded values into the recurrence.
This backend prioritizes precision, not prefill throughput.
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime import driver

from ....torch_native.attention.kda.chunk_kda_fwd import (
    _check_inputs,
    _sequence_first,
)
from .....operators.utils.precision import require_fp32


@triton.jit
def _recurrent_fp32(
    Q,
    K,
    V,
    G,
    BETA,
    INITIAL,
    BOUNDS,
    CHUNK_OFFSETS,
    OUT,
    FINAL,
    CHECKPOINTS,
    WORK: tl.constexpr,
    H: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    CHUNK: tl.constexpr,
    SAVE_CHECKPOINTS: tl.constexpr,
):
    vk = tl.arange(0, BK)
    value_blocks: tl.constexpr = triton.cdiv(VD, BV)
    for task in range(tl.program_id(0), WORK, tl.num_programs(0)):
        value_block = task % value_blocks
        head = task // value_blocks % H
        sequence = task // (value_blocks * H)
        vv = value_block * BV + tl.arange(0, BV)
        state_offset = (
            (sequence.to(tl.int64) * H + head) * VD + vv[:, None]
        ) * KD + vk[None, :]
        mask = (vv[:, None] < VD) & (vk[None, :] < KD)
        state = tl.load(INITIAL + state_offset, mask=mask, other=0).to(tl.float32)
        start = tl.load(BOUNDS + sequence).to(tl.int32)
        end = tl.load(BOUNDS + sequence + 1).to(tl.int32)
        if SAVE_CHECKPOINTS:
            first_chunk = tl.load(CHUNK_OFFSETS + sequence).to(tl.int64)
        for token in range(start, end):
            if SAVE_CHECKPOINTS:
                if (token - start) % CHUNK == 0:
                    chunk = first_chunk + (token - start) // CHUNK
                    offset = ((chunk * H + head) * VD + vv[:, None]) * KD + vk[None, :]
                    tl.store(CHECKPOINTS + offset, state, mask=mask)
            row = token.to(tl.int64) * H + head
            q = tl.load(Q + row * KD + vk, mask=vk < KD, other=0).to(tl.float32)
            k = tl.load(K + row * KD + vk, mask=vk < KD, other=0).to(tl.float32)
            g = tl.load(G + row * KD + vk, mask=vk < KD, other=0).to(tl.float32)
            v = tl.load(V + row * VD + vv, mask=vv < VD, other=0).to(tl.float32)
            beta = tl.load(BETA + row).to(tl.float32)
            state = state * tl.exp(g)[None, :]
            delta = (v - tl.sum(state * k[None, :], axis=1)) * beta
            state = tl.fma(delta[:, None], k[None, :], state)
            output = tl.sum(state * q[None, :], axis=1) * SCALE
            tl.store(OUT + row * VD + vv, output, mask=vv < VD)
        tl.store(FINAL + state_offset, state, mask=mask)


def _inverse_unit_lower(coefficients):
    """Finite geometric product; strict-lower powers vanish after ceil(log2 C)."""
    size = coefficients.shape[-1]
    identity = torch.eye(size, dtype=torch.float32, device=coefficients.device)
    power = -coefficients
    inverse = identity + power
    for _ in range((size - 1).bit_length() - 1):
        power = power @ power
        inverse = inverse + power @ inverse
    return inverse


@torch.no_grad()
def chunk_kda_fwd_fp32(
    q,
    k,
    v,
    g,
    beta,
    *,
    a_log=None,
    dt_bias=None,
    initial_state=None,
    cu_seqlens=None,
    chunk_indices=None,
    layout="BSND",
    scale=1.0,
    chunk_size=64,
    safe_gate=False,
    lower_bound=-5.0,
    use_gate_in_kernel=False,
    state_v_first=False,
    output_final_state=True,
    output_gk=False,
    output_w=False,
    output_u=False,
    output_qg=False,
    output_kg=False,
    output_v_new=False,
    output_h=False,
    total_chunks=None,
):
    require_fp32(q.device, "attention.kda.chunk_kda_fwd")
    packed_graph = cu_seqlens is not None and torch.npu.is_current_stream_capturing()
    # The eager validator reads packed boundaries. During capture only check
    # shapes on the host. All sequence and checkpoint addresses stay on device.
    batch, tokens, heads, hv, kd, vd, bounds, chunks = _check_inputs(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        None if packed_graph else initial_state,
        None if packed_graph else cu_seqlens,
        None if packed_graph else chunk_indices,
        layout,
        chunk_size,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        state_v_first,
    )
    if cu_seqlens is not None and batch != 1:
        raise ValueError("fp32 packed KDA requires batch=1")
    if batch <= 0:
        raise ValueError("fp32 KDA requires a positive batch size")
    nseq = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    checkpoint_count = total_chunks
    if packed_graph:
        if cu_seqlens.dtype != torch.int64 or not 1 <= nseq <= 1024:
            raise ValueError("expected int64 boundaries for 1 to 1024 sequences")
        shape = (nseq, hv, vd, kd) if state_v_first else (nseq, hv, kd, vd)
        if initial_state is not None and (
            initial_state.shape != shape or initial_state.dtype != torch.float32
        ):
            raise ValueError("invalid packed FP32 initial_state shape or dtype")
        # At most one partial chunk per nonempty sequence, plus full chunks.
        nonempty = min(nseq, tokens)
        chunks = nonempty + (tokens - nonempty) // chunk_size
        if chunk_indices is not None:
            if chunk_indices.dtype != torch.int64 or chunk_indices.numel() % 2:
                raise ValueError("chunk_indices must contain int64 pairs")
            count = chunk_indices.numel() // 2
            if checkpoint_count is not None and checkpoint_count != count:
                raise ValueError("total_chunks does not match chunk_indices")
            checkpoint_count = count
        if (
            checkpoint_count is not None
            and not triton.cdiv(tokens, chunk_size) <= checkpoint_count <= chunks
        ):
            raise ValueError("invalid total_chunks for packed graph")
        if output_h and nseq > 1 and checkpoint_count is None:
            raise ValueError(
                "packed graph output_h requires fixed total_chunks or chunk_indices"
            )
    elif total_chunks is not None and total_chunks != chunks:
        raise ValueError("total_chunks does not match cu_seqlens")
    for tensor in (
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        cu_seqlens,
        chunk_indices,
    ):
        if tensor is not None and tensor.device != q.device:
            raise ValueError("all KDA tensors must be on the same NPU")
    if batch * tokens > torch.iinfo(torch.int32).max:
        raise ValueError("fp32 KDA token count exceeds int32 loop bounds")
    if chunk_indices is not None and not packed_graph:
        expected = [
            (i, j)
            for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]))
            for j in range(triton.cdiv(hi - lo, chunk_size))
        ]
        if chunk_indices.reshape(-1, 2).tolist() != [list(x) for x in expected]:
            raise ValueError(
                "chunk_indices must contain canonical sequence/chunk pairs"
            )

    query, key, value = [_sequence_first(t, layout).contiguous() for t in (q, k, v)]
    gate, betas = [_sequence_first(t, layout).float().contiguous() for t in (g, beta)]
    query = query.repeat_interleave(hv // heads, dim=2).contiguous()
    key = key.repeat_interleave(hv // heads, dim=2).contiguous()
    if use_gate_in_kernel:
        if dt_bias is not None:
            gate = gate + dt_bias.reshape(1, 1, hv, kd)
        decay = a_log.reshape(1, 1, hv, 1).exp()
        gate = (
            lower_bound * torch.sigmoid(decay * gate)
            if safe_gate
            else -decay * F.softplus(gate)
        )
    gate = gate.contiguous()
    initial = (
        torch.zeros((nseq, hv, vd, kd), dtype=torch.float32, device=q.device)
        if initial_state is None
        else (
            initial_state if state_v_first else initial_state.transpose(-1, -2)
        ).contiguous()
    )
    device_bounds = (
        torch.arange(batch + 1, device=q.device, dtype=torch.int32) * tokens
        if cu_seqlens is None
        else cu_seqlens.contiguous()
    )
    if cu_seqlens is None:
        chunk_offsets = torch.arange(batch, device=q.device, dtype=torch.int32) * chunks
    else:
        device_bounds = device_bounds.reshape(-1)
        counts = (device_bounds[1:] - device_bounds[:-1] + chunk_size - 1) // chunk_size
        chunk_offsets = (counts.cumsum(0) - counts).int()
    out = torch.empty((batch, tokens, hv, vd), dtype=q.dtype, device=q.device)
    final = torch.empty_like(initial)
    save_checkpoints = output_h or output_v_new
    checkpoint = (
        torch.zeros((batch * chunks, hv, vd, kd), dtype=torch.float32, device=q.device)
        if save_checkpoints
        else final
    )
    work = nseq * hv * triton.cdiv(vd, 16)
    properties = driver.active.utils.get_device_properties(q.device.index)
    cores = min(work, properties["num_vectorcore"])
    _recurrent_fp32[(cores,)](
        query,
        key,
        value,
        gate,
        betas,
        initial,
        device_bounds,
        chunk_offsets,
        out,
        final,
        checkpoint,
        work,
        hv,
        kd,
        vd,
        triton.next_power_of_2(kd),
        16,
        scale,
        chunk_size,
        save_checkpoints,
    )

    if packed_graph:
        # Pack diagnostics in a static upper bound of zero-padded chunks.
        # Recompute the mapping on every replay, including empty sequences.
        positions = torch.arange(tokens, device=q.device)
        seq = (positions[:, None] >= device_bounds[None, 1:]).sum(1).clamp_max(nseq - 1)
        packed_rows = (
            positions
            - device_bounds.index_select(0, seq)
            + chunk_offsets.index_select(0, seq).long() * chunk_size
        )
        tokens = chunks * chunk_size

        def pad_chunks(t):
            dst = t.new_zeros((1, tokens, *t.shape[2:]))
            return dst.index_copy_(1, packed_rows, t)

        query, key, value, gate, betas = map(
            pad_chunks, (query, key, value, gate, betas)
        )
        bounds = [0, tokens]
    # Diagnostics are rounded only for their returned tensors, never for O/S.
    aqk = torch.zeros((batch, hv, tokens, chunk_size), dtype=q.dtype, device=q.device)
    akk = torch.zeros_like(aqk)
    gk = (
        torch.empty((batch, hv, tokens, kd), dtype=torch.float32, device=q.device)
        if output_gk
        else None
    )
    w = (
        torch.empty((batch, hv, tokens, kd), dtype=q.dtype, device=q.device)
        if output_w
        else None
    )
    u = (
        torch.empty((batch, hv, tokens, vd), dtype=q.dtype, device=q.device)
        if output_u
        else None
    )
    qg = (
        torch.empty_like(w)
        if output_qg and w is not None
        else (
            torch.empty((batch, hv, tokens, kd), dtype=q.dtype, device=q.device)
            if output_qg
            else None
        )
    )
    kg = (
        torch.empty_like(qg)
        if output_kg and qg is not None
        else (
            torch.empty((batch, hv, tokens, kd), dtype=q.dtype, device=q.device)
            if output_kg
            else None
        )
    )
    v_new = (
        torch.empty((batch, hv, tokens, vd), dtype=q.dtype, device=q.device)
        if output_v_new
        else None
    )
    for b in range(batch):
        chunk_id = 0
        sequences = (
            [(0, tokens)] if cu_seqlens is None else list(zip(bounds[:-1], bounds[1:]))
        )
        for lo, hi in sequences:
            for start in range(lo, hi, chunk_size):
                end = min(start + chunk_size, hi)
                size = end - start
                qc = query[b, start:end].float().transpose(0, 1)
                kc = key[b, start:end].float().transpose(0, 1)
                vc = value[b, start:end].float().transpose(0, 1)
                bc = betas[b, start:end].transpose(0, 1)
                gc = gate[b, start:end].transpose(0, 1).cumsum(1)
                difference = gc[:, :, None, :] - gc[:, None, :, :]
                decay_matrix = difference.clamp(
                    -80 * math.log(2), 80 * math.log(2)
                ).exp()
                scores = torch.einsum("hik,hjk,hijk->hij", qc, kc, decay_matrix)
                gram = torch.einsum("hik,hjk,hijk->hij", kc, kc, decay_matrix)
                inverse = _inverse_unit_lower((gram * bc[:, :, None]).tril(-1))
                aqk[b, :, start:end, :size] = (scores * scale).tril().to(q.dtype)
                akk[b, :, start:end, :size] = inverse.to(q.dtype)
                if gk is not None:
                    gk[b, :, start:end] = gc * 1.4426950408889634
                if w is not None or v_new is not None:
                    wc = inverse @ (
                        kc
                        * gc.clamp(-80 * math.log(2), 80 * math.log(2)).exp()
                        * bc[:, :, None]
                    )
                    if w is not None:
                        w[b, :, start:end] = wc.to(q.dtype)
                if u is not None or v_new is not None:
                    uc = inverse @ (vc * bc[:, :, None])
                    if u is not None:
                        u[b, :, start:end] = uc.to(q.dtype)
                if qg is not None:
                    qg[b, :, start:end] = (
                        qc * gc.clamp(-80 * math.log(2), 80 * math.log(2)).exp()
                    ).to(q.dtype)
                if kg is not None:
                    kg[b, :, start:end] = (
                        kc
                        * (gc[:, -1:] - gc)
                        .clamp(-80 * math.log(2), 80 * math.log(2))
                        .exp()
                    ).to(q.dtype)
                if v_new is not None:
                    entering = checkpoint[b * chunks + chunk_id].transpose(-1, -2)
                    v_new[b, :, start:end] = (uc - wc @ entering).to(q.dtype)
                chunk_id += 1
    h = checkpoint.reshape(batch, chunks, hv, vd, kd).to(q.dtype) if output_h else None
    if packed_graph:
        aqk, akk, gk, w, u, qg, kg, v_new = [
            t.index_select(2, packed_rows) if t is not None else None
            for t in (aqk, akk, gk, w, u, qg, kg, v_new)
        ]
        if h is not None and checkpoint_count is not None:
            h = h[:, :checkpoint_count]
    if not state_v_first:
        final = final.transpose(-1, -2).contiguous()
        if h is not None:
            h = h.transpose(-1, -2).contiguous()
    if layout in ("TND", "NTD"):
        out = out.squeeze(0)
        aqk, akk = aqk.squeeze(0), akk.squeeze(0)
        gk, w, u, qg, kg, v_new, h = [
            t.squeeze(0) if t is not None else None
            for t in (gk, w, u, qg, kg, v_new, h)
        ]
    return (
        out,
        final if output_final_state else None,
        gk,
        aqk,
        akk,
        w,
        u,
        qg,
        kg,
        v_new,
        h,
    )
