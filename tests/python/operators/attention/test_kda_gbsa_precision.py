"""Independent CPU-FP64 checks for the opt-in KDA/GBSA precision paths.

Run on an otherwise reserved ARCH35 device with HF32 disabled. Import the
package before initializing the NPU so that its custom OPP path is registered.
"""

import importlib
from types import SimpleNamespace

import pytest
import sgl_kernel_npu  # noqa: F401
import torch
import torch.nn.functional as F

from sgl_kernel_npu.operators.attention.generic_block_sparse_attention import (
    generic_block_sparse_attention,
)
from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd, fused_kda_gate
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware


@pytest.fixture(autouse=True)
def precision_mode():
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("KDA/GBSA precision regression requires ARCH35")
    original = torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32 = False
        yield
    finally:
        torch.npu.matmul.allow_hf32 = original


def _score(actual, reference):
    actual = actual.cpu().double()
    error = (actual - reference).abs()
    relative = error / (reference.abs() + 1e-7)
    return (
        (error.square().mean() / reference.square().mean().clamp_min(1e-30)).sqrt(),
        relative.mean(),
        relative.max(),
    )


def _layout(tensor, layout):
    if layout == "BSND":
        return tensor
    if layout == "BNSD":
        return tensor.transpose(1, 2).contiguous()
    tensor = tensor.squeeze(0)
    return tensor if layout == "TND" else tensor.transpose(0, 1).contiguous()


@pytest.mark.parametrize(
    "layout,batch,lengths,heads,hv,kd,chunk,state_v_first,activate",
    [
        ("BSND", 2, [65], 2, 4, 64, 64, True, False),
        ("BNSD", 1, [3, 65], 2, 4, 64, 128, False, True),
        ("TND", 1, [0, 1, 64], 2, 4, 128, 64, True, True),
        ("NTD", 1, [3, 65], 2, 4, 64, 64, False, False),
        ("BSND", 1, [129], 16, 16, 64, 64, True, False),
        ("BSND", 1, [3, 65], 64, 64, 64, 64, True, True),
    ],
)
def test_kda_fp32_contract(
    layout,
    batch,
    lengths,
    heads,
    hv,
    kd,
    chunk,
    state_v_first,
    activate,
    monkeypatch,
):
    torch.manual_seed(503 + hv)
    tokens, vd = sum(lengths), 128
    q, k = [
        F.normalize(
            torch.randn(batch, tokens, heads, kd, device="cpu"), dim=-1
        ).bfloat16()
        for _ in range(2)
    ]
    v = torch.randn(batch, tokens, hv, vd, device="cpu").bfloat16()
    raw = torch.randn(batch, tokens, hv, kd, device="cpu").bfloat16()
    beta = torch.rand(batch, tokens, hv, device="cpu")
    gate = -5 * raw.double().sigmoid() if activate else -raw.double().abs() - 0.04
    gate_input = raw if activate else gate.float()
    packed = len(lengths) > 1
    nseq = len(lengths) if packed else batch
    initial = torch.randn(nseq, hv, vd, kd, device="cpu") * 0.01
    initial_device = (
        (initial if state_v_first else initial.transpose(-1, -2)).contiguous().npu()
    )
    before = initial_device.clone()
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    indices = [
        (i, j)
        for i, length in enumerate(lengths)
        for j in range((length + chunk - 1) // chunk)
    ]
    kwargs = dict(
        initial_state=initial_device,
        layout=layout,
        chunk_size=chunk,
        state_v_first=state_v_first,
        scale=kd**-0.5,
        use_gate_in_kernel=activate,
        safe_gate=activate,
        a_log=torch.zeros(hv, device="npu") if activate else None,
        dt_bias=torch.zeros(hv * kd, device="npu") if activate else None,
        cu_seqlens=(
            torch.tensor(bounds, dtype=torch.int64, device="npu") if packed else None
        ),
        chunk_indices=(
            torch.tensor(indices, dtype=torch.int64, device="npu") if packed else None
        ),
        total_chunks=len(indices),
        **{
            name: True
            for name in (
                "output_gk",
                "output_w",
                "output_u",
                "output_qg",
                "output_kg",
                "output_v_new",
                "output_h",
            )
        },
    )
    args = [_layout(t, layout).npu() for t in (q, k, v, gate_input, beta)]
    result = chunk_kda_fwd(*args, **kwargs, impl="fp32")
    torch.npu.synchronize()
    state = initial.double().clone()
    expected = torch.empty_like(v, dtype=torch.float64)
    entering = []
    for b in range(batch):
        for seq, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            sid = seq if packed else b
            s = state[sid]
            for token in range(lo, hi):
                if (token - lo) % chunk == 0:
                    entering.append(s.clone())
                kk = k[b, token].double().repeat_interleave(hv // heads, 0)
                qq = q[b, token].double().repeat_interleave(hv // heads, 0)
                s = s * gate[b, token].exp()[:, None, :]
                delta = (v[b, token].double() - (s * kk[:, None]).sum(-1)) * beta[
                    b, token, :, None
                ].double()
                s = s + delta[:, :, None] * kk[:, None]
                expected[b, token] = (s * qq[:, None]).sum(-1) * kd**-0.5
            state[sid] = s
    out = result[0] if layout in ("BSND", "BNSD") else result[0].unsqueeze(0)
    nrmse, mere, mare = _score(out, expected)
    assert nrmse < 0.0025 and mere < 2**-7 and mare < 10 * 2**-7
    final = result[1] if state_v_first else result[1].transpose(-1, -2)
    assert _score(final, state)[0] < 2e-6
    torch.testing.assert_close(final.cpu().double(), state, atol=2e-7, rtol=2e-5)
    assert len(result) == 11 and all(t is not None for t in result)
    assert torch.equal(initial_device, before)
    checkpoint = result[10] if state_v_first else result[10].transpose(-1, -2)
    checkpoint = checkpoint.reshape(-1, hv, vd, kd)
    torch.testing.assert_close(
        checkpoint.cpu().float(), torch.stack(entering).float(), atol=1e-4, rtol=0.008
    )
    # The exact decay cancellation must also hold for returned AQK diagonals.
    aqk = result[3] if result[3].ndim == 4 else result[3].unsqueeze(0)
    for b in range(batch):
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for t in range(lo, hi):
                reference = (q[b, t].float() * k[b, t].float()).sum(
                    -1
                ).repeat_interleave(hv // heads) * kd**-0.5
                torch.testing.assert_close(
                    aqk[b, :, t, (t - lo) % chunk].cpu().float(),
                    reference.bfloat16().float(),
                    atol=1e-6,
                    rtol=0.008,
                )
    monkeypatch.setenv("SGL_KERNEL_NPU_KDA_PRECISION", "fp32")
    automatic = chunk_kda_fwd(*args, **kwargs)
    assert torch.equal(automatic[0], result[0])
    minimal = chunk_kda_fwd(
        *args,
        **{
            **kwargs,
            "output_final_state": False,
            **{name: False for name in kwargs if name.startswith("output_")},
        },
    )
    assert all(minimal[i] is None for i in (1, 2, 5, 6, 7, 8, 9, 10))
    assert torch.equal(minimal[0], result[0])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "length,mask,residual", [(2052, 1, 0), (2049, 1, 1), (128, 0, 0)]
)
def test_gbsa_fp32_paged(dtype, length, mask, residual, monkeypatch):
    torch.manual_seed(611 + length)
    heads, dim, page_size, queries = 8, 256, 128, 2
    pages = (length + page_size - 1) // page_size
    q = torch.randn(queries, heads, dim, dtype=dtype, device="cpu")
    k = torch.randn(pages, page_size, 1, dim, dtype=dtype, device="cpu")
    v = torch.randn_like(k)
    table = torch.randperm(pages, device="cpu").int().unsqueeze(0)
    count = (length // 4) if residual else (length + 3) // 4
    ids = (
        torch.arange(count, dtype=torch.int32, device="npu")[None, None]
        .expand(1, queries, -1)
        .contiguous()
    )
    counts = torch.full((1, queries), count, dtype=torch.int32, device="npu")
    options = dict(
        block_table=table.npu(),
        cu_seqlens_q=torch.tensor([0, queries], dtype=torch.int64, device="npu"),
        seqused_kv=torch.tensor([length], dtype=torch.int32, device="npu"),
        mask_mode=mask,
        residual_block_mode=residual,
        return_softmax_lse=True,
    )
    args = (q.npu(), k.npu(), v.npu(), ids, counts, [1, 4])
    out, lse = generic_block_sparse_attention(*args, **options, impl="fp32")
    expected, expected_lse = [], []
    for row in range(queries):
        visible = length - (queries - row - 1) if mask else length
        tokens = torch.arange(visible, device="cpu")
        keys = k[table[0, tokens // page_size].long(), tokens % page_size, 0].double()
        values = v[table[0, tokens // page_size].long(), tokens % page_size, 0].double()
        scores = q[row].double() @ keys.T / 16
        expected.append(scores.softmax(-1) @ values)
        expected_lse.append(scores.logsumexp(-1, keepdim=True))
    nrmse, mere, mare = _score(out, torch.stack(expected))
    threshold = 2 ** (-7 if dtype == torch.bfloat16 else -10)
    assert nrmse < 0.0025 and mere < threshold and mare < 10 * threshold
    torch.testing.assert_close(
        lse.cpu().double(), torch.stack(expected_lse), rtol=2e-6, atol=2e-6
    )
    monkeypatch.setenv("SGL_KERNEL_NPU_GBSA_PRECISION", "fp32")
    assert torch.equal(generic_block_sparse_attention(*args, **options)[0], out)
    with pytest.raises(NotImplementedError):
        generic_block_sparse_attention(*args, **{**options, "quant_mode": 1})


def test_precision_routing_and_guards(monkeypatch):
    mod = importlib.import_module(
        "sgl_kernel_npu.operators.attention.generic_block_sparse_attention"
    )
    monkeypatch.setattr(mod, "_cann_impl", lambda *a, **kw: "fast")
    monkeypatch.setenv("SGL_KERNEL_NPU_GBSA_PRECISION", "fast")
    assert mod._auto_impl() == "fast"
    monkeypatch.setenv("SGL_KERNEL_NPU_GBSA_PRECISION", "typo")
    with pytest.raises(ValueError):
        mod._auto_impl()
    from sgl_kernel_npu.operators.utils.precision import require_fp32

    monkeypatch.setattr(torch.npu, "matmul", SimpleNamespace(allow_hf32=True))
    with pytest.raises(RuntimeError, match="allow_hf32=False"):
        require_fp32(torch.device("npu:0"), "test")


@pytest.mark.parametrize("length", [1, 64, 65, 129])
def test_ascendc_raw_diagonal(length):
    # Exact dyadic products distinguish factor rounding from FP32 dot error.
    rng = torch.Generator(device="cpu").manual_seed(733 + length)
    q, k = [
        (
            torch.randint(
                -4, 5, (1, length, 2, 128), generator=rng, device="cpu"
            ).float()
            / 32
        ).bfloat16()
        for _ in range(2)
    ]
    q[..., 64:] = 0
    k[..., 64:] = 0
    gate = torch.full((1, length, 4, 128), -2.5, device="cpu")
    gate[..., 64:] = 0
    v = torch.randn(gate.shape, generator=rng, device="cpu").bfloat16()
    beta = torch.rand(gate.shape[:-1], generator=rng, device="cpu")
    out, state, _, aqk, *_ = chunk_kda_fwd(
        *(t.npu() for t in (q, k, v, gate, beta)),
        impl="ascendc",
        state_v_first=True,
        scale=0.125,
    )
    scores = (q.float() * k.float()).sum(-1).repeat_interleave(2, dim=2) * 0.125
    rows = torch.arange(length, device="cpu")
    diagonal = aqk.cpu()[0].transpose(0, 1)[rows, :, rows % 64]
    assert torch.equal(diagonal, scores[0].bfloat16())
    assert torch.isfinite(out).all() and torch.isfinite(state).all()


def _capture(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_kda_graph_replay(monkeypatch, dtype):
    from sgl_kernel_npu.operators.attention.kda import store_kda_state_

    monkeypatch.setenv("SGL_KERNEL_NPU_KDA_PRECISION", "fp32")
    torch.manual_seed(901)
    q, k = [
        F.pad(
            F.normalize(torch.randn(1, 68, 4, 64, device="npu"), dim=-1).bfloat16(),
            (0, 64),
        )
        for _ in range(2)
    ]
    v = torch.randn_like(q)
    g = F.pad(-5 * torch.rand(1, 68, 4, 64, device="npu"), (0, 64))
    beta = torch.rand(1, 68, 4, device="npu")
    cu = torch.tensor([0, 3, 68], dtype=torch.int64, device="npu")
    slots = torch.tensor([1, 2], dtype=torch.int64, device="npu")
    pool = torch.randn(3, 4, 128, 64, device="npu", dtype=dtype)

    def run(commit):
        initial = F.pad(pool.index_select(0, slots.clamp_min(0)).float(), (0, 64))
        out, state, _, aqk, akk, *_ = chunk_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial,
            cu_seqlens=cu,
            scale=0.125,
            state_v_first=True,
        )
        if commit:
            store_kda_state_(pool, slots, state[..., :64])
        return out, state, aqk, akk

    graph, actual = _capture(lambda: run(True))
    for cut, indices in [(3, [1, 2]), (34, [-1, 0]), (0, [0, -1]), (68, [-1, -1])]:
        cu.copy_(torch.tensor([0, cut, 68], device="cpu"))
        slots.copy_(torch.tensor(indices, device="cpu"))
        q.neg_()
        pool.normal_(0, 0.03)
        expected = run(False)
        target = pool.clone()
        for i, slot in enumerate(indices):
            if slot >= 0:
                target[slot].copy_(expected[1][i, ..., :64])
        graph.replay()
        torch.npu.synchronize()
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=0.008)
        torch.testing.assert_close(pool, target, atol=0, rtol=0)


def test_gbsa_graph_replay(monkeypatch):
    monkeypatch.setenv("SGL_KERNEL_NPU_GBSA_PRECISION", "fp32")
    torch.manual_seed(902)
    q = torch.randn(4, 8, 256, device="npu", dtype=torch.bfloat16)
    k = torch.randn(6, 128, 1, 256, device="npu", dtype=q.dtype)
    v = torch.randn_like(k)
    ids = (
        torch.arange(64, device="npu", dtype=torch.int32).view(1, 1, 64).repeat(1, 4, 1)
    )
    counts = torch.full((1, 4), 64, dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 1, 4], device="npu", dtype=torch.int64)
    lengths = torch.tensor([255, 253], device="npu", dtype=torch.int32)
    table = torch.arange(6, device="npu", dtype=torch.int32).view(2, 3)

    def run(impl):
        return generic_block_sparse_attention(
            q,
            k,
            v,
            ids,
            counts,
            [1, 4],
            block_table=table,
            cu_seqlens_q=cu,
            seqused_kv=lengths,
            return_softmax_lse=True,
            impl=impl,
        )

    graph, (out, lse) = _capture(lambda: run("auto"))
    for cut in (1, 3, 2):
        q.neg_()
        cu.copy_(torch.tensor([0, cut, 4], device="cpu"))
        lengths.sub_(3)
        table.copy_(torch.randperm(6, device="cpu").view(2, 3))
        counts.copy_(torch.tensor([[0, cut, 33, 64]], device="cpu"))
        ids[0, 1, 0] = cut
        ref, ref_lse = run("torch_native")
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-6, rtol=0.008)
        torch.testing.assert_close(lse, ref_lse, atol=2e-6, rtol=2e-6)


def test_gate_negative_tail():
    gate = torch.tensor(
        [-100.0, -25.0, -20.0, -17.0, -10.0, 0.0, 10.0, 30.0], device="cpu"
    )
    gate = gate[:, None].expand(-1, 64).contiguous()
    out = fused_kda_gate(gate.npu(), torch.zeros(1, device="npu"), 64, impl="triton")
    expected = -F.softplus(gate.double())
    torch.testing.assert_close(
        out.cpu().double().reshape_as(expected), expected, atol=1e-37, rtol=2e-6
    )
