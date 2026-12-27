"""K=64, V=128 prefill and unpadded verification on Ascend."""

import pytest
import torch
from sgl_kernel_npu.implementation.cce import HAS_KDA_HEAD_PADDING
from sgl_kernel_npu.operators.attention import kda

requires_padding = pytest.mark.skipif(
    not HAS_KDA_HEAD_PADDING, reason="requires cce_kda_head_padding"
)


@pytest.fixture(autouse=True)
def cpu_reference_device():
    # The repository fixture defaults factories to NPU. Only the reference
    # inputs use this default, and kernel inputs explicitly select the NPU.
    with torch.device("cpu"):
        yield


@requires_padding
def test_padding():
    for dims, expected in [
        ((64, 128), 128),
        ((128, 128), None),
        ((128, 64), None),
        ((64, 256), None),
    ]:
        assert kda.kda_k_padding_target(*dims) == expected
    for first in (False, True):
        x = torch.randn(2, 3, 128, 64, device="npu")
        if not first:
            x = x.transpose(-1, -2)
        pad = kda.pad_kda_state(x, 128, state_v_first=first)
        assert pad.shape == (2, 3, 128, 128)
        assert not (pad[..., 64:] if first else pad[..., 64:, :]).count_nonzero()
        out = kda.slice_kda_state(pad, 64, state_v_first=first)
        assert out.is_contiguous() and torch.equal(out, x)
    with pytest.raises(ValueError):
        kda.pad_last_dim(x, 1)


def test_missing_padding(monkeypatch):
    from sgl_kernel_npu.operators.attention.kda import kda_head_padding

    monkeypatch.setattr(kda_head_padding, "HAS_KDA_HEAD_PADDING", False)
    with pytest.raises(RuntimeError, match="cce_kda_head_padding"):
        kda.pad_last_dim(torch.ones(1, 64), 128)


def _data(t, h=4):
    torch.manual_seed(25)
    q, k = torch.randn(2, 1, t, h, 64, dtype=torch.bfloat16)
    v = torch.randn(1, t, h, 128, dtype=q.dtype)
    return (q, k, v, -torch.rand(q.shape) * 0.05, torch.randn(q.shape[:-1]).sigmoid())


@pytest.mark.parametrize("dtype,slot", [(torch.float32, 2), (torch.bfloat16, 0)])
@requires_padding
def test_extend(dtype, slot):
    args = _data(74)
    pool = (torch.randn(4, 4, 128, 64) * 0.02).to(dtype)

    def run(device, impl):
        states = pool.clone().to(device)
        y, h = kda.kda_extend(
            *(x.to(device) for x in args),
            ssm_states=states,
            cache_indices=torch.tensor([slot, -1], device=device),
            query_start_loc=torch.tensor([0, 67, 74], device=device, dtype=torch.int32),
            return_intermediate_states=True,
            impl=impl,
        )
        assert h.shape == (1, 3, 4, 128, 64) and h.is_contiguous()
        unchanged = [i for i in range(4) if i != slot]
        assert torch.equal(states.cpu()[unchanged], pool[unchanged])
        return y.cpu(), h.cpu(), states.cpu()

    q, k, v, g, beta = args

    def norm(x):
        return (
            x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(x.dtype)

    expected = kda.chunk_kda_fwd(
        norm(q),
        norm(k),
        v,
        g,
        beta,
        initial_state=pool[[slot, 0]].float(),
        cu_seqlens=torch.tensor([0, 67, 74]),
        scale=64**-0.5,
        state_v_first=True,
        output_h=True,
        impl="torch_native",
    )
    states = pool.clone()
    states[slot] = expected[1][0]
    ref = (expected[0], expected[10], states)
    actual = run("npu", "auto")
    for i, (a, b) in enumerate(zip(actual, ref)):
        torch.testing.assert_close(a, b, atol=0.003 if i == 0 else 0.012, rtol=0.02)


@pytest.mark.parametrize("first", [False, True])
@requires_padding
def test_chunk_all_outputs(first):
    q, k, v, g, beta = _data(19)
    args = (q / 8, k / 8, v, g, beta)
    state = torch.randn(1, 4, 128, 64) * 0.02
    if not first:
        state = state.transpose(-1, -2).contiguous()

    def run(device, impl):
        return kda.chunk_kda_fwd(
            *(x.to(device) for x in args),
            initial_state=state.to(device),
            state_v_first=first,
            scale=64**-0.5,
            output_gk=True,
            output_w=True,
            output_u=True,
            output_qg=True,
            output_kg=True,
            output_v_new=True,
            output_h=True,
            impl=impl,
        )

    outputs = run("npu", "ascendc")
    assert len(outputs) == 11
    for a, b in zip(outputs, run("cpu", "torch_native")):
        assert a.is_contiguous()
        torch.testing.assert_close(a.cpu(), b, atol=0.012, rtol=0.02)


def test_gate_and_verify():
    q, k, v, _, beta = _data(4)
    packed = torch.randn(1, 4, 4 * 64)
    decay = torch.randn(4) * 0.1
    bias = torch.randn(4 * 64) * 0.2
    state = torch.randn(3, 4, 128, 64) * 0.05

    def run(device, impl):
        gate = kda.fused_kda_gate(
            packed.to(device),
            decay.to(device),
            64,
            gate_bias=bias.to(device),
            lower_bound=-5.0,
            impl=impl,
        )
        snapshots = torch.zeros(3, 2, 4, 128, 64, device=device)
        out = kda.kda_target_verify(
            A_log=decay.to(device),
            dt_bias=bias.to(device),
            q=q.to(device),
            k=k.to(device),
            v=v.to(device),
            a=gate,
            b=beta.to(device),
            gates_are_preactivated=True,
            initial_state_source=state.to(device),
            initial_state_indices=torch.tensor([1, 0], device=device),
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=torch.tensor([0, 2], device=device),
            cache_steps=2,
            scale=64**-0.5,
            impl=impl,
        )
        return gate.cpu(), out.cpu(), snapshots.cpu()

    for a, b in zip(run("npu", "auto"), run("cpu", "torch_native")):
        torch.testing.assert_close(a, b, atol=0.001, rtol=0.01)


@pytest.mark.parametrize("raw", [True, False])
@requires_padding
def test_zero_initial_state_64_heads(raw):
    q, k, v, g, beta = _data(9, 64)
    args = (q / 8, k / 8, v, g, beta)
    bias = torch.randn(64 * 64) * 0.1
    decay = torch.randn(64) * 0.1

    def run(device, impl):
        return kda.chunk_kda_fwd(
            *(x.to(device) for x in args),
            use_gate_in_kernel=raw,
            safe_gate=raw,
            lower_bound=-5.0,
            a_log=decay.to(device) if raw else None,
            dt_bias=bias.to(device) if raw else None,
            scale=64**-0.5,
            output_gk=True,
            state_v_first=True,
            impl=impl,
        )

    out = run("npu", "auto")
    ref = run("cpu", "torch_native")
    for i in (0, 1, 2):
        torch.testing.assert_close(out[i].cpu(), ref[i], atol=0.01, rtol=0.02)
    assert out[10] is None


@requires_padding
def test_fla_and_public_prefill():
    from sgl_kernel_npu.fla.chunk_kda_fwd import chunk_kda_fwd as legacy

    q, k, v, g, beta = _data(17)
    args = [x.to("npu") for x in (q / 8, k / 8, v, g, beta)]
    state = torch.randn(1, 4, 128, 64, device="npu") * 0.02
    result = legacy(*args, scale=0.125, state_v_first=True, initial_state=state)
    original = kda.chunk_kda_fwd(
        *args, scale=0.125, state_v_first=True, initial_state=state, total_chunks=1
    )
    for i in (0, 1):
        torch.testing.assert_close(result[i].cpu(), original[i].cpu())


@requires_padding
def test_grouped_extend():
    q, k, v, g, beta = _data(19)
    q, k = q[:, :, :2], k[:, :, :2]
    states = torch.zeros(2, 4, 128, 64, device="npu")
    y = kda.kda_extend(
        *(x.npu() for x in (q, k, v, g, beta)),
        ssm_states=states,
        cache_indices=torch.tensor([1], device="npu"),
        query_start_loc=torch.tensor([0, 19], device="npu"),
    )

    def norm(x):
        return (
            x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(x.dtype)

    ref = kda.chunk_kda_fwd(
        norm(q),
        norm(k),
        v,
        g,
        beta,
        scale=64**-0.5,
        state_v_first=True,
        impl="torch_native",
    )
    torch.testing.assert_close(y.cpu(), ref[0], atol=0.003, rtol=0.02)
    torch.testing.assert_close(states[1:].cpu(), ref[1], atol=0.012, rtol=0.02)


@requires_padding
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_strided_state_slots(dtype):
    from sgl_kernel_npu.implementation.cce.attention.kda import head_padding

    pool = torch.randn(8, 3, 128, 64).to(dtype)
    storage = pool.npu()
    slots = torch.tensor([1, -1, 3, 9], dtype=torch.int32).npu()
    packed = head_padding.transfer(storage[::2], slots, 128)
    expected = torch.zeros(4, 3, 128, 128)
    expected[:3, :, :, :64] = pool[[2, 0, 6]].float()
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    updates = torch.randn_like(expected)
    head_padding.transfer(storage[::2], slots, 128, updates.npu())
    pool[[2, 6]] = updates[[0, 2], :, :, :64].to(dtype)
    torch.testing.assert_close(storage.cpu(), pool, rtol=0, atol=0)
