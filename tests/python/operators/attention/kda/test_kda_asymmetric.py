# SPDX-License-Identifier: Apache-2.0
"""Native 64x128 KDA versus the direct FP32 delta recurrence."""

import pytest
import torch
from sgl_kernel_npu.operators.attention import kda_asymmetric

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.npu, "cce_kda_asymmetric"),
    reason="requires cce_kda_asymmetric",
)


@pytest.fixture(autouse=True)
def cpu_factory():
    with torch.device("cpu"):
        torch.manual_seed(1222)
        yield


def inputs(t, h, hv):
    # Split projection views retain the stride between tokens.
    packed = torch.randn(1, t, 128 * h + 128 * hv, dtype=torch.bfloat16)
    q, k, v = packed.split([64 * h, 64 * h, 128 * hv], -1)
    return (
        q.view(1, t, h, 64),
        k.view(1, t, h, 64),
        v.view(1, t, hv, 128),
        torch.randn(1, t, hv, 64),
        torch.randn(1, t, hv),
    )


def reference(q, k, v, g, beta, pool, slots, cu):
    def norm(x):
        y = x.float()
        y = y * (y.square().sum(-1, keepdim=True) + 1.0e-6).rsqrt()
        return y.bfloat16().float().repeat_interleave(v.size(2) // q.size(2), dim=2)

    q, k = norm(q), norm(k)
    out = torch.empty_like(v)
    snapshots = []
    for slot, start, end in zip(slots, cu, cu[1:]):
        valid = 0 <= slot < pool.size(0)
        state = (
            pool[slot].float().clone() if valid else torch.zeros_like(pool[0]).float()
        )
        for t in range(start, end):
            if (t - start) % 64 == 0:
                snapshots.append(state.bfloat16())
            state = state * g[0, t].exp()[:, None, :]
            key = k[0, t, :, None, :]
            pred = (state * key).sum(-1)
            delta = (v[0, t].float() - pred) * beta[0, t, :, None]
            state = state + delta[..., None] * key
            out[0, t] = (state * q[0, t, :, None, :]).sum(-1) * 0.125
        if valid:
            pool[slot] = state
    return out, pool, torch.stack(snapshots)[None]


@pytest.mark.parametrize(
    "h,hv,raw,dtype",
    [
        (2, 4, False, torch.float32),
        (8, 8, True, torch.bfloat16),
        (1, 1, True, torch.float32),
        (64, 64, False, torch.float32),
    ],
)
def test_packed(h, hv, raw, dtype):
    cu = [0, 65, 65, 72, 75] if hv < 64 else [0, 2, 2, 3, 4]
    slots = [2, 1, -1, 0]
    q, k, v, g, b = inputs(cu[-1], h, hv)
    pool = (torch.randn(8, hv, 128, 64) * 0.03).to(dtype)
    states = pool.npu()
    opts = {}
    if raw:
        bias = torch.randn(hv, 64) * 0.15
        a = torch.randn(hv) * 0.2
        opts = {"a_log": a.npu(), "dt_bias": bias.flatten().npu(), "lower_bound": -5.0}
        log_decay = -5.0 * ((g + bias) * a.exp()[:, None]).sigmoid()
        beta = b.sigmoid()
    else:
        log_decay = g = -g.abs() * 0.05
        beta = b = b.sigmoid()
    ref, _, snapshots = reference(q, k, v, log_decay, beta, pool[::2], slots, cu)
    packed = torch.cat([q.flatten(2), k.flatten(2), v.flatten(2)], dim=2).npu()
    x, y, z = packed.split([64 * h, 64 * h, 128 * hv], -1)
    actual, entering = kda_asymmetric(
        x.view(q.shape),
        y.view(k.shape),
        z.view(v.shape),
        g.npu(),
        b.npu(),
        ssm_states=states[::2],
        cache_indices=torch.tensor(slots, dtype=torch.int32).npu(),
        query_start_loc=torch.tensor(cu).npu(),
        snapshot_chunks=snapshots.size(1),
        **opts,
    )
    torch.testing.assert_close(actual.cpu(), ref, atol=0.001, rtol=0.01)
    torch.testing.assert_close(states.cpu(), pool, atol=0.002, rtol=0.01)
    torch.testing.assert_close(entering.cpu(), snapshots, atol=0.002, rtol=0.01)
    assert torch.equal(states.cpu()[1::2], pool[1::2])


def test_segmented_prefill():
    args = [x.npu() for x in inputs(513, 4, 4)]
    a = torch.zeros(4, device="npu")
    pool = torch.zeros(1, 4, 128, 64, device="npu")

    def run(start, end, state):
        return kda_asymmetric(
            *(x[:, start:end] for x in args),
            ssm_states=state,
            cache_indices=torch.tensor([0]).npu(),
            query_start_loc=torch.tensor([0, end - start], dtype=torch.int32).npu(),
            a_log=a,
        )

    full = pool.clone()
    ref = run(0, 513, full)
    out = torch.cat([run(0, 31, pool), run(31, 512, pool), run(512, 513, pool)], 1)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(pool, full, atol=0, rtol=0)


def test_shape_rejection():
    args = [x.npu() for x in inputs(1, 2, 2)]
    slots = torch.tensor([0]).npu()
    cu = torch.tensor([0, 1]).npu()
    with pytest.raises(RuntimeError, match="pool"):
        kda_asymmetric(
            *args,
            ssm_states=torch.empty(1, 2, 128, 128, device="npu"),
            cache_indices=slots,
            query_start_loc=cu,
        )


def test_graph_slot_replay():
    q, k, v, g, b = inputs(4, 2, 2)
    args = [x.npu() for x in (q, k, v, -g.abs(), b.sigmoid())]
    pool = torch.randn(4, 2, 128, 64) * 0.02
    storage = pool.npu()
    slots = torch.tensor([0, -1], dtype=torch.int32).npu()
    cu = torch.tensor([0, 2, 4], dtype=torch.int32).npu()

    def run():
        return kda_asymmetric(
            *args, ssm_states=storage, cache_indices=slots, query_start_loc=cu
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = run()
    storage.copy_(pool)
    for dest, mid in [([1, 3], 3), ([2, -1], 1)]:
        slots.copy_(torch.tensor(dest, dtype=torch.int32))
        cu.copy_(torch.tensor([0, mid, 4], dtype=torch.int32))
        graph.replay()
        torch.npu.synchronize()
        ref, _, _ = reference(q, k, v, -g.abs(), b.sigmoid(), pool, dest, [0, mid, 4])
        torch.testing.assert_close(out.cpu(), ref, atol=0.001, rtol=0.01)
        torch.testing.assert_close(storage.cpu(), pool, atol=0.002, rtol=0.01)
