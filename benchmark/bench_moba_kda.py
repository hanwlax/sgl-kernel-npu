# SPDX-License-Identifier: Apache-2.0
"""Single-NPU eager latency comparison, in microseconds. Run on a free card."""

import statistics

import torch
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.attention import kda


def measure(fn, repeat=10):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        begin.record()
        for _ in range(repeat):
            fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / repeat)
    return statistics.median(samples)


def compare(name, baseline, fused):
    old = measure(baseline)
    new = measure(fused)
    print(
        f"{name}: old={old:.1f} us fused={new:.1f} us speedup={old / new:.2f}x",
        flush=True,
    )


def routing(rows, blocks, prefill):
    keys = torch.randn(blocks, 256, dtype=torch.bfloat16, device="npu")
    q = torch.randn(rows, 256, device="npu")
    n = 1 if prefill else rows
    pos = (
        torch.arange(blocks * 4 - rows, blocks * 4, device="npu")
        if prefill
        else torch.full((rows,), blocks * 4 - 1, device="npu", dtype=torch.int64)
    )
    lens = torch.full((n,), blocks * 4, device="npu", dtype=torch.int32)
    pages = torch.arange(blocks // 32, dtype=torch.int32, device="npu").repeat(n, 1)
    cu = torch.tensor([0, rows], device="npu") if prefill else None
    routes = torch.arange(blocks, dtype=torch.int32, device="npu").repeat(n, 1)

    def old():
        if prefill:
            ids = attention.select_moba_blocks(q, pos, routes[0], keys)
        else:
            ids = attention.select_moba_blocks_graph_safe(q, pos, lens, routes, keys)
        return attention.qsa_sort_count_groups(ids)

    compare(
        f"MoBA {rows=} {blocks=} {prefill=}",
        old,
        lambda: attention.moba_block_select(q, pos, pages, lens, keys, cu_seqlens_q=cu),
    )


def extend(t, h=8):
    args = [
        torch.randn(1, t, h, d, dtype=torch.bfloat16, device="npu")
        for d in (64, 64, 128)
    ]
    args.extend(
        [-torch.rand(1, t, h, 64, device="npu"), torch.rand(1, t, h, device="npu")]
    )
    state = torch.zeros(1, h, 128, 64, device="npu")
    other = state.clone()
    kwargs = {
        "cache_indices": torch.tensor([0], device="npu"),
        "query_start_loc": torch.tensor([0, t], device="npu"),
    }
    compare(
        f"KDA {t=} {h=}",
        lambda: kda.kda_extend(
            *args, ssm_states=state, total_chunks=(t + 63) // 64, **kwargs
        ),
        lambda: kda.kda_asymmetric(*args, ssm_states=other, **kwargs),
    )


if __name__ == "__main__":
    torch.manual_seed(1222)
    for case in [
        (1, 1024, False),
        (8, 4096, False),
        (1, 16384, False),
        (128, 4096, True),
    ]:
        routing(*case)
    for length in [16, 128, 512, 2048]:
        extend(length)
