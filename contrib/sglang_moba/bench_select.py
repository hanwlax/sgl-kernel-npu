"""Measure steady-state selection replay on a single Ascend device."""

import torch
from sgl_kernel_npu.operators.attention.moba import select_moba_blocks_graph_safe


def bench(width, repeats=30):
    device = "npu"
    cache = torch.randn(width + 1, 256, device=device, dtype=torch.bfloat16)
    q = torch.randn(8, 256, device=device)
    positions = torch.full((8,), 4 * width, device=device, dtype=torch.int64)
    lens = torch.full((8,), 4 * width + 1, device=device, dtype=torch.int32)
    ids = torch.arange(width, device=device, dtype=torch.int32).repeat(8, 1)
    args = q, positions, lens, ids, cache
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(3):
            select_moba_blocks_graph_safe(*args)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = select_moba_blocks_graph_safe(*args)
        for _ in range(5):
            graph.replay()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        print(width, round(start.elapsed_time(end) * 1000 / repeats, 2), "us")
        assert result[:, 0].tolist() == [width] * 8
        # The CPU oracle allows equal scores at the selection boundary.
        scores = q.cpu() @ cache[:width].cpu().float().T
        chosen = scores.gather(1, result[:, 1:].cpu().long())
        torch.testing.assert_close(
            chosen, scores.topk(511).values, atol=1e-4, rtol=1e-5
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    for width in (8192, 62500, 65537):
        bench(width)
