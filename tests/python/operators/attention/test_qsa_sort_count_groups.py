import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(128, 512)]


def generate_data(shape):
    rows, topk = shape
    blocks = torch.arange(topk - 1, -1, -1, dtype=torch.int32).repeat(rows, 1)
    blocks[1::3, ::2] = -1
    blocks[2::3] = -1
    return blocks


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((128, 512), id="qwen3-8-flash-next-verify-b32-w4-k512"),
        pytest.param((32, 512), id="qwen3-8-flash-next-draft-b32-k512"),
        pytest.param((64, 512), id="qwen3-8-flash-next-attn-dp2-local-b16-verify-w4"),
        pytest.param((5090, 512), id="qwen3-8-flash-next-long-prefix-prefill-t5090"),
        pytest.param((9, 512), id="edge-partial-eight-row-tile"),
        pytest.param((0, 512), id="edge-no-query-rows"),
    ],
)
def test_sort_blocks_and_count_valid_entries(shape):
    from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

    executor = check_accuracy(qsa_sort_count_groups, args=(generate_data(shape),))
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_reject_incomplete_topk_width():
    from sgl_kernel_npu.operators.attention import qsa_sort_count_groups

    with pytest.raises(ValueError, match="512"):
        qsa_sort_count_groups(generate_data((1, 511)))


def test_sort_duplicates_padding_and_tails():
    from sgl_kernel_npu.operators import attention
    from sgl_kernel_npu.operators.utils.registry import get_impl

    if not hasattr(torch.ops.npu, "cce_qsa_sort_count_groups"):
        pytest.skip("requires cce_qsa_sort_count_groups")
    op = attention.qsa_sort_count_groups
    assert get_impl(op, "auto") is get_impl(op, "cce")
    assert get_impl(op, "triton") is not get_impl(op, "cce")
    x = torch.randint(-100, 200, (119, 512), dtype=torch.int32, device="cpu")
    x[0] = -1
    x[1] = torch.arange(511, -1, -1, dtype=torch.int32, device="cpu")
    y, counts = op(x.npu())
    expected = x.masked_fill(x < 0, 16777215).sort(dim=-1).values
    torch.testing.assert_close(y.cpu(), expected.unsqueeze(0))
    torch.testing.assert_close(counts.cpu(), (x >= 0).sum(-1).int().unsqueeze(0))
