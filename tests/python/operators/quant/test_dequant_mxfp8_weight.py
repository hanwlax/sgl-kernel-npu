import pytest
import torch
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight


@pytest.fixture(autouse=True)
def cpu_reference_device():
    # The repository fixture defaults factories to NPU. Only the reference
    # inputs use this default, and kernel inputs explicitly select the NPU.
    with torch.device("cpu"):
        yield


def test_dequant_mxfp8_weight():
    w = torch.randn(3, 128).to(torch.float8_e4m3fn)
    scales = torch.tensor([[124, 127, 128, 131]], dtype=torch.uint8).repeat(3, 1)
    ref = (
        w.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    out = dequant_mxfp8_weight(w.to("npu"), scales.to("npu"))
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    with pytest.raises(ValueError):
        dequant_mxfp8_weight(w, scales[:1])


def test_all_e4m3fn_encodings():
    w = torch.arange(256, dtype=torch.uint8).view(2, 128).view(torch.float8_e4m3fn)
    scales = torch.tensor([[127, 127, 0, 255], [120, 127, 128, 130]], dtype=torch.uint8)
    ref = w.float() * (scales.int() << 23).view(torch.float32).repeat_interleave(32, -1)
    actual = dequant_mxfp8_weight(w.npu(), scales.npu(), torch.float32, impl="triton")
    torch.testing.assert_close(actual.cpu(), ref, equal_nan=True, rtol=0, atol=0)


@pytest.mark.skipif(
    not hasattr(torch.ops.npu, "cce_dequant_mxfp8_weight"),
    reason="requires cce_dequant_mxfp8_weight",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mxfp8_all_bytes(dtype):
    from sgl_kernel_npu.operators.utils.registry import get_impl

    op = dequant_mxfp8_weight
    assert get_impl(op, "auto") is get_impl(op, "cce")
    assert get_impl(op, "triton") is not get_impl(op, "cce")
    w = torch.arange(256, dtype=torch.uint8).repeat(8, 1).view(torch.float8_e4m3fn)
    s = torch.tensor([0, 120, 126, 127, 128, 131, 135, 255], dtype=torch.uint8)
    scales = s[:, None].expand(-1, 8).contiguous()
    ref = (
        w.float() * (scales.int() << 23).view(torch.float32).repeat_interleave(32, -1)
    ).to(dtype)
    actual = dequant_mxfp8_weight(w.npu(), scales.npu(), dtype)
    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0, equal_nan=True)
