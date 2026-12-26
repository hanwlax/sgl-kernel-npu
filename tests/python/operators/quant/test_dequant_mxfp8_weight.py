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
