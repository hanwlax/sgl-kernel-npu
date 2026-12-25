# dequant_mxfp8_weight

```python
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight

w = dequant_mxfp8_weight(weight, weight_scale, out_dtype=torch.bfloat16, impl="auto")
```

Expand E4M3FN checkpoint weights [...,K] in groups of 32, with raw uint8 exponent bytes [...,K/32] on the same device. Auto selects Triton. It shifts the biased exponent left by 23 bits and reinterprets it as float32, avoiding an E8M0 dtype dependency. Byte 0 maps to zero and 255 to positive infinity under this bit convention. Multiply in FP32 and cast to out_dtype, preserving shape. Supported output types are BF16, FP16 and FP32.
