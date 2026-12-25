# dequant_mxfp8_weight

```python
from sgl_kernel_npu.operators.quant import dequant_mxfp8_weight

w = dequant_mxfp8_weight(weight, weight_scale, out_dtype=torch.bfloat16, impl="auto")
```

按末维每 32 个权重一组解量化，输入 E4M3FN 权重 [...,K] 和同设备原始 uint8 指数字节 [...,K/32]。auto 选择 Triton，将带偏置指数左移 23 位，再按 float32 解释，无需 E8M0 dtype。按该位布局，字节 0 对应零，255 对应正无穷。乘法使用 FP32，输出转为 out_dtype，形状与权重一致。输出支持 BF16、FP16 和 FP32。
