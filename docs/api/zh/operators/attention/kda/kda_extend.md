# kda_extend

```python
from sgl_kernel_npu.operators.attention.kda import kda_extend

out, h = kda_extend(q, k, v, g, beta, ssm_states=pool,
                    cache_indices=slots, query_start_loc=cu,
                    return_intermediate_states=True, total_chunks=None, impl="auto")
```

packed KDA prefill。输入未经归一化的 BF16 q/k [1,T,H,K]、BF16 v [1,T,HV,V]、激活后的 log decay g [1,T,HV,K] 和已 sigmoid 的 beta [1,T,HV]。g 和 beta 支持 FP32 或 BF16。原地更新 V-first FP32 或 BF16 状态池 [slots,HV,V,K]。同设备槽号 [N]、query 边界 [N+1] 可用 int32 或 int64。有效槽号互异且在池内，负槽仅作占位，跳过写回。

默认返回 BF16 [1,T,HV,V]。启用 return_intermediate_states 时同时返回 BF16 块入口状态 [1,NC,HV,V,K]。可选 total_chunks 等于每段长度除以 64 向上取整后求和。auto 组合 Triton L2 归一化、带掩码的状态写回与 [AscendC prefill](chunk_kda_fwd.md)，缩放取原始 K**-0.5。传入原始头宽。auto 与 ascendc 均使用 Triton 直接在状态搬运时补齐和裁剪 K。等头数时将 q/k 归一化与 q/k/g 补齐融合。
