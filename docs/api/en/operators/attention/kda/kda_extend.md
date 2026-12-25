# kda_extend

```python
from sgl_kernel_npu.operators.attention.kda import kda_extend

out, h = kda_extend(q, k, v, g, beta, ssm_states=pool,
                    cache_indices=slots, query_start_loc=cu,
                    return_intermediate_states=True, total_chunks=None, impl="auto")
```

Packed KDA prefill. Supply unnormalized BF16 q/k [1,T,H,K], BF16 v [1,T,HV,V], activated log decay g [1,T,HV,K] and sigmoid beta [1,T,HV]. Gate and beta may be FP32 or BF16. The mutable V-first pool [slots,HV,V,K] is FP32 or BF16. Pass int32/int64 slot indices [N] and query offsets [N+1] on the input device. Nonnegative slots must be distinct and in range. Negative indices read a placeholder and never write it.

Returns BF16 [1,T,HV,V]. With return_intermediate_states=True also returns BF16 entering states [1,NC,HV,V,K]. The optional total_chunks must match the sum of ceil(length / 64) over requests. Auto combines Triton L2 normalization and masked state scatter with [AscendC prefill](chunk_kda_fwd.md), using the original K**-0.5 scale. Supply original head sizes. Both auto and ascendc use Triton to pad and crop K during state transfers. Equal head counts fuse q/k normalization with q/k/g padding.
