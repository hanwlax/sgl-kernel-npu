// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tensor_view.h"

namespace sgl::cce_ops {
#define DEVICE __simt_callee__ inline
#define ENTRY __simt_vf__ __launch_bounds__(512) inline
#define FOR_EACH(i, count) \
    for (int64_t i = bid * Threads + threadIdx.x; i < (count); i += blocks * Threads)

template <typename T>
DEVICE __gm__ T *data(View v)
{
    return reinterpret_cast<__gm__ T *>(v.ptr);
}

DEVICE int64_t indexAt(View v, int64_t i)
{
    return v.type == I64 ? data<int64_t>(v)[i] : data<int32_t>(v)[i];
}

DEVICE void storeIndex(View v, int64_t i, int64_t value)
{
    if (v.type == I64) data<int64_t>(v)[i] = value;
    else data<int32_t>(v)[i] = value;
}

DEVICE float readFloat(View v, int64_t i)
{
    if (v.type == BF16) return static_cast<float>(data<bfloat16_t>(v)[i]);
    if (v.type == F16) return static_cast<float>(data<half>(v)[i]);
    return data<float>(v)[i];
}

DEVICE void writeFloat(View v, int64_t i, float value)
{
    if (v.type == BF16) data<bfloat16_t>(v)[i] = static_cast<bfloat16_t>(value);
    else if (v.type == F16) data<half>(v)[i] = static_cast<half>(value);
    else data<float>(v)[i] = value;
}

// Copy raw elements so that padding and reordering preserve their bit patterns.
DEVICE void copyElement(View x, View out, int64_t src, int64_t dst)
{
    if (x.type == F32 || x.type == I32)
        data<uint32_t>(out)[dst] = src < 0 ? 0 : data<uint32_t>(x)[src];
    else if (x.type == I64)
        data<int64_t>(out)[dst] = src < 0 ? 0 : data<int64_t>(x)[src];
    else
        data<uint16_t>(out)[dst] = src < 0 ? 0 : data<uint16_t>(x)[src];
}
}  // namespace sgl::cce_ops

#define SGL_CCE_LAUNCHER(launch, kernel, Args)                               \
    aclError launch(const Args &args, int blocks, aclrtStream stream)         \
    {                                                                        \
        kernel<<<blocks, nullptr, stream>>>(args);                            \
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);                    \
    }

#define SGL_CCE_SIMT_KERNEL(launch, kernel, Args, fn)                         \
    extern "C" __global__ [aicore] __vector__ void kernel(Args a)             \
    {                                                                        \
        cce::async_invoke<fn>(dim3(Threads), a, (int)get_block_idx(), (int)get_block_num()); \
    }                                                                        \
    SGL_CCE_LAUNCHER(launch, kernel, Args)
