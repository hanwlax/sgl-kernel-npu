// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tensor_view.h"
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace sgl::cce_ops {
using Tensor = at::Tensor;
using Optional = c10::optional<Tensor>;

inline int checked(int64_t value)
{
    TORCH_CHECK(value >= 0 && value <= INT32_MAX, "CCE dimension out of range: ", value);
    return static_cast<int>(value);
}

// Validate typed views before the raw pointers become part of the launch packet.
class Context {
    c10::Device device;

public:
    explicit Context(const Tensor &x) : device(x.device())
    {
        TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU inputs");
    }

    View view(const Tensor &x, bool dense = true) const
    {
        TORCH_CHECK(x.device() == device && (!dense || x.is_contiguous()), "invalid CCE device or layout");
        Format type;
        switch (x.scalar_type()) {
            case at::kFloat: type = F32; break;
            case at::kHalf: type = F16; break;
            case at::kBFloat16: type = BF16; break;
            case at::kInt: type = I32; break;
            case at::kLong: type = I64; break;
            case at::kByte: type = U8; break;
            default: TORCH_CHECK(false, "unsupported CCE dtype ", x.scalar_type());
        }
        return {reinterpret_cast<uint64_t>(x.data_ptr()), type};
    }

    View real(const Tensor &x, bool dense = true) const
    {
        View v = view(x, dense);
        TORCH_CHECK(v.type == F32 || v.type == F16 || v.type == BF16, "expected FP32, FP16 or BF16");
        return v;
    }

    View index(const Tensor &x, int64_t n, bool dense = true) const
    {
        View v = view(x, dense);
        TORCH_CHECK((v.type == I32 || v.type == I64) && x.numel() >= n, "expected int32/int64 metadata");
        return v;
    }

    View optionalIndex(const Optional &x, int64_t n) const { return x ? index(*x, n) : View{}; }

    template <class A>
    void run(aclError (*launch)(const A &, int, aclrtStream), const A &args, int64_t work) const
    {
        if (work == 0) return;
        int blocks = work >= Threads * 64 ? 64 : (work + Threads - 1) / Threads;
        const c10::DeviceGuard guard(device);
        auto stream = c10_npu::getCurrentNPUStream(device.index());
        auto status = launch(args, blocks, stream.stream());
        TORCH_CHECK(status == ACL_SUCCESS, "CCE launch failed: ", status);
    }
};

}  // namespace sgl::cce_ops
