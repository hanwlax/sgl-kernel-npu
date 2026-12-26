// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/row_transfer.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::row_transfer {
namespace {
Tensor shard(const Tensor &x, int64_t start, int64_t valid, int64_t size)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() && size > 0 && valid >= 0 && valid <= x.size(0) && start >= 0 &&
                x.size(0) <= INT64_MAX / size && start <= size * x.size(0) - valid &&
                x.scalar_type() != at::kByte, "invalid shard");
    auto shape = x.sizes().vec();
    shape[0] *= size;
    auto y = at::empty(shape, x.options());
    int64_t stride = x.size(0) ? x.numel() / x.size(0) : 0;
    Shard args{ctx.view(x), ctx.view(y), y.numel(), start * stride, (start + valid) * stride};
    ctx.run(launchShard, args, y.numel());
    return y;
}

void rows(const Tensor &x, const Tensor &ids, const Tensor &out, const Optional &scale, double divisor, bool write)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() && out.dim() && x.sizes().slice(1) == out.sizes().slice(1) &&
                (write ? x : out).size(0) == ids.numel() && (!scale || scale->numel() == 1),
                "invalid mapped rows");
    int64_t count = (write ? x : out).numel();
    Rows args{ctx.real(x), ctx.index(ids, 0), ctx.real(out), scale ? ctx.real(*scale) : View{},
              count, (write ? out : x).size(0), ids.numel() ? count / ids.numel() : 0,
              static_cast<float>(divisor), write};
    ctx.run(launchRows, args, count);
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_pad_moe_row_shard(Tensor x, int start, int valid, int size) -> Tensor");
    m.def("cce_mapped_rows(Tensor x, Tensor ids, Tensor(a!) out, Tensor? scale, float divisor, bool write) -> ()");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_pad_moe_row_shard", TORCH_FN(shard));
    m.impl("cce_mapped_rows", TORCH_FN(rows));
}

}  // namespace
}  // namespace sgl::cce_ops::row_transfer
