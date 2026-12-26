// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/dequant_mxfp8_weight.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::dequant_mxfp8_weight {
namespace {
Tensor dequant(const Tensor &w, const Tensor &scale, at::ScalarType dtype)
{
    Context ctx(w);
    TORCH_CHECK(w.scalar_type() == at::kByte && scale.scalar_type() == at::kByte &&
                w.numel() % 32 == 0 && w.numel() / 32 == scale.numel(), "invalid MXFP8 byte counts");
    auto y = at::empty(w.sizes(), w.options().dtype(dtype));
    Dequant args{ctx.view(w), ctx.real(y), ctx.view(scale), w.numel()};
    ctx.run(launchDequant, args, y.numel());
    return y;
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_dequant_mxfp8_weight(Tensor w, Tensor scale, ScalarType dtype) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_dequant_mxfp8_weight", TORCH_FN(dequant));
}

}  // namespace
}  // namespace sgl::cce_ops::dequant_mxfp8_weight
