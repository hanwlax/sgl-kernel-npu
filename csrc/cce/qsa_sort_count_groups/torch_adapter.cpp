// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/qsa_sort_count_groups.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::qsa_sort_count_groups {
namespace {
std::tuple<Tensor, Tensor> sortGroups(const Tensor &x)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 512 && x.scalar_type() == at::kInt, "invalid GBSA groups");
    auto y = at::empty({1, x.size(0), 512}, x.options());
    auto counts = at::empty({1, x.size(0)}, x.options());
    Sort args{ctx.view(x), ctx.view(y), ctx.view(counts), x.size(0)};
    ctx.run(launchSort, args, x.numel());
    return {y, counts};
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_qsa_sort_count_groups(Tensor x) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_qsa_sort_count_groups", TORCH_FN(sortGroups));
}

}  // namespace
}  // namespace sgl::cce_ops::qsa_sort_count_groups
