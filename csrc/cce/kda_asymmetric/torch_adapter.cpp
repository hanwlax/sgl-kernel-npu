// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/kda_asymmetric.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::kda_asymmetric {
namespace {
std::tuple<Tensor, Optional> extend(const Tensor &q, const Tensor &k, const Tensor &v,
    const Tensor &g, const Tensor &beta, const Tensor &pool, const Tensor &slots,
    const Tensor &offsets, const Optional &decay, const Optional &bias, double lower,
    int64_t chunks)
{
    Context ctx(q);
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == K && k.sizes() == q.sizes() &&
        v.dim() == 4 && v.size(0) == 1 && v.size(1) == q.size(1) && v.size(3) == V,
        "expected BSND q/k [1,T,H,64] and v [1,T,HV,128]");
    int t = checked(q.size(1)), h = checked(q.size(2)), hv = checked(v.size(2));
    TORCH_CHECK(h > 0 && hv > 0 && hv <= 128 && hv % h == 0, "HV must be a positive multiple of H <= 128");
    auto tokens = [&](const Tensor &x, int heads, int width) {
        TORCH_CHECK(x.dim() == 4 && x.size(0) == 1 && x.size(1) == t && x.size(2) == heads &&
            x.size(3) == width && x.stride(3) == 1 && x.stride(2) == width,
            "expected packed head and channel dimensions");
        return ctx.real(x, false);
    };
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == q.scalar_type() &&
        v.scalar_type() == q.scalar_type(), "q/k/v must be BF16");
    TORCH_CHECK(beta.dim() == 3 && beta.size(0) == 1 && beta.size(1) == t && beta.size(2) == hv &&
        beta.stride(2) == 1, "expected beta [1,T,HV]");
    TORCH_CHECK(pool.dim() == 4 && pool.size(1) == hv && pool.size(2) == V && pool.size(3) == K &&
        pool.stride(3) == 1 && pool.stride(2) == K && pool.stride(1) == V*K && pool.stride(0) >= hv*V*K &&
        (pool.scalar_type() == at::kFloat || pool.scalar_type() == at::kBFloat16),
        "expected FP32/BF16 pool [slots,HV,128,64] with nonoverlapping slots");
    TORCH_CHECK(offsets.dim() == 1 && offsets.numel() >= 2 && slots.dim() == 1, "expected packed boundaries");
    int n = checked(offsets.numel() - 1);
    TORCH_CHECK(!decay || (decay->numel() == hv && lower >= -5 && lower < 0), "invalid A_log or lower_bound");
    TORCH_CHECK(!bias || (decay && bias->numel() == hv*K), "expected dt_bias [HV*64] and A_log");
    TORCH_CHECK(chunks >= 0 && chunks <= t, "invalid snapshot count");
    auto y = at::empty(v.sizes(), v.options());
    Optional snapshots;
    if (chunks) snapshots = at::empty({1, chunks, hv, V, K}, q.options());
    Params args{tokens(q,h,K), tokens(k,h,K), tokens(v,hv,V), tokens(g,hv,K), ctx.real(beta,false),
        decay ? ctx.real(*decay) : View{}, bias ? ctx.real(*bias) : View{}, ctx.real(pool,false),
        ctx.index(slots,n), ctx.index(offsets,n+1LL), ctx.view(y), snapshots ? ctx.view(*snapshots) : View{},
        q.stride(1), k.stride(1), v.stride(1), g.stride(1), beta.stride(1), pool.stride(0),
        t, n, h, hv, checked(pool.size(0)), checked(chunks), static_cast<float>(lower)};
    if (t) ctx.run(launch, args, int64_t(n) * hv * (V / Warps) * Threads);
    return {y, snapshots};
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_kda_asymmetric(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) pool, "
          "Tensor slots, Tensor offsets, Tensor? a_log, Tensor? dt_bias, float lower_bound, int chunks) "
          "-> (Tensor, Tensor?)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_kda_asymmetric", TORCH_FN(extend));
}
}  // namespace
}  // namespace sgl::cce_ops::kda_asymmetric
