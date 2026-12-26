// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/kda_head_padding.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::kda_head_padding {
namespace {
Tensor resize(const Tensor &x, int64_t target, int64_t axis)
{
    Context ctx(x);
    TORCH_CHECK((axis == -1 || axis == -2) && x.dim() >= -axis && target >= 0, "invalid KDA resize");
    auto shape = x.sizes().vec();
    shape[x.dim() + axis] = target;
    auto y = at::empty(shape, x.options());
    int64_t stride = axis == -1 ? 1 : x.size(-1);
    Resize args{ctx.real(x), ctx.real(y), y.numel(), x.size(axis) * stride, target * stride};
    ctx.run(launchResize, args, y.numel());
    return y;
}

void state(const Tensor &pool, const Tensor &slots, const Tensor &packed, bool write)
{
    Context ctx(pool);
    TORCH_CHECK(pool.dim() == 4 && pool.size(0) && pool[0].is_contiguous() && packed.dim() == 4 &&
                packed.size(0) == slots.numel() && pool.size(1) == packed.size(1) &&
                pool.size(2) == packed.size(2) && pool.size(3) <= packed.size(3), "invalid KDA state");
    State args{ctx.real(pool, false), ctx.real(packed), ctx.index(slots, 0), packed.numel(),
               pool.size(0), pool.stride(0), pool.size(1) * pool.size(2), checked(pool.size(3)),
               checked(packed.size(3)), write};
    ctx.run(launchState, args, packed.numel());
}

std::tuple<Tensor, Tensor, Tensor> normalize(const Tensor &q, const Tensor &k, const Tensor &g, int64_t target)
{
    Context ctx(q);
    TORCH_CHECK(q.dim() && q.sizes() == k.sizes() && g.dim() && g.size(-1) == q.size(-1) &&
                q.size(-1) > 0 && target >= q.size(-1), "invalid KDA projection");
    auto shape = q.sizes().vec();
    shape.back() = target;
    auto oq = at::empty(shape, q.options());
    auto ok = at::empty(shape, k.options());
    bool fused = g.sizes() == q.sizes();
    auto og = fused ? at::empty(shape, g.options()) : resize(g, target, -1);
    Normalize args{ctx.real(q), ctx.real(k), ctx.real(g), ctx.real(oq), ctx.real(ok), ctx.real(og),
                   q.numel() / q.size(-1), checked(q.size(-1)), checked(target)};
    if (!fused) args.g = {};
    ctx.run(launchNormalize, args, args.rows * 32);
    return {oq, ok, og};
}

Tensor boundaries(const Tensor &x)
{
    Context ctx(x);
    auto y = at::empty(x.sizes(), x.options().dtype(at::kLong));
    Boundaries args{ctx.index(x, 0), ctx.view(y), y.numel()};
    ctx.run(launchBoundaries, args, y.numel());
    return y;
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_kda_resize_heads(Tensor x, int target, int axis) -> Tensor");
    m.def("cce_kda_transfer_state(Tensor(a!) pool, Tensor slots, Tensor(b!) packed, bool write) -> ()");
    m.def("cce_kda_normalize_heads(Tensor q, Tensor k, Tensor g, int target) -> (Tensor, Tensor, Tensor)");
    m.def("cce_kda_cast_boundaries(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_kda_resize_heads", TORCH_FN(resize));
    m.impl("cce_kda_transfer_state", TORCH_FN(state));
    m.impl("cce_kda_normalize_heads", TORCH_FN(normalize));
    m.impl("cce_kda_cast_boundaries", TORCH_FN(boundaries));
}

}  // namespace
}  // namespace sgl::cce_ops::kda_head_padding
