// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/moba_routing.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::moba_routing {
namespace {
Tensor pool(const Tensor &x, int64_t divisor)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 3 && x.stride(2) == 1 && divisor > 0, "invalid pooling layout or divisor");
    auto y = at::empty({x.size(0), x.size(2)}, x.options().dtype(at::kFloat));
    Mean args{ctx.real(x, false), ctx.real(y), {}, {}, {}, x.size(0), x.size(0), x.stride(0), x.stride(1),
              checked(x.size(1)), checked(x.size(2)), checked(divisor), 0};
    ctx.run(launchMean, args, y.numel());
    return y;
}

void route(const Tensor &keys, const Tensor &cache, const Tensor &ids, int64_t block,
           const Optional &pos, const Optional &lens, bool graph)
{
    Context ctx(keys);
    TORCH_CHECK(block > 0 && keys.dim() == 2 && cache.dim() == 2 && cache.size(1) == keys.size(1) &&
                cache.size(0) >= keys.size(0) / block && keys.scalar_type() == cache.scalar_type(),
                "invalid route storage");
    int64_t n = ids.numel();
    int d = checked(keys.size(1));
    Mean args{ctx.real(keys), ctx.real(cache), ctx.index(ids, n), ctx.optionalIndex(pos, n),
              ctx.optionalIndex(lens, n), n, keys.size(0) / block, checked(block) * (int64_t)d, d,
              checked(block), d, checked(block), graph};
    ctx.run(launchMean, args, n * d);
}

Tensor validate(const Tensor &pos, const Tensor &ids, int64_t capacity, int64_t block)
{
    Context ctx(pos);
    TORCH_CHECK(block > 0, "invalid block size");
    int64_t n = pos.numel();
    auto errors = at::empty({(n + 31) / 32}, pos.options().dtype(at::kInt));
    Validate args{ctx.index(pos, n), ctx.index(ids, n), ctx.view(errors), n, capacity, checked(block)};
    ctx.run(launchValidate, args, n);
    return errors;
}

Tensor table(const Tensor &x, const Tensor &ids, int64_t width, int64_t step, int64_t capacity,
             const Optional &columns)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.numel() && width >= 0 && step > 0 && capacity > 0 &&
                width <= INT64_MAX / step, "invalid request table");
    auto y = at::empty({ids.numel(), width}, columns ? x.options() : x.options().dtype(at::kInt));
    Table args{ctx.index(x, 1, false), ctx.index(ids, 0), ctx.optionalIndex(columns, width), ctx.view(y),
               x.size(0), x.size(1), x.stride(0), x.stride(1), width, capacity, step, y.numel()};
    ctx.run(launchTable, args, y.numel());
    return y;
}

Tensor scores(const Tensor &q, const Tensor &keys, const Tensor &ids, const Tensor &pos,
              const Optional &lens, int64_t block, int64_t width, int64_t pitch)
{
    Context ctx(q);
    TORCH_CHECK(q.dim() == 2 && keys.dim() == 2 && keys.size(0) && keys.size(1) == q.size(1) &&
                block > 0 && width > 0 && pitch >= width, "invalid route scores");
    int n = checked(q.size(0));
    TORCH_CHECK(ids.dim() == (lens ? 2 : 1) && (!lens || ids.size(0) == n) &&
                ids.size(-1) >= width && ids.stride(-1) == 1, "invalid route table");
    auto y = at::empty({n, pitch}, q.options().dtype(at::kFloat));
    Scores args{ctx.real(q), ctx.real(keys), ctx.index(ids, 0, false), ctx.index(pos, n),
                ctx.optionalIndex(lens, n), ctx.real(y), lens ? ids.stride(0) : 0, keys.size(0),
                n, checked(width), checked(pitch), checked(q.size(1)), checked(block)};
    ctx.run(launchScores, args, y.numel() * 32);
    return y;
}

void pack(const Tensor &pos, const Optional &lens, const Optional &indices, const Optional &ranks,
          const Tensor &out, int64_t width, int64_t k, int64_t block, int64_t chunk)
{
    Context ctx(pos);
    TORCH_CHECK(out.dim() == 2 && out.scalar_type() == at::kInt && block > 0 && chunk > 0 &&
                k >= 0 && k < out.size(1) && (indices || !k) && (!ranks || k), "invalid top-k packing");
    int n = checked(out.size(0));
    int candidates = indices && n ? checked(indices->numel() / n) : 0;
    TORCH_CHECK(candidates >= k, "insufficient top-k indices");
    Pack args{ctx.index(pos, n), ctx.optionalIndex(lens, n), ctx.optionalIndex(indices, 0),
              ctx.optionalIndex(ranks, (int64_t)n * k), ctx.view(out), n, checked(width),
              candidates, checked(k), checked(block), checked(out.size(1)), checked(chunk)};
    ctx.run(launchPack, args, out.numel());
}

Tensor reorder(const Tensor &x, int64_t heads, int64_t main)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && heads > 0 && x.size(1) % heads == 0 &&
                main > 0 && main < x.size(1) / heads, "invalid packed query");
    auto y = at::empty({x.size(0), heads, x.size(1) / heads}, x.options());
    Reorder args{ctx.real(x), ctx.real(y), y.numel(), y.size(2), heads, main};
    ctx.run(launchReorder, args, y.numel());
    return y;
}

Tensor positive(const Tensor &x)
{
    Context ctx(x);
    auto y = at::empty(x.sizes(), x.options());
    Positive args{ctx.index(x, 0), ctx.view(y), y.numel()};
    ctx.run(launchPositive, args, y.numel());
    return y;
}

Tensor sequence(const Tensor &x)
{
    Context ctx(x);
    ctx.index(x, 0, false);
    auto y = at::empty({x.numel() + 1}, x.options().dtype(at::kLong));
    Sequence args{ctx.view(y), y.numel()};
    ctx.run(launchSequence, args, y.numel());
    return y;
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_moba_pool_query(Tensor x, int divisor) -> Tensor");
    m.def("cce_moba_route_mean(Tensor keys, Tensor(a!) cache, Tensor ids, int block, Tensor? pos, Tensor? lens, bool graph) -> ()");
    m.def("cce_moba_validate_slots(Tensor pos, Tensor ids, int capacity, int block) -> Tensor");
    m.def("cce_moba_gather_table(Tensor x, Tensor ids, int width, int step, int capacity, Tensor? columns) -> Tensor");
    m.def("cce_moba_route_scores(Tensor q, Tensor keys, Tensor ids, Tensor pos, Tensor? lens, int block, int width, int pitch) -> Tensor");
    m.def("cce_moba_pack_topk(Tensor pos, Tensor? lens, Tensor? indices, Tensor? ranks, Tensor(a!) out, int width, int k, int block, int chunk) -> ()");
    m.def("cce_moba_reorder_query(Tensor x, int heads, int main) -> Tensor");
    m.def("cce_moba_clamp_lengths(Tensor x) -> Tensor");
    m.def("cce_moba_decode_boundaries(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_moba_pool_query", TORCH_FN(pool));
    m.impl("cce_moba_route_mean", TORCH_FN(route));
    m.impl("cce_moba_validate_slots", TORCH_FN(validate));
    m.impl("cce_moba_gather_table", TORCH_FN(table));
    m.impl("cce_moba_route_scores", TORCH_FN(scores));
    m.impl("cce_moba_pack_topk", TORCH_FN(pack));
    m.impl("cce_moba_reorder_query", TORCH_FN(reorder));
    m.impl("cce_moba_clamp_lengths", TORCH_FN(positive));
    m.impl("cce_moba_decode_boundaries", TORCH_FN(sequence));
}

}  // namespace
}  // namespace sgl::cce_ops::moba_routing
