// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/lexus25.h"
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace lexus25 {
namespace {
using Tensor = at::Tensor;
using Optional = c10::optional<Tensor>;

int checked(int64_t value)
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
    void run(Op op, const A &args, int64_t work) const
    {
        const c10::DeviceGuard guard(device);
        auto stream = c10_npu::getCurrentNPUStream(device.index());
        auto status = launch(op, &args, work, stream.stream());
        TORCH_CHECK(status == ACL_SUCCESS, "Lexus25 CCE launch failed: ", status);
    }
};

Tensor pool(const Tensor &x, int64_t divisor)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 3 && x.stride(2) == 1 && divisor > 0, "invalid pooling layout or divisor");
    auto y = at::empty({x.size(0), x.size(2)}, x.options().dtype(at::kFloat));
    Mean args{ctx.real(x, false), ctx.real(y), {}, {}, {}, x.size(0), x.size(0), x.stride(0), x.stride(1),
              checked(x.size(1)), checked(x.size(2)), checked(divisor), 0};
    ctx.run(Op::Mean, args, y.numel());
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
    ctx.run(Op::Mean, args, n * d);
}

Tensor validate(const Tensor &pos, const Tensor &ids, int64_t capacity, int64_t block)
{
    Context ctx(pos);
    TORCH_CHECK(block > 0, "invalid block size");
    int64_t n = pos.numel();
    auto errors = at::empty({(n + 31) / 32}, pos.options().dtype(at::kInt));
    Validate args{ctx.index(pos, n), ctx.index(ids, n), ctx.view(errors), n, capacity, checked(block)};
    ctx.run(Op::Validate, args, n);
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
    ctx.run(Op::Table, args, y.numel());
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
    ctx.run(Op::Scores, args, y.numel() * 32);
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
    ctx.run(Op::Pack, args, out.numel());
}

Tensor reorder(const Tensor &x, int64_t heads, int64_t main)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && heads > 0 && x.size(1) % heads == 0 &&
                main > 0 && main < x.size(1) / heads, "invalid packed query");
    auto y = at::empty({x.size(0), heads, x.size(1) / heads}, x.options());
    Copy args{ctx.real(x), ctx.real(y), y.numel(), 0, 0, 0, y.size(2), heads, main};
    ctx.run(Op::Reorder, args, y.numel());
    return y;
}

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
    Copy args{ctx.view(x), ctx.view(y), y.numel(), start * stride, (start + valid) * stride, 0, 0, 0, 0};
    ctx.run(Op::Shard, args, y.numel());
    return y;
}

Tensor resize(const Tensor &x, int64_t target, int64_t axis)
{
    Context ctx(x);
    TORCH_CHECK((axis == -1 || axis == -2) && x.dim() >= -axis && target >= 0, "invalid KDA resize");
    auto shape = x.sizes().vec();
    shape[x.dim() + axis] = target;
    auto y = at::empty(shape, x.options());
    int64_t stride = axis == -1 ? 1 : x.size(-1);
    Copy args{ctx.real(x), ctx.real(y), y.numel(), 0, 0, x.size(axis) * stride, target * stride, 0, 0};
    ctx.run(Op::Resize, args, y.numel());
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
    ctx.run(Op::Rows, args, count);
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
    ctx.run(Op::State, args, packed.numel());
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
    ctx.run(Op::Normalize, args, args.rows * 32);
    return {oq, ok, og};
}

template <Op mode>
Tensor metadata(const Tensor &x)
{
    Context ctx(x);
    auto y = mode == Op::Sequence ? at::empty({x.numel() + 1}, x.options().dtype(at::kLong)) :
        at::empty(x.sizes(), mode == Op::Positive ? x.options() : x.options().dtype(at::kLong));
    Unary args{ctx.index(x, 0, mode != Op::Sequence), ctx.view(y), {}, y.numel()};
    ctx.run(mode, args, y.numel());
    return y;
}

Tensor dequant(const Tensor &w, const Tensor &scale, at::ScalarType dtype)
{
    Context ctx(w);
    TORCH_CHECK(w.scalar_type() == at::kByte && scale.scalar_type() == at::kByte &&
                w.numel() % 32 == 0 && w.numel() / 32 == scale.numel(), "invalid MXFP8 byte counts");
    auto y = at::empty(w.sizes(), w.options().dtype(dtype));
    Unary args{ctx.view(w), ctx.real(y), ctx.view(scale), w.numel()};
    ctx.run(Op::Dequant, args, y.numel());
    return y;
}

std::tuple<Tensor, Tensor> sortGroups(const Tensor &x)
{
    Context ctx(x);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 512 && x.scalar_type() == at::kInt, "invalid GBSA groups");
    auto y = at::empty({1, x.size(0), 512}, x.options());
    auto counts = at::empty({1, x.size(0)}, x.options());
    Unary args{ctx.view(x), ctx.view(y), ctx.view(counts), x.size(0)};
    ctx.run(Op::Sort, args, x.numel());
    return {y, counts};
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("lexus25_pool(Tensor x, int divisor) -> Tensor");
    m.def("lexus25_route(Tensor keys, Tensor(a!) cache, Tensor ids, int block, Tensor? pos, Tensor? lens, bool graph) -> ()");
    m.def("lexus25_validate(Tensor pos, Tensor ids, int capacity, int block) -> Tensor");
    m.def("lexus25_table(Tensor x, Tensor ids, int width, int step, int capacity, Tensor? columns) -> Tensor");
    m.def("lexus25_scores(Tensor q, Tensor keys, Tensor ids, Tensor pos, Tensor? lens, int block, int width, int pitch) -> Tensor");
    m.def("lexus25_pack(Tensor pos, Tensor? lens, Tensor? indices, Tensor? ranks, Tensor(a!) out, int width, int k, int block, int chunk) -> ()");
    m.def("lexus25_reorder(Tensor x, int heads, int main) -> Tensor");
    m.def("lexus25_shard(Tensor x, int start, int valid, int size) -> Tensor");
    m.def("lexus25_resize(Tensor x, int target, int axis) -> Tensor");
    m.def("lexus25_rows(Tensor x, Tensor ids, Tensor(a!) out, Tensor? scale, float divisor, bool write) -> ()");
    m.def("lexus25_state(Tensor(a!) pool, Tensor slots, Tensor(b!) packed, bool write) -> ()");
    m.def("lexus25_normalize(Tensor q, Tensor k, Tensor g, int target) -> (Tensor, Tensor, Tensor)");
    m.def("lexus25_positive(Tensor x) -> Tensor");
    m.def("lexus25_sequence(Tensor x) -> Tensor");
    m.def("lexus25_boundaries(Tensor x) -> Tensor");
    m.def("lexus25_dequant(Tensor w, Tensor scale, ScalarType dtype) -> Tensor");
    m.def("lexus25_sort(Tensor x) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("lexus25_pool", TORCH_FN(pool));
    m.impl("lexus25_route", TORCH_FN(route));
    m.impl("lexus25_validate", TORCH_FN(validate));
    m.impl("lexus25_table", TORCH_FN(table));
    m.impl("lexus25_scores", TORCH_FN(scores));
    m.impl("lexus25_pack", TORCH_FN(pack));
    m.impl("lexus25_reorder", TORCH_FN(reorder));
    m.impl("lexus25_shard", TORCH_FN(shard));
    m.impl("lexus25_resize", TORCH_FN(resize));
    m.impl("lexus25_rows", TORCH_FN(rows));
    m.impl("lexus25_state", TORCH_FN(state));
    m.impl("lexus25_normalize", TORCH_FN(normalize));
    m.impl("lexus25_positive", TORCH_FN(metadata<Op::Positive>));
    m.impl("lexus25_sequence", TORCH_FN(metadata<Op::Sequence>));
    m.impl("lexus25_boundaries", TORCH_FN(metadata<Op::Boundaries>));
    m.impl("lexus25_dequant", TORCH_FN(dequant));
    m.impl("lexus25_sort", TORCH_FN(sortGroups));
}
}  // namespace
}  // namespace lexus25
