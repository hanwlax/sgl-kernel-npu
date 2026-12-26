// SPDX-License-Identifier: Apache-2.0
#include "op_kernel/moba_block_select.h"
#include "../common/torch_context.h"

namespace sgl::cce_ops::moba_block_select {
namespace {
std::tuple<Tensor,Tensor> select(const Tensor &q, const Tensor &pos, const Tensor &pages,
    const Tensor &lengths, const Tensor &keys, const Optional &offsets)
{
    Context ctx(q);
    TORCH_CHECK(q.dim() == 2 && q.size(1) == 256 && q.scalar_type() == at::kFloat,
                "expected FP32 pooled queries [T,256]");
    TORCH_CHECK(keys.dim() == 2 && keys.size(1) == 256 && keys.size(0) >= PageBlocks,
                "expected physical route keys [capacity,256]");
    TORCH_CHECK(pages.dim() == 2 && pages.scalar_type() == at::kInt && pages.stride(1) == 1 &&
        pages.size(1) > 0 && pages.size(1) <= keys.size(0) / PageBlocks &&
        pages.size(1) <= Pad / PageBlocks, "expected int32 [B,P] table in 128-token pages");
    int rows = checked(q.size(0)), n = checked(pages.size(0)), width = checked(pages.size(1) * PageBlocks);
    TORCH_CHECK(pos.dim() == 1 && pos.numel() == rows && lengths.dim() == 1 && lengths.numel() == n &&
        (offsets ? offsets->dim() == 1 && offsets->numel() == n+1LL : n == rows) && (!rows || n),
        "expected [T] positions, [B] lengths and packed [B+1] offsets or one query per request");
    auto ids = at::empty({1, rows, Threads}, pages.options());
    auto counts = at::empty({1, rows}, pages.options());
    // Split the candidate dimension for small decode batches only. Workspace
    // is bounded by 64 partial lists, independent of the context length.
    int parts = std::min(std::max(1, 64 / std::max(1, rows)), (width + 2047) / 2048);
    Params a{ctx.real(q), ctx.index(pos,rows), ctx.view(pages,false), ctx.index(lengths,n),
        ctx.optionalIndex(offsets,n+1LL), ctx.real(keys), ctx.view(ids), ctx.view(counts), {}, {},
        pages.stride(0), rows, n, width, checked(keys.size(0)), parts};
    Tensor scores, logical;
    if (parts > 1) {
        scores = at::empty({rows, parts, Threads}, q.options());
        logical = at::empty({rows, parts, Threads}, pages.options());
        a.partialScores = ctx.view(scores);
        a.partialIds = ctx.view(logical);
    }
    ctx.run(launch, a, int64_t(rows) * parts * Threads);
    if (parts > 1) ctx.run(merge, a, int64_t(rows) * Threads);
    return {ids, counts};
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("cce_moba_block_select(Tensor q, Tensor positions, Tensor pages, Tensor lengths, "
          "Tensor route_cache, Tensor? cu_seqlens_q) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("cce_moba_block_select", TORCH_FN(select));
}
}  // namespace
}  // namespace sgl::cce_ops::moba_block_select
