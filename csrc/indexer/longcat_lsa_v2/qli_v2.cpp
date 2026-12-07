#include "aclnn_runtime.h"

#include <aclnnop/aclnn_lightning_indexer_v2.h>
#include <aclnnop/aclnn_lightning_indexer_v2_metadata.h>
#include <aclnnop/aclnn_quant_lightning_indexer_v2.h>
#include <aclnnop/aclnn_quant_lightning_indexer_v2_metadata.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

namespace {

at::Tensor metadata(const at::Tensor &q_ends, const at::Tensor &key_used, int64_t heads,
                    int64_t key_heads, int64_t head_dim, int64_t width, int64_t max_keys,
                    int64_t topk, int64_t mode, int64_t mask)
{
    const c10::DeviceGuard guard(q_ends.device());
    auto output = at::empty({1024}, q_ends.options().dtype(at::kInt));
    auto q = sgl_cann::tensor_descriptor(q_ends, ACL_INT32);
    auto k = sgl_cann::tensor_descriptor(key_used, ACL_INT32);
    auto out = sgl_cann::tensor_descriptor(output, ACL_INT32);
    char layout_q[] = "TND";
    char layout_k[] = "PA_BBND";
    static auto prepare = reinterpret_cast<decltype(&aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize"));
    static auto run = reinterpret_cast<decltype(&aclnnQuantLightningIndexerV2Metadata)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnQuantLightningIndexerV2Metadata"));
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto launch_api = run;
    aclnnStatus status;
    if (mode == 0) {
        static auto prepare_bf16 = reinterpret_cast<decltype(&aclnnLightningIndexerV2MetadataGetWorkspaceSize)>(
            sgl_cann::op_api_symbol_with_fallback("aclnnLightningIndexerV2MetadataGetWorkspaceSize"));
        launch_api = reinterpret_cast<decltype(&aclnnLightningIndexerV2Metadata)>(
            sgl_cann::op_api_symbol_with_fallback("aclnnLightningIndexerV2Metadata"));
        status = prepare_bf16(q.get(), nullptr, nullptr, k.get(), nullptr, heads, key_heads, head_dim,
                              topk, key_used.size(0), width, max_keys, layout_q, layout_k,
                              mask, 1, out.get(), &workspace_size, &executor);
    } else {
        status = prepare(q.get(), nullptr, nullptr, k.get(), nullptr, heads, key_heads, head_dim,
                         topk, mode, key_used.size(0), width, max_keys, layout_q, layout_k,
                         mask, 1, out.get(), &workspace_size, &executor);
    }
    TORCH_CHECK(status == ACL_SUCCESS, "QLI V2 metadata workspace: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, q_ends.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [q_ends, key_used, output, q, k, out, workspace, workspace_size, executor, stream, launch_api]() -> int {
        auto status = launch_api(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
        TORCH_CHECK(status == ACL_SUCCESS, "QLI V2 metadata execution: ", aclGetRecentErrMsg());
        return status;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnQuantLightningIndexerV2Metadata", launch);
    return output;
}

std::tuple<at::Tensor, at::Tensor> forward(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights, const at::Tensor &qscale,
    const at::Tensor &kscale, const at::Tensor &q_ends, const at::Tensor &key_used,
    const at::Tensor &table, const at::Tensor &input_metadata, int64_t width, int64_t topk, int64_t mode,
    int64_t mask, bool return_scores)
{
    const c10::DeviceGuard guard(query.device());
    TORCH_CHECK(mode >= 0 && mode <= 2, "QLI V2 probe supports BF16, FP8 and INT8");
    auto indices = at::empty({query.size(0), key.size(2), topk}, query.options().dtype(at::kInt));
    auto scores = at::empty(
        {query.size(0), key.size(2), topk}, query.options().dtype(mode == 0 ? at::kFloat : at::kBFloat16));
    auto data_type = mode == 0 ? ACL_BF16 : mode == 1 ? ACL_FLOAT8_E4M3FN : ACL_INT8;
    auto scalar_type = mode == 2 ? ACL_FLOAT16 : ACL_FLOAT;
    auto q = sgl_cann::tensor_descriptor(query, data_type);
    auto k = sgl_cann::tensor_descriptor(key, data_type);
    auto w = sgl_cann::tensor_descriptor(weights, scalar_type);
    auto qs = sgl_cann::tensor_descriptor(qscale, scalar_type);
    auto ks = sgl_cann::tensor_descriptor(kscale, scalar_type);
    auto qe = sgl_cann::tensor_descriptor(q_ends, ACL_INT32);
    auto kl = sgl_cann::tensor_descriptor(key_used, ACL_INT32);
    auto bt = sgl_cann::tensor_descriptor(table, ACL_INT32);
    auto md = sgl_cann::tensor_descriptor(input_metadata, ACL_INT32);
    auto ix = sgl_cann::tensor_descriptor(indices, ACL_INT32);
    auto sy = sgl_cann::tensor_descriptor(scores, mode == 0 ? ACL_FLOAT : ACL_BF16);
    char layout_q[] = "TND";
    char layout_k[] = "PA_BBND";
    static auto prepare = reinterpret_cast<decltype(&aclnnQuantLightningIndexerV2GetWorkspaceSize)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnQuantLightningIndexerV2GetWorkspaceSize"));
    static auto run = reinterpret_cast<decltype(&aclnnQuantLightningIndexerV2)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnQuantLightningIndexerV2"));
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto launch_api = run;
    aclnnStatus status;
    if (mode == 0) {
        static auto prepare_bf16 = reinterpret_cast<decltype(&aclnnLightningIndexerV2GetWorkspaceSize)>(
            sgl_cann::op_api_symbol_with_fallback("aclnnLightningIndexerV2GetWorkspaceSize"));
        launch_api = reinterpret_cast<decltype(&aclnnLightningIndexerV2)>(
            sgl_cann::op_api_symbol_with_fallback("aclnnLightningIndexerV2"));
        status = prepare_bf16(q.get(), k.get(), w.get(), qe.get(), nullptr, nullptr, kl.get(),
                              nullptr, bt.get(), nullptr, md.get(), topk, width, layout_q,
                              layout_k, mask, 1, return_scores ? 1 : 0, ix.get(), sy.get(),
                              &workspace_size, &executor);
    } else {
        status = prepare(q.get(), k.get(), w.get(), qs.get(), ks.get(), qe.get(), nullptr,
                         nullptr, kl.get(), nullptr, bt.get(), nullptr, md.get(), topk, mode,
                         width, layout_q, layout_k, mask, 1, return_scores ? 1 : 0, ix.get(),
                         sy.get(), &workspace_size, &executor);
    }
    TORCH_CHECK(status == ACL_SUCCESS, "QLI V2 workspace: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(workspace_size)}, query.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [query, key, weights, qscale, kscale, q_ends, key_used, table, input_metadata, indices, scores,
                   q, k, w, qs, ks, qe, kl, bt, md, ix, sy,
                   workspace, workspace_size, executor, stream, launch_api]() -> int {
        auto status = launch_api(workspace_size ? workspace.data_ptr() : nullptr, workspace_size, executor, stream);
        TORCH_CHECK(status == ACL_SUCCESS, "QLI V2 execution: ", aclGetRecentErrMsg());
        return status;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnQuantLightningIndexerV2", launch);
    return {indices, scores};
}

}  // namespace

TORCH_LIBRARY(longcat_qli_v2_probe, m)
{
    m.def("metadata(Tensor q_ends, Tensor key_used, int heads, int key_heads, int head_dim, int width, "
          "int max_keys, int topk, int mode, int mask) -> Tensor");
    m.def("forward(Tensor query, Tensor key, Tensor weights, Tensor qscale, Tensor kscale, "
          "Tensor q_ends, Tensor key_used, Tensor table, Tensor metadata, int width, int topk, "
          "int mode, int mask, bool return_scores) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(longcat_qli_v2_probe, PrivateUse1, m)
{
    m.impl("metadata", &metadata);
    m.impl("forward", &forward);
}
