// SPDX-License-Identifier: Apache-2.0
#include "moba_topk.h"
#include "aclnn_runtime.h"
#include <aclnnop/aclnn_topk.h>
#include <c10/core/DeviceGuard.h>

namespace sglang::attention {
// Keep indices separate from FP32 scores. Encoding an index in a float
// changes the ordering of nearby scores for long contexts.
std::tuple<at::Tensor, at::Tensor> moba_topk(const at::Tensor &scores, int64_t k)
{
    TORCH_CHECK(scores.is_contiguous() && scores.dim() == 2 && scores.scalar_type() == at::kFloat,
                "moba_topk expects contiguous FP32 [rows, blocks]");
    TORCH_CHECK(scores.size(0) > 0 && k > 0 && k <= scores.size(1), "invalid moba_topk dimensions");
    const c10::DeviceGuard guard(scores.device());
    static auto query = reinterpret_cast<decltype(&aclnnTopkGetWorkspaceSize)>(
        sgl_cann::op_api_symbol_with_fallback("aclnnTopkGetWorkspaceSize"));
    static auto execute = reinterpret_cast<decltype(&aclnnTopk)>(sgl_cann::op_api_symbol_with_fallback("aclnnTopk"));
    auto values = at::empty({scores.size(0), k}, scores.options());
    auto indices = at::empty({scores.size(0), k}, scores.options().dtype(at::kLong));
    auto input = sgl_cann::tensor_descriptor(scores, ACL_FLOAT);
    auto output = sgl_cann::tensor_descriptor(values, ACL_FLOAT);
    auto order = sgl_cann::tensor_descriptor(indices, ACL_INT64);
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto status = query(input.get(), k, 1, true, true, output.get(), order.get(), &bytes, &executor);
    TORCH_CHECK(status == ACL_SUCCESS, "aclnnTopk workspace query failed: ", aclGetRecentErrMsg());
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, scores.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [input, output, order, workspace, bytes, executor, stream]() -> int {
        auto result = execute(workspace.data_ptr(), bytes, executor, stream);
        TORCH_CHECK(result == ACL_SUCCESS, "aclnnTopk failed: ", aclGetRecentErrMsg());
        return result;
    };
    at_npu::native::OpCommand::RunOpApi("aclnnTopk", launch);
    return {values, indices};
}
}  // namespace sglang::attention
