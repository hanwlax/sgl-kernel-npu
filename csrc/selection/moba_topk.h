// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <tuple>

namespace sglang::attention {
std::tuple<at::Tensor, at::Tensor> moba_topk(const at::Tensor &scores, int64_t k);
}
