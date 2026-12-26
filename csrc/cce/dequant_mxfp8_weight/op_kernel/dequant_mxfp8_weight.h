// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::dequant_mxfp8_weight {
struct Dequant {
    View x, out, scales;
    int64_t count;
};

aclError launchDequant(const Dequant &args, int blocks, aclrtStream stream);
}  // namespace sgl::cce_ops::dequant_mxfp8_weight
