// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::kda_head_padding {
struct State {
    View pool, packed, slots;
    int64_t count, capacity, stride, rows;
    int k, target, write;
};
struct Normalize {
    View q, k, g, oq, ok, og;
    int64_t rows;
    int width, target;
};

struct Resize {
    View x, out;
    int64_t count, srcWidth, dstWidth;
};
struct Boundaries {
    View x, out;
    int64_t count;
};

aclError launchResize(const Resize &args, int blocks, aclrtStream stream);
aclError launchState(const State &args, int blocks, aclrtStream stream);
aclError launchNormalize(const Normalize &args, int blocks, aclrtStream stream);
aclError launchBoundaries(const Boundaries &args, int blocks, aclrtStream stream);
}  // namespace sgl::cce_ops::kda_head_padding
