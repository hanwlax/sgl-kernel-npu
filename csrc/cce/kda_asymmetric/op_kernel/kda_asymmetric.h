// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::kda_asymmetric {
constexpr int K = 64, V = 128, Chunk = 64;
struct Params {
    View q, k, v, g, beta, decay, bias, pool, slots, offsets, output, snapshots;
    int64_t qs, ks, vs, gs, bs, poolStride;
    int tokens, sequences, heads, valueHeads, capacity, chunks;
    float lower;
};
aclError launch(const Params &, int, aclrtStream);
}  // namespace sgl::cce_ops::kda_asymmetric
