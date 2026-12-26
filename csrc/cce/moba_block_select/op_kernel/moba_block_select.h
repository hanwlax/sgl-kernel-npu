// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::moba_block_select {
constexpr int PageBlocks = 32;
constexpr int Pad = 16777215;
struct Params {
    View q, pos, pages, lengths, offsets, keys, ids, counts, partialScores, partialIds;
    int64_t pageStride;
    int rows, requests, width, capacity, parts;
};
aclError launch(const Params &, int, aclrtStream);
aclError merge(const Params &, int, aclrtStream);
}  // namespace sgl::cce_ops::moba_block_select
