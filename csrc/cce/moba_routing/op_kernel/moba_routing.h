// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::moba_routing {
// All metadata travels in the launch packet. No device-to-host reads at capture.
struct Mean {
    View x, out, ids, pos, lengths;
    int64_t rows, capacity, rowStride, headStride;
    int heads, dim, divisor, graph;
};
struct Scores {
    View q, keys, ids, pos, lengths, out;
    int64_t stride, capacity;
    int rows, width, pitch, dim, block;
};
struct Pack {
    View pos, lengths, indices, ranks, out;
    int rows, width, candidates, k, block, topk, chunk;
};
struct Validate {
    View pos, ids, errors;
    int64_t rows, capacity;
    int block;
};
struct Table {
    View table, ids, columns, out;
    int64_t rows, cols, s0, s1, width, capacity, step, count;
};

struct Reorder {
    View x, out;
    int64_t count, width, heads, main;
};
struct Positive {
    View x, out;
    int64_t count;
};
struct Sequence {
    View out;
    int64_t count;
};

aclError launchMean(const Mean &args, int blocks, aclrtStream stream);
aclError launchValidate(const Validate &args, int blocks, aclrtStream stream);
aclError launchTable(const Table &args, int blocks, aclrtStream stream);
aclError launchScores(const Scores &args, int blocks, aclrtStream stream);
aclError launchPack(const Pack &args, int blocks, aclrtStream stream);
aclError launchReorder(const Reorder &args, int blocks, aclrtStream stream);
aclError launchPositive(const Positive &args, int blocks, aclrtStream stream);
aclError launchSequence(const Sequence &args, int blocks, aclrtStream stream);
}  // namespace sgl::cce_ops::moba_routing
