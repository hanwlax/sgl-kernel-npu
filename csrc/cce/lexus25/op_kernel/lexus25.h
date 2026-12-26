// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl.h>
#include <stdint.h>

namespace lexus25 {
enum Format : int32_t { None, F16, BF16, F32, I32, I64, U8 };
struct View {
    uint64_t ptr;
    Format type;
};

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
struct Copy {
    View x, out;
    int64_t count, start, end;
    int64_t srcWidth, dstWidth, heads, main;
};
struct Rows {
    View x, ids, out, scale;
    int64_t count, capacity, width;
    float divisor;
    int write;
};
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
struct Unary {
    View x, out, aux;
    int64_t count;
};
enum class Op {
    Mean, Scores, Pack, Validate, Table, Reorder, Shard, Resize, Rows, State,
    Normalize, Positive, Boundaries, Sequence, Dequant, Sort
};
aclError launch(Op op, const void *args, int64_t work, aclrtStream stream);
}  // namespace lexus25
