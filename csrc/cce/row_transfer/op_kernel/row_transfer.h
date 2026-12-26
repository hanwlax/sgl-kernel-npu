// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::row_transfer {
struct Rows {
    View x, ids, out, scale;
    int64_t count, capacity, width;
    float divisor;
    int write;
};

struct Shard {
    View x, out;
    int64_t count, start, end;
};

aclError launchShard(const Shard &args, int blocks, aclrtStream stream);
aclError launchRows(const Rows &args, int blocks, aclrtStream stream);
}  // namespace sgl::cce_ops::row_transfer
