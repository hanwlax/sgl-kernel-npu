// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/tensor_view.h"

namespace sgl::cce_ops::qsa_sort_count_groups {
struct Sort {
    View x, out, counts;
    int64_t count;
};

aclError launchSort(const Sort &args, int blocks, aclrtStream stream);
}  // namespace sgl::cce_ops::qsa_sort_count_groups
