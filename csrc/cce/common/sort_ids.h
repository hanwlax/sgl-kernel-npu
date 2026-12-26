// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "simt.h"

namespace sgl::cce_ops {
// One 512-thread block sorts one GBSA row in ascending logical order.
DEVICE int sortIds(int x, __ubuf__ int *scratch)
{
    int lane = threadIdx.x;
    for (int span = 2; span <= Threads; span *= 2) {
        for (int dist = span / 2; dist; dist /= 2) {
            int other;
            if (dist >= Warp) {
                __syncthreads();
                scratch[lane] = x;
                __syncthreads();
                other = scratch[lane ^ dist];
            } else {
                other = __shfl_xor(x, dist);
            }
            bool high = ((lane & span) != 0) != ((lane & dist) != 0);
            if (high ? other > x : other < x) x = other;
        }
    }
    return x;
}
}  // namespace sgl::cce_ops
