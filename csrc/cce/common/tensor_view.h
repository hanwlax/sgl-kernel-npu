// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl.h>
#include <stdint.h>

namespace sgl::cce_ops {
enum Format : int32_t { None, F16, BF16, F32, I32, I64, U8 };
struct View {
    uint64_t ptr;
    Format type;
};

constexpr int Threads = 512;
constexpr int Warp = 32;
constexpr int Warps = Threads / Warp;
}  // namespace sgl::cce_ops
