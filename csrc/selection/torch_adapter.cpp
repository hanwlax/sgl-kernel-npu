// SPDX-License-Identifier: Apache-2.0
#include "moba_topk.h"
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("moba_topk(Tensor scores, int k) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("moba_topk", TORCH_FN(sglang::attention::moba_topk));
}
