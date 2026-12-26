# SPDX-License-Identifier: Apache-2.0
"""Native CCE capabilities are fixed when the wheel is built."""

import torch

LEXUS25_ENABLED = hasattr(torch.ops.npu, "lexus25_scores")
