# SPDX-License-Identifier: Apache-2.0
"""Keep existing MoBA adapter imports working with the CCE implementations."""

from ...cce.attention.moba import decode_boundaries, mapped_rows

__all__ = ["decode_boundaries", "mapped_rows"]
