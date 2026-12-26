# SPDX-License-Identifier: Apache-2.0
"""Native packed KDA on Ascend 950 with 64 key and 128 value channels."""

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.kda.kda_asymmetric"


@register_impl(_OP, "auto", supported_generations=[Generation.ARCH35])
@register_impl(_OP, "cce", supported_generations=[Generation.ARCH35])
def _extend(
    q, k, v, g, beta, pool, slots, offsets, a_log, dt_bias, lower_bound, chunks
):
    if not hasattr(torch.ops.npu, "cce_kda_asymmetric"):
        raise RuntimeError("Rebuild the wheel with cce_kda_asymmetric")
    y, entering = torch.ops.npu.cce_kda_asymmetric(
        q, k, v, g, beta, pool, slots, offsets, a_log, dt_bias, lower_bound, chunks
    )
    return (y, entering) if chunks else y


@register_operator(_OP)
def kda_asymmetric(
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    a_log=None,
    dt_bias=None,
    lower_bound=-5.0,
    snapshot_chunks=0,
    impl="auto",
):
    """Run packed BSND KDA and update distinct valid V-first slots in place.

    Pass unnormalized BF16 q/k and either raw g and beta with a_log, or
    log-decay and activated beta without a_log. Negative/out-of-range slots
    start from zero and never write. For entering states, set snapshot_chunks
    to the host-known sum of ceil(request_tokens / 64) across the batch.
    """
    return get_impl_by_name(_OP, impl)(
        q,
        k,
        v,
        g,
        beta,
        ssm_states,
        cache_indices,
        query_start_loc,
        a_log,
        dt_bias,
        lower_bound,
        snapshot_chunks,
    )
