# SPDX-License-Identifier: Apache-2.0
"""MoE operators public package."""

from rl_engine.ops.moe.router import (
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_NUM_EXPERTS,
    QWEN3_MOE_TOP_K,
    RouterResult,
    RoutingResult,
    qwen3_router_contract,
    router_forward,
    router_logits,
    router_topk,
)
from rl_engine.ops.moe.router_aux_loss import (
    AuxLossConfig,
    AuxLossGlobalStats,
    AuxLossPartialStats,
    RouterAuxLossReducer,
    RouterAuxLossResult,
    SingleDeviceRouterAuxLossReducer,
    combine_router_aux_loss_partials,
    router_aux_loss,
)

__all__ = [
    "AuxLossConfig",
    "AuxLossGlobalStats",
    "AuxLossPartialStats",
    "QWEN3_MOE_HIDDEN_SIZE",
    "QWEN3_MOE_NUM_EXPERTS",
    "QWEN3_MOE_TOP_K",
    "RouterAuxLossReducer",
    "RouterAuxLossResult",
    "RouterResult",
    "RoutingResult",
    "SingleDeviceRouterAuxLossReducer",
    "combine_router_aux_loss_partials",
    "qwen3_router_contract",
    "router_aux_loss",
    "router_forward",
    "router_logits",
    "router_topk",
]
