# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU numerical references; not registered as Ascend execution backends."""

from .combine import combine_accuracy_reference, combine_fixed_tree
from .router import (
    RouterGradientReference,
    RouterReferenceResult,
    route_gradient_accuracy_reference,
    router_accuracy_reference,
    router_fixed_tree_reference,
    router_gradient_accuracy_reference,
)
from .router_aux_loss import (
    AuxLossAccuracyResult,
    AuxLossFullRouterAccuracyResult,
    AuxLossReferenceResult,
    router_aux_loss_accuracy_reference,
    router_aux_loss_backward_reference,
    router_aux_loss_full_router_accuracy_reference,
    router_aux_loss_reference,
)
from .routing import RoutingResult, route_accuracy_reference, route_fixed_tree

__all__ = [
    "AuxLossAccuracyResult",
    "AuxLossFullRouterAccuracyResult",
    "AuxLossReferenceResult",
    "RouterGradientReference",
    "RouterReferenceResult",
    "RoutingResult",
    "combine_accuracy_reference",
    "combine_fixed_tree",
    "route_accuracy_reference",
    "route_fixed_tree",
    "route_gradient_accuracy_reference",
    "router_accuracy_reference",
    "router_aux_loss_accuracy_reference",
    "router_aux_loss_backward_reference",
    "router_aux_loss_full_router_accuracy_reference",
    "router_aux_loss_reference",
    "router_fixed_tree_reference",
    "router_gradient_accuracy_reference",
]
