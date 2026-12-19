# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent CPU model/FP64 references for the MoE router.

The fixed-order model reference chains the FP32 projection
``hidden.float() @ weight.float().T`` with the contract's fixed-tree routing
reference. The accuracy oracle evaluates the whole router in FP64 with
``math.fsum`` and explicit per-row selection, sharing only contract validation
with the fixed-order path. Neither reference is a device implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract

from ._tree import require_cpu
from .routing import RoutingResult, route_fixed_tree


@dataclass(frozen=True)
class RouterReferenceResult:
    logits: torch.Tensor
    expert_ids: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True)
class RouterGradientReference:
    d_logits: torch.Tensor
    d_hidden: torch.Tensor
    d_weight: torch.Tensor


def _validate_router_inputs(
    contract: MoENumericalContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> None:
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise MoEContractError("hidden and weight must be tensors")
    if hidden.ndim != 2 or weight.ndim != 2:
        raise MoEContractError("hidden and weight must be 2-D")
    if tuple(hidden.shape[1:]) != (contract.hidden_size,) or tuple(weight.shape) != (
        contract.num_experts,
        contract.hidden_size,
    ):
        raise MoEContractError(
            f"router shapes must be hidden [T, {contract.hidden_size}] and weight "
            f"[{contract.num_experts}, {contract.hidden_size}]"
        )
    for name, value in (("hidden", hidden), ("weight", weight)):
        if value.device.type != "cpu":
            raise MoEContractError(f"{name} must be on CPU")
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(f"{name} must be fp16, bf16, or fp32")
    if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(weight).all()):
        raise MoEContractError("hidden and weight must contain only finite values")


def _validate_gradient_inputs(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor,
    grad_weights: torch.Tensor,
) -> None:
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise MoEContractError("logits must be [T, E]")
    if logits.shape[1] != contract.num_experts:
        raise MoEContractError(f"logits must have {contract.num_experts} experts")
    require_cpu(logits)
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if not bool(torch.isfinite(logits).all()):
        raise MoEContractError("logits must contain only finite values")
    tokens = logits.shape[0]
    shape = (tokens, contract.top_k)
    if not isinstance(expert_ids, torch.Tensor) or tuple(expert_ids.shape) != shape:
        raise MoEContractError(f"expert_ids must have shape {shape}")
    if expert_ids.dtype != torch.int64:
        raise MoEContractError("expert_ids must be int64")
    if not isinstance(grad_weights, torch.Tensor) or tuple(grad_weights.shape) != shape:
        raise MoEContractError(f"grad_weights must have shape {shape}")
    if not grad_weights.is_floating_point():
        raise TypeError("grad_weights must be floating point")
    require_cpu(expert_ids)
    require_cpu(grad_weights)
    if not bool(torch.isfinite(grad_weights).all()):
        raise MoEContractError("grad_weights must contain only finite values")
    if bool(((expert_ids < 0) | (expert_ids >= contract.num_experts)).any()):
        raise MoEContractError("expert_ids is out of range")
    sorted_ids = expert_ids.sort(dim=1).values
    if contract.top_k > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
        raise MoEContractError("expert_ids must be distinct per token")


def router_fixed_tree_reference(
    contract: MoENumericalContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> RouterReferenceResult:
    """Model-style FP32 projection + fixed-order routing reference (CPU)."""
    _validate_router_inputs(contract, hidden, weight)
    if contract.input_dtype != "float32":
        raise MoEContractError("router logits are FP32; contract.input_dtype must be 'float32'")
    logits = hidden.float() @ weight.float().t()
    routed = route_fixed_tree(contract, logits)
    return RouterReferenceResult(logits, routed.expert_ids, routed.weights)


def _route_fp64_row(
    contract: MoENumericalContract,
    row: list[float],
) -> tuple[list[int], list[float]]:
    ids = sorted(range(contract.num_experts), key=lambda expert: (-row[expert], expert))[
        : contract.top_k
    ]
    maximum = max(row)
    exponentials = [math.exp(value - maximum) for value in row]
    total = math.fsum(exponentials)
    selected = [exponentials[expert] / total for expert in ids]
    if contract.normalize_selected_weights:
        denominator = math.fsum(selected)
        selected = [value / denominator for value in selected]
    scale = float(contract.routing_scale)
    return ids, [value * scale for value in selected]


def router_accuracy_reference(
    contract: MoENumericalContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> RouterReferenceResult:
    """Independent FP64 full-router oracle: FP64 projection + math.fsum routing."""
    _validate_router_inputs(contract, hidden, weight)
    logits = hidden.detach().double() @ weight.detach().double().t()
    all_ids: list[list[int]] = []
    all_weights: list[list[float]] = []
    for row in logits.tolist():
        ids, weights = _route_fp64_row(contract, row)
        all_ids.append(ids)
        all_weights.append(weights)
    ids_tensor = torch.tensor(all_ids, dtype=torch.int64).reshape(-1, contract.top_k)
    weights_tensor = torch.tensor(all_weights, dtype=torch.float64).reshape(-1, contract.top_k)
    return RouterReferenceResult(logits, ids_tensor, weights_tensor)


def route_gradient_accuracy_reference(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor,
    grad_weights: torch.Tensor,
) -> torch.Tensor:
    """Independent FP64 dL/dlogits oracle for fixed selected expert ids."""
    _validate_gradient_inputs(contract, logits, expert_ids, grad_weights)
    rows = logits.detach().double().tolist()
    ids_rows = expert_ids.tolist()
    grad_rows = grad_weights.detach().double().tolist()
    scale = float(contract.routing_scale)
    result: list[list[float]] = []
    for row, ids, grads in zip(rows, ids_rows, grad_rows, strict=True):
        maximum = max(row)
        exponentials = [math.exp(value - maximum) for value in row]
        total = math.fsum(exponentials)
        probs = [value / total for value in exponentials]
        d_logits = [0.0] * contract.num_experts
        if contract.normalize_selected_weights:
            selected = [probs[expert] for expert in ids]
            renorm = math.fsum(selected)
            dot = math.fsum(grads[slot] * selected[slot] for slot in range(contract.top_k))
            d_selected = [
                scale * grads[slot] / renorm - scale * dot / (renorm * renorm)
                for slot in range(contract.top_k)
            ]
            selected_grads = [probs[expert] for expert in ids]
            coupling = math.fsum(
                d_selected[slot] * selected_grads[slot] for slot in range(contract.top_k)
            )
            for expert in range(contract.num_experts):
                d_logits[expert] = probs[expert] * (0.0 - coupling)
            for slot, expert in enumerate(ids):
                d_logits[expert] = probs[expert] * (d_selected[slot] - coupling)
        else:
            selected_grads = [scale * grads[slot] for slot in range(contract.top_k)]
            coupling = math.fsum(
                selected_grads[slot] * probs[ids[slot]] for slot in range(contract.top_k)
            )
            for expert in range(contract.num_experts):
                d_logits[expert] = probs[expert] * (0.0 - coupling)
            for slot, expert in enumerate(ids):
                d_logits[expert] = probs[expert] * (selected_grads[slot] - coupling)
        result.append(d_logits)
    return torch.tensor(result, dtype=torch.float64).reshape(logits.shape[0], contract.num_experts)


def router_gradient_accuracy_reference(
    contract: MoENumericalContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    expert_ids: torch.Tensor,
    grad_weights: torch.Tensor,
) -> RouterGradientReference:
    """Independent FP64 dLogits/dHidden/dWeight oracle for the full router."""
    _validate_router_inputs(contract, hidden, weight)
    tokens = hidden.shape[0]
    if not isinstance(expert_ids, torch.Tensor) or tuple(expert_ids.shape) != (
        tokens,
        contract.top_k,
    ):
        raise MoEContractError("expert_ids must match [T, top_k]")
    if not isinstance(grad_weights, torch.Tensor) or tuple(grad_weights.shape) != (
        tokens,
        contract.top_k,
    ):
        raise MoEContractError("grad_weights must match [T, top_k]")
    logits = hidden.detach().double() @ weight.detach().double().t()
    d_logits = route_gradient_accuracy_reference(contract, logits, expert_ids, grad_weights)
    hidden64 = hidden.detach().double()
    weight64 = weight.detach().double()
    d_hidden = d_logits @ weight64
    d_weight = d_logits.t() @ hidden64
    return RouterGradientReference(d_logits, d_hidden, d_weight)


__all__ = [
    "RouterGradientReference",
    "RouterReferenceResult",
    "route_gradient_accuracy_reference",
    "router_accuracy_reference",
    "router_fixed_tree_reference",
    "router_gradient_accuracy_reference",
    "RoutingResult",
]
