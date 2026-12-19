# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public MoE router interface: logits, stable top-k, gate weights.

Router outputs:

- ``logits``: FP32 ``[T, E]`` (Qwen3.6-35B-A3B: ``E=256``)
- ``expert_ids``: int64 ``[T, K]`` (``K=8``), slot order = descending input
  logits with ties resolved to the smaller expert ID
- ``weights``: FP32 ``[T, K]``, normalized selected softmax weights in slot
  order (``normalize_selected_weights=True, routing_scale=1.0`` for the pinned
  model; configurable through ``MoENumericalContract``)

Padding tokens are ordinary rows: the router is row-local, so a valid token's
outputs do not depend on the number, position, or values of padding rows.
Callers own any validity mask and select valid rows by token index.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.reference.moe_numerical.routing import RoutingResult, route_fixed_tree

QWEN3_MOE_HIDDEN_SIZE = 2048
QWEN3_MOE_NUM_EXPERTS = 256
QWEN3_MOE_TOP_K = 8

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_PROJECTION_DTYPES = (torch.bfloat16, torch.float32)
_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@dataclass(frozen=True)
class RouterResult:
    """Canonical router output for one token batch."""

    logits: torch.Tensor
    expert_ids: torch.Tensor
    weights: torch.Tensor


def qwen3_router_contract(
    *,
    hidden_size: int = QWEN3_MOE_HIDDEN_SIZE,
    num_experts: int = QWEN3_MOE_NUM_EXPERTS,
    top_k: int = QWEN3_MOE_TOP_K,
    input_dtype: str = "float32",
    output_dtype: str = "bfloat16",
    normalize_selected_weights: bool = True,
    routing_scale: float = 1.0,
) -> MoENumericalContract:
    """Contract for the pinned Qwen3.6-35B-A3B MoE router profile.

    Router logits are FP32 (model reference ``hidden.float() @ gate.float().T``)
    and gate weights are FP32; ``input_dtype`` is the routing-stage logits
    dtype. The model normalizes the selected top-k probabilities and uses
    routing scale 1.0; ``output_dtype`` carries the target text BF16 dtype for
    downstream combine/reference alignment.
    """
    return MoENumericalContract(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        normalize_selected_weights=normalize_selected_weights,
        routing_scale=routing_scale,
    )


def _contract_from_logits(logits: torch.Tensor, contract: MoENumericalContract | None):
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.ndim != 2:
        raise ValueError("logits must be a 2-D tensor [T, E]")
    if logits.dtype not in _DTYPE_NAMES:
        raise TypeError(f"logits must be fp16, bf16, or fp32, got {logits.dtype}")
    if contract is not None:
        if not isinstance(contract, MoENumericalContract):
            raise MoEContractError("contract must be a MoENumericalContract")
        return contract
    return qwen3_router_contract(
        num_experts=int(logits.shape[1]),
        input_dtype=_DTYPE_NAMES[logits.dtype],
    )


def _contract_for_projection(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    contract: MoENumericalContract | None,
) -> MoENumericalContract:
    if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("hidden and weight must be torch.Tensors")
    if hidden.ndim != 2 or weight.ndim != 2:
        raise ValueError("hidden [T, H] and weight [E, H] must be 2-D")
    if contract is None:
        return qwen3_router_contract(
            hidden_size=int(hidden.shape[1]),
            num_experts=int(weight.shape[0]),
            input_dtype="float32",
        )
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    return contract


def validate_projection_inputs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    contract: MoENumericalContract,
) -> None:
    """Device-neutral projection validation shared by CPU and Ascend paths."""
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("hidden and weight must be torch.Tensors")
    if hidden.device != weight.device:
        raise ValueError("hidden and weight must be on the same device")
    if hidden.layout != torch.strided or weight.layout != torch.strided:
        raise ValueError("hidden and weight must be strided tensors")
    if hidden.ndim != 2 or weight.ndim != 2:
        raise ValueError("hidden [T, H] and weight [E, H] must be 2-D")
    if hidden.shape[1] != contract.hidden_size:
        raise ValueError(
            f"hidden width {hidden.shape[1]} != contract hidden_size {contract.hidden_size}"
        )
    if tuple(weight.shape) != (contract.num_experts, contract.hidden_size):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} != ({contract.num_experts}, "
            f"{contract.hidden_size})"
        )
    if hidden.dtype not in _SUPPORTED_PROJECTION_DTYPES:
        raise TypeError(f"hidden dtype must be bf16 or fp32, got {hidden.dtype}")
    if weight.dtype != hidden.dtype:
        raise TypeError(f"weight dtype {weight.dtype} must match hidden dtype {hidden.dtype}")
    if contract.input_dtype != "float32":
        raise MoEContractError(
            "router logits are FP32; contract.input_dtype must be 'float32' for router_forward"
        )


def router_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    contract: MoENumericalContract | None = None,
) -> torch.Tensor:
    """Compute FP32 router logits ``[T, E]``.

    CPU uses the model reference FP32 matmul; NPU uses fixed-size BF16 tiles
    with FP32 output for supported projections and rowwise FP32 GEMM otherwise.
    Differentiable wrt ``hidden`` and ``weight`` on both devices.
    """
    contract = _contract_for_projection(hidden, weight, contract)
    if hidden.device.type == "npu":
        from rl_engine.backends.ascend.moe.router import router_logits_ascend

        return router_logits_ascend(hidden, weight, contract)
    if hidden.device.type == "cpu":
        validate_projection_inputs(hidden, weight, contract)
        return hidden.float() @ weight.float().t()
    raise NotImplementedError(f"router_logits is not implemented for device {hidden.device}")


def router_topk(
    logits: torch.Tensor,
    contract: MoENumericalContract | None = None,
) -> RoutingResult:
    """Stable top-k IDs and fixed-tree softmax gate weights.

    Returns ``RoutingResult(expert_ids int64 [T, K], weights FP32 [T, K])``.
    Gate weights are differentiable wrt ``logits`` at fixed selected IDs;
    expert IDs are discrete and have no gradient. With ``contract=None`` the
    expert count is inferred from ``logits.shape[1]`` and the remaining fields
    use the pinned Qwen3 defaults (``top_k=8``, normalized, scale 1.0).
    """
    contract = _contract_from_logits(logits, contract)
    if logits.device.type == "npu":
        from rl_engine.backends.ascend.moe.router import router_topk_ascend

        return router_topk_ascend(logits, contract)
    if logits.device.type == "cpu":
        if logits.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"logits must be fp16, bf16, or fp32, got {logits.dtype}")
        return route_fixed_tree(contract, logits)
    raise NotImplementedError(f"router_topk is not implemented for device {logits.device}")


def router_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    contract: MoENumericalContract | None = None,
) -> RouterResult:
    """Full router: ``hidden [T,H]`` + ``weight [E,H]`` -> ``RouterResult``.

    ``RouterResult`` carries FP32 ``logits [T,E]``, int64 ``expert_ids [T,K]``
    and FP32 ``weights [T,K]``. Logits and gate weights preserve autograd to
    ``hidden`` and ``weight``; expert IDs are non-differentiable.
    """
    contract = _contract_for_projection(hidden, weight, contract)
    if hidden.device.type == "npu":
        from rl_engine.backends.ascend.moe.router import router_forward_ascend

        logits, ids, weights = router_forward_ascend(hidden, weight, contract)
        return RouterResult(logits=logits, expert_ids=ids, weights=weights)
    if hidden.device.type == "cpu":
        logits = router_logits(hidden, weight, contract)
        routed = route_fixed_tree(contract, logits)
        return RouterResult(logits=logits, expert_ids=routed.expert_ids, weights=routed.weights)
    raise NotImplementedError(f"router_forward is not implemented for device {hidden.device}")


__all__ = [
    "QWEN3_MOE_HIDDEN_SIZE",
    "QWEN3_MOE_NUM_EXPERTS",
    "QWEN3_MOE_TOP_K",
    "RouterResult",
    "RoutingResult",
    "qwen3_router_contract",
    "router_forward",
    "router_logits",
    "router_topk",
]
