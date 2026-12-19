# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order and independent FP64 references for the router auxiliary loss.

The fixed-order reference mirrors the contract arithmetic used by the Ascend
C kernels: full FP32 max-shift softmax with the shared adjacent-pair tree,
canonical token-order probability accumulation, expert-ascending tree loss
reduction, and the matching VJP formula. The FP64 oracle uses Python float and
``math.fsum`` with independent selection and accumulation code; it shares only
input validation and is not a bitwise target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.contracts.operators.router_aux_loss import AuxLossConfig

from ._tree import adjacent_tree, preserve_subnormals, require_cpu

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class AuxLossReferenceResult:
    loss: torch.Tensor
    raw_loss: torch.Tensor
    counts: torch.Tensor
    probability_sums: torch.Tensor
    mean_probabilities: torch.Tensor
    g_coefficients: torch.Tensor
    probabilities: torch.Tensor
    expert_ids: torch.Tensor
    valid_mask: torch.Tensor
    valid_rows: tuple[int, ...]
    valid_tokens: int


@dataclass(frozen=True)
class AuxLossAccuracyResult:
    loss: torch.Tensor
    raw_loss: torch.Tensor
    counts: torch.Tensor
    probability_sums: torch.Tensor
    mean_probabilities: torch.Tensor
    g_coefficients: torch.Tensor
    d_logits: torch.Tensor
    expert_ids: torch.Tensor
    valid_tokens: int


@dataclass(frozen=True)
class AuxLossFullRouterAccuracyResult:
    loss: torch.Tensor
    raw_loss: torch.Tensor
    counts: torch.Tensor
    probability_sums: torch.Tensor
    mean_probabilities: torch.Tensor
    g_coefficients: torch.Tensor
    d_logits: torch.Tensor
    d_hidden: torch.Tensor
    d_weight: torch.Tensor
    expert_ids: torch.Tensor
    valid_tokens: int


def _validate_logits(contract: MoENumericalContract, logits: torch.Tensor) -> None:
    require_cpu(logits)
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if logits.ndim != 2:
        raise MoEContractError("logits must be [T, E]")
    if logits.shape[1] != contract.num_experts:
        raise MoEContractError(f"logits must have {contract.num_experts} experts")
    if logits.dtype not in _DTYPES:
        raise TypeError("logits must be fp16, bf16, or fp32")


def _validate_mask(logits: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    tokens = logits.shape[0]
    if valid_mask is None:
        return torch.ones(tokens, dtype=torch.bool)
    if not isinstance(valid_mask, torch.Tensor):
        raise MoEContractError("valid_mask must be a tensor")
    if valid_mask.device.type != "cpu":
        raise MoEContractError("valid_mask must be on CPU")
    if valid_mask.dtype is not torch.bool:
        raise MoEContractError("valid_mask must be bool")
    if tuple(valid_mask.shape) != (tokens,):
        raise MoEContractError("valid_mask must have shape [T]")
    return valid_mask


def _validate_logical_ids(logical_ids: torch.Tensor | None, valid_mask: torch.Tensor) -> None:
    if logical_ids is None:
        return
    tokens = valid_mask.shape[0]
    if not isinstance(logical_ids, torch.Tensor):
        raise MoEContractError("logical_ids must be a tensor")
    if logical_ids.device.type != "cpu":
        raise MoEContractError("logical_ids must be on CPU")
    if logical_ids.dtype is not torch.int64:
        raise MoEContractError("logical_ids must be int64")
    if tuple(logical_ids.shape) != (tokens,):
        raise MoEContractError("logical_ids must have shape [T]")
    keys = logical_ids[valid_mask].tolist()
    if len(keys) != len(set(keys)):
        raise MoEContractError("logical_ids must be unique among valid rows")


def _validate_expert_ids(
    contract: MoENumericalContract,
    expert_ids: torch.Tensor | None,
    tokens: int,
    valid_mask: torch.Tensor,
) -> None:
    if expert_ids is None:
        return
    if not isinstance(expert_ids, torch.Tensor):
        raise MoEContractError("expert_ids must be a tensor")
    if expert_ids.device.type != "cpu":
        raise MoEContractError("expert_ids must be on CPU")
    if expert_ids.dtype is not torch.int64:
        raise MoEContractError("expert_ids must be int64")
    if tuple(expert_ids.shape) != (tokens, contract.top_k):
        raise MoEContractError(f"expert_ids must have shape {(tokens, contract.top_k)}")
    for row in valid_mask.nonzero(as_tuple=False).flatten().tolist():
        ids = expert_ids[row].tolist()
        if any(expert < 0 or expert >= contract.num_experts for expert in ids):
            raise MoEContractError("expert_ids is out of range")
        if len(ids) != len(set(ids)):
            raise MoEContractError("expert_ids must select distinct experts per token")


def _validate_inputs(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    logical_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    _validate_logits(contract, logits)
    if (
        contract.input_dtype
        != {
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float32: "float32",
        }[logits.dtype]
    ):
        raise MoEContractError("logits dtype must match contract input_dtype")
    mask = _validate_mask(logits, valid_mask)
    _validate_logical_ids(logical_ids, mask)
    _validate_expert_ids(contract, expert_ids, logits.shape[0], mask)
    if bool(mask.any()):
        if not bool(torch.isfinite(logits[mask]).all()):
            raise MoEContractError("valid logits must contain only finite values")
    rows = mask.nonzero(as_tuple=False).flatten().tolist()
    if logical_ids is not None:
        rows = sorted(rows, key=lambda row: int(logical_ids[row].item()))
    return mask, tuple(rows)


def _select_ids_fp32(contract: MoENumericalContract, row: torch.Tensor) -> torch.Tensor:
    return torch.argsort(row.float(), descending=True, stable=True)[: contract.top_k]


def _softmax_row_fixed_tree(row: torch.Tensor) -> torch.Tensor:
    maximum = row.max()
    exponentials = torch.exp(row - maximum)
    denominator = adjacent_tree(exponentials.unsqueeze(0))
    return exponentials / denominator


def router_aux_loss_reference(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
    *,
    config: AuxLossConfig,
    valid_mask: torch.Tensor | None = None,
    logical_ids: torch.Tensor | None = None,
) -> AuxLossReferenceResult:
    """Fixed-order CPU forward matching the contract arithmetic."""
    if not isinstance(config, AuxLossConfig):
        raise MoEContractError("config must be an AuxLossConfig")
    coefficient = config.validate()
    mask, valid_rows = _validate_inputs(contract, logits, expert_ids, valid_mask, logical_ids)
    tokens, experts = logits.shape
    top_k = contract.top_k
    scores = logits.float()
    if expert_ids is None:
        selected = torch.full((tokens, top_k), -1, dtype=torch.int64)
        for row in valid_rows:
            selected[row] = _select_ids_fp32(contract, scores[row])
        expert_ids_used = selected
    else:
        expert_ids_used = expert_ids
    with preserve_subnormals():
        probabilities = torch.zeros((tokens, experts), dtype=torch.float32)
        counts = torch.zeros(experts, dtype=torch.int64)
        probability_sums = torch.zeros(experts, dtype=torch.float32)
        for row in valid_rows:
            probs = _softmax_row_fixed_tree(scores[row])
            probabilities[row] = probs
            probability_sums = probability_sums + probs
            for expert in expert_ids_used[row].tolist():
                counts[expert] += 1
        valid_tokens = len(valid_rows)
        if valid_tokens == 0:
            zeros = torch.zeros(experts, dtype=torch.float32)
            zero = torch.zeros((), dtype=torch.float32)
            return AuxLossReferenceResult(
                loss=zero,
                raw_loss=zero.clone(),
                counts=counts,
                probability_sums=zeros,
                mean_probabilities=zeros.clone(),
                g_coefficients=zeros.clone(),
                probabilities=probabilities,
                expert_ids=expert_ids_used,
                valid_mask=mask,
                valid_rows=valid_rows,
                valid_tokens=0,
            )
        denominator = torch.tensor(float(valid_tokens), dtype=torch.float32)
        frequency = counts.to(torch.float32) / denominator
        mean_probabilities = probability_sums / denominator
        terms = frequency * mean_probabilities
        raw_loss = torch.tensor(float(experts), dtype=torch.float32) * adjacent_tree(
            terms.unsqueeze(0)
        ).squeeze(0)
        coefficient_tensor = torch.tensor(coefficient, dtype=torch.float32)
        loss = coefficient_tensor * raw_loss
        scale = coefficient_tensor * torch.tensor(float(experts), dtype=torch.float32)
        g_coefficients = (scale * frequency) / denominator
    return AuxLossReferenceResult(
        loss=loss,
        raw_loss=raw_loss,
        counts=counts,
        probability_sums=probability_sums,
        mean_probabilities=mean_probabilities,
        g_coefficients=g_coefficients,
        probabilities=probabilities,
        expert_ids=expert_ids_used,
        valid_mask=mask,
        valid_rows=valid_rows,
        valid_tokens=valid_tokens,
    )


def router_aux_loss_backward_reference(
    probabilities: torch.Tensor,
    g_coefficients: torch.Tensor,
    valid_mask: torch.Tensor | None,
    upstream: float | torch.Tensor = 1.0,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fixed-order VJP matching the Ascend kernel arithmetic."""
    require_cpu(probabilities)
    require_cpu(g_coefficients)
    if probabilities.ndim != 2:
        raise MoEContractError("probabilities must be [T, E]")
    tokens, experts = probabilities.shape
    if tuple(g_coefficients.shape) != (experts,):
        raise MoEContractError("g_coefficients must have shape [E]")
    if probabilities.dtype is not torch.float32 or g_coefficients.dtype is not torch.float32:
        raise TypeError("probabilities and g_coefficients must be float32")
    if valid_mask is None:
        mask = torch.ones(tokens, dtype=torch.bool)
    else:
        mask = _validate_mask(probabilities, valid_mask)
    if isinstance(upstream, torch.Tensor):
        if upstream.numel() != 1:
            raise MoEContractError("upstream must be a scalar")
        upstream_value = float(upstream.detach().cpu().double().item())
    else:
        upstream_value = float(upstream)
    if not math.isfinite(upstream_value):
        raise MoEContractError("upstream must be finite")
    upstream_tensor = torch.tensor(upstream_value, dtype=torch.float32)
    with preserve_subnormals():
        grad = torch.zeros((tokens, experts), dtype=torch.float32)
        for row in mask.nonzero(as_tuple=False).flatten().tolist():
            probs = probabilities[row]
            coupling = adjacent_tree((g_coefficients * probs).unsqueeze(0)).squeeze(0)
            grad[row] = (probs * (g_coefficients - coupling)) * upstream_tensor
        if output_dtype is not None and output_dtype is not torch.float32:
            return grad.to(output_dtype)
    return grad


def _validate_fp64_logits(contract: MoENumericalContract, logits: torch.Tensor) -> None:
    if logits.ndim != 2 or logits.shape[1] != contract.num_experts:
        raise MoEContractError(f"logits must be [T, {contract.num_experts}]")
    if logits.device.type != "cpu":
        raise MoEContractError("logits must be on CPU")


def _aux_loss_fp64_core(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None,
    coefficient: float,
    valid_mask: torch.Tensor | None,
    logical_ids: torch.Tensor | None,
    upstream: float,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    tokens, experts = logits.shape
    top_k = contract.top_k
    if valid_mask is None:
        mask = torch.ones(tokens, dtype=torch.bool)
    else:
        if (
            not isinstance(valid_mask, torch.Tensor)
            or valid_mask.device.type != "cpu"
            or valid_mask.dtype is not torch.bool
            or tuple(valid_mask.shape) != (tokens,)
        ):
            raise MoEContractError("valid_mask must be bool [T] on CPU")
        mask = valid_mask
    if logical_ids is not None:
        if (
            not isinstance(logical_ids, torch.Tensor)
            or logical_ids.device.type != "cpu"
            or logical_ids.dtype is not torch.int64
            or tuple(logical_ids.shape) != (tokens,)
        ):
            raise MoEContractError("logical_ids must be int64 [T] on CPU")
    rows = mask.nonzero(as_tuple=False).flatten().tolist()
    if logical_ids is not None:
        keys = [int(logical_ids[row].item()) for row in rows]
        if len(keys) != len(set(keys)):
            raise MoEContractError("logical_ids must be unique among valid rows")
        rows = sorted(rows, key=lambda row: int(logical_ids[row].item()))
    if expert_ids is None:
        selected = torch.full((tokens, top_k), -1, dtype=torch.int64)
        for row in rows:
            values = logits[row].detach().double().tolist()
            ids = sorted(range(experts), key=lambda expert: (-values[expert], expert))[:top_k]
            selected[row] = torch.tensor(ids, dtype=torch.int64)
        expert_ids_used = selected
    else:
        if (
            not isinstance(expert_ids, torch.Tensor)
            or expert_ids.device.type != "cpu"
            or expert_ids.dtype is not torch.int64
            or tuple(expert_ids.shape) != (tokens, top_k)
        ):
            raise MoEContractError("expert_ids must be int64 [T, K] on CPU")
        for row in rows:
            ids = expert_ids[row].tolist()
            if any(expert < 0 or expert >= experts for expert in ids):
                raise MoEContractError("expert_ids is out of range")
            if len(ids) != len(set(ids)):
                raise MoEContractError("expert_ids must select distinct experts per token")
        expert_ids_used = expert_ids
    if rows and not bool(torch.isfinite(logits[rows]).all()):
        raise MoEContractError("valid logits must contain only finite values")
    valid_tokens = len(rows)
    counts = [0] * experts
    probability_lists: list[list[float]] = [[] for _ in range(experts)]
    row_probs: dict[int, list[float]] = {}
    for row in rows:
        values = logits[row].detach().double().tolist()
        maximum = max(values)
        exponentials = [math.exp(value - maximum) for value in values]
        total = math.fsum(exponentials)
        probs = [value / total for value in exponentials]
        row_probs[row] = probs
        for expert in expert_ids_used[row].tolist():
            counts[expert] += 1
        for expert, prob in enumerate(probs):
            probability_lists[expert].append(prob)
    probability_sums = [math.fsum(values) for values in probability_lists]
    if valid_tokens == 0:
        zero = torch.zeros((), dtype=torch.float64)
        zeros = torch.zeros(experts, dtype=torch.float64)
        return (
            {
                "loss": zero,
                "raw_loss": zero.clone(),
                "counts": torch.zeros(experts, dtype=torch.int64),
                "probability_sums": zeros,
                "mean_probabilities": zeros.clone(),
                "g_coefficients": zeros.clone(),
                "expert_ids": expert_ids_used,
                "valid_tokens": 0,
            },
            torch.zeros((tokens, experts), dtype=torch.float64),
            mask,
        )
    frequency = [count / valid_tokens for count in counts]
    mean_probabilities = [value / valid_tokens for value in probability_sums]
    raw_value = experts * math.fsum(
        frequency[expert] * mean_probabilities[expert] for expert in range(experts)
    )
    g_values = [
        coefficient * experts * frequency[expert] / valid_tokens for expert in range(experts)
    ]
    d_logits = torch.zeros((tokens, experts), dtype=torch.float64)
    for row in rows:
        probs = row_probs[row]
        coupling = math.fsum(g_values[expert] * probs[expert] for expert in range(experts))
        for expert in range(experts):
            d_logits[row, expert] = upstream * (probs[expert] * (g_values[expert] - coupling))
    result = {
        "loss": torch.tensor(coefficient * raw_value, dtype=torch.float64),
        "raw_loss": torch.tensor(raw_value, dtype=torch.float64),
        "counts": torch.tensor(counts, dtype=torch.int64),
        "probability_sums": torch.tensor(probability_sums, dtype=torch.float64),
        "mean_probabilities": torch.tensor(mean_probabilities, dtype=torch.float64),
        "g_coefficients": torch.tensor(g_values, dtype=torch.float64),
        "expert_ids": expert_ids_used,
        "valid_tokens": valid_tokens,
    }
    return result, d_logits, mask


def router_aux_loss_accuracy_reference(
    contract: MoENumericalContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
    *,
    config: AuxLossConfig,
    valid_mask: torch.Tensor | None = None,
    logical_ids: torch.Tensor | None = None,
    upstream: float = 1.0,
) -> AuxLossAccuracyResult:
    """Independent FP64 loss/stats/dLogits oracle (math.fsum, no low-precision cast)."""
    if not isinstance(config, AuxLossConfig):
        raise MoEContractError("config must be an AuxLossConfig")
    coefficient = config.validate()
    require_cpu(logits)
    _validate_fp64_logits(contract, logits)
    if not math.isfinite(float(upstream)):
        raise MoEContractError("upstream must be finite")
    result, d_logits, _ = _aux_loss_fp64_core(
        contract,
        logits.detach().double(),
        expert_ids,
        coefficient,
        valid_mask,
        logical_ids,
        float(upstream),
    )
    return AuxLossAccuracyResult(
        loss=result["loss"],
        raw_loss=result["raw_loss"],
        counts=result["counts"],
        probability_sums=result["probability_sums"],
        mean_probabilities=result["mean_probabilities"],
        g_coefficients=result["g_coefficients"],
        d_logits=d_logits,
        expert_ids=result["expert_ids"],
        valid_tokens=result["valid_tokens"],
    )


def router_aux_loss_full_router_accuracy_reference(
    contract: MoENumericalContract,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    config: AuxLossConfig,
    valid_mask: torch.Tensor | None = None,
    logical_ids: torch.Tensor | None = None,
    upstream: float = 1.0,
) -> AuxLossFullRouterAccuracyResult:
    """Independent FP64 full-router aux loss and projection gradients."""
    if not isinstance(config, AuxLossConfig):
        raise MoEContractError("config must be an AuxLossConfig")
    coefficient = config.validate()
    require_cpu(hidden)
    require_cpu(weight)
    if hidden.ndim != 2 or weight.ndim != 2:
        raise MoEContractError("hidden [T,H] and weight [E,H] must be 2-D")
    if hidden.shape[1] != contract.hidden_size or tuple(weight.shape) != (
        contract.num_experts,
        contract.hidden_size,
    ):
        raise MoEContractError("hidden/weight shapes do not match contract")
    if not bool(torch.isfinite(hidden).all()) or not bool(torch.isfinite(weight).all()):
        raise MoEContractError("hidden and weight must contain only finite values")
    hidden64 = hidden.detach().double()
    weight64 = weight.detach().double()
    logits64 = hidden64 @ weight64.t()
    result, d_logits, _ = _aux_loss_fp64_core(
        contract,
        logits64,
        None,
        coefficient,
        valid_mask,
        logical_ids,
        float(upstream),
    )
    return AuxLossFullRouterAccuracyResult(
        loss=result["loss"],
        raw_loss=result["raw_loss"],
        counts=result["counts"],
        probability_sums=result["probability_sums"],
        mean_probabilities=result["mean_probabilities"],
        g_coefficients=result["g_coefficients"],
        d_logits=d_logits,
        d_hidden=d_logits @ weight64,
        d_weight=d_logits.t() @ hidden64,
        expert_ids=result["expert_ids"],
        valid_tokens=result["valid_tokens"],
    )


__all__ = [
    "AuxLossAccuracyResult",
    "AuxLossFullRouterAccuracyResult",
    "AuxLossReferenceResult",
    "router_aux_loss_accuracy_reference",
    "router_aux_loss_backward_reference",
    "router_aux_loss_full_router_accuracy_reference",
    "router_aux_loss_reference",
]
