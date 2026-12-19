# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public MoE router auxiliary loss and cross-rank reduction interface.

The default :class:`AuxLossConfig` is disabled. See
``rl_engine/contracts/operators/router_aux_loss.py`` for the versioned formula,
traceability, denominator, mask, empty-domain and cast policy.

The operator is deliberately separate from the main gate-weight path in
:mod:`rl_engine.ops.moe.router`: gate weights are renormalized selected softmax
weights, while the auxiliary load-balancing loss uses the full softmax over all
experts and a discrete frequency term from the selected expert IDs. Their
logits gradients are distinct VJPs and combine additively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.contracts.operators.router_aux_loss import (
    MAX_AUX_LOSS_EXPERTS,
    MAX_AUX_LOSS_TOP_K,
    ROUTER_AUX_LOSS_CONTRACT_ID,
    ROUTER_AUX_LOSS_FORMULA,
    ROUTER_AUX_LOSS_REDUCTION_ORDER,
    AuxLossConfig,
    validate_aux_loss_config,
)
from rl_engine.reference.moe_numerical._tree import adjacent_tree, preserve_subnormals
from rl_engine.reference.moe_numerical.router_aux_loss import (
    router_aux_loss_backward_reference,
    router_aux_loss_reference,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@dataclass(frozen=True)
class RouterAuxLossResult:
    """Auxiliary loss output and diagnostics for one loss domain."""

    loss: torch.Tensor | None
    raw_loss: torch.Tensor | None
    expert_ids: torch.Tensor | None
    counts: torch.Tensor | None
    probability_sums: torch.Tensor | None
    mean_probabilities: torch.Tensor | None
    g_coefficients: torch.Tensor | None
    valid_tokens: int
    partial_stats: "AuxLossPartialStats | None"
    execution: dict


@dataclass(frozen=True)
class AuxLossPartialStats:
    """One rank's or chunk's local statistics in a shared loss domain.

    Tensors may live on the compute device; combine copies them to CPU
    (synchronizing when they are not already on CPU) before deterministic
    reduction.
    """

    rank: int
    valid_tokens: int
    counts: torch.Tensor
    probability_sums: torch.Tensor


@dataclass(frozen=True)
class AuxLossGlobalStats:
    """Canonical combined statistics and loss for a complete loss domain."""

    valid_tokens: int
    counts: torch.Tensor
    probability_sums: torch.Tensor
    mean_probabilities: torch.Tensor
    g_coefficients: torch.Tensor
    raw_loss: torch.Tensor
    loss: torch.Tensor
    world_size: int
    ranks: tuple[int, ...]
    contract_id: str
    profile_version: str


class RouterAuxLossReducer(Protocol):
    """Cross-rank reduction boundary; real multi-rank transport is outside this interface."""

    def reduce(self, local: AuxLossPartialStats) -> AuxLossGlobalStats: ...


def _validate_partial(
    partial: AuxLossPartialStats, contract: MoENumericalContract
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if not isinstance(partial, AuxLossPartialStats):
        raise MoEContractError("partial must be an AuxLossPartialStats")
    if type(partial.rank) is not int or partial.rank < 0:
        raise MoEContractError("partial rank must be a nonnegative integer")
    if (
        type(partial.valid_tokens) is not int
        or partial.valid_tokens < 0
        or partial.valid_tokens > 2**53
    ):
        raise MoEContractError("partial valid_tokens must be a nonnegative integer")
    for name, value in (("counts", partial.counts), ("probability_sums", partial.probability_sums)):
        if not isinstance(value, torch.Tensor):
            raise MoEContractError(f"{name} must be a tensor")
        if value.layout != torch.strided or tuple(value.shape) != (contract.num_experts,):
            raise MoEContractError(f"{name} must be strided [{contract.num_experts}]")
    if partial.counts.dtype is not torch.int64:
        raise MoEContractError("partial counts must be int64")
    if partial.probability_sums.dtype is not torch.float32:
        raise MoEContractError("partial probability_sums must be float32")
    counts = partial.counts.detach().to(device="cpu", copy=True).contiguous()
    probability_sums = partial.probability_sums.detach().to(device="cpu", copy=True).contiguous()
    if bool((counts < 0).any()):
        raise MoEContractError("partial counts must be nonnegative")
    if bool(((counts < 0) | (counts >= 2**53)).any()):
        raise MoEContractError("partial counts exceed exact integer range")
    if int(counts.sum().item()) != partial.valid_tokens * contract.top_k:
        raise MoEContractError("partial counts must sum to valid_tokens * top_k")
    if not bool(torch.isfinite(probability_sums).all()):
        raise MoEContractError("partial probability_sums must be finite")
    if bool((probability_sums < 0).any()):
        raise MoEContractError("partial probability_sums must be nonnegative")
    return partial.rank, counts, probability_sums


def combine_router_aux_loss_partials(
    partials: list[AuxLossPartialStats] | tuple[AuxLossPartialStats, ...],
    *,
    contract: MoENumericalContract,
    config: AuxLossConfig | None = None,
) -> AuxLossGlobalStats:
    """Deterministic reference combine for complete-domain partial statistics.

    Ranks must be ``0..world_size-1`` and each rank contributes its complete
    local valid-token ownership. Integer counts are summed exactly; FP32
    probability sums are reduced in ascending rank order with the contract's
    adjacent-pair tree. Partial tensors may be on the compute device and are
    copied to CPU here (synchronizing if needed). Disabled configs yield zero
    loss and zero g coefficients while still reporting raw statistics. The caller
    is responsible for transporting partial statistics between ranks.
    """
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    config, coefficient = validate_aux_loss_config(config)
    if not config.enabled:
        coefficient = 0.0
    if not isinstance(partials, (list, tuple)) or not partials:
        raise MoEContractError("partials must be a non-empty sequence")
    checked = [_validate_partial(partial, contract) for partial in partials]
    checked.sort(key=lambda item: item[0])
    ranks = tuple(item[0] for item in checked)
    if ranks != tuple(range(len(checked))):
        raise MoEContractError("partial ranks must be contiguous 0..world_size-1")
    valid_tokens = sum(int(partial.valid_tokens) for partial in partials)
    counts = torch.zeros(contract.num_experts, dtype=torch.int64)
    for _, partial_counts, _ in checked:
        counts = counts + partial_counts
    with preserve_subnormals():
        stacked = torch.stack(
            [probability_sums for _, _, probability_sums in checked], dim=1
        ).contiguous()
        probability_sums = adjacent_tree(stacked).contiguous()
        if valid_tokens == 0:
            zeros = torch.zeros(contract.num_experts, dtype=torch.float32)
            zero = torch.zeros((), dtype=torch.float32)
            return AuxLossGlobalStats(
                valid_tokens=0,
                counts=counts,
                probability_sums=zeros,
                mean_probabilities=zeros.clone(),
                g_coefficients=zeros.clone(),
                raw_loss=zero,
                loss=zero.clone(),
                world_size=len(checked),
                ranks=ranks,
                contract_id=ROUTER_AUX_LOSS_CONTRACT_ID,
                profile_version=config.version,
            )
        denominator = torch.tensor(float(valid_tokens), dtype=torch.float32)
        frequency = counts.to(torch.float32) / denominator
        mean_probabilities = probability_sums / denominator
        raw_loss = torch.tensor(float(contract.num_experts), dtype=torch.float32) * adjacent_tree(
            (frequency * mean_probabilities).unsqueeze(0)
        ).squeeze(0)
        coefficient_tensor = torch.tensor(coefficient, dtype=torch.float32)
        loss = coefficient_tensor * raw_loss
        scale = coefficient_tensor * torch.tensor(float(contract.num_experts), dtype=torch.float32)
        g_coefficients = (scale * frequency) / denominator
    return AuxLossGlobalStats(
        valid_tokens=valid_tokens,
        counts=counts,
        probability_sums=probability_sums,
        mean_probabilities=mean_probabilities,
        g_coefficients=g_coefficients,
        raw_loss=raw_loss,
        loss=loss,
        world_size=len(checked),
        ranks=ranks,
        contract_id=ROUTER_AUX_LOSS_CONTRACT_ID,
        profile_version=config.version,
    )


class SingleDeviceRouterAuxLossReducer:
    """Single-card reducer; multi-rank transport is intentionally unsupported."""

    def __init__(self, contract: MoENumericalContract, config: AuxLossConfig | None = None) -> None:
        if not isinstance(contract, MoENumericalContract):
            raise MoEContractError("contract must be a MoENumericalContract")
        validate_aux_loss_config(config)
        self.contract = contract
        self.config = config

    def reduce(self, local: AuxLossPartialStats) -> AuxLossGlobalStats:
        if not isinstance(local, AuxLossPartialStats) or local.rank != 0:
            raise MoEContractError("single-device reducer accepts only local rank 0")
        return combine_router_aux_loss_partials([local], contract=self.contract, config=self.config)


def _contract_from_logits(
    logits: torch.Tensor, contract: MoENumericalContract | None
) -> MoENumericalContract:
    if contract is not None:
        if not isinstance(contract, MoENumericalContract):
            raise MoEContractError("contract must be a MoENumericalContract")
        return contract
    from rl_engine.ops.moe.router import QWEN3_MOE_NUM_EXPERTS, qwen3_router_contract

    if logits.shape[1] != QWEN3_MOE_NUM_EXPERTS:
        raise MoEContractError(f"contract is required when num_experts != {QWEN3_MOE_NUM_EXPERTS}")
    return qwen3_router_contract(input_dtype=_DTYPE_NAMES[logits.dtype])


def _validate_public_inputs(
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    logical_ids: torch.Tensor | None,
    contract: MoENumericalContract,
    chunk_rows: int | None,
) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type not in ("cpu", "npu"):
        raise NotImplementedError(f"router_aux_loss is not implemented for device {logits.device}")
    if logits.layout != torch.strided or logits.ndim != 2:
        raise ValueError("logits must be a strided 2-D tensor [T, E]")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"logits must be fp16, bf16, or fp32, got {logits.dtype}")
    if contract.num_experts != logits.shape[1]:
        raise ValueError(
            f"logits width {logits.shape[1]} != contract num_experts {contract.num_experts}"
        )
    if contract.num_experts > MAX_AUX_LOSS_EXPERTS:
        raise MoEContractError(
            f"num_experts {contract.num_experts} exceeds supported {MAX_AUX_LOSS_EXPERTS}"
        )
    if contract.top_k > MAX_AUX_LOSS_TOP_K:
        raise MoEContractError(f"top_k {contract.top_k} exceeds supported {MAX_AUX_LOSS_TOP_K}")
    if contract.input_dtype != _DTYPE_NAMES[logits.dtype]:
        raise MoEContractError("logits dtype must match contract input_dtype")
    tokens = logits.shape[0]
    if expert_ids is not None:
        if not isinstance(expert_ids, torch.Tensor):
            raise TypeError("expert_ids must be a torch.Tensor")
        if expert_ids.device != logits.device:
            raise ValueError("expert_ids must be on the same device as logits")
        if expert_ids.layout != torch.strided:
            raise ValueError("expert_ids must be a strided tensor")
        if expert_ids.dtype is not torch.int64:
            raise TypeError("expert_ids must be int64")
        if tuple(expert_ids.shape) != (tokens, contract.top_k):
            raise ValueError(
                f"expert_ids must have shape {(tokens, contract.top_k)}, "
                f"got {tuple(expert_ids.shape)}"
            )
    if valid_mask is not None:
        if not isinstance(valid_mask, torch.Tensor):
            raise TypeError("valid_mask must be a torch.Tensor")
        if valid_mask.device != logits.device:
            raise ValueError("valid_mask must be on the same device as logits")
        if valid_mask.layout != torch.strided:
            raise ValueError("valid_mask must be a strided tensor")
        if valid_mask.dtype is not torch.bool:
            raise TypeError("valid_mask must be bool")
        if tuple(valid_mask.shape) != (tokens,):
            raise ValueError(f"valid_mask must have shape {(tokens,)}")
    if logical_ids is not None:
        if not isinstance(logical_ids, torch.Tensor):
            raise TypeError("logical_ids must be a torch.Tensor")
        if logical_ids.device != logits.device:
            raise ValueError("logical_ids must be on the same device as logits")
        if logical_ids.layout != torch.strided:
            raise ValueError("logical_ids must be a strided tensor")
        if logical_ids.dtype is not torch.int64:
            raise TypeError("logical_ids must be int64")
        if tuple(logical_ids.shape) != (tokens,):
            raise ValueError(f"logical_ids must have shape {(tokens,)}")
    if chunk_rows is not None:
        if type(chunk_rows) is not int or chunk_rows <= 0:
            raise ValueError("chunk_rows must be a positive integer or None")


class _RouterAuxLossCPUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        expert_ids: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        logical_ids: torch.Tensor | None,
        contract: MoENumericalContract,
        config: AuxLossConfig,
    ):
        result = router_aux_loss_reference(
            contract,
            logits,
            expert_ids,
            config=config,
            valid_mask=valid_mask,
            logical_ids=logical_ids,
        )
        ctx.save_for_backward(result.probabilities, result.g_coefficients, result.valid_mask)
        ctx.logits_dtype = logits.dtype
        ctx.mark_non_differentiable(
            result.expert_ids,
            result.raw_loss,
            result.counts,
            result.probability_sums,
            result.mean_probabilities,
            result.g_coefficients,
        )
        return (
            result.expert_ids,
            result.loss,
            result.raw_loss,
            result.counts,
            result.probability_sums,
            result.mean_probabilities,
            result.g_coefficients,
        )

    @staticmethod
    def backward(ctx, _grad_ids, grad_loss, *_other_grads):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "router_aux_loss supports first-order gradients only; "
                "create_graph/double backward is not supported"
            )
        probabilities, g_coefficients, valid_mask = ctx.saved_tensors
        if not ctx.needs_input_grad[0] or grad_loss is None:
            return None, None, None, None, None, None
        grad = router_aux_loss_backward_reference(
            probabilities,
            g_coefficients,
            valid_mask,
            grad_loss.detach(),
            output_dtype=ctx.logits_dtype,
        )
        return grad, None, None, None, None, None


def _execution_record(
    *,
    config: AuxLossConfig,
    coefficient: float,
    contract: MoENumericalContract,
    logits: torch.Tensor,
    valid_tokens: int,
    chunk_rows: int | None,
    backend: str,
    kernel_path: str,
    enabled: bool = True,
) -> dict:
    return {
        "contract_id": ROUTER_AUX_LOSS_CONTRACT_ID,
        "profile_version": config.version,
        "enabled": enabled,
        "coefficient_requested": config.coefficient,
        "coefficient_effective_fp32": coefficient,
        "formula": ROUTER_AUX_LOSS_FORMULA,
        "reduction_order": ROUTER_AUX_LOSS_REDUCTION_ORDER,
        "backend": backend,
        "kernel_path": kernel_path,
        "dtype": str(logits.dtype).split(".")[-1],
        "valid_tokens": valid_tokens,
        "denominator": valid_tokens,
        "chunk_rows": chunk_rows,
        "contract_fingerprint": contract.fingerprint,
        "contract_pending": "training_algorithm_aux_loss_enablement",
    }


def _disabled_result(config: AuxLossConfig) -> RouterAuxLossResult:
    record = {
        "contract_id": ROUTER_AUX_LOSS_CONTRACT_ID,
        "profile_version": config.version,
        "enabled": False,
        "coefficient_requested": config.coefficient,
        "coefficient_effective_fp32": config.validate(),
        "formula": ROUTER_AUX_LOSS_FORMULA,
        "reduction_order": ROUTER_AUX_LOSS_REDUCTION_ORDER,
        "backend": "disabled",
        "kernel_path": None,
        "valid_tokens": 0,
        "denominator": 0,
        "kernel_launched": False,
        "contract_pending": "training_algorithm_aux_loss_enablement",
    }
    return RouterAuxLossResult(
        loss=None,
        raw_loss=None,
        expert_ids=None,
        counts=None,
        probability_sums=None,
        mean_probabilities=None,
        g_coefficients=None,
        valid_tokens=0,
        partial_stats=None,
        execution=record,
    )


def _build_result(
    values: tuple,
    *,
    config: AuxLossConfig,
    coefficient: float,
    contract: MoENumericalContract,
    logits: torch.Tensor,
    chunk_rows: int | None,
    backend: str,
    kernel_path: str,
) -> RouterAuxLossResult:
    (
        expert_ids,
        loss,
        raw_loss,
        counts,
        probability_sums,
        mean_probabilities,
        g_coefficients,
        valid_tokens,
    ) = values
    partial = AuxLossPartialStats(
        rank=0,
        valid_tokens=valid_tokens,
        counts=counts.detach().contiguous(),
        probability_sums=probability_sums.detach().float().contiguous(),
    )
    return RouterAuxLossResult(
        loss=loss,
        raw_loss=raw_loss,
        expert_ids=expert_ids,
        counts=counts,
        probability_sums=probability_sums,
        mean_probabilities=mean_probabilities,
        g_coefficients=g_coefficients,
        valid_tokens=valid_tokens,
        partial_stats=partial,
        execution=_execution_record(
            config=config,
            coefficient=coefficient,
            contract=contract,
            logits=logits,
            valid_tokens=valid_tokens,
            chunk_rows=chunk_rows,
            backend=backend,
            kernel_path=kernel_path,
        ),
    )


def router_aux_loss(
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
    *,
    config: AuxLossConfig | None = None,
    contract: MoENumericalContract | None = None,
    valid_mask: torch.Tensor | None = None,
    logical_ids: torch.Tensor | None = None,
    chunk_rows: int | None = None,
) -> RouterAuxLossResult:
    """Qwen3-style Switch load-balancing auxiliary router loss.

    Disabled by default. Enabled calls return ``loss = coef * raw_loss`` plus
    diagnostics and a partial-stats record for the cross-rank interface
    (combine copies device tensors to CPU deterministically).
    The discrete selected IDs have no gradient; logits (and through the router
    projection hidden/weight) receive the auxiliary VJP. Masked/excluded rows
    do not enter the denominator and receive exact zero gradients. ``T=0`` or
    all-masked domains define zero loss/stats/gradients.
    """
    return _router_aux_loss_impl(
        logits,
        expert_ids,
        config=config,
        contract=contract,
        valid_mask=valid_mask,
        logical_ids=logical_ids,
        chunk_rows=chunk_rows,
        cpu_reference=False,
    )


def _router_aux_loss_impl(
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None,
    *,
    config: AuxLossConfig | None,
    contract: MoENumericalContract | None,
    valid_mask: torch.Tensor | None,
    logical_ids: torch.Tensor | None,
    chunk_rows: int | None,
    cpu_reference: bool,
) -> RouterAuxLossResult:
    config, coefficient = validate_aux_loss_config(config)
    if not config.enabled:
        return _disabled_result(config)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type not in ("cpu", "npu"):
        raise NotImplementedError(f"router_aux_loss is not implemented for device {logits.device}")
    if logits.layout != torch.strided or logits.ndim != 2:
        raise ValueError("logits must be a strided 2-D tensor [T, E]")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"logits must be fp16, bf16, or fp32, got {logits.dtype}")
    contract = _contract_from_logits(logits, contract)
    _validate_public_inputs(logits, expert_ids, valid_mask, logical_ids, contract, chunk_rows)
    if cpu_reference or logits.device.type == "cpu":
        output_device = logits.device
        if output_device.type != "cpu":
            # Keep copies on the autograd graph so the CPU VJP reaches device logits.
            logits = logits.cpu()
            expert_ids = expert_ids.cpu() if expert_ids is not None else None
            valid_mask = valid_mask.cpu() if valid_mask is not None else None
            logical_ids = logical_ids.cpu() if logical_ids is not None else None
        if torch.is_grad_enabled() and logits.requires_grad:
            outputs = _RouterAuxLossCPUFn.apply(
                logits, expert_ids, valid_mask, logical_ids, contract, config
            )
        else:
            reference = router_aux_loss_reference(
                contract,
                logits,
                expert_ids,
                config=config,
                valid_mask=valid_mask,
                logical_ids=logical_ids,
            )
            outputs = (
                reference.expert_ids,
                reference.loss,
                reference.raw_loss,
                reference.counts,
                reference.probability_sums,
                reference.mean_probabilities,
                reference.g_coefficients,
            )
        valid_tokens = (
            int(valid_mask.sum().item()) if valid_mask is not None else int(logits.shape[0])
        )
        if output_device.type != "cpu":
            outputs = tuple(value.to(output_device) for value in outputs)
        return _build_result(
            (*outputs, valid_tokens),
            config=config,
            coefficient=coefficient,
            contract=contract,
            logits=logits,
            chunk_rows=chunk_rows,
            backend="pytorch_cpu_fixed_tree",
            kernel_path="rl_engine.reference.moe_numerical.router_aux_loss",
        )
    from rl_engine.backends.ascend.moe.router_aux_loss import router_aux_loss_ascend

    values = router_aux_loss_ascend(
        logits,
        expert_ids,
        contract,
        config,
        valid_mask,
        logical_ids,
        chunk_rows,
    )
    return _build_result(
        values,
        config=config,
        coefficient=coefficient,
        contract=contract,
        logits=logits,
        chunk_rows=chunk_rows,
        backend="ascend_router_aux_loss_fixed_tree",
        kernel_path="rl_engine._C_npu.router_aux_loss_forward+backward",
    )


__all__ = [
    "AuxLossConfig",
    "AuxLossGlobalStats",
    "AuxLossPartialStats",
    "ROUTER_AUX_LOSS_CONTRACT_ID",
    "ROUTER_AUX_LOSS_REDUCTION_ORDER",
    "RouterAuxLossReducer",
    "RouterAuxLossResult",
    "SingleDeviceRouterAuxLossReducer",
    "combine_router_aux_loss_partials",
    "router_aux_loss",
]
