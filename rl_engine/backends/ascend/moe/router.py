# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU MoE router: deterministic projection + stable top-k.

Public boundaries:
- ``router_logits_ascend(hidden, weight, contract=None)`` -> FP32 ``[T, E]`` via
  fixed-shape BF16 matmul or rowwise FP32 GEMM, differentiable wrt hidden/weight.
- ``router_topk_ascend(logits, contract)`` -> ``(expert_ids int64 [T, K],
  weights FP32 [T, K])`` via the fused Ascend C fixed-tree/stable-top-k
  kernel; weights are differentiable wrt logits at fixed ids, ids have no
  gradient.
- ``router_forward_ascend(hidden, weight, contract)`` -> ``(logits, ids,
  weights)``. The full path preserves autograd for logits, gate weights,
  hidden and weight; ids are non-differentiable.

The routing arithmetic is the ``moe.softmax_fixed_tree.v1`` profile: selection
by descending input logits before softmax rounding with ties to the smaller
expert ID; FP32 softmax with an adjacent-pair FP32 sum over experts in
ascending expert-ID order; optional adjacent-pair selected-weight
normalization; then multiplication by the positive FP32 ``routing_scale``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.moe_numerical.routing import RoutingResult

_C_npu: Any = None
_NPU_EXT_AVAILABLE = False
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = _C_npu is not None
except ImportError:  # pragma: no cover - Ascend extension not built
    pass

_SUPPORTED_LOGITS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_PROJECTION_DTYPES = (torch.bfloat16, torch.float32)
_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_NAME_DTYPES = {value: key for key, value in _DTYPE_NAMES.items()}
_MAX_EXPERTS = 4096
_MAX_TOP_K = 128


def _require_npu_symbols(*names: str) -> None:
    if not _NPU_EXT_AVAILABLE or _C_npu is None:
        raise RuntimeError(
            "Ascend router kernels are not compiled into rl_engine._C_npu. "
            "Rebuild on an Ascend host with CANN and torch_npu: "
            "KERNEL_ALIGN_FORCE_ASCEND=1 python3 setup.py build_ext --inplace"
        )
    missing = [name for name in names if not hasattr(_C_npu, name)]
    if missing:
        raise RuntimeError(
            f"missing {', '.join(missing)} in rl_engine._C_npu; rebuild the extension"
        )


def _require_det_gemm_rowwise() -> None:
    if not hasattr(_C_npu, "det_gemm_rowwise_ascend_fwd_fp32"):
        raise RuntimeError(
            "FP32 rowwise deterministic GEMM requires the compiled Ascend extension "
            "(KERNEL_ALIGN_FORCE_ASCEND=1)"
        )


def _rowwise_fp32(a: Tensor, b: Tensor) -> Tensor:
    """Deterministic rowwise FP32-accumulation GEMM kernel."""
    return _C_npu.det_gemm_rowwise_ascend_fwd_fp32(a.float().contiguous(), b.float().contiguous())


_PROJECTION_ROWS = 128


def _project_logits(hidden: Tensor, weight: Tensor) -> Tensor:
    """Keep the GEMM shape and layout fixed even for a single token or a short tail."""
    rows = hidden.shape[0]
    if (
        hidden.dtype != torch.bfloat16
        or weight.shape != (256, 2048)
        or not rows
        or not hasattr(torch.ops.aten.mm, "dtype")
        or not torch.ops.aten.mm.dtype.has_kernel_for_dispatch_key(torch._C.DispatchKey.PrivateUse1)
    ):
        return _rowwise_fp32(hidden, weight.t())

    # Request FP32 directly: widening a rounded BF16 result can change top-k IDs.
    hidden = hidden.contiguous()
    rhs = weight.contiguous().t()

    def project(tile: Tensor) -> Tensor:
        count = tile.shape[0]
        if count < _PROJECTION_ROWS:
            tile = torch.nn.functional.pad(tile, (0, 0, 0, _PROJECTION_ROWS - count))
        logits = torch.mm(tile, rhs, out_dtype=torch.float32)
        return logits if count == _PROJECTION_ROWS else logits[:count]

    if rows <= _PROJECTION_ROWS:
        return project(hidden)
    return torch.cat([project(tile) for tile in hidden.split(_PROJECTION_ROWS)])


def validate_router_logits(logits: Tensor, contract: MoENumericalContract) -> None:
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type != "npu":
        raise RuntimeError("Ascend router requires NPU logits")
    if logits.layout != torch.strided or logits.ndim != 2:
        raise ValueError("logits must be a strided 2-D tensor [T, E]")
    if logits.shape[1] != contract.num_experts:
        raise ValueError(f"logits must have {contract.num_experts} experts, got {logits.shape[1]}")
    expected = _NAME_DTYPES.get(contract.input_dtype)
    if expected is None:
        raise MoEContractError(f"unsupported input_dtype {contract.input_dtype!r}")
    if logits.dtype != expected:
        raise TypeError(f"logits dtype must be {expected}, got {logits.dtype}")
    if contract.top_k > _MAX_TOP_K:
        raise ValueError(f"top_k must be <= {_MAX_TOP_K}, got {contract.top_k}")
    if contract.num_experts > _MAX_EXPERTS:
        raise ValueError(f"num_experts must be <= {_MAX_EXPERTS}, got {contract.num_experts}")


def validate_projection_inputs(
    hidden: Tensor,
    weight: Tensor,
    contract: MoENumericalContract,
) -> None:
    if not isinstance(contract, MoENumericalContract):
        raise MoEContractError("contract must be a MoENumericalContract")
    if not isinstance(hidden, Tensor) or not isinstance(weight, Tensor):
        raise TypeError("hidden and weight must be torch.Tensors")
    if hidden.device.type != "npu" or weight.device.type != "npu":
        raise RuntimeError("Ascend router requires NPU tensors")
    if hidden.device != weight.device:
        raise RuntimeError("hidden and weight must be on the same NPU device")
    from rl_engine.ops.moe.router import validate_projection_inputs as _validate_common

    _validate_common(hidden, weight, contract)
    if contract.top_k > _MAX_TOP_K:
        raise ValueError(f"top_k must be <= {_MAX_TOP_K}, got {contract.top_k}")
    if contract.num_experts > _MAX_EXPERTS:
        raise ValueError(f"num_experts must be <= {_MAX_EXPERTS}, got {contract.num_experts}")


def _adjacent_pair_tree_sum(values: Tensor) -> Tensor:
    """Differentiable adjacent-pair sum along the last dimension (odd carry)."""
    n = int(values.shape[-1])
    while n > 1:
        half = n // 2
        paired = values[..., 0 : 2 * half : 2] + values[..., 1 : 2 * half : 2]
        if n & 1:
            values = torch.cat((paired, values[..., -1:]), dim=-1)
        else:
            values = paired
        n = half + (n & 1)
    return values[..., 0]


def _differentiable_gate_weight_vjp(
    logits: Tensor,
    ids: Tensor,
    grad_weights: Tensor,
    normalize: bool,
    routing_scale: float,
) -> Tensor:
    """Higher-order gate-weight VJP using differentiable PyTorch tree arithmetic."""
    if logits.shape[0] == 0:
        return logits * 0
    x = logits.float()
    exponentials = torch.exp(x - x.amax(dim=-1, keepdim=True))
    total = _adjacent_pair_tree_sum(exponentials)
    probs = exponentials / total.unsqueeze(-1)
    selected = torch.gather(probs, 1, ids)
    if normalize:
        renorm = _adjacent_pair_tree_sum(selected)
        weights = selected / renorm.unsqueeze(-1) * routing_scale
    else:
        weights = selected * routing_scale
    g = grad_weights.float()
    gsum = _adjacent_pair_tree_sum(g * weights)
    if normalize:
        selected_dx = weights * g - (weights / routing_scale) * gsum.unsqueeze(-1)
        dx = torch.zeros_like(probs).scatter(1, ids, selected_dx)
    else:
        dx = probs * (-gsum).unsqueeze(-1)
        dx = dx.scatter_add(1, ids, selected * (routing_scale * g))
    return dx.to(logits.dtype)


class _RouterTopkAscendFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, top_k: int, normalize: bool, routing_scale: float):
        ids, weights = _C_npu.router_topk_forward(
            logits.contiguous(), top_k, normalize, routing_scale
        )
        ctx.save_for_backward(logits, ids, weights)
        ctx.top_k = int(top_k)
        ctx.normalize = bool(normalize)
        ctx.routing_scale = float(routing_scale)
        ctx.mark_non_differentiable(ids)
        return ids, weights

    @staticmethod
    def backward(ctx, grad_ids: Tensor | None, grad_weights: Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        logits, ids, weights = ctx.saved_tensors
        if torch.is_grad_enabled():
            upstream = torch.zeros_like(weights) if grad_weights is None else grad_weights
            grad_logits = _differentiable_gate_weight_vjp(
                logits, ids, upstream, ctx.normalize, ctx.routing_scale
            )
            record_backward(
                "router",
                kernel_id="torch.autograd.router_topk_backward",
                impl="ascend_router_topk_fixed_tree_higher_order",
                family="ascend",
            )
            return grad_logits, None, None, None
        if grad_weights is None:
            grad_weights = torch.zeros_like(weights)
        grad_logits = _C_npu.router_topk_backward(
            logits.contiguous(),
            ids,
            weights,
            grad_weights.contiguous(),
            ctx.top_k,
            ctx.normalize,
            ctx.routing_scale,
        )
        record_backward(
            "router",
            kernel_id="rl_engine._C_npu.router_topk_backward",
            impl="ascend_router_topk_fixed_tree",
            family="ascend",
        )
        return grad_logits, None, None, None


class _RouterLogitsAscendFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor):
        logits = _project_logits(hidden, weight)
        ctx.save_for_backward(hidden, weight)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: Tensor):
        hidden, weight = ctx.saved_tensors
        if grad_logits is None:
            return None, None
        if hidden.shape[0] == 0:
            # The weight VJP would launch a GEMM with a zero reduction dimension.
            if torch.is_grad_enabled():
                zero = hidden.sum() + grad_logits.sum() + weight[:0].sum()
                return (
                    hidden * 0 + zero.to(hidden.dtype) if ctx.needs_input_grad[0] else None,
                    (
                        torch.zeros_like(weight) + zero.to(weight.dtype)
                        if ctx.needs_input_grad[1]
                        else None
                    ),
                )
            return (
                torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
            )
        if torch.is_grad_enabled():
            grad = grad_logits.float()
            d_hidden = (grad @ weight.float()).to(hidden.dtype) if ctx.needs_input_grad[0] else None
            d_weight = (
                (grad.t() @ hidden.float()).to(weight.dtype) if ctx.needs_input_grad[1] else None
            )
            record_backward(
                "router",
                kernel_id="torch.autograd.router_logits_backward",
                impl="ascend_router_logits_higher_order",
                family="ascend",
            )
            return d_hidden, d_weight
        grad = grad_logits.contiguous().float()
        d_hidden = d_weight = None
        if ctx.needs_input_grad[0]:
            d_hidden = _rowwise_fp32(grad, weight.float()).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            d_weight = _rowwise_fp32(grad.t().contiguous(), hidden.float()).to(weight.dtype)
        record_backward(
            "router",
            kernel_id="rl_engine._C_npu.det_gemm_rowwise_ascend_fwd_fp32",
            impl="ascend_router_logits_backward",
            family="ascend",
        )
        return d_hidden, d_weight


def router_logits_ascend(
    hidden: Tensor,
    weight: Tensor,
    contract: MoENumericalContract | None = None,
) -> Tensor:
    """FP32 router logits ``[T, E]`` with batch-invariant projection."""
    if contract is None:
        if not isinstance(hidden, Tensor) or not isinstance(weight, Tensor):
            raise TypeError("hidden and weight must be torch.Tensors")
        if hidden.ndim != 2 or weight.ndim != 2:
            raise ValueError("hidden [T, H] and weight [E, H] must be 2-D")
        from rl_engine.ops.moe.router import qwen3_router_contract

        contract = qwen3_router_contract(
            hidden_size=int(hidden.shape[1]),
            num_experts=int(weight.shape[0]),
            input_dtype="float32",
        )
    validate_projection_inputs(hidden, weight, contract)
    _require_det_gemm_rowwise()
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _RouterLogitsAscendFunction.apply(hidden, weight)
    return _project_logits(hidden, weight)


def router_topk_ascend(
    logits: Tensor,
    contract: MoENumericalContract,
) -> RoutingResult:
    """Stable top-k + fixed-tree softmax weights on NPU."""
    validate_router_logits(logits, contract)
    _require_npu_symbols("router_topk_forward", "router_topk_backward")
    top_k = contract.top_k
    normalize = contract.normalize_selected_weights
    scale = contract.routing_scale
    if torch.is_grad_enabled() and logits.requires_grad:
        ids, weights = _RouterTopkAscendFunction.apply(logits, top_k, normalize, scale)
    else:
        ids, weights = _C_npu.router_topk_forward(logits.contiguous(), top_k, normalize, scale)
    return RoutingResult(ids, weights)


class RouterAscendOp:
    """Registry/operator-spec surface for the Ascend router.

    ``forward`` returns ``(expert_ids, weights)``; use the public
    ``rl_engine.ops.moe.router.router_forward`` for the ``logits`` output or
    ``forward_with_logits`` here.
    """

    op_class = "reduction"

    def __init__(self) -> None:
        _require_det_gemm_rowwise()
        _require_npu_symbols("router_topk_forward", "router_topk_backward")

    def _resolve_contract(
        self, hidden: Tensor, weight: Tensor, contract: MoENumericalContract | None
    ) -> MoENumericalContract:
        if contract is not None:
            return contract
        if not isinstance(hidden, Tensor) or not isinstance(weight, Tensor):
            raise TypeError("hidden and weight must be torch.Tensors")
        if hidden.ndim != 2 or weight.ndim != 2:
            raise ValueError("hidden [T, H] and weight [E, H] must be 2-D")
        from rl_engine.ops.moe.router import qwen3_router_contract

        return qwen3_router_contract(
            hidden_size=int(hidden.shape[1]),
            num_experts=int(weight.shape[0]),
            input_dtype="float32",
        )

    def forward(
        self,
        hidden: Tensor,
        weight: Tensor,
        contract: MoENumericalContract | None = None,
    ) -> tuple[Tensor, Tensor]:
        resolved = self._resolve_contract(hidden, weight, contract)
        _, ids, weights = router_forward_ascend(hidden, weight, resolved)
        return ids, weights

    def forward_with_logits(
        self,
        hidden: Tensor,
        weight: Tensor,
        contract: MoENumericalContract | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        resolved = self._resolve_contract(hidden, weight, contract)
        return router_forward_ascend(hidden, weight, resolved)

    def __call__(
        self,
        hidden: Tensor,
        weight: Tensor,
        contract: MoENumericalContract | None = None,
    ) -> tuple[Tensor, Tensor]:
        return self.forward(hidden, weight, contract)

    def route(self, logits: Tensor, contract: MoENumericalContract) -> RoutingResult:
        return router_topk_ascend(logits, contract)

    def logits(
        self,
        hidden: Tensor,
        weight: Tensor,
        contract: MoENumericalContract | None = None,
    ) -> Tensor:
        resolved = self._resolve_contract(hidden, weight, contract)
        return router_logits_ascend(hidden, weight, resolved)


def router_forward_ascend(
    hidden: Tensor,
    weight: Tensor,
    contract: MoENumericalContract,
) -> tuple[Tensor, Tensor, Tensor]:
    """Full router forward: ``(logits fp32, expert_ids int64, weights fp32)``."""
    validate_projection_inputs(hidden, weight, contract)
    _require_det_gemm_rowwise()
    _require_npu_symbols("router_topk_forward", "router_topk_backward")
    top_k = contract.top_k
    normalize = contract.normalize_selected_weights
    scale = contract.routing_scale
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        logits = _RouterLogitsAscendFunction.apply(hidden, weight)
        ids, weights = _RouterTopkAscendFunction.apply(logits, top_k, normalize, scale)
    else:
        hidden_c = hidden.contiguous()
        weight_c = weight.contiguous()
        logits = _project_logits(hidden_c, weight_c)
        ids, weights = _C_npu.router_topk_forward(logits, top_k, normalize, scale)
    return logits, ids, weights
