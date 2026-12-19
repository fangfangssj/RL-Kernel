# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU MoE router auxiliary loss.

Calls the deterministic fixed-tree forward/reduce/VJP kernels in
``csrc/ascend/router_aux_loss_ascend.asc``. The public entry point is
``rl_engine.ops.moe.router_aux_loss.router_aux_loss``; this module owns the
Ascend autograd function and kernel-path provenance.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.moe_numerical import MoEContractError
from rl_engine.contracts.operators.router_aux_loss import AuxLossConfig
from rl_engine.ops.autograd.backward_runtime import record_backward

_C_npu: Any = None
_NPU_EXT_AVAILABLE = False
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = _C_npu is not None
except ImportError:  # pragma: no cover - Ascend extension not built
    pass


def _require_npu_symbols(*names: str) -> None:
    if not _NPU_EXT_AVAILABLE or _C_npu is None:
        raise RuntimeError(
            "Ascend router auxiliary loss kernels are not compiled into rl_engine._C_npu. "
            "Rebuild on an Ascend host with CANN and torch_npu: "
            "KERNEL_ALIGN_FORCE_ASCEND=1 python3 setup.py build_ext --inplace"
        )
    missing = [name for name in names if not hasattr(_C_npu, name)]
    if missing:
        raise RuntimeError(
            f"missing {', '.join(missing)} in rl_engine._C_npu; rebuild the extension"
        )


def _prepare_order(
    valid_mask: Tensor | None,
    logical_ids: Tensor | None,
    tokens: int,
    device: torch.device,
) -> Tensor | None:
    if valid_mask is None and logical_ids is None:
        return None
    if valid_mask is None:
        rows = torch.arange(tokens, device=device, dtype=torch.int64)
    else:
        rows = torch.nonzero(valid_mask, as_tuple=False).flatten().to(torch.int64)
    if logical_ids is not None:
        if rows.numel() == 0:
            return rows.contiguous()
        keys = logical_ids.index_select(0, rows)
        order = torch.argsort(keys, stable=True)
        sorted_keys = keys.index_select(0, order)
        if bool((sorted_keys[1:] == sorted_keys[:-1]).any().item()):
            raise MoEContractError("logical_ids must be unique among valid rows")
        rows = rows.index_select(0, order)
    return rows.contiguous()


class _RouterAuxLossAscendFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: Tensor,
        expert_ids: Tensor | None,
        valid_mask: Tensor | None,
        order: Tensor | None,
        coefficient: float,
        top_k: int,
        chunk_rows: int,
    ):
        outputs = _C_npu.router_aux_loss_forward(
            logits,
            coefficient,
            top_k,
            expert_ids=expert_ids,
            valid_mask=valid_mask,
            order=order,
            chunk_rows=chunk_rows,
        )
        ids_out, loss, raw_loss, counts, prob_sums, mean_probs, g, probs = outputs
        # logits is retained only to give the VJP binding its output shape,
        # dtype and device; the backward kernel reads probabilities and g.
        if valid_mask is not None:
            ctx.save_for_backward(logits, probs, g, valid_mask)
            ctx.has_mask = True
        else:
            ctx.save_for_backward(logits, probs, g)
            ctx.has_mask = False
        ctx.chunk_rows = int(chunk_rows)
        ctx.mark_non_differentiable(ids_out, raw_loss, counts, prob_sums, mean_probs, g)
        return ids_out, loss, raw_loss, counts, prob_sums, mean_probs, g

    @staticmethod
    def backward(ctx, _grad_ids, grad_loss, *_other_grads):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "router_aux_loss supports first-order gradients only; "
                "create_graph/double backward is not supported"
            )
        if not ctx.needs_input_grad[0] or grad_loss is None:
            return None, None, None, None, None, None, None
        saved = ctx.saved_tensors
        logits, probs, g = saved[0], saved[1], saved[2]
        mask = saved[3] if ctx.has_mask else None
        grad_logits = _C_npu.router_aux_loss_backward(
            logits, probs, g, grad_loss, valid_mask=mask, chunk_rows=ctx.chunk_rows
        )
        record_backward(
            "router_aux_loss",
            kernel_id="rl_engine._C_npu.router_aux_loss_backward",
            impl="ascend_router_aux_loss_fixed_tree",
            family="ascend",
        )
        return grad_logits, None, None, None, None, None, None


def router_aux_loss_ascend(
    logits: Tensor,
    expert_ids: Tensor | None,
    contract,
    config: AuxLossConfig,
    valid_mask: Tensor | None,
    logical_ids: Tensor | None,
    chunk_rows: int | None,
) -> tuple:
    """Ascend forward + autograd wrapper; returns values for result building."""
    if not isinstance(logits, Tensor) or logits.device.type != "npu":
        raise RuntimeError("Ascend router auxiliary loss requires NPU logits")
    if not isinstance(config, AuxLossConfig):
        raise MoEContractError("config must be an AuxLossConfig")
    coefficient = config.validate()
    _require_npu_symbols("router_aux_loss_forward", "router_aux_loss_backward")
    logits_c = logits.contiguous()
    ids_c = expert_ids.contiguous() if expert_ids is not None else None
    mask_c = valid_mask.contiguous() if valid_mask is not None else None
    logical_c = logical_ids.contiguous() if logical_ids is not None else None
    tokens = int(logits_c.shape[0])
    order_c = _prepare_order(mask_c, logical_c, tokens, logits_c.device)
    valid_tokens = int(order_c.shape[0]) if order_c is not None else tokens
    chunk = int(chunk_rows) if chunk_rows is not None else 0
    top_k = int(contract.top_k)
    if torch.is_grad_enabled() and logits_c.requires_grad:
        outputs = _RouterAuxLossAscendFunction.apply(
            logits_c, ids_c, mask_c, order_c, coefficient, top_k, chunk
        )
    else:
        outputs = _C_npu.router_aux_loss_forward(
            logits_c,
            coefficient,
            top_k,
            expert_ids=ids_c,
            valid_mask=mask_c,
            order=order_c,
            chunk_rows=chunk,
        )
        outputs = tuple(outputs[:7])
    return (*outputs, valid_tokens)


class RouterAuxLossAscendOp:
    """Small registry-style wrapper for tests/integration."""

    op_class = "reduction"

    def __init__(self) -> None:
        _require_npu_symbols("router_aux_loss_forward", "router_aux_loss_backward")

    def __call__(
        self,
        logits: Tensor,
        expert_ids: Tensor | None = None,
        *,
        contract=None,
        config: AuxLossConfig | None = None,
        valid_mask: Tensor | None = None,
        logical_ids: Tensor | None = None,
        chunk_rows: int | None = None,
    ):
        from rl_engine.ops.moe.router_aux_loss import router_aux_loss

        return router_aux_loss(
            logits,
            expert_ids,
            config=config,
            contract=contract,
            valid_mask=valid_mask,
            logical_ids=logical_ids,
            chunk_rows=chunk_rows,
        )

    def forward(self, logits, expert_ids=None, **kwargs):
        result = self(logits, expert_ids, **kwargs)
        if result.loss is None:
            raise ValueError("router auxiliary loss is disabled; pass an enabled AuxLossConfig")
        return result.loss

    def forward_fp32(self, logits, expert_ids=None, **kwargs):
        return self.forward(logits, expert_ids, **kwargs)


__all__ = ["RouterAuxLossAscendOp", "router_aux_loss_ascend"]
