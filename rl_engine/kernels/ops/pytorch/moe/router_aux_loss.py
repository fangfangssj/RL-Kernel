# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU/PyTorch router auxiliary loss wrapper for registry dispatch."""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.router_aux_loss import AuxLossConfig
from rl_engine.ops.moe.router_aux_loss import RouterAuxLossResult, _router_aux_loss_impl


class NativeRouterAuxLossOp:
    op_class = "reduction"

    def __call__(
        self,
        logits: torch.Tensor,
        expert_ids: torch.Tensor | None = None,
        *,
        contract=None,
        config: AuxLossConfig | None = None,
        valid_mask: torch.Tensor | None = None,
        logical_ids: torch.Tensor | None = None,
        chunk_rows: int | None = None,
    ) -> RouterAuxLossResult:
        return _router_aux_loss_impl(
            logits,
            expert_ids,
            cpu_reference=True,
            config=config,
            contract=contract,
            valid_mask=valid_mask,
            logical_ids=logical_ids,
            chunk_rows=chunk_rows,
        )

    def forward(
        self,
        logits: torch.Tensor,
        expert_ids: torch.Tensor | None = None,
        *,
        contract=None,
        config: AuxLossConfig | None = None,
        valid_mask: torch.Tensor | None = None,
        logical_ids: torch.Tensor | None = None,
        chunk_rows: int | None = None,
    ) -> torch.Tensor:
        result = self(
            logits,
            expert_ids,
            contract=contract,
            config=config,
            valid_mask=valid_mask,
            logical_ids=logical_ids,
            chunk_rows=chunk_rows,
        )
        if result.loss is None:
            raise ValueError("router auxiliary loss is disabled; pass an enabled AuxLossConfig")
        return result.loss

    def forward_fp32(self, *args, **kwargs) -> torch.Tensor:
        return self.forward(*args, **kwargs)


__all__ = ["NativeRouterAuxLossOp"]
