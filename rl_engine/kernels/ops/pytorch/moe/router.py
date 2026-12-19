# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent CPU fixed-tree router reference for registry/operator-spec dispatch."""

from __future__ import annotations

import torch

from rl_engine.ops.moe.router import RouterResult, qwen3_router_contract
from rl_engine.reference.moe_numerical.router import router_fixed_tree_reference


class NativeRouterOp:
    """CPU reference router; returns ``RouterResult`` for ``__call__``.

    ``forward``/``forward_fp32`` return ``(expert_ids, weights)`` for the
    shared operator-spec harness, matching the Ascend candidate surface. The
    computation always runs on CPU through the fixed-order model reference,
    even when the caller supplies NPU tensors, so the gold path never
    dispatches to the Ascend router implementation.
    """

    op_class = "reduction"

    def _reference(self, hidden: torch.Tensor, weight: torch.Tensor, contract=None):
        if contract is None:
            if not isinstance(hidden, torch.Tensor) or not isinstance(weight, torch.Tensor):
                raise TypeError("hidden and weight must be torch.Tensors")
            if hidden.ndim != 2 or weight.ndim != 2:
                raise ValueError("hidden [T, H] and weight [E, H] must be 2-D")
            contract = qwen3_router_contract(
                hidden_size=int(hidden.shape[1]),
                num_experts=int(weight.shape[0]),
                input_dtype="float32",
            )
        return router_fixed_tree_reference(contract, hidden.detach().cpu(), weight.detach().cpu())

    def __call__(self, hidden: torch.Tensor, weight: torch.Tensor, contract=None):
        device = hidden.device if isinstance(hidden, torch.Tensor) else torch.device("cpu")
        reference = self._reference(hidden, weight, contract)
        return RouterResult(
            logits=reference.logits.to(device),
            expert_ids=reference.expert_ids.to(device),
            weights=reference.weights.to(device),
        )

    def forward(self, hidden: torch.Tensor, weight: torch.Tensor, contract=None):
        result = self(hidden, weight, contract)
        return result.expert_ids, result.weights

    def forward_fp32(self, hidden: torch.Tensor, weight: torch.Tensor, contract=None):
        return self.forward(hidden, weight, contract)
