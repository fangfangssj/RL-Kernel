# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Router auxiliary load-balancing loss contract.

The Qwen3.6-35B-A3B configuration sets ``router_aux_loss_coef=0.001`` and
``output_router_logits=False``. The auxiliary loss requires explicit opt-in.

Profile ``moe.aux_loss.qwen3_switch_softmax.v1``:

- Full FP32 softmax over all E experts per valid token using the
  ``moe.softmax_fixed_tree.v1`` max-shift / adjacent-pair tree arithmetic.
- ``count_e`` = number of top-k slot selections of expert ``e`` over the N
  valid tokens (``sum_e count_e = N * k``); frequency ``f_e = count_e / N``.
- ``prob_sum_e`` = sum over valid tokens (canonical logical-token-id
  ascending order, or row order without logical ids) of ``p_{t,e}``;
  probability mean ``p_e = prob_sum_e / N``. The kernel and fixed-order
  reference accumulate tokens sequentially in that canonical order; the
  cross-rank combine reduces per-rank partial sums with the adjacent-pair
  tree in ascending rank order (single-rank combine matches the kernel
  bitwise; multi-rank combine is not claimed bitwise equal to one
  sequential pass).
- ``raw_loss = E * tree_sum_expert_ascending(f_e * p_e)`` and
  ``loss = coefficient * raw_loss``.
- VJP for logits: ``g_e = (coefficient * E) * f_e / N``,
  ``C_t = tree_sum_expert_ascending(g_e * p_{t,e})``,
  ``dlogits_{t,e} = upstream * (p_{t,e} * (g_e - C_t))`` for valid tokens,
  exact zero for excluded rows. Selected expert IDs are discrete.
- Excluded/padded rows never enter N, counts, probabilities or gradients.
- N == 0 (T == 0 or all-masked) defines exact zero loss/stats/gradients rather
  than the reference's 0/0 NaN, and is excluded from acceptance samples.
- Deterministic cross-rank combine of partial stats uses ascending rank order
  with the fixed adjacent-pair tree for probability sums; single-card
  implementation only, real multi-rank transport is outside this interface. A disabled
  config combines to zero loss and zero g coefficients (statistics and
  raw_loss are still reported).
- Resource limits: ``E <= 4096`` and ``K <= 128`` (mirrored between the
  public Python predicate and the Ascend binding). Gradients are first-order
  only (``create_graph=True`` / double backward is rejected with
  ``RuntimeError``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError

ROUTER_AUX_LOSS_CONTRACT_ID = "moe.aux_loss.qwen3_switch_softmax.v1"
# Mirrors MAX_EXPERTS / MAX_TOP_K in csrc/ascend/router_aux_loss_ascend.asc.
MAX_AUX_LOSS_EXPERTS = 4096
MAX_AUX_LOSS_TOP_K = 128
QWEN3_ROUTER_AUX_LOSS_COEF = 0.001
ROUTER_AUX_LOSS_FORMULA = "coef * E * tree_sum_expert_ascending((count_e / N) * (prob_sum_e / N))"
ROUTER_AUX_LOSS_DENOMINATOR = "N = valid tokens in the complete loss domain"
ROUTER_AUX_LOSS_REDUCTION_ORDER = "logical_token_id_ascending.then_expert_id_ascending.v1"
ROUTER_AUX_LOSS_EMPTY_POLICY = "zero_loss_zero_stats_zero_grads"
ROUTER_AUX_LOSS_TRACEABILITY = (
    "transformers==5.14.1 models/qwen3_5_moe/modeling_qwen3_5_moe.py:"
    "load_balancing_loss_func; pinned Qwen3MoeSpec router_aux_loss_coef=0.001, "
    "output_router_logits=False"
)


@dataclass(frozen=True)
class AuxLossConfig:
    """Optional auxiliary-loss switch and coefficient.

    Disabled is the default because the pinned model sets
    ``output_router_logits=False``. Enabling requires an explicit finite nonnegative
    coefficient representable as FP32; the requested and effective FP32
    values are both recorded by :meth:`record`.
    """

    enabled: bool = False
    coefficient: float | None = None
    version: str = ROUTER_AUX_LOSS_CONTRACT_ID

    def validate(self) -> float:
        if type(self.enabled) is not bool:
            raise TypeError("auxiliary loss enabled must be boolean")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("auxiliary loss version must be a non-empty string")
        if self.enabled and self.coefficient is None:
            raise ValueError("enabled auxiliary loss requires an explicit coefficient")
        if self.coefficient is None:
            return 0.0
        if isinstance(self.coefficient, bool) or not isinstance(self.coefficient, (int, float)):
            raise TypeError("auxiliary loss coefficient must be a real number")
        coefficient = float(self.coefficient)
        maximum = float(torch.finfo(torch.float32).max)
        if not math.isfinite(coefficient) or coefficient < 0.0 or coefficient > maximum:
            raise ValueError("auxiliary loss coefficient must be finite nonnegative FP32")
        effective = float(torch.tensor(coefficient, dtype=torch.float32).item())
        if coefficient > 0.0 and effective == 0.0:
            raise ValueError("positive auxiliary loss coefficient underflows FP32")
        if effective == 0.0:
            effective = 0.0
        return effective

    def record(self) -> dict:
        effective = self.validate()
        return {
            "enabled": self.enabled,
            "coefficient_requested": self.coefficient,
            "coefficient_effective_fp32": effective,
            "version": self.version,
            "contract_id": ROUTER_AUX_LOSS_CONTRACT_ID,
        }


def validate_aux_loss_config(config: AuxLossConfig | None) -> tuple[AuxLossConfig, float]:
    if config is None:
        config = AuxLossConfig()
    if not isinstance(config, AuxLossConfig):
        raise MoEContractError("config must be an AuxLossConfig")
    return config, config.validate()


def qwen3_router_aux_loss_config(
    *, enabled: bool = False, coefficient: float | None = QWEN3_ROUTER_AUX_LOSS_COEF
) -> AuxLossConfig:
    """Pinned Qwen3.6 auxiliary-loss configuration; disabled by default."""
    return AuxLossConfig(
        enabled=enabled, coefficient=coefficient, version=ROUTER_AUX_LOSS_CONTRACT_ID
    )


__all__ = [
    "AuxLossConfig",
    "MAX_AUX_LOSS_EXPERTS",
    "MAX_AUX_LOSS_TOP_K",
    "QWEN3_ROUTER_AUX_LOSS_COEF",
    "ROUTER_AUX_LOSS_CONTRACT_ID",
    "ROUTER_AUX_LOSS_DENOMINATOR",
    "ROUTER_AUX_LOSS_EMPTY_POLICY",
    "ROUTER_AUX_LOSS_FORMULA",
    "ROUTER_AUX_LOSS_REDUCTION_ORDER",
    "ROUTER_AUX_LOSS_TRACEABILITY",
    "qwen3_router_aux_loss_config",
    "validate_aux_loss_config",
]
