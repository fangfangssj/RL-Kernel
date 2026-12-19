# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent reference checks for the MoE router."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.reference.moe_numerical.router import (
    route_gradient_accuracy_reference,
    router_accuracy_reference,
    router_fixed_tree_reference,
    router_gradient_accuracy_reference,
)
from rl_engine.reference.moe_numerical.routing import route_fixed_tree

_FP32 = resolve_tolerance(
    load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
)
_GRAD_FP32 = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="reduction", dtype="float32"
)


def _contract(**kwargs) -> MoENumericalContract:
    kwargs.setdefault("input_dtype", "float32")
    return MoENumericalContract(num_experts=9, top_k=3, hidden_size=6, **kwargs)


def test_fixed_tree_router_matches_independent_fp64_oracle():
    contract = _contract()
    hidden = torch.tensor(
        [[1.0, -1.0, 0.5, 0.0, 2.0, -0.5], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    weight = torch.randn(9, 6, generator=torch.Generator().manual_seed(3))
    fixed = router_fixed_tree_reference(contract, hidden, weight)
    accuracy = router_accuracy_reference(contract, hidden, weight)
    assert torch.equal(fixed.expert_ids, accuracy.expert_ids)
    torch.testing.assert_close(
        fixed.weights.double(), accuracy.weights, atol=_FP32.atol, rtol=_FP32.rtol
    )
    torch.testing.assert_close(fixed.logits.double(), accuracy.logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_route_gradient_reference_matches_autograd(normalize, scale):
    contract = _contract(normalize_selected_weights=normalize, routing_scale=scale)
    generator = torch.Generator().manual_seed(7)
    logits_base = torch.randn(4, 9, generator=generator) + torch.arange(9).unsqueeze(0) * 0.5
    logits = logits_base.clone().requires_grad_(True)
    routed = route_fixed_tree(contract, logits)
    upstream = torch.randn(4, 3, generator=generator)
    grad = torch.autograd.grad(routed.weights, logits, upstream)[0]
    reference = route_gradient_accuracy_reference(
        contract, logits_base, routed.expert_ids, upstream
    )
    torch.testing.assert_close(grad.double(), reference, atol=_GRAD_FP32.atol, rtol=_GRAD_FP32.rtol)


def test_full_router_gradient_reference_matches_autograd():
    contract = _contract()
    generator = torch.Generator().manual_seed(11)
    hidden_base = torch.randn(4, 6, generator=generator)
    weight_base = torch.randn(9, 6, generator=generator)
    hidden = hidden_base.clone().requires_grad_(True)
    weight = weight_base.clone().requires_grad_(True)
    reference_fixed = router_fixed_tree_reference(contract, hidden, weight)
    upstream = torch.randn(4, 3, generator=generator)
    reference_fixed.weights.backward(upstream)
    oracle = router_gradient_accuracy_reference(
        contract, hidden_base, weight_base, reference_fixed.expert_ids, upstream
    )
    d_logits_ref = route_gradient_accuracy_reference(
        contract, reference_fixed.logits.detach(), reference_fixed.expert_ids, upstream
    )
    torch.testing.assert_close(
        d_logits_ref, oracle.d_logits, atol=_GRAD_FP32.atol, rtol=_GRAD_FP32.rtol
    )
    torch.testing.assert_close(
        hidden.grad.double(), oracle.d_hidden, atol=_GRAD_FP32.atol, rtol=_GRAD_FP32.rtol
    )
    torch.testing.assert_close(
        weight.grad.double(), oracle.d_weight, atol=_GRAD_FP32.atol, rtol=_GRAD_FP32.rtol
    )


def test_reference_validation_rejects_bad_inputs():
    contract = _contract()
    hidden = torch.randn(2, 6)
    weight = torch.randn(9, 6)
    with pytest.raises(TypeError):
        router_accuracy_reference(contract, hidden.to(torch.float64), weight)
    with pytest.raises(MoEContractError):
        router_accuracy_reference(contract, hidden[:, :5], weight)
    with pytest.raises(MoEContractError):
        router_accuracy_reference(contract, hidden, weight[:8])
    bad_hidden = hidden.clone()
    bad_hidden[0, 0] = float("nan")
    with pytest.raises(MoEContractError, match="finite"):
        router_accuracy_reference(contract, bad_hidden, weight)
    logits = torch.randn(2, 9)
    ids = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    grad = torch.ones(2, 3)
    with pytest.raises(MoEContractError, match="distinct"):
        route_gradient_accuracy_reference(
            contract, logits, torch.tensor([[0, 1, 1], [0, 1, 2]]), grad
        )
    with pytest.raises(MoEContractError):
        route_gradient_accuracy_reference(
            contract, logits, torch.tensor([[0, 1, 9], [0, 1, 2]]), grad
        )
    with pytest.raises(MoEContractError):
        route_gradient_accuracy_reference(contract, logits, ids, grad[:1])
