# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent reference checks for the router auxiliary loss profile."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.contracts.operators.router_aux_loss import AuxLossConfig
from rl_engine.reference.moe_numerical.router_aux_loss import (
    router_aux_loss_accuracy_reference,
    router_aux_loss_backward_reference,
    router_aux_loss_full_router_accuracy_reference,
    router_aux_loss_reference,
)


def _contract(experts=7, top_k=3, hidden=8, input_dtype="float32"):
    return MoENumericalContract(
        num_experts=experts,
        top_k=top_k,
        hidden_size=hidden,
        input_dtype=input_dtype,
        output_dtype="bfloat16",
    )


def _config(coefficient=0.25):
    return AuxLossConfig(enabled=True, coefficient=coefficient, version="aux.test")


def test_fixed_tree_reference_matches_independent_fp64_oracle():
    contract = _contract()
    config = _config()
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn(11, 7, generator=generator)
    ids = torch.argsort(logits, dim=1, descending=True, stable=True)[:, :3]
    mask = torch.tensor([True] * 8 + [False, True, False])
    logical_ids = torch.arange(11) * 3 + 5
    upstream = 1.75
    fixed = router_aux_loss_reference(
        contract,
        logits,
        ids,
        config=config,
        valid_mask=mask,
        logical_ids=logical_ids,
    )
    oracle = router_aux_loss_accuracy_reference(
        contract,
        logits,
        ids,
        config=config,
        valid_mask=mask,
        logical_ids=logical_ids,
        upstream=upstream,
    )
    assert fixed.valid_tokens == oracle.valid_tokens == 9
    assert torch.equal(fixed.counts, oracle.counts)
    assert torch.equal(fixed.expert_ids, ids)
    torch.testing.assert_close(fixed.loss.double(), oracle.loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fixed.raw_loss.double(), oracle.raw_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        fixed.probability_sums.double(), oracle.probability_sums, atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        fixed.mean_probabilities.double(), oracle.mean_probabilities, atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        fixed.g_coefficients.double(), oracle.g_coefficients, atol=1e-6, rtol=1e-5
    )
    fixed_grad = router_aux_loss_backward_reference(
        fixed.probabilities, fixed.g_coefficients, fixed.valid_mask, upstream
    )
    torch.testing.assert_close(fixed_grad.double(), oracle.d_logits, atol=1e-6, rtol=1e-5)
    assert grad_zero_on_invalid(fixed_grad, mask)


def grad_zero_on_invalid(grad, mask):
    return bool(torch.all(grad[~mask] == 0))


def test_fp64_manual_formula_and_derivative():
    contract = _contract(experts=4, top_k=2, hidden=4)
    logits = torch.tensor([[1.0, 0.0, 0.0, -1.0], [0.5, 2.0, 0.5, 0.0]])
    ids = torch.tensor([[0, 1], [1, 0]])
    config = _config(coefficient=0.5)
    oracle = router_aux_loss_accuracy_reference(contract, logits, ids, config=config)
    probs = torch.softmax(logits.double(), dim=-1)
    counts = torch.tensor([2, 2, 0, 0], dtype=torch.int64)
    p_mean = probs.mean(dim=0)
    f = counts.double() / 2
    expected_raw = 4 * (f * p_mean).sum()
    expected_loss = 0.5 * expected_raw
    g = 0.5 * 4 * f / 2
    coupling = (probs * g).sum(dim=1, keepdim=True)
    expected_dlogits = probs * (g - coupling)
    assert torch.equal(oracle.counts, counts)
    assert math.isclose(oracle.raw_loss.item(), expected_raw.item(), rel_tol=1e-12)
    assert math.isclose(oracle.loss.item(), expected_loss.item(), rel_tol=1e-12)
    torch.testing.assert_close(oracle.d_logits, expected_dlogits, atol=1e-12, rtol=1e-12)


def test_uniform_and_skewed_routing_closed_forms():
    contract = _contract(experts=8, top_k=2, hidden=4)
    config = _config(coefficient=0.001)
    uniform = torch.zeros(5, 8)
    result = router_aux_loss_accuracy_reference(contract, uniform, None, config=config)
    # All experts have probability 1/E; the selected first K experts each have
    # f=1, so raw = E * K / E = K.
    assert result.expert_ids.tolist() == [[0, 1]] * 5
    assert result.counts.tolist() == [5, 5, 0, 0, 0, 0, 0, 0]
    assert abs(result.raw_loss.item() - 2.0) < 1e-12
    assert abs(result.loss.item() - 0.002) < 1e-9

    extreme = torch.full((3, 8), -torch.finfo(torch.float32).max)
    extreme[:, 0] = torch.finfo(torch.float32).max
    extreme[:, 1] = 0.0
    result = router_aux_loss_accuracy_reference(contract, extreme, None, config=config)
    assert result.expert_ids.tolist() == [[0, 1]] * 3
    assert abs(result.counts[0].item() - 3) == 0
    assert bool(torch.isfinite(result.loss))
    assert bool(torch.isfinite(result.d_logits).all())


def test_empty_domain_and_mask_policy():
    contract = _contract(experts=5, top_k=2, hidden=4)
    config = _config()
    empty = torch.empty(0, 5)
    result = router_aux_loss_accuracy_reference(contract, empty, None, config=config)
    assert result.loss == 0.0
    assert result.valid_tokens == 0
    assert tuple(result.d_logits.shape) == (0, 5)
    assert result.counts.tolist() == [0] * 5
    masked = torch.randn(4, 5, generator=torch.Generator().manual_seed(3))
    mask = torch.zeros(4, dtype=torch.bool)
    result = router_aux_loss_accuracy_reference(
        contract, masked, None, config=config, valid_mask=mask
    )
    assert result.loss == 0.0
    assert result.valid_tokens == 0
    assert result.counts.sum().item() == 0
    assert bool((result.d_logits == 0).all())


def test_nonfinite_valid_rows_and_bad_ids_rejected():
    contract = _contract(experts=4, top_k=2, hidden=4)
    config = _config()
    logits = torch.zeros(2, 4)
    logits[0, 0] = float("nan")
    with pytest.raises(MoEContractError, match="finite"):
        router_aux_loss_reference(contract, logits, None, config=config)
    # Invalid rows are excluded, so only valid rows are finite-checked.
    logits[0, 0] = float("nan")
    mask = torch.tensor([False, True])
    result = router_aux_loss_accuracy_reference(
        contract, logits, None, config=config, valid_mask=mask
    )
    assert result.loss.item() == 0.0 or bool(torch.isfinite(result.loss))
    ids = torch.tensor([[0, 0], [0, 3]])
    with pytest.raises(MoEContractError, match="distinct"):
        router_aux_loss_reference(contract, torch.zeros(2, 4), ids, config=config)
    ids = torch.tensor([[0, 4], [0, 1]])
    with pytest.raises(MoEContractError, match="range"):
        router_aux_loss_reference(contract, torch.zeros(2, 4), ids, config=config)


def test_full_router_accuracy_reference_projection_gradients():
    contract = _contract(experts=6, top_k=2, hidden=5, input_dtype="bfloat16")
    config = _config(coefficient=0.1)
    generator = torch.Generator().manual_seed(19)
    hidden = torch.randn(4, 5, generator=generator).bfloat16()
    weight = torch.randn(6, 5, generator=generator).bfloat16()
    result = router_aux_loss_full_router_accuracy_reference(
        contract, hidden, weight, config=config, upstream=1.5
    )
    logits = hidden.double() @ weight.double().t()
    ids = result.expert_ids
    direct = router_aux_loss_accuracy_reference(contract, logits, ids, config=config, upstream=1.5)
    torch.testing.assert_close(result.loss, direct.loss, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(result.d_logits, direct.d_logits, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        result.d_hidden, direct.d_logits @ weight.double(), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        result.d_weight, direct.d_logits.t() @ hidden.double(), atol=1e-12, rtol=1e-12
    )
