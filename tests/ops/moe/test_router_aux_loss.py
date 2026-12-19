# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-safe router auxiliary loss, gradient and boundary tests."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.contracts.operators.router_aux_loss import (
    QWEN3_ROUTER_AUX_LOSS_COEF,
    ROUTER_AUX_LOSS_CONTRACT_ID,
    AuxLossConfig,
    qwen3_router_aux_loss_config,
)
from rl_engine.ops.moe.router import router_forward, router_topk
from rl_engine.ops.moe.router_aux_loss import (
    AuxLossPartialStats,
    SingleDeviceRouterAuxLossReducer,
    combine_router_aux_loss_partials,
    router_aux_loss,
)
from rl_engine.reference.moe_numerical.router_aux_loss import (
    router_aux_loss_accuracy_reference,
    router_aux_loss_reference,
)

# Tolerance status is contract_pending (ws1.json has no router/aux-loss row).
# Use the shared reduction tolerances until router-specific rows are available.
_REDUCTION_FP32 = resolve_tolerance(
    load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
)
_REDUCTION_GRAD_FP32 = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="reduction", dtype="float32"
)


def _contract(experts=8, top_k=2, hidden=4, input_dtype="float32"):
    return MoENumericalContract(
        num_experts=experts,
        top_k=top_k,
        hidden_size=hidden,
        input_dtype=input_dtype,
        output_dtype="bfloat16",
    )


def _config(coefficient=0.1, enabled=True):
    return AuxLossConfig(enabled=enabled, coefficient=coefficient, version="aux.test")


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype is torch.float32:
        return tensor.view(torch.int32)
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.view(torch.int16)
    if tensor.dtype is torch.int64:
        return tensor
    raise TypeError(tensor.dtype)


def test_disabled_default_and_config_validation():
    result = router_aux_loss(None, None)
    assert result.loss is None and result.raw_loss is None
    assert result.valid_tokens == 0
    assert result.execution["enabled"] is False
    assert result.execution["kernel_launched"] is False
    assert result.execution["contract_id"] == ROUTER_AUX_LOSS_CONTRACT_ID
    pinned = qwen3_router_aux_loss_config()
    assert pinned.enabled is False
    assert pinned.coefficient == QWEN3_ROUTER_AUX_LOSS_COEF == 0.001
    assert pinned.validate() == pytest.approx(0.001)
    enabled = qwen3_router_aux_loss_config(enabled=True)
    assert enabled.validate() == pytest.approx(0.001)
    logits = torch.randn(2, 8)
    ids = torch.tensor([[0, 1], [2, 3]])
    disabled_with_coef = router_aux_loss(
        logits, ids, contract=_contract(), config=_config(enabled=False, coefficient=0.5)
    )
    assert disabled_with_coef.loss is None
    assert disabled_with_coef.execution["coefficient_requested"] == 0.5
    assert disabled_with_coef.execution["kernel_launched"] is False
    from rl_engine.kernels.ops.pytorch.moe.router_aux_loss import NativeRouterAuxLossOp
    from rl_engine.runtime.registry import KernelRegistry

    registry_op = KernelRegistry().get_op("router_aux_loss", device="cpu")
    assert isinstance(registry_op, NativeRouterAuxLossOp)
    registry_loss = registry_op.forward(
        torch.randn(2, 8),
        torch.tensor([[0, 1], [2, 3]]),
        contract=_contract(),
        config=_config(),
    )
    assert registry_loss.shape == () and bool(torch.isfinite(registry_loss))
    for bad in (
        AuxLossConfig(1, 0.1, "v"),
        AuxLossConfig(True, None, "v"),
        AuxLossConfig(True, float("nan"), "v"),
        AuxLossConfig(True, float("inf"), "v"),
        AuxLossConfig(True, -1.0, "v"),
        AuxLossConfig(True, 1e100, "v"),
        AuxLossConfig(True, 1e-100, "v"),
        AuxLossConfig(True, True, "v"),
        AuxLossConfig(True, 0.1, ""),
    ):
        with pytest.raises((TypeError, ValueError)):
            bad.validate()
    zero = AuxLossConfig(enabled=True, coefficient=0.0, version="v").validate()
    assert zero == 0.0 and math.copysign(1.0, zero) == 1.0


def test_hf_reference_formula_matches_optional_transformers():
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func

    contract = _contract(experts=16, top_k=4, hidden=4)
    config = _config(coefficient=0.001)
    generator = torch.Generator().manual_seed(123)
    logits = torch.randn(13, 16, generator=generator)
    result = router_aux_loss(logits, None, config=config, contract=contract)
    reference = load_balancing_loss_func((logits,), 16, 4)
    assert result.raw_loss is not None
    torch.testing.assert_close(result.raw_loss.double(), reference.double(), atol=2e-5, rtol=2e-5)
    assert float(result.loss) == pytest.approx(float(reference) * 0.001, rel=2e-5, abs=2e-8)
    assert transformers.__version__


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 7, 13])
@pytest.mark.parametrize("top_k", [1, 3])
def test_forward_matches_fp64_oracle_and_autograd_grad(dtype, tokens, top_k):
    contract = _contract(experts=9, top_k=top_k, hidden=4, input_dtype=str(dtype).split(".")[-1])
    config = _config(coefficient=0.25)
    generator = torch.Generator().manual_seed(17 + tokens + top_k)
    logits_cpu = (torch.randn(tokens, 9, generator=generator) * 2.0).to(dtype)
    oracle = router_aux_loss_accuracy_reference(
        contract, logits_cpu, None, config=config, upstream=1.0
    )
    logits = logits_cpu.clone().requires_grad_(True)
    result = router_aux_loss(logits, None, config=config, contract=contract)
    assert torch.equal(result.expert_ids, oracle.expert_ids)
    assert torch.equal(result.counts, oracle.counts)
    assert result.loss.dtype is torch.float32
    tol = (
        _REDUCTION_FP32
        if dtype is torch.float32
        else resolve_tolerance(
            load_contract(),
            judgment="forward_accuracy",
            op_class="reduction",
            dtype=str(dtype).split(".")[-1],
        )
    )
    torch.testing.assert_close(result.loss.double(), oracle.loss, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(
        result.raw_loss.double(), oracle.raw_loss, atol=tol.atol, rtol=tol.rtol
    )
    torch.testing.assert_close(
        result.probability_sums.double(), oracle.probability_sums, atol=tol.atol, rtol=tol.rtol
    )
    torch.testing.assert_close(
        result.mean_probabilities.double(),
        oracle.mean_probabilities,
        atol=tol.atol,
        rtol=tol.rtol,
    )
    torch.testing.assert_close(
        result.g_coefficients.double(), oracle.g_coefficients, atol=tol.atol, rtol=tol.rtol
    )
    result.loss.backward()
    assert logits.grad is not None and logits.grad.dtype is dtype
    grad_tol = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=str(dtype).split(".")[-1],
    )
    torch.testing.assert_close(
        logits.grad.double(), oracle.d_logits, atol=grad_tol.atol, rtol=grad_tol.rtol
    )
    scaled = router_aux_loss(logits_cpu, None, config=config, contract=contract)
    assert scaled.loss.item() == pytest.approx(float(result.loss.detach()), rel=1e-6)


def test_explicit_ids_mixed_mask_invalid_rows_and_zero_grads():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config(coefficient=0.5)
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
            [float("nan"), float("inf"), 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, 3.0, 2.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    mask = torch.tensor([True, False, True, False])
    ids = torch.tensor([[0, 1], [-1, 99], [2, 3], [0, 0]])
    logits_var = logits.clone().requires_grad_(True)
    result = router_aux_loss(
        logits_var,
        ids,
        config=config,
        contract=contract,
        valid_mask=mask,
        logical_ids=torch.tensor([30, 10, 20, 40]),
    )
    assert result.valid_tokens == 2
    assert result.counts.tolist() == [1, 1, 1, 1, 0, 0]
    assert torch.equal(result.expert_ids, ids)
    oracle = router_aux_loss_accuracy_reference(
        contract,
        logits,
        ids,
        config=config,
        valid_mask=mask,
        logical_ids=torch.tensor([30, 10, 20, 40]),
        upstream=1.0,
    )
    torch.testing.assert_close(result.loss.double(), oracle.loss, atol=1e-6, rtol=1e-5)
    result.loss.backward()
    torch.testing.assert_close(logits_var.grad.double(), oracle.d_logits, atol=1e-6, rtol=1e-5)
    assert bool((logits_var.grad[~mask] == 0).all())
    # Nonzero upstream gradient scales the scalar loss VJP linearly.
    grad_loss = torch.tensor(1.0)
    logits_var2 = logits.clone().requires_grad_(True)
    result2 = router_aux_loss(
        logits_var2,
        ids,
        config=config,
        contract=contract,
        valid_mask=mask,
        logical_ids=torch.tensor([30, 10, 20, 40]),
    )
    result2.loss.backward(grad_loss * 1.5 - 0.5 * 0.5)
    scaled_oracle = router_aux_loss_accuracy_reference(
        contract,
        logits,
        ids,
        config=config,
        valid_mask=mask,
        logical_ids=torch.tensor([30, 10, 20, 40]),
        upstream=float(grad_loss * 1.5 - 0.25),
    )
    torch.testing.assert_close(
        logits_var2.grad.double(), scaled_oracle.d_logits, atol=1e-6, rtol=1e-5
    )


def test_empty_domain_all_masked_and_zero_coefficient():
    contract = _contract(experts=5, top_k=2, hidden=4)
    config = _config(coefficient=0.3)
    empty = torch.empty(0, 5, requires_grad=True)
    result = router_aux_loss(empty, None, config=config, contract=contract)
    assert result.loss == 0.0 or float(result.loss) == 0.0
    assert result.valid_tokens == 0
    assert tuple(result.counts.shape) == (5,)
    assert bool((result.counts == 0).all())
    result.loss.backward()
    assert tuple(empty.grad.shape) == (0, 5)
    logits = torch.randn(3, 5, generator=torch.Generator().manual_seed(9), requires_grad=True)
    mask = torch.zeros(3, dtype=torch.bool)
    result = router_aux_loss(logits, None, config=config, contract=contract, valid_mask=mask)
    assert float(result.loss) == 0.0
    assert result.valid_tokens == 0
    assert bool((result.counts == 0).all())
    result.loss.backward()
    assert bool((logits.grad == 0).all())
    zero = AuxLossConfig(enabled=True, coefficient=0.0, version="v")
    logits_z = torch.randn(3, 5, requires_grad=True)
    result = router_aux_loss(logits_z, None, config=zero, contract=contract)
    assert float(result.loss) == 0.0
    assert bool((result.g_coefficients == 0).all())
    assert float(result.raw_loss) > 0.0
    result.loss.backward()
    assert bool((logits_z.grad == 0).all())


def test_logical_ids_permutation_invariance_and_duplicate_rejection():
    contract = _contract(experts=7, top_k=3, hidden=4)
    config = _config(coefficient=0.05)
    generator = torch.Generator().manual_seed(33)
    logits = torch.randn(20, 7, generator=generator)
    logical = torch.arange(20) * 2 + 1
    mask = torch.ones(20, dtype=torch.bool)
    mask[[2, 11]] = False
    baseline = router_aux_loss(
        logits,
        None,
        config=config,
        contract=contract,
        valid_mask=mask,
        logical_ids=logical,
    )
    permutation = torch.randperm(20, generator=generator)
    permuted = router_aux_loss(
        logits[permutation],
        None,
        config=config,
        contract=contract,
        valid_mask=mask[permutation],
        logical_ids=logical[permutation],
    )
    assert torch.equal(_raw_bits(permuted.loss), _raw_bits(baseline.loss))
    assert torch.equal(permuted.raw_loss, baseline.raw_loss)
    assert torch.equal(permuted.counts, baseline.counts)
    assert torch.equal(_raw_bits(permuted.probability_sums), _raw_bits(baseline.probability_sums))
    # Without logical ids the canonical order is the row order, so permutation
    # may change FP32 accumulation only; gradients stay row-local after restore.
    grad_a = router_aux_loss(
        logits.clone().requires_grad_(True), None, config=config, contract=contract
    )
    assert grad_a.loss is not None
    dup = logical.clone()
    dup[permutation[0]] = logical[permutation[1]]
    with pytest.raises(MoEContractError, match="unique"):
        router_aux_loss(
            logits,
            None,
            config=config,
            contract=contract,
            valid_mask=mask,
            logical_ids=dup,
        )


def test_gate_weight_path_aux_path_separate_and_combined_gradients():
    contract = _contract(experts=8, top_k=3, hidden=5)
    config = _config(coefficient=0.2)
    generator = torch.Generator().manual_seed(41)
    hidden_base = (torch.randn(6, 5, generator=generator) * 0.4).bfloat16()
    weight_base = (torch.randn(8, 5, generator=generator) * 0.3).bfloat16()
    upstream_weights = torch.randn(6, 3, generator=generator)

    hidden_main = hidden_base.clone().requires_grad_(True)
    weight_main = weight_base.clone().requires_grad_(True)
    main_result = router_forward(hidden_main, weight_main, contract)
    main_loss = (main_result.weights * upstream_weights).sum()
    main_loss.backward()

    logits_var = main_result.logits.detach().clone().requires_grad_(True)
    aux_result = router_aux_loss(
        logits_var, main_result.expert_ids, config=config, contract=contract
    )
    aux_result.loss.backward()
    aux_d_logits = logits_var.grad.clone()
    # Gate weights are a separate differentiable output; aux loss does not
    # depend on them and does not populate their gradient.
    assert main_result.weights.requires_grad is True
    assert main_result.weights.grad is None
    assert main_result.expert_ids.requires_grad is False

    combined_logits = main_result.logits.detach().clone().requires_grad_(True)
    route = router_topk(combined_logits, contract)
    combined_aux = router_aux_loss(
        combined_logits, route.expert_ids, config=config, contract=contract
    )
    combined_loss = (route.weights * upstream_weights).sum() + combined_aux.loss
    combined_loss.backward()
    combined_d_logits = combined_logits.grad.clone()
    assert torch.equal(combined_aux.expert_ids, main_result.expert_ids)
    main_route_var = main_result.logits.detach().clone().requires_grad_(True)
    main_route = router_topk(main_route_var, contract)
    (main_route.weights * upstream_weights).sum().backward()
    expected = main_route_var.grad + aux_d_logits
    assert torch.equal(_raw_bits(combined_d_logits), _raw_bits(expected))

    # Aux gradient through the full router projection reaches hidden/weight.
    hidden_aux = hidden_base.clone().requires_grad_(True)
    weight_aux = weight_base.clone().requires_grad_(True)
    full = router_forward(hidden_aux, weight_aux, contract)
    aux_full = router_aux_loss(full.logits, full.expert_ids, config=config, contract=contract)
    aux_full.loss.backward()
    oracle = router_aux_loss_accuracy_reference(
        contract, full.logits.detach(), full.expert_ids.detach(), config=config
    )
    assert hidden_aux.grad is not None and weight_aux.grad is not None
    torch.testing.assert_close(
        hidden_aux.grad.double(),
        oracle.d_logits @ weight_base.double(),
        atol=1e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        weight_aux.grad.double(),
        oracle.d_logits.t() @ hidden_base.double(),
        atol=1e-2,
        rtol=2e-2,
    )


def test_topk_ties_near_boundary_and_selection_discontinuity():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config(coefficient=1.0)
    # Exact tie across the K/K+1 boundary resolves to smaller expert IDs.
    tie = torch.zeros(2, 6)
    tie[1] = torch.tensor([-1.0, 2.0, 2.0, 2.0, 2.0, -1.0])
    routed = router_topk(tie, contract)
    assert routed.expert_ids.tolist() == [[0, 1], [1, 2]]
    aux = router_aux_loss(tie, routed.expert_ids, config=config, contract=contract)
    assert aux.counts.tolist() == [1, 2, 1, 0, 0, 0]
    # Uniform routing closed form: raw_loss == K.
    uniform = torch.zeros(4, 6)
    uniform_aux = router_aux_loss(uniform, None, config=config, contract=contract)
    assert float(uniform_aux.raw_loss) == pytest.approx(2.0, abs=1e-5)
    # Near-boundary perturbation flips selection; lopsided routing changes loss
    # and introduces a discrete jump in the logits gradient (piecewise VJP).
    below = torch.tensor([[5.0, 4.0, 4.0, 0.0, 0.0, 0.0]])
    above = below.clone()
    above[0, 2] = 4.5
    ids_below = router_topk(below, contract).expert_ids
    ids_above = router_topk(above, contract).expert_ids
    assert ids_below.tolist() == [[0, 1]]
    assert ids_above.tolist() == [[0, 2]]
    ulp_above = below.clone()
    ulp_above[0, 2] = torch.nextafter(torch.tensor(4.0), torch.tensor(float("inf")))
    assert router_topk(ulp_above, contract).expert_ids.tolist() == [[0, 2]]
    loss_below = router_aux_loss(below, ids_below, config=config, contract=contract)
    loss_above = router_aux_loss(above, ids_above, config=config, contract=contract)
    assert float(loss_above.loss) != pytest.approx(float(loss_below.loss), abs=1e-6)
    # Away from the boundary both sides match their own fixed-ID FP64 oracle.
    for logits_row, ids_row in ((below, ids_below), (above, ids_above)):
        g = logits_row.clone().requires_grad_(True)
        r = router_aux_loss(g, ids_row, config=config, contract=contract)
        r.loss.backward()
        oracle = router_aux_loss_accuracy_reference(contract, logits_row, ids_row, config=config)
        torch.testing.assert_close(g.grad.double(), oracle.d_logits, atol=1e-6, rtol=1e-5)
    # Slot order follows descending logits; gate weights are normalized over
    # the fixed selected slots and remain finite at exact ties.
    weights = router_topk(tie, contract).weights
    assert bool(torch.isfinite(weights).all())
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
    # Expert IDs are discrete and carry no autograd graph.
    logits_var = below.clone().requires_grad_(True)
    routed_var = router_topk(logits_var, contract)
    assert routed_var.expert_ids.requires_grad is False
    assert routed_var.expert_ids.grad_fn is None


def test_extreme_finite_routing_matches_fp64_oracle():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config(coefficient=0.1)
    maximum = torch.finfo(torch.float32).max
    logits = torch.tensor(
        [
            [maximum, -maximum, 0.0, 0.0, 0.0, 0.0],
            [-maximum, -maximum, -maximum, -maximum, -maximum, -maximum],
            [maximum, maximum, maximum, maximum, maximum, maximum],
        ]
    )
    ids = torch.tensor([[0, 2], [0, 1], [0, 1]])
    oracle = router_aux_loss_accuracy_reference(contract, logits, ids, config=config)
    result = router_aux_loss(logits, ids, config=config, contract=contract)
    assert bool(torch.isfinite(result.loss))
    assert bool(torch.isfinite(result.g_coefficients).all())
    torch.testing.assert_close(result.loss.double(), oracle.loss, atol=1e-5, rtol=1e-5)
    logits_var = logits.clone().requires_grad_(True)
    r = router_aux_loss(logits_var, ids, config=config, contract=contract)
    r.loss.backward()
    assert bool(torch.isfinite(logits_var.grad).all())
    torch.testing.assert_close(logits_var.grad.double(), oracle.d_logits, atol=1e-6, rtol=1e-4)


def test_invalid_inputs_and_shapes_rejected():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config()
    logits = torch.randn(2, 6)
    ids = torch.tensor([[0, 1], [2, 3]])
    with pytest.raises(ValueError):
        router_aux_loss(torch.randn(2, 5), ids, config=config, contract=contract)
    with pytest.raises(TypeError):
        router_aux_loss(logits.double(), ids, config=config, contract=contract)
    with pytest.raises(ValueError):
        router_aux_loss(logits, ids[:, :1], config=config, contract=contract)
    with pytest.raises(TypeError):
        router_aux_loss(logits, ids.to(torch.int32), config=config, contract=contract)
    with pytest.raises(TypeError):
        router_aux_loss(logits, ids, config=config, contract=contract, valid_mask=torch.ones(2))
    with pytest.raises(ValueError):
        router_aux_loss(
            logits,
            ids,
            config=config,
            contract=contract,
            valid_mask=torch.ones(3, dtype=torch.bool),
        )
    with pytest.raises(TypeError):
        router_aux_loss(logits, ids, config=config, contract=contract, logical_ids=torch.ones(2))
    with pytest.raises(ValueError):
        router_aux_loss(logits, ids, config=config, contract=contract, chunk_rows=0)
    with pytest.raises(ValueError):
        router_aux_loss(logits, ids, config=config, contract=contract, chunk_rows=True)
    with pytest.raises(MoEContractError):
        router_aux_loss(
            logits,
            ids,
            config=config,
            contract=_contract(experts=6, top_k=2, hidden=4, input_dtype="bfloat16"),
        )
    with pytest.raises(MoEContractError):
        router_aux_loss(torch.randn(2, 4), ids, config=config, contract=None)


def test_cross_rank_partial_stats_reducer_and_validation():
    contract = _contract(experts=8, top_k=2, hidden=4)
    config = _config(coefficient=0.5)
    generator = torch.Generator().manual_seed(71)
    logits = torch.randn(9, 8, generator=generator)
    logical = torch.arange(9) * 3
    mask = torch.ones(9, dtype=torch.bool)
    mask[[1, 5]] = False
    full = router_aux_loss(
        logits,
        None,
        config=config,
        contract=contract,
        valid_mask=mask,
        logical_ids=logical,
    )
    reducer = SingleDeviceRouterAuxLossReducer(contract, config)
    reduced = reducer.reduce(full.partial_stats)
    assert reduced.loss.item() == pytest.approx(float(full.loss), rel=1e-6, abs=1e-7)
    assert torch.equal(reduced.counts, full.counts)
    assert torch.equal(_raw_bits(reduced.probability_sums), _raw_bits(full.probability_sums))
    assert reduced.contract_id == ROUTER_AUX_LOSS_CONTRACT_ID
    assert reduced.profile_version == config.version
    # Synthetic two-rank split: canonical per-rank partial sums are combined in
    # ascending rank order with the adjacent-pair tree.
    valid_rows = torch.nonzero(mask, as_tuple=False).flatten()
    order = torch.argsort(logical[valid_rows], stable=True)
    valid_rows = valid_rows[order]
    rank_splits = (valid_rows[:3], valid_rows[3:])
    partials = []
    for rank, rows in enumerate(rank_splits):
        rows_mask = torch.zeros(9, dtype=torch.bool)
        rows_mask[rows] = True
        piece = router_aux_loss_reference(
            contract,
            logits,
            None,
            config=config,
            valid_mask=rows_mask,
            logical_ids=logical,
        )
        partials.append(
            AuxLossPartialStats(
                rank=rank,
                valid_tokens=piece.valid_tokens,
                counts=piece.counts,
                probability_sums=piece.probability_sums,
            )
        )
    combined = combine_router_aux_loss_partials(partials, contract=contract, config=config)
    assert combined.world_size == 2 and combined.ranks == (0, 1)
    assert torch.equal(combined.counts, full.counts)
    oracle = router_aux_loss_accuracy_reference(
        contract, logits, None, config=config, valid_mask=mask, logical_ids=logical
    )
    torch.testing.assert_close(
        combined.probability_sums.double(), oracle.probability_sums, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(combined.loss.double(), oracle.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        combined.g_coefficients.double(), oracle.g_coefficients, atol=1e-5, rtol=1e-5
    )
    # Pinned default config is disabled with coefficient=0.001: combine must
    # report zero loss and zero g while still exposing raw statistics.
    pinned = qwen3_router_aux_loss_config()
    assert pinned.enabled is False and pinned.coefficient == 0.001
    disabled = combine_router_aux_loss_partials(partials, contract=contract, config=pinned)
    assert float(disabled.loss) == 0.0
    assert bool((disabled.g_coefficients == 0).all())
    assert float(disabled.raw_loss) > 0.0
    assert torch.equal(disabled.counts, combined.counts)
    assert torch.equal(_raw_bits(disabled.raw_loss), _raw_bits(combined.raw_loss))
    disabled_reducer = SingleDeviceRouterAuxLossReducer(contract, pinned).reduce(full.partial_stats)
    assert float(disabled_reducer.loss) == 0.0
    assert bool((disabled_reducer.g_coefficients == 0).all())
    # Explicit disabled config with a nonzero coefficient has the same semantics.
    explicit_disabled = combine_router_aux_loss_partials(
        partials,
        contract=contract,
        config=AuxLossConfig(enabled=False, coefficient=0.5, version="aux.test"),
    )
    assert float(explicit_disabled.loss) == 0.0
    assert bool((explicit_disabled.g_coefficients == 0).all())
    bad_rank = AuxLossPartialStats(
        1, partials[0].valid_tokens, partials[0].counts, partials[0].probability_sums
    )
    with pytest.raises(MoEContractError, match="ranks"):
        combine_router_aux_loss_partials([bad_rank], contract=contract, config=config)
    bad_counts = partials[0].counts.clone()
    bad_counts[0] += 1
    with pytest.raises(MoEContractError, match="sum to valid_tokens"):
        combine_router_aux_loss_partials(
            [
                AuxLossPartialStats(
                    0, partials[0].valid_tokens, bad_counts, partials[0].probability_sums
                )
            ],
            contract=contract,
            config=config,
        )
    with pytest.raises(MoEContractError, match="rank 0"):
        reducer.reduce(bad_rank)


def test_duplicate_expert_ids_rejected_on_cpu():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config()
    logits = torch.randn(2, 6)
    with pytest.raises(MoEContractError, match="distinct"):
        router_aux_loss(logits, torch.tensor([[0, 0], [1, 2]]), config=config, contract=contract)


def test_zero_resource_limit_and_limit_plus_one():
    from rl_engine.contracts.operators.router_aux_loss import (
        MAX_AUX_LOSS_EXPERTS,
        MAX_AUX_LOSS_TOP_K,
    )

    config = _config()
    assert MAX_AUX_LOSS_EXPERTS == 4096
    assert MAX_AUX_LOSS_TOP_K == 128
    logits_max = torch.randn(1, MAX_AUX_LOSS_EXPERTS)
    result = router_aux_loss(
        logits_max,
        None,
        config=config,
        contract=_contract(experts=MAX_AUX_LOSS_EXPERTS, top_k=1, hidden=4),
    )
    assert bool(torch.isfinite(result.loss))
    over_experts = _contract(experts=MAX_AUX_LOSS_EXPERTS + 1, top_k=1, hidden=4)
    with pytest.raises(MoEContractError, match="exceeds supported"):
        router_aux_loss(
            torch.randn(1, MAX_AUX_LOSS_EXPERTS + 1), None, config=config, contract=over_experts
        )
    result_k = router_aux_loss(
        torch.randn(1, MAX_AUX_LOSS_TOP_K),
        None,
        config=config,
        contract=_contract(experts=MAX_AUX_LOSS_TOP_K, top_k=MAX_AUX_LOSS_TOP_K, hidden=4),
    )
    assert bool(torch.isfinite(result_k.loss))
    over_k = _contract(experts=MAX_AUX_LOSS_TOP_K + 1, top_k=MAX_AUX_LOSS_TOP_K + 1, hidden=4)
    with pytest.raises(MoEContractError, match="exceeds supported"):
        router_aux_loss(
            torch.randn(1, MAX_AUX_LOSS_TOP_K + 1), None, config=config, contract=over_k
        )


def test_first_order_only_rejects_create_graph():
    contract = _contract(experts=6, top_k=2, hidden=4)
    config = _config()
    logits = torch.randn(2, 6, requires_grad=True)
    result = router_aux_loss(logits, None, config=config, contract=contract)
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(result.loss, logits, create_graph=True)
    logits2 = torch.randn(2, 6, requires_grad=True)
    result2 = router_aux_loss(logits2, None, config=config, contract=contract)
    with pytest.raises(RuntimeError, match="first-order"):
        result2.loss.backward(create_graph=True)
