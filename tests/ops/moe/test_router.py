# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-safe router contract/reference/public-interface tests."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.ops.moe.router import (
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_NUM_EXPERTS,
    QWEN3_MOE_TOP_K,
    RouterResult,
    qwen3_router_contract,
    router_forward,
    router_logits,
    router_topk,
)
from rl_engine.reference.moe_numerical.router import (
    route_gradient_accuracy_reference,
    router_accuracy_reference,
    router_fixed_tree_reference,
    router_gradient_accuracy_reference,
)
from rl_engine.reference.moe_numerical.routing import route_accuracy_reference, route_fixed_tree

# Existing shared rows used only as a sanity bound while a router-specific
# ws1.json / moe_rule_manifest row is pending.
_REDUCTION_FP32 = resolve_tolerance(
    load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="float32"
)
_REDUCTION_GRAD_FP32 = resolve_tolerance(
    load_contract(), judgment="gradient_accuracy", op_class="reduction", dtype="float32"
)


def _contract(num_experts=16, top_k=4, hidden_size=8, **kwargs) -> MoENumericalContract:
    kwargs.setdefault("input_dtype", "float32")
    kwargs.setdefault("output_dtype", "bfloat16")
    return MoENumericalContract(
        num_experts=num_experts, top_k=top_k, hidden_size=hidden_size, **kwargs
    )


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype is torch.float32:
        return tensor.view(torch.int32)
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.view(torch.int16)
    if tensor.dtype is torch.int64:
        return tensor
    raise TypeError(tensor.dtype)


def test_qwen3_router_contract_matches_pinned_model_profile():
    contract = qwen3_router_contract()
    assert contract.hidden_size == QWEN3_MOE_HIDDEN_SIZE == 2048
    assert contract.num_experts == QWEN3_MOE_NUM_EXPERTS == 256
    assert contract.top_k == QWEN3_MOE_TOP_K == 8
    assert contract.input_dtype == "float32"
    assert contract.output_dtype == "bfloat16"
    assert contract.normalize_selected_weights is True
    assert contract.routing_scale == 1.0
    assert contract.version == "moe.softmax_fixed_tree.v1"
    assert contract.score_transform == "softmax_fp32"
    assert contract.tie_break == "expert_id_ascending"
    assert contract.reduction_tree == "adjacent_pairs_odd_carry"


@pytest.mark.parametrize("top_k", [1, 3, 7])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.5])
@pytest.mark.parametrize("input_dtype", ["float32", "bfloat16", "float16"])
def test_cpu_router_matches_independent_fp64_oracle(top_k, normalize, scale, input_dtype):
    contract = _contract(
        num_experts=13,
        top_k=top_k,
        normalize_selected_weights=normalize,
        routing_scale=scale,
        input_dtype=input_dtype,
    )
    generator = torch.Generator().manual_seed(17 + top_k)
    logits = torch.randn(9, 13, generator=generator).to(getattr(torch, input_dtype))
    result = router_topk(logits, contract)
    accuracy = route_accuracy_reference(contract, logits)
    assert torch.equal(result.expert_ids, accuracy.expert_ids)
    assert result.expert_ids.dtype is torch.int64
    assert result.weights.dtype is torch.float32
    torch.testing.assert_close(result.weights.double(), accuracy.weights, atol=1e-6, rtol=1e-6)
    # Legal distinct experts in [0, E), finite weights, normalization sum.
    assert int(result.expert_ids.min()) >= 0
    assert int(result.expert_ids.max()) < contract.num_experts
    sorted_ids = result.expert_ids.sort(dim=1).values
    if top_k > 1:
        assert not bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any())
    assert bool(torch.isfinite(result.weights).all())
    assert bool((result.weights >= 0).all())
    if normalize:
        torch.testing.assert_close(
            result.weights.sum(dim=-1),
            torch.full((9,), scale, dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )
    else:
        assert bool((result.weights.sum(dim=-1) <= scale + 1e-5).all())


def test_ties_all_equal_partial_and_boundary_slots():
    contract = _contract(num_experts=10, top_k=3, hidden_size=4)
    logits = torch.tensor(
        [
            [0.0] * 10,
            [5.0, 4.0, 3.0, 3.0, 3.0, 3.0, 2.0, 1.0, 0.0, -1.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            # Tie across the k-th / (k+1)-th boundary with smaller ids late.
            [-1.0, 4.0, 1.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    result = router_topk(logits, contract)
    assert result.expert_ids.tolist() == [
        [0, 1, 2],
        [0, 1, 2],
        [0, 1, 2],
        [1, 3, 4],
    ]
    # Slots follow descending logits; equal logits keep ascending expert IDs.
    for row in range(logits.shape[0]):
        ids = result.expert_ids[row].tolist()
        values = [float(logits[row, i]) for i in ids]
        assert values == sorted(values, reverse=True)
        for left, right in zip(ids, ids[1:]):
            if logits[row, left] == logits[row, right]:
                assert left < right
    accuracy = route_accuracy_reference(contract, logits)
    assert torch.equal(result.expert_ids, accuracy.expert_ids)
    torch.testing.assert_close(result.weights.double(), accuracy.weights, atol=1e-6, rtol=1e-6)
    # All-equal rows normalize to equal selected weights (up to the fixed
    # selected-tree division rounding).
    torch.testing.assert_close(result.weights[0], torch.full((3,), 1.0 / 3.0), atol=1e-6, rtol=1e-6)


def test_zero_ulp_and_extreme_finite_logits():
    contract = _contract(num_experts=6, top_k=2, hidden_size=1)
    tiny = torch.tensor(1.0, dtype=torch.float32)
    one_ulp_up = torch.nextafter(tiny, torch.tensor(float("inf"), dtype=torch.float32))
    maximum = torch.finfo(torch.float32).max
    logits = torch.tensor(
        [
            [0.0] * 6,
            [float(tiny), float(one_ulp_up), 0.0, 0.0, 0.0, 0.0],
            [maximum, -maximum, 0.0, 0.0, 0.0, 0.0],
            [-maximum, -maximum, -maximum, -maximum, -maximum, -maximum],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    result = router_topk(logits, contract)
    accuracy = route_accuracy_reference(contract, logits)
    assert torch.equal(result.expert_ids, accuracy.expert_ids)
    assert result.expert_ids.tolist()[1] == [1, 0]
    assert result.expert_ids.tolist()[2] == [0, 2]
    assert result.expert_ids.tolist()[3] == [0, 1]
    assert torch.equal(result.weights[2], torch.tensor([1.0, 0.0]))
    assert bool(torch.isfinite(result.weights).all())
    torch.testing.assert_close(result.weights.double(), accuracy.weights, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_router_gradient_matches_fp64_oracle(normalize, scale):
    contract = _contract(
        num_experts=7,
        top_k=3,
        normalize_selected_weights=normalize,
        routing_scale=scale,
    )
    generator = torch.Generator().manual_seed(31)
    # Non-tie differentiable points with clear margins.
    base = torch.randn(5, 7, generator=generator) * 2.0
    base = base + torch.linspace(0.0, 3.0, 7).unsqueeze(0)
    logits = base.clone().requires_grad_(True)
    routed = router_topk(logits, contract)
    upstream = torch.randn(5, 3, generator=generator)
    grad_logits = torch.autograd.grad(routed.weights, logits, upstream)[0]
    reference = route_gradient_accuracy_reference(
        contract, logits.detach(), routed.expert_ids, upstream
    )
    torch.testing.assert_close(
        grad_logits.double(),
        reference,
        atol=_REDUCTION_GRAD_FP32.atol,
        rtol=_REDUCTION_GRAD_FP32.rtol,
    )
    assert routed.expert_ids.requires_grad is False
    # Expert IDs are int64 and cannot carry gradient.
    assert routed.expert_ids.dtype is torch.int64


def test_router_forward_matches_model_reference_and_gradients():
    contract = _contract(num_experts=11, top_k=4, hidden_size=16)
    generator = torch.Generator().manual_seed(41)
    hidden_base = (torch.randn(6, 16, generator=generator) * 0.5).bfloat16()
    weight_base = (torch.randn(11, 16, generator=generator) * 0.2).bfloat16()
    hidden = hidden_base.clone().requires_grad_(True)
    weight = weight_base.clone().requires_grad_(True)
    result = router_forward(hidden, weight, contract)
    assert isinstance(result, RouterResult)
    assert result.logits.dtype is torch.float32
    assert result.expert_ids.dtype is torch.int64
    assert result.weights.dtype is torch.float32
    # Same-path CPU parity only (router_forward on CPU delegates to the same
    # fixed-tree reference); the independent oracle checks are below.
    reference = router_fixed_tree_reference(contract, hidden_base, weight_base)
    assert torch.equal(result.logits, reference.logits)
    assert torch.equal(result.expert_ids, reference.expert_ids)
    assert torch.equal(_raw_bits(result.weights), _raw_bits(reference.weights))
    upstream = torch.randn(6, 4, generator=generator)
    result.weights.backward(upstream)
    accuracy = router_gradient_accuracy_reference(
        contract, hidden_base, weight_base, result.expert_ids.detach(), upstream
    )
    torch.testing.assert_close(
        result.logits.detach().double(),
        router_accuracy_reference(contract, hidden_base, weight_base).logits,
        atol=_REDUCTION_FP32.atol,
        rtol=_REDUCTION_FP32.rtol,
    )
    # Direct hidden/weight gradients are BF16 casts of the FP32 VJP; compare
    # to the independent FP64 oracle at the BF16 gradient tolerance row.
    bf16_tol = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="reduction", dtype="bfloat16"
    )
    torch.testing.assert_close(
        hidden.grad.double(), accuracy.d_hidden, atol=bf16_tol.atol, rtol=bf16_tol.rtol
    )
    torch.testing.assert_close(
        weight.grad.double(), accuracy.d_weight, atol=bf16_tol.atol, rtol=bf16_tol.rtol
    )
    # Logits also preserve autograd directly.
    logits_var = result.logits.detach().clone().requires_grad_(True)
    routed = router_topk(logits_var, contract)
    routed.weights.sum().backward()
    assert logits_var.grad is not None and bool(torch.isfinite(logits_var.grad).all())


def test_cpu_batch_chunk_permutation_and_padding_invariance_bitwise():
    contract = _contract(num_experts=17, top_k=5, hidden_size=8)
    generator = torch.Generator().manual_seed(53)
    logits = torch.randn(128, 17, generator=generator)
    full = router_topk(logits, contract)
    # Chunked execution preserves every logical row's bits.
    chunks = [router_topk(logits[start:end], contract) for start, end in ((0, 1), (1, 7), (7, 128))]
    chunk_ids = torch.cat([chunk.expert_ids for chunk in chunks], dim=0)
    chunk_weights = torch.cat([chunk.weights for chunk in chunks], dim=0)
    assert torch.equal(full.expert_ids, chunk_ids)
    assert torch.equal(_raw_bits(full.weights), _raw_bits(chunk_weights))
    # Permutation restores exactly under the inverse permutation.
    permutation = torch.randperm(128, generator=generator)
    inverse = torch.argsort(permutation)
    permuted = router_topk(logits[permutation], contract)
    assert torch.equal(permuted.expert_ids[inverse], full.expert_ids)
    assert torch.equal(_raw_bits(permuted.weights[inverse]), _raw_bits(full.weights))
    # Appended padding rows do not change valid rows.
    padding = torch.randn(37, 17, generator=generator) * 10.0
    padded = router_topk(torch.cat([logits, padding], dim=0), contract)
    assert torch.equal(padded.expert_ids[:128], full.expert_ids)
    assert torch.equal(_raw_bits(padded.weights[:128]), _raw_bits(full.weights))
    # Repeated logical tokens yield identical raw bits.
    repeated = logits[:3].repeat(4, 1)
    repeated_out = router_topk(repeated, contract)
    for index in range(4):
        assert torch.equal(
            _raw_bits(repeated_out.weights[index * 3 : index * 3 + 1]),
            _raw_bits(repeated_out.weights[:1]),
        )
    # Gradient of the gate weights is row-local and bitwise chunk/perm invariant.
    upstream = torch.randn(128, 5, generator=generator)
    logits_var = logits.clone().requires_grad_(True)
    router_topk(logits_var, contract).weights.backward(upstream)
    full_grad = logits_var.grad.clone()
    chunk_grads = []
    for start, end in ((0, 1), (1, 7), (7, 128)):
        chunk_var = logits[start:end].clone().requires_grad_(True)
        router_topk(chunk_var, contract).weights.backward(upstream[start:end])
        chunk_grads.append(chunk_var.grad)
    assert torch.equal(_raw_bits(full_grad), _raw_bits(torch.cat(chunk_grads, dim=0)))
    perm_var = logits[permutation].clone().requires_grad_(True)
    router_topk(perm_var, contract).weights.backward(upstream[permutation])
    assert torch.equal(_raw_bits(perm_var.grad[inverse]), _raw_bits(full_grad))


def test_empty_and_invalid_inputs():
    contract = _contract(num_experts=6, top_k=2, hidden_size=8)
    empty_logits = torch.empty(0, 6, dtype=torch.float32)
    routed = router_topk(empty_logits, contract)
    assert tuple(routed.expert_ids.shape) == (0, 2)
    assert tuple(routed.weights.shape) == (0, 2)
    assert routed.expert_ids.dtype is torch.int64 and routed.weights.dtype is torch.float32
    empty_hidden = torch.empty(0, 8, dtype=torch.bfloat16)
    weight = torch.randn(6, 8, dtype=torch.bfloat16)
    result = router_forward(empty_hidden, weight, contract)
    assert tuple(result.logits.shape) == (0, 6)
    assert tuple(result.expert_ids.shape) == (0, 2)
    assert tuple(result.weights.shape) == (0, 2)
    assert tuple(router_logits(empty_hidden, weight, contract).shape) == (0, 6)
    logits = torch.randn(2, 6)
    for bad in (float("nan"), float("inf"), -float("inf")):
        logits[0, 0] = bad
        with pytest.raises(MoEContractError, match="finite"):
            router_topk(logits, contract)
    logits[0, 0] = 0.0
    with pytest.raises(ValueError):
        router_topk(torch.randn(2, 5), contract)
    with pytest.raises(TypeError):
        router_topk(logits.to(torch.float64), contract)
    with pytest.raises(ValueError):
        router_topk(torch.randn(2, 6).unsqueeze(0), contract)
    with pytest.raises(ValueError):
        router_forward(torch.randn(2, 7), weight, contract)
    with pytest.raises(TypeError):
        router_forward(torch.randn(2, 8).float(), weight, contract)
    with pytest.raises(MoEContractError):
        router_forward(
            torch.randn(2, 8, dtype=torch.bfloat16),
            weight,
            _contract(num_experts=6, top_k=2, hidden_size=8, input_dtype="bfloat16"),
        )


def test_contract_none_infers_expert_count_and_validates_types():
    logits = torch.randn(4, 13, generator=torch.Generator().manual_seed(77))
    contract = _contract(num_experts=13, top_k=8, hidden_size=2048)
    routed = router_topk(logits)
    expected = route_fixed_tree(contract, logits)
    assert torch.equal(routed.expert_ids, expected.expert_ids)
    assert torch.equal(_raw_bits(routed.weights), _raw_bits(expected.weights))
    # Fewer experts than the pinned default top_k=8 fails clearly in the contract.
    with pytest.raises(MoEContractError):
        router_topk(torch.randn(2, 6))
    # Non-tensor logits are rejected even when a contract is supplied.
    with pytest.raises(TypeError):
        router_topk(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        router_topk(object(), contract)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        router_topk(torch.randn(2, 3, 13), contract)


def test_operator_check_rejects_wrong_int_ids_and_dtype():
    from rl_engine.kernels.ops.pytorch.moe.router import NativeRouterOp
    from rl_engine.validation.operators.op_checks import (
        CandidateSpec,
        OperatorCase,
        run_operator_suite,
    )
    from rl_engine.validation.operators.operator_specs import OP_SPECS

    assert OP_SPECS["router"].gold_path.endswith("NativeRouterOp")
    contract = _contract(num_experts=256, top_k=3, hidden_size=8, input_dtype="float32")
    hidden = torch.zeros(1, 8, dtype=torch.bfloat16)
    hidden[0, :3] = 1.0
    weight = torch.zeros(256, 8, dtype=torch.bfloat16)
    for offset, expert in enumerate((100, 101, 102)):
        weight[expert, offset] = 1.0
    gold_op = NativeRouterOp()
    gold_ids, gold_weights = gold_op.forward_fp32(hidden, weight, contract)

    def wrong_ids_candidate(hidden, weight, contract=None):
        ids = torch.tensor([[101, 100, 102]], dtype=torch.int64)
        return ids, gold_weights

    def wrong_dtype_candidate(hidden, weight, contract=None):
        return gold_ids.to(torch.int32), gold_weights

    base_case = OperatorCase(
        name="router-exact-ids",
        op_class="reduction",
        dtype=torch.bfloat16,
        inputs={"hidden": hidden, "weight": weight, "contract": contract},
        gold_fn=gold_op.forward_fp32,
    )
    # 1 <= atol + rtol * 100 under the shared bf16 reduction row, so the old
    # float allclose comparison would have accepted this wrong ID.
    wrong_report = run_operator_suite(
        "router",
        candidates=[CandidateSpec(name="wrong-ids", fn=wrong_ids_candidate)],
        cases=[base_case],
    )
    assert not wrong_report.passed
    assert not wrong_report.candidates[0].cases[0].outputs[0].passed
    dtype_report = run_operator_suite(
        "router",
        candidates=[CandidateSpec(name="wrong-dtype", fn=wrong_dtype_candidate)],
        cases=[base_case],
    )
    assert not dtype_report.passed
    assert not dtype_report.candidates[0].cases[0].outputs[0].passed


def test_native_router_op_is_independent_cpu_reference(monkeypatch):
    import rl_engine.ops.moe.router as public_router
    from rl_engine.kernels.ops.pytorch.moe.router import NativeRouterOp

    def fail_dispatch(*args, **kwargs):
        raise AssertionError("NativeRouterOp must not call device-dispatching router_forward")

    monkeypatch.setattr(public_router, "router_forward", fail_dispatch)
    contract = _contract(num_experts=11, top_k=4, hidden_size=16)
    generator = torch.Generator().manual_seed(91)
    hidden = (torch.randn(3, 16, generator=generator) * 0.5).bfloat16()
    weight = (torch.randn(11, 16, generator=generator) * 0.2).bfloat16()
    ids, weights = NativeRouterOp().forward_fp32(hidden, weight, contract)
    reference = router_fixed_tree_reference(contract, hidden, weight)
    assert torch.equal(ids, reference.expert_ids)
    assert torch.equal(_raw_bits(weights), _raw_bits(reference.weights))


def test_router_registry_operator_spec_and_input_wiring():
    import argparse

    from rl_engine.kernels.ops.pytorch.moe.router import NativeRouterOp
    from rl_engine.runtime.registry import OpBackend, kernel_registry
    from rl_engine.validation.operators.op_checks import run_operator_suite
    from rl_engine.validation.operators.operator_inputs import operator_shape_name
    from rl_engine.validation.operators.operator_specs import (
        OP_SPECS,
        make_candidate,
        make_operator_case,
    )

    assert OP_SPECS["router"].candidate_paths["ascend"] == OpBackend.ASCEND_ROUTER.value
    assert isinstance(kernel_registry.get_op("router", device="cpu"), NativeRouterOp)
    args = argparse.Namespace(
        op="router",
        candidate="pytorch",
        arch_key=None,
        batch=1,
        seq=3,
        seed=19,
        input_mode="random",
        constant_value=0.25,
        token_value=0,
        normalized_dim=32,
        num_experts=12,
        top_k=3,
        k_dim=32,
        n_dim=12,
        theta=1.0e6,
        eps=1.0e-6,
        n_heads=2,
        head_dim=8,
        vocab=17,
    )
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    assert case.op_class == "reduction"
    assert operator_shape_name("router", args) == "1x3x32x12x3"
    report = run_operator_suite(
        "router", candidates=[make_candidate(args)], cases=[case], check_grad=False
    )
    assert report.passed
