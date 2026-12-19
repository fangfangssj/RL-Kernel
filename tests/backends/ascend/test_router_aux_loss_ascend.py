# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend router auxiliary loss, gradients and boundary verification."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rl_engine.backends.ascend.moe import router_aux_loss as aux_backend
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_numerical import MoEContractError, MoENumericalContract
from rl_engine.contracts.operators.router_aux_loss import (
    QWEN3_ROUTER_AUX_LOSS_COEF,
    ROUTER_AUX_LOSS_CONTRACT_ID,
    AuxLossConfig,
    qwen3_router_aux_loss_config,
)
from rl_engine.ops.moe.router import qwen3_router_contract, router_forward, router_topk
from rl_engine.ops.moe.router_aux_loss import (
    SingleDeviceRouterAuxLossReducer,
    combine_router_aux_loss_partials,
    router_aux_loss,
)
from rl_engine.reference.moe_numerical.router import (
    route_gradient_accuracy_reference,
    router_gradient_accuracy_reference,
)
from rl_engine.reference.moe_numerical.router_aux_loss import (
    router_aux_loss_accuracy_reference,
    router_aux_loss_full_router_accuracy_reference,
)

# Tolerance status is contract_pending (ws1.json has no router/aux-loss row).
# Use the shared reduction tolerances until router-specific rows are available.
_CONTRACT = load_contract()
_FWD_FP32 = resolve_tolerance(
    _CONTRACT,
    judgment="forward_accuracy",
    op_class="reduction",
    dtype="float32",
    backend_profile="ascend_bf16",
)
_GRAD_FP32 = resolve_tolerance(
    _CONTRACT,
    judgment="gradient_accuracy",
    op_class="reduction",
    dtype="float32",
    backend_profile="ascend_bf16",
)
_GRAD_BF16 = resolve_tolerance(
    _CONTRACT,
    judgment="gradient_accuracy",
    op_class="reduction",
    dtype="bfloat16",
    backend_profile="ascend_bf16",
)


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_aux_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine import _C_npu
    except Exception:
        return False
    names = (
        "router_aux_loss_forward",
        "router_aux_loss_backward",
        "router_topk_forward",
        "router_topk_backward",
        "det_gemm_rowwise_ascend_fwd_fp32",
    )
    return _C_npu is not None and all(hasattr(_C_npu, name) for name in names)


requires_aux = pytest.mark.skipif(
    not _ascend_aux_available(),
    reason="Ascend router aux kernels are not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _contract(
    *,
    hidden_size: int = 2048,
    num_experts: int = 256,
    top_k: int = 8,
    input_dtype: str = "float32",
) -> MoENumericalContract:
    return MoENumericalContract(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        input_dtype=input_dtype,
        output_dtype="bfloat16",
    )


def _config(coefficient: float = QWEN3_ROUTER_AUX_LOSS_COEF) -> AuxLossConfig:
    return qwen3_router_aux_loss_config(enabled=True, coefficient=coefficient)


def _cpu_randn(shape: tuple[int, ...], seed: int, dtype: torch.dtype = torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)


def _to_npu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to("npu")


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype is torch.float32:
        return tensor.view(torch.int32)
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.view(torch.int16)
    if tensor.dtype is torch.int64:
        return tensor
    raise TypeError(f"unsupported bit-view dtype {tensor.dtype}")


def _bit_stats(lhs: torch.Tensor, rhs: torch.Tensor) -> dict[str, Any]:
    left, right = _raw_bits(lhs), _raw_bits(rhs)
    assert left.shape == right.shape, (tuple(left.shape), tuple(right.shape))
    mismatch = left != right
    count = int(mismatch.sum().item())
    first = mismatch.reshape(-1).nonzero()[0].tolist() if count else None
    max_abs = 0.0
    if count and lhs.is_floating_point():
        diff = (lhs.detach().cpu().float() - rhs.detach().cpu().float()).abs()
        finite = diff[torch.isfinite(diff)]
        max_abs = float(finite.max().item()) if finite.numel() else float("inf")
    return {"total": int(left.numel()), "mismatch": count, "max_abs": max_abs, "first": first}


def _assert_close(actual: torch.Tensor, reference: torch.Tensor, tol: Any) -> None:
    torch.testing.assert_close(
        actual.detach().cpu().double(),
        reference.detach().cpu().double(),
        atol=tol.atol,
        rtol=tol.rtol,
    )


@requires_aux
@pytest.mark.parametrize("tokens", [1, 7, 128, 8, 59])
def test_target_aux_loss_and_all_gradient_paths(tokens):
    contract = qwen3_router_contract()
    config = _config()
    hidden_cpu = (_cpu_randn((tokens, 2048), 100 + tokens) * 0.5).bfloat16()
    weight_cpu = (_cpu_randn((256, 2048), 200 + tokens) * 0.02).bfloat16()
    gate_upstream = _cpu_randn((tokens, 8), 300 + tokens)

    # Full router forward on NPU.
    hidden = _to_npu(hidden_cpu)
    weight = _to_npu(weight_cpu)
    routed = router_forward(hidden, weight, contract)
    torch.npu.synchronize()
    ids = routed.expert_ids.cpu()
    logits_cpu = routed.logits.cpu()

    # Main gate-weight path: dLogits from normalized selected weights.
    logits_main = routed.logits.detach().clone().requires_grad_(True)
    main_route = router_topk(logits_main, contract)
    (main_route.weights * _to_npu(gate_upstream)).sum().backward()
    d_logits_main = logits_main.grad.cpu()
    main_oracle = route_gradient_accuracy_reference(contract, logits_cpu, ids, gate_upstream)
    _assert_close(d_logits_main, main_oracle, _GRAD_FP32)

    # Auxiliary loss: separate VJP from the main gate-weight path.
    logits_aux = routed.logits.detach().clone().requires_grad_(True)
    aux = router_aux_loss(logits_aux, routed.expert_ids, config=config, contract=contract)
    aux.loss.backward()
    torch.npu.synchronize()
    d_logits_aux = logits_aux.grad.cpu()
    aux_oracle = router_aux_loss_accuracy_reference(contract, logits_cpu, ids, config=config)
    _assert_close(aux.loss, aux_oracle.loss, _FWD_FP32)
    _assert_close(aux.raw_loss, aux_oracle.raw_loss, _FWD_FP32)
    assert torch.equal(aux.counts.cpu(), aux_oracle.counts)
    _assert_close(aux.probability_sums, aux_oracle.probability_sums, _FWD_FP32)
    _assert_close(aux.mean_probabilities, aux_oracle.mean_probabilities, _FWD_FP32)
    _assert_close(aux.g_coefficients, aux_oracle.g_coefficients, _FWD_FP32)
    _assert_close(d_logits_aux, aux_oracle.d_logits, _GRAD_FP32)

    # Aux-only gradients through the full router projection.
    hidden_aux = _to_npu(hidden_cpu).requires_grad_(True)
    weight_aux = _to_npu(weight_cpu).requires_grad_(True)
    full_aux = router_forward(hidden_aux, weight_aux, contract)
    aux_full = router_aux_loss(
        full_aux.logits, full_aux.expert_ids, config=config, contract=contract
    )
    aux_full.loss.backward()
    torch.npu.synchronize()
    full_oracle = router_aux_loss_full_router_accuracy_reference(
        contract, hidden_cpu, weight_cpu, config=config
    )
    assert torch.equal(full_aux.expert_ids.cpu(), full_oracle.expert_ids)
    _assert_close(hidden_aux.grad, full_oracle.d_hidden, _GRAD_BF16)
    _assert_close(weight_aux.grad, full_oracle.d_weight, _GRAD_BF16)

    # Main gate-weight gradients through the projection.
    hidden_main = _to_npu(hidden_cpu).requires_grad_(True)
    weight_main = _to_npu(weight_cpu).requires_grad_(True)
    full_main = router_forward(hidden_main, weight_main, contract)
    (full_main.weights * _to_npu(gate_upstream)).sum().backward()
    torch.npu.synchronize()
    main_full_oracle = router_gradient_accuracy_reference(
        contract, hidden_cpu, weight_cpu, ids, gate_upstream
    )
    _assert_close(hidden_main.grad, main_full_oracle.d_hidden, _GRAD_BF16)
    _assert_close(weight_main.grad, main_full_oracle.d_weight, _GRAD_BF16)

    # Combined objective: combined dLogits is main + aux in the fixed order.
    logits_both = routed.logits.detach().clone().requires_grad_(True)
    route_both = router_topk(logits_both, contract)
    aux_both = router_aux_loss(logits_both, route_both.expert_ids, config=config, contract=contract)
    total = (route_both.weights * _to_npu(gate_upstream)).sum() + aux_both.loss
    total.backward()
    torch.npu.synchronize()
    combined_oracle = main_oracle + aux_oracle.d_logits
    _assert_close(logits_both.grad, combined_oracle, _GRAD_FP32)
    assert _bit_stats(logits_both.grad.cpu(), d_logits_main + d_logits_aux)["mismatch"] == 0

    # Combined gradients through the projection.
    hidden_both = _to_npu(hidden_cpu).requires_grad_(True)
    weight_both = _to_npu(weight_cpu).requires_grad_(True)
    full_both = router_forward(hidden_both, weight_both, contract)
    aux_router = router_aux_loss(
        full_both.logits, full_both.expert_ids, config=config, contract=contract
    )
    total_full = (full_both.weights * _to_npu(gate_upstream)).sum() + aux_router.loss
    total_full.backward()
    torch.npu.synchronize()
    combined_d_logits = main_oracle + aux_oracle.d_logits
    combined_d_hidden = combined_d_logits @ weight_cpu.double()
    combined_d_weight = combined_d_logits.t() @ hidden_cpu.double()
    _assert_close(hidden_both.grad, combined_d_hidden, _GRAD_BF16)
    _assert_close(weight_both.grad, combined_d_weight, _GRAD_BF16)


@requires_aux
def test_repeated_runs_raw_bit_determinism():
    contract = qwen3_router_contract()
    config = _config()
    tokens = 128
    logits_cpu = _cpu_randn((tokens, 256), 501)
    ids_cpu = torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :8]
    upstream = torch.full((), 1.0, device="npu")

    def run():
        logits = _to_npu(logits_cpu).requires_grad_(True)
        result = router_aux_loss(logits, _to_npu(ids_cpu), config=config, contract=contract)
        grad = torch.autograd.grad(result.loss, logits, upstream)[0]
        torch.npu.synchronize()
        return result, grad

    baseline, grad_base = run()
    for _ in range(10):
        current, grad = run()
        assert _bit_stats(baseline.loss, current.loss)["mismatch"] == 0
        assert _bit_stats(baseline.raw_loss, current.raw_loss)["mismatch"] == 0
        assert torch.equal(baseline.counts.cpu(), current.counts.cpu())
        assert _bit_stats(baseline.probability_sums, current.probability_sums)["mismatch"] == 0
        assert _bit_stats(baseline.mean_probabilities, current.mean_probabilities)["mismatch"] == 0
        assert _bit_stats(baseline.g_coefficients, current.g_coefficients)["mismatch"] == 0
        assert _bit_stats(grad_base, grad)["mismatch"] == 0


@requires_aux
def test_chunk_mask_padding_permutation_and_layout_invariance():
    contract = qwen3_router_contract()
    config = _config()
    tokens = 128
    logits_cpu = _cpu_randn((tokens, 256), 601)
    ids_cpu = torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :8]
    logical_ids = torch.arange(tokens, dtype=torch.int64) * 5 + 3
    upstream = torch.full((), 1.25, device="npu")

    def run(
        logits_t,
        ids_t,
        *,
        mask=None,
        logical=None,
        chunk_rows=None,
    ):
        logits = logits_t.detach().requires_grad_(True)
        result = router_aux_loss(
            logits,
            ids_t,
            config=config,
            contract=contract,
            valid_mask=mask,
            logical_ids=logical,
            chunk_rows=chunk_rows,
        )
        grad = torch.autograd.grad(result.loss, logits, upstream)[0]
        torch.npu.synchronize()
        return result, grad.cpu()

    baseline, grad_base = run(_to_npu(logits_cpu), _to_npu(ids_cpu))
    for chunk_rows in (1, 7, 120):
        current, grad = run(_to_npu(logits_cpu), _to_npu(ids_cpu), chunk_rows=chunk_rows)
        assert _bit_stats(baseline.loss, current.loss)["mismatch"] == 0
        assert _bit_stats(baseline.raw_loss, current.raw_loss)["mismatch"] == 0
        assert torch.equal(baseline.counts.cpu(), current.counts.cpu())
        assert _bit_stats(baseline.probability_sums, current.probability_sums)["mismatch"] == 0
        assert _bit_stats(baseline.mean_probabilities, current.mean_probabilities)["mismatch"] == 0
        assert _bit_stats(baseline.g_coefficients, current.g_coefficients)["mismatch"] == 0
        assert _bit_stats(grad_base, grad)["mismatch"] == 0

    # Non-contiguous strided view with the same logical values.
    storage = torch.empty((tokens, 257))
    view = storage[:, :256]
    view.copy_(logits_cpu)
    storage_npu = _to_npu(storage)
    strided, grad_strided = run(storage_npu[:, :256], _to_npu(ids_cpu))
    assert _bit_stats(baseline.loss, strided.loss)["mismatch"] == 0
    assert _bit_stats(grad_base, grad_strided)["mismatch"] == 0

    # Permutation restored by logical token IDs.
    permutation = torch.randperm(tokens, generator=torch.Generator().manual_seed(602))
    inverse = torch.argsort(permutation)
    permuted, grad_perm = run(
        _to_npu(logits_cpu[permutation]),
        _to_npu(ids_cpu[permutation]),
        logical=_to_npu(logical_ids[permutation]),
    )
    assert _bit_stats(baseline.loss, permuted.loss)["mismatch"] == 0
    assert torch.equal(permuted.counts.cpu(), baseline.counts.cpu())
    assert _bit_stats(baseline.probability_sums, permuted.probability_sums)["mismatch"] == 0
    assert _bit_stats(grad_perm[inverse], grad_base)["mismatch"] == 0

    # Masked padding with non-finite excluded rows and canonical logical order.
    pad_rows = 37
    invalid_logits = torch.full((pad_rows, 256), float("nan"))
    invalid_logits[1] = float("inf")
    mixed_logits = torch.cat([invalid_logits, logits_cpu], dim=0)
    mixed_ids = torch.cat(
        [
            torch.full((pad_rows, 8), -1, dtype=torch.int64),
            ids_cpu,
        ],
        dim=0,
    )
    mixed_mask = torch.zeros(tokens + pad_rows, dtype=torch.bool)
    mixed_mask[pad_rows:] = True
    mixed_logical = torch.cat([torch.full((pad_rows,), 10**9), logical_ids], dim=0)
    masked, grad_masked = run(
        _to_npu(mixed_logits),
        _to_npu(mixed_ids),
        mask=_to_npu(mixed_mask),
        logical=_to_npu(mixed_logical),
    )
    assert _bit_stats(baseline.loss, masked.loss)["mismatch"] == 0
    assert _bit_stats(baseline.raw_loss, masked.raw_loss)["mismatch"] == 0
    assert torch.equal(baseline.counts.cpu(), masked.counts.cpu())
    assert _bit_stats(baseline.probability_sums, masked.probability_sums)["mismatch"] == 0
    assert _bit_stats(baseline.mean_probabilities, masked.mean_probabilities)["mismatch"] == 0
    assert _bit_stats(baseline.g_coefficients, masked.g_coefficients)["mismatch"] == 0
    assert _bit_stats(grad_base, grad_masked[pad_rows:])["mismatch"] == 0
    assert bool((grad_masked[:pad_rows] == 0).all())

    # Auto selection with masked invalid rows also ignores non-finite padding.
    auto_logits = mixed_logits.clone()
    auto_logits[pad_rows:] = logits_cpu
    auto_mask = mixed_mask
    auto_logical = mixed_logical
    logits_var = _to_npu(auto_logits).requires_grad_(True)
    auto_result = router_aux_loss(
        logits_var,
        None,
        config=config,
        contract=contract,
        valid_mask=_to_npu(auto_mask),
        logical_ids=_to_npu(auto_logical),
    )
    auto_result.loss.backward(upstream)
    torch.npu.synchronize()
    assert torch.equal(auto_result.expert_ids.cpu()[pad_rows:], ids_cpu)
    assert bool((auto_result.expert_ids.cpu()[:pad_rows] == -1).all())
    assert _bit_stats(baseline.loss, auto_result.loss)["mismatch"] == 0
    assert _bit_stats(grad_base, logits_var.grad.cpu()[pad_rows:])["mismatch"] == 0
    assert bool((logits_var.grad.cpu()[:pad_rows] == 0).all())


@requires_aux
def test_topk_boundary_extreme_and_discontinuity_on_npu():
    contract = _contract(hidden_size=8, num_experts=16, top_k=4)
    config = _config(coefficient=0.5)
    logits_cpu = torch.tensor(
        [
            [0.0] * 16,
            [5.0, 4.0, 4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [torch.finfo(torch.float32).max] + [-torch.finfo(torch.float32).max] * 15,
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        ]
    )
    logits = _to_npu(logits_cpu)
    routed = router_topk(logits, contract)
    torch.npu.synchronize()
    assert routed.expert_ids.cpu()[0].tolist() == [0, 1, 2, 3]
    # Tie across the 4th/5th slot chooses smaller ids.
    assert routed.expert_ids.cpu()[1].tolist() == [0, 1, 2, 3]
    assert routed.expert_ids.cpu()[2].tolist() == [0, 1, 2, 3]
    assert routed.expert_ids.cpu()[3].tolist() == [0, 1, 2, 3]
    aux = router_aux_loss(logits, None, config=config, contract=contract)
    torch.npu.synchronize()
    # Independent check of the aux kernel's own SelectTopK (not aux.expert_ids
    # fed back into the oracle): exact expected IDs and FP64 selection.
    assert aux.expert_ids.cpu().tolist() == [[0, 1, 2, 3]] * 4
    oracle = router_aux_loss_accuracy_reference(contract, logits_cpu, None, config=config)
    assert torch.equal(aux.expert_ids.cpu(), oracle.expert_ids)
    _assert_close(aux.loss, oracle.loss, _FWD_FP32)
    _assert_close(aux.raw_loss, oracle.raw_loss, _FWD_FP32)
    torch.testing.assert_close(aux.counts.cpu(), oracle.counts)

    # Near-boundary selection flip and piecewise gradient discontinuity.
    below = torch.tensor([[5.0, 4.0, 4.0, 4.0, 4.0, 4.0] + [0.0] * 10])
    above = below.clone()
    above[0, 4] = 4.5
    ids_below = router_topk(_to_npu(below), contract).expert_ids.cpu()
    ids_above = router_topk(_to_npu(above), contract).expert_ids.cpu()
    assert ids_below.tolist() == [[0, 1, 2, 3]]
    assert ids_above.tolist() == [[0, 4, 1, 2]]
    logits_b = _to_npu(below).requires_grad_(True)
    logits_a = _to_npu(above).requires_grad_(True)
    result_b = router_aux_loss(logits_b, None, config=config, contract=contract)
    result_a = router_aux_loss(logits_a, None, config=config, contract=contract)
    result_b.loss.backward()
    result_a.loss.backward()
    torch.npu.synchronize()
    assert _bit_stats(result_a.loss, result_b.loss)["mismatch"] > 0
    assert not torch.equal(logits_a.grad.cpu(), logits_b.grad.cpu())
    assert result_b.expert_ids.cpu().tolist() == ids_below.tolist()
    assert result_a.expert_ids.cpu().tolist() == ids_above.tolist()
    for logits_c, ids_c, grad, aux_ids in (
        (below, ids_below, logits_b.grad.cpu(), result_b.expert_ids.cpu()),
        (above, ids_above, logits_a.grad.cpu(), result_a.expert_ids.cpu()),
    ):
        select_oracle = router_aux_loss_accuracy_reference(contract, logits_c, None, config=config)
        assert torch.equal(aux_ids, select_oracle.expert_ids)
        assert torch.equal(aux_ids, ids_c)
        side_oracle = router_aux_loss_accuracy_reference(contract, logits_c, ids_c, config=config)
        _assert_close(grad, side_oracle.d_logits, _GRAD_FP32)


@requires_aux
def test_empty_all_masked_invalid_and_nonfinite_policy():
    contract = qwen3_router_contract()
    config = _config()
    # T=0 with gradients.
    empty = _to_npu(torch.empty(0, 256, dtype=torch.float32)).requires_grad_(True)
    result = router_aux_loss(empty, None, config=config, contract=contract)
    result.loss.backward()
    torch.npu.synchronize()
    assert result.valid_tokens == 0
    assert float(result.loss.detach().cpu()) == 0.0
    assert tuple(empty.grad.cpu().shape) == (0, 256)
    assert tuple(result.counts.cpu().shape) == (256,)
    assert bool((result.counts.cpu() == 0).all())
    # All masked nonempty rows.
    logits_cpu = _cpu_randn((5, 256), 701)
    mask_cpu = torch.zeros(5, dtype=torch.bool)
    logits = _to_npu(logits_cpu).requires_grad_(True)
    masked = router_aux_loss(
        logits, None, config=config, contract=contract, valid_mask=_to_npu(mask_cpu)
    )
    masked.loss.backward()
    torch.npu.synchronize()
    assert masked.valid_tokens == 0
    assert float(masked.loss.detach().cpu()) == 0.0
    assert bool((masked.counts.cpu() == 0).all())
    assert bool((logits.grad.cpu() == 0).all())
    # T=0 and all-masked with valid_mask + logical_ids (empty order path).
    empty_masked = router_aux_loss(
        _to_npu(torch.empty(0, 256)),
        None,
        config=config,
        contract=contract,
        valid_mask=_to_npu(torch.empty(0, dtype=torch.bool)),
        logical_ids=_to_npu(torch.empty(0, dtype=torch.int64)),
    )
    torch.npu.synchronize()
    assert empty_masked.valid_tokens == 0
    assert float(empty_masked.loss.detach().cpu()) == 0.0
    masked_logical = router_aux_loss(
        _to_npu(logits_cpu),
        None,
        config=config,
        contract=contract,
        valid_mask=_to_npu(mask_cpu),
        logical_ids=_to_npu(torch.arange(5, dtype=torch.int64)),
    )
    torch.npu.synchronize()
    assert masked_logical.valid_tokens == 0
    assert float(masked_logical.loss.detach().cpu()) == 0.0
    assert bool((masked_logical.counts.cpu() == 0).all())

    ids = _to_npu(torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :8])
    # Metadata validation.
    with pytest.raises(ValueError):
        router_aux_loss(_to_npu(torch.randn(2, 255)), ids[:2], config=config, contract=contract)
    with pytest.raises(TypeError):
        router_aux_loss(
            _to_npu(torch.randn(2, 256, dtype=torch.float64)),
            ids[:2],
            config=config,
            contract=contract,
        )
    with pytest.raises(ValueError):
        router_aux_loss(_to_npu(torch.randn(2, 256)), ids[:2, :4], config=config, contract=contract)
    with pytest.raises(TypeError):
        router_aux_loss(
            _to_npu(torch.randn(2, 256)), ids[:2].to(torch.int32), config=config, contract=contract
        )
    with pytest.raises(ValueError):
        router_aux_loss(
            _to_npu(torch.randn(2, 256)),
            ids[:2],
            config=config,
            contract=contract,
            valid_mask=_to_npu(torch.ones(3, dtype=torch.bool)),
        )
    with pytest.raises(ValueError):
        router_aux_loss(
            _to_npu(torch.randn(2, 256)), ids[:2], config=config, contract=contract, chunk_rows=0
        )
    with pytest.raises(RuntimeError):
        aux_backend.router_aux_loss_ascend(
            torch.randn(2, 256), ids[:2].cpu(), contract, config, None, None, None
        )
    # Out-of-range supplied ids on NPU produce a visible non-finite result.
    bad_ids = ids[:2].cpu().clone()
    bad_ids[0, 0] = 999
    out_of_range = router_aux_loss(
        _to_npu(logits_cpu[:2]), _to_npu(bad_ids), config=config, contract=contract
    )
    torch.npu.synchronize()
    assert not torch.isfinite(out_of_range.loss.detach().cpu())
    assert not bool(torch.isfinite(out_of_range.g_coefficients.cpu()).all())


@requires_aux
def test_kernel_path_provenance_and_cross_rank_partial_stats():
    contract = _contract(hidden_size=8, num_experts=32, top_k=4)
    config = _config(coefficient=0.25)
    logits_cpu = _cpu_randn((7, 32), 801)
    ids_cpu = torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :4]
    real = aux_backend._C_npu

    class Recorder:
        def __init__(self, target: Any):
            self.target = target
            self.calls: dict[str, int] = {}

        def __getattr__(self, name: str):
            attr = getattr(self.target, name)
            if not callable(attr):
                return attr

            def wrapped(*args: Any, **kwargs: Any):
                self.calls[name] = self.calls.get(name, 0) + 1
                return attr(*args, **kwargs)

            return wrapped

    recorder = Recorder(real)
    aux_backend._C_npu = recorder
    try:
        logits = _to_npu(logits_cpu)
        recorder.calls.clear()
        result = router_aux_loss(logits, _to_npu(ids_cpu), config=config, contract=contract)
        torch.npu.synchronize()
        assert recorder.calls.get("router_aux_loss_forward") == 1
        assert recorder.calls.get("router_aux_loss_backward", 0) == 0

        logits_g = logits.clone().requires_grad_(True)
        recorder.calls.clear()
        grad_result = router_aux_loss(logits_g, _to_npu(ids_cpu), config=config, contract=contract)
        grad_result.loss.backward()
        torch.npu.synchronize()
        assert recorder.calls.get("router_aux_loss_forward") == 1
        assert recorder.calls.get("router_aux_loss_backward") == 1

        # Chunked scheduling still uses the same extension path (host loops
        # row chunks inside the extension) and produces raw-bit equal output.
        chunked = router_aux_loss(
            logits, _to_npu(ids_cpu), config=config, contract=contract, chunk_rows=3
        )
        torch.npu.synchronize()
        assert _bit_stats(result.loss, chunked.loss)["mismatch"] == 0
        assert _bit_stats(result.probability_sums, chunked.probability_sums)["mismatch"] == 0
    finally:
        aux_backend._C_npu = real

    partial = result.partial_stats
    assert partial is not None
    assert tuple(partial.counts.shape) == (32,)
    # Pass result.partial_stats directly (no manual .cpu()): combine must move
    # device partial tensors to CPU deterministically.
    reducer = SingleDeviceRouterAuxLossReducer(contract, config)
    reduced = reducer.reduce(partial)
    assert _bit_stats(reduced.loss, result.loss.detach().cpu())["mismatch"] == 0
    assert torch.equal(reduced.counts, result.counts.detach().cpu())
    assert (
        _bit_stats(reduced.probability_sums, result.probability_sums.detach().cpu())["mismatch"]
        == 0
    )
    assert reduced.world_size == 1 and reduced.ranks == (0,)
    combined = combine_router_aux_loss_partials([partial], contract=contract, config=config)
    assert _bit_stats(combined.loss, reduced.loss)["mismatch"] == 0
    assert combined.contract_id == ROUTER_AUX_LOSS_CONTRACT_ID
    assert combined.profile_version == config.version
    from rl_engine.backends.ascend.moe.router_aux_loss import RouterAuxLossAscendOp
    from rl_engine.runtime.registry import KernelRegistry

    registry = KernelRegistry()
    registry_op = registry.get_op("router_aux_loss", device="npu")
    assert isinstance(registry_op, RouterAuxLossAscendOp)
    registry_loss = registry_op.forward(logits, _to_npu(ids_cpu), contract=contract, config=config)
    torch.npu.synchronize()
    assert _bit_stats(registry_loss, result.loss.detach().cpu())["mismatch"] == 0
    assert bool(torch.isfinite(registry_loss))


@requires_aux
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_aux_loss_bf16_fp16_logits_and_grad_dtype(dtype):
    input_dtype = "bfloat16" if dtype is torch.bfloat16 else "float16"
    contract = _contract(hidden_size=8, num_experts=32, top_k=4, input_dtype=input_dtype)
    config = _config(coefficient=0.25)
    logits_cpu = _cpu_randn((7, 32), 810, dtype)
    ids_cpu = torch.argsort(logits_cpu.float(), dim=1, descending=True, stable=True)[:, :4]
    logits = _to_npu(logits_cpu).requires_grad_(True)
    result = router_aux_loss(logits, _to_npu(ids_cpu), config=config, contract=contract)
    result.loss.backward()
    torch.npu.synchronize()
    oracle = router_aux_loss_accuracy_reference(contract, logits_cpu, ids_cpu, config=config)
    _assert_close(result.loss, oracle.loss, _FWD_FP32)
    _assert_close(result.raw_loss, oracle.raw_loss, _FWD_FP32)
    assert logits.grad.dtype is dtype
    grad_tol = resolve_tolerance(
        _CONTRACT,
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=input_dtype,
        backend_profile="ascend_bf16",
    )
    _assert_close(logits.grad, oracle.d_logits, grad_tol)


@requires_aux
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("experts", [8, 17, 24, 33, 256])
def test_bf16_fp16_logits_non_multiple_of_16_experts(dtype, experts):
    # Regression for Cast count alignment: 32 / sizeof(T) = 16 for 2-byte types.
    input_dtype = "bfloat16" if dtype is torch.bfloat16 else "float16"
    contract = _contract(
        hidden_size=8, num_experts=experts, top_k=min(4, experts), input_dtype=input_dtype
    )
    config = _config(coefficient=0.25)
    logits_cpu = _cpu_randn((3, experts), 910 + experts, dtype)
    logits = _to_npu(logits_cpu).requires_grad_(True)
    result = router_aux_loss(logits, None, config=config, contract=contract)
    result.loss.backward()
    torch.npu.synchronize()
    oracle = router_aux_loss_accuracy_reference(contract, logits_cpu, None, config=config)
    assert torch.equal(result.expert_ids.cpu(), oracle.expert_ids)
    assert torch.equal(result.counts.cpu(), oracle.counts)
    _assert_close(result.loss, oracle.loss, _FWD_FP32)
    _assert_close(result.raw_loss, oracle.raw_loss, _FWD_FP32)
    _assert_close(result.probability_sums, oracle.probability_sums, _FWD_FP32)
    grad_tol = resolve_tolerance(
        _CONTRACT,
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=input_dtype,
        backend_profile="ascend_bf16",
    )
    _assert_close(logits.grad, oracle.d_logits, grad_tol)


@requires_aux
def test_duplicate_expert_ids_and_logical_ids_policy():
    contract = _contract(hidden_size=8, num_experts=32, top_k=4)
    config = _config(coefficient=0.25)
    logits_cpu = _cpu_randn((4, 32), 920)
    ids_cpu = torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :4]
    dup_ids = ids_cpu.clone()
    dup_ids[0, 1] = dup_ids[0, 0]
    npu_result = router_aux_loss(
        _to_npu(logits_cpu), _to_npu(dup_ids), config=config, contract=contract
    )
    torch.npu.synchronize()
    assert not bool(torch.isfinite(npu_result.loss.detach().cpu()))
    assert not bool(torch.isfinite(npu_result.g_coefficients.cpu()).all())
    with pytest.raises(MoEContractError, match="distinct"):
        router_aux_loss(logits_cpu, dup_ids, config=config, contract=contract)
    logical = torch.arange(4, dtype=torch.int64)
    dup_logical = logical.clone()
    dup_logical[2] = dup_logical[0]
    with pytest.raises(MoEContractError, match="unique"):
        router_aux_loss(
            _to_npu(logits_cpu),
            _to_npu(ids_cpu),
            config=config,
            contract=contract,
            logical_ids=_to_npu(dup_logical),
        )
    with pytest.raises(MoEContractError, match="unique"):
        router_aux_loss(
            logits_cpu, ids_cpu, config=config, contract=contract, logical_ids=dup_logical
        )
    # Uniqueness is defined over valid rows only, as on CPU.
    mask = torch.tensor([True, True, True, False])
    masked_logical = logical.clone()
    masked_logical[3] = masked_logical[0]
    masked = router_aux_loss(
        _to_npu(logits_cpu),
        _to_npu(ids_cpu),
        config=config,
        contract=contract,
        valid_mask=_to_npu(mask),
        logical_ids=_to_npu(masked_logical),
    )
    torch.npu.synchronize()
    assert masked.valid_tokens == 3
    assert bool(torch.isfinite(masked.loss.detach().cpu()))


@requires_aux
def test_resource_limits_and_binding_contract():
    config = _config(coefficient=0.25)
    # Limit E=4096, K=1 runs on NPU and matches the FP64 oracle.
    contract_max_e = _contract(hidden_size=8, num_experts=4096, top_k=1)
    logits_cpu = _cpu_randn((1, 4096), 930)
    ids_cpu = torch.tensor([[7]], dtype=torch.int64)
    logits = _to_npu(logits_cpu).requires_grad_(True)
    result = router_aux_loss(logits, _to_npu(ids_cpu), config=config, contract=contract_max_e)
    result.loss.backward()
    torch.npu.synchronize()
    oracle = router_aux_loss_accuracy_reference(contract_max_e, logits_cpu, ids_cpu, config=config)
    _assert_close(result.loss, oracle.loss, _FWD_FP32)
    assert torch.equal(result.counts.cpu(), oracle.counts)
    _assert_close(logits.grad, oracle.d_logits, _GRAD_FP32)
    over_e = MoENumericalContract(
        num_experts=4097, top_k=1, hidden_size=8, input_dtype="float32", output_dtype="bfloat16"
    )
    with pytest.raises(MoEContractError, match="exceeds supported"):
        router_aux_loss(_to_npu(torch.randn(1, 4097)), None, config=config, contract=over_e)
    # Limit K=128 runs on NPU.
    contract_max_k = _contract(hidden_size=8, num_experts=128, top_k=128)
    logits_k = _cpu_randn((1, 128), 931)
    ids_k = torch.arange(128, dtype=torch.int64).unsqueeze(0)
    logits_kn = _to_npu(logits_k).requires_grad_(True)
    result_k = router_aux_loss(logits_kn, _to_npu(ids_k), config=config, contract=contract_max_k)
    result_k.loss.backward()
    torch.npu.synchronize()
    oracle_k = router_aux_loss_accuracy_reference(contract_max_k, logits_k, ids_k, config=config)
    _assert_close(result_k.loss, oracle_k.loss, _FWD_FP32)
    _assert_close(logits_kn.grad, oracle_k.d_logits, _GRAD_FP32)
    over_k = MoENumericalContract(
        num_experts=129, top_k=129, hidden_size=8, input_dtype="float32", output_dtype="bfloat16"
    )
    with pytest.raises(MoEContractError, match="exceeds supported"):
        router_aux_loss(_to_npu(torch.randn(1, 129)), None, config=config, contract=over_k)
    # Keyword-argument binding call and signature sync with _C_npu.pyi.
    real = aux_backend._C_npu
    kw_contract = _contract(hidden_size=8, num_experts=32, top_k=4)
    kw_logits_cpu = _cpu_randn((3, 32), 932)
    kw_ids_cpu = torch.argsort(kw_logits_cpu, dim=1, descending=True, stable=True)[:, :4]
    kw_logits = _to_npu(kw_logits_cpu).requires_grad_(True)
    outputs = real.router_aux_loss_forward(
        logits=kw_logits,
        coefficient=0.25,
        top_k=4,
        expert_ids=_to_npu(kw_ids_cpu),
        valid_mask=None,
        order=None,
        chunk_rows=0,
    )
    ids_out, loss, raw_loss, counts, prob_sums, mean_probs, g, probs = outputs
    reference = router_aux_loss(
        kw_logits.detach().clone(),
        _to_npu(kw_ids_cpu),
        config=config,
        contract=kw_contract,
    )
    torch.npu.synchronize()
    assert _bit_stats(loss, reference.loss)["mismatch"] == 0
    assert torch.equal(counts.cpu(), reference.counts.cpu())
    grad = real.router_aux_loss_backward(
        logits=kw_logits,
        probabilities=probs,
        g_coefficients=g,
        grad_loss=_to_npu(torch.full((), 1.0)),
        valid_mask=None,
        chunk_rows=0,
    )
    kw_logits_ref = _to_npu(kw_logits_cpu).requires_grad_(True)
    grad_reference = router_aux_loss(
        kw_logits_ref, _to_npu(kw_ids_cpu), config=config, contract=kw_contract
    )
    grad_reference.loss.backward()
    torch.npu.synchronize()
    assert _bit_stats(grad, kw_logits_ref.grad)["mismatch"] == 0


@requires_aux
def test_binding_rejects_invalid_order():
    real = aux_backend._C_npu
    logits_cpu = _cpu_randn((3, 32), 940)
    ids_cpu = torch.argsort(logits_cpu, dim=1, descending=True, stable=True)[:, :4]
    logits = _to_npu(logits_cpu)
    ids = _to_npu(ids_cpu)
    mask = _to_npu(torch.tensor([True, False, True]))
    with pytest.raises(RuntimeError, match="order entries must be in"):
        real.router_aux_loss_forward(
            logits=logits,
            coefficient=0.25,
            top_k=4,
            expert_ids=ids,
            valid_mask=mask,
            order=_to_npu(torch.tensor([0, 3], dtype=torch.int64)),
        )
    with pytest.raises(RuntimeError, match="order entries must be in"):
        real.router_aux_loss_forward(
            logits=logits,
            coefficient=0.25,
            top_k=4,
            expert_ids=ids,
            valid_mask=mask,
            order=_to_npu(torch.tensor([-1, 0], dtype=torch.int64)),
        )
    with pytest.raises(RuntimeError, match="unique"):
        real.router_aux_loss_forward(
            logits=logits,
            coefficient=0.25,
            top_k=4,
            expert_ids=ids,
            valid_mask=mask,
            order=_to_npu(torch.tensor([0, 0], dtype=torch.int64)),
        )
    with pytest.raises(RuntimeError, match="valid_mask"):
        real.router_aux_loss_forward(
            logits=logits,
            coefficient=0.25,
            top_k=4,
            expert_ids=ids,
            valid_mask=mask,
            order=_to_npu(torch.tensor([0, 1], dtype=torch.int64)),
        )
    for valid_mask, subset in ((mask, [0]), (mask, []), (None, [2, 0]), (None, [])):
        with pytest.raises(RuntimeError, match="cover every valid row"):
            real.router_aux_loss_forward(
                logits=logits,
                coefficient=0.25,
                top_k=4,
                expert_ids=ids,
                valid_mask=valid_mask,
                order=_to_npu(torch.tensor(subset, dtype=torch.int64)),
            )
    # Valid order [2, 0] visits masked-valid rows in canonical order.
    contract = _contract(hidden_size=8, num_experts=32, top_k=4)
    config = _config(coefficient=0.25)
    outputs = real.router_aux_loss_forward(
        logits=logits,
        coefficient=0.25,
        top_k=4,
        expert_ids=ids,
        valid_mask=mask,
        order=_to_npu(torch.tensor([2, 0], dtype=torch.int64)),
    )
    torch.npu.synchronize()
    oracle = router_aux_loss_accuracy_reference(
        contract, logits_cpu, ids_cpu, config=config, valid_mask=torch.tensor([True, False, True])
    )
    assert torch.equal(outputs[3].cpu(), oracle.counts)
    _assert_close(outputs[1], oracle.loss, _FWD_FP32)


@requires_aux
def test_first_order_only_rejects_create_graph_on_npu():
    contract = _contract(hidden_size=8, num_experts=32, top_k=4)
    config = _config(coefficient=0.25)
    logits = _to_npu(_cpu_randn((2, 32), 950)).requires_grad_(True)
    result = router_aux_loss(logits, None, config=config, contract=contract)
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(result.loss, logits, create_graph=True)
    logits2 = _to_npu(_cpu_randn((2, 32), 951)).requires_grad_(True)
    result2 = router_aux_loss(logits2, None, config=config, contract=contract)
    with pytest.raises(RuntimeError, match="first-order"):
        result2.loss.backward(create_graph=True)


@requires_aux
@pytest.mark.parametrize("value", [float("-inf"), float("inf"), float("nan")])
@pytest.mark.parametrize("supply_ids", [False, True])
def test_nonfinite_logit_visibility_and_mask(value, supply_ids):
    contract = _contract(hidden_size=8, num_experts=256, top_k=8)
    config = _config(coefficient=0.25)
    cpu = torch.zeros(2, 256)
    cpu[0, -1] = value
    ids = torch.arange(8).repeat(2, 1) if supply_ids else None
    with pytest.raises(MoEContractError, match="finite"):
        router_aux_loss(cpu, ids, config=config, contract=contract)

    logits = _to_npu(cpu).requires_grad_(True)
    ids_npu = _to_npu(ids) if supply_ids else None
    result = router_aux_loss(logits, ids_npu, config=config, contract=contract)
    grad = torch.autograd.grad(result.loss, logits)[0]
    assert not torch.isfinite(result.loss.detach().cpu())
    assert not torch.isfinite(grad[0].cpu()).all()

    masked = router_aux_loss(
        logits,
        ids_npu,
        config=config,
        contract=contract,
        valid_mask=_to_npu(torch.tensor([False, True])),
    )
    grad = torch.autograd.grad(masked.loss, logits)[0].cpu()
    assert masked.loss.detach().cpu().item() == 2.0
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[0]) == 0


@pytest.mark.skipif(not _npu_available(), reason="requires an NPU")
def test_native_aux_fallback_without_extension(monkeypatch):
    from rl_engine.kernels.ops.pytorch.moe.router_aux_loss import NativeRouterAuxLossOp
    from rl_engine.runtime.registry import KernelRegistry

    monkeypatch.setattr(aux_backend, "_C_npu", None)
    op = KernelRegistry().get_op("router_aux_loss", device="npu")
    assert isinstance(op, NativeRouterAuxLossOp)
    contract = _contract(hidden_size=8, num_experts=17, top_k=4)
    config = _config(coefficient=0.25)
    cpu = _cpu_randn((5, 17), 2420)
    ids = cpu.argsort(dim=1, descending=True)[:, :4]
    mask = torch.tensor([True, False, True, True, False])
    keys = torch.tensor([2, 1, 0, 1, 0])
    oracle = router_aux_loss_accuracy_reference(
        contract, cpu, ids, config=config, valid_mask=mask, logical_ids=keys
    )
    logits = _to_npu(cpu).requires_grad_(True)
    result = op(
        logits,
        _to_npu(ids),
        config=config,
        contract=contract,
        valid_mask=_to_npu(mask),
        logical_ids=_to_npu(keys),
        chunk_rows=2,
    )
    assert result.execution["backend"] == "pytorch_cpu_fixed_tree"
    assert result.valid_tokens == 3
    for tensor in (
        result.loss,
        result.raw_loss,
        result.expert_ids,
        result.counts,
        result.mean_probabilities,
        result.probability_sums,
        result.g_coefficients,
        result.partial_stats.counts,
        result.partial_stats.probability_sums,
    ):
        assert tensor.device == logits.device
    assert torch.equal(result.counts.cpu(), oracle.counts)
    _assert_close(result.loss, oracle.loss, _FWD_FP32)
    _assert_close(torch.autograd.grad(result.loss, logits)[0], oracle.d_logits, _GRAD_FP32)
    assert op(logits, contract=contract).loss is None


@requires_aux
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("masked", [False, True])
def test_unaligned_aux_backward_repeat_with_nonunit_upstream(dtype, masked):
    contract = _contract(
        hidden_size=8, num_experts=17, top_k=4, input_dtype=str(dtype).split(".")[-1]
    )
    config = _config(coefficient=0.25)
    cpu = _cpu_randn((133, 17), 2430, dtype)
    # With 128 blocks the last five rows reuse buffers from valid rows.
    mask = torch.arange(133) < 128 if masked else None
    mask_npu = _to_npu(mask) if mask is not None else None
    oracle = router_aux_loss_accuracy_reference(
        contract, cpu, None, config=config, valid_mask=mask, upstream=-2.5
    )
    logits = _to_npu(cpu).requires_grad_(True)
    tol = resolve_tolerance(
        _CONTRACT,
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=contract.input_dtype,
        backend_profile="ascend_bf16",
    )
    baseline = None
    for chunk in (None, 7, None):
        out = router_aux_loss(
            logits, config=config, contract=contract, valid_mask=mask_npu, chunk_rows=chunk
        )
        grad = torch.autograd.grad(-2.5 * out.loss, logits)[0].cpu()
        _assert_close(grad, oracle.d_logits, tol)
        if mask is not None:
            assert torch.count_nonzero(_raw_bits(grad[~mask])) == 0
        if baseline is None:
            baseline = grad
        assert _bit_stats(grad, baseline)["mismatch"] == 0
