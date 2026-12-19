# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU router scores and stable top-k verification.

Target model: Qwen3.6-35B-A3B text router (H=2048, E=256, K=8, BF16 hidden and
router weight, FP32 logits/weights, int64 ids). A router-specific ws1.json row
is pending; assertions use the existing shared ``reduction`` rows only as a
provisional sanity bound while exact IDs and raw-bit determinism are strict.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rl_engine.backends.ascend.moe import router as router_backend
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.moe_numerical import MoENumericalContract
from rl_engine.ops.moe.router import (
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


def _ascend_router_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine import _C_npu
    except Exception:
        return False
    names = (
        "router_topk_forward",
        "router_topk_backward",
        "det_gemm_rowwise_ascend_fwd_fp32",
    )
    return _C_npu is not None and all(hasattr(_C_npu, name) for name in names)


requires_router = pytest.mark.skipif(
    not _ascend_router_available(),
    reason="Ascend router kernels are not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _contract(
    *,
    hidden_size: int = 2048,
    num_experts: int = 256,
    top_k: int = 8,
    input_dtype: str = "float32",
    normalize_selected_weights: bool = True,
    routing_scale: float = 1.0,
) -> MoENumericalContract:
    return MoENumericalContract(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        input_dtype=input_dtype,
        output_dtype="bfloat16",
        normalize_selected_weights=normalize_selected_weights,
        routing_scale=routing_scale,
    )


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
    first = None
    if count:
        first = mismatch.reshape(-1).nonzero()[0].tolist()
    max_abs = (
        float((lhs.detach().cpu().float() - rhs.detach().cpu().float()).abs().max().item())
        if count and lhs.is_floating_point()
        else 0.0
    )
    return {
        "total": int(left.numel()),
        "mismatch": count,
        "max_abs": max_abs,
        "first": first,
    }


def _assert_close(actual: torch.Tensor, reference: torch.Tensor, tol: Any) -> None:
    torch.testing.assert_close(
        actual.detach().cpu().double(),
        reference.detach().cpu().double(),
        atol=tol.atol,
        rtol=tol.rtol,
    )


def _check_routing_contract(
    ids: torch.Tensor,
    weights: torch.Tensor,
    contract: MoENumericalContract,
) -> None:
    tokens = ids.shape[0]
    assert ids.dtype is torch.int64
    assert weights.dtype is torch.float32
    assert tuple(ids.shape) == (tokens, contract.top_k)
    assert tuple(weights.shape) == (tokens, contract.top_k)
    if tokens == 0:
        return
    assert int(ids.min()) >= 0 and int(ids.max()) < contract.num_experts
    sorted_ids = ids.sort(dim=1).values
    assert not bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any())
    assert bool(torch.isfinite(weights).all())
    assert bool((weights >= 0).all())
    if contract.normalize_selected_weights:
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.full((tokens,), contract.routing_scale, device=weights.device),
            atol=1e-5,
            rtol=1e-5,
        )


@requires_router
@pytest.mark.parametrize("tokens", [1, 7, 128, 8, 59])
def test_target_full_router_forward_matches_independent_fp64_oracle(tokens):
    contract = qwen3_router_contract()
    assert contract.hidden_size == 2048 and contract.num_experts == 256 and contract.top_k == 8
    hidden_cpu = _cpu_randn((tokens, 2048), 100 + tokens, torch.bfloat16)
    weight_cpu = (_cpu_randn((256, 2048), 200 + tokens, torch.float32) * 0.02).bfloat16()
    hidden = _to_npu(hidden_cpu)
    weight = _to_npu(weight_cpu)
    result = router_forward(hidden, weight, contract)
    torch.npu.synchronize()
    assert result.logits.dtype is torch.float32
    assert tuple(result.logits.shape) == (tokens, 256)
    oracle = router_accuracy_reference(contract, hidden_cpu, weight_cpu)
    assert torch.equal(result.expert_ids.cpu(), oracle.expert_ids)
    assert _bit_stats(result.expert_ids.cpu(), oracle.expert_ids)["mismatch"] == 0
    _assert_close(result.logits, oracle.logits, _FWD_FP32)
    _assert_close(result.weights, oracle.weights, _FWD_FP32)
    _check_routing_contract(result.expert_ids.cpu(), result.weights.cpu(), contract)
    # Slots are ordered by descending input logits (ascending expert id on ties).
    logits_cpu = result.logits.cpu()
    for token in range(tokens):
        ids = result.expert_ids[token].cpu().tolist()
        values = [float(logits_cpu[token, expert]) for expert in ids]
        assert values == sorted(values, reverse=True)
        for left, right in zip(ids, ids[1:]):
            if logits_cpu[token, left] == logits_cpu[token, right]:
                assert left < right


@requires_router
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 7, 128])
def test_router_topk_logits_dtypes_ties_and_boundaries(dtype, tokens):
    contract = _contract(input_dtype=str(dtype).split(".")[-1])
    generator = torch.Generator().manual_seed(700 + tokens)
    logits_cpu = torch.randn(tokens, 256, generator=generator).to(dtype)
    # Exact ties and boundary rows.
    logits_cpu[0] = torch.zeros(256, dtype=dtype)
    if tokens > 1:
        row = torch.linspace(4.0, -4.0, 256, dtype=torch.float32)
        row[10:20] = row[10]
        logits_cpu[1] = row.to(dtype)
    if tokens > 2:
        maximum = torch.finfo(dtype).max
        extreme = torch.zeros(256, dtype=dtype)
        extreme[0] = maximum
        extreme[1] = -maximum
        extreme[2:10] = 0.0
        logits_cpu[2] = extreme
    if tokens > 7:
        base = _cpu_randn((1, 256), 801, torch.float32).to(dtype)
        logits_cpu[7] = base[0]
    logits = _to_npu(logits_cpu)
    routed = router_topk(logits, contract)
    torch.npu.synchronize()
    expected = route_fixed_tree(contract, logits_cpu)
    oracle = route_accuracy_reference(contract, logits_cpu)
    assert torch.equal(routed.expert_ids.cpu(), expected.expert_ids)
    assert torch.equal(routed.expert_ids.cpu(), oracle.expert_ids)
    _assert_close(routed.weights, oracle.weights, _FWD_FP32)
    _check_routing_contract(routed.expert_ids.cpu(), routed.weights.cpu(), contract)
    # All-equal row keeps ascending expert ids 0..7.
    assert routed.expert_ids[0].cpu().tolist() == list(range(8))
    if tokens > 1:
        ids = routed.expert_ids[1].cpu().tolist()
        assert ids == sorted(range(256), key=lambda e: (-float(logits_cpu[1, e]), e))[:8]
    if tokens > 2:
        assert routed.expert_ids[2].cpu().tolist() == [0, 2, 3, 4, 5, 6, 7, 8]


@requires_router
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_router_topk_normalization_and_scale(normalize, scale):
    contract = _contract(
        hidden_size=8,
        num_experts=17,
        top_k=5,
        normalize_selected_weights=normalize,
        routing_scale=scale,
    )
    logits_cpu = torch.randn(9, 17, generator=torch.Generator().manual_seed(900))
    routed = router_topk(_to_npu(logits_cpu), contract)
    torch.npu.synchronize()
    fixed = route_fixed_tree(contract, logits_cpu)
    oracle = route_accuracy_reference(contract, logits_cpu)
    assert torch.equal(routed.expert_ids.cpu(), fixed.expert_ids)
    assert torch.equal(routed.expert_ids.cpu(), oracle.expert_ids)
    _assert_close(routed.weights, oracle.weights, _FWD_FP32)
    _check_routing_contract(routed.expert_ids.cpu(), routed.weights.cpu(), contract)


@requires_router
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_router_gate_weight_gradient_matches_fp64_oracle(normalize, scale, dtype):
    contract = _contract(
        hidden_size=1,
        num_experts=16,
        top_k=4,
        input_dtype=str(dtype).split(".")[-1],
        normalize_selected_weights=normalize,
        routing_scale=scale,
    )
    generator = torch.Generator().manual_seed(1000)
    base = torch.randn(7, 16, generator=generator) * 1.5 + torch.linspace(0.0, 3.0, 16)
    logits_cpu = base.to(dtype)
    logits = _to_npu(logits_cpu).requires_grad_(True)
    routed = router_topk(logits, contract)
    assert routed.expert_ids.requires_grad is False
    upstream = torch.randn(7, 4, generator=generator)
    upstream_npu = _to_npu(upstream)
    grad = torch.autograd.grad(routed.weights, logits, upstream_npu)[0]
    torch.npu.synchronize()
    assert grad.dtype is dtype
    reference = route_gradient_accuracy_reference(
        contract, logits_cpu, routed.expert_ids.cpu(), upstream
    )
    tol = _GRAD_FP32 if dtype is torch.float32 else _GRAD_BF16
    _assert_close(grad, reference, tol)
    # Exact repeat and chunked/permuted row-local bit invariance.
    logits2 = _to_npu(logits_cpu).requires_grad_(True)
    grad2 = torch.autograd.grad(router_topk(logits2, contract).weights, logits2, upstream_npu)[0]
    assert _bit_stats(grad, grad2)["mismatch"] == 0
    chunks = []
    for start, end in ((0, 1), (1, 3), (3, 7)):
        chunk = _to_npu(logits_cpu[start:end]).requires_grad_(True)
        chunk_routed = router_topk(chunk, contract)
        chunk_grad = torch.autograd.grad(chunk_routed.weights, chunk, _to_npu(upstream[start:end]))[
            0
        ]
        chunks.append(chunk_grad.cpu())
    assert _bit_stats(grad.cpu(), torch.cat(chunks, dim=0))["mismatch"] == 0


@requires_router
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_full_router_gradients_and_logits_path(dtype):
    contract = _contract(hidden_size=64, num_experts=32, top_k=4)
    generator = torch.Generator().manual_seed(1100)
    hidden_cpu = (_cpu_randn((7, 64), 1101, torch.float32) * 0.5).to(dtype)
    weight_cpu = (_cpu_randn((32, 64), 1102, torch.float32) * 0.2).to(dtype)
    hidden = _to_npu(hidden_cpu).requires_grad_(True)
    weight = _to_npu(weight_cpu).requires_grad_(True)
    result = router_forward(hidden, weight, contract)
    assert result.logits.requires_grad is True
    assert result.weights.requires_grad is True
    assert result.expert_ids.requires_grad is False
    assert result.expert_ids.grad_fn is None
    upstream = torch.randn(7, 4, generator=generator)
    (result.weights * _to_npu(upstream)).sum().backward()
    torch.npu.synchronize()
    oracle = router_accuracy_reference(contract, hidden_cpu, weight_cpu)
    assert torch.equal(result.expert_ids.cpu(), oracle.expert_ids)
    _assert_close(result.logits, oracle.logits, _FWD_FP32)
    _assert_close(result.weights, oracle.weights, _FWD_FP32)
    grad_ref = router_gradient_accuracy_reference(
        contract, hidden_cpu, weight_cpu, result.expert_ids.cpu(), upstream
    )
    tol = _GRAD_FP32 if dtype is torch.float32 else _GRAD_BF16
    assert hidden.grad.dtype is dtype and weight.grad.dtype is dtype
    _assert_close(hidden.grad, grad_ref.d_hidden, tol)
    _assert_close(weight.grad, grad_ref.d_weight, tol)
    # Direct logits output keeps autograd to hidden/weight.
    hidden_l = _to_npu(hidden_cpu).requires_grad_(True)
    weight_l = _to_npu(weight_cpu).requires_grad_(True)
    direct = router_logits(hidden_l, weight_l, contract)
    logits_upstream = torch.randn(7, 32, generator=generator)
    direct.backward(_to_npu(logits_upstream))
    torch.npu.synchronize()
    expected_dh = logits_upstream.double() @ weight_cpu.double()
    expected_dw = logits_upstream.double().t() @ hidden_cpu.double()
    grad_tol = _GRAD_FP32 if dtype is torch.float32 else _GRAD_BF16
    _assert_close(hidden_l.grad, expected_dh, grad_tol)
    _assert_close(weight_l.grad, expected_dw, grad_tol)


@requires_router
def test_forward_batch_chunk_permutation_padding_and_valid_mask_invariance():
    contract = qwen3_router_contract()
    generator = torch.Generator(device="cpu").manual_seed(1200)
    hidden_cpu = (torch.randn(128, 2048, generator=generator) * 0.5).bfloat16()
    weight_cpu = (torch.randn(256, 2048, generator=generator) * 0.02).bfloat16()
    weight = _to_npu(weight_cpu)

    def run(hidden_tensor: torch.Tensor):
        result = router_forward(_to_npu(hidden_tensor), weight, contract)
        torch.npu.synchronize()
        return result.logits.cpu(), result.expert_ids.cpu(), result.weights.cpu()

    logits, ids, weights = run(hidden_cpu)
    _check_routing_contract(ids, weights, contract)
    # Repeated runs raw-bit identical.
    for _ in range(10):
        logits_r, ids_r, weights_r = run(hidden_cpu)
        assert _bit_stats(ids, ids_r)["mismatch"] == 0
        assert _bit_stats(weights, weights_r)["mismatch"] == 0
        assert _bit_stats(logits, logits_r)["mismatch"] == 0
    # Chunked rows preserve every row's bits.
    chunks = [run(hidden_cpu[start:end]) for start, end in ((0, 1), (1, 7), (7, 128))]
    assert torch.equal(ids, torch.cat([chunk[1] for chunk in chunks], dim=0))
    assert _bit_stats(weights, torch.cat([chunk[2] for chunk in chunks], dim=0))["mismatch"] == 0
    assert _bit_stats(logits, torch.cat([chunk[0] for chunk in chunks], dim=0))["mismatch"] == 0
    # Permutation restores bitwise.
    permutation = torch.randperm(128, generator=generator)
    inverse = torch.argsort(permutation)
    p_logits, p_ids, p_weights = run(hidden_cpu[permutation])
    assert torch.equal(p_ids[inverse], ids)
    assert _bit_stats(p_weights[inverse], weights)["mismatch"] == 0
    assert _bit_stats(p_logits[inverse], logits)["mismatch"] == 0
    # Left/right padding and random padding rows leave valid rows bitwise equal.
    pad_random = (torch.randn(37, 2048, generator=generator) * 5.0).bfloat16()
    pad_zero = torch.zeros(13, 2048, dtype=torch.bfloat16)
    for padded_hidden, offset in (
        (torch.cat([pad_random, hidden_cpu], dim=0), 37),
        (torch.cat([hidden_cpu, pad_zero], dim=0), 0),
    ):
        q_logits, q_ids, q_weights = run(padded_hidden)
        assert torch.equal(q_ids[offset : offset + 128], ids)
        assert _bit_stats(q_weights[offset : offset + 128], weights)["mismatch"] == 0
        assert _bit_stats(q_logits[offset : offset + 128], logits)["mismatch"] == 0
    # Valid mask selects rows from a mixed padded batch; each equals standalone.
    valid_mask = torch.zeros(165, dtype=torch.bool)
    valid_mask[37:165] = True
    mixed = torch.cat([pad_random, hidden_cpu], dim=0)
    mixed_logits, mixed_ids, mixed_weights = run(mixed)
    selected = valid_mask.nonzero().flatten()
    standalone_indices = torch.tensor([17, 63, 127])
    standalone = run(hidden_cpu[standalone_indices])
    rows = selected[standalone_indices]
    assert torch.equal(mixed_ids[rows], standalone[1])
    assert _bit_stats(mixed_weights[rows], standalone[2])["mismatch"] == 0
    assert _bit_stats(mixed_logits[rows], standalone[0])["mismatch"] == 0
    # Repeated logical tokens produce identical bits.
    repeated = hidden_cpu[:3].repeat(4, 1)
    rep_logits, rep_ids, rep_weights = run(repeated)
    for index in range(4):
        assert torch.equal(rep_ids[index * 3 : index * 3 + 3], rep_ids[:3])
        assert _bit_stats(rep_weights[index * 3 : index * 3 + 3], rep_weights[:3])["mismatch"] == 0
        assert _bit_stats(rep_logits[index * 3 : index * 3 + 3], rep_logits[:3])["mismatch"] == 0


@requires_router
def test_full_router_gradient_invariance_and_parameter_repeat():
    contract = qwen3_router_contract()
    generator = torch.Generator(device="cpu").manual_seed(1300)
    hidden_cpu = (torch.randn(128, 2048, generator=generator) * 0.5).bfloat16()
    weight_cpu = (torch.randn(256, 2048, generator=generator) * 0.02).bfloat16()
    upstream = torch.randn(128, 8, generator=generator)

    def grads(hidden_tensor: torch.Tensor, grad_up: torch.Tensor):
        hidden = _to_npu(hidden_tensor).requires_grad_(True)
        weight = _to_npu(weight_cpu).requires_grad_(True)
        result = router_forward(hidden, weight, contract)
        result.weights.backward(_to_npu(grad_up))
        torch.npu.synchronize()
        return hidden.grad.cpu(), weight.grad.cpu(), result.logits.cpu(), result.weights.cpu()

    d_hidden, d_weight, logits, weights = grads(hidden_cpu, upstream)
    d_hidden_r, d_weight_r, logits_r, weights_r = grads(hidden_cpu, upstream)
    assert _bit_stats(d_hidden, d_hidden_r)["mismatch"] == 0
    assert _bit_stats(d_weight, d_weight_r)["mismatch"] == 0
    assert _bit_stats(logits, logits_r)["mismatch"] == 0
    assert _bit_stats(weights, weights_r)["mismatch"] == 0
    # Chunked/permuted dHidden is row-local and raw-bit invariant.
    chunks_dh = []
    for start, end in ((0, 1), (1, 7), (7, 128)):
        chunk_dh, _, _, _ = grads(hidden_cpu[start:end], upstream[start:end])
        chunks_dh.append(chunk_dh)
    assert _bit_stats(d_hidden, torch.cat(chunks_dh, dim=0))["mismatch"] == 0
    permutation = torch.randperm(128, generator=generator)
    inverse = torch.argsort(permutation)
    p_dh, _, _, _ = grads(hidden_cpu[permutation], upstream[permutation])
    assert _bit_stats(p_dh[inverse], d_hidden)["mismatch"] == 0
    # dLogits (gate-weight gradient wrt logits) chunk/permutation invariance.
    logits_cpu = _cpu_randn((128, 256), 1301, torch.float32)
    logits_var = _to_npu(logits_cpu).requires_grad_(True)
    routed = router_topk(logits_var, contract)
    d_logits = torch.autograd.grad(routed.weights, logits_var, _to_npu(upstream))[0]
    torch.npu.synchronize()
    d_logits = d_logits.cpu()
    chunk_dl = []
    for start, end in ((0, 1), (1, 7), (7, 128)):
        chunk_var = _to_npu(logits_cpu[start:end]).requires_grad_(True)
        chunk_routed = router_topk(chunk_var, contract)
        chunk_grad = torch.autograd.grad(
            chunk_routed.weights, chunk_var, _to_npu(upstream[start:end])
        )[0]
        chunk_dl.append(chunk_grad.cpu())
    assert _bit_stats(d_logits, torch.cat(chunk_dl, dim=0))["mismatch"] == 0
    p_var = _to_npu(logits_cpu[permutation]).requires_grad_(True)
    p_routed = router_topk(p_var, contract)
    p_grad = torch.autograd.grad(p_routed.weights, p_var, _to_npu(upstream[permutation]))[0]
    assert _bit_stats(p_grad.cpu()[inverse], d_logits)["mismatch"] == 0
    # Direct parameter gradient reduces over batch order; chunking is not a
    # strict bitwise claim. Report it
    # against the independent FP64 oracle at the BF16 gradient tolerance row.
    oracle_ids = router_accuracy_reference(contract, hidden_cpu, weight_cpu).expert_ids
    oracle = router_gradient_accuracy_reference(
        contract, hidden_cpu, weight_cpu, oracle_ids, upstream
    )
    tol = _GRAD_BF16
    torch.testing.assert_close(d_weight.double(), oracle.d_weight, atol=tol.atol, rtol=tol.rtol)


@requires_router
def test_empty_and_invalid_inputs_on_npu():
    contract = qwen3_router_contract()
    weight = _to_npu(torch.randn(256, 2048).to(torch.bfloat16))
    empty_hidden = _to_npu(torch.empty(0, 2048, dtype=torch.bfloat16))
    result = router_forward(empty_hidden, weight, contract)
    torch.npu.synchronize()
    assert tuple(result.logits.shape) == (0, 256)
    assert tuple(result.expert_ids.shape) == (0, 8)
    assert tuple(result.weights.shape) == (0, 8)
    assert result.logits.dtype is torch.float32
    assert result.expert_ids.dtype is torch.int64
    empty_logits = _to_npu(torch.empty(0, 256, dtype=torch.float32))
    routed = router_topk(empty_logits, contract)
    torch.npu.synchronize()
    assert tuple(routed.expert_ids.shape) == (0, 8)
    assert tuple(routed.weights.shape) == (0, 8)
    with pytest.raises(ValueError):
        router_topk(_to_npu(torch.randn(2, 255)), contract)
    with pytest.raises(TypeError):
        router_topk(_to_npu(torch.randn(2, 256, dtype=torch.float16)), contract)
    with pytest.raises(ValueError):
        router_forward(_to_npu(torch.randn(2, 2047).to(torch.bfloat16)), weight, contract)
    with pytest.raises(TypeError):
        router_forward(
            _to_npu(torch.randn(2, 2048, dtype=torch.bfloat16)), weight.float(), contract
        )
    with pytest.raises(RuntimeError):
        router_backend.router_forward_ascend(
            torch.randn(2, 2048).to(torch.bfloat16), weight, contract
        )


@requires_router
def test_router_kernel_path_provenance():
    contract = _contract(hidden_size=64, num_experts=32, top_k=4)
    real = router_backend._C_npu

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
    router_backend._C_npu = recorder
    try:
        hidden_cpu = _cpu_randn((7, 64), 1400, torch.bfloat16)
        weight_cpu = _cpu_randn((32, 64), 1401, torch.bfloat16)
        hidden = _to_npu(hidden_cpu)
        weight = _to_npu(weight_cpu)
        recorder.calls.clear()
        result = router_forward(hidden, weight, contract)
        torch.npu.synchronize()
        assert recorder.calls.get("det_gemm_rowwise_ascend_fwd_fp32") == 1
        assert recorder.calls.get("router_topk_forward") == 1
        assert "router_topk_backward" not in recorder.calls
        # Grad path calls router backward and deterministic rowwise GEMM VJPs.
        hidden_g = hidden.clone().requires_grad_(True)
        weight_g = weight.clone().requires_grad_(True)
        recorder.calls.clear()
        result_g = router_forward(hidden_g, weight_g, contract)
        result_g.weights.sum().backward()
        torch.npu.synchronize()
        assert recorder.calls.get("det_gemm_rowwise_ascend_fwd_fp32", 0) >= 3
        assert recorder.calls.get("router_topk_forward") == 1
        assert recorder.calls.get("router_topk_backward") == 1
        # Routing-stage-only path.
        logits = _to_npu(_cpu_randn((7, 32), 1402, torch.float32))
        recorder.calls.clear()
        router_topk(logits, contract)
        torch.npu.synchronize()
        assert dict(recorder.calls) == {"router_topk_forward": 1}
        assert torch.equal(result.expert_ids.cpu(), result_g.expert_ids.cpu())
    finally:
        router_backend._C_npu = real


@requires_router
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_experts", [1, 8, 17, 24])
@pytest.mark.parametrize("normalize", [True, False])
def test_router_topk_unaligned_experts_low_precision_forward_backward(
    dtype, num_experts, normalize
):
    top_k = min(4, num_experts)
    contract = _contract(
        hidden_size=8,
        num_experts=num_experts,
        top_k=top_k,
        input_dtype=str(dtype).split(".")[-1],
        normalize_selected_weights=normalize,
    )
    generator = torch.Generator().manual_seed(2100 + num_experts)
    logits_cpu = torch.randn(5, num_experts, generator=generator).to(dtype)
    logits = _to_npu(logits_cpu).requires_grad_(True)
    routed = router_topk(logits, contract)
    torch.npu.synchronize()
    fixed = route_fixed_tree(contract, logits_cpu)
    oracle = route_accuracy_reference(contract, logits_cpu)
    assert torch.equal(routed.expert_ids.cpu(), fixed.expert_ids)
    assert torch.equal(routed.expert_ids.cpu(), oracle.expert_ids)
    _assert_close(routed.weights, oracle.weights, _FWD_FP32)
    _check_routing_contract(routed.expert_ids.cpu(), routed.weights.cpu(), contract)
    upstream = torch.randn(5, top_k, generator=generator)
    grad = torch.autograd.grad(routed.weights, logits, _to_npu(upstream))[0]
    torch.npu.synchronize()
    assert grad.dtype is dtype
    reference = route_gradient_accuracy_reference(
        contract, logits_cpu, routed.expert_ids.cpu(), upstream
    )
    tol = _GRAD_FP32 if dtype is torch.float32 else _GRAD_BF16
    _assert_close(grad, reference, tol)


@requires_router
def test_higher_order_create_graph_matches_cpu_reference():
    contract = _contract(hidden_size=16, num_experts=11, top_k=3)
    generator = torch.Generator().manual_seed(2200)
    logits_cpu = torch.randn(4, 11, generator=generator) * 1.5 + torch.linspace(0.0, 3.0, 11)
    logits_npu = _to_npu(logits_cpu).requires_grad_(True)
    routed = router_topk(logits_npu, contract)
    first = torch.autograd.grad(
        (routed.weights * routed.weights).sum(), logits_npu, create_graph=True
    )[0]
    torch.npu.synchronize()
    assert first.requires_grad
    second = torch.autograd.grad(first.sum(), logits_npu)[0]
    torch.npu.synchronize()
    logits_ref = logits_cpu.clone().requires_grad_(True)
    ref_routed = route_fixed_tree(contract, logits_ref)
    ref_first = torch.autograd.grad(
        (ref_routed.weights * ref_routed.weights).sum(), logits_ref, create_graph=True
    )[0]
    ref_second = torch.autograd.grad(ref_first.sum(), logits_ref)[0]
    torch.testing.assert_close(
        first.detach().cpu().double(), ref_first.double(), atol=1e-4, rtol=1e-3
    )
    torch.testing.assert_close(
        second.detach().cpu().double(), ref_second.double(), atol=1e-4, rtol=1e-3
    )

    # Full router: create_graph preserves hidden/weight dependencies for both
    # the gate-weight and direct-logits paths.
    contract_full = _contract(hidden_size=16, num_experts=11, top_k=3)
    hidden_cpu = torch.randn(4, 16, generator=generator)
    weight_cpu = torch.randn(11, 16, generator=generator)
    hidden_npu = _to_npu(hidden_cpu).requires_grad_(True)
    weight_npu = _to_npu(weight_cpu).requires_grad_(True)
    result = router_forward(hidden_npu, weight_npu, contract_full)
    loss = (result.weights * result.weights).sum() + 0.25 * (result.logits * result.logits).sum()
    grads = torch.autograd.grad(loss, (hidden_npu, weight_npu), create_graph=True)
    torch.npu.synchronize()
    assert all(grad.requires_grad for grad in grads)
    second_grads = torch.autograd.grad(grads[0].sum() + grads[1].sum(), (hidden_npu, weight_npu))
    torch.npu.synchronize()

    hidden_ref = hidden_cpu.clone().requires_grad_(True)
    weight_ref = weight_cpu.clone().requires_grad_(True)
    ref_result = router_fixed_tree_reference(contract_full, hidden_ref, weight_ref)
    ref_loss = (ref_result.weights * ref_result.weights).sum() + 0.25 * (
        ref_result.logits * ref_result.logits
    ).sum()
    ref_grads = torch.autograd.grad(ref_loss, (hidden_ref, weight_ref), create_graph=True)
    ref_second = torch.autograd.grad(
        ref_grads[0].sum() + ref_grads[1].sum(), (hidden_ref, weight_ref)
    )
    for actual, expected in (
        (grads[0].detach().cpu().double(), ref_grads[0].double()),
        (grads[1].detach().cpu().double(), ref_grads[1].double()),
        (second_grads[0].detach().cpu().double(), ref_second[0].double()),
        (second_grads[1].detach().cpu().double(), ref_second[1].double()),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)


@requires_router
def test_projection_exact_and_near_tie_expert_ids():
    contract = qwen3_router_contract()
    generator = torch.Generator(device="cpu").manual_seed(2300)
    base_row = (torch.randn(2048, generator=generator) * 0.5).bfloat16()
    # Hidden is aligned with base_row (positive dot ~1.0) with a small first
    # element so one bf16 ULP change in base_row[0] is ~1 FP32 ULP of the dot.
    hidden_row = (base_row.float() / 512.0).bfloat16()
    hidden_cpu = hidden_row.unsqueeze(0).repeat(3, 1).clone()
    hidden_cpu[:, 0] = 2.0**-14
    weight_cpu = torch.zeros(256, 2048, dtype=torch.bfloat16)
    weight_cpu[11] = base_row
    weight_cpu[23] = base_row.clone()
    exact_weight = weight_cpu.clone()
    result = router_forward(_to_npu(hidden_cpu), _to_npu(exact_weight), contract)
    torch.npu.synchronize()
    cpu_fixed = route_fixed_tree(contract, hidden_cpu.float() @ exact_weight.float().t())
    fp64 = router_accuracy_reference(contract, hidden_cpu, exact_weight)
    assert set(result.expert_ids[0, :2].cpu().tolist()) == {11, 23}
    assert result.expert_ids[0, 0].item() == 11
    assert torch.equal(result.expert_ids.cpu(), cpu_fixed.expert_ids)
    assert torch.equal(result.expert_ids.cpu(), fp64.expert_ids)

    base_bits = int(base_row[0].view(torch.int16).item())
    for delta in (1, 2):
        near_weight = weight_cpu.clone()
        perturbed = base_row.clone()
        perturbed[0] = torch.tensor([base_bits + delta], dtype=torch.int16).view(torch.bfloat16)[0]
        near_weight[23] = perturbed
        routed = router_forward(_to_npu(hidden_cpu), _to_npu(near_weight), contract)
        routed2 = router_forward(_to_npu(hidden_cpu), _to_npu(near_weight), contract)
        torch.npu.synchronize()
        npu_logits = routed.logits.cpu()
        assert torch.equal(routed.expert_ids.cpu(), routed2.expert_ids.cpu())
        npu_fixed = route_fixed_tree(contract, npu_logits)
        assert torch.equal(routed.expert_ids.cpu(), npu_fixed.expert_ids)
        assert set(routed.expert_ids[0, :2].cpu().tolist()) == {11, 23}
        logits_11 = float(npu_logits[0, 11])
        logits_23 = float(npu_logits[0, 23])
        if logits_11 > logits_23:
            expected_first = 11
        elif logits_23 > logits_11:
            expected_first = 23
        else:
            expected_first = 11
        assert routed.expert_ids[0, 0].item() == expected_first
        cpu_logits = hidden_cpu.float() @ near_weight.float().t()
        cpu_fixed = route_fixed_tree(contract, cpu_logits)
        fp64_near = router_accuracy_reference(contract, hidden_cpu, near_weight)
        assert set(cpu_fixed.expert_ids[0, :2].tolist()) == {11, 23}
        assert set(fp64_near.expert_ids[0, :2].tolist()) == {11, 23}
        gap_ulp = abs(
            float(npu_logits[0, 23] - npu_logits[0, 11])
            - float(cpu_logits[0, 23] - cpu_logits[0, 11])
        )
        assert gap_ulp <= 1e-6
        if delta == 2:
            # Both projections order the 2-ULP gap identically; the 1-ULP case
            # is the documented reduction-order boundary.
            assert torch.equal(routed.expert_ids.cpu(), cpu_fixed.expert_ids)
            assert torch.equal(routed.expert_ids.cpu(), fp64_near.expert_ids)


@requires_router
def test_router_raw_binding_keyword_arguments():
    from rl_engine import _C_npu

    generator = torch.Generator().manual_seed(2400)
    logits_cpu = torch.randn(5, 17, generator=generator)
    logits = _to_npu(logits_cpu)
    ids_pos, weights_pos = _C_npu.router_topk_forward(logits, 4, True, 1.5)
    ids_kw, weights_kw = _C_npu.router_topk_forward(
        logits=logits, top_k=4, normalize=True, routing_scale=1.5
    )
    torch.npu.synchronize()
    assert torch.equal(ids_pos.cpu(), ids_kw.cpu())
    assert _bit_stats(weights_pos, weights_kw)["mismatch"] == 0
    upstream = _to_npu(torch.randn(5, 4, generator=generator))
    grad_pos = _C_npu.router_topk_backward(logits, ids_pos, weights_pos, upstream, 4, True, 1.5)
    grad_kw = _C_npu.router_topk_backward(
        logits=logits,
        ids=ids_pos,
        weights=weights_pos,
        grad_weights=upstream,
        top_k=4,
        normalize=True,
        routing_scale=1.5,
    )
    torch.npu.synchronize()
    assert _bit_stats(grad_pos, grad_kw)["mismatch"] == 0


@requires_router
@pytest.mark.parametrize("normalize", [True, False])
def test_router_raw_backward_rejects_invalid_ids(normalize):
    from rl_engine import _C_npu

    logits = _to_npu(_cpu_randn((4, 17), 2500 + int(normalize), torch.float32))
    ids, weights = _C_npu.router_topk_forward(logits, 3, normalize, 1.0)
    grad_weights = _to_npu(_cpu_randn((4, 3), 2501, torch.float32))
    torch.npu.synchronize()
    valid = _C_npu.router_topk_backward(logits, ids, weights, grad_weights, 3, normalize, 1.0)
    torch.npu.synchronize()
    assert bool(torch.isfinite(valid).all())
    base_ids = ids.cpu()
    bad_cases = []
    negative = base_ids.clone()
    negative[0, 0] = -1
    bad_cases.append(negative)
    at_experts = base_ids.clone()
    at_experts[0, 0] = 17
    bad_cases.append(at_experts)
    beyond_max = base_ids.clone()
    beyond_max[0, 0] = 8192
    bad_cases.append(beyond_max)
    duplicate = base_ids.clone()
    duplicate[1, 1] = duplicate[1, 0]
    bad_cases.append(duplicate)
    for bad in bad_cases:
        with pytest.raises(RuntimeError, match="ids must"):
            _C_npu.router_topk_backward(
                logits, _to_npu(bad), weights, grad_weights, 3, normalize, 1.0
            )
    # Valid call still succeeds after rejected launches.
    again = _C_npu.router_topk_backward(logits, ids, weights, grad_weights, 3, normalize, 1.0)
    torch.npu.synchronize()
    assert _bit_stats(valid, again)["mismatch"] == 0


@requires_router
def test_router_ascend_registry_operator_surface():
    from rl_engine.backends.ascend.moe.router import RouterAscendOp
    from rl_engine.runtime.registry import KernelRegistry

    contract = _contract(hidden_size=64, num_experts=16, top_k=4)
    hidden = _to_npu(_cpu_randn((3, 64), 1500, torch.bfloat16))
    weight = _to_npu((_cpu_randn((16, 64), 1501, torch.float32) * 0.2).bfloat16())
    registry = KernelRegistry()
    op = registry.get_op("router", device="npu")
    assert isinstance(op, RouterAscendOp)
    ids, weights = op.forward(hidden, weight, contract)
    logits, ids2, weights2 = op.forward_with_logits(hidden, weight, contract)
    torch.npu.synchronize()
    assert torch.equal(ids.cpu(), ids2.cpu())
    assert _bit_stats(weights.cpu(), weights2.cpu())["mismatch"] == 0
    oracle = router_accuracy_reference(contract, hidden.cpu(), weight.cpu())
    assert torch.equal(ids.cpu(), oracle.expert_ids)
    _assert_close(weights, oracle.weights, _FWD_FP32)
    routed = op.route(logits.detach(), contract)
    assert torch.equal(routed.expert_ids.cpu(), ids.cpu())
    _assert_close(routed.weights, weights, _FWD_FP32)
    logits_direct = op.logits(hidden, weight, contract)
    torch.npu.synchronize()
    _assert_close(logits_direct, logits, _FWD_FP32)
    with pytest.raises(ValueError):
        op.logits(_to_npu(torch.randn(2, 32).to(torch.bfloat16)), weight, contract)


@requires_router
def test_bf16_projection_tiles_and_selection_precision(monkeypatch):
    if not hasattr(
        torch.ops.aten.mm, "dtype"
    ) or not torch.ops.aten.mm.dtype.has_kernel_for_dispatch_key(torch._C.DispatchKey.PrivateUse1):
        pytest.skip("NPU matmul with explicit output dtype unavailable")
    contract = qwen3_router_contract()
    # Experts 7 and 8 tie after BF16 rounding but differ in FP32.
    hidden = torch.zeros(257, 4096, dtype=torch.bfloat16)
    hidden[:, 0] = 1
    hidden[:, 2] = 2**-10
    hidden[128, 2] = -(2**-10)
    hidden[-1, 2] = 0
    weight = torch.zeros(256, 4096, dtype=torch.bfloat16)
    weight[:7, 0] = 2
    weight[7:9, 0] = 1
    weight[8, 2] = 1
    x = _to_npu(hidden)[:, ::2]
    w = _to_npu(weight)[:, ::2]
    mm = torch.mm
    calls = []

    def record(a, b, **kwargs):
        calls.append((tuple(a.shape), tuple(b.shape), kwargs.get("out_dtype")))
        return mm(a, b, **kwargs)

    monkeypatch.setattr(torch, "mm", record)
    result = router_forward(x, w, contract)
    assert calls == [((128, 2048), (2048, 256), torch.float32)] * 3
    assert result.expert_ids.cpu()[[0, 128, 256], -1].tolist() == [8, 7, 7]
    expected = hidden[:, ::2].double() @ weight[:, ::2].double().t()
    assert _bit_stats(result.logits.cpu(), expected.float())["mismatch"] == 0
    single = router_logits(x[-1:], w, contract)
    assert _bit_stats(single.cpu(), result.logits[-1:].cpu())["mismatch"] == 0


@requires_router
@pytest.mark.parametrize("need_hidden,need_weight", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("create_graph", [False, True])
def test_empty_projection_backward(need_hidden, need_weight, create_graph):
    contract = _contract(hidden_size=16, num_experts=8, top_k=2)
    x = _to_npu(torch.empty(0, 16, dtype=torch.bfloat16)).requires_grad_(need_hidden)
    w = _to_npu(_cpu_randn((8, 16), 2400, torch.bfloat16)).requires_grad_(need_weight)
    logits = router_logits(x, w, contract)
    inputs = [v for v in (x, w) if v.requires_grad]
    dy = torch.ones_like(logits, requires_grad=create_graph)
    grads = torch.autograd.grad(logits, inputs, dy, create_graph=create_graph)
    for v, g in zip(inputs, grads):
        assert g.shape == v.shape and g.dtype == v.dtype
        assert torch.equal(g.cpu(), torch.zeros_like(v.cpu()))
    if create_graph:
        second = torch.autograd.grad(sum(g.float().sum() for g in grads), [*inputs, dy])
        assert all(torch.count_nonzero(g.cpu()) == 0 for g in second)


@requires_router
def test_gate_weights_backpropagate_through_returned_logits():
    contract = _contract(hidden_size=16, num_experts=11, top_k=3)
    x = _to_npu(_cpu_randn((5, 16), 2410)).requires_grad_(True)
    w = _to_npu(_cpu_randn((11, 16), 2411)).requires_grad_(True)
    result = router_forward(x, w, contract)
    dy = _cpu_randn((5, 3), 2412)
    gate = (result.weights * _to_npu(dy)).sum()
    expected = route_gradient_accuracy_reference(
        contract, result.logits.detach().cpu(), result.expert_ids.cpu(), dy
    )
    direct = torch.autograd.grad(gate, result.logits, retain_graph=True)[0]
    _assert_close(direct, expected, _GRAD_FP32)
    result.logits.retain_grad()
    (gate + result.logits.sum() * 0.25).backward()
    _assert_close(result.logits.grad, expected + 0.25, _GRAD_FP32)
