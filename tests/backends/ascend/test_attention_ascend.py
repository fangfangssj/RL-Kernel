# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU deterministic standard-softmax attention.

Validates the same two orthogonal properties as the CUDA deterministic op:
1. **Correctness** - output matches the ``NativeAttentionOp.forward_fp32``
   ground truth within the reduction tolerances.
2. **Batch-invariance** - a query row's output is bitwise identical regardless
   of batch size, batch position, or how many AI-core blocks were launched
   (each row is reduced end-to-end by one block; no split-K merge exists).
"""

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.attention.standard_attn import NativeAttentionOp

_D = 128

# Accuracy tolerance from the gtest contract, "attention" op class.
_ATOL = {torch.bfloat16: 5.0e-2, torch.float16: 1.0e-3}
_RTOL = {torch.bfloat16: 2.0e-2, torch.float16: 1.0e-3}

_CONTRACT = load_contract()


def _grad_tol(dtype: torch.dtype) -> tuple[float, float]:
    """C1 attention gradient_accuracy row -- no private per-kernel thresholds."""
    spec = resolve_tolerance(
        _CONTRACT, judgment="gradient_accuracy", op_class="attention", dtype=dtype
    )
    return spec.atol, spec.rtol


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.attention.deterministic_attn import (
            _NPU_EXT_AVAILABLE,
            _C_npu,
        )
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "deterministic_attention_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="deterministic_attention_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.attention.deterministic_attn import (
        DeterministicAttentionAscendOp,
    )

    return DeterministicAttentionAscendOp()


def _gold(q, k, v, causal=True, scale=None, key_padding_mask=None):
    """fp32 ground truth: NativeAttentionOp.forward_fp32."""
    return NativeAttentionOp().forward_fp32(
        q, k, v, causal=causal, scale=scale, key_padding_mask=key_padding_mask
    )


def _make_qkv(batch, hq, hkv, sq, skv, dtype, seed=0):
    # Independent generator per tensor: batch size must not shift the k/v
    # content (a shared generator would make k[0] differ between batch sizes,
    # breaking the batch-invariance comparisons below).
    gq = torch.Generator(device="cpu").manual_seed(seed)
    gk = torch.Generator(device="cpu").manual_seed(seed + 1)
    gv = torch.Generator(device="cpu").manual_seed(seed + 2)
    q = torch.randn(batch, hq, sq, _D, dtype=dtype, generator=gq).to("npu")
    k = torch.randn(batch, hkv, skv, _D, dtype=dtype, generator=gk).to("npu")
    v = torch.randn(batch, hkv, skv, _D, dtype=dtype, generator=gv).to("npu")
    return q, k, v


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendAttentionCorrectness:
    def test_prefill_causal(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 128, 128, dtype)
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert out.dtype == dtype
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_gqa(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype)  # g = 8/2 = 4
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_decode_window(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 4, 96, dtype)  # Sq < Skv
        out = op(q, k, v, causal=True)
        gold = _gold(q, k, v, causal=True)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_non_causal(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype)
        out = op(q, k, v, causal=False)
        gold = _gold(q, k, v, causal=False)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_key_padding_mask(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 100, dtype)  # Skv not a multiple of 64
        mask = torch.ones(2, 100, dtype=torch.bool, device="npu")
        mask[:, 80:] = False
        out = op(q, k, v, causal=True, key_padding_mask=mask)
        gold = _gold(q, k, v, causal=True, key_padding_mask=mask)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_fully_masked_row_is_zero(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 4, 2, 32, dtype)
        mask = torch.ones(2, 32, dtype=torch.bool, device="npu")
        mask[1, :] = False  # batch 1 has no valid key at all
        out, lse = op.forward_with_lse(q, k, v, causal=True, key_padding_mask=mask)
        # Batch 1 has zero valid keys -> defined as 0, lse = -inf.
        assert torch.equal(out[1], torch.zeros_like(out[1]))
        assert torch.all(lse[1] == float("-inf"))
        # Batch 0 still finite.
        assert torch.isfinite(out[0]).all()
        assert torch.isfinite(lse[0]).all()

    def test_explicit_scale(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 32, dtype)
        out = op(q, k, v, causal=False, scale=0.05)
        gold = _gold(q, k, v, causal=False, scale=0.05)
        assert torch.allclose(out.float(), gold, atol=_ATOL[dtype], rtol=_RTOL[dtype])

    def test_forward_with_lse(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 64, 64, dtype)
        out, lse = op.forward_with_lse(q, k, v, causal=True)
        scale = 1.0 / math.sqrt(_D)
        qf, kf = q.float(), k.float()
        scores = qf @ kf.transpose(-1, -2) * scale
        cm = torch.triu(torch.ones(64, 64, dtype=torch.bool, device="npu"), 1)
        scores = scores.masked_fill(cm, float("-inf"))
        ref_lse = torch.logsumexp(scores, dim=-1)
        assert lse.dtype == torch.float32
        assert lse.shape == (1, 4, 64)
        assert torch.allclose(lse, ref_lse, atol=1e-3, rtol=1e-3)

    def test_backward_grads(self, dtype):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 48, dtype)
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
        out = op(q, k, v, causal=True)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        assert all(g is not None for g in (q.grad, k.grad, v.grad))
        assert all(torch.isfinite(g).all() for g in (q.grad, k.grad, v.grad))

        # Gradient accuracy vs the FP32 reference VJP at the contract row:
        # the reference consumes the same (already-quantized) inputs upcast
        # to FP32 and keeps its gradients in FP32, while the backward kernel
        # accumulates in FP32 and rounds the grads back to the execution
        # dtype -- so the comparison is candidate-grad-in-fp32 vs
        # reference-grad-in-fp32, never reference grads rounded down first.
        atol, rtol = _grad_tol(dtype)
        with torch.enable_grad():
            q_ref = q.detach().float().requires_grad_(True)
            k_ref = k.detach().float().requires_grad_(True)
            v_ref = v.detach().float().requires_grad_(True)
            ref_out = NativeAttentionOp().forward_fp32(q_ref, k_ref, v_ref, causal=True)
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(
            ref_out, (q_ref, k_ref, v_ref), grad_out.float()
        )
        assert torch.allclose(q.grad.float(), dq_ref, atol=atol, rtol=rtol)
        assert torch.allclose(k.grad.float(), dk_ref, atol=atol, rtol=rtol)
        assert torch.allclose(v.grad.float(), dv_ref, atol=atol, rtol=rtol)


@requires_ascend
class TestAscendAttentionRejects:
    """Out-of-domain inputs must be rejected up front."""

    def test_rejects_fp32(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 4, 32, 32, torch.float32)
        with pytest.raises(ValueError, match="only FP16/BF16"):
            op(q, k, v)

    def test_rejects_bad_head_dim(self):
        op = _get_op()
        q = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        k = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        v = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.float16)
        with pytest.raises(ValueError, match="head dim D must be 128"):
            op(q, k, v)


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendAttentionBatchInvariance:
    def _run_row(self, batch, hq, hkv, sq, skv, dtype, pos, seed=7):
        """One fixed query row embedded at position `pos` of a random batch."""
        op = _get_op()
        q, k, v = _make_qkv(batch, hq, hkv, sq, skv, dtype, seed=seed)
        out = op(q, k, v, causal=True)
        return out[0, 0, pos, :].clone()

    def test_batch_size_1_vs_n(self):
        dtype = torch.float16
        alone = self._run_row(1, 8, 2, 64, 64, dtype, pos=0, seed=7)
        for batch in (2, 4, 8):
            in_batch = self._run_row(batch, 8, 2, 64, 64, dtype, pos=0, seed=7)
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # Non-causal: every position attends to the same full window. Copy the
        # same query row content into every position, then require
        # bitwise-identical output wherever it sits. (Causal windows differ
        # per position, so a causal sweep would compare different reductions.)
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 2, 64, 64, dtype, seed=11)
        q[0, :, :, :] = q[0, :, 0:1, :]  # same row content at every position
        out = op(q, k, v, causal=False)
        baseline = out[0, 0, 0, :].clone()
        for pos in range(1, 16):
            assert torch.equal(baseline, out[0, 0, pos, :]), f"drift at position={pos}"

    def test_block_striding(self):
        # 2 * 8 * 128 = 2048 work items > MAX_BLOCKS (512): rows are strided
        # across blocks, so numerics must not depend on block assignment.
        # The small run (1 * 4 * 32 = 128 items, one block per item) and the
        # strided run must give the bitwise-identical row for the same content.
        dtype = torch.float16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 4, 2, 32, 32, dtype, seed=3)
        small = op(small_q, small_k, small_v, causal=True)
        big_q, big_k, big_v = _make_qkv(2, 8, 2, 128, 128, dtype, seed=3)
        big_q[:, 0, 0, :] = small_q[0, 0, 0, :]
        big_k[:, 0, :32, :] = small_k[0, 0, :, :]
        big_v[:, 0, :32, :] = small_v[0, 0, :, :]
        big = op(big_q, big_k, big_v, causal=True)
        # Row (0, head 0, pos 0): causal window is j <= 0 in both runs, so the
        # other 96 keys cannot influence the result.
        assert torch.equal(big[0, 0, 0, :], small[0, 0, 0, :])

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        q, k, v = _make_qkv(2, 8, 2, 128, 128, dtype, seed=5)
        op = _get_op()
        first = op(q, k, v, causal=True)
        for _ in range(3):
            again = op(q, k, v, causal=True)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_attention(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("attention", device="npu")
        assert type(op).__name__ == "DeterministicAttentionAscendOp"

    def test_get_op_attn_falls_back_to_sdpa(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("attn", device="npu")
        assert type(op).__name__ == "NativeAttentionOp"


# ---------------------------------------------------------------------------
# Backward determinism / invariance
# ---------------------------------------------------------------------------


def _grads(op, q, k, v, grad_out, causal=True, mask=None):
    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)
    out = op(qr, kr, vr, causal=causal, key_padding_mask=mask)
    out.backward(grad_out)
    return qr.grad, kr.grad, vr.grad


@requires_ascend
class TestAscendAttentionGradientDeterminism:
    def test_repeated_backward_bitwise(self):
        dtype = torch.bfloat16
        shape = (2, 8, 2, 128, 128)
        op = _get_op()
        q, k, v = _make_qkv(*shape, dtype, seed=5)
        gg = torch.Generator(device="cpu").manual_seed(9)
        grad_out = torch.randn(shape[0], shape[1], shape[3], _D, dtype=dtype,
                               generator=gg).to("npu")
        first = _grads(op, q, k, v, grad_out)
        for _ in range(100):
            again = _grads(op, q, k, v, grad_out)
            assert torch.equal(first[0], again[0])
            assert torch.equal(first[1], again[1])
            assert torch.equal(first[2], again[2])

    def test_grad_batch_size_invariance(self):
        dtype = torch.bfloat16
        op = _get_op()
        gg = torch.Generator(device="cpu").manual_seed(21)
        small_q, small_k, small_v = _make_qkv(1, 8, 2, 64, 64, dtype, seed=13)
        small_go = torch.randn(1, 8, 64, _D, dtype=dtype, generator=gg).to("npu")
        dq_s, dk_s, dv_s = _grads(op, small_q, small_k, small_v, small_go)
        for batch in (2, 4, 8):
            q, k, v = _make_qkv(batch, 8, 2, 64, 64, dtype, seed=13)
            # Same upstream gradient for the compared batch element (batch 0)
            # and different content for the extra batch entries.
            go = torch.randn(batch, 8, 64, _D, dtype=dtype, generator=gg).to("npu")
            go[0] = small_go[0]
            dq, dk, dv = _grads(op, q, k, v, go)
            assert torch.equal(dq[0], dq_s[0]), f"dq drift at batch={batch}"
            assert torch.equal(dk[0], dk_s[0]), f"dk drift at batch={batch}"
            assert torch.equal(dv[0], dv_s[0]), f"dv drift at batch={batch}"

    def test_grad_block_striding(self):
        # 2 * 8 * 128 = 2048 rows > MAX_BLOCKS (512) versus a one-row-per-block
        # run with the same row 0 content: dQ of row 0 must be bitwise equal.
        # Must be bfloat16: the backward kernel is bf16-only, and float16 would
        # silently take the PyTorch fallback (never exercising block striding).
        dtype = torch.bfloat16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 4, 2, 32, 32, dtype, seed=3)
        gg = torch.Generator(device="cpu").manual_seed(31)
        small_go = torch.randn(1, 4, 32, _D, dtype=dtype, generator=gg).to("npu")
        dq_s, _, _ = _grads(op, small_q, small_k, small_v, small_go)
        big_q, big_k, big_v = _make_qkv(2, 8, 2, 128, 128, dtype, seed=3)
        big_go = torch.randn(2, 8, 128, _D, dtype=dtype, generator=gg).to("npu")
        big_go[:, 0, 0, :] = small_go[0, 0, 0, :]
        big_q[:, 0, 0, :] = small_q[0, 0, 0, :]
        big_k[:, 0, :32, :] = small_k[0, 0, :, :]
        big_v[:, 0, :32, :] = small_v[0, 0, :, :]
        dq, _, _ = _grads(op, big_q, big_k, big_v, big_go)
        assert torch.equal(dq[0, 0, 0], dq_s[0, 0, 0])

    def test_grad_launch2_striding(self):
        # Launch 2 (keys) tasks = B * Hkv * ceil(Skv / 64) * nblk, with
        # nblk = min(16, Sq) = 16 here. B=8, Hkv=4, Skv=256 -> 8*4*4*16 = 2048
        # tasks > MAX_BLOCKS (512) and mergeBlocks (512), so both the key-tile
        # and merge launches grid-stride. The B=1 reference has 256/128 tasks.
        # Batch 0's dK/dV depend only on batch 0's tasks, so they must stay
        # bitwise identical.
        dtype = torch.bfloat16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 8, 4, 128, 256, dtype, seed=61)
        gg = torch.Generator(device="cpu").manual_seed(67)
        small_go = torch.randn(1, 8, 128, _D, dtype=dtype, generator=gg).to("npu")
        dq_s, dk_s, dv_s = _grads(op, small_q, small_k, small_v, small_go, causal=True)
        big_q, big_k, big_v = _make_qkv(8, 8, 4, 128, 256, dtype, seed=61)
        big_go = torch.randn(8, 8, 128, _D, dtype=dtype, generator=gg).to("npu")
        big_q[0] = small_q[0]
        big_k[0] = small_k[0]
        big_v[0] = small_v[0]
        big_go[0] = small_go[0]
        dq, dk, dv = _grads(op, big_q, big_k, big_v, big_go, causal=True)
        assert torch.equal(dq[0], dq_s[0])
        assert torch.equal(dk[0], dk_s[0])
        assert torch.equal(dv[0], dv_s[0])

    def test_grad_launch3_striding(self):
        # Launch 3 (merge) tasks = B * Hkv * ceil(Skv / 64); nblk is 1 for
        # Sq=1. B=8, Hkv=8, Skv=576 -> 8*8*9 = 576 tasks > 512, while the
        # B=1 reference has 72. MergeKeyTile folds the same per-tile partials
        # in the same order regardless of which block owns a task.
        dtype = torch.bfloat16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 8, 8, 1, 576, dtype, seed=71)
        gg = torch.Generator(device="cpu").manual_seed(77)
        small_go = torch.randn(1, 8, 1, _D, dtype=dtype, generator=gg).to("npu")
        dq_s, dk_s, dv_s = _grads(op, small_q, small_k, small_v, small_go, causal=True)
        big_q, big_k, big_v = _make_qkv(8, 8, 8, 1, 576, dtype, seed=71)
        big_go = torch.randn(8, 8, 1, _D, dtype=dtype, generator=gg).to("npu")
        big_q[0] = small_q[0]
        big_k[0] = small_k[0]
        big_v[0] = small_v[0]
        big_go[0] = small_go[0]
        dq, dk, dv = _grads(op, big_q, big_k, big_v, big_go, causal=True)
        assert torch.equal(dq[0], dq_s[0])
        assert torch.equal(dk[0], dk_s[0])
        assert torch.equal(dv[0], dv_s[0])

    def test_masked_v_inf_nan_keeps_grads_finite(self):
        # A masked-out key's V may hold +Inf/NaN. Masking dot = dO.V by
        # multiplying with keep would turn 0 * Inf into NaN, which then makes
        # dS = P * (dot - rowSumNorm) NaN and each `dj != 0` Axpy write NaN
        # into dQ and dK. The kernel must overwrite masked dot lanes with 0.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 2, 32, 96, dtype, seed=73)
        mask = torch.ones(1, 96, dtype=torch.bool, device="npu")
        mask[:, 64:] = False
        v[:, :, 64:, :] = float("inf")
        v[0, 0, 80, 3] = float("nan")
        gg = torch.Generator(device="cpu").manual_seed(79)
        go = torch.randn(1, 4, 32, _D, dtype=dtype, generator=gg).to("npu")
        dq, dk, dv = _grads(op, q, k, v, go, causal=False, mask=mask)
        for name, g in (("dq", dq), ("dk", dk), ("dv", dv)):
            assert torch.isfinite(g).all(), f"{name} poisoned by masked V"
        assert torch.equal(dk[:, :, 64:], torch.zeros_like(dk[:, :, 64:]))
        assert torch.equal(dv[:, :, 64:], torch.zeros_like(dv[:, :, 64:]))

    def test_decode_grads(self):
        # Sq = 1 against a long key window.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 2, 1, 300, dtype, seed=17)
        gg = torch.Generator(device="cpu").manual_seed(33)
        go = torch.randn(1, 4, 1, _D, dtype=dtype, generator=gg).to("npu")
        dq, dk, dv = _grads(op, q, k, v, go, causal=True)
        assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
        first = (dq, dk, dv)
        again = _grads(op, q, k, v, go, causal=True)
        for a, b in zip(first, again):
            assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Padding invariance (bitwise)
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendAttentionPaddingInvariance:
    def test_right_padding_bitwise(self, ):
        # Non-causal: appending masked-out keys must not change a single bit
        # of the output, LSE, dQ/dK/dV. Keys 0..79 are identical in both runs.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 2, 32, 128, dtype, seed=41)
        gg = torch.Generator(device="cpu").manual_seed(43)
        go = torch.randn(2, 4, 32, _D, dtype=dtype, generator=gg).to("npu")
        mask = torch.ones(2, 128, dtype=torch.bool, device="npu")
        mask[:, 80:] = False
        out_p, lse_p = op.forward_with_lse(q, k, v, causal=False, key_padding_mask=mask)
        dq_p, dk_p, dv_p = _grads(op, q, k, v, go, causal=False, mask=mask)

        q2, k2, v2 = q.clone(), k[:, :, :80].contiguous(), v[:, :, :80].contiguous()
        out_s, lse_s = op.forward_with_lse(q2, k2, v2, causal=False)
        dq_s, dk_s, dv_s = _grads(op, q2, k2, v2, go, causal=False)
        assert torch.equal(out_p, out_s)
        assert torch.equal(lse_p, lse_s)
        assert torch.equal(dq_p, dq_s)
        assert torch.equal(dk_p[:, :, :80], dk_s)
        assert torch.equal(dv_p[:, :, :80], dv_s)
        # Masked-out keys receive exactly zero gradient.
        assert torch.equal(dk_p[:, :, 80:], torch.zeros_like(dk_p[:, :, 80:]))
        assert torch.equal(dv_p[:, :, 80:], torch.zeros_like(dv_p[:, :, 80:]))

    def test_left_padding_bitwise(self):
        # Non-causal: shifting the valid keys to start at a later physical
        # offset (left padding) must not change the result bitwise -- the
        # keyBegin-anchored tiling keeps the reduction grouping identical.
        dtype = torch.bfloat16
        op = _get_op()
        pad = 37
        q, k_full, v_full = _make_qkv(1, 4, 2, 16, 100 + pad, dtype, seed=47)
        k = k_full[:, :, pad:].contiguous()
        v = v_full[:, :, pad:].contiguous()
        gg = torch.Generator(device="cpu").manual_seed(49)
        go = torch.randn(1, 4, 16, _D, dtype=dtype, generator=gg).to("npu")
        out_s, lse_s = op.forward_with_lse(q, k, v, causal=False)
        dq_s, dk_s, dv_s = _grads(op, q, k, v, go, causal=False)

        mask = torch.ones(1, 100 + pad, dtype=torch.bool, device="npu")
        mask[:, :pad] = False
        out_p, lse_p = op.forward_with_lse(q, k_full, v_full, causal=False,
                                           key_padding_mask=mask)
        dq_p, dk_p, dv_p = _grads(op, q, k_full, v_full, go, causal=False, mask=mask)
        assert torch.equal(out_p, out_s)
        assert torch.equal(lse_p, lse_s)
        assert torch.equal(dq_p, dq_s)
        assert torch.equal(dk_p[:, :, pad:], dk_s)
        assert torch.equal(dv_p[:, :, pad:], dv_s)

    def test_right_padding_across_key_tile_boundary_bitwise(self):
        # Regression: Hkv=8 with Skv padded from 128 to 192 makes
        # Hkv * ceil(Skv/64) = 16 -> 24. The host used to size the query-block
        # split (nblk/qb) from that product, so the dV/dK fp32 partial-sum
        # grouping changed even though keys 0..127 are identical -- dK/dV
        # drifted despite the keyBegin anchoring. The split now depends only
        # on Sq, so appending a fully-masked 64-key tile is bit-exact.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 16, 8, 128, 192, dtype, seed=53)
        gg = torch.Generator(device="cpu").manual_seed(59)
        go = torch.randn(1, 16, 128, _D, dtype=dtype, generator=gg).to("npu")
        mask = torch.ones(1, 192, dtype=torch.bool, device="npu")
        mask[:, 128:] = False

        dq_p, dk_p, dv_p = _grads(op, q, k, v, go, causal=False, mask=mask)
        q2 = q.clone()
        k2 = k[:, :, :128].contiguous()
        v2 = v[:, :, :128].contiguous()
        dq_s, dk_s, dv_s = _grads(op, q2, k2, v2, go, causal=False)

        assert torch.equal(dq_p, dq_s)
        assert torch.equal(dk_p[:, :, :128], dk_s)
        assert torch.equal(dv_p[:, :, :128], dv_s)
        # The masked tail receives exactly zero gradient.
        assert torch.equal(dk_p[:, :, 128:], torch.zeros_like(dk_p[:, :, 128:]))
        assert torch.equal(dv_p[:, :, 128:], torch.zeros_like(dv_p[:, :, 128:]))
