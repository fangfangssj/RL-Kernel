# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU batch-invariant deterministic GEMM (WS1 #146).

Validates the same properties as the CUDA deterministic op:
1. **Correctness** - output matches the canonical FP32-leaf / BF16-node
   midpoint tree reference within the reduction tolerances.
2. **Batch-invariance** - a row's output (and gradient) is bitwise identical
   regardless of batch size, batch position, or how many AI-core blocks were
   launched (every output row-tile is reduced end-to-end by one block with a
   fixed leaf order; no split-K merge exists).
3. **TP-shard invariance** - contiguous half-K shards combined with one BF16
   add reproduce the full GEMM bitwise (the tree's "one child" property).
"""

import pytest
import torch

from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

# Accuracy tolerance from the gtest contract, "reduction" op class, bf16.
_ATOL = 5.0e-2
_RTOL = 2.0e-2

_K_TREE_LEAF = 32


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
        from rl_engine.backends.ascend.gemm.det_gemm import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "det_gemm_ascend_fwd")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="det_gemm_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    return DetGemmAscendOp()


def _rand(*shape, seed=0):
    # Independent generator per call: batch size must not shift the operand
    # content (a shared generator would make b[0] differ between batch sizes,
    # breaking the batch-invariance comparisons below).
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.bfloat16).to("npu")


def _k_tree_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Canonical FP32-leaf / BF16-node midpoint tree (the CUDA/Triton reference).

    The tree splits in LEAF space (32-element leaves, the kernel's fixed
    reduction granularity), matching the kernel's MidTreeMergeCount exactly.
    Splitting in element space would produce sub-32-element leaves whenever
    K is not 32 * 2**j (e.g. K=12288 -> 24-element leaves), which is a
    different tree than the kernel evaluates.
    """

    a = a.detach().contiguous()
    b = b.detach().contiguous()
    k = a.size(1)
    num_leaves = (k + _K_TREE_LEAF - 1) // _K_TREE_LEAF

    def reduce_range(lo: int, hi: int) -> torch.Tensor:
        # [lo, hi) is a range of LEAF indices.
        if hi - lo == 1:
            start = lo * _K_TREE_LEAF
            end = min(start + _K_TREE_LEAF, k)
            return (a[:, start:end].float() @ b[start:end, :].float()).to(torch.bfloat16)
        midpoint = lo + (hi - lo) // 2
        return reduce_range(lo, midpoint) + reduce_range(midpoint, hi)

    return reduce_range(0, num_leaves)


# ---------------------------------------------------------------------------
# Forward correctness
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmCorrectness:
    @pytest.mark.parametrize(
        "shape",
        [
            (128, 128, 128),  # aligned, single-tile
            (128, 2048, 2048),
            (31, 70, 65),  # ragged scalar-fallback shape
            (1, 32, 32),  # single leaf, no tree merges
            (4, 12288, 64),  # non-power-of-two midpoint tree (Qwen down-proj K)
            # Regression sweep: tail-leaf padding, partial-column tiles, and
            # the DataCopyPad gap-stride fast paths (both layouts).
            (2, 1, 128),  # R=1 tail leaf
            (2, 17, 32),  # R=17 tail leaf, pad < 32 B
            (2, 33, 64),  # R=33 tail leaf, pad == 32 B boundary
            (2, 65, 128),  # R=65 non-power-of-two leaf count
            (2, 96, 128),  # R=96 three full leaves
            (2, 32, 129),  # N=129 partial last tile
            (2, 32, 257),  # N=257 three tiles, partial last tile
            (1, 32768, 32),  # R=32768 max contract depth
            # Real Qwen-family tile shapes and ragged K/N boundaries.
            (1, 4096, 4096),  # single-row M=1, Qwen hidden size
            (128, 4096, 5120),  # Qwen2.5-7B mlp/gate projection dims
            (2, 63, 31),  # K=63, N=31: both non-multiples of 32
            (3, 33, 1),  # N=1 single-column tile
            (5, 129, 96),  # K=129 (tail leaf > 16), 96-row tile boundary
        ],
    )
    def test_forward_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=3), _rand(k, n, seed=4)
        out = op(a, b)
        ref = _k_tree_gemm(a, b)
        assert out.dtype == torch.bfloat16
        assert tuple(out.shape) == (m, n)
        torch.testing.assert_close(out.float(), ref.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize(
        "shape",
        [
            (128, 128, 128),
            (31, 70, 65),
        ],
    )
    def test_forward_fp32_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=5), _rand(k, n, seed=6)
        out = op.forward_fp32(a, b)
        ref = _k_tree_gemm(a, b)
        assert out.dtype == torch.float32
        # FP32 output carries the exact BF16-rounded root; loose bf16-scale
        # tolerance suffices against the reference.
        torch.testing.assert_close(out, ref.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize("shape", [(128, 128, 128), (31, 70, 65), (2, 17, 32), (2, 32, 129)])
    def test_rhs_transposed_layout_matches_forward_bitwise(self, shape):
        m, k, n = shape
        op = _get_op()
        a = _rand(m, k, seed=7)
        bt = _rand(n, k, seed=8)
        expected = op(a, bt.t().contiguous())
        actual = _DetGemmAscendFn_rhs_transposed(a, bt)
        assert actual.is_contiguous()
        assert tuple(actual.shape) == (m, n)
        assert torch.equal(actual, expected)


def _DetGemmAscendFn_rhs_transposed(a, bt):
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    return _C_npu.det_gemm_ascend_fwd_rhs_transposed(a, bt)


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmInvariance:
    @pytest.mark.parametrize(
        "shape",
        [
            (4096, 4096, 12288),  # qkv
            (4096, 4096, 4096),  # o_proj
            (4096, 4096, 14336),  # mlp_up
            (4096, 14336, 4096),  # mlp_dn
            (4096, 4096, 32000),  # lm_head
        ],
    )
    def test_forward_batch_invariance(self, shape):
        # A row's output must not change when other rows join the batch.
        _, k, n = shape
        op = _get_op()
        b = _rand(k, n, seed=0)
        row = _rand(1, k, seed=1)
        out1 = op(row, b)
        big = _rand(64, k, seed=2)
        big[0] = row[0]
        outN = op(big, b)
        assert torch.equal(out1[0], outN[0])

    def test_forward_padding_invariance(self):
        # Padding rows must not affect valid rows' output.
        op = _get_op()
        m, k, n = 100, 4096, 4096
        a, b = _rand(m, k, seed=3), _rand(k, n, seed=4)
        base = op(a, b)
        a_pad = torch.cat([a, _rand(28, k, seed=5)], dim=0)
        padded = op(a_pad, b)
        assert torch.equal(base, padded[:m])

    def test_backward_batch_invariance(self):
        # dA for a row must be invariant to the surrounding batch.
        op = _get_op()
        k, n = 2048, 2048
        b = _rand(k, n, seed=6)
        row = _rand(1, k, seed=7).requires_grad_(True)
        op(row, b).sum().backward()
        g1 = row.grad.clone()
        big = _rand(256, k, seed=8)
        big[0] = row.detach()[0]
        big.requires_grad_(True)
        op(big, b).sum().backward()
        assert torch.equal(g1[0], big.grad[0])

    def test_forward_determinism_100_runs(self):
        # Same input 100 times -> raw-bit identical output (PROTOCOL §4.2).
        op = _get_op()
        m, k, n = 64, 1024, 1024
        a, b = _rand(m, k, seed=21), _rand(k, n, seed=22)
        first = op(a, b)
        for _ in range(99):
            assert torch.equal(op(a, b), first)
        # A different seed produces a different (still deterministic) result.
        a2, b2 = _rand(m, k, seed=23), _rand(k, n, seed=24)
        g1 = op(a2, b2)
        for _ in range(9):
            assert torch.equal(op(a2, b2), g1)

    def test_forward_multi_seed_batch_invariance(self):
        # Batch invariance must hold for every random draw, not just seed 0.
        op = _get_op()
        for seed in range(4):
            a1 = _rand(1, 2048, seed=100 + seed)
            b = _rand(2048, 2048, seed=200 + seed)
            one = op(a1, b)
            big = torch.cat([a1, _rand(63, 2048, seed=300 + seed)], dim=0)
            full = op(big, b)
            assert torch.equal(one[0], full[0])

    def test_tp2_contiguous_k_shards_match_full_bitwise(self):
        # The GEMM tree and the TP collective rank tree must be the same graph:
        # TP=2 (a+b) over contiguous half-K shards matches TP=1 bitwise.
        op = _get_op()
        m, k, n = 4, 12288, 64
        a, b = _rand(m, k, seed=9), _rand(k, n, seed=10)
        half = k // 2
        full = op(a, b)
        part0 = op(a[:, :half].contiguous(), b[:half].contiguous())
        part1 = op(a[:, half:].contiguous(), b[half:].contiguous())
        sharded = part0 + part1
        assert torch.equal(full, sharded), (
            f"full GEMM differed from TP=2 shards at "
            f"{int((full != sharded).sum().item())} elements"
        )


# ---------------------------------------------------------------------------
# Backward correctness
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmBackward:
    def test_backward_matches_tree_reference(self):
        op = _get_op()
        m, k, n = 64, 1024, 1024
        a = _rand(m, k, seed=11).requires_grad_(True)
        b = _rand(k, n, seed=12).requires_grad_(True)
        g = _rand(m, n, seed=13)
        op(a, b).backward(g)
        # The op's autograd backward is the canonical FP32-accumulation
        # rowwise VJP (batch-invariant, matches the gradient-accuracy gold);
        # the reference is therefore the FP32 matmul VJP, not the BF16 tree
        # (whose per-node rounding differs structurally).
        expected_da = (g.float() @ b.detach().float().t()).to(torch.bfloat16)
        expected_db = (a.detach().float().t() @ g.float()).to(torch.bfloat16)
        torch.testing.assert_close(a.grad.float(), expected_da.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(b.grad.float(), expected_db.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize(
        "shape",
        [
            (1, 128, 128),  # short-K weight gradient
            (8, 128, 128),
            (128, 128, 128),
            (128, 96, 64),
            (31, 70, 65),
        ],
    )
    def test_transposed_db_is_canonical_contiguous_and_matches_db(self, shape):
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        tokens, in_features, out_features = shape
        a = _rand(tokens, in_features, seed=14)
        dc = _rand(tokens, out_features, seed=15)

        expected = _C_npu.det_gemm_ascend_db(a, dc).t().contiguous()
        actual = _C_npu.det_gemm_ascend_db_transposed(a, dc)

        assert tuple(actual.shape) == (out_features, in_features)
        assert tuple(actual.stride()) == (in_features, 1)
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)

    def test_da_physical_transpose_contract_matches_fwd_bitwise(self):
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        op = _get_op()
        m, k, n = 128, 128, 128
        dc = _rand(m, n, seed=16)
        b = _rand(k, n, seed=17)

        expected = op(dc, b.t().contiguous())
        actual = _C_npu.det_gemm_ascend_da(dc, b)

        assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# Path regressions: multi-tile launches, FP32 accumulation, and the Qwen3
# vocabulary width (nd2nz source-stride limit).
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmPathRegressions:
    @pytest.mark.parametrize("shape", [(256, 512, 1024), (192, 96, 512)])
    def test_forward_fp32_multi_tile(self, shape):
        # > 20 output tiles so the per-block item striding loops more than once.
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=31), _rand(k, n, seed=32)
        out = op.forward_fp32(a, b)
        ref = _k_tree_gemm(a, b)
        assert out.dtype == torch.float32
        assert tuple(out.shape) == (m, n)
        torch.testing.assert_close(out, ref.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize(
        "shape",
        [
            (256, 512, 512),  # multi-tile, R > 128
            (31, 70, 65),  # ragged tail
            (1, 129, 31),  # single row, tail leaf + tail column tile
        ],
    )
    def test_accum_fp32_matches_single_rounding_reference(self, shape):
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        m, k, n = shape
        a, b = _rand(m, k, seed=33), _rand(k, n, seed=34)
        out = _C_npu.det_gemm_ascend_fwd_accum_bf16(a, b)
        # The accumulate path reduces all of K in FP32 and rounds once.
        ref = (a.float() @ b.float()).to(torch.bfloat16)
        assert tuple(out.shape) == (m, n)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref.float(), atol=_ATOL, rtol=_RTOL)
        # Same inputs, same bits -- repeated 25 times.
        first = out
        for _ in range(24):
            assert torch.equal(_C_npu.det_gemm_ascend_fwd_accum_bf16(a, b), first)

    def test_linear_backward_handles_qwen_vocabulary_width(self):
        from rl_engine.backends.ascend.gemm.det_gemm import _DetLinearAscendFn

        # The reduction (input gradient) and the output width (weight gradient)
        # both exceed the 65535 nd2nz source stride; the host entries must split
        # them and still return the exact BF16 gradient.
        tokens, vocab_size, hidden_size = 1, 151936, 16
        a = _rand(tokens, hidden_size, seed=35).requires_grad_(True)
        weight = _rand(vocab_size, hidden_size, seed=36).requires_grad_(True)
        grad_out = _rand(tokens, vocab_size, seed=37)

        _DetLinearAscendFn.apply(a, weight).backward(grad_out)

        expected_da = (grad_out.float() @ weight.detach().float()).to(torch.bfloat16)
        expected_dweight = (grad_out.float().t() @ a.detach().float()).to(torch.bfloat16)
        assert tuple(a.grad.shape) == (tokens, hidden_size)
        assert tuple(weight.grad.shape) == (vocab_size, hidden_size)
        torch.testing.assert_close(a.grad.float(), expected_da.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(
            weight.grad.float(), expected_dweight.float(), atol=_ATOL, rtol=_RTOL
        )

    def test_forward_width_beyond_nd2nz_stride_is_rejected(self):
        # A [R, N] rhs with N past the 16-bit nd2nz source stride used to be
        # silently truncated; it must now fail loudly.
        op = _get_op()
        a, b = _rand(1, 64, seed=38), _rand(64, 70000, seed=39)
        try:
            op(a, b)
        except RuntimeError as err:
            assert "nd2nz" in str(err)
        else:
            pytest.skip("architecture has 32-bit nd2nz strides; no limit to enforce")

    def test_empty_m_returns_empty_tensor(self):
        # M == 0 must return the properly shaped empty tensor, not an error.
        op = _get_op()
        a, b = _rand(0, 32, seed=40), _rand(32, 16, seed=41)
        out = op(a, b)
        assert tuple(out.shape) == (0, 16)
        assert out.numel() == 0

    def test_forward_accum_fp32_matches_fp32_reference(self):
        # The exact FP32 read-out (Fixpipe<float, float>, NoQuant) carries no
        # intermediate rounding: it must match the FP32 matmul tightly.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        for shape in [(4, 512, 512), (1, 129, 31), (2, 17, 64)]:
            m, k, n = shape
            a, b = _rand(m, k, seed=43), _rand(k, n, seed=44)
            out = _C_npu.det_gemm_ascend_fwd_accum_fp32(a, b)
            ref = a.float() @ b.float()
            assert out.dtype == torch.float32
            assert tuple(out.shape) == (m, n)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=2e-3)

    @pytest.mark.parametrize("shape", [(2, 70000, 16), (2, 16, 70000)])
    def test_accum_handles_wide_reduction_or_output(self, shape):
        # R > 65535 exercises K-chunked partial sums added in FP32; N > 65535
        # exercises output-column chunking. The BF16 wrapper must round once,
        # after all FP32 partials are folded, rather than per chunk.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        m, k, n = shape
        a, b = _rand(m, k, seed=45), _rand(k, n, seed=46)
        ref32 = a.float() @ b.float()
        out32 = _C_npu.det_gemm_ascend_fwd_accum_fp32(a, b)
        assert tuple(out32.shape) == (m, n)
        torch.testing.assert_close(out32, ref32, atol=2e-2, rtol=2e-3)
        out16 = _C_npu.det_gemm_ascend_fwd_accum_bf16(a, b)
        assert out16.dtype == torch.bfloat16
        torch.testing.assert_close(
            out16.float(), ref32.to(torch.bfloat16).float(), atol=_ATOL, rtol=_RTOL
        )

    def test_linear_backward_dweight_uses_fp32_accum(self):
        # tokens = 64 (two leaves): the old dweight path used the BF16 tree.
        # The new path must be bitwise identical to the FP32-accumulation GEMM
        # on the transposed operands, and numerically the FP32 reference.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu, _DetLinearAscendFn

        tokens, in_features, out_features = 64, 512, 64
        a = _rand(tokens, in_features, seed=50).requires_grad_(True)
        weight = _rand(out_features, in_features, seed=51).requires_grad_(True)
        grad_out = _rand(tokens, out_features, seed=52)

        _DetLinearAscendFn.apply(a, weight).backward(grad_out)

        expected = _C_npu.det_gemm_ascend_fwd_accum_bf16(
            a.detach().t().contiguous(), grad_out
        ).t().contiguous()
        assert tuple(weight.grad.shape) == (out_features, in_features)
        assert torch.equal(weight.grad, expected)
        # The accumulate path is not the BF16 leaf tree that the plain
        # db_transposed entry evaluates, so the dweight must differ from it.
        tree = _C_npu.det_gemm_ascend_db_transposed(a.detach(), grad_out)
        assert not torch.equal(weight.grad, tree)
        fp32_ref = (grad_out.float().t() @ a.detach().float()).to(torch.bfloat16)
        torch.testing.assert_close(
            weight.grad.float(), fp32_ref.float(), atol=_ATOL, rtol=_RTOL
        )

    def test_linear_backward_tokens_beyond_tree_limit(self):
        # 33000 > the BF16-tree cap (32768) but <= the nd2nz stride. The
        # dweight FP32-accumulation path must run instead of raising.
        from rl_engine.backends.ascend.gemm.det_gemm import _DetLinearAscendFn

        tokens, in_features, out_features = 33000, 8, 16
        a = _rand(tokens, in_features, seed=53).requires_grad_(True)
        weight = _rand(out_features, in_features, seed=54).requires_grad_(True)
        grad_out = _rand(tokens, out_features, seed=55)

        _DetLinearAscendFn.apply(a, weight).backward(grad_out)

        assert tuple(a.grad.shape) == (tokens, in_features)
        assert tuple(weight.grad.shape) == (out_features, in_features)
        expected_da = (grad_out.float() @ weight.detach().float()).to(torch.bfloat16)
        expected_dw = (grad_out.float().t() @ a.detach().float()).to(torch.bfloat16)
        torch.testing.assert_close(a.grad.float(), expected_da.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(
            weight.grad.float(), expected_dw.float(), atol=_ATOL, rtol=_RTOL
        )

    def test_linear_backward_zero_tokens(self):
        # M == 0 end-to-end backward: dA is empty, dweight is exactly zero.
        from rl_engine.backends.ascend.gemm.det_gemm import _DetLinearAscendFn

        tokens, in_features, out_features = 0, 64, 32
        a = _rand(tokens, in_features, seed=56).requires_grad_(True)
        weight = _rand(out_features, in_features, seed=57).requires_grad_(True)
        grad_out = _rand(tokens, out_features, seed=58)

        _DetLinearAscendFn.apply(a, weight).backward(grad_out)

        assert tuple(a.grad.shape) == (0, in_features)
        assert tuple(weight.grad.shape) == (out_features, in_features)
        assert torch.equal(weight.grad, torch.zeros_like(weight.grad))

    def test_detgemm_backward_zero_rows(self):
        op = _get_op()
        k, n = 64, 32
        a = _rand(0, k, seed=59).requires_grad_(True)
        b = _rand(k, n, seed=60).requires_grad_(True)
        grad_out = _rand(0, n, seed=61)

        op(a, b).backward(grad_out)

        assert tuple(a.grad.shape) == (0, k)
        assert tuple(b.grad.shape) == (k, n)
        assert torch.equal(b.grad, torch.zeros_like(b.grad))

    def test_db_entries_zero_tokens(self):
        # The gemm-weight entries must return correctly shaped zeros for an
        # empty token reduction instead of tripping the R > 0 check.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        a = _rand(0, 8, seed=62)
        dc = _rand(0, 16, seed=63)
        db = _C_npu.det_gemm_ascend_db(a, dc)
        dbt = _C_npu.det_gemm_ascend_db_transposed(a, dc)
        dbt_accum = _C_npu.det_gemm_ascend_db_transposed_accum(a, dc)
        assert tuple(db.shape) == (8, 16)
        assert tuple(dbt.shape) == (16, 8)
        assert tuple(dbt_accum.shape) == (16, 8)
        assert dbt_accum.abs().sum().item() == 0.0

        da = _C_npu.det_gemm_ascend_da(dc, _rand(8, 16, seed=64))
        assert tuple(da.shape) == (0, 8)
        assert da.numel() == 0

    def test_accum_pipe_fix_loop_stability(self):
        # M=1 with N > DEFAULT_MAX_BLOCKS * N_TILE (20 * 128 = 2560), so every
        # output tile runs ProcessAccumAiv, which now frees the GM leaf scratch
        # from PIPE_MTE2. Strict early-return rows==0 lanes used to signal an
        # empty PIPE_MTE3, racing the AIC's next scratch write. Loop dozens of
        # times to surface any residual race.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        op = _get_op()
        m, k, n = 1, 64, 32 * 128
        a, b = _rand(m, k, seed=66), _rand(k, n, seed=67)
        first32 = _C_npu.det_gemm_ascend_fwd_accum_fp32(a, b)
        first16 = _C_npu.det_gemm_ascend_fwd_accum_bf16(a, b)
        for _ in range(40):
            assert torch.equal(_C_npu.det_gemm_ascend_fwd_accum_fp32(a, b), first32)
            assert torch.equal(_C_npu.det_gemm_ascend_fwd_accum_bf16(a, b), first16)
        torch.testing.assert_close(first32, a.float() @ b.float(), atol=1e-2, rtol=2e-3)
        # End-to-end backward (accumulate dA / dB) repeated.
        ag = a.detach().requires_grad_(True)
        bg = b.detach().requires_grad_(True)
        grad_out = _rand(m, n, seed=68)
        op(ag, bg).backward(grad_out)
        ga, gb = ag.grad.clone(), bg.grad.clone()
        for _ in range(15):
            ag.grad = None
            bg.grad = None
            op(ag, bg).backward(grad_out)
            assert torch.equal(ag.grad, ga)
            assert torch.equal(bg.grad, gb)
