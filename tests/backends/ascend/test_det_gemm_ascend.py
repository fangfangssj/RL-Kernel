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
# Small-shape fast path
# ---------------------------------------------------------------------------

_SMALL_PATH_AVAILABLE = _ascend_kernel_available() and hasattr(
    __import__("rl_engine.backends.ascend.gemm.det_gemm", fromlist=["_C_npu"])._C_npu,
    "det_gemm_ascend_fwd_force_path",
)

requires_small_path = pytest.mark.skipif(
    not _SMALL_PATH_AVAILABLE,
    reason="small-shape kernel path hook not compiled into this _C_npu build.",
)

# Ragged / boundary shapes that exercise every small-path branch: full and
# partial leaves (R % 32), single-column and merged column groups (N % 128),
# a single row (leaf-interleaved mode), row groups, and a merged K tail.
_SMALL_PATH_SHAPES = [
    (128, 128, 128),  # issue shape
    (1, 128, 128),  # single row: leaf-interleaved streams
    (2, 128, 128),
    (31, 128, 128),
    (65, 128, 128),
    (129, 128, 128),
    (256, 128, 128),
    (2, 1, 128),  # R=1 tail leaf
    (2, 17, 32),  # R=17 tail leaf
    (2, 33, 64),  # R=33 tail leaf
    (2, 96, 128),
    (128, 31, 128),  # partial tail leaf, wide row group
    (128, 65, 128),
    (128, 129, 128),
    (128, 128, 1),  # N=1: single narrow column group
    (128, 128, 31),
    (128, 128, 65),  # merged narrow tail group
    (128, 128, 129),  # merged narrow tail group
    (128, 128, 255),
    (128, 128, 257),
    (31, 70, 65),  # ragged scalar-fallback shape
    (1, 32, 32),  # single leaf, no tree merges
    (64, 12288, 64),  # generic path (R above the small threshold)
    (1, 3584, 3584),  # Qwen decode
    (8, 3584, 3584),  # Qwen small prefill
]


@requires_ascend
@requires_small_path
class TestAscendDetGemmSmallPath:
    @pytest.mark.parametrize("shape", _SMALL_PATH_SHAPES)
    def test_small_path_is_bitwise_identical_to_generic(self, shape):
        """Both kernels evaluate the same tree, so they must agree bitwise."""
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        m, k, n = shape
        a, b = _rand(m, k, seed=21), _rand(k, n, seed=22)
        for output_fp32 in (False, True):
            generic = _C_npu.det_gemm_ascend_fwd_force_path(a, b, 1, output_fp32)
            small = _C_npu.det_gemm_ascend_fwd_force_path(a, b, 2, output_fp32)
            fused = _C_npu.det_gemm_ascend_fwd_force_path(a, b, 3, output_fp32)
            assert torch.equal(generic, small), f"small path differs for {shape}"
            assert torch.equal(generic, fused), f"fused small path differs for {shape}"

    @pytest.mark.parametrize("shape", [(128, 128, 128), (8, 384, 512), (1, 2048, 3072)])
    def test_small_path_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=23), _rand(k, n, seed=24)
        out = op(a, b)
        torch.testing.assert_close(
            out.float(), _k_tree_gemm(a, b).float(), atol=_ATOL, rtol=_RTOL
        )

    def test_small_path_batch_invariance(self):
        # A single row's result must not depend on the other rows of the batch
        # (or on how the block's row groups are formed).
        op = _get_op()
        k, n = 512, 384
        b = _rand(k, n, seed=25)
        row = _rand(1, k, seed=26)
        out1 = op(row, b)
        big = _rand(65, k, seed=27)
        big[0] = row[0]
        out65 = op(big, b)
        assert torch.equal(out1[0], out65[0])

    def test_small_path_padding_invariance(self):
        op = _get_op()
        m, k, n = 37, 512, 384
        a, b = _rand(m, k, seed=28), _rand(k, n, seed=29)
        base = op(a, b)
        padded = op(torch.cat([a, _rand(11, k, seed=30)], dim=0), b)
        assert torch.equal(base, padded[:m])

    def test_small_path_tp2_contiguous_k_shards_match_full_bitwise(self):
        # The TP=2 contract must also hold on the small-shape path.
        op = _get_op()
        m, k, n = 8, 1024, 384
        a, b = _rand(m, k, seed=31), _rand(k, n, seed=32)
        half = k // 2
        full = op(a, b)
        sharded = op(a[:, :half].contiguous(), b[:half].contiguous()) + op(
            a[:, half:].contiguous(), b[half:].contiguous()
        )
        assert torch.equal(full, sharded)

    @pytest.mark.parametrize("seed", [101, 202, 303])
    def test_small_path_multi_seed_accuracy(self, seed):
        m, k, n = 17, 200, 130
        op = _get_op()
        a, b = _rand(m, k, seed=seed), _rand(k, n, seed=seed + 1)
        out = op(a, b)
        torch.testing.assert_close(
            out.float(), _k_tree_gemm(a, b).float(), atol=_ATOL, rtol=_RTOL
        )

    def test_small_path_determinism_100_runs(self):
        m, k, n = 32, 256, 192
        op = _get_op()
        a, b = _rand(m, k, seed=41), _rand(k, n, seed=42)
        first = op(a, b)
        for _ in range(100):
            assert torch.equal(op(a, b), first)
