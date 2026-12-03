# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU prefix-shared fused attention.

Validates the same properties as the CUDA prefix-shared op:
1. **Correctness** - output matches the ``NativeAttentionOp.forward_fp32``
   ground truth (full softmax over the shared K/V, no causal mask) within the
   reduction tolerances.
2. **Batch-invariance** - a query row's output is bitwise identical regardless
   of batch size, batch position, or how many AI-core blocks were launched
   (each (bs, g, 64-row block) item is processed end-to-end by one block).
"""

import math

import pytest
import torch

from rl_engine.reference.attention.standard_attn import NativeAttentionOp

_D = 128

# Accuracy tolerance from the gtest contract, "attention" op class.
_ATOL = {torch.bfloat16: 5.0e-2}
_RTOL = {torch.bfloat16: 2.0e-2}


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
        from rl_engine.backends.ascend.attention.prefix_shared_attn import (
            _NPU_EXT_AVAILABLE,
            _C_npu,
        )
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "prefix_shared_attention_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="prefix_shared_attention_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.attention.prefix_shared_attn import PrefixSharedAttentionAscendOp

    return PrefixSharedAttentionAscendOp()


def _gold(q, k, v):
    """fp32 ground truth: softmax(Q K^T / sqrt(D)) V over the shared K/V."""
    return NativeAttentionOp().forward_fp32(
        q,
        k.unsqueeze(1),  # [bs, 1, Skv, D]: every G group shares the same KV head
        v.unsqueeze(1),
        causal=False,
        scale=1.0 / math.sqrt(_D),
    )


def _make_qkv(batch, groups, sq, skv, dtype, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(batch, groups, sq, _D, dtype=dtype, generator=generator).to("npu")
    k = torch.randn(batch, skv, _D, dtype=dtype, generator=generator).to("npu")
    v = torch.randn(batch, skv, _D, dtype=dtype, generator=generator).to("npu")
    return q, k, v


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendPrefixSharedAttentionCorrectness:
    def test_basic(self):
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 65, 130, torch.bfloat16)  # ragged Sq/Skv
        out = op(q, k, v)
        gold = _gold(q, k, v)
        assert out.dtype == torch.bfloat16
        assert out.shape == (2, 4, 65, _D)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_exact_tiles(self):
        op = _get_op()
        q, k, v = _make_qkv(2, 8, 64, 64, torch.bfloat16)  # one Q block, one KV tile
        out = op(q, k, v)
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_decode_window(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 16, 1, 512, torch.bfloat16)  # Sq << Skv, 8 KV tiles
        out = op(q, k, v)
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_long_prefix_multi_tile(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 2, 32, 1024, torch.bfloat16)  # 16 KV tiles
        out = op(q, k, v)
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_shared_kv_across_groups(self):
        # Every G group attends over the exact same K/V; a G-sweep must match
        # the per-group reference (and be bitwise equal across G for equal q).
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 32, 96, torch.bfloat16)
        q[0, 1, :, :] = q[0, 0, :, :]  # force identical query rows in 2 groups
        out = op(q, k, v)
        assert torch.equal(out[0, 0], out[0, 1])
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendPrefixSharedAttentionBatchInvariance:
    def test_batch_size_1_vs_n(self):
        # The same (b=0, g=0, row 0) content computed alone vs embedded in a
        # larger batch must be bitwise identical. (Content is copied in
        # explicitly: CPU bf16 randn consumes two fp32 draws per element, so
        # same-seed tensors of different batch sizes would not line up.)
        dtype = torch.bfloat16
        op = _get_op()
        q1, k1, v1 = _make_qkv(1, 4, 64, 64, dtype, seed=7)
        alone = op(q1, k1, v1)[0, 0, 0, :].clone()
        for batch in (2, 4, 8):
            q, k, v = _make_qkv(batch, 4, 64, 64, dtype, seed=7)
            q[0, 0, 0, :] = q1[0, 0, 0, :]
            k[0, :, :] = k1[0, :, :]
            v[0, :, :] = v1[0, :, :]
            in_batch = op(q, k, v)[0, 0, 0, :].clone()
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # One fixed query row embedded at several positions (spanning both
        # 64-row query blocks) must give the bitwise-identical output at each.
        dtype = torch.bfloat16
        op = _get_op()
        q1, k1, v1 = _make_qkv(1, 1, 1, 64, dtype, seed=11)
        baseline = op(q1, k1, v1)[0, 0, 0, :].clone()
        q, k, v = _make_qkv(2, 4, 128, 64, dtype, seed=11)
        k[0, :, :] = k1[0, :, :]
        v[0, :, :] = v1[0, :, :]
        for pos in (0, 63, 64, 127):
            q[0, 0, pos, :] = q1[0, 0, 0, :]
        out = op(q, k, v)
        for pos in (0, 63, 64, 127):
            assert torch.equal(baseline, out[0, 0, pos, :]), f"drift at position={pos}"

    def test_block_striding(self):
        # The strided run below has 8 * 16 * (320/64) = 640 work items, far
        # more than the vector-core block count (40 on 910B, queried from the
        # device), so items are strided across blocks; numerics must not
        # depend on block assignment. The 1-item run and the strided run must
        # give the bitwise-identical rows for the same content.
        dtype = torch.bfloat16
        op = _get_op()
        small_q, small_k, small_v = _make_qkv(1, 1, 64, 64, dtype, seed=3)
        small = op(small_q, small_k, small_v)
        big_q, big_k, big_v = _make_qkv(8, 16, 320, 64, dtype, seed=3)
        big_q[0, 0, :64, :] = small_q[0, 0, :, :]
        big_k[0, :, :] = small_k[0, :, :]
        big_v[0, :, :] = small_v[0, :, :]
        big = op(big_q, big_k, big_v)
        assert torch.equal(big[0, 0, :64, :], small[0, 0, :, :])

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        q, k, v = _make_qkv(2, 4, 128, 128, dtype, seed=5)
        op = _get_op()
        first = op(q, k, v)
        for _ in range(3):
            again = op(q, k, v)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendPrefixSharedAttentionValidation:
    def test_rejects_fp32(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 32, 32, torch.float32)
        with pytest.raises(ValueError, match="only BF16"):
            op(q, k, v)

    def test_rejects_fp16(self):
        op = _get_op()
        q, k, v = _make_qkv(1, 4, 32, 32, torch.float16)
        with pytest.raises(ValueError, match="only BF16"):
            op(q, k, v)

    def test_rejects_bad_head_dim(self):
        op = _get_op()
        q = torch.randn(1, 4, 32, 64, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 64, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 32, 64, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="head dim D must be 128"):
            op(q, k, v)

    def test_rejects_4d_kv(self):
        op = _get_op()
        q = torch.randn(1, 4, 32, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 1, 32, 128, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 1, 32, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="k/v 3-D"):
            op(q, k, v)

    def test_rejects_kv_length_mismatch(self):
        op = _get_op()
        q = torch.randn(1, 4, 32, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 128, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 64, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="key length mismatch"):
            op(q, k, v)

    def test_rejects_zero_query_len(self):
        op = _get_op()
        q = torch.randn(1, 4, 0, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 128, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 32, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="must be positive"):
            op(q, k, v)

    def test_rejects_zero_kv_len(self):
        op = _get_op()
        q = torch.randn(1, 4, 4, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 0, 128, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 0, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="must be positive"):
            op(q, k, v)

    def test_rejects_zero_groups(self):
        op = _get_op()
        q = torch.randn(1, 0, 4, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 128, device="npu", dtype=torch.bfloat16)
        v = torch.randn(1, 32, 128, device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="G must be positive"):
            op(q, k, v)

    def test_rejects_cpu_tensors(self):
        op = _get_op()
        q = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 32, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 32, 128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="must be NPU tensors"):
            op(q, k, v)


# ---------------------------------------------------------------------------
# Shape sweep: real Qwen-ish shapes, unaligned lengths, boundaries, seeds
# ---------------------------------------------------------------------------

# (bs, G, Sq, Skv) mixes of Qwen-ish prefill/decode, unaligned and boundary
# sizes; every entry must match the fp32 ground truth over multiple seeds.
_SHAPE_SWEEP = [
    (2, 4, 65, 130),     # issue shape (ragged Sq and Skv)
    (2, 4, 65, 131),     # unaligned Skv, tail tile of 3 keys
    (2, 4, 65, 64),      # exact single key tile
    (1, 3, 1, 130),      # single-row decode
    (1, 3, 1, 63),       # len_kv < tile
    (1, 1, 1, 1),        # minimum sizes
    (1, 1, 8, 8),        # tiny both dimensions
    (3, 5, 129, 257),    # odd batch/groups, both ragged
    (2, 16, 1, 1024),    # Qwen-ish decode, G=16
    (2, 8, 128, 512),    # Qwen-ish prefill
    (1, 8, 320, 1024),   # Qwen-ish long prefill (>1 query block)
    (1, 32, 1, 2048),    # Qwen-ish decode, G=32, long cache
    (2, 2, 64, 64),      # exact tiles
]


@requires_ascend
class TestAscendPrefixSharedAttentionShapes:
    @pytest.mark.parametrize("shape", _SHAPE_SWEEP)
    @pytest.mark.parametrize("seed", [0, 1, 7])
    def test_shape_seed_sweep(self, shape, seed):
        op = _get_op()
        q, k, v = _make_qkv(*shape, torch.bfloat16, seed=seed)
        out = op(q, k, v)
        assert out.shape == (shape[0], shape[1], shape[2], _D)
        assert out.dtype == torch.bfloat16
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        ), f"shape={shape} seed={seed}"

    def test_repeated_runs_100_deterministic(self):
        # Raw-bit determinism over 100 repeats of the same inputs.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 65, 130, dtype, seed=3)
        first = op(q, k, v)
        for _ in range(100):
            again = op(q, k, v)
            assert torch.equal(first, again)

    def test_kv_growth_dead_tail_bitwise_stable(self):
        # Growing the cache by one whole tile of keys whose scores are so low
        # that exp(score - rowMax) underflows to exactly 0 must leave every
        # output bit unchanged: the tile max never wins, rescale is exp(0) = 1,
        # and the P@V update adds 0 * v. This is the KV-growth invariance the
        # kernel promises (a new far-away tile is numerically inert), and it
        # must hold bitwise, not just within tolerance.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 2, 64, 128, dtype, seed=13)
        q = q.abs()  # keep every q.k dot with the -1e4 tail strongly negative
        base = op(q, k, v)
        # q is >= 0 elementwise, so q . (-1e4 * ones) <= -1e4 * sum(q) is far
        # below any live score: (score - rowMax) * SCALE underflows fp32 exp.
        dead_k = torch.full((1, 64, _D), -1.0e4, dtype=dtype).to("npu")
        dead_v = torch.randn(1, 64, _D, dtype=dtype).to("npu")
        k2 = torch.cat([k, dead_k], dim=1).contiguous()
        v2 = torch.cat([v, dead_v], dim=1).contiguous()
        grown = op(q, k2, v2)
        assert torch.equal(base, grown)
        gold = _gold(q, k2, v2)
        assert torch.allclose(
            grown.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    @pytest.mark.parametrize("sq", [2, 7, 9, 15, 16, 17, 31, 33, 63, 73])
    @pytest.mark.parametrize("seed", [0, 5])
    def test_query_block_tail_sweep(self, sq, seed):
        # rowsR grows 8 -> 16 -> 32 -> 64 across these Sq values; 73 spans a
        # full 64-row block plus a 9-row ragged tail, and every odd Sq leaves
        # a partial lane count inside its width. All must match the fp32
        # reference (the kernel keeps the per-row reduction order fixed).
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 2, sq, 130, dtype, seed=seed)
        out = op(q, k, v)
        assert out.shape == (1, 2, sq, _D)
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        ), f"Sq={sq} seed={seed}"

    @pytest.mark.parametrize("small,wide", [(2, 8), (7, 8), (9, 16), (15, 16),
                                            (17, 32), (31, 32), (33, 64), (63, 64)])
    def test_row_width_bucket_bitwise(self, small, wide):
        # Every row's instruction stream depends only on how the live row
        # count rounds up to a power of two (rowsR), so a row computed in a
        # narrow block must be bitwise identical inside a block that rounds to
        # the same rowsR. This covers rowsR = 8 / 16 / 32 / 64.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 2, wide, 130, dtype, seed=27)
        narrow = op(q[:, :, :small, :].contiguous(), k, v)
        full = op(q, k, v)
        assert torch.equal(narrow, full[:, :, :small, :]), (
            f"rowsR bucket drift for {small} vs {wide} rows"
        )

    def test_decode_multi_item_strided(self):
        # Sq == 1 with bs * G = 4 * 16 = 64 items > the vector-core count (40),
        # so each block runs the persistent item loop more than once. The same
        # row must be bitwise identical to a single-item decode call that
        # copies its q/k/v: block assignment must not leak into the bits.
        dtype = torch.bfloat16
        op = _get_op()
        q1, k1, v1 = _make_qkv(1, 1, 1, 130, dtype, seed=41)
        single = op(q1, k1, v1)[0, 0, 0, :].clone()
        q, k, v = _make_qkv(4, 16, 1, 130, dtype, seed=41)
        q[0, 0, 0, :] = q1[0, 0, 0, :]
        k[0, :, :] = k1[0, :, :]
        v[0, :, :] = v1[0, :, :]
        out = op(q, k, v)
        assert torch.equal(out[0, 0, 0, :], single)
        gold = _gold(q, k, v)
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_non_contiguous_inputs(self):
        # The public op contiguifies its inputs, so strided views (a row slice
        # of a larger q, a sliced k/v with a storage offset) must produce the
        # exact same bits as the contiguous copies.
        dtype = torch.bfloat16
        op = _get_op()
        q_pad, k_pad, v_pad = _make_qkv(2, 3, 67, 195, dtype, seed=51)
        q = q_pad[:, :, 1:, :]          # non-contiguous on the Sq axis
        k = k_pad[:, 2:132, :]          # non-contiguous view with offset
        v = v_pad[:, 2:132, :]
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        out = op(q, k, v)
        ref = op(q.contiguous(), k.contiguous(), v.contiguous())
        assert torch.equal(out, ref)
        gold = _gold(q.contiguous(), k.contiguous(), v.contiguous())
        assert torch.allclose(
            out.float(), gold, atol=_ATOL[torch.bfloat16], rtol=_RTOL[torch.bfloat16]
        )

    def test_row_block_tail_matches_full_block(self):
        # A query row's output is bitwise independent of how many rows share
        # its 64-row block: 65 rows means row 64 lands in a 1-row block.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(1, 2, 65, 130, dtype, seed=21)
        ragged = op(q, k, v)
        q1 = q[:, :, 64:, :].contiguous()
        single = op(q1, k, v)
        assert torch.equal(ragged[:, :, 64:, :], single)

    @pytest.mark.parametrize("skv", [1, 33, 63, 64, 130, 131, 1024])
    def test_decode_row_bitwise_matches_block_row(self, skv):
        # The Sq == 1 decode path packs 32 keys per QK pass, folds the key max
        # as a tree and fuses the P@V halves; all three must stay bitwise
        # identical to the same query row computed inside a full 64-row block
        # (the general lane path), across exact/partial/remainder key counts.
        dtype = torch.bfloat16
        op = _get_op()
        q1, k, v = _make_qkv(1, 2, 1, skv, dtype, seed=31)
        single = op(q1, k, v)[0, 0, 0, :].clone()
        q64, k64, v64 = _make_qkv(1, 2, 64, skv, dtype, seed=31)
        q64[0, 0, 0, :] = q1[0, 0, 0, :]
        k64[0, :, :] = k[0, :, :]
        v64[0, :, :] = v[0, :, :]
        block = op(q64, k64, v64)[0, 0, 0, :].clone()
        assert torch.equal(single, block), f"decode row drift at skv={skv}"

    def test_decode_repeated_runs_100_deterministic(self):
        # Raw-bit determinism of the Sq == 1 path over a long, multi-tile cache.
        dtype = torch.bfloat16
        op = _get_op()
        q, k, v = _make_qkv(2, 4, 1, 1024, dtype, seed=17)
        first = op(q, k, v)
        for _ in range(100):
            assert torch.equal(first, op(q, k, v))
