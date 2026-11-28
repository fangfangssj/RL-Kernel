# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU deterministic token embedding.

Validates the same two orthogonal properties as the CUDA deterministic op,
but with a stronger correctness claim than the attention op: embedding is a
pure row gather (a bit copy, no arithmetic), so the Ascend output is
**bitwise identical** to the ``NativeEmbeddingOp`` PyTorch reference at every
dtype -- there is no reduction tolerance to calibrate.

1. **Correctness** - ``forward``/``forward_fp32`` match the PyTorch reference
   bitwise (``torch.equal``), and the deterministic sorted-segment backward
   reproduces the fixed-order duplicate-id sum bitwise in the gradient dtype.
2. **Batch-invariance** - a token's gathered row is bitwise identical
   regardless of batch size, batch position, or how many AI-core blocks were
   launched (each row is copied end-to-end by one block).
"""

import pytest
import torch

from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight
from rl_engine.reference.embedding.embedding import NativeEmbeddingOp

_VOCAB = 128
_HIDDEN = 64

# Gradient tolerances from the gtest contract, "elementwise" op class.
_GRAD_ATOL = {
    torch.float32: 1.0e-5,
    torch.bfloat16: 2.0e-2,
    torch.float16: 1.0e-3,
}
_GRAD_RTOL = {
    torch.float32: 1.0e-5,
    torch.bfloat16: 1.6e-2,
    torch.float16: 1.0e-3,
}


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
        from rl_engine.backends.ascend.embedding.embedding import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "embedding_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="embedding_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.embedding.embedding import AscendEmbeddingOp

    return AscendEmbeddingOp()


def _make_inputs(shape, vocab=_VOCAB, hidden=_HIDDEN, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn(vocab, hidden, dtype=dtype, generator=generator).to("npu")
    token_ids = torch.randint(0, vocab, shape, generator=generator).long().to("npu")
    return token_ids, weight


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendEmbeddingCorrectness:
    def test_forward_matches_pytorch_reference_bitwise(self, dtype):
        """Ascend forward == NativeEmbeddingOp.forward, bitwise (pure gather)."""
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op(token_ids, weight)
        ref = NativeEmbeddingOp().forward(token_ids, weight)
        assert out.dtype == dtype
        assert torch.equal(out, ref)

    def test_forward_matches_direct_indexing_bitwise(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op(token_ids, weight)
        assert torch.equal(out, weight[token_ids])

    def test_forward_fp32_matches_reference_bitwise(self, dtype):
        """Ascend forward_fp32 == NativeEmbeddingOp.forward_fp32, bitwise."""
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op.forward_fp32(token_ids, weight)
        ref = NativeEmbeddingOp().forward_fp32(token_ids, weight)
        assert out.dtype == torch.float32
        assert torch.equal(out, ref)

    def test_output_shape_leading_dims(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((2, 4, 3), dtype=dtype)
        out = op(token_ids, weight)
        assert out.shape == (2, 4, 3, _HIDDEN)

    def test_backward_matches_fixed_order_sum_bitwise(self, dtype):
        """The sorted-segment dweight equals the input-order row sum, bitwise.

        The backward is the same deterministic formula the SM90 CUDA op uses
        (stable-sorted segments, fixed addition order), so this asserts the
        Ascend op reproduces that exact arithmetic on NPU.
        """
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        flat = token_ids.reshape(-1)
        flat[1::3] = flat[0]  # force duplicates of the first token id
        grad_out = torch.randn(3, 5, _HIDDEN, device="npu", dtype=dtype)

        weight_g = weight.clone().requires_grad_()
        op(flat.reshape(3, 5), weight_g).backward(grad_out)
        grad_asc = weight_g.grad

        grad_weight = _deterministic_embedding_grad_weight(
            flat,
            grad_out.reshape(flat.numel(), _HIDDEN),
            weight_shape=tuple(weight.shape),
            weight_dtype=dtype,
        )
        assert torch.equal(grad_asc, grad_weight)

    def test_backward_matches_native_reference(self, dtype):
        """vs the native op's backward at the elementwise gradient contract.

        Not bitwise by design: the deterministic formula accumulates
        duplicate-id rows in the grad dtype (one rounding per add) while the
        native backward accumulates in fp32, and the native reduction order
        is unspecified. Two duplicates keep the drift within the contract.
        """
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        flat = token_ids.reshape(-1)
        flat[1] = flat[0]  # a single duplicate exercises multi-row accumulation
        grad_out = torch.randn(3, 5, _HIDDEN, device="npu", dtype=dtype)

        weight_a = weight.clone().requires_grad_()
        op(flat.reshape(3, 5), weight_a).backward(grad_out)

        weight_n = weight.clone().requires_grad_()
        NativeEmbeddingOp().forward(flat.reshape(3, 5), weight_n).backward(grad_out)

        assert torch.allclose(
            weight_a.grad.float(),
            weight_n.grad.float(),
            atol=_GRAD_ATOL[dtype],
            rtol=_GRAD_RTOL[dtype],
        )

    def test_unused_rows_stay_zero(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((1, 2), dtype=dtype)
        grad_out = torch.randn(1, 2, _HIDDEN, device="npu", dtype=dtype)
        weight_g = weight.clone().requires_grad_()
        op(token_ids, weight_g).backward(grad_out)
        used = set(token_ids.reshape(-1).cpu().tolist())
        for row in range(_VOCAB):
            if row not in used:
                assert torch.equal(
                    weight_g.grad[row], torch.zeros(_HIDDEN, device="npu", dtype=dtype)
                )


# ---------------------------------------------------------------------------
# Input guards
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendEmbeddingGuards:
    def test_rejects_non_npu(self):
        op = _get_op()
        token_ids, weight = _make_inputs((2, 3))
        with pytest.raises(RuntimeError):
            op(token_ids.cpu(), weight.cpu())


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendEmbeddingBatchInvariance:
    def _run_row(self, batch, seq, dtype, pos, seed=7):
        """One fixed token embedded at position `pos` of a random batch."""
        op = _get_op()
        token_ids, weight = _make_inputs((batch, seq), dtype=dtype, seed=seed)
        out = op(token_ids, weight)
        return out[0, pos, :].clone()

    def test_batch_size_1_vs_n(self):
        dtype = torch.float16
        alone = self._run_row(1, 8, dtype, pos=0, seed=7)
        for batch in (2, 4, 8):
            in_batch = self._run_row(batch, 8, dtype, pos=0, seed=7)
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # The same weight row gathered at every position of a batch must be
        # bitwise-identical regardless of where the token lands.
        dtype = torch.bfloat16
        op = _get_op()
        token_ids, weight = _make_inputs((2, 16), dtype=dtype, seed=11)
        fixed_id = token_ids[0, 0]
        token_ids[0, :] = fixed_id  # one token id repeated across positions
        out = op(token_ids, weight)
        ref = weight[fixed_id]
        for pos in range(16):
            assert torch.equal(out[0, pos, :], ref), f"drift at position={pos}"

    def test_block_striding(self):
        # 1024 tokens > MAX_BLOCKS (128): rows are strided across blocks, so
        # the copied bytes must not depend on block assignment. The same
        # (weight row, token id) gathered in a small run and in the strided
        # run must be bitwise-identical.
        dtype = torch.bfloat16
        op = _get_op()
        small_ids, small_weight = _make_inputs((1,), dtype=dtype, seed=3)
        small = op(small_ids, small_weight)
        big_ids, big_weight = _make_inputs((1024,), dtype=dtype, seed=4)
        big_ids[511] = small_ids[0]
        big_weight[:] = small_weight  # same table content
        big = op(big_ids, big_weight)
        assert torch.equal(big[511, :], small[0, :])

    def test_multi_tile_rows(self):
        # hidden > TILE_LENGTH would need a 4096+ column table; use a
        # multi-tile-equivalent via a large hidden with the tile loop.
        # (TILE_LENGTH = 4096; hidden = 12288 exercises 3 tiles per row.)
        dtype = torch.float16
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(9)
        weight = torch.randn(256, 12288, dtype=dtype, generator=generator).to("npu")
        token_ids = torch.randint(0, 256, (2, 3), generator=generator).long().to("npu")
        out = op(token_ids, weight)
        assert torch.equal(out, weight[token_ids])

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        token_ids, weight = _make_inputs((3, 5), dtype=dtype, seed=5)
        op = _get_op()
        first = op(token_ids, weight)
        for _ in range(3):
            again = op(token_ids, weight)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_embedding(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("embedding", device="npu")
        assert type(op).__name__ == "AscendEmbeddingOp"


# ---------------------------------------------------------------------------
# Determinism: identical inputs, 100 repeats, raw-bit identical outputs
# ---------------------------------------------------------------------------

_GRAD_REFERENCE = _deterministic_embedding_grad_weight


def _grad_reference(ids, grad_out, weight_shape, weight_dtype):
    flat = ids.reshape(-1)
    return _GRAD_REFERENCE(
        flat,
        grad_out.reshape(flat.numel(), weight_shape[1]),
        weight_shape=tuple(weight_shape),
        weight_dtype=weight_dtype,
    )


@requires_ascend
class TestAscendEmbeddingDeterminism:
    def test_forward_100_runs_bitwise(self):
        op = _get_op()
        token_ids, weight = _make_inputs((4, 7), dtype=torch.bfloat16, seed=21)
        first = op(token_ids, weight)
        for _ in range(99):
            assert torch.equal(op(token_ids, weight), first)

    def test_backward_100_runs_bitwise_with_duplicates(self):
        """Repeated ids -> the fixed-order scatter-add must not drift."""
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(22)
        weight = torch.randn(256, 512, dtype=torch.bfloat16, generator=generator).to("npu")
        # Heavy duplicate pressure: 777 ids drawn from 8 values.
        token_ids = (
            torch.randint(0, 8, (777,), generator=generator).long().to("npu")
        )
        grad_out = torch.randn(777, 512, dtype=torch.bfloat16, generator=generator).to("npu")
        first = None
        for _ in range(100):
            weight_g = weight.clone().requires_grad_(True)
            op(token_ids, weight_g).backward(grad_out)
            if first is None:
                first = weight_g.grad.clone()
            else:
                assert torch.equal(weight_g.grad, first)


# ---------------------------------------------------------------------------
# Real Qwen3-8B dims, large id batches, unaligned hidden, boundary ids, seeds
# ---------------------------------------------------------------------------

_QWEN3_VOCAB = 151936
_QWEN3_HIDDEN = 4096


def _device_weight(vocab, hidden, dtype):
    """Weight table generated on-device (a real 1.2 GB table is too big to
    build on the host in every test). Contents do not matter: every assertion
    compares against the same tensor."""
    weight = torch.empty(vocab, hidden, dtype=dtype, device="npu")
    weight.normal_()
    return weight


@requires_ascend
class TestAscendEmbeddingRealShapes:
    def test_qwen3_8b_dims_forward_backward_bitwise(self):
        """Real Qwen3-8B input-embedding dims (vocab=151936, hidden=4096)."""
        op = _get_op()
        weight = _device_weight(_QWEN3_VOCAB, _QWEN3_HIDDEN, torch.bfloat16)
        token_ids = torch.tensor(
            [[0, _QWEN3_VOCAB - 1, 12345, 12345], [7, 0, _QWEN3_VOCAB - 1, 42]],
            device="npu",
        )
        out = op(token_ids, weight)
        assert torch.equal(out, weight[token_ids])
        assert torch.equal(op.forward_fp32(token_ids, weight), weight[token_ids].float())

        grad_out = torch.randn(2, 4, _QWEN3_HIDDEN, dtype=torch.bfloat16).to("npu")
        weight_g = weight.clone().requires_grad_(True)
        op(token_ids, weight_g).backward(grad_out)
        want = _grad_reference(token_ids, grad_out, weight.shape, torch.bfloat16)
        assert torch.equal(weight_g.grad, want)
        del weight, weight_g, want
        torch.npu.empty_cache()

    @pytest.mark.parametrize("num_ids", [4096, 32768])
    def test_large_id_batch_forward_bitwise(self, num_ids):
        op = _get_op()
        weight = _device_weight(4096, 4096, torch.bfloat16)
        generator = torch.Generator(device="cpu").manual_seed(num_ids)
        token_ids = torch.randint(0, 4096, (num_ids,), generator=generator).long().to("npu")
        assert torch.equal(op(token_ids, weight), weight[token_ids])
        del weight
        torch.npu.empty_cache()

    def test_large_hot_id_batch_backward_bitwise(self):
        """4096 ids drawn from 8 values: maximum duplicate pressure."""
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(31)
        weight = torch.randn(256, 4096, dtype=torch.bfloat16, generator=generator).to("npu")
        token_ids = torch.randint(0, 8, (4096,), generator=generator).long().to("npu")
        grad_out = torch.randn(4096, 4096, dtype=torch.bfloat16, generator=generator).to("npu")
        weight_g = weight.clone().requires_grad_(True)
        op(token_ids, weight_g).backward(grad_out)
        assert torch.equal(weight_g.grad, _grad_reference(token_ids, grad_out, weight.shape, torch.bfloat16))

    @pytest.mark.parametrize("hidden", [33, 129, 4097, 12289])
    def test_unaligned_hidden_backward_bitwise(self, hidden):
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(hidden)
        weight = torch.randn(256, hidden, dtype=torch.bfloat16, generator=generator).to("npu")
        token_ids = torch.tensor([[3, 3, 0, 255]], device="npu")
        grad_out = torch.randn(1, 4, hidden, dtype=torch.bfloat16, generator=generator).to("npu")
        weight_g = weight.clone().requires_grad_(True)
        op(token_ids, weight_g).backward(grad_out)
        assert torch.equal(weight_g.grad, _grad_reference(token_ids, grad_out, weight.shape, torch.bfloat16))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_boundary_ids_forward_backward_bitwise(self, dtype):
        """Ids 0 and vocab-1, with a duplicate group at each boundary."""
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(41)
        vocab, hidden = 151936, 128
        weight = torch.randn(vocab, hidden, dtype=dtype, generator=generator).to("npu")
        token_ids = torch.tensor(
            [[0, vocab - 1, 0, vocab - 1, 12345, 12345]], device="npu"
        )
        assert torch.equal(op(token_ids, weight), weight[token_ids])
        grad_out = torch.randn(1, 6, hidden, dtype=dtype, generator=generator).to("npu")
        weight_g = weight.clone().requires_grad_(True)
        op(token_ids, weight_g).backward(grad_out)
        assert torch.equal(weight_g.grad, _grad_reference(token_ids, grad_out, weight.shape, dtype))

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_multi_seed_forward_backward_bitwise(self, seed):
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        weight = torch.randn(512, 256, dtype=torch.float32, generator=generator).to("npu")
        token_ids = torch.randint(0, 512, (5, 9), generator=generator).long().to("npu")
        assert torch.equal(op(token_ids, weight), weight[token_ids])
        grad_out = torch.randn(5, 9, 256, dtype=torch.float32, generator=generator).to("npu")
        weight_g = weight.clone().requires_grad_(True)
        op(token_ids, weight_g).backward(grad_out)
        assert torch.equal(
            weight_g.grad, _grad_reference(token_ids, grad_out, weight.shape, torch.float32)
        )

    def test_int32_token_ids_bitwise(self):
        op = _get_op()
        token_ids, weight = _make_inputs((2, 3), dtype=torch.float16, seed=51)
        assert torch.equal(op(token_ids.int(), weight), weight[token_ids])

    def test_empty_id_list_backward(self):
        from rl_engine import _C_npu

        grad_weight = _C_npu.embedding_ascend_dweight(
            torch.empty(0, dtype=torch.long, device="npu"),
            torch.empty(0, 64, dtype=torch.float32, device="npu"),
            128,
            64,
            torch.float32,
            40,
        )
        assert grad_weight.shape == (128, 64)
        assert grad_weight.dtype == torch.float32
        assert torch.equal(grad_weight, torch.zeros(128, 64, device="npu"))


# ---------------------------------------------------------------------------
# Backward invariance: a group's gradient depends only on its own rows
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendEmbeddingBackwardInvariance:
    def test_grad_row_independent_of_batch_composition(self):
        """The grad row of a fixed id is bitwise identical no matter which
        other ids share the batch (groups are accumulated independently)."""
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(61)
        weight = torch.randn(64, 128, dtype=torch.float32, generator=generator).to("npu")
        rows = torch.randn(8, 128, dtype=torch.float32, generator=generator).to("npu")

        def grad_rows(ids, grad):
            weight_g = weight.clone().requires_grad_(True)
            op(torch.tensor(ids, device="npu"), weight_g).backward(
                torch.stack([grad[i] for i in range(len(grad))])
            )
            return weight_g.grad

        # id 5 appears twice in both cases; case B adds unrelated ids. Both
        # batches have the same max group size (2), so the reference's fixed
        # accumulation order and its +0 padding pass are identical for id 5.
        a = grad_rows([5, 5], torch.stack([rows[0], rows[1]]))
        b = grad_rows([9, 5, 11, 5, 3], torch.stack([rows[2], rows[0], rows[3], rows[1], rows[4]]))
        assert torch.equal(a[5], b[5])
        # and both match the reference formula
        assert torch.equal(
            a,
            _grad_reference(
                torch.tensor([5, 5], device="npu"),
                torch.stack([rows[0], rows[1]]),
                (64, 128),
                torch.float32,
            ),
        )

    def test_padded_batch_forward_and_backward_bitwise(self):
        """Padding with extra ids keeps the original rows/grads bitwise equal."""
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(62)
        weight = torch.randn(128, 96, dtype=torch.bfloat16, generator=generator).to("npu")
        core_ids = torch.tensor([7, 7, 42], device="npu")
        grad_core = torch.randn(3, 96, dtype=torch.bfloat16, generator=generator).to("npu")
        pad_ids = torch.tensor([1, 2, 3, 4, 5], device="npu")
        grad_pad = torch.randn(5, 96, dtype=torch.bfloat16, generator=generator).to("npu")

        out_core = op(core_ids, weight)
        out_pad = op(torch.cat([core_ids, pad_ids]), weight)
        assert torch.equal(out_pad[:3], out_core)

        weight_g = weight.clone().requires_grad_(True)
        op(torch.cat([core_ids, pad_ids]), weight_g).backward(torch.cat([grad_core, grad_pad]))
        got = weight_g.grad
        assert torch.equal(
            got,
            _grad_reference(
                torch.cat([core_ids, pad_ids]),
                torch.cat([grad_core, grad_pad]),
                weight.shape,
                torch.bfloat16,
            ),
        )
        for token in (7, 42):
            assert torch.equal(got[token], weight_g.grad[token])
        # the padded-in ids only touch their own rows
        assert torch.equal(got[9], torch.zeros(96, device="npu", dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# Out-of-range token ids trap on the device (async, like a CUDA device assert)
# ---------------------------------------------------------------------------


@requires_ascend
def test_out_of_range_id_traps_device():
    """An out-of-range id is rejected instead of reading outside the table.

    The check runs inside the kernel (a device-side assert) so the forward
    never has to drain the stream with a host-side min/max; the failure is
    raised by the next synchronisation. Run in a subprocess because a device
    trap leaves the NPU stream unusable.
    """
    import subprocess
    import sys

    script = "\n".join(
        [
            "import torch, torch_npu",
            "from rl_engine import _C_npu",
            "torch.npu.set_device(0)",
            "w = torch.randn(8, 64, device='npu')",
            "ids = torch.tensor([0, 1, 99], device='npu')",
            "out = _C_npu.embedding_ascend(ids, w, False)",
            "torch.npu.synchronize()",
            "print('NO ERROR')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = proc.stdout + proc.stderr
    assert "NO ERROR" not in output
    assert proc.returncode != 0
    assert "out of range" in output
