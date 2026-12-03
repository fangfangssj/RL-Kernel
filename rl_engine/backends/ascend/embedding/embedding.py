# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from typing import Any

import torch

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}

# The Ascend group-table kernel derives the id -> rows mapping from a stable
# fp32 argsort. fp32 represents every integer below 2**24 exactly, so ids
# stay exact as long as the vocab fits; larger tables (>= 137 GB of weights at
# hidden 4096) fall back to the reference formula.
_MAX_EXACT_SORT_VOCAB = 1 << 24

# Per-device AIV core count. Properties are per card, so the cache must be
# keyed by device index rather than shared across the whole process.
_CORE_NUM: dict[int, int] = {}


def _vector_core_num(device: torch.device) -> int:
    """Cached AIV core count used to size the launch grids (0 = unknown)."""
    index = device.index
    if index is None:
        try:
            index = int(torch.npu.current_device())
        except Exception:  # pragma: no cover - no active device
            index = 0
    cached = _CORE_NUM.get(index)
    if cached is None:
        try:
            props = torch.npu.get_device_properties(device)
            cached = int(getattr(props, "vector_core_num", 0) or 0)
        except Exception:  # pragma: no cover - properties unavailable
            cached = 0
        _CORE_NUM[index] = cached
    return cached


def _deterministic_embedding_grad_weight(
    ids: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    weight_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    # Bitwise-identical backward to the SM90 CUDA op: same stable-sorted
    # segments and the same fixed left-to-right accumulation order per id, but
    # executed by the Ascend C dweight kernel instead of the padded-tensor
    # PyTorch formula (which materialises (unique, max_count, hidden) and pays
    # several host synchronisations). Only the id grouping is prepared with
    # torch ops, all of them with data-independent output shapes so the op
    # never drains the stream.
    vocab_size = int(weight_shape[0])
    hidden_size = int(weight_shape[1])
    device = grad_output.device
    if ids.numel() == 0 or hidden_size == 0:
        return torch.zeros(weight_shape, device=device, dtype=weight_dtype)
    if vocab_size > _MAX_EXACT_SORT_VOCAB or vocab_size > 2**31 - 1:
        from rl_engine.backends.cuda.embedding.embedding import (
            _deterministic_embedding_grad_weight as _cuda_grad_weight,
        )

        return _cuda_grad_weight(
            ids.reshape(-1),
            grad_output.reshape(ids.numel(), hidden_size),
            weight_shape=weight_shape,
            weight_dtype=weight_dtype,
        )

    # One extension call derives the id -> rows grouping (stable sort of the
    # fp32 id key on the AI core) and runs the two Ascend C kernels; the
    # grad_weight table is allocated + zeroed there. The old pure-PyTorch
    # formula needed ~20 ops per call, several of them host-synchronising.
    return _C_npu.embedding_ascend_dweight(
        ids,
        grad_output,
        vocab_size,
        hidden_size,
        weight_dtype,
        _vector_core_num(device),
    )


class _AscendEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token_ids: torch.Tensor, weight: torch.Tensor, output_fp32: bool):
        ctx.save_for_backward(token_ids)
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        return _C_npu.embedding_ascend(
            token_ids,
            weight.contiguous(),
            bool(output_fp32),
            _vector_core_num(token_ids.device),
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (token_ids,) = ctx.saved_tensors
        grad_weight = None
        if ctx.needs_input_grad[1]:
            # Single extension call: stable id grouping + the two Ascend C
            # kernels + the zero-filled [vocab, hidden] result table.
            grad_weight = _deterministic_embedding_grad_weight(
                token_ids,
                grad_output,
                weight_shape=ctx.weight_shape,
                weight_dtype=ctx.weight_dtype,
            )
        record_backward(
            "embedding",
            kernel_id=(
                "rl_engine.backends.ascend.embedding.embedding."
                "_deterministic_embedding_grad_weight"
            ),
            impl="ascend_sorted_segment_dweight",
            family="ascend",
        )
        return None, grad_weight, None


class AscendEmbeddingOp(torch.nn.Module):
    """Single-card batch-invariant Ascend C embedding op.

    Forward is a pure row gather (a byte copy of weight rows), so it is
    bitwise identical to the SM90 CUDA embedding kernel on identical inputs;
    backward runs the same deterministic sorted-segment dweight formula as the
    CUDA op in a dedicated Ascend C kernel (fixed per-id accumulation order,
    no atomics).
    """

    op_class = "elementwise"
    is_batch_invariant = True

    def __init__(self) -> None:
        super().__init__()
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "embedding_ascend"):
            raise RuntimeError(
                "embedding_ascend is not compiled into the extension. "
                "Rebuild on an Ascend NPU host with KERNEL_ALIGN_FORCE_ASCEND=1."
            )
        logger.info("Successfully linked to precompiled _C_npu.embedding_ascend kernel.")

    def forward(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_ascend(token_ids, weight):
            raise RuntimeError(
                "AscendEmbeddingOp requires Ascend NPU bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _AscendEmbeddingFunction.apply(token_ids, weight, False)

    def forward_fp32(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_ascend(token_ids, weight):
            raise RuntimeError(
                "AscendEmbeddingOp requires Ascend NPU bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _AscendEmbeddingFunction.apply(token_ids, weight, True)

    @staticmethod
    def _can_use_ascend(token_ids: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            token_ids.device.type == "npu"
            and weight.device.type == "npu"
            and token_ids.device == weight.device
            and weight.dim() == 2
            and weight.dtype in _SUPPORTED_DTYPES
        )
