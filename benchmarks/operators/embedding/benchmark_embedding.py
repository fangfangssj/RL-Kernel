# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the Ascend embedding op (forward + backward) vs the native NPU op.

Reports per-iteration P50/P95 latency (per-iteration ``torch.npu.synchronize``),
plus a back-to-back throughput number, for both the RL-Kernel Ascend op and
``torch.nn.functional.embedding`` on the same NPU.

Run exclusively under the shared NPU lock:

    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock \
      -c 'cd /opt/atomgit/rlk-wt-embedding && python3 benchmarks/operators/embedding/benchmark_embedding.py --json out.json'

Cases cover the issue shape (ids (2,3) x V=256 x H=12288), Qwen3-8B dims
(V=151936, H=4096), large id batches, unaligned hidden sizes, repeated ids and
boundary ids.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

WARMUP = 30
ITERS = 100


@dataclass
class Case:
    name: str
    vocab: int
    hidden: int
    dtype: torch.dtype
    ids_shape: tuple[int, ...]
    ids_kind: str = "uniform"  # uniform | hot | boundary
    seed: int = 0
    note: str = ""


def default_cases(quick: bool = False) -> list[Case]:
    cases = [
        # Issue reference shape: ids (2,3) x V=256 x H=12288, all dtypes.
        Case("issue_v256_h12288_fp32", 256, 12288, torch.float32, (2, 3)),
        Case("issue_v256_h12288_bf16", 256, 12288, torch.bfloat16, (2, 3)),
        Case("issue_v256_h12288_fp16", 256, 12288, torch.float16, (2, 3)),
        # Qwen3-8B real dims.
        Case("qwen_prefill_bf16", 151936, 4096, torch.bfloat16, (2, 2048)),
        Case("qwen_decode_bf16", 151936, 4096, torch.bfloat16, (1, 128)),
        Case("qwen_4096ids_bf16", 151936, 4096, torch.bfloat16, (4096,)),
        Case("qwen_32768ids_bf16", 151936, 4096, torch.bfloat16, (32768,)),
        # Unaligned hidden sizes (32 B alignment of fp32 = 8 elems, bf16 = 16).
        Case("unaligned_h4097_fp32", 256, 4097, torch.float32, (2, 3)),
        Case("unaligned_h4097_bf16", 256, 4097, torch.bfloat16, (2, 3)),
        Case("unaligned_h12289_bf16", 256, 12289, torch.bfloat16, (2, 3)),
        Case("tiny_h33_bf16", 256, 33, torch.bfloat16, (2, 3)),
        # Hot (heavy duplicate) ids: stresses deterministic scatter-add grouping.
        Case("hot_ids_4096_bf16", 256, 4096, torch.bfloat16, (4096,), ids_kind="hot"),
        Case("hot_ids_32768_fp32", 1024, 4096, torch.float32, (32768,), ids_kind="hot"),
        # Boundary ids 0 and V-1 plus duplicates.
        Case("boundary_ids_bf16", 151936, 4096, torch.bfloat16, (4, 8), ids_kind="boundary"),
    ]
    if quick:
        keep = {
            "issue_v256_h12288_fp32",
            "issue_v256_h12288_bf16",
            "qwen_4096ids_bf16",
            "hot_ids_4096_bf16",
            "unaligned_h4097_bf16",
        }
        cases = [c for c in cases if c.name in keep]
    return cases


def make_inputs(case: Case, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(case.seed)
    numel = 1
    for d in case.ids_shape:
        numel *= d
    if case.ids_kind == "hot":
        # Draw from a tiny hot set: heavy duplicate pressure.
        hot = torch.randint(0, 8, (numel,), generator=gen)
        ids = hot
    elif case.ids_kind == "boundary":
        ids = torch.randint(0, case.vocab, (numel,), generator=gen)
        ids[0] = 0
        ids[1] = case.vocab - 1
        ids[2] = case.vocab - 1
        ids[3] = 0
        ids[4] = 0
    else:
        ids = torch.randint(0, case.vocab, (numel,), generator=gen)
    weight = torch.randn(case.vocab, case.hidden, dtype=case.dtype, generator=gen)
    return ids.reshape(case.ids_shape).to(device), weight.to(device)


def _percentile(samples: list[float], q: float) -> float:
    ordered = sorted(samples)
    rank = (len(ordered) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bench_per_iter(fn: Callable[[], object], warmup: int = WARMUP, iters: int = ITERS):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return {
        "p50_ms": _percentile(samples, 0.50),
        "p95_ms": _percentile(samples, 0.95),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
    }


def bench_throughput(fn: Callable[[], object], warmup: int = WARMUP, iters: int = ITERS):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e3 / iters


def measure_bwd_pair(case: Case, device: str, op) -> dict:
    """Full autograd forward+backward (weight grads) for both implementations."""
    ids, weight = make_inputs(case, device)
    grad_rows = torch.randn(
        (*case.ids_shape, case.hidden), dtype=case.dtype, device=device
    )
    row_bytes = case.hidden * weight.element_size()
    result: dict = {
        "case": case.name,
        "num_ids": ids.numel(),
        "vocab": case.vocab,
        "hidden": case.hidden,
        "grad_weight_bytes": case.vocab * row_bytes,
    }

    def make_step(fwd_fn: Callable[[torch.Tensor], torch.Tensor]):
        def step():
            w = weight.detach().clone().requires_grad_(True)
            y = fwd_fn(w)
            y.backward(grad_rows)
            return w

        return step

    for label, fwd_fn in (
        ("ascend_bwd", lambda w: op(ids, w)),
        ("native_bwd", lambda w: F.embedding(ids.long(), w)),
    ):
        step = make_step(fwd_fn)
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        step()
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        torch.npu.reset_peak_memory_stats()
        r = bench_per_iter(step)
        r["throughput_ms"] = bench_throughput(step)
        r["peak_mem_bytes"] = peak
        result[label] = r

    del ids, weight, grad_rows
    torch.npu.empty_cache()
    return result


def measure_fwd_pair(case: Case, device: str, op) -> dict:
    """Forward-only comparison with fresh memory accounting per impl."""
    ids, weight = make_inputs(case, device)
    out: dict = {
        "case": case.name,
        "vocab": case.vocab,
        "hidden": case.hidden,
        "dtype": str(case.dtype),
        "ids_shape": list(case.ids_shape),
        "ids_kind": case.ids_kind,
        "num_ids": ids.numel(),
        "row_bytes": case.hidden * weight.element_size(),
        "bytes_moved": 2 * ids.numel() * case.hidden * weight.element_size(),
    }

    def run(label: str, fwd: Callable[[torch.Tensor], torch.Tensor]):
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        fwd(ids)
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        torch.npu.reset_peak_memory_stats()
        r = bench_per_iter(lambda: fwd(ids))
        r["throughput_ms"] = bench_throughput(lambda: fwd(ids))
        r["peak_mem_bytes"] = peak
        out[label] = r

    run("ascend", lambda t: op(t, weight))
    run("native", lambda t: F.embedding(t.long(), weight))
    run("ascend_fp32", lambda t: op.forward_fp32(t, weight))
    del ids, weight
    torch.npu.empty_cache()
    return out


def main() -> None:
    global WARMUP, ITERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write raw results to this path")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-backward", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on case name")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--iters", type=int, default=ITERS)
    args = ap.parse_args()

    WARMUP, ITERS = args.warmup, args.iters

    from rl_engine.backends.ascend.embedding.embedding import AscendEmbeddingOp

    device = "npu"
    torch.npu.set_device(0)
    op = AscendEmbeddingOp()

    cases = default_cases(args.quick)
    if args.only:
        cases = [c for c in cases if args.only in c.name]
    if not cases:
        raise SystemExit("no cases selected")

    results = {
        "npu": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "warmup": WARMUP,
        "iters": ITERS,
        "cases": [],
    }
    for case in cases:
        print(f"== {case.name} ({case.dtype}, ids={case.ids_shape}) ==", flush=True)
        rec = measure_fwd_pair(case, device, op)
        if not args.skip_backward:
            rec["backward"] = measure_bwd_pair(case, device, op)
        results["cases"].append(rec)
        a, n = rec["ascend"], rec["native"]
        print(
            f"  fwd ascend {a['p50_ms']:.4f} ms (p95 {a['p95_ms']:.4f}, "
            f"thr {a['throughput_ms']:.4f})  native {n['p50_ms']:.4f} ms  "
            f"speedup-vs-native {n['p50_ms'] / a['p50_ms']:.2f}x",
            flush=True,
        )
        if not args.skip_backward:
            b = rec["backward"]
            ab, nb = b["ascend_bwd"], b["native_bwd"]
            print(
                f"  bwd ascend {ab['p50_ms']:.4f} ms (p95 {ab['p95_ms']:.4f}, "
                f"thr {ab['throughput_ms']:.4f})  native {nb['p50_ms']:.4f} ms  "
                f"speedup-vs-native {nb['p50_ms'] / ab['p50_ms']:.2f}x",
                flush=True,
            )

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
