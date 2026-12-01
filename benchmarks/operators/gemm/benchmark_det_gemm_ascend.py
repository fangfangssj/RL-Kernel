# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend det_gemm benchmark: Cube kernel vs NPU-native matmul (WS1 #146).

Protocol (docs/PROTOCOL §3 of the optimization workstream):
  * main metric: device-event batched loop (warmup >= 30, iters >= 100,
    3 rounds, P50/P95 over rounds);
  * peak device memory per measurement;
  * forward and backward, RL-Kernel op vs ``torch.matmul`` / autograd.

The det_gemm forward is a BF16 mid-split tree (one BF16 rounding per 32-K
leaf plus one per merge node), so it is slower than native matmul by design;
the backward uses the Cube FP32-accumulation path.

Usage:
  python3 benchmarks/operators/gemm/benchmark_det_gemm_ascend.py --mode fwd
  python3 benchmarks/operators/gemm/benchmark_det_gemm_ascend.py --mode bwd --iters 20
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

SHAPES = {
    "qkv": (4096, 4096, 12288),
    "o_proj": (4096, 4096, 4096),
    "mlp_up": (4096, 4096, 14336),
    "mlp_dn": (4096, 14336, 4096),
    "lm_head": (4096, 4096, 32000),
    "small": (128, 128, 128),
}

DEV = "npu:0"


def _sync() -> None:
    torch.npu.synchronize()


def _p50_p95(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    p95 = xs[min(len(xs) - 1, round(0.95 * (len(xs) - 1)))]
    return statistics.median(xs), p95


def time_device(fn, warmup: int, iters: int, rounds: int = 3) -> tuple[float, float, list[float]]:
    """Device-event timing: one event pair around ``iters`` calls per round."""
    for _ in range(warmup):
        fn()
    _sync()
    per_round = []
    for _ in range(rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        _sync()
        per_round.append(start.elapsed_time(end) / iters)
    p50, p95 = _p50_p95(per_round)
    return p50, p95, per_round


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fwd", "bwd", "both"], default="fwd")
    ap.add_argument("--impl", choices=["rl", "native", "both"], default="both")
    ap.add_argument("--shape", action="append", default=None)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # The benchmark hardcodes DEV; make it the current device so a non-default
    # NPU does not silently run (and measure) elsewhere.
    torch.npu.set_device(DEV)
    op = DetGemmAscendOp()
    impls = ["rl", "native"] if args.impl == "both" else [args.impl]
    names = args.shape or ["qkv"]
    results = []

    for name in names:
        m, k, n = SHAPES[name]
        a = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEV, dtype=torch.bfloat16)
        for impl in impls:
            for mode in ["fwd", "bwd"] if args.mode == "both" else [args.mode]:
                torch.npu.reset_peak_memory_stats()
                if mode == "fwd":
                    if impl == "rl":
                        fn = lambda: op(a, b)  # noqa: E731
                    else:
                        fn = lambda: torch.matmul(a, b)  # noqa: E731
                else:
                    # Time the backward kernels only: build the graph, operand
                    # copies, and gradient tensor once, then re-run autograd
                    # with retain_graph inside the event window. Otherwise the
                    # randn + two clones + forward dominate the measurement.
                    a2 = a.detach().clone().requires_grad_(True)
                    b2 = b.detach().clone().requires_grad_(True)
                    g = torch.randn(m, n, device=DEV, dtype=torch.bfloat16)
                    out = op(a2, b2) if impl == "rl" else torch.matmul(a2, b2)

                    def fn(out=out, a2=a2, b2=b2, g=g):
                        return torch.autograd.grad(out, (a2, b2), (g,), retain_graph=True)

                label = f"{name}:{impl}:{mode}"
                p50, p95, rounds = time_device(fn, args.warmup, args.iters, args.rounds)
                peak_mb = torch.npu.max_memory_allocated() / (1 << 20)
                results.append(
                    {
                        "label": label,
                        "shape": [m, k, n],
                        "impl": impl,
                        "mode": mode,
                        "dev_p50_ms": p50,
                        "dev_p95_ms": p95,
                        "dev_rounds_ms": rounds,
                        "peak_mem_mb": peak_mb,
                    }
                )
                print(
                    f"{label:24s} dev P50 {p50:10.3f} ms  P95 {p95:10.3f} ms  "
                    f"peak {peak_mb:8.1f} MB",
                    flush=True,
                )
                torch.npu.empty_cache()

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
