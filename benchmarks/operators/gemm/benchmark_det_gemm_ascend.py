# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend det_gemm latency benchmark: RL-Kernel deterministic vs torch native.

Small-shape focus (WS1 det_gemm issue: (128,128,128) fwd 0.035 ms vs torch
0.019 ms) plus a sweep of adjacent small shapes and two large shapes for
regression spot checks. Forward and backward are both measured.

Timing follows the RL-Kernel optimization protocol §3:
  * ``evt``  (primary) -- warmup >= 30, one ``torch.npu.Event`` pair around an
    inner loop of >= 100 calls, repeated ``--rounds`` times; P50/P95 over the
    per-round means;
  * ``wall`` (secondary) -- each sample synchronizes, runs a batch of calls,
    synchronizes again and divides by the batch size; P50/P95 over samples.

Example:
    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
      'cd /opt/atomgit/rlk-wt-det-gemm-small && python3 \
       benchmarks/operators/gemm/benchmark_det_gemm_ascend.py \
       --preset all --impl both --json /tmp/bench.json'
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

# (label, M, R, N) with A[M,R] @ B[R,N].
SMALL_SWEEP = [
    ("issue-128", 128, 128, 128),
    ("m1", 1, 128, 128),
    ("m2", 2, 128, 128),
    ("m31", 31, 128, 128),
    ("m65", 65, 128, 128),
    ("m96", 96, 128, 128),
    ("m129", 129, 128, 128),
    ("m256", 256, 128, 128),
    ("r1-tail", 2, 1, 128),
    ("r31", 128, 31, 128),
    ("r65", 128, 65, 128),
    ("r129", 128, 129, 128),
    ("r256", 128, 256, 128),
    ("n1", 128, 128, 1),
    ("n31", 128, 128, 31),
    ("n65", 128, 128, 65),
    ("n129", 128, 128, 129),
    ("n256", 128, 128, 256),
    ("ragged-31x70x65", 31, 70, 65),
    ("qwen-decode-m1", 1, 3584, 3584),
    ("qwen-decode-m8", 8, 3584, 3584),
    ("qwen-prefill-m16", 16, 3584, 3584),
    ("qwen-mlp-up-m8", 8, 3584, 18944),
    ("qwen-lm-head-m1", 1, 3584, 152064),
]

ISSUE = [("issue-128", 128, 128, 128)]

# Large shapes: another agent owns large-shape optimization; these are spot
# checks that this branch does not regress the generic path (>5%).
# The 12288-K issue shape is skipped: the vector-only generic path needs ~3 s
# per call there, which belongs to the large-shape task's benchmark.
LARGE = [
    ("large-1024x4096x4096", 1024, 4096, 4096),
    ("large-2048x4096x4096", 2048, 4096, 4096),
]

PRESETS = {"issue": ISSUE, "sweep": SMALL_SWEEP, "large": LARGE}

# Shapes whose VJP materializes a huge [K,N] fp32 gradient: forward only.
FWD_ONLY = {"qwen-lm-head-m1"}


def _stats(samples: list[float]) -> dict:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        if n == 1:
            return s[0]
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return s[idx]

    return {
        "p50": statistics.median(s),
        "p95": pct(0.95),
        "min": s[0],
        "max": s[-1],
        "samples": s,
    }


def time_events(fn, warmup: int, iters: int, rounds: int) -> dict:
    """Primary: device-event batch timing (ms per call)."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    # Slow shapes get fewer inner iterations so one round stays short; the
    # protocol allows that as long as the table notes it.
    t0 = time.perf_counter()
    fn()
    fn()
    torch.npu.synchronize()
    per_call = (time.perf_counter() - t0) / 2
    iters = max(3, min(iters, int(0.05 / max(per_call, 1e-9))))
    rounds = max(3, rounds)
    per_round = []
    for _ in range(rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.npu.synchronize()
        per_round.append(start.elapsed_time(end) / iters)
    return _stats(per_round)


def time_wall(fn, warmup: int, samples: int, batch: int) -> dict:
    """Secondary: per-iteration wall clock, batched to hide launch/sync cost."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    per_sample = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(batch):
            fn()
        torch.npu.synchronize()
        per_sample.append((time.perf_counter() - t0) * 1e3 / batch)
    return _stats(per_sample)


def time_host(fn, iters: int = 200, budget: float = 0.5) -> float:
    """Host enqueue cost per call (no synchronize inside the loop).

    Includes queue back-pressure when the device is slower than the host, so
    it is an upper bound on pure host overhead.
    """
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    # Size the loop from one call so huge shapes do not stall the harness.
    t0 = time.perf_counter()
    fn()
    torch.npu.synchronize()
    iters = max(5, min(iters, int(budget / max(time.perf_counter() - t0, 1e-9))))
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.npu.synchronize()
    return (t1 - t0) * 1e3 / iters


def bench_case(
    label: str,
    m: int,
    k: int,
    n: int,
    impl: str,
    warmup: int,
    iters: int,
    rounds: int,
    wall_samples: int,
    wall_batch: int,
    with_bwd: bool,
) -> dict:
    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp, _C_npu

    a = torch.randn(m, k, generator=torch.Generator().manual_seed(0)).bfloat16().npu()
    b = torch.randn(k, n, generator=torch.Generator().manual_seed(1)).bfloat16().npu()
    g = torch.randn(m, n, generator=torch.Generator().manual_seed(2)).bfloat16().npu()

    op = DetGemmAscendOp()
    if impl == "rl":
        fwd = lambda: op(a, b)  # noqa: E731
        raw = lambda: _C_npu.det_gemm_ascend_fwd(a, b)  # noqa: E731
        a_req = a.detach().clone().requires_grad_(True)
        b_req = b.detach().clone().requires_grad_(True)

        def step():
            out = op(a_req, b_req)
            torch.autograd.grad(out, (a_req, b_req), g)

        bwd = step
    elif impl == "native":
        fwd = lambda: torch.matmul(a, b)  # noqa: E731
        raw = fwd
        a_req = a.detach().clone().requires_grad_(True)
        b_req = b.detach().clone().requires_grad_(True)

        def step():
            out = torch.matmul(a_req, b_req)
            torch.autograd.grad(out, (a_req, b_req), g)

        bwd = step
    else:
        raise ValueError(impl)

    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    rec = {"label": label, "M": m, "K": k, "N": n, "impl": impl}
    rec["fwd_evt"] = time_events(fwd, warmup, iters, rounds)
    # Keep one wall sample near ~1 ms: below that, the per-sample synchronize
    # dominates the measurement.
    work = max(1, m * k * n)
    batch = max(10, min(wall_batch, int(8e8 / work)))
    rec["fwd_wall"] = time_wall(fwd, max(5, warmup // 4), wall_samples, batch)
    rec["fwd_host_us"] = time_host(raw)
    rec["peak_mem_mb"] = torch.npu.max_memory_allocated() / (1024 * 1024)
    if with_bwd:
        rec["bwd_evt"] = time_events(bwd, max(10, warmup // 2), max(20, iters // 2), rounds)
        rec["bwd_wall"] = time_wall(bwd, 5, max(5, wall_samples // 2), batch)
        rec["bwd_host_us"] = time_host(bwd, 100)
    rec["peak_mem_mb_all"] = torch.npu.max_memory_allocated() / (1024 * 1024)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="issue", choices=[*PRESETS, "all"])
    ap.add_argument("--impl", default="both", choices=["rl", "native", "both"])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--wall-samples", type=int, default=30)
    ap.add_argument("--wall-batch", type=int, default=20)
    ap.add_argument("--no-bwd", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--labels", default=None, help="comma-separated label filter")
    args = ap.parse_args()

    shapes = []
    names = PRESETS if args.preset == "all" else [args.preset]
    for name in names:
        shapes.extend(PRESETS[name])
    if args.labels:
        keep = set(args.labels.split(","))
        shapes = [s for s in shapes if s[0] in keep]

    impls = ["rl", "native"] if args.impl == "both" else [args.impl]
    large = {lbl for lbl, _, _, _ in LARGE}
    records = []
    for label, m, k, n in shapes:
        for impl in impls:
            is_large = label in large
            rec = bench_case(
                label,
                m,
                k,
                n,
                impl,
                warmup=2 if is_large else args.warmup,
                iters=3 if is_large else args.iters,
                rounds=3 if is_large else args.rounds,
                wall_samples=3 if is_large else args.wall_samples,
                wall_batch=3 if is_large else args.wall_batch,
                with_bwd=not args.no_bwd and not is_large and label not in FWD_ONLY,
            )
            records.append(rec)
            msg = (
                f"{label:>22} M={m:<6} K={k:<6} N={n:<7} {impl:>6} "
                f"fwd_evt={rec['fwd_evt']['p50'] * 1e3:9.2f}us "
                f"p95={rec['fwd_evt']['p95'] * 1e3:9.2f} "
                f"wall={rec['fwd_wall']['p50'] * 1e3:9.2f} "
                f"host={rec['fwd_host_us']:7.2f}"
            )
            if "bwd_evt" in rec:
                msg += (
                    f" | bwd_evt={rec['bwd_evt']['p50'] * 1e3:9.2f}us "
                    f"p95={rec['bwd_evt']['p95'] * 1e3:9.2f} "
                    f"wall={rec['bwd_wall']['p50'] * 1e3:9.2f} "
                    f"host={rec['bwd_host_us']:7.2f}"
                )
            msg += f" peak={rec['peak_mem_mb']:.1f}MB"
            print(msg, flush=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"records": records}, f, indent=1)
        print(f"[bench] wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
