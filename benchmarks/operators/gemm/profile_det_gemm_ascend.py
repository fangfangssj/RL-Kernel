# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""torch_npu profiler helper for the Ascend det_gemm kernels.

Runs a warmup + N profiled iterations of one workload and writes a summary of
the NPU kernel timeline (per-kernel count, total and mean device time) plus the
raw profiler output directory. Used to separate kernel time from launch/host
overhead.

Example:
    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
      'cd /opt/atomgit/rlk-wt-det-gemm-small && python3 \
       benchmarks/operators/gemm/profile_det_gemm_ascend.py \
       --workload rl-fwd --iters 20 --out /tmp/prof_rl_fwd'
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics


def build_workload(name: str, m: int, k: int, n: int, args_path: int = 0):
    import torch

    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp, _C_npu

    a = torch.randn(m, k, generator=torch.Generator().manual_seed(0)).bfloat16().npu()
    b = torch.randn(k, n, generator=torch.Generator().manual_seed(1)).bfloat16().npu()
    g = torch.randn(m, n, generator=torch.Generator().manual_seed(2)).bfloat16().npu()
    op = DetGemmAscendOp()

    if name == "rl-fwd":
        if args_path:
            return lambda: _C_npu.det_gemm_ascend_fwd_force_path(a, b, args_path, False)
        return lambda: _C_npu.det_gemm_ascend_fwd(a, b)
    if name == "rl-fwd-rawwrap":
        return lambda: op(a, b)
    if name == "rl-bwd":
        a_req = a.detach().clone().requires_grad_(True)
        b_req = b.detach().clone().requires_grad_(True)

        def step():
            out = op(a_req, b_req)
            torch.autograd.grad(out, (a_req, b_req), g)

        return step
    if name == "native-fwd":
        return lambda: torch.matmul(a, b)
    if name == "native-bwd":
        a_req = a.detach().clone().requires_grad_(True)
        b_req = b.detach().clone().requires_grad_(True)

        def step():
            out = torch.matmul(a_req, b_req)
            torch.autograd.grad(out, (a_req, b_req), g)

        return step
    raise ValueError(name)


def summarize(out_dir: str) -> None:
    paths = glob.glob(os.path.join(out_dir, "**", "*kernel*.csv"), recursive=True)
    if not paths:
        paths = glob.glob(os.path.join(out_dir, "**", "*.csv"), recursive=True)
    print(f"[prof] summary files: {paths}", flush=True)
    for path in sorted(paths):
        print(f"\n=== {path} ===", flush=True)
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        fields = list(rows[0].keys())
        kind = next((f for f in fields if f.lower() in ("kernel name", "op name", "name")), None)
        dur = next(
            (
                f
                for f in fields
                if "duration" in f.lower() or f.lower() in ("task duration(us)", "total time(us)")
            ),
            None,
        )
        if kind is None or dur is None:
            print(f"[prof] columns: {fields[:12]}", flush=True)
            continue

        def to_float(v: str) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0

        groups: dict[str, list[float]] = {}
        for row in rows:
            groups.setdefault(row[kind], []).append(to_float(row[dur]))
        total = sum(sum(v) for v in groups.values())
        print(f"{'kernel':<70} {'count':>6} {'total_us':>12} {'mean_us':>10} {'%':>6}")
        for name, vals in sorted(groups.items(), key=lambda kv: -sum(kv[1])):
            t = sum(vals)
            print(
                f"{name[:70]:<70} {len(vals):>6} {t:>12.1f} {statistics.mean(vals):>10.2f} "
                f"{100.0 * t / total if total else 0:>6.1f}"
            )
        print(f"{'TOTAL':<70} {len(rows):>6} {total:>12.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="rl-fwd")
    ap.add_argument("--m", type=int, default=128)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="/tmp/det_gemm_prof")
    ap.add_argument("--level", default="Level1", choices=["Level0", "Level1", "Level2"])
    ap.add_argument("--path", type=int, default=0, help="force_path value for rl-fwd")
    args = ap.parse_args()

    import torch
    import torch_npu
    from torch_npu.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    fn = build_workload(args.workload, args.m, args.k, args.n, args.path)
    for _ in range(args.warmup):
        fn()
    torch.npu.synchronize()

    level = getattr(torch_npu.profiler.ProfilerLevel, args.level)
    os.makedirs(args.out, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=schedule(wait=0, warmup=1, active=args.iters, repeat=1),
        on_trace_ready=tensorboard_trace_handler(args.out),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=level, aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization
        ),
    ) as prof:
        for _ in range(args.iters + 1):
            fn()
            prof.step()
    torch.npu.synchronize()
    summarize(args.out)


if __name__ == "__main__":
    main()
