# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Paired A/B/native benchmark for the Ascend det_gemm forward path.

Measures the generic kernel (``force_path=1``, the pre-optimization kernel and
launch), the small-shape kernel (``force_path=3``) and ``torch.matmul``
*interleaved in the same process*, so device-state drift (the host shows a
bimodal ~6.5 us / ~15.6 us small-kernel floor) hits all three equally and the
ratios stay meaningful.

Timing follows protocol §3: warmup >= 30, one ``torch.npu.Event`` pair around
an inner loop, ``--rounds`` repeats, P50/P95 over the round means. Slow shapes
automatically use fewer inner iterations so one round stays near
``--round-seconds``.

Example:
    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
      'cd /opt/atomgit/rlk-wt-det-gemm-small && python3 \
       benchmarks/operators/gemm/benchmark_det_gemm_ascend_ab.py \
       --preset sweep --json /tmp/ab.json'
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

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

LARGE = [
    ("large-1024x4096x4096", 1024, 4096, 4096),
    ("large-2048x4096x4096", 2048, 4096, 4096),
]

PRESETS = {"sweep": SMALL_SWEEP, "large": LARGE, "issue": SMALL_SWEEP[:1]}


def _p50_p95(samples: list[float]) -> tuple[float, float]:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        return s[min(n - 1, max(0, int(round(p * (n - 1)))))]

    return statistics.median(s), pct(0.95)


def _time(fn, iters: int, rounds: int) -> list[float]:
    """Device-event batch timing, one sample per round (us per call)."""
    torch.npu.synchronize()
    out = []
    for _ in range(rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.npu.synchronize()
        out.append(start.elapsed_time(end) / iters * 1e3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="sweep", choices=list(PRESETS))
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--round-seconds", type=float, default=0.02)
    ap.add_argument("--max-iters", type=int, default=200)
    ap.add_argument("--json", default=None)
    ap.add_argument("--labels", default=None)
    args = ap.parse_args()

    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    shapes = PRESETS[args.preset]
    if args.labels:
        keep = set(args.labels.split(","))
        shapes = [s for s in shapes if s[0] in keep]

    records = []
    for label, m, k, n in shapes:
        a = torch.randn(m, k, generator=torch.Generator().manual_seed(0)).bfloat16().npu()
        b = torch.randn(k, n, generator=torch.Generator().manual_seed(1)).bfloat16().npu()
        fns = {
            "generic": lambda: _C_npu.det_gemm_ascend_fwd_force_path(a, b, 1, False),
            "small": lambda: _C_npu.det_gemm_ascend_fwd_force_path(a, b, 3, False),
            "native": lambda: torch.matmul(a, b),
        }
        # One call per variant sizes both the warmup and the inner loop, so a
        # multi-second shape does not spend minutes warming up.
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for fn in fns.values():
            fn()
        torch.npu.synchronize()
        slowest = max((time.perf_counter() - t0) / len(fns), 1e-9)
        warmup = max(2, min(30, int(0.3 / slowest)))
        for fn in fns.values():
            for _ in range(warmup):
                fn()
        iters = max(3, min(args.max_iters, int(args.round_seconds / slowest)))

        samples = {name: [] for name in fns}
        for _ in range(args.rounds):  # interleave so drift hits all three
            for name, fn in fns.items():
                samples[name].extend(_time(fn, iters, 1))
        rec = {"label": label, "M": m, "K": k, "N": n, "iters": iters}
        for name, vals in samples.items():
            p50, p95 = _p50_p95(vals)
            rec[name] = {"p50": p50, "p95": p95, "min": min(vals), "samples": vals}
        rec["small_over_generic"] = rec["generic"]["p50"] / rec["small"]["p50"]
        rec["generic_over_native"] = rec["native"]["p50"] / rec["generic"]["p50"]
        rec["small_over_native"] = rec["native"]["p50"] / rec["small"]["p50"]
        records.append(rec)
        print(
            f"{label:>20} M={m:<6} K={k:<6} N={n:<7} it={iters:<4} "
            f"generic={rec['generic']['p50']:9.2f} small={rec['small']['p50']:9.2f} "
            f"native={rec['native']['p50']:9.2f} | small/gen={rec['small_over_generic']:5.2f}x "
            f"gen/nat={rec['generic_over_native']:5.2f}x small/nat={rec['small_over_native']:5.2f}x",
            flush=True,
        )

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"records": records}, f, indent=1)
        print(f"[ab] wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
