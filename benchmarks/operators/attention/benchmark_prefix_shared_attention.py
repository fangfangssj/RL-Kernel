# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark for Ascend NPU prefix-shared fused attention (issue #563).

q [bs, G, Sq, D] attends over one shared k/v [bs, Skv, D] reused by all G
groups.  Reports the protocol's two timing views per shape:

* device-event batch timing (primary): >=30 warmup calls, then 3 rounds of an
  inner loop of >=100 calls wrapped in one ``torch.npu.Event`` pair, divided by
  the iteration count (P50 = median round, P95 = worst round);
* per-iteration wall clock with a synchronise before/after each call
  (auxiliary, comparable to the issue table);
* peak NPU allocation, max abs error against the fp32 golden, and a native
  ``scaled_dot_product_attention`` reference on the same shapes/dtype.

Run (holding the shared NPU lock):

    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
        'cd <worktree> && python3 \
         benchmarks/operators/attention/benchmark_prefix_shared_attention.py \
         --out /opt/atomgit/rlk-opt/results/prefix_shared_attn/bench.json'
"""

from __future__ import annotations

import argparse
import json
import time

import torch

_ISSUE_SHAPE = {"bs": 2, "G": 4, "Sq": 65, "Skv": 130, "label": "issue-2x4x65x128-kv130"}

_SHAPES = [
    _ISSUE_SHAPE,
    {"bs": 2, "G": 4, "Sq": 65, "Skv": 131, "label": "issue-kv131-unaligned"},
    {"bs": 2, "G": 4, "Sq": 65, "Skv": 64, "label": "issue-kv64-exact-tile"},
    {"bs": 1, "G": 3, "Sq": 1, "Skv": 130, "label": "decode-1x3x1-kv130"},
    {"bs": 2, "G": 16, "Sq": 1, "Skv": 1024, "label": "qwen-decode-b2-g16-kv1k"},
    {"bs": 1, "G": 32, "Sq": 1, "Skv": 2048, "label": "qwen-decode-b1-g32-kv2k"},
    {"bs": 2, "G": 8, "Sq": 128, "Skv": 512, "label": "qwen-prefill-b2-g8-sq128-kv512"},
    {"bs": 1, "G": 8, "Sq": 320, "Skv": 1024, "label": "qwen-prefill-b1-g8-sq320-kv1k"},
    {"bs": 4, "G": 8, "Sq": 65, "Skv": 130, "label": "b4-g8-sq65-kv130"},
]

_D = 128


def _make_qkv(bs, groups, sq, skv, dtype, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(bs, groups, sq, _D, dtype=dtype, generator=gen).npu()
    k = torch.randn(bs, skv, _D, dtype=dtype, generator=gen).npu()
    v = torch.randn(bs, skv, _D, dtype=dtype, generator=gen).npu()
    return q, k, v


def _native_run(q, k, v):
    """SDPA over the shared KV broadcast to all G heads (KV expanded once)."""
    import torch.nn.functional as F

    bs, G, sq, d = q.shape
    skv = k.shape[1]
    q5 = q.reshape(bs * G, sq, d)
    k5 = k.unsqueeze(1).expand(bs, G, skv, d).reshape(bs * G, skv, d)
    v5 = v.unsqueeze(1).expand(bs, G, skv, d).reshape(bs * G, skv, d)

    def run():
        return F.scaled_dot_product_attention(q5, k5, v5, dropout_p=0.0, is_causal=False)

    return run


def _event_batch_time(fn, warmup, iters, rounds):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    samples.sort()
    med = samples[len(samples) // 2]
    return {
        "p50_ms": med,
        "p95_ms": samples[-1],
        "rounds_ms": samples,
    }


_SYNC_BATCH = 20


def _sync_iter_time(fn, warmup, iters):
    """Auxiliary view: wall clock per call with syncs outside a small batch.

    A single call costs well under a microsecond on the device, so each sample
    batch-calls ``_SYNC_BATCH`` times inside the timed window (protocol §3) and
    the one-time synchronise cost is amortised instead of dominating.
    """
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(max(10, iters // _SYNC_BATCH)):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(_SYNC_BATCH):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3 / _SYNC_BATCH)
    samples.sort()
    n = len(samples)
    return {
        "p50_ms": samples[n // 2],
        "p95_ms": samples[min(n - 1, int(round(0.95 * (n - 1))))],
    }


def benchmark_shape(shape, op, dtype, warmup, iters, rounds, with_native):
    bs, g, sq, skv = shape["bs"], shape["G"], shape["Sq"], shape["Skv"]
    q, k, v = _make_qkv(bs, g, sq, skv, dtype)
    ref = op(q, k, v)
    torch.npu.synchronize()

    result = {"shape": dict(shape), "dtype": str(dtype)}
    torch.npu.reset_peak_memory_stats()
    result["rl"] = _event_batch_time(lambda: op(q, k, v), warmup, iters, rounds)
    result["rl_sync"] = _sync_iter_time(lambda: op(q, k, v), warmup, iters)
    result["peak_alloc_mb"] = torch.npu.max_memory_allocated() / (1024 * 1024)
    result["input_mb"] = (q.numel() + k.numel() + v.numel()) * q.element_size() / (1024 * 1024)

    if with_native:
        try:
            native_run = _native_run(q, k, v)
            assert native_run().shape == (bs * g, sq, _D)
            torch.npu.synchronize()
            result["native"] = _event_batch_time(native_run, warmup, iters, rounds)
            result["native_sync"] = _sync_iter_time(native_run, warmup, iters)
        except Exception as exc:  # pragma: no cover - native surface may differ
            result["native_error"] = f"{type(exc).__name__}: {exc}"

    from rl_engine.reference.attention.standard_attn import NativeAttentionOp

    gold = NativeAttentionOp().forward_fp32(
        q, k.unsqueeze(1), v.unsqueeze(1), causal=False, scale=1.0 / (_D**0.5)
    )
    result["max_abs_err"] = (ref.float() - gold).abs().max().item()
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark Ascend prefix-shared attention")
    parser.add_argument("--dtype", choices=["bf16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--no-native", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--shapes", default="all", help="'all' or comma separated labels")
    args = parser.parse_args()

    from rl_engine.backends.ascend.attention.prefix_shared_attn import PrefixSharedAttentionAscendOp

    op = PrefixSharedAttentionAscendOp()
    dtype = torch.bfloat16
    shapes = _SHAPES
    if args.shapes != "all":
        wanted = set(args.shapes.split(","))
        shapes = [s for s in _SHAPES if s["label"] in wanted]

    all_results = []
    for shape in shapes:
        r = benchmark_shape(shape, op, dtype, args.warmup, args.iters, args.rounds,
                            not args.no_native)
        all_results.append(r)
        rl50 = r["rl"]["p50_ms"]
        rl95 = r["rl"]["p95_ms"]
        nat = r.get("native", {})
        nat50 = nat.get("p50_ms")
        if nat50:
            native_part = (
                f"native p50={nat50:9.4f} p95={nat.get('p95_ms', 0.0):9.4f} ms"
            )
            speed = f"{nat50 / rl50:6.2f}x"
        else:
            # --no-native (or a failed native dispatch): no timing to report.
            native_part = "native p50=      N/A p95=      N/A ms"
            speed = "  N/A"
        print(
            f"{shape['label']:<32} rl p50={rl50:9.4f} p95={rl95:9.4f} ms "
            f"(sync p50={r['rl_sync']['p50_ms']:9.4f}) | "
            f"{native_part} | {speed} | "
            f"err={r['max_abs_err']:.5f} | peak={r['peak_alloc_mb']:8.2f} MB",
            flush=True,
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
