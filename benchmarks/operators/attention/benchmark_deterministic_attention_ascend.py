# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend NPU benchmark for the deterministic standard-softmax attention op.

Measures the RL-Kernel Ascend kernels (forward and backward), the matching
torch_npu native op (``F.scaled_dot_product_attention``), peak memory, and
checks the bitwise determinism of repeated runs.

Timing follows the shared protocol: device-event batch timing is the primary
number (warmup >= 30, >= 100 calls inside one Event window, 3 rounds, P50),
and a per-iteration wall clock is reported as the secondary number.

Example:
    flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
      'cd <worktree> && python3 \
         benchmarks/operators/attention/benchmark_deterministic_attention_ascend.py \
         --dtype bf16 --json /tmp/ascend_attn.json'
"""

import argparse
import json
import math
import statistics
import sys
import time

import torch
import torch.nn.functional as F


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _resolve_device(requested: str) -> str:
    if requested:
        return requested
    return "npu:0"


def _op():
    from rl_engine.backends.ascend.attention.deterministic_attn import (
        DeterministicAttentionAscendOp,
    )

    return DeterministicAttentionAscendOp()


def ev_loop(fn, warmup: int = 30, iters: int = 100, rounds: int = 3):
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
    return statistics.median(samples), samples[-1]


def wall_loop(fn, warmup: int = 10, iters: int = 30, inner: int = 10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3 / inner)
    samples.sort()
    return samples[len(samples) // 2], samples[int(len(samples) * 0.95) - 1]


def _make_qkv(shape, dtype, device, seed=0):
    B, Hq, Hkv, Sq, Skv = shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(B, Hq, Sq, 128, dtype=dtype, generator=g).to(device)
    k = torch.randn(B, Hkv, Skv, 128, dtype=dtype, generator=g).to(device)
    v = torch.randn(B, Hkv, Skv, 128, dtype=dtype, generator=g).to(device)
    go = torch.randn(B, Hq, Sq, 128, dtype=torch.float32, generator=g).to(device)
    return q, k, v, go


def benchmark_shape(shape, dtype, device, causal, with_bwd, iters, check_determinism):
    from rl_engine.contracts.numerical import load_contract, resolve_tolerance
    from rl_engine.reference.attention.standard_attn import NativeAttentionOp

    op = _op()
    q, k, v, go = _make_qkv(shape, dtype, device)
    scale = 1.0 / math.sqrt(128)
    res = {"shape": list(shape), "dtype": str(dtype), "causal": causal}

    fwd_p50, fwd_p95 = ev_loop(lambda: op(q, k, v, causal=causal), iters=iters)
    wall_p50, wall_p95 = wall_loop(lambda: op(q, k, v, causal=causal))
    res["fwd_ms"] = {"p50": fwd_p50, "p95": fwd_p95, "wall_p50": wall_p50, "wall_p95": wall_p95}

    qn, kn, vn, gon = q.detach(), k.detach(), v.detach(), go.to(dtype)
    nat_p50, nat_p95 = ev_loop(
        lambda: F.scaled_dot_product_attention(qn, kn, vn, is_causal=causal, scale=scale),
        iters=iters,
    )
    res["native_fwd_ms"] = {"p50": nat_p50, "p95": nat_p95}
    res["fwd_vs_native"] = fwd_p50 / nat_p50
    del qn, kn, vn, gon

    if with_bwd:
        qb = q.detach().clone().requires_grad_(True)
        kb = k.detach().clone().requires_grad_(True)
        vb = v.detach().clone().requires_grad_(True)
        gw = go.to(dtype)
        out = op(qb, kb, vb, causal=causal)

        def bwd():
            torch.autograd.grad(out, (qb, kb, vb), gw, retain_graph=True)

        torch.npu.reset_peak_memory_stats()
        bwd_p50, bwd_p95 = ev_loop(bwd, warmup=10, iters=max(20, iters // 2))
        wall_b50, _ = wall_loop(bwd, warmup=5, iters=20)
        res["bwd_ms"] = {"p50": bwd_p50, "p95": bwd_p95, "wall_p50": wall_b50}
        res["peak_mem_mb"] = torch.npu.max_memory_allocated() / (1024 * 1024)
        del out

        qn = q.detach().clone().requires_grad_(True)
        kn = k.detach().clone().requires_grad_(True)
        vn = v.detach().clone().requires_grad_(True)
        on = F.scaled_dot_product_attention(qn, kn, vn, is_causal=causal, scale=scale)

        def nat_bwd():
            torch.autograd.grad(on, (qn, kn, vn), gw, retain_graph=True)

        natb_p50, natb_p95 = ev_loop(nat_bwd, warmup=10, iters=max(20, iters // 2))
        res["native_bwd_ms"] = {"p50": natb_p50, "p95": natb_p95}
        res["bwd_vs_native"] = bwd_p50 / natb_p50
        del on, qn, kn, vn

    if check_determinism:
        grad_ok = True
        with torch.no_grad():
            first = op(q, k, v, causal=causal)
            for _ in range(20):
                grad_ok = grad_ok and torch.equal(first, op(q, k, v, causal=causal))
        res["repeat_bitwise"] = bool(grad_ok)
        if with_bwd:
            qb = q.detach().clone().requires_grad_(True)
            kb = k.detach().clone().requires_grad_(True)
            vb = v.detach().clone().requires_grad_(True)
            gw = go.to(dtype)
            base = torch.autograd.grad(op(qb, kb, vb, causal=causal), (qb, kb, vb), gw)
            det = True
            for _ in range(10):
                again = torch.autograd.grad(op(qb, kb, vb, causal=causal), (qb, kb, vb), gw)
                det = det and all(torch.equal(a, b) for a, b in zip(base, again))
            res["grad_repeat_bitwise"] = bool(det)
    return res


DEFAULT_SHAPES = [
    # issue #563 baseline shape
    (2, 8, 2, 128, 128),
    # Qwen3-8B representative shapes (GQA 32/8)
    (1, 32, 8, 1, 1024),
    (1, 32, 8, 512, 512),
    (1, 32, 8, 2048, 2048),
    # unaligned / padding-friendly shapes
    (1, 8, 2, 65, 129),
    (2, 4, 2, 64, 100),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--device", default="")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-bwd", action="store_true")
    parser.add_argument("--non-causal", action="store_true")
    parser.add_argument("--shape", default=None, help="B,Hq,Hkv,Sq,Skv")
    parser.add_argument("--json", default=None)
    parser.add_argument("--no-determinism", action="store_true")
    args = parser.parse_args()

    if not _npu_available():
        raise SystemExit("torch_npu is not available on this host")
    device = _resolve_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    shapes = [
        tuple(int(x) for x in args.shape.split(","))
    ] if args.shape else DEFAULT_SHAPES

    results = []
    header = (
        f"{'shape':<22} {'dtype':<8} {'fwd P50':>9} {'fwd P95':>9} {'nat fwd':>9} "
        f"{'bwd P50':>9} {'nat bwd':>9} {'peak MB':>9} {'bitwise':>8}"
    )
    print(header)
    print("-" * len(header))
    for shape in shapes:
        try:
            res = benchmark_shape(
                shape, dtype, device, not args.non_causal, not args.no_bwd, args.iters,
                not args.no_determinism,
            )
        except RuntimeError as exc:
            print(f"{str(shape):<22} ERROR {str(exc)[:120]}")
            continue
        results.append(res)
        bit = ""
        if "repeat_bitwise" in res:
            bit = "yes" if res["repeat_bitwise"] else "NO"
        print(
            f"{str(shape):<22} {args.dtype:<8} "
            f"{res['fwd_ms']['p50']:>9.3f} {res['fwd_ms']['p95']:>9.3f} "
            f"{res['native_fwd_ms']['p50']:>9.3f} "
            f"{res.get('bwd_ms', {}).get('p50', float('nan')):>9.3f} "
            f"{res.get('native_bwd_ms', {}).get('p50', float('nan')):>9.3f} "
            f"{res.get('peak_mem_mb', float('nan')):>9.1f} {bit:>8}",
            flush=True,
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"dtype": str(dtype), "results": results}, f, indent=2)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
    sys.exit(0)
