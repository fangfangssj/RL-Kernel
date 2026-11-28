# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the Ascend embedding op (forward + backward) against the native op.

Two timing metrics are reported for every implementation, per PROTOCOL §3:

* ``evt_*``  - device-event batch timing (primary): warmup, then one event pair
  around ``iters`` back-to-back calls, repeated ``rounds`` times; P50/P95 of
  the per-round averages. Immune to per-iteration synchronisation overhead.
* ``iter_*`` - per-iteration wall clock with a synchronise on each side
  (secondary; the shape used by the issue table). On this machine a single
  ``torch.npu.synchronize()`` costs ~0.45 ms, so every sub-millisecond op
  measures ~0.9 ms here regardless of implementation.

Usage (always inside the shared NPU lock):

  flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock -c \
    'cd /opt/atomgit/rlk-wt-embedding && python3 \
       benchmarks/operators/embedding/benchmark_embedding.py --json out.json'

``--baseline --old-wrapper <file>`` benchmarks the pre-optimization op instead:
load the previous ``rl_engine/backends/ascend/embedding/embedding.py`` from git
(``git show <rev>:<path> > /tmp/old_embedding.py``) and restore the baseline
``_C_npu`` .so, so the numbers reproduce the issue's baseline row.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

WARMUP = 30
ITERS = 100
ROUNDS = 3


@dataclass
class Case:
    name: str
    vocab: int
    hidden: int
    dtype: torch.dtype
    ids_shape: tuple[int, ...]
    ids_kind: str = "uniform"  # uniform | hot | boundary
    seed: int = 0
    iters: int | None = None


def default_cases() -> list[Case]:
    return [
        # Issue reference shape: ids (2,3) x V=256 x H=12288, all dtypes.
        Case("issue_v256_h12288_fp32", 256, 12288, torch.float32, (2, 3)),
        Case("issue_v256_h12288_bf16", 256, 12288, torch.bfloat16, (2, 3)),
        Case("issue_v256_h12288_fp16", 256, 12288, torch.float16, (2, 3)),
        # Qwen3-8B real dims.
        Case("qwen_prefill_bf16", 151936, 4096, torch.bfloat16, (2, 2048), iters=50),
        Case("qwen_decode_bf16", 151936, 4096, torch.bfloat16, (1, 128)),
        Case("qwen_4096ids_bf16", 151936, 4096, torch.bfloat16, (4096,), iters=50),
        Case("qwen_32768ids_bf16", 151936, 4096, torch.bfloat16, (32768,), iters=10),
        # Unaligned hidden sizes (32 B alignment: fp32 = 8 elems, bf16 = 16).
        Case("unaligned_h4097_fp32", 256, 4097, torch.float32, (2, 3)),
        Case("unaligned_h4097_bf16", 256, 4097, torch.bfloat16, (2, 3)),
        Case("unaligned_h12289_bf16", 256, 12289, torch.bfloat16, (2, 3)),
        Case("tiny_h33_bf16", 256, 33, torch.bfloat16, (2, 3)),
        # Hot (heavy duplicate) ids: stresses deterministic scatter-add grouping.
        Case("hot_ids_4096_bf16", 256, 4096, torch.bfloat16, (4096,), ids_kind="hot"),
        Case("hot_ids_32768_fp32", 1024, 4096, torch.float32, (32768,), ids_kind="hot", iters=20),
        # Boundary ids 0 and V-1 plus duplicates.
        Case("boundary_ids_bf16", 151936, 4096, torch.bfloat16, (4, 8), ids_kind="boundary"),
    ]


def make_inputs(case: Case, device: str):
    gen = torch.Generator(device="cpu").manual_seed(case.seed)
    numel = 1
    for dim in case.ids_shape:
        numel *= dim
    if case.ids_kind == "hot":
        ids = torch.randint(0, 8, (numel,), generator=gen)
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
    grad_gen = torch.Generator(device="cpu").manual_seed(case.seed + 1000)
    grad_rows = torch.randn(*case.ids_shape, case.hidden, dtype=case.dtype, generator=grad_gen)
    return (
        ids.reshape(case.ids_shape).to(device),
        weight.to(device),
        grad_rows.to(device),
    )


def _percentile(samples: list[float], q: float) -> float:
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bench_events(fn: Callable[[], object], warmup: int, iters: int, rounds: int) -> dict:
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
    return {
        "evt_p50_ms": _percentile(samples, 0.50),
        "evt_p95_ms": _percentile(samples, 0.95),
        "evt_rounds_ms": samples,
    }


def bench_iter(fn: Callable[[], object], warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return {
        "iter_p50_ms": _percentile(samples, 0.50),
        "iter_p95_ms": _percentile(samples, 0.95),
    }


def measure(case: Case, make_impls, ids, weight, grad_rows) -> dict:
    impls = make_impls(ids, weight, grad_rows)
    iters = case.iters or ITERS
    row_bytes = case.hidden * weight.element_size()
    rec: dict = {
        "case": case.name,
        "vocab": case.vocab,
        "hidden": case.hidden,
        "dtype": str(case.dtype),
        "ids_shape": list(case.ids_shape),
        "ids_kind": case.ids_kind,
        "num_ids": ids.numel(),
        "row_bytes": row_bytes,
        "iters": iters,
        "forward": {},
        "backward": {},
    }
    for label, fns in impls.items():
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        fns["fwd"]()
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        torch.npu.reset_peak_memory_stats()
        out = bench_events(fns["fwd"], WARMUP, iters, ROUNDS)
        out.update(bench_iter(fns["fwd"], WARMUP, min(iters, 50)))
        out["peak_mem_bytes"] = peak
        rec["forward"][label] = out
    for label, fns in impls.items():
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        fns["bwd"]()
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        torch.npu.reset_peak_memory_stats()
        out = bench_events(fns["bwd"], WARMUP, iters, ROUNDS)
        out.update(bench_iter(fns["bwd"], WARMUP, min(iters, 50)))
        out["peak_mem_bytes"] = peak
        rec["backward"][label] = out
    del ids, weight, grad_rows
    torch.npu.empty_cache()
    print(
        f"  fwd asc {rec['forward']['ascend']['evt_p50_ms']*1e3:8.2f} us "
        f"native {rec['forward']['native']['evt_p50_ms']*1e3:8.2f} us | "
        f"bwd asc {rec['backward']['ascend']['evt_p50_ms']*1e3:9.2f} us "
        f"native {rec['backward']['native']['evt_p50_ms']*1e3:9.2f} us",
        flush=True,
    )
    return rec


def load_old_wrapper(path: str):
    spec = importlib.util.spec_from_file_location("_embedding_baseline_wrapper", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    global WARMUP, ITERS, ROUNDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--skip-backward", action="store_true")
    ap.add_argument("--baseline", action="store_true",
                    help="benchmark the pre-optimization op (needs the baseline .so)")
    ap.add_argument("--old-wrapper", default=None,
                    help="path to the pre-optimization embedding.py wrapper")
    args = ap.parse_args()
    WARMUP, ITERS, ROUNDS = args.warmup, args.iters, args.rounds

    import pathlib

    import rl_engine
    from rl_engine import _C_npu

    root = pathlib.Path.cwd().resolve()
    assert pathlib.Path(rl_engine.__file__).resolve().is_relative_to(root)
    assert pathlib.Path(_C_npu.__file__).resolve().is_relative_to(root)

    if args.baseline:
        if not args.old_wrapper:
            raise SystemExit("--baseline needs --old-wrapper")
        wrapper = load_old_wrapper(args.old_wrapper)
    else:
        from rl_engine.backends.ascend.embedding import embedding as wrapper

    torch.npu.set_device(0)
    op = wrapper.AscendEmbeddingOp()

    def make_impls(ids, weight, grad_rows):
        def ascend_bwd():
            weight_g = weight.detach().clone().requires_grad_(True)
            op(ids, weight_g).backward(grad_rows)
            return weight_g

        def native_bwd():
            weight_g = weight.detach().clone().requires_grad_(True)
            F.embedding(ids, weight_g).backward(grad_rows)
            return weight_g

        return {
            "ascend": {"fwd": lambda: op(ids, weight), "bwd": ascend_bwd},
            "native": {"fwd": lambda: F.embedding(ids, weight), "bwd": native_bwd},
        }

    cases = default_cases()
    if args.only:
        cases = [c for c in cases if args.only in c.name]

    results = {
        "mode": "baseline" if args.baseline else "optimized",
        "npu": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "warmup": WARMUP,
        "iters": ITERS,
        "rounds": ROUNDS,
        "cases": [],
    }
    for case in cases:
        print(f"== {case.name} ({case.dtype}, ids={case.ids_shape}) ==", flush=True)
        ids, weight, grad_rows = make_inputs(case, "npu")
        rec = measure(case, make_impls, ids, weight, grad_rows)
        rec["forward"]["ascend_fp32"] = bench_events(
            lambda: op.forward_fp32(ids, weight), WARMUP, case.iters or ITERS, ROUNDS
        )
        results["cases"].append(rec)
        del ids, weight, grad_rows

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
