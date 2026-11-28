"""Baseline profiling for the Ascend embedding op (kernel-level durations).

Run under the shared NPU lock:
  flock -w 7200 /opt/atomgit/rlk-opt/locks/npu.lock \
    -c 'cd /opt/atomgit/rlk-wt-embedding && python3 benchmarks/operators/embedding/profile_embedding.py --out /opt/atomgit/rlk-opt/results/embedding/profile/base'
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu
import torch.nn.functional as F


def profile_case(name, fn, out_dir, iters=10):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU,
                    torch_npu.profiler.ProfilerActivity.CPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(d)),
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
    print(f"profiled {name} -> {d}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.npu.set_device(0)
    dev = "npu"

    from rl_engine.backends.ascend.embedding.embedding import AscendEmbeddingOp

    op = AscendEmbeddingOp()

    # (a) issue shape forward
    ids = torch.randint(0, 256, (2, 3), device=dev).long()
    w = torch.randn(256, 12288, device=dev, dtype=torch.float32)
    profile_case("fwd_issue_fp32", lambda: op(ids, w), args.out)

    wb = w.to(torch.bfloat16)
    profile_case("fwd_issue_bf16", lambda: op(ids, wb), args.out)

    # (b) qwen large-id forward
    ids_q = torch.randint(0, 151936, (4096,), device=dev).long()
    wq = torch.randn(151936, 4096, device=dev, dtype=torch.bfloat16)
    profile_case("fwd_qwen4096_bf16", lambda: op(ids_q, wq), args.out)

    # (c) issue-shape backward
    grad_out = torch.randn(2, 3, 12288, device=dev, dtype=torch.float32)

    def step_issue():
        wg = w.detach().clone().requires_grad_(True)
        op(ids, wg).backward(grad_out)
        return wg

    profile_case("bwd_issue_fp32", step_issue, args.out)

    # (d) qwen 4096-id backward (bf16)
    grad_q = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)

    def step_qwen():
        wg = wq.detach().clone().requires_grad_(True)
        op(ids_q, wg).backward(grad_q)
        return wg

    profile_case("bwd_qwen4096_bf16", step_qwen, args.out, iters=3)

    # (d2) duplicate-heavy large batch (one group holds thousands of rows)
    ids_hot = torch.randint(0, 8, (32768,), device=dev).long()
    w_hot = torch.randn(1024, 4096, device=dev, dtype=torch.float32)
    grad_hot = torch.randn(32768, 4096, device=dev, dtype=torch.float32)

    def step_hot():
        wg = w_hot.detach().clone().requires_grad_(True)
        op(ids_hot, wg).backward(grad_hot)
        return wg

    profile_case("bwd_hot32768_fp32", step_hot, args.out, iters=2)

    # (e) native forward for reference kernel names
    profile_case("native_fwd_issue_fp32",
                 lambda: F.embedding(ids, w), args.out)
    profile_case("native_fwd_qwen4096_bf16",
                 lambda: F.embedding(ids_q, wq), args.out)

    def native_step_issue():
        wg = w.detach().clone().requires_grad_(True)
        F.embedding(ids, wg).backward(grad_out)
        return wg

    profile_case("native_bwd_issue_fp32", native_step_issue, args.out)

    def native_step_qwen():
        wg = wq.detach().clone().requires_grad_(True)
        F.embedding(ids_q, wg).backward(grad_q)
        return wg

    profile_case("native_bwd_qwen4096_bf16", native_step_qwen, args.out, iters=3)


if __name__ == "__main__":
    main()
