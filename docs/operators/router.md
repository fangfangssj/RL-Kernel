# MoE router and auxiliary loss

The router projects hidden states onto experts, selects the highest logits,
and returns gate weights. The Qwen3.6-35B-A3B profile uses a hidden size of
2048, 256 experts and eight selected experts per token.

## Public Interface

```python
from rl_engine.ops.moe.router import (
    RouterResult, qwen3_router_contract, router_forward, router_logits, router_topk,
)
```

| Function / class | Signature | Outputs and behavior |
| --- | --- | --- |
| `qwen3_router_contract` | `(*, hidden_size=2048, num_experts=256, top_k=8, input_dtype="float32", output_dtype="bfloat16", normalize_selected_weights=True, routing_scale=1.0) -> MoENumericalContract` | Pinned Qwen3.6 router profile; `input_dtype` is the routing-stage logits dtype. |
| `router_logits` | `(hidden [T,H], weight [E,H], contract=None) -> fp32 [T,E]` | CPU: model FP32 matmul; NPU: fixed-size BF16 projection with FP32 output or rowwise FP32 GEMM. Differentiable wrt hidden/weight. |
| `router_topk` | `(logits [T,E], contract=None) -> RoutingResult(expert_ids int64 [T,K], weights fp32 [T,K])` | Stable descending top-k with ascending-ID ties and fixed-tree softmax/renormalization. With `contract=None`, `E` is inferred from `logits.shape[1]` and remaining fields use the pinned Qwen3 defaults (`top_k=8`, normalized, scale 1.0; `E < 8` is rejected by the contract). Weights differentiable wrt logits at fixed IDs; IDs non-differentiable. |
| `router_forward` | `(hidden [T,H], weight [E,H], contract=None) -> RouterResult(logits, expert_ids, weights)` | Combined projection + routing. Logits and weights preserve autograd to hidden/weight (and weights to logits); IDs have no gradient. |
| `RouterAscendOp` | `(hidden, weight, contract=None).forward() -> (expert_ids, weights)`; `route(logits, contract)`; `forward_with_logits(...)`; `logits(hidden, weight, contract=None)` | Registry / `OP_SPECS` surface; `logits` uses the same validated projection entry; requires compiled Ascend kernels. |

## Example

```python
import torch
from rl_engine.contracts.operators.router_aux_loss import qwen3_router_aux_loss_config
from rl_engine.ops.moe.router import qwen3_router_contract, router_forward
from rl_engine.ops.moe.router_aux_loss import router_aux_loss

contract = qwen3_router_contract()
hidden = torch.randn(7, 2048, dtype=torch.bfloat16, device="npu", requires_grad=True)
weight = torch.randn(256, 2048, dtype=torch.bfloat16, device="npu", requires_grad=True)
out = router_forward(hidden, weight, contract)
aux = router_aux_loss(
    out.logits, out.expert_ids, contract=contract,
    config=qwen3_router_aux_loss_config(enabled=True),
)
aux.loss.backward()
```

## Routing and gradients

The CPU path uses the FP32 reference projection. On Ascend, BF16 inputs with
H=2048 and E=256 use `torch.mm` with FP32 output when the NPU backend
provides this overload. Each call has 128 rows, including zero padding for
a short final tile. This keeps the projection shape independent of token
count and avoids rounding logits through BF16 before selection.

Other shapes, FP32 inputs and runtimes without this overload use the rowwise
FP32 kernel. The two projections can round differently, which can affect
selection near a tie. Invariance applies within a fixed backend and profile.
Ascend requires the compiled NPU extension. Routing accepts strided FP32, BF16 or
FP16 logits and computes softmax in FP32 with a fixed adjacent-pair sum.
The kernels support up to 4096 experts and 128 selected experts.

Selection uses descending input logits and breaks ties by ascending expert ID.
IDs are discrete. Gate gradients hold selection fixed. The gate weights
depend on the returned logits, so `torch.autograd.grad(out.weights, out.logits,
grad_outputs=dy)` yields the gate contribution. For an empty batch, projection
backward returns an empty hidden gradient and a zero weight gradient. Ascend validates the
range and uniqueness of IDs before gate backward. Reordering tokens can
change the summation order of the weight gradient.

## Auxiliary loss

The loss uses probabilities over all experts. Omit `expert_ids` to select
experts internally. Disabled calls return `loss=None`. Enabled calls return a
differentiable scalar, unscaled loss, counts, probability statistics and
gradient coefficients. Auxiliary gradients support first-order differentiation.

Use `valid_mask` to exclude padding. Masked rows receive zero gradients.
An empty domain returns zero loss. Nonfinite logits or duplicate or out-of-range expert IDs in a valid row
raise `MoEContractError` in the CPU reference and produce NaN loss in the
Ascend kernel. Duplicate logical IDs raise on both paths.

The native registry implementation always uses the CPU fixed-tree reference.
For NPU inputs it copies the inputs to CPU and returns the loss and statistics
on the input device. The copies preserve the logits gradient. The execution
record reports `pytorch_cpu_fixed_tree`. The registry can use this fallback
when the Ascend extension is unavailable. Direct NPU calls to
`router_aux_loss` require the extension.

Unique `logical_ids` define the order of valid tokens for summation.
The Ascend binding requires a supplied order to cover every valid row once.
`chunk_rows` changes launch boundaries while preserving the arithmetic order.
The reducer combines int64 counts and FP32 probability sums on CPU.
Callers provide per-rank statistics and handle communication.

See the [MoE numerical contract](../contracts/moe.md#router-auxiliary-loss-profile)
for the formula, denominator and gradient rules.
