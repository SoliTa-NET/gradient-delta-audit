# Gradient Delta Audit

**Inspect small gradient differences before drawing big conclusions.**

[中文](README.zh-CN.md) · [Getting started](docs/getting-started.md) · [Qwen case](docs/qwen-case.md) · [Measurement contract](docs/semantics.md)

Gradient Delta Audit is a small, opt-in PyTorch diagnostic for researchers and
AI infrastructure developers comparing similar losses or gradient estimators.
When two gradients nearly cancel, separately computing and subtracting them
can produce a result that depends heavily on the numerical path. This tool
compares those paths on a shared forward graph and records the evidence.

![Three paths from a shared forward graph to a diagnostic report](docs/assets/audit-flow.svg)

It compares **separate VJPs**, a **direct difference-seed VJP**, and, when
losses are supplied, the **gradient of the loss difference**. It reports
gradient norms, path differences, effective seed norms and dtypes, boundary checks, and
optional errors against a reference you define.

## Quick start

Use Python 3.10+ with a compatible PyTorch 2.0+ installation. From this
project directory:

~~~bash
python -m pip install -e .
python -m grad_delta demo --device cpu --dtype float64 --json output/cpu.json --svg output/cpu.svg
~~~

The demo needs no model or dataset. It creates a controlled, fixed-state
example and compares its result with an analytic FP64 reference. Output files
are not overwritten unless you pass `--overwrite`.

For a BF16 run on a supported CUDA device:

~~~bash
python -m grad_delta demo --device cuda --dtype bfloat16 --json output/bf16.json --svg output/bf16.svg
~~~

The [step-by-step tutorial](docs/getting-started.md) explains the output,
shows how to use two real loss expressions, and covers CPU and Windows setup.

## Use it with your graph

~~~python
import torch
from grad_delta import audit

model = torch.nn.Linear(4, 3)
output = model(torch.randn(2, 4))  # one shared forward graph
seed_a = torch.ones_like(output, dtype=torch.float64) + 1e-5
seed_b = torch.ones_like(output, dtype=torch.float64)
delta = torch.full_like(output, 1e-5, dtype=torch.float64)  # formed independently

result = audit(output, dict(model.named_parameters()), seed_a, seed_b, delta_seed=delta)
print(result.report["comparisons"]["separate_vs_delta_seed"])
print(result.report["warnings"])
# Detached tensors: result.gradients["delta_seed_vjp"]["weight"]
~~~

With no reference, the report shows **differences between paths**, not which
path is correct. See [the tutorial](docs/getting-started.md#3-audit-two-losses)
and [the runnable MSE example](examples/compare_losses.py) for optional
`loss_a` and `loss_b`.

## Example: a synthetic weak signal

![Relative L2 error against an FP64 reference for three paths, using a synthetic BF16 experiment](artifacts/rtx5060_bf16.svg)

This is a **synthetic fixed-mask experiment**, run once on an RTX 5060 in BF16.
The horizontal axis scales a constructed difference seed; the vertical axis
is relative L2 error against its analytic FP64 reference. Smaller `alpha` means
a weaker signal. [Data and reproduction details](artifacts/README.md).

A direct seed helps in this example, but it is not a universal accuracy
guarantee. Compare the ordinary loss-difference path as well.

## A real-model case

In one [Qwen2.5-0.5B-Instruct case](docs/qwen-case.md), we compared Full SC
with Top-k on an RTX 5060 using BF16. The table shows the L2 norm of the
gradient difference for layer 12 `q_proj.weight`:

| Backward path | Full − Top-32 | Full − Top-128 |
| --- | ---: | ---: |
| Separate VJPs, then subtract | 0.0102404 | 0.00926747 |
| Backward of the loss difference | 0.000667240 | 0.000296265 |
| Direct difference-seed VJP | 0.000664168 | 0.000298146 |

Relative to the direct-seed result, the separate-path **vector difference**
is about 15.9× and 31.0× its norm; the loss-difference path differs by 1.37%
and 1.42%. These measure disagreement between paths, not error against a
full-model ground truth or a speedup. A conditional FP64 reference gives about
0.166% relative error for the direct path's final linear weight VJP only.

This is one fixed response and one parameter matrix. The case reconstructs
`q` rather than replaying the original vLLM/verl state; it does not establish
a training benefit. See the [case report](docs/qwen-case.md) for the reference,
limitations and reproduction instructions. Model weights are not included.

## Scope

- The API needs one live, shared PyTorch output graph, connected dense target
  tensors, and output-shaped seeds on one CPU or CUDA device. It does not
  analyze saved gradients or logs alone.
- An independently constructed delta seed may preserve information that
  separately rounded seeds have lost; it cannot recover bits lost before the
  tool receives them. It is not an automatic fix.
- The audit performs multiple backwards and may retain a large graph. It does
  not assign leaf parameter `.grad` or step an optimizer; autograd hooks can
  still have side effects.
- A supplied reference is the caller's responsibility. A passing boundary
  check is not proof that a loss has no other parameter path. See the
  [measurement contract](docs/semantics.md) for the exact interpretation.

## Development

~~~bash
python -m unittest discover -s tests -v
~~~

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT license](LICENSE);
the example fixture has [third-party notices](THIRD_PARTY_NOTICES.md).
