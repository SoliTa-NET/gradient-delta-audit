# Getting started

[README](../README.md) · [中文教程](getting-started.zh-CN.md)

This walkthrough runs the synthetic diagnostic, explains its report, and
shows how to connect two PyTorch losses. The CPU example does not download
a model or dataset.

## 1. Install

Use Python 3.10+ and a PyTorch 2.0+ build for your device. Choose the
appropriate CPU or CUDA installation from the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).

From a local copy of this project, on Linux or macOS:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
# Install the PyTorch build appropriate for your machine, then:
python -m pip install -e .
~~~

On Windows PowerShell:

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install the PyTorch build appropriate for your machine, then:
python -m pip install -e .
~~~

Alternatively, invoke `.\.venv\Scripts\python.exe` instead of activating.
For a Windows embedded Python that cannot import the local project normally,
see `tools/run_embedded.ps1`.

## 2. Run the demo and read the report

~~~bash
python -m grad_delta demo --device cpu --dtype float64 --json output/cpu.json --svg output/cpu.svg
~~~

The terminal shows one row per signal scale. `output/cpu.json` has the full
report; `output/cpu.svg` plots relative errors. In float64 the direct path may
have exactly zero error, so it cannot appear on a logarithmic axis. Values can
vary by PyTorch version and device.

On hardware with CUDA BF16 support, try:

~~~bash
python -m grad_delta demo --device cuda --dtype bfloat16 --json output/bf16.json --svg output/bf16.svg
~~~

A supported CPU can also try `--device cpu --dtype bfloat16`. The demo is a
synthetic two-layer network with a fixed activation mask; its reference is an
analytic FP64 VJP for that stated target. It is not a training benchmark.

To inspect the row with `alpha = 0.01`, run this in Python from the project
directory after the CPU command:

~~~python
import json

with open("output/cpu.json", encoding="utf-8") as f:
    result = json.load(f)

row = next(item for item in result["rows"] if item["scale"] == 0.01)
report = row["audit"]
print("reference:", report["reference"]["description"])
print("boundary:", report["seeds"]["vjp_boundary_dtype"])
print("paths:", report["comparisons"])
print("checks:", report["loss_checks"]["status"])
print("direct error:", report["methods"]["delta_seed_vjp"]["aggregate"]["relative_error_l2"])
~~~

- `comparisons` describes differences between executed paths. Its relative
  denominator is the second named path, not necessarily a reference.
- `methods` has reference errors only when an applicable reference exists.
  A zero denominator produces `null`, not zero.
- `seeds` records the input and boundary dtypes and the effective seed
  discrepancy. `passed_not_a_proof` means checks passed at the stated
  tolerance, not that every bypass is ruled out.

## 3. Audit two losses

The runnable [MSE example](../examples/compare_losses.py) creates one model
output and two nearby targets:

~~~bash
python examples/compare_losses.py
~~~

The key steps are:

~~~python
output = model(inputs)
loss_a = torch.nn.functional.mse_loss(output, target_a)
loss_b = torch.nn.functional.mse_loss(output, target_b)
seed_a = torch.autograd.grad(loss_a, output, retain_graph=True)[0]
seed_b = torch.autograd.grad(loss_b, output, retain_graph=True)[0]

# For mean MSE: d(loss_a - loss_b)/d(output) = 2*(target_b-target_a)/N.
# Promote the stored targets before subtracting, without claiming to recover
# information that was already lost in storage.
delta_seed = 2.0 * (target_b.double() - target_a.double()) / output.numel()
result = audit(
    output, dict(model.named_parameters()), seed_a, seed_b,
    delta_seed=delta_seed, loss_a=loss_a, loss_b=loss_b,
)
print(result.report["comparisons"])
print(result.report["loss_checks"])
~~~

`loss_a` and `loss_b` are optional; supplying both adds the full
loss-difference backward. A caller may also provide `reference` and a
`reference_description`. By default, a supplied VJP reference is not scored
against the full loss-difference path; see the
[measurement contract](semantics.md#references-and-loss-checks).

The chosen output must cover the paths being compared. The losses' full graphs
can bypass it, and passing the numerical boundary checks does not prove they
do not. Repeated backwards may trigger user hooks. Use `retain_graph=True` if
you must use the graph again after the audit.

## 4. Try the real-model case

The [Qwen case](qwen-case.md) gives a fixed checkpoint revision, optional
dependencies, run command, output and limitations. It uses a reconstructed
`q`, one response and one parameter matrix; it does not include model weights.

## Troubleshooting

- **File exists:** choose a new output path or explicitly add `--overwrite`.
- **CUDA unavailable / BF16 unsupported:** use the CPU FP64 command first and
  check your installed PyTorch build and device support.
- **Reference or error is `null`:** no applicable reference was supplied, or
  its norm is zero. Compare paths without treating one as ground truth.
- **All paths agree or the difference is zero:** check the seed and boundary
  dtypes. Data already rounded away cannot be recovered by the audit.
- **The graph has been freed:** run a new forward, or request
  `retain_graph=True` when the caller needs the graph after the audit.

Run `python -m grad_delta --help` or `python -m grad_delta demo --help` for
all options.
