# Contributing

Thanks for taking a look. Small reproductions, documentation fixes and reports
from real gradient-comparison workflows are useful contributions.

## Set up and test

Install a PyTorch build appropriate for your device, then from the project root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m grad_delta demo --device cpu --dtype float64
```

The default tests run on CPU. The CUDA BF16 test skips when a supported device
is unavailable. The Qwen case has separate optional dependencies and model
requirements; see [its instructions](docs/qwen-case.md).

## Reporting a problem

Include a minimal example, the expected and observed behavior, Python and
PyTorch versions, device, dtype, and relevant report warnings. Describe how
the difference seed and any reference were constructed; the tool cannot infer
whether a caller's reference represents the intended target. Remove private
data from examples and reports before sharing.

Changes to numerical behavior should keep the measurement contract explicit,
include a meaningful test or reproducible example, and avoid treating an
unreferenced path difference as an accuracy verdict.
