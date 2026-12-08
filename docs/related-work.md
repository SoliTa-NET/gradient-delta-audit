# Related work and existing baselines

- [PyTorch `autograd.grad`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html)
  already computes VJPs from `grad_outputs`. This project packages comparisons,
  reporting, and controlled references around that existing primitive.
- [PyTorch `gradcheck`](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
  checks gradients against numerical differentiation. It is a useful independent
  check on a small, well-conditioned reference; it is not a universal oracle
  for the full low-precision execution of a large model.
- [TorchJD](https://github.com/SimplexLab/TorchJD) addresses multi-loss gradient
  computation and aggregation. Its outputs and goals differ from this narrow
  fixed-boundary numerical audit; some workflows may use both.
- The authors' [OPD gradient probe](https://github.com/benyucong/train-inference-mismatch-opd/blob/1fc4571cc5cb07173193fec546827956ae647fe5/tools/probe0/probe_lib.py)
  directly constructs difference fields and pulls them back through shared
  model computation. It is an example of an existing domain-specific direct
  difference, not a benchmark of this project.

These references make no claim that this tool finds a new mathematical
identity, that a given implementation is buggy, or that a numerical difference
affects final training quality.
