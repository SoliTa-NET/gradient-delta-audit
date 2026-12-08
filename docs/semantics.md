# Measurement contract

## What is being compared

Let `y = f(theta)` be the particular output tensor and `J` its mathematical
Jacobian at a fixed forward state. The caller supplies two cotangents `a` and
`b`. For a pure real linear VJP, `Jᵀa − Jᵀb = Jᵀ(a − b)` in real arithmetic.
The tool measures floating-point execution paths, where this identity need not
hold exactly. It does not infer what the caller's ideal objective should be.

1. `separate_vjp`: evaluate two VJPs at the same retained output, promote each
   resulting parameter gradient to float64, then subtract. This preserves the
   two computed gradient values but cannot repair their prior rounding.
2. `delta_seed_vjp`: evaluate a single VJP using an explicitly supplied
   `delta_seed`, or the difference formed from the supplied `a` and `b`.
3. `loss_difference` (optional): differentiate the scalar expression
   `loss_a - loss_b` through its full graph. This can include parameter paths
   that bypass `y`; it is not automatically the same target as the two VJPs.

The comparison is not an equality test for two independently run models,
different dropout masks, different forward states, clipping or optimizer
updates. Backward hooks, custom backwards and other mutable state may make
repeated calls incomparable. The caller is responsible for ensuring an
appropriate, pure first-order graph; the tool cannot prove this.

## Seed precision

Each incoming seed must already be on the output device. The tool explicitly
casts `a`, `b` and the constructed delta to `output.dtype` before the VJP.
The report records their input dtypes, the delta source, the boundary dtype,
and the L2 discrepancy between the direct boundary seed and the float64
difference of the two individually cast boundary seeds. This discrepancy can
be intentional: a directly derived delta can retain information that two
individually rounded seeds have lost.

The tool cannot recreate information already lost in supplied seeds, inputs or
saved forward states. FP64 construction also does not force the model's
backward operations to execute in FP64. The API deliberately does not change
global precision, deterministic-algorithm or backend settings.

## References and loss checks

The optional reference is a mapping with exactly the target names, shapes and
devices. Its dtype and a required free-text description appear in the report.
It may be an analytic fixed-state VJP, a carefully defined local reconstruction,
or something else chosen by the caller. The tool cannot certify it. Recomputing
a forward in FP32 or FP64 can change the Jacobian and therefore does not by
itself establish a same-state reference.

With two losses, the tool compares each loss-derived cotangent to the supplied
seed and compares each full loss gradient to a VJP using the loss's actual
cotangent at `y`. Each L2 check passes if
`difference <= check_atol + check_rtol * max(norm_a, norm_b)`. A failure can
indicate a bypass, seed mismatch, numerical path difference or stateful
backward. A pass is **not a proof**, particularly when an absolute discrepancy
is small relative to large component gradients but large relative to the
desired difference.

Accordingly, a reference is applied to `loss_difference` only if the caller
sets `loss_reference_compatible=True` and all four checks pass. Even then the
reported error is conditional on the caller's reference and declaration. Failed
checks always suppress that path's reference error. A method-to-method
comparison is retained as a descriptive observation, not a bug verdict.

## Report fields

- `environment`: PyTorch/Python versions, device, matmul and determinism settings.
- `seeds`: source and boundary dtypes, effective seed norms and differences.
- `reference`: caller's description, per-input dtypes and reference norm, or
  `null` when not provided.
- `loss_checks`: individual checks, tolerances and an explicit
  `passed_not_a_proof` or `inconsistent` status; `null` without losses.
- `methods`: aggregate and per-input norms; reference errors only where an
  applicable reference was supplied and the relevant conditions are met.
- `comparisons`: L2 discrepancy between paths. The relative denominator is the
  second named path, not an implicit truth.
- `warnings`: interpretive limits and detected discrepancies.

The relative error denominator is the norm of the reference. For a zero
denominator the result is `null`, not zero. Nonfinite input, seed, reference,
gradient or metric values are rejected rather than emitted as invalid JSON.
The caller receives detached gradient tensors separately; the tool does not
automatically put model weights, seeds or training examples in the report.
The caller controls the free-text reference description.

## Resources and graph lifetime

Every target must be connected to the selected output and reside on its CPU or
CUDA device.
Unused targets, sparse tensors, multiple output tensors, higher-order gradients,
distributed collectives and mixed-device graphs are outside v0.1's contract.
All backwards use the supplied live graph. `retain_graph=False` releases it on
the final VJP; `True` leaves it for the caller to release. Diagnostics can use
substantial memory and repeated computation, especially when losses are also
supplied. These costs are not an end-to-end performance benchmark. The tool
does not assign leaf parameter `.grad`; PyTorch hooks and retained non-leaf
gradients may nevertheless have their normal side effects.
