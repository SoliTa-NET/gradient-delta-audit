"""Compare first-order VJPs at an explicitly chosen output boundary.

This module does not discover the intended mathematical objective, certify
reference gradients, or detect every bypass, hook, or stateful backward.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import platform
from typing import Any

import torch


_SUPPORTED_DTYPES = (torch.float64, torch.float32, torch.bfloat16)


@dataclass(frozen=True)
class AuditResult:
    """Serializable measurements and detached parameter gradients.

    ``gradients`` is keyed by method, then by the input names supplied to
    :func:`audit`. Separate gradients are subtracted in float64 after the two
    VJPs have completed; the other gradients keep their returned dtype.
    """

    report: dict[str, Any]
    gradients: dict[str, dict[str, torch.Tensor]]


def _dtype(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _check_finite(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor.detach()).all().item()):
        raise ValueError(f"{name} contains NaN or infinity")


def _validate_seed(seed: torch.Tensor, output: torch.Tensor, name: str) -> None:
    if not isinstance(seed, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if seed.layout != torch.strided or not torch.is_floating_point(seed):
        raise TypeError(f"{name} must be a dense real floating-point tensor")
    if seed.shape != output.shape or seed.device != output.device:
        raise ValueError(f"{name} must have the same shape and device as output")
    _check_finite(seed, name)


def _validate_inputs(
    inputs: Mapping[str, torch.Tensor] | Sequence[torch.Tensor], output: torch.Tensor
) -> dict[str, torch.Tensor]:
    if isinstance(inputs, Mapping):
        named = dict(inputs)
    else:
        named = {f"input_{i}": value for i, value in enumerate(inputs)}
    if not named:
        raise ValueError("inputs must contain at least one target tensor")
    if any(not isinstance(name, str) or not name for name in named):
        raise ValueError("input names must be nonempty strings")
    if len({id(value) for value in named.values()}) != len(named):
        raise ValueError("the same target tensor cannot be listed more than once")
    for name, value in named.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"input {name!r} must be a torch.Tensor")
        if value.layout != torch.strided or value.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"input {name!r} must be a dense float64, float32, or bfloat16 tensor")
        if not value.requires_grad or value.device != output.device or value.numel() == 0:
            raise ValueError(f"input {name!r} must require grad, be nonempty, and share output's device")
    return named


def _norm(tensors: Sequence[torch.Tensor]) -> float:
    result = 0.0
    for tensor in tensors:
        value = float(torch.linalg.vector_norm(tensor.detach().to(torch.float64)).item())
        result = math.hypot(result, value)
    if not math.isfinite(result):
        raise ValueError("a gradient or metric overflowed; finite diagnostics are required")
    return result


def _difference(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    return tuple(x.detach().to(torch.float64) - y.detach().to(torch.float64) for x, y in zip(a, b))


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    value = numerator / denominator
    return value if math.isfinite(value) else None


def _comparison(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> dict[str, float | None]:
    absolute = _norm(_difference(a, b))
    denominator = _norm(b)
    return {
        "absolute_l2": absolute,
        "denominator_l2": denominator,
        "relative_l2": _ratio(absolute, denominator),
    }


def _close(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor], atol: float, rtol: float) -> dict[str, Any]:
    absolute = _norm(_difference(a, b))
    scale = max(_norm(a), _norm(b))
    threshold = atol + rtol * scale
    return {"absolute_l2": absolute, "scale_l2": scale, "threshold": threshold, "passed": absolute <= threshold}


def _result_stats(
    values: Sequence[torch.Tensor], reference: Sequence[torch.Tensor] | None
) -> dict[str, float | None]:
    data: dict[str, float | None] = {
        "gradient_l2": _norm(values),
        "absolute_error_l2": None,
        "relative_error_l2": None,
        "max_absolute_error": None,
    }
    if reference is not None:
        diff = _difference(values, reference)
        error = _norm(diff)
        data["absolute_error_l2"] = error
        data["relative_error_l2"] = _ratio(error, _norm(reference))
        data["max_absolute_error"] = max(float(x.abs().max().item()) for x in diff)
    return data


def audit(
    output: torch.Tensor,
    inputs: Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    seed_a: torch.Tensor,
    seed_b: torch.Tensor,
    *,
    delta_seed: torch.Tensor | None = None,
    loss_a: torch.Tensor | None = None,
    loss_b: torch.Tensor | None = None,
    reference: Mapping[str, torch.Tensor] | None = None,
    reference_description: str | None = None,
    loss_reference_compatible: bool = False,
    check_atol: float = 1e-8,
    check_rtol: float = 1e-4,
    retain_graph: bool = False,
) -> AuditResult:
    """Inspect two seed VJPs, their direct difference, and optional losses.

    ``output`` must be one tensor from one retained forward graph, and all
    targets must be connected to it. Seeds are fixed first-order cotangents;
    they are cast explicitly to ``output.dtype`` before entering the VJP.
    Provide an independently formed ``delta_seed`` to avoid subtracting
    already-rounded seeds. A reference is optional, but its semantics must be
    described by the caller. No reference is computed or certified here.

    Optional scalar losses are evaluated through their full graphs. Numerical
    checks compare their seeds and their full gradients with the chosen output
    boundary. Passing those checks does not prove that no bypass exists. The
    reference is applied to the loss-difference path only if the caller also
    explicitly declares ``loss_reference_compatible=True`` and checks pass.
    ``retain_graph=False`` frees the graph on the final backward, as in PyTorch.
    The function does not assign leaf parameter ``.grad`` or execute an
    optimizer step. Autograd hooks and retained non-leaf gradients can still
    have side effects under PyTorch's usual rules.
    """
    if not isinstance(output, torch.Tensor):
        raise TypeError("output must be one torch.Tensor")
    if output.layout != torch.strided or output.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("output must be a dense float64, float32, or bfloat16 tensor")
    if output.device.type not in ("cpu", "cuda"):
        raise ValueError("v0.1 supports CPU and CUDA devices only")
    if not output.requires_grad or output.numel() == 0:
        raise ValueError("output must be nonempty and require gradients")
    _check_finite(output, "output")
    named = _validate_inputs(inputs, output)
    names, parameters = tuple(named), tuple(named.values())
    _validate_seed(seed_a, output, "seed_a")
    _validate_seed(seed_b, output, "seed_b")
    if delta_seed is not None:
        _validate_seed(delta_seed, output, "delta_seed")
    if (loss_a is None) != (loss_b is None):
        raise ValueError("supply both loss_a and loss_b, or neither")
    if loss_reference_compatible and (loss_a is None or reference is None):
        raise ValueError("loss_reference_compatible requires losses and a reference")
    for name, loss in (("loss_a", loss_a), ("loss_b", loss_b)):
        if loss is not None:
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or loss.device != output.device:
                raise ValueError(f"{name} must be a scalar tensor on output's device")
            if not loss.requires_grad or not torch.is_floating_point(loss):
                raise ValueError(f"{name} must be real floating point and require gradients")
            _check_finite(loss, name)
    if not math.isfinite(check_atol) or not math.isfinite(check_rtol) or min(check_atol, check_rtol) < 0:
        raise ValueError("check tolerances must be finite and nonnegative")

    reference_values = None
    if reference is not None:
        if not isinstance(reference, Mapping) or set(reference) != set(names):
            raise ValueError("reference must map exactly the same input names to tensors")
        if not isinstance(reference_description, str) or not reference_description.strip():
            raise ValueError("reference_description must explain what the reference represents")
        reference_values = tuple(reference[name] for name in names)
        for name, value, parameter in zip(names, reference_values, parameters):
            if not isinstance(value, torch.Tensor) or not torch.is_floating_point(value):
                raise TypeError(f"reference {name!r} must be a real floating-point tensor")
            if value.layout != torch.strided or value.shape != parameter.shape or value.device != parameter.device:
                raise ValueError(f"reference {name!r} must match the input shape and device")
            _check_finite(value, f"reference {name}")
    elif reference_description is not None:
        raise ValueError("reference_description requires a reference")

    # Explicit boundary casting makes the values actually supplied to autograd
    # visible in the report. It cannot recover a previously rounded seed.
    with torch.no_grad():
        source_delta = (seed_a.detach() - seed_b.detach()) if delta_seed is None else delta_seed.detach()
        effective_a = seed_a.detach().to(output.dtype)
        effective_b = seed_b.detach().to(output.dtype)
        effective_delta = source_delta.to(output.dtype)
    _check_finite(source_delta, "constructed delta_seed")
    for name, value in (("effective seed_a", effective_a), ("effective seed_b", effective_b),
                        ("effective delta_seed", effective_delta)):
        _check_finite(value, name)

    def vjp(seed: torch.Tensor, keep: bool = True) -> tuple[torch.Tensor, ...]:
        try:
            result = torch.autograd.grad(output, parameters, grad_outputs=seed, retain_graph=keep)
        except RuntimeError as exc:
            raise RuntimeError(f"VJP failed; check graph lifetime, input connectivity and backend support: {exc}") from exc
        for name, value in zip(names, result):
            _check_finite(value, f"VJP gradient for {name}")
        return tuple(value.detach() for value in result)

    separate_a = vjp(effective_a)
    separate_b = vjp(effective_b)
    separate = _difference(separate_a, separate_b)
    direct = vjp(effective_delta, keep=retain_graph if loss_a is None else True)
    gradients: dict[str, tuple[torch.Tensor, ...]] = {"separate_vjp": separate, "delta_seed_vjp": direct}
    warnings = [
        "The selected boundary and backward purity are caller assumptions; numerical checks cannot prove them.",
    ]
    if reference_values is None:
        warnings.append("No reference supplied: differences between paths are not accuracy or bug verdicts.")
    if delta_seed is None:
        warnings.append("delta_seed was formed from the supplied seeds; information already rounded away cannot be recovered.")
    with torch.no_grad():
        split_effective_delta = effective_a.to(torch.float64) - effective_b.to(torch.float64)
        effective_seed_check = _comparison((effective_delta,), (split_effective_delta,))
    if effective_seed_check["absolute_l2"] != 0.0:
        warnings.append("Direct and separate paths receive different effective seed differences after boundary casting.")

    loss_checks = None
    loss_comparable = False
    if loss_a is not None and loss_b is not None:
        try:
            actual_seed_a = torch.autograd.grad(loss_a, output, retain_graph=True)[0].detach()
            actual_seed_b = torch.autograd.grad(loss_b, output, retain_graph=True)[0].detach()
            full_a = tuple(x.detach() for x in torch.autograd.grad(loss_a, parameters, retain_graph=True))
            full_b = tuple(x.detach() for x in torch.autograd.grad(loss_b, parameters, retain_graph=True))
        except RuntimeError as exc:
            raise RuntimeError(f"Loss gradient failed; both losses must depend on output and requested inputs: {exc}") from exc
        for name, value in (("loss_a seed", actual_seed_a), ("loss_b seed", actual_seed_b)):
            _check_finite(value, name)
        for value in (*full_a, *full_b):
            _check_finite(value, "full loss gradient")
        # Use the losses' own cotangents for the cut check, independently of
        # whether the caller supplied matching seeds.
        through_a = separate_a if torch.equal(actual_seed_a, effective_a) else vjp(actual_seed_a)
        through_b = separate_b if torch.equal(actual_seed_b, effective_b) else vjp(actual_seed_b)
        loss_checks = {
            "seed_a_vs_loss": _close((effective_a,), (actual_seed_a,), check_atol, check_rtol),
            "seed_b_vs_loss": _close((effective_b,), (actual_seed_b,), check_atol, check_rtol),
            "loss_a_full_vs_output_boundary": _close(full_a, through_a, check_atol, check_rtol),
            "loss_b_full_vs_output_boundary": _close(full_b, through_b, check_atol, check_rtol),
        }
        loss_comparable = all(item["passed"] for item in loss_checks.values())
        if not loss_comparable:
            warnings.append("Loss/seed or output-boundary checks differ beyond tolerance: loss_difference may represent a different target or a different numerical path.")
        else:
            warnings.append("Loss/seed and boundary checks passed at the recorded tolerance; this is not proof of a complete shared boundary.")
        if reference_values is not None and not loss_reference_compatible:
            warnings.append("Reference is not applied to loss_difference without an explicit compatibility declaration.")
        full_delta = tuple(x.detach() for x in torch.autograd.grad(loss_a - loss_b, parameters, retain_graph=retain_graph))
        for value in full_delta:
            _check_finite(value, "loss difference gradient")
        gradients["loss_difference"] = full_delta

    methods: dict[str, Any] = {}
    for method, values in gradients.items():
        # A detected bypass or mismatched loss seed makes the caller's VJP
        # reference inapplicable to the full loss path. Do not label it error.
        method_ref = reference_values if method != "loss_difference" or (loss_comparable and loss_reference_compatible) else None
        per_input = {}
        for index, name in enumerate(names):
            single_ref = (method_ref[index],) if method_ref is not None else None
            per_input[name] = _result_stats((values[index],), single_ref)
        methods[method] = {
            "aggregate": _result_stats(values, method_ref),
            "per_input": per_input,
            "reference_applied": method_ref is not None,
        }
    comparisons = {
        "separate_vs_delta_seed": _comparison(gradients["separate_vjp"], gradients["delta_seed_vjp"]),
    }
    if "loss_difference" in gradients:
        comparisons["loss_difference_vs_delta_seed"] = _comparison(gradients["loss_difference"], gradients["delta_seed_vjp"])
    device_name = torch.cuda.get_device_name(output.device) if output.device.type == "cuda" else platform.machine()
    report = {
        "schema_version": "0.1",
        "contract": "First-order VJPs at one supplied output; full loss gradients may include other paths.",
        "environment": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda,
            "device": str(output.device),
            "device_name": device_name,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cuda_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        },
        "output": {"shape": list(output.shape), "dtype": _dtype(output)},
        "inputs": {name: {"shape": list(value.shape), "dtype": _dtype(value)} for name, value in named.items()},
        "seeds": {
            "seed_a_input_dtype": _dtype(seed_a),
            "seed_b_input_dtype": _dtype(seed_b),
            "delta_source": "provided" if delta_seed is not None else "subtracted_from_supplied_seeds",
            "delta_constructed_dtype": _dtype(source_delta),
            "vjp_boundary_dtype": _dtype(output),
            "effective_a_l2": _norm((effective_a,)),
            "effective_b_l2": _norm((effective_b,)),
            "effective_direct_delta_l2": _norm((effective_delta,)),
            "effective_separate_delta_l2": _norm((split_effective_delta,)),
            "direct_delta_vs_separate_delta": effective_seed_check,
        },
        "reference": None if reference_values is None else {
            "description": reference_description,
            "gradient_l2": _norm(reference_values),
            "dtypes": {name: _dtype(value) for name, value in zip(names, reference_values)},
        },
        "loss_checks": None if loss_checks is None else {
            "atol": check_atol,
            "rtol": check_rtol,
            "status": "passed_not_a_proof" if loss_comparable else "inconsistent",
            "reference_compatibility_asserted": loss_reference_compatible,
            "checks": loss_checks,
        },
        "methods": methods,
        "comparisons": comparisons,
        "warnings": warnings,
    }
    named_gradients = {method: dict(zip(names, values)) for method, values in gradients.items()}
    return AuditResult(report=report, gradients=named_gradients)
