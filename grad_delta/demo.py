"""Small fixed-state experiment with an independently written analytic VJP."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F

from .audit import audit


def run_demo(device: str, dtype_name: str, scales: list[float], random_seed: int) -> dict:
    dtype = {"float64": torch.float64, "float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    selected = torch.device(device)
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("the demo supports cpu or cuda devices")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in this PyTorch environment")
    if selected.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA device does not report BF16 support")
    if not scales or any(not math.isfinite(x) or x <= 0 for x in scales):
        raise ValueError("scales must be finite positive values")

    generator = torch.Generator(device="cpu").manual_seed(random_seed)
    # Freeze the same BF16-representable operands for all three demo dtypes.
    # The fixed mask is part of the declared mathematical reference.
    x = torch.randn(16, 32, generator=generator, dtype=torch.float64).to(torch.bfloat16).to(selected)
    w1 = (torch.randn(32, 32, generator=generator, dtype=torch.float64) / math.sqrt(32)).to(torch.bfloat16).to(selected)
    w2 = (torch.randn(24, 32, generator=generator, dtype=torch.float64) / math.sqrt(32)).to(torch.bfloat16).to(selected)
    common = torch.randn(16, 24, generator=generator, dtype=torch.float64).to(selected)
    perturbation = torch.randn(16, 24, generator=generator, dtype=torch.float64).to(selected)
    mask = F.linear(x.double(), w1.double()) > 0
    rows = []
    for scale in scales:
        target = w1.to(dtype).detach().requires_grad_(True)
        output = F.linear(F.linear(x.to(dtype), target) * mask.to(dtype), w2.to(dtype))
        seed_a = common + scale * perturbation
        seed_b = common
        exact_delta = scale * perturbation
        # This is deliberately the loss construction from individually cast
        # seed coefficients. It is a baseline, not an independent reference.
        loss_a = (output * seed_a.to(dtype)).sum()
        loss_b = (output * seed_b.to(dtype)).sum()
        # d W1 = ((delta @ W2) * fixed_mask).T @ X in real arithmetic,
        # evaluated in float64 using the same saved, quantized operands.
        reference = ((exact_delta @ w2.double()) * mask.double()).T @ x.double()
        result = audit(
            output, {"weight_1": target}, seed_a, seed_b,
            delta_seed=exact_delta,
            loss_a=loss_a,
            loss_b=loss_b,
            reference={"weight_1": reference},
            reference_description=(
                "Analytic float64 VJP of a two-linear-layer network at the fixed mask; "
                "input and second-layer weights are the saved BF16-representable operands. "
                "The target is the independently formed float64 alpha * perturbation."
            ),
            loss_reference_compatible=True,
        )
        # Since this demo has an analytic fixed-state VJP, it can also show
        # what seed casting alone would have changed, before the actual
        # low-precision backward. These error vectors can cancel each other;
        # their norms must not be summed as independent contributions.
        def analytic(seed):
            return ((seed.double() @ w2.double()) * mask.double()).T @ x.double()

        separate_boundary_seed = seed_a.to(dtype).double() - seed_b.to(dtype).double()
        direct_boundary_seed = exact_delta.to(dtype).double()
        separate_cast_reference = analytic(separate_boundary_seed)
        direct_cast_reference = analytic(direct_boundary_seed)
        reference_norm = float(torch.linalg.vector_norm(reference).item())

        def decomposition(method, cast_reference):
            measured = result.gradients[method]["weight_1"].double()
            seed_error = float(torch.linalg.vector_norm(cast_reference - reference).item())
            backward_error = float(torch.linalg.vector_norm(measured - cast_reference).item())
            return {
                "seed_cast_only_absolute_l2": seed_error,
                "backward_and_output_rounding_absolute_l2": backward_error,
                "total_absolute_l2": float(torch.linalg.vector_norm(measured - reference).item()),
                "seed_cast_only_relative_l2": seed_error / reference_norm if reference_norm else None,
                "backward_and_output_rounding_relative_l2": backward_error / reference_norm if reference_norm else None,
            }

        rows.append({
            "scale": scale,
            "audit": result.report,
            "demo_only_error_decomposition": {
                "description": (
                    "Exact fixed-state analytic VJP of the actual cast boundary seeds "
                    "separates seed-cast error from subsequent backward/output error. "
                    "These are vector differences; their norms are not additive."
                ),
                "separate_vjp": decomposition("separate_vjp", separate_cast_reference),
                "delta_seed_vjp": decomposition("delta_seed_vjp", direct_cast_reference),
            },
        })
    return {
        "schema_version": "0.1",
        "experiment": "synthetic_fixed_mask_weak_gradient",
        "synthetic": True,
        "random_seed": random_seed,
        "device": str(selected),
        "dtype": dtype_name,
        "shape": {"batch": 16, "input": 32, "hidden": 32, "output": 24},
        "definition": (
            "v_a = common + alpha * perturbation; v_b = common. "
            "The reference target is J^T(alpha * perturbation). Loss coefficients "
            "are cast individually to the output dtype. This is a controlled example, "
            "not a real training workload or a guarantee for other graphs."
        ),
        "rows": rows,
    }


def _format_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4e}"


def render_summary(result: dict) -> str:
    lines = [
        "Controlled fixed-state experiment (not a real training workload)",
        f"device={result['device']}  dtype={result['dtype']}  seed={result['random_seed']}",
        "Errors are relative L2 against the described analytic FP64 reference.",
        "alpha       reference L2    separate VJP    loss difference  delta seed VJP",
    ]
    for row in result["rows"]:
        report = row["audit"]
        methods = report["methods"]
        lines.append(
            f"{row['scale']:<11.1e} {_format_number(report['reference']['gradient_l2']):<15} "
            f"{_format_number(methods['separate_vjp']['aggregate']['relative_error_l2']):<15} "
            f"{_format_number(methods['loss_difference']['aggregate']['relative_error_l2']):<16} "
            f"{_format_number(methods['delta_seed_vjp']['aggregate']['relative_error_l2'])}"
        )
    lines.append("'n/a' means the quantity is undefined or the loss boundary check did not pass.")
    return "\n".join(lines)


def write_svg(result: dict, path: Path) -> None:
    """Write a dependency-free log/log SVG plot of the measured relative errors."""
    series = [
        ("separate_vjp", "Separate VJPs", "#c3513a", ""),
        ("loss_difference", "Loss difference", "#6155b5", "8,5"),
        ("delta_seed_vjp", "Direct delta seed", "#087d6b", "3,4"),
    ]
    xs = [math.log10(row["scale"]) for row in result["rows"]]
    observed = []
    for row in result["rows"]:
        for key, _, _, _ in series:
            value = row["audit"]["methods"][key]["aggregate"]["relative_error_l2"]
            if value is not None and value > 0 and math.isfinite(value):
                observed.append(math.log10(value))
    width, height = 1080, 610
    left, top, right, bottom = 112, 174, 1028, 488
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    y_min, y_max = (math.floor(min(observed)), math.ceil(max(observed))) if observed else (-16, 1)
    if y_min == y_max:
        y_min -= 1
        y_max += 1
    y_step = max(1, math.ceil((y_max - y_min) / 6))
    y_min = math.floor(y_min / y_step) * y_step
    y_max = math.ceil(y_max / y_step) * y_step

    def x_pos(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    def y_pos(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}svg", width=str(width), height=str(height), viewBox=f"0 0 {width} {height}", role="img")

    def element(tag: str, attrs: dict, text: str | None = None) -> None:
        item = ET.SubElement(root, f"{{{ns}}}{tag}", {k: str(v) for k, v in attrs.items()})
        if text is not None:
            item.text = text

    font = "system-ui, -apple-system, Segoe UI, Arial, sans-serif"
    device_name = result["rows"][0]["audit"]["environment"]["device_name"]
    element("title", {}, "Weak-gradient error in a fixed-state synthetic experiment")
    element("desc", {}, "A logarithmic comparison of relative L2 errors for three gradient paths against an analytic FP64 reference.")
    element("rect", {"width": width, "height": height, "rx": 16, "fill": "#ffffff", "stroke": "#dbe3ed"})
    element("text", {"x": 48, "y": 47, "font-size": 23, "font-family": font,
                     "font-weight": 650, "fill": "#142338"}, "A weak signal, three backward paths")
    element("text", {"x": 48, "y": 75, "font-size": 14, "font-family": font, "fill": "#52657a"},
            f"Synthetic fixed-state experiment  ·  {device_name} / {result['dtype']}  ·  FP64 analytic reference")
    element("line", {"x1": 48, "x2": width - 48, "y1": 145, "y2": 145, "stroke": "#e4eaf1"})
    for y_log in range(y_min, y_max + 1, y_step):
        y = y_pos(y_log)
        element("line", {"x1": left, "x2": right, "y1": y, "y2": y, "stroke": "#e6ebf1"})
        element("text", {"x": left - 14, "y": y + 5, "text-anchor": "end", "font-size": 13,
                         "font-family": font, "fill": "#52657a"}, f"1e{y_log:+d}")
    for scale in sorted(set(row["scale"] for row in result["rows"])):
        x = x_pos(math.log10(scale))
        element("line", {"x1": x, "x2": x, "y1": top, "y2": bottom, "stroke": "#f0f3f7"})
        element("text", {"x": x, "y": bottom + 22, "text-anchor": "middle", "font-size": 13,
                         "font-family": font, "fill": "#52657a"}, f"{scale:.0e}")
    element("line", {"x1": left, "x2": right, "y1": bottom, "y2": bottom, "stroke": "#758496"})
    element("line", {"x1": left, "x2": left, "y1": top, "y2": bottom, "stroke": "#758496"})
    for index, (key, label, color, dash) in enumerate(series):
        segments = [[]]
        for row in sorted(result["rows"], key=lambda r: r["scale"]):
            value = row["audit"]["methods"][key]["aggregate"]["relative_error_l2"]
            if value is not None and value > 0 and math.isfinite(value):
                segments[-1].append((x_pos(math.log10(row["scale"])), y_pos(math.log10(value))))
            elif segments[-1]:
                segments.append([])
        for points in segments:
            if not points:
                continue
            attrs = {"points": " ".join(f"{x:.2f},{y:.2f}" for x, y in points), "fill": "none", "stroke": color, "stroke-width": 3}
            if dash:
                attrs["stroke-dasharray"] = dash
            element("polyline", attrs)
            for x, y in points:
                element("circle", {"cx": f"{x:.2f}", "cy": f"{y:.2f}", "r": 4.5, "fill": color})
        legend_x = 52 + 300 * index
        legend_y = 115
        attrs = {"x1": legend_x, "x2": legend_x + 34, "y1": legend_y, "y2": legend_y, "stroke": color, "stroke-width": 3}
        if dash:
            attrs["stroke-dasharray"] = dash
        element("line", attrs)
        element("text", {"x": legend_x + 44, "y": legend_y + 5, "font-size": 14,
                         "font-family": font, "fill": "#26384b"}, label)
    element("text", {"x": (left + right) / 2, "y": 547, "text-anchor": "middle", "font-size": 14,
                     "font-family": font, "fill": "#354a60"}, "alpha / difference-seed scale  (log scale)")
    element("text", {"x": 29, "y": (top + bottom) / 2, "text-anchor": "middle", "font-size": 14,
                     "font-family": font, "fill": "#354a60", "transform": f"rotate(-90 29 {(top + bottom) / 2})"},
            "relative L2 error  (log scale)")
    element("text", {"x": 48, "y": 585, "font-size": 12, "font-family": font, "fill": "#687b8d"},
            "Zero or undefined values are omitted on log axes. See the JSON for all measurements.")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
