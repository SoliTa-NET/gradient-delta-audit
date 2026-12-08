"""Command-line entry point for the controlled diagnostic example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from .demo import render_summary, run_demo, write_svg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grad-delta-audit")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run the fixed-state synthetic experiment")
    demo.add_argument("--device", default="cpu", help="cpu, cuda, or a CUDA device such as cuda:0")
    demo.add_argument("--dtype", choices=("float64", "float32", "bfloat16"), default="float64")
    demo.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.1, 0.01, 0.001, 0.0001])
    demo.add_argument("--seed", type=int, default=20261201)
    demo.add_argument("--json", type=Path, help="save the full machine-readable report")
    demo.add_argument("--svg", type=Path, help="save a log/log error curve")
    demo.add_argument("--overwrite", action="store_true", help="replace existing output files")
    qwen = commands.add_parser("qwen", help="audit a fixed Qwen2.5 Full-SC vs Top-k case")
    qwen.add_argument("--model", type=Path, required=True, help="local pinned Qwen2.5-0.5B-Instruct checkpoint directory")
    qwen.add_argument("--device", default="cuda", help="cpu, cuda, or a CUDA device such as cuda:0")
    qwen.add_argument("--json", type=Path, help="save the full machine-readable report")
    qwen.add_argument("--overwrite", action="store_true", help="replace an existing report")
    args = parser.parse_args(argv)
    paths = [p for p in (args.json, getattr(args, "svg", None)) if p is not None]
    if len({str(p.resolve()) for p in paths}) != len(paths):
        parser.error("--json and --svg must name different files")
    for path in paths:
        if path.exists() and not args.overwrite:
            parser.error(f"{path} already exists; use --overwrite to replace it")
    try:
        # A CLI process owns its precision setting. The API never changes it.
        torch.set_float32_matmul_precision("highest")
        if args.command == "qwen":
            from .qwen_case import render_qwen_summary, run_qwen_case

            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            result = run_qwen_case(args.model, args.device)
        else:
            result = run_demo(args.device, args.dtype, args.scales, args.seed)
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        if args.json:
            args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if getattr(args, "svg", None):
            write_svg(result, args.svg)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render_qwen_summary(result) if args.command == "qwen" else render_summary(result))
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
