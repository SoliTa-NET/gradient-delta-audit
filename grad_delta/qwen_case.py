"""One frozen Qwen Full-SC vs Top-k numerical diagnostic case.

This is a research example, not a verl adapter or a claim about RL rewards.
The sampled token IDs are historical; the behavior distribution is rebuilt.
"""

from __future__ import annotations

import gc
import hashlib
from importlib import resources
from importlib import metadata
import json
from pathlib import Path
import platform
import time
from typing import Any

import torch
import torch.nn.functional as F

from .audit import audit


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _norm(value: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(value.detach().double()).item())


def _distance(value: torch.Tensor, reference: torch.Tensor) -> dict[str, float | None]:
    first = value.detach().double()
    second = reference.detach().double()
    absolute = _norm(first - second)
    denominator = _norm(second)
    return {"absolute_l2": absolute, "denominator_l2": denominator,
            "relative_l2": absolute / denominator if denominator else None}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _start_measurement(device: torch.device) -> float:
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _finish_measurement(started: float, device: torch.device) -> dict[str, float | None]:
    _synchronize(device)
    return {
        "seconds": time.perf_counter() - started,
        "peak_cuda_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        ),
        "peak_cuda_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None
        ),
    }


def load_fixture() -> dict[str, Any]:
    fixture = json.loads(resources.files("grad_delta").joinpath("fixtures/qwen_sc_case.json").read_text(encoding="utf-8"))
    identity = hashlib.sha256(repr((fixture["prompt_ids"], fixture["response_ids"])).encode()).hexdigest()
    if identity != fixture["prompt_response_sha256"]:
        raise ValueError("fixture token hash does not match its recorded historical input")
    return fixture


def validate_checkpoint(model_dir: Path, fixture: dict[str, Any]) -> dict[str, str]:
    if not model_dir.is_dir():
        raise ValueError(f"model directory does not exist: {model_dir}")
    actual = {}
    for file_name, expected_key in (("model.safetensors", "model_safetensors_sha256"),
                                    ("config.json", "config_sha256")):
        path = model_dir / file_name
        if not path.is_file():
            raise ValueError(f"pinned Qwen checkpoint is missing {path}")
        actual[file_name] = _sha256(path)
        if actual[file_name] != fixture[expected_key]:
            raise ValueError(f"{file_name} SHA-256 differs from the pinned fixture checkpoint")
    return actual


def _load_model(model_dir: Path, dtype: torch.dtype, device: torch.device, *, with_target: bool):
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("the Qwen example needs the optional transformers and safetensors dependencies") from exc
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=dtype, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=False,
    ).eval()
    model.requires_grad_(False)
    model.config.use_cache = False
    if with_target:
        model.model.layers[12].self_attn.q_proj.weight.requires_grad_(True)
    return model.to(device)


def make_top_coefficients(
    q: torch.Tensor, actor_logp: torch.Tensor, k: int, *, tail_floor: float = 1e-6
) -> dict[str, torch.Tensor | int]:
    """Freeze Top-k coefficients at the BF16 actor boundary.

    q is the stored FP32 distribution, actor_logp is the actor's stored FP32
    log-softmax; promotion cannot restore information lost before this call.
    """
    if q.shape != actor_logp.shape or q.ndim != 2 or not 0 < k < q.shape[-1]:
        raise ValueError("q/logp must have the same 2-D shape and k must be within the vocabulary")
    q64 = q.detach().double()
    p64 = actor_logp.detach().double().exp()
    idx = q64.topk(k, dim=-1).indices
    qh, ph = q64.gather(-1, idx), p64.gather(-1, idx)
    q_tail_raw, p_tail_raw = 1.0 - qh.sum(-1), 1.0 - ph.sum(-1)
    rho = q_tail_raw.clamp_min(tail_floor) / p_tail_raw.clamp_min(tail_floor)
    return {
        "indices": idx,
        "coefficients": qh - rho[:, None] * ph,
        "q_tail_floored": int((q_tail_raw < tail_floor).sum().item()),
        "p_tail_floored": int((p_tail_raw < tail_floor).sum().item()),
    }


def sc_losses_and_delta(
    logits: torch.Tensor, q: torch.Tensor, top: dict[str, torch.Tensor | int], coefficient: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full and Top-k losses plus independently formed Full-minus-Top seed.

    q and the sparse Top-k coefficients are fixed. The ordinary loss paths
    use FP32 coefficients and log-softmax; the direct seed forms their ideal
    difference using FP64 intermediates from the saved finite inputs.
    """
    logp = logits.float().log_softmax(-1)
    indices = top["indices"]
    c64 = top["coefficients"]
    assert isinstance(indices, torch.Tensor) and isinstance(c64, torch.Tensor)
    full_loss = -coefficient * (q.float() * logp).sum()
    top_loss = -coefficient * (c64.float() * logp.gather(-1, indices)).sum()
    return full_loss, top_loss, sc_ideal_seeds(q, logp, top, coefficient)["delta"]


def sc_ideal_seeds(
    q: torch.Tensor, actor_logp: torch.Tensor, top: dict[str, torch.Tensor | int], coefficient: float
) -> dict[str, torch.Tensor]:
    """Cotangents formed from finite saved inputs using FP64 intermediates."""
    indices, c64 = top["indices"], top["coefficients"]
    assert isinstance(indices, torch.Tensor) and isinstance(c64, torch.Tensor)
    q64, p64 = q.detach().double(), actor_logp.detach().double().exp()
    full = coefficient * (q64.sum(-1)[:, None] * p64 - q64)
    top_seed = coefficient * c64.sum(-1)[:, None] * p64
    top_seed.scatter_add_(-1, indices, -coefficient * c64)
    delta = (q64.sum(-1) - c64.sum(-1))[:, None] * p64 - q64
    delta.scatter_add_(-1, indices, c64)
    return {"full": full, "top": top_seed, "delta": coefficient * delta}


def local_linear_reference(delta_output: torch.Tensor, linear_input: torch.Tensor) -> torch.Tensor:
    """FP64 VJP for a linear weight, conditional on its supplied output seed."""
    if delta_output.shape[:-1] != linear_input.shape[:-1]:
        raise ValueError("linear output seed and input must share batch/sequence dimensions")
    left = delta_output.detach().double().reshape(-1, delta_output.shape[-1])
    right = linear_input.detach().double().reshape(-1, linear_input.shape[-1])
    return left.T @ right


def _q_from_fp32(model_dir: Path, fixture: dict[str, Any], device: torch.device):
    start_load = time.perf_counter()
    model = _load_model(model_dir, torch.float32, device, with_target=False)
    _synchronize(device)
    load_seconds = time.perf_counter() - start_load
    started = _start_measurement(device)
    ids = torch.tensor([fixture["prompt_ids"] + fixture["response_ids"]], device=device, dtype=torch.long)
    start = len(fixture["prompt_ids"]) - 1
    stop = start + len(fixture["response_ids"])
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0, start:stop].float()
        valid = fixture["valid_vocabulary_size"]
        if valid > logits.shape[-1]:
            raise ValueError("fixture vocabulary exceeds model output vocabulary")
        q_valid = logits[:, :valid].softmax(-1)
        q = F.pad(q_valid, (0, logits.shape[-1] - valid))
        saved_q, saved_logits = q.cpu(), logits.cpu()
    cost = _finish_measurement(started, device)
    cost["model_load_seconds"] = load_seconds
    del logits, q, q_valid, ids, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return saved_q, saved_logits, cost


def _run_actor(
    model_dir: Path, fixture: dict[str, Any], device: torch.device, dtype: torch.dtype,
    q_cpu: torch.Tensor, q_logits_cpu: torch.Tensor,
    frozen_top: dict[int, dict[str, torch.Tensor | int]] | None,
    fixed_seeds: dict[int, dict[str, torch.Tensor]] | None = None,
):
    start_load = time.perf_counter()
    model = _load_model(model_dir, dtype, device, with_target=True)
    _synchronize(device)
    load_seconds = time.perf_counter() - start_load
    target = model.model.layers[12].self_attn.q_proj
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def hook(_module, args, output):
        captured.append((args[0].detach(), output))

    handle = target.register_forward_hook(hook)
    started = _start_measurement(device)
    ids = torch.tensor([fixture["prompt_ids"] + fixture["response_ids"]], device=device, dtype=torch.long)
    start = len(fixture["prompt_ids"]) - 1
    stop = start + len(fixture["response_ids"])
    output = model(input_ids=ids, use_cache=False)
    handle.remove()
    if len(captured) != 1:
        raise RuntimeError("expected exactly one layer-12 q_proj call")
    linear_input, linear_output = captured[0]
    logits = output.logits[0, start:stop]
    q = q_cpu.to(device)
    logits_delta = _distance(logits.float().cpu(), q_logits_cpu)
    actor_logp = logits.detach().float().log_softmax(-1)
    if frozen_top is None:
        frozen_top = {k: make_top_coefficients(q, actor_logp, k) for k in (32, 128)}
        frozen_top = {k: {name: value.cpu() if isinstance(value, torch.Tensor) else value
                          for name, value in item.items()} for k, item in frozen_top.items()}
    coefficient = fixture["historical_group_advantage"] / len(fixture["response_ids"])
    results: dict[str, Any] = {}
    gradients: dict[int, dict[str, torch.Tensor]] = {}
    retained_seeds: dict[int, dict[str, torch.Tensor]] = {}
    fixed_gradients: dict[int, dict[str, torch.Tensor]] = {}
    recomputed_gradients: dict[int, dict[str, torch.Tensor]] = {}
    fixed_seconds = 0.0
    recomputed_seconds = 0.0
    for k in (32, 128):
        top = {name: value.to(device) if isinstance(value, torch.Tensor) else value
               for name, value in frozen_top[k].items()}
        loss_full, loss_top, delta = sc_losses_and_delta(logits, q, top, coefficient)
        ideal_seeds = sc_ideal_seeds(q, actor_logp, top, coefficient)
        retained_seeds[k] = {key: value.cpu() for key, value in ideal_seeds.items()}
        seed_full = torch.autograd.grad(loss_full, logits, retain_graph=True)[0].detach()
        seed_top = torch.autograd.grad(loss_top, logits, retain_graph=True)[0].detach()
        # These are downstream VJPs through the actual model, not FP64 truth.
        seed_q_full = torch.autograd.grad(logits, linear_output, grad_outputs=seed_full,
                                         retain_graph=True)[0].detach()
        seed_q_top = torch.autograd.grad(logits, linear_output, grad_outputs=seed_top,
                                        retain_graph=True)[0].detach()
        seed_q_delta = torch.autograd.grad(logits, linear_output, grad_outputs=delta.to(logits.dtype),
                                          retain_graph=True)[0].detach()
        local_ref = local_linear_reference(seed_q_delta, linear_input)
        name = "model.layers.12.self_attn.q_proj.weight"
        global_result = audit(logits, {name: target.weight}, seed_full, seed_top,
                              delta_seed=delta, loss_a=loss_full, loss_b=loss_top, retain_graph=True)
        local_result = audit(
            linear_output, {name: target.weight}, seed_q_full, seed_q_top,
            delta_seed=seed_q_delta, reference={name: local_ref},
            reference_description=(
                "Analytic FP64 linear-weight VJP using the saved layer-12 q_proj input and the "
                "actual direct-delta q_proj output cotangent after the model's low-precision "
                "downstream backward. Conditional on that cotangent; not a reference for the "
                "full logits-to-parameter Jacobian or the original actor state."
            ), retain_graph=True,
        )
        gradients[k] = {method: values[name].cpu().double() for method, values in global_result.gradients.items()}
        results[str(k)] = {
            "global_audit": global_result.report,
            "conditional_local_audit": local_result.report,
            "direct_global_vs_local": _distance(global_result.gradients["delta_seed_vjp"][name],
                                                  local_result.gradients["delta_seed_vjp"][name]),
            "conditional_local_reference_l2": _norm(local_ref),
            "tail_floor_counts": {"q": top["q_tail_floored"], "p": top["p_tail_floored"]},
            "loss_seed_vs_ideal_cast": {
                "full": _distance(seed_full, ideal_seeds["full"].to(logits.dtype)),
                "top": _distance(seed_top, ideal_seeds["top"].to(logits.dtype)),
            },
        }
        if fixed_seeds is not None:
            _synchronize(device)
            fixed_start = time.perf_counter()
            frozen = {key: value.to(device) for key, value in fixed_seeds[k].items()}
            # Linearized losses fix the BF16-state output cotangents. They
            # isolate the changed model Jacobian from a changed log-softmax seed.
            loss_fixed_full = (logits.float() * frozen["full"].float()).sum()
            loss_fixed_top = (logits.float() * frozen["top"].float()).sum()
            fixed_result = audit(logits, {name: target.weight}, frozen["full"], frozen["top"],
                                 delta_seed=frozen["delta"], loss_a=loss_fixed_full,
                                 loss_b=loss_fixed_top, retain_graph=True)
            results[str(k)]["fp32_frozen_bf16_seed_audit"] = fixed_result.report
            fixed_gradients[k] = {method: values[name].cpu().double()
                                  for method, values in fixed_result.gradients.items()}
            del frozen, loss_fixed_full, loss_fixed_top, fixed_result
            _synchronize(device)
            fixed_seconds += time.perf_counter() - fixed_start
            # Also run the ordinary FP32 SC comparison, re-forming its Top-k
            # coefficients from that FP32 forward. This is a different
            # comparison object from the BF16-state fixed-seed experiment.
            _synchronize(device)
            recomputed_start = time.perf_counter()
            fresh_top = make_top_coefficients(q, actor_logp, k)
            if not torch.equal(fresh_top["indices"], top["indices"]):
                raise RuntimeError("fixed q unexpectedly changed the Top-k head")
            fresh_loss_full, fresh_loss_top, fresh_delta = sc_losses_and_delta(logits, q, fresh_top, coefficient)
            fresh_seed_full = torch.autograd.grad(fresh_loss_full, logits, retain_graph=True)[0].detach()
            fresh_seed_top = torch.autograd.grad(fresh_loss_top, logits, retain_graph=True)[0].detach()
            fresh_result = audit(logits, {name: target.weight}, fresh_seed_full, fresh_seed_top,
                                 delta_seed=fresh_delta, loss_a=fresh_loss_full,
                                 loss_b=fresh_loss_top, retain_graph=True)
            results[str(k)]["fp32_recomputed_sc_audit"] = fresh_result.report
            results[str(k)]["fp32_recomputed_coefficients_vs_bf16"] = _distance(
                fresh_top["coefficients"], top["coefficients"])
            recomputed_gradients[k] = {method: values[name].cpu().double()
                                       for method, values in fresh_result.gradients.items()}
            del fresh_top, fresh_loss_full, fresh_loss_top, fresh_delta, fresh_seed_full, fresh_seed_top, fresh_result
            _synchronize(device)
            recomputed_seconds += time.perf_counter() - recomputed_start
        del loss_full, loss_top, delta, ideal_seeds, seed_full, seed_top, seed_q_full, seed_q_top, seed_q_delta, local_ref
        del global_result, local_result, top
    cost = _finish_measurement(started, device)
    cost["model_load_seconds"] = load_seconds
    cost["fixed_seed_analysis_seconds"] = fixed_seconds
    cost["fp32_recomputed_sc_analysis_seconds"] = recomputed_seconds
    cost["sc_and_local_analysis_seconds"] = cost["seconds"] - fixed_seconds - recomputed_seconds
    answer = {"dtype": str(dtype).removeprefix("torch."), "cost": cost,
              "actor_logits_vs_fp32_q_forward": logits_delta,
              "actor_logits_sha256_float32": _tensor_sha256(logits.float()), "k": results}
    del logits, output, linear_input, linear_output, actor_logp, q, ids, target, captured, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return answer, frozen_top, gradients, retained_seeds, fixed_gradients, recomputed_gradients


def _decisions(gradients: dict[int, dict[str, torch.Tensor]]) -> dict[str, Any]:
    results = {}
    for method in ("separate_vjp", "loss_difference", "delta_seed_vjp"):
        n32, n128 = _norm(gradients[32][method]), _norm(gradients[128][method])
        gap = n32 - n128
        results[method] = {"top32_l2": n32, "top128_l2": n128, "gap_32_minus_128": gap,
                           "smaller_gradient_difference": 128 if gap > 0 else 32 if gap < 0 else None}
    return results


def run_qwen_case(model_dir: Path, device_name: str = "cuda") -> dict[str, Any]:
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("the example supports CPU or CUDA only")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("the CUDA device does not report BF16 support")
    fixture = load_fixture()
    checkpoint_hashes = validate_checkpoint(model_dir, fixture)
    q, q_logits, q_cost = _q_from_fp32(model_dir, fixture, device)
    bf16, top, bf16_g, frozen_seeds, _, _ = _run_actor(model_dir, fixture, device, torch.bfloat16, q, q_logits, None)
    fp32, _, fp32_g, _, fixed_g, recomputed_g = _run_actor(model_dir, fixture, device, torch.float32, q, q_logits, top, frozen_seeds)
    cross_precision = {str(k): {method: _distance(bf16_g[k][method], fp32_g[k][method])
                               for method in ("separate_vjp", "loss_difference", "delta_seed_vjp")}
                       for k in (32, 128)}
    cross_frozen = {str(k): {method: _distance(bf16_g[k][method], fixed_g[k][method])
                            for method in ("separate_vjp", "loss_difference", "delta_seed_vjp")}
                    for k in (32, 128)}
    return {
        "schema_version": "0.1",
        "experiment": "qwen25_fixed_response_full_sc_topk",
        "case": fixture,
        "checkpoint": {"model_id": fixture["model_id"], "revision": fixture["model_revision"],
                       "file_sha256": checkpoint_hashes},
        "environment": {
            "python": platform.python_version(), "pytorch": str(torch.__version__),
            "transformers": metadata.version("transformers"), "safetensors": metadata.version("safetensors"),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "cuda_runtime": torch.version.cuda, "attention": "transformers sdpa",
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        },
        "definition": {
            "behavior_q": "FP32 teacher-forced softmax on this reconstructed token sequence; valid tokenizer vocabulary only, then zero-pad to model vocabulary. It is not the saved historical sampler q.",
            "objective": "Frozen q and Top-k coefficients, two response-token log-softmax losses, weighted by historical single-sample advantage divided by two. This is not the original 16-response batch.",
            "top_coefficients": "q_head - (max(1-q_head_sum,1e-6)/max(1-p_head_sum,1e-6))*p_head. The main BF16 and FP32 fixed-coefficient comparisons share coefficients computed from BF16 actor logp; the separate fp32_recomputed_sc comparison computes its own FP32 coefficients.",
            "fp32_fixed_coefficients": "The same checkpoint, tokens, q and frozen BF16-state Top-k coefficients are evaluated in FP32. Its log-softmax cotangents and Jacobian can differ from BF16; it is a comparison, not same-state ground truth.",
            "fp32_recomputed_sc": "The FP32 model and its Top-k coefficients are recomputed while q stays fixed. Because q was constructed from this same FP32 model, its Full-SC/Top-k signal can be near zero and path rankings can be unstable; this is not the BF16 fixed-state target.",
            "fp32_fixed_seed_baseline": "Evaluates the BF16-state analytical FP64 output cotangent source through the recomputed FP32 model Jacobian using linear surrogate losses. The BF16 and FP32 VJP boundaries cast that source to different dtypes, and their Jacobian and backward arithmetic can differ. BF16 loss seeds are compared with the cast ideal seeds in the report.",
            "conditional_reference": "FP64 analytic VJP only for layer-12 q_proj's linear weight, conditional on its already-computed direct-delta output cotangent. It does not validate upstream backward or the full actor.",
            "decision": "For this one sample and parameter block, compare norms of Full-minus-Top32 and Full-minus-Top128. The smaller label describes raw norms, not statistical or numerical stability; especially near zero, check path agreement before interpreting a ranking. Closer to Full-SC in that block does not imply closer to an on-policy gradient or a better trained model.",
        },
        "q_setup": {"sha256_float32": _tensor_sha256(q), "shape": list(q.shape), "cost": q_cost},
        "runs": {"bf16": bf16, "fp32": fp32},
        "decisions": {"bf16": _decisions(bf16_g), "fp32_fixed_coefficients": _decisions(fp32_g),
                      "fp32_fixed_bf16_seeds": _decisions(fixed_g),
                      "fp32_recomputed_sc": _decisions(recomputed_g)},
        "bf16_vs_fp32": cross_precision,
        "bf16_vs_fp32_fixed_bf16_seeds": cross_frozen,
        "warnings": [
            "One fixed response from a previously selected historical cohort and one parameter block; no prevalence or training-quality claim.",
            "Original vLLM/verl state and sampler distribution are unavailable; this is an unwrapped HF replay with a newly constructed q.",
            "Conditional FP64 linear references do not establish the true full-network gradient.",
            "FP32 forward reconstruction can change the Jacobian and is not a same-state oracle.",
            "Finite-sample or bootstrap uncertainty is not estimated by this one-response case.",
        ],
    }


def render_qwen_summary(result: dict[str, Any]) -> str:
    lines = ["Qwen2.5 fixed-response Full-SC vs Top-k diagnostic",
             "One reconstructed response; newly built FP32 q; not original verl/vLLM state.",
             "mode                      method             Top32 L2       Top128 L2      smaller"]
    for dtype, decisions in result["decisions"].items():
        for method, item in decisions.items():
            lines.append(f"{dtype:<25} {method:<18} {item['top32_l2']:<14.6g} "
                         f"{item['top128_l2']:<14.6g} {item['smaller_gradient_difference']}")
    for dtype, run in result["runs"].items():
        cost = run["cost"]
        peak = "n/a" if cost["peak_cuda_allocated_mib"] is None else f"{cost['peak_cuda_allocated_mib']:.1f} MiB"
        lines.append(f"{dtype}: SC/local analysis {cost['sc_and_local_analysis_seconds']:.2f}s, "
                     f"fixed-seed extra {cost['fixed_seed_analysis_seconds']:.2f}s, "
                     f"recomputed-SC extra {cost['fp32_recomputed_sc_analysis_seconds']:.2f}s, peak CUDA allocated {peak}")
    lines.append("FP32 is a recomputation baseline; the FP64 reference covers only the final q_proj linear VJP.")
    return "\n".join(lines)
