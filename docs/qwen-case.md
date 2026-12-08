# Qwen2.5: Full-SC versus Top-k gradient differences

[中文详解](qwen-case.zh-CN.md)

This case tests whether the norm of a gradient difference changes with the backward path. It uses the pinned `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775`, one recorded response to a previously selected GSM8K question, and layer 12 `q_proj.weight`. The original prompt/response token hash is verified.

**Scope:** The original sampler distribution and verl actor state are unavailable. The example makes a new, frozen `q` from a teacher-forced FP32 forward on the recovered tokens. It is a controlled, unwrapped Hugging Face model diagnostic, not a full replay of the historical vLLM/verl workload, a 16-response batch, or a training-quality test.

Install PyTorch with CUDA support and the optional dependencies, obtain the pinned model locally, and run:

```bash
pip install -e ".[qwen]"
python -m grad_delta qwen --model /path/to/Qwen2.5-0.5B-Instruct \
  --device cuda --json output/qwen_sc.json
```

`huggingface_hub.snapshot_download` can obtain the pinned revision if necessary. The command itself is offline and checks the SHA-256 of both the model weights and config. It will not overwrite an output without `--overwrite`.

For each response token, let `p` be the current actor softmax, `p0` the saved actor distribution used to form coefficients, `H` the top-k indices of `q`, and `a` the recorded advantage divided by two tokens. The fixed-coefficient surrogate losses are:

```text
rho    = max(1 - sum(q[H]), 1e-6) / max(1 - sum(p0[H]), 1e-6)
c[i]   = q[i] - rho * p0[i],  for i in H
L_full = -a * sum_i(q[i] * log p[i])
L_top  = -a * sum_i_in_H(c[i] * log p[i])
```

The token losses are summed, and `q`, `H` and `c` are frozen for each backward. `p0` comes from BF16 in the main fixed-coefficient comparison and FP32 in the recomputed-SC comparison. `q` is normalized over the valid tokenizer vocabulary and padded with zeros; the actor log-softmax covers the full model output vocabulary. These losses do not reproduce the original training batch.

The Full-SC and Top-k log-softmax objectives share one output. The tool compares separate VJPs, a backward of the scalar loss difference, and a directly formed output difference seed. FP32 has three comparisons: recompute the output seed with BF16-state Top-k coefficients fixed; propagate BF16-state seed values through the FP32 model using linear surrogate losses; and recompute both the FP32 Top-k coefficients and output seed. All recompute the forward and can change its Jacobian; the BF16 and FP32 VJP boundaries also cast seeds to different dtypes. None is a same-state oracle. An analytic FP64 reference covers only the final `q_proj` linear weight VJP, conditioned on an already computed downstream cotangent; it is **not** a full-network oracle.

The scalar losses use FP32 coefficients, while the independently formed difference seed uses the saved coefficients and FP64 intermediates before casting at the VJP boundary. Effective boundary seeds can therefore differ between paths; the report records this difference, so path discrepancies should not all be attributed to later model backward arithmetic.

One recorded RTX 5060 run ([JSON](../artifacts/qwen25_rtx5060.json)) gave:

| Path | `‖Full−Top32‖` | `‖Full−Top128‖` | Smaller |
| --- | ---: | ---: | --- |
| BF16 separate VJPs | 0.0102404 | 0.00926747 | Top-128 |
| BF16 scalar loss difference | 0.000667240 | 0.000296265 | Top-128 |
| BF16 direct difference seed | 0.000664168 | 0.000298146 | Top-128 |
| FP32 with fixed BF16-state seed | 0.000658354 | 0.000292792 | Top-128 |
| FP32 with BF16 Top-k coefficients fixed, output seed recomputed | 0.894599 | 0.903348 | Top-32 |
| FP32 with Top-k coefficients and output seed recomputed | 0.00000196091 | 0.00000194752 | Top-128; unstable |

The separate and direct BF16 paths differ substantially in magnitude, while the loss-difference path is close to the direct-seed path. The FP32 comparisons change the measured target and are not ground truth for the BF16 state. When FP32 Top-k coefficients are recomputed, `q` comes from the same FP32 model, so the signal is nearly zero. The direct-seed and loss-difference paths then produce different Top-k rankings, and their output seed differences are of the same order as the signal. Neither ranking should be treated as stable. The conditional FP64 reference shows about 0.166% relative error for the final direct linear VJP in this run, not for the full model. Timing and peak allocated GPU memory appear in the JSON and the Chinese case report; one run without controlled warm-up is not a performance benchmark.

These results concern one response and one matrix. They do not establish sampling uncertainty, an error rate across workloads, proximity to an on-policy gradient, or an effect on training reward.
