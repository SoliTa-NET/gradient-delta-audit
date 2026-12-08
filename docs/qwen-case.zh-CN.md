# Qwen2.5 案例：比较 Full SC 与 Top-k 的梯度差

这个案例面向需要比较相近训练目标的研究者：在一个固定的 Qwen 前向下，比较 Full SC 与 Top-32、Top-128 SC 的梯度差，并观察结论对数值路径是否敏感。

它是一次**可复现的真实模型诊断**，不是原始 verl/vLLM 训练状态的完整重放，也不是训练收益实验。

## 输入从哪里来

- 模型为 `Qwen/Qwen2.5-0.5B-Instruct`，固定 revision `7ae557604adf67be50417f59c2c2f167def9a775`。程序核对 `model.safetensors` 和 `config.json` 的 SHA-256。
- 题目来自 [GSM8K test 的固定版本](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)。回答 `6` 和 advantage 来自作者此前的 Qwen 采样记录。根据文本和 tokenizer 重建的 prompt/response token 哈希与当时记录一致；两个 response token 为答案和 EOS。
- 此前的完整 sampler 分布和 actor 状态没有包含在本案例中。这里对同一模型和 token 做 FP32 teacher-forced 前向，构造并冻结一个新的 `q`；它**不是当时保存的 vLLM sampler 分布**。单条回答沿用历史组 advantage，除以本例两个 token 的数量；它不是原来的 16 回答批次。
- 模型不作参数更新。代码只检查第 12 层 `q_proj.weight`，运行无 FSDP、无训练框架封装的 Hugging Face 模型。主要的固定系数比较使用 BF16 前向构造的 Top-k 系数；另有一个单独的 FP32 系数重算对照。

本例中，`q` 在有效 tokenizer 词表上归一化，补零至模型输出词表大小；actor 的 log-softmax 则覆盖完整输出词表。两者的词表范围因此并非完全相同。

## 复现

在已安装 CUDA 版 PyTorch 的 Python 环境中安装可选依赖：

```bash
pip install -e ".[qwen]"
```

准备本地模型目录。若尚未下载，可以使用 `huggingface_hub` 的 `snapshot_download` 下载上述固定 revision，然后把返回路径交给 `--model`。程序本身只读取本地模型，不自动联网。

```bash
python -m grad_delta qwen --model /path/to/Qwen2.5-0.5B-Instruct \
  --device cuda --json output/qwen_sc.json
```

本机嵌入式 Python 的运行方式：

```powershell
.\tools\run_embedded.ps1 -Python 'C:\path\to\python.exe' qwen --model 'C:\path\to\Qwen2.5-0.5B-Instruct' --device cuda --json output\qwen_sc.json
```

报告已存在时，程序默认拒绝覆盖；显式传入 `--overwrite` 才会替换。运行会加载模型三次：先产生固定的 FP32 `q`，再分别运行 BF16 和 FP32 诊断。CUDA BF16 支持、实际显存和运行时间取决于设备。代码和 fixture 不包含模型权重。

## 比较了什么

这里的 Full SC 和 Top-k SC 是以下明确固定系数的代理损失。令 `p` 为当前 actor 的 softmax，`p0` 为生成系数时保存的 actor 分布，`H` 为按 `q` 选择的 Top-k 集合，`a` 为本例 advantage 除以两个响应 token：

```text
rho    = max(1 - sum(q[H]), 1e-6) / max(1 - sum(p0[H]), 1e-6)
c[i]   = q[i] - rho * p0[i],  for i in H
L_full = -a * sum_i(q[i] * log p[i])
L_top  = -a * sum_i_in_H(c[i] * log p[i])
```

上述求和对两个响应 token 分别计算后相加；反向时 `q`、`H` 和 `c` 均固定。固定系数对照的 `p0` 取 BF16 前向，FP32 重算 SC 对照的 `p0` 取 FP32 前向。这些损失不是原训练的整个批次目标。

对每个 `k`，以同一前向 logits 为边界，比较：

1. `separate_vjp`：Full 和 Top-k 的梯度分别反传，再在 FP64 中相减；分别反传之前的低精度舍入无法被这个相减修复。
2. `loss_difference`：对两个固定系数的实际 log-softmax 损失之差反传。
3. `delta_seed_vjp`：从保存的有限精度 `q`、actor logp 与固定 Top-k 系数，用 FP64 中间量构造输出端差分 seed，再反传。它不能恢复这些输入此前已经丢失的信息。

实际标量损失使用 FP32 系数，而差分 seed 的公式使用保存的系数和 FP64 中间量；之后各自进入 VJP 时还会转换为输出 dtype。因此三条路径的有效入口 seed 不一定完全相同，报告会记录该差异，路径间差异不应全部归因于后续模型反向。

FP32 有三个不同的对照：

- `fp32_fixed_coefficients`：沿用冻结的 `q` 和 BF16 状态下的 Top-k 系数，重算 FP32 前向和输出端 log-softmax seed。
- `fp32_fixed_bf16_seeds`：固定从 BF16 前向状态构造的 seed 数值来源，通过重算的 FP32 模型传播；这里使用线性化损失。两种精度的 VJP 入口仍分别把 seed 转为 BF16 或 FP32，因此实际入口值可以不同。
- `fp32_recomputed_sc`：保留相同的 `q`，使用 FP32 前向重新计算 Top-k 系数和 seed。这是通常意义上的 FP32 SC 重算，但与 BF16 固定状态比较的对象不同。

三种对照都会重算模型前向，其 Jacobian 可能与 BF16 的不同；入口舍入及反向计算的精度也不同。它们**都不是 BF16 同状态真值**。

程序还在第 12 层 `q_proj` 的线性算子处提供解析 FP64 局部参考：它以已算出的差分路径输出 cotangent 和该层输入为条件，计算权重 VJP。这个参考可以检查最后一次线性权重梯度的误差，以及其他路径相对于它的差异；但输入 cotangent 已经过模型下游的低精度反向，**不能用它验证整个 logits 到参数的梯度真值**。

## 一次实测

完整记录：[RTX 5060 报告](../artifacts/qwen25_rtx5060.json)。环境为 Windows、RTX 5060、PyTorch 2.14.0+cu130、Transformers 5.17.0，TF32 和 BF16 低精度规约关闭。以下数值为单个固定回答和单个参数矩阵：

| 路径 | `‖Full−Top32‖` | `‖Full−Top128‖` | 本次范数较小 |
| --- | ---: | ---: | --- |
| BF16：分别反传后相减 | 0.0102404 | 0.00926747 | Top-128 |
| BF16：损失差反传 | 0.000667240 | 0.000296265 | Top-128 |
| BF16：差分 seed 反传 | 0.000664168 | 0.000298146 | Top-128 |
| FP32：固定 BF16 状态 seed，差分反传 | 0.000658354 | 0.000292792 | Top-128 |
| FP32：固定 BF16 Top-k 系数，重算 seed，差分反传 | 0.894599 | 0.903348 | Top-32 |
| FP32：重新计算 Top-k 系数和 seed，差分反传 | 0.00000196091 | 0.00000194752 | Top-128，排序不稳定 |

在 BF16 中，相对差分 seed 路径的向量范数，分别反传路径的**向量差异**分别约为 15.87 倍和 30.96 倍；损失差路径的向量差异约为 1.37% 和 1.42%。这些是路径间差异，不能直接称为相对于全模型真值的误差。本例说明普通的损失差反传也是很强的基线，不能宣称必须使用独立差分 seed。

固定 seed 数值来源的 FP32 路径与 BF16 差分路径的向量差相对于 FP32 路径分别为 7.29%、8.65%；这个比较同时涉及前向状态、Jacobian、seed 的入口舍入和后续反向精度，不能归因于其中某一项。固定 BF16 Top-k 系数却重算 FP32 seed 时，排序变为 Top-32，因此不能把该重算直接当作 BF16 固定状态的标准答案。

重新计算 FP32 Top-k 系数时，`q` 本身来自同一 FP32 模型，所以两者在这个人为构造的案例中几乎重合，梯度差信号接近零。不同计算路径的排序也不一致：直接差分 seed 路径的范数是 Top-128 略小，损失差路径则是 Top-32 较小。此时入口 seed 的路径差已与差分 seed 同量级，**不应据此把任何一个 Top-k 排序当作稳定结论**。

局部 FP64 线性参考下，BF16 的差分路径在 Top-32 和 Top-128 上的相对误差均约 0.166%。这个数字只衡量**已给定差分 cotangent 后**的最后一层线性 VJP，不衡量计算该 cotangent 的误差，也不能验证整个网络的梯度。

单次运行中，BF16 的两组 SC/局部诊断约 0.70 秒、峰值 CUDA allocated 约 1,156 MiB；FP32 对应部分约 0.44 秒、峰值约 2,234 MiB，额外的 FP32 固定 seed 对照约 0.30 秒，重新计算 SC 的额外对照约 0.28 秒。这些计时不含模型加载和 `q` 准备；峰值包含模型分配，FP32 峰值还包含额外对照。它们是一次离线测量，受执行顺序、预热及设备影响，不是训练插件开销或性能结论。

## 能做与不能做的判断

这个案例可以提示：对于这条固定响应，分别反传的梯度差幅值与另外两条路径不一致；三条 BF16 路径在所选矩阵上的 Top-k 范数排序一致。

它不能判定这条排序在其他响应或完整批次上是否成立，不能估计采样不确定性，也不能推断任何算法更接近真实 on-policy 梯度或产生更好的训练结果。原始 actor 捕获不在本案例中，因此报告没有声称本次前向与原 verl actor 状态一致。
