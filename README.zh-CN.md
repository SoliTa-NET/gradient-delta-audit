# Gradient Delta Audit

**在相信微弱的梯度差之前，先看看计算路径是否一致。**

[English](README.md) · [入门教程](docs/getting-started.zh-CN.md) · [Qwen 案例](docs/qwen-case.zh-CN.md) · [测量约定](docs/semantics.md)

Gradient Delta Audit 是一个按需调用的 PyTorch 小工具，面向需要比较相近损失或梯度估计的研究者和 AI Infra 开发者。两个梯度很接近时，分别计算后再相减，得到的结果可能明显依赖数值路径。这个工具在同一前向图上比较这些路径，并记录可供检查的证据。

![共享前向图上的三条梯度差计算路径和诊断报告](docs/assets/audit-flow.svg)

工具比较**分别反传后相减**、**直接反传差分 seed**，以及提供损失时的**损失差反传**；报告包含梯度范数、路径差异、实际入口 seed 的范数和 dtype、边界检查，以及相对于用户自定义参考的可选误差。

## 快速开始

需要 Python 3.10+ 和适合当前设备的 PyTorch 2.0+。在项目目录执行：

~~~bash
python -m pip install -e .
python -m grad_delta demo --device cpu --dtype float64 --json output/cpu.json --svg output/cpu.svg
~~~

这个演示不需要模型或数据集。它构造一个固定状态的受控例子，并与解析 FP64 参考比较。已有输出默认不会覆盖；需要覆盖时显式添加 `--overwrite`。

有支持 BF16 的 CUDA 设备时：

~~~bash
python -m grad_delta demo --device cuda --dtype bfloat16 --json output/bf16.json --svg output/bf16.svg
~~~

[入门教程](docs/getting-started.zh-CN.md)介绍如何阅读输出、使用两个真实损失表达式，以及 CPU 和 Windows 环境的准备方式。

## 接到自己的计算图

~~~python
import torch
from grad_delta import audit

model = torch.nn.Linear(4, 3)
output = model(torch.randn(2, 4))  # 一次共享前向
seed_a = torch.ones_like(output, dtype=torch.float64) + 1e-5
seed_b = torch.ones_like(output, dtype=torch.float64)
delta = torch.full_like(output, 1e-5, dtype=torch.float64)  # 独立构造

result = audit(output, dict(model.named_parameters()), seed_a, seed_b, delta_seed=delta)
print(result.report["comparisons"]["separate_vs_delta_seed"])
print(result.report["warnings"])
# 分离的梯度张量：result.gradients["delta_seed_vjp"]["weight"]
~~~

没有参考时，报告展示的是**路径之间的差异**，而不是对哪条路径正确的裁决。[教程](docs/getting-started.zh-CN.md#3-审计两个损失)和[可运行的 MSE 示例](examples/compare_losses.py)还演示了如何传入可选的 `loss_a`、`loss_b`。

## 示例：一个合成的微弱信号

![人工构造的 BF16 实验中，三条路径相对 FP64 参考的 L2 误差](artifacts/rtx5060_bf16.svg)

这张图来自一次 RTX 5060 BF16 **合成固定掩码实验**。横轴缩放人为构造的差分 seed，纵轴是相对解析 FP64 参考的 L2 误差；`alpha` 越小，信号越弱。[数据和复现说明](artifacts/README.md)。

差分 seed 在这个例子中有帮助，但它不保证总是更准确；普通的损失差反传也应作为基线。

## 真实模型案例

[Qwen2.5-0.5B-Instruct 案例](docs/qwen-case.zh-CN.md)在 RTX 5060 上使用 BF16 比较 Full SC 与 Top-k。下表是第 12 层 `q_proj.weight` 梯度差的 L2 范数：

| 反传路径 | Full − Top-32 | Full − Top-128 |
| --- | ---: | ---: |
| 分别反传后相减 | 0.0102404 | 0.00926747 |
| 损失差反传 | 0.000667240 | 0.000296265 |
| 差分 seed 反传 | 0.000664168 | 0.000298146 |

以差分 seed 的结果为基准，分别反传路径的**向量差异**约为该结果范数的 15.9 倍和 31.0 倍；损失差路径的向量差异约为 1.37% 和 1.42%。这反映的是路径间差异，不能当作相对于全模型真值的误差，也不代表速度提升。有条件的 FP64 参考显示，差分路径最后一次线性权重 VJP 的相对误差约为 0.166%。

本例仅包含一条固定回答和一个参数矩阵，重新构造了 `q`，并非原始 vLLM／verl 状态的完整重放，也不能证明训练收益。参考范围、限制和复现方式见[案例报告](docs/qwen-case.zh-CN.md)；项目不包含模型权重。

## 使用范围

- 通用 API 需要一张仍然存在的共享 PyTorch 前向图、与之连接的稠密目标参数，以及同一 CPU 或 CUDA 设备上的输出形状 seed；不能只凭事后保存的梯度或日志运行。
- 独立构造的差分 seed 有时能保留分别舍入时丢失的差异，但无法恢复工具接收数据之前已经丢失的信息，也不会自动修复训练。
- 诊断会执行多次反传，可能保留较大的计算图。它不赋值叶参数 `.grad`，也不执行优化器更新；autograd hook 仍可能有副作用。
- 参考的有效性由调用方负责。边界检查通过不能证明损失不存在其他参数路径。具体含义见[测量约定](docs/semantics.md)。

## 开发

~~~bash
python -m unittest discover -s tests -v
~~~

参与方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。项目使用 [MIT 许可](LICENSE)，示例数据的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
