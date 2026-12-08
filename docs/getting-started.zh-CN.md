# 入门教程

[返回首页](../README.zh-CN.md) · [English tutorial](getting-started.md)

本教程运行合成诊断、解释报告，并演示如何连接两个 PyTorch 损失。CPU 示例不下载模型或数据集。

## 1. 安装

需要 Python 3.10+，以及适合当前设备的 PyTorch 2.0+。CPU 与 CUDA 版本可参考 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)选择。

在项目目录中，Linux 或 macOS：

~~~bash
python3 -m venv .venv
source .venv/bin/activate
# 先安装适合当前机器的 PyTorch，再运行：
python -m pip install -e .
~~~

Windows PowerShell：

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
# 先安装适合当前机器的 PyTorch，再运行：
python -m pip install -e .
~~~

也可以不激活环境，直接使用 `.\.venv\Scripts\python.exe`。如果 Windows 嵌入式 Python 不能正常导入本地项目，可使用 `tools/run_embedded.ps1`。

## 2. 运行演示并阅读报告

~~~bash
python -m grad_delta demo --device cpu --dtype float64 --json output/cpu.json --svg output/cpu.svg
~~~

终端会按信号大小逐行输出；`output/cpu.json` 包含完整报告，`output/cpu.svg` 绘制相对误差。FP64 路径可能恰好得到零误差，因此无法显示在对数坐标中。具体数值会随设备和 PyTorch 版本变化。

设备支持 CUDA BF16 时，可以运行：

~~~bash
python -m grad_delta demo --device cuda --dtype bfloat16 --json output/bf16.json --svg output/bf16.svg
~~~

支持 BF16 的 CPU 也可以尝试 `--device cpu --dtype bfloat16`。演示是具有固定激活掩码的人工两层网络；参考是针对所声明目标的解析 FP64 VJP，不是训练性能测试。

CPU 命令完成后，在项目目录的 Python 中查看 `alpha = 0.01` 这一行：

~~~python
import json

with open("output/cpu.json", encoding="utf-8") as f:
    result = json.load(f)

row = next(item for item in result["rows"] if item["scale"] == 0.01)
report = row["audit"]
print("参考:", report["reference"]["description"])
print("入口 dtype:", report["seeds"]["vjp_boundary_dtype"])
print("路径差异:", report["comparisons"])
print("边界检查:", report["loss_checks"]["status"])
print("直接路径相对误差:", report["methods"]["delta_seed_vjp"]["aggregate"]["relative_error_l2"])
~~~

- `comparisons` 是实际计算路径间的差异。相对值的分母是名称中的第二条路径，不一定是真值参考。
- `methods` 只有在存在适用参考时才给出参考误差；分母为零时结果是 `null`，不是零。
- `seeds` 记录输入和反向入口的 dtype，以及实际入口 seed 的差异。`passed_not_a_proof` 表示在指定容差下通过检查，不能证明没有绕过路径。

## 3. 审计两个损失

可运行的 [MSE 示例](../examples/compare_losses.py)使用一次模型前向和两个相近目标：

~~~bash
python examples/compare_losses.py
~~~

关键步骤如下：

~~~python
output = model(inputs)
loss_a = torch.nn.functional.mse_loss(output, target_a)
loss_b = torch.nn.functional.mse_loss(output, target_b)
seed_a = torch.autograd.grad(loss_a, output, retain_graph=True)[0]
seed_b = torch.autograd.grad(loss_b, output, retain_graph=True)[0]

# 对平均 MSE：d(loss_a - loss_b)/d(output) = 2*(target_b-target_a)/N。
# 先提升已保存 target 的精度再相减；这不能恢复保存前丢失的信息。
delta_seed = 2.0 * (target_b.double() - target_a.double()) / output.numel()
result = audit(
    output, dict(model.named_parameters()), seed_a, seed_b,
    delta_seed=delta_seed, loss_a=loss_a, loss_b=loss_b,
)
print(result.report["comparisons"])
print(result.report["loss_checks"])
~~~

`loss_a` 和 `loss_b` 是可选项；同时提供时会加入完整损失差反传。调用方还可以提供 `reference` 和 `reference_description`。默认不会用 VJP 参考给完整损失差路径计分；具体规则见[测量约定](semantics.md#references-and-loss-checks)。

所选输出应覆盖希望比较的参数路径；完整损失图可能绕过该输出，数值检查通过也不能证明没有绕过。多次反传可能触发用户注册的 hook。若审计结束后仍需使用计算图，请传入 `retain_graph=True`。

## 4. 试试真实模型案例

[Qwen 案例](qwen-case.zh-CN.md)给出了固定模型 revision、可选依赖、运行命令、输出和限制。它使用重新构造的 `q`、一条回答和一个参数矩阵；项目不包含模型权重。

## 常见问题

- **输出文件已存在：**换一个路径，或显式添加 `--overwrite`。
- **CUDA 不可用或不支持 BF16：**先运行 CPU FP64 命令，再检查 PyTorch 构建和设备支持。
- **参考或误差为 `null`：**没有提供适用参考，或者参考范数为零。此时只能比较路径，不能把其中一条当成真值。
- **所有路径一致或差异为零：**检查 seed 和入口 dtype；进入工具前已经被舍入抹掉的信息无法恢复。
- **计算图已释放：**重新做一次前向；若审计后仍需用图，设置 `retain_graph=True`。

运行 `python -m grad_delta --help` 或 `python -m grad_delta demo --help` 可查看全部选项。
