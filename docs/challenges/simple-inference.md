### [Simple Inference](https://leetgpu.com/challenges/simple-inference)
**官方 T4 实测**（2026-11-30）：PyTorch 优化版通过全部测试，耗时 **0.27 ms**，提交时位于第 **35.6** 百分位。

给定已加载到 GPU 上的二维单精度输入张量 `input`（形状 `[batch_size, input_size]`）与训练好的线性模型 `model`（`torch.nn.Linear`，权重 `weight` 形状为 `[output_size, input_size]`，可选偏置 `bias` 形状为 `[output_size]`），执行前向推理 `output = input @ weight.T + bias` 并将结果写入预分配的输出张量 `output`（形状 `[batch_size, output_size]`）。

拿官方示例 1（`batch_size = 1, input_size = 2, output_size = 2`）走一遍：`input = [[1.0, 2.0]]`，`weight = [[0.5, 1.0], [1.5, 0.5]]`，`bias = [0.1, 0.2]`：
- 第 `0` 个输出通道：`1.0 × 0.5 + 2.0 × 1.0 + 0.1 = 2.6`；
- 第 `1` 个输出通道：`1.0 × 1.5 + 2.0 × 0.5 + 0.2 = 2.7`，最终 `output = [[2.6, 2.7]]`。

> baseline：模块前向加显存拷贝

直接用 `torch.no_grad()` 关闭自动求导，调用 `model(input)` 得到新分配的结果张量后再通过 `output.copy_()` 拷入目标缓冲区：

```python
def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    with torch.no_grad():
        result = model(input)
        output.copy_(result)
```

在官方性能规模 `batch_size = 1,000, input_size = 512, output_size = 256` 下，矩阵乘加总计算量仅约 `262 MFLOP`（GPU 核心计算耗时不到百微秒），但基础写法多出了三段额外开销：`nn.Module.__call__` 的钩子检查与 `torch.no_grad()` 上下文切换、为中间结果 `result` 临时申请一块 `[1000, 256]`（`1.02 MB`）显存，以及末尾多启动一趟独立的设备到设备拷贝核函数（`Memcpy DtoD`）。

> optimized：`out=output` 原位定向算子直写 + 零临时分配无求导快径

针对标准的二维 `nn.Linear` 推理路径，直接取出底层不带求导追踪的数据视图（`.data`，其 `requires_grad` 恒为 `False`，无需进出 `torch.no_grad()` 上下文管理器），通过带 `out=output` 参数的底层算子一步把结果写进调用方给定的 `output` 张量（有偏置时走 `torch.addmm` 保持与 `F.linear` 逐比特一致的乘加归约顺序，无偏置 `bias=None` 时走 `torch.mm`；若遇到高维输入或其他 `nn.Module` 子类则平滑回退通用路径）：

```python
_addmm = torch.addmm
_mm = torch.mm
_Linear = nn.Linear

def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    if type(model) is _Linear and input.ndim == 2:
        bias = model.bias
        if bias is not None:
            _addmm(bias.data, input.data, model.weight.data.t(), out=output)
        else:
            _mm(input.data, model.weight.data.t(), out=output)
        return
    with torch.no_grad():
        output.copy_(model(input))
```

省掉 `1.02 MB` 中间张量分配、消除末尾 `Memcpy DtoD` 拷贝核函数并跳过模块包装层后，在 Tesla T4 上对官方性能规模 `batch_size = 1,000, Linear(512, 256)` 实测（50 轮正反交替配对中位数）：冷二级缓存下 CUDA Event 耗时从基线的 `0.100 ms`（`99.7 µs`）降至 **`0.086 ms`**（`86.4 µs`，提速 **`1.15x`**），热二级缓存下从 `0.121 ms` 降至 **`0.112 ms`**，且在含无偏置层（`bias=False`）在内的全部功能用例上与参考实现保持 `0.0` 逐比特零误差。

完整代码：[模块调用拷贝基线](../../solutions/matmul/simple-inference-baseline.py) · [原位定向直写优化实现](../../solutions/matmul/simple-inference-opt.py)
