### [interleave-arrays](https://leetgpu.com/challenges/interleave-arrays)
*环境: CUDA*

给定两个长度为 `N` 的 32 位单精度浮点数组 `A` 与 `B`，将两数组的元素按 `[A[0], B[0], A[1], B[1], ...]` 的交替顺序交织写入长度为 `2 * N` 的输出数组 `output`。

拿官方样例 1（`A = [1.0, 2.0, 3.0]`、`B = [4.0, 5.0, 6.0]`、`N = 3`）走一遍：下标 `0` 对产出 `1.0, 4.0`，下标 `1` 对产出 `2.0, 5.0`，下标 `2` 对产出 `3.0, 6.0`，最终得到 `output = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]`。

> baseline

每个线程负责下标 `idx` 处的一对输入元素，读取 `A[idx]` 和 `B[idx]` 后分别写往 `output[2 * idx]` 与 `output[2 * idx + 1]`。

```cuda
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < N) {
  output[2 * idx] = A[idx];
  output[2 * idx + 1] = B[idx];
}
```

> optimized：零循环 `float2` 64 位合并写出 + 非对齐步长 1 兜底

官方性能测试规模为 `N = 25,000,000`（读取 `A`、`B` 各 `100 MB` 并写出 `output` `200 MB`，总显存流量 `400 MB`），属于纯显存带宽受限算子。基线版在写回 `output[2 * idx]` 与 `output[2 * idx + 1]` 时按跨步 8 字节拆成两条独立的 32 位标量存储指令，写指令数翻倍：

- **步长 1 只读缓存加载与 64 位 `float2` 整对合并写出**：当输出指针满足 8 字节对齐时（标准显存分配天然满足），每个线程直接以步长 1 通过 `__ldg(&A[idx])` 与 `__ldg(&B[idx])` 各发起一次 128 字节线程束合并读取，在寄存器内打包为 `make_float2(a, b)` 后，以单条 64 位向量存储指令直写 `out2[idx]`。同一线程束（32 线程）的写出刚好严丝合缝铺满连续 `256` 字节（8 个完整的 32 字节显存扇区），无需共享内存中转或跨步循环，就把写指令数减半并跑满全部驻留线程束。
- **任意非对齐指针步长 1 兜底**：若遇到非 8 字节对齐的极端输出偏移，则自动切换至按输出下标 `j` 步长 1 连续写出的标量合并回退核函数，保证任意合法输入下的对齐安全。

```cuda
const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
if (idx < N) {
  out2[idx] = make_float2(__ldg(&A[idx]), __ldg(&B[idx]));
}
```

在官方性能测试规模 `N = 25,000,000`（`400 MB` 总显存流量）下（每次计时前刷空 L2 缓存，取 15 轮中位数）：标量基线耗时 `1.4108 ms`，`float2` 合并写出优化版降至 **`1.4102 ms`**（等效读写带宽 **`283.6 GB/s`**）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`1.61 ms`**，位列 **第 99.9 百分位**。

完整代码：[`interleave-arrays-baseline.cu`](../../solutions/elementwise/interleave-arrays-baseline.cu) · [`interleave-arrays-opt.cu`](../../solutions/elementwise/interleave-arrays-opt.cu)
