### [subarray-sum](https://leetgpu.com/challenges/subarray-sum)
*环境: CUDA*

给定长度为 `N` 的 32 位整数数组 `input` 以及闭区间起止下标 `S` 和 `E`（`0 <= S <= E < N`），计算子数组 `input[S..E]` 内所有元素的精确总和并写入 `output[0]`。

拿官方样例 `input = [1, 2, 1, 3, 4]`、`S = 1`、`E = 3` 走一遍：闭区间 `[1..3]` 对应中间三个元素 `[2, 1, 3]`，相加得到 `2 + 1 + 3 = 6`，直接覆盖写入 `output[0] = 6`（区间外的 `input[0] = 1` 和 `input[4] = 4` 完全无需读取）。

> baseline

将指针偏移到区间起点 `sub_in = input + S`、有效长度设为 `len = E - S + 1`，分两步完成归约：第一个 kernel 用网格跨步循环累加每个线程块的部分和（用 `int64_t` 保存中间和避免有符号溢出）写入静态数组；第二个单块 kernel 汇总所有块和并直接覆盖写入 `output[0]`（评测环境的输出张量由 `torch.empty(1)` 分配，初值未清零，需直接赋值覆盖）。

```cuda
// 第 1 个 kernel：只遍历子区间 [S..E] 对应的 len 个元素，块内折半归约写入 g_baseline_partials
int64_t acc = 0;
for (int i = blockIdx.x * kThreads + tid; i < len; i += gridDim.x * kThreads) {
  acc += static_cast<int64_t>(sub_in[i]);
}
// 共享内存折半归约后由第 2 个 kernel 汇总并直接赋值 output[0] = static_cast<int>(total)
```

> optimized：字节边界剥离 `uint4` 八路展开 + 原生 32 位无符号模加归约 + 单核原子收尾

官方性能测试为 `N = 100,000,000`、`S = 17,651`、`E = 98,765,431`，有效读取量约 `395 MB`，完全受限于显存读带宽，且起点 `S = 17,651` 除以 4 余 3——直接把 `input + S` 强转为 16 字节向量指针会触发硬件非对齐访存异常。优化版结合首尾对齐剥离与原生 32 位整数指令吃满显存读带宽：

- **精确剥离 0~3 个首尾元素对齐 16 字节边界**：根据 `sub_in = input + S` 的实时运行时字节地址算出距离下一个 16 字节边界所需的 `head_elems`（例如 `S = 17,651` 时 `head_elems = 1`）。由第 0 号线程块顺带读取开头 `0..3` 个元素和末尾不足 4 个的零头，主体指针 `reinterpret_cast<const uint4*>(sub_in + head_elems)` 即可严格满足硬件 16 字节对齐，支持主循环连续发起 8 条 128 位 `uint4` 向量加载（单步吞吐 32 个整数、128 字节）。
- **环同态原生 32 位无符号累加（解锁硬件 `IADD3` 三输入加法）**：由于输出类型为 32 位有符号整数 `int`，根据模环同态 $\mathbb{Z}/2^{64}\mathbb{Z} \twoheadrightarrow \mathbb{Z}/2^{32}\mathbb{Z}$，使用无未定义行为的 32 位无符号整数 `uint32_t` 做模 $2^{32}$ 累加再强转为 `int`，与 64 位整数累加截断在逐比特上完全一致，同时消除了 32 位寄存器架构上模拟 64 位符号扩展与进位链的额外指令，直接映射为单周期三输入加法指令 `IADD3` 与单宽度线程束洗牌归约。
- **单次 kernel 启动与末块原子收尾**：每个块算出 32 位块和后写入 `volatile` 静态数组 `g_partial_sums[blockIdx.x]`，经 `__threadfence()` 确保全局可见后执行 `atomicAdd(&g_retired, 1u)`。最后到达的线程块汇总全部块和、将 `g_retired` 复位清零并覆盖写入 `output[0]`，全程只需单次 kernel 启动。

```cuda
// 剥离 0..3 个开头元素保证 16B 硬件对齐，双路 uint32_t 累加直接映射为硬件单周期 IADD3 指令
for (; idx + 7u * stride < num_vec4; idx += stride * 8u) {
  const uint4 v0 = load_vec4_u32(&vec_ptr[idx]);              const uint4 v1 = load_vec4_u32(&vec_ptr[idx + stride]);
  const uint4 v2 = load_vec4_u32(&vec_ptr[idx + 2u * stride]); const uint4 v3 = load_vec4_u32(&vec_ptr[idx + 3u * stride]);
  const uint4 v4 = load_vec4_u32(&vec_ptr[idx + 4u * stride]); const uint4 v5 = load_vec4_u32(&vec_ptr[idx + 5u * stride]);
  const uint4 v6 = load_vec4_u32(&vec_ptr[idx + 6u * stride]); const uint4 v7 = load_vec4_u32(&vec_ptr[idx + 7u * stride]);
  acc0 += (sum_uint4(v0) + sum_uint4(v1)) + (sum_uint4(v2) + sum_uint4(v3));
  acc1 += (sum_uint4(v4) + sum_uint4(v5)) + (sum_uint4(v6) + sum_uint4(v7));
}
```

在官方性能测试规模 `N = 100,000,000`（`S = 17,651, E = 98,765,431`，有效读取量约 `395 MB`）下（每次计时前刷空 L2 缓存，取 15 轮中位数）：上一版 64 位累加耗时 `1.3016 ms`，原生 32 位无符号模加归约优化版降至 **`1.2964 ms`**（等效显存读带宽 **`304.7 GB/s`**）。

完整代码：[`subarray-sum-baseline.cu`](../../solutions/reduction/subarray-sum-baseline.cu) · [`subarray-sum-opt.cu`](../../solutions/reduction/subarray-sum-opt.cu)
