### [count-3d-array-element](https://leetgpu.com/challenges/count-3d-array-element)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.89 ms**，提交时位于第 **86.7** 百分位。
*环境: CUDA*

给定行主序连续存储的三维 32 位整数张量 `input`（尺寸 `N x M x K`）与目标整数 `P`，统计整个三维张量中值等于 `P` 的元素总个数并写入 `output[0]`。

拿官方样例 1（`2 x 2 x 3` 张量 `[[[1, 2, 3], [4, 5, 1]], [[1, 1, 1], [2, 2, 2]]]`，`P = 1`）走一遍：第 0 层包含两个 `1`（位置 `[0,0,0]` 与 `[0,1,2]`），第 1 层第 0 行三个元素全为 `1`，其余元素都不等于 `1`，合计 `2 + 3 = 5`，直接覆盖写入 `output[0] = 5`（评测环境的 `output` 由 `torch.empty(1)` 分配，初值未定义，即便匹配数为 `0` 也必须显式写回 `0`）。

> baseline

三维张量在内存中紧密连续排布，总元素数为 `total_elems = N * M * K`（用 `size_t` 计算防止 `1000^3` 级别乘法溢出）。分两步完成计数归约：第一个 kernel 用网格跨步循环逐元素判断 `input[i] == P`，在共享内存（shared memory，线程块内高速片上内存）中做树形折半归约并写入静态数组；第二个单块 kernel 汇总所有块计数并覆盖写入 `output[0]`。

```cuda
long long cnt = 0;
for (size_t i = global_tid; i < total_elems; i += stride) {
  if (input[i] == target) ++cnt;
}
// 块内共享内存折半归约写入 g_baseline_partials[blockIdx.x]，再由第 2 个 kernel 汇总写 output[0]
```

> optimized：整波次 720 块 100% 占用率 `int4` 四路流式计数 + 全程 32 位归约 + 单核收尾

官方性能测试尺寸为 `500 x 500 x 500`（共 `1.25` 亿个整数，整整 `500 MB` 连续数据，`P = 2` 约命中一半元素），算术密度极低，性能完全取决于显存读带宽、SM 驻留占用率与内核启动开销：

- **展平一维流式读取与运行时 16 字节对齐剥离**：全张量计数无需拆解三维坐标 `(d, r, c)`，直接按长度 `N * M * K` 的一维数组顺序扫描。先根据 `input` 的实时字节地址剥离 `0..3` 个首部元素与尾部余数（由 0 号线程块顺手统计），确保中间主体指针 `reinterpret_cast<const int4*>(input + head_elems)` 对任意基地址偏移都严格满足硬件 16 字节对齐。
- **4 路 `int4` 满占用率加载与全程纯 32 位无分支累加**：启动最多 `720` 个线程块，将单步展开控制在 4 条 `__ldg(&vec_ptr[...])` 128 位只读加载（单步吞吐 16 个整数、64 字节）并全部采用 32 位无符号下标与 `uint32_t` 累加/洗牌/块和表，将寄存器占用从 42 个降至 `28~29` 个，在默认架构与原生编译下均达成 **100% SM 驻留占用率**（每 SM 1024 活跃线程）；无分支比较 `(v.x == P) + (v.y == P) + (v.z == P) + (v.w == P)` 在双累加器中高速汇总后经线程束（warp，锁步执行的 32 个线程）32 位洗牌归约至 `s_warp[8]`。
- **单次 kernel 启动与末块原子收尾**：每个线程块将 32 位局部计数写入 `volatile` 静态数组 `g_partial_counts`，经 `__threadfence()` 确保全局可见后调用 `atomicAdd(&g_retired, 1u)`。最后一个到达的线程块汇总全部块计数、调用 `atomicExch(&g_retired, 0u)` 复位计数器并直接覆盖写入 `output[0]`，全程只需**单次 kernel 启动**，零 `cudaMalloc`、零 `cudaMemset`。

```cuda
// 720 块 100% 驻留占用率（28~29 寄存器），4 路 int4 128 位只读加载 + 纯 uint32_t 无分支统计
for (; idx + 3u * stride < num_vec4; idx += stride4) {
  const int4 v0 = __ldg(&vec_ptr[idx]);              const int4 v1 = __ldg(&vec_ptr[idx + stride]);
  const int4 v2 = __ldg(&vec_ptr[idx + 2u * stride]); const int4 v3 = __ldg(&vec_ptr[idx + 3u * stride]);
  acc0 += count_eq_int4(v0, target) + count_eq_int4(v1, target);
  acc1 += count_eq_int4(v2, target) + count_eq_int4(v3, target);
}
```

以 100% SM 驻留占用率配合 128 位向量化流式加载喂饱全卡显存控制器，并用纯 32 位末块原子收尾省去二次 kernel 启动开销后，`500 MB` 三维张量的元素计数直接顶满硬件物理读带宽上限。在官方性能测试规模 `500 x 500 x 500` 下（每次计时前刷空 16 MiB L2 缓存，取 25 轮中位数），实测中位耗时从基线的 `1.84 ms`（上一版 64 位块和核 `1.6111 ms`）降至 **`1.6097 ms`**（有效显存读带宽达 **`310.6 GB/s`**）。

完整代码：[`count-3d-array-element-baseline.cu`](../../solutions/reduction/count-3d-array-element-baseline.cu) · [`count-3d-array-element-opt.cu`](../../solutions/reduction/count-3d-array-element-opt.cu)
