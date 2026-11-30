### [scatter-add](https://leetgpu.com/challenges/scatter-add)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **5.29 ms**，提交时位于第 **69.2** 百分位。
*环境: CUDA*

给定形状为 `[N, D]` 的源矩阵 `src` 和长度为 `N` 的目标行索引数组 `index`，先把形状为 `[M, D]` 的输出矩阵 `output` 清零，再将每一行 `src[i, :]` 累加到对应的目标行 `output[index[i], :]` 上。

拿官方样例 `N = 4, D = 2, M = 3`、`src = [[1, 2], [3, 4], [5, 6], [7, 8]]`、`index = [0, 2, 0, 1]` 演示：先把 `3 x 2` 的输出矩阵清零，随后按索引逐行归入：
- 第 0 行 `[1, 2]` 和第 2 行 `[5, 6]` 的目标行号都是 `0`，相加得到 `output[0] = [6, 8]`；
- 第 3 行 `[7, 8]` 落入目标行 `1`，得到 `output[1] = [7, 8]`；
- 第 1 行 `[3, 4]` 落入目标行 `2`，得到 `output[2] = [3, 4]`（若某目标行没有任何源行命中，保持为 `0`）。

> baseline：清零 + 一维逐元素原子累加

基础版先调用 `cudaMemsetAsync` 清零输出矩阵，再给 `N * D` 个元素各分配一个线程，算出所属行 `row = gid / D` 和列 `col = gid % D`，直接向全局显存执行 `atomicAdd`：

```cuda
__global__ void scatter_add_baseline_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int N, int D) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<size_t>(N) * D) return;

    const int row = static_cast<int>(gid / D);
    const int col = static_cast<int>(gid % D);
    atomicAdd(&output[static_cast<size_t>(index[row]) * D + col], src[gid]);
}
```

在官方评测规模 `N = 1,000,000, D = 128, M = 50,000` 下，`src` 占 `512 MB`，`output` 占 `25.6 MB`。一维逐元素写法有两处瓶颈：一是每个元素都要做整数乘除并重复读取 `index[row]`；二是 `25.6 MB` 的目标矩阵远超二级缓存（L2 cache）容量，随机散落到 `50,000` 行的 `atomicAdd` 会频繁穿透二级缓存触发显存读改写往返，同时在极端热点行下引发严重的全局原子锁排队。

> optimized：小表片上私有化 + 中表二级缓存直写 + 大表融合分桶与 32 位打包四路预取累加

围绕目标矩阵容量分成三档零动态显存分配路径，并将分桶流水线精简融合为 4 次核函数启动：

- **小目标矩阵共享内存私有化（`M * D <= 8,192`，不超过 `32 KiB`）**：每个线程块在共享内存中维护私有的 `s_out[M * D]`，先把负责的源行全部累加在块内，退场时再对非零项做一次全局 `atomicAdd`，彻底化解极端热点行的全局锁排队。
- **中等规模二级缓存直写（`M * D <= 3 MiB`）**：当整个输出矩阵可直接驻留二级缓存时，省去分桶排序步骤，直接以每行一个线程束配合 `float4` 合并加载完成二核直写。
- **大目标矩阵融合分桶、`32` 位双索引打包与 4 行并行预取（`M * D > 3 MiB`）**：
  1. **核函数融合**：将分桶状态复位顺带融合进向量化清零核函数，并将桶级前缀和融合进直方图核函数的末个完成线程块，省去两次独立核函数启动。
  2. **32 位 `(dst_local << 21) | src_row` 紧凑打包**：按每桶约 `512 KiB` 切分目标区间（`M = 50,000, D = 128` 时每桶不超过 `1,024` 行），将桶内目标行偏移（高 11 位）与源行下标（低 21 位）打包进同一个 32 位无符号整数写入 `g_perm`。累加阶段在片上共享内存对最多 64 个桶边界做 6 步二分定位即可直接解出目标行号，彻底消除对 `4 MB` `index` 数组的随机回读与缓存未命中。
  3. **32 行粗粒度领票与 4 行并行预取（`4x MLP`）**：每个线程束一次申领 32 行任务以降低票据原子争用，内层每次同时解包 4 行并连续发射 4 条 `512 B` 满合并 `float4` 加载（单线程 `64 B` 在途请求）掩盖 `512 MB` 源矩阵读取延迟，随后向当前驻留二级缓存的 `512 KiB` 目标切片高速执行原子累加。

```cuda
// 一次解包 4 个 (dst_local << 21) | src_row 条目，零 index 二次读取，连续发射 4 行 512B 向量预取
const float4 v0 = __ldg(&src4[(static_cast<size_t>(sr0) << 5) + lane]);
const float4 v1 = __ldg(&src4[(static_cast<size_t>(sr1) << 5) + lane]);
const float4 v2 = __ldg(&src4[(static_cast<size_t>(sr2) << 5) + lane]);
const float4 v3 = __ldg(&src4[(static_cast<size_t>(sr3) << 5) + lane]);
```

在官方评测规模 `N = 1,000,000, D = 128, M = 50,000` 下（每次计时前刷空 L2 缓存，取 15 轮中位数），实测耗时从基线的 `5.16 ms` 降至 **`3.45 ms`**（`5.1620 ms -> 3.4513 ms`，提速 **`1.50x`**，折合有效带宽 **`156.9 GB/s`**）。

完整代码：[逐元素原子累加基线](../../solutions/reduction/scatter-add-baseline.cu) · [融合分桶与双索引打包预取优化版](../../solutions/reduction/scatter-add-opt.cu)
