### [scatter-add](https://leetgpu.com/challenges/scatter-add)

**官方 T4 实测**（2026-12-08）：优化版通过全部测试，耗时 **2.32 ms**（较上一版 `5.29 ms` 提速 **2.28×**），提交时位于第 **93.3** 百分位。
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

在官方评测规模 `N = 1,000,000, D = 128, M = 50,000` 下，`src` 占 `512 MB`，`output` 占 `25.6 MB`。一维逐元素写法有两处瓶颈：一是每个元素都要做整数乘除并重复读取 `index[row]`；二是 `25.6 MB` 的目标矩阵远超二级缓存（L2 cache）容量，随机散落到 `50,000` 行的 `atomicAdd` 会频繁穿透二级缓存触发显存读改写往返，同时在极端热点行下引发严重的全局原子锁排队。即便先按二级缓存切片分桶再向全局显存执行 `atomicAdd`，`1.28` 亿次全局原子写仍会持续挤占二级缓存端口带宽。

> optimized：小表片上私有化 + 四平面无冲突共享内存切片聚集与流式直写

围绕目标矩阵规模设计分级零动态显存分配流水线，在官方评测等切片可驻留共享内存的大表场景下，将聚集阶段对输出元素的 `1.28` 亿次全局原子累加转化为片上无冲突共享内存归约与单次流式直写：

- **小目标矩阵共享内存私有化（`M * D <= 8,192`，不超过 `32 KiB`）**：每个线程块在共享内存中维护私有的 `s_out[M * D]`，先把负责的源行全部累加在块内，退场时再对非零项做一次全局 `atomicAdd`，化解极端热点行的全局锁争用。
- **中大目标矩阵切片聚集（`D >= 16, 8,192 <= N <= 2,000,000`）**：
  1. **2 幂次移位直方图、末块融合前缀和与 `32` 位双索引打包**：对 `D = 128` 按 `64` 行一组的固定切片划分目标矩阵（`M = 50,000` 共划分为 `782` 个互不相交切片，每片恰为 `64 × 128 × 4 B = 32.00 KiB`），用无除法的 128 位 `int4` 向量化读取配合 `dst >> 6` 统计切片直方图，并在末个完成线程块内一步算出全切片前缀边界；重排核随后将片内行偏移与源行下标紧凑打包为 32 位 `(dst_local << 21) | src_row` 顺序写入静态工作区 `g_perm`（`8.00 MB`），后续聚集阶段无需二次回读 `index`。
  2. **四平面无存储体冲突共享内存聚集（`s_plane[4][64][32]`）**：每个 `256` 线程块独占接管一个目标切片（`blockIdx.x = slice_id`，`32.00 KiB` 共享内存使每个流式多处理器并驻 `2` 个线程块共 `512` 线程），进场后直接在片上将 `s_plane` 清零，**省去整张 `25.6 MB` 输出矩阵的全局预清零核函数与显存写流量**。将 `[64, 128]` 切片按 `float4` 的四个分量拆成四个独立平面 `s_plane[0..3][64][32]`，使线程束内第 `lane` 号通道（`0..31`）恒定只访问第 `lane` 号共享内存存储体（1-way 零冲突）。
  3. **四行并行向量预取与 `st.global.cs.v4.f32` 单次流式直写**：块内 8 个线程束每次批量解包 4 条打包索引、提前连续发射 4 行共 `2,048 B` 满合并 `float4` 只读加载（单线程 `64 B` 在途请求）掩盖 `512 MB` 随机聚集延迟，在 `s_plane` 内完成累加后，最终将四个平面重新拼回 `float4` 并通过 `st.global.cs.v4.f32` 向全局 `output` 连续直写一次。官方尺寸的聚集阶段直接覆写 `output`，省去 `1.28` 亿次对输出元素的全局 `atomicAdd`（分桶与重排阶段仅对桶级元数据 `g_bucket_cnt`、`g_hist_retired`、`g_bucket_off` 做少量全局原子更新；当超宽维度使单切片超出共享内存容量时，通用分桶核会自动回退至预清零后向 `output` 做全局原子累加）。

```cuda
// 连续发射 4 行 512B 满合并 float4 预取，并向四平面零冲突共享内存 s_plane[0..3][dr][lane] 累加
const float4 v0 = __ldg(&src4[(static_cast<size_t>(sr0) << 5) + lane]);
const float4 v1 = __ldg(&src4[(static_cast<size_t>(sr1) << 5) + lane]);
const float4 v2 = __ldg(&src4[(static_cast<size_t>(sr2) << 5) + lane]);
const float4 v3 = __ldg(&src4[(static_cast<size_t>(sr3) << 5) + lane]);

atomicAdd(&s_plane[0][dr0][lane], v0.x);
atomicAdd(&s_plane[1][dr0][lane], v0.y);
atomicAdd(&s_plane[2][dr0][lane], v0.z);
atomicAdd(&s_plane[3][dr0][lane], v0.w);
```

在官方评测规模 `N = 1,000,000, D = 128, M = 50,000` 下，消除全局预清零与聚集阶段对输出元素的 `1.28` 亿次全局原子写后，官方 Tesla T4 实测耗时从前版二级缓存分桶原子方案的 `5.29 ms` 降至 **`2.32 ms`**（提速 **`2.28×`**，位于第 **`93.3`** 百分位；刷空二级缓存三轮交替对拍中位耗时从 `3.844 ms` 降至 `1.963 ms`，按 `(512 MB 源数据 + 4 MB 索引 + 25.6 MB 输出) / 1.963 ms` 折算逻辑有效带宽为 **`276.1 GB/s`**，未计入分桶与重排阶段的额外中间访存）。

完整代码：[逐元素原子累加基线](../../solutions/reduction/scatter-add-baseline.cu) · [四平面片上切片聚集与流式直写优化版](../../solutions/reduction/scatter-add-opt.cu)
