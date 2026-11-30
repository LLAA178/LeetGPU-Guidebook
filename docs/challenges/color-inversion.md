# [Color Inversion](https://leetgpu.com/challenges/color-inversion)

> 基础版
```cuda
#include <cuda_runtime.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= width * height) return;
    image[idx * 4]      = 255 - image[idx * 4];
    image[idx * 4 + 1]  = 255 - image[idx * 4 + 1];
    image[idx * 4 + 2]  = 255 - image[idx * 4 + 2];
}
// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;
    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    //cudaDeviceSynchronize();
}
```
0.06884 ms 21.2th percentile (B200)

每个线程获取32位，反转前24位rgb即可。

> 位运算
```cuda
__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= width * height) return;
    auto flip24 = [](int32_t x) -> int32_t {
    // XOR 后低 24 位翻转，高 8 位不变
        return x ^ 0xFFFFFF;
    };
    int temp = flip24(reinterpret_cast<int32_t*>(image)[idx]);
    reinterpret_cast<int32_t*>(image)[idx] = temp;
}
```
0.06728 ms 40.2th percentile (B200)

使用位运算函数直接反转32位，替换了逐个元素反转。

> 向量化
```cuda
#define BLOCK_SIZE 256
__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx > width * height / 4) return;
    auto flip24 = [](int32_t x) -> int32_t {
    // XOR 后低 24 位翻转，高 8 位不变
        return x ^ 0xFFFFFF;
    };
    if(idx == width * height / 4){
        if(width * height % 4 == 0)
            return;
        #pragma unroll
        for(int i = idx * 4; i < width * height; i++){
            int temp = flip24(reinterpret_cast<int32_t*>(image)[i]);
            reinterpret_cast<int32_t*>(image)[i] = temp;
        }
        return;
    }
    auto temp = reinterpret_cast<int4*>(image)[idx];
    //__syncthreads();
    reinterpret_cast<int4*>(image)[idx] = make_int4(flip24(temp.x), flip24(temp.y), 
    flip24(temp.z), flip24(temp.w));
}
```
0.03529 ms 78.4th percentile (B200)

经典向量化加快访存。

> 流水线
```cuda
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

// 低 24 位取反（RGB），A 不变
__device__ __forceinline__ uint32_t flip24(uint32_t x) { return x ^ 0x00FFFFFFu; }

// 128-bit streaming load（L1 no-allocate + L2 128B），失败则退化为普通加载
__device__ __forceinline__ uint4 ld_stream128(const uint4* ptr) {
#if __CUDA_ARCH__ >= 900  // Hopper/Blackwell
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// 128-bit streaming store
__device__ __forceinline__ void st_stream128(uint4* ptr, const uint4& v) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};\n" ::
        "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *ptr = v;
#endif
}

__global__ void invert_rgba_prefetch(uint32_t* __restrict__ data, size_t num_pixels)
{
    // 以 4 像素（16B）为一组
    size_t n4 = num_pixels >> 2;
    uint4* __restrict__ p4 = reinterpret_cast<uint4*>(data);

    size_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;

    // 软件流水线：先预取一组
    if (tid < n4) {
        size_t j  = tid;
        uint4 r0  = ld_stream128(p4 + j);
        j += stride;

        // 主体：每轮预取下一组 r1，同时处理并写回 r0
        for (; j < n4; j += stride) {
            uint4 r1 = ld_stream128(p4 + j);

            r0.x = flip24(r0.x);
            r0.y = flip24(r0.y);
            r0.z = flip24(r0.z);
            r0.w = flip24(r0.w);
            st_stream128(p4 + (j - stride), r0);

            r0 = r1; // 滑动窗口
        }

        // 收尾：把最后一组 r0 写回
        r0.x = flip24(r0.x);
        r0.y = flip24(r0.y);
        r0.z = flip24(r0.z);
        r0.w = flip24(r0.w);
        st_stream128(p4 + (j - stride), r0);
    }

    // 处理余数（不足 4 像素）——单线程避免竞争
    if ((num_pixels & 3) && tid == 0) {
        for (size_t k = (n4 << 2); k < num_pixels; ++k) {
            data[k] = flip24(data[k]);
        }
    }
}

extern "C" void solve(unsigned char* image, int width, int height) {
    const size_t N = (size_t)width * (size_t)height;
    uint32_t* data = reinterpret_cast<uint32_t*>(image);

    int sm = 148; //cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
    const int threads = BLOCK_SIZE;
    size_t n4 = N >> 2;

    int blocks;
    if (n4 == 0) blocks = 1;
    else {
        // 轻度超额订阅（8–12×SM），并受需求上限约束
        int target = sm * 22;
        size_t need = (n4 + threads - 1) / threads;
        blocks = std::max(1, (int)std::min((size_t)target, need));
    }

    invert_rgba_prefetch<<<blocks, threads>>>(data, N);
}
```
0.03195 ms 99.0th percentile (B200)

这里运用了一些高级特性
- 流水线：每轮预取下一次的输入，增加吞吐
- ptx：直接指定底层访存指令
- 限制block数：148为B200 SM数，防止带宽阻塞

## 优化版

*环境: CUDA*

给定一维连续排布的 `width × height` 像素 RGBA 无符号 8 位整数图像数组 `image`（总长度为 `width * height * 4` 字节），原地将每个像素的红（R）、绿（G）、蓝（B）三个通道取反（`255 - x`），同时保持透明度通道（A）原封不动。

用官方示例 1 走一遍逐像素通道变换：`width = 1, height = 2`，输入数组 `[255, 0, 128, 255, 0, 255, 0, 255]` 包含两个 RGBA 像素：
- 第 `0` 个像素 `[255, 0, 128, 255]`：前三通道做 `255 - x` 得到 `[0, 255, 127]`，第四通道 `255` 保持原值，输出 `[0, 255, 127, 255]`；
- 第 `1` 个像素 `[0, 255, 0, 255]`：前三通道取反后输出 `[255, 0, 255, 255]`。

> baseline

基线版让每个线程对应一个像素，依次发起 3 次单字节读取与 3 次单字节写回完成 `R, G, B` 三通道取反：

```cuda
__global__ __launch_bounds__(256) void color_inversion_baseline_kernel(
    unsigned char* image,
    size_t total_pixels) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx < total_pixels) {
        const size_t base = idx * 4u;
        image[base + 0] = static_cast<unsigned char>(255u - image[base + 0]);
        image[base + 1] = static_cast<unsigned char>(255u - image[base + 1]);
        image[base + 2] = static_cast<unsigned char>(255u - image[base + 2]);
    }
}
```

> optimized：32 位掩码单指令按位异或（`^ 0x00ffffffu`）+ 精简 32 位下标 `uint4` 原地宽读写

在官方性能评测规模 `width = 4,096, height = 5,120`（共 `20,971,520` 个像素，`80 MiB` 图像缓冲，原地一读一写共约 `167.8 MB` 显存流量）下，算子完全受限于全局显存带宽与访存指令发射吞吐。基线版处理单个 4 字节像素需要拆成 6 条独立的 `uint8` 字节访存指令与 3 次整数减法，既浪费加载存储单元槽位，又因跳过第 4 字节 Alpha 通道而在每次写回时触发部分字节掩码合并。

优化版将通道减法代数化简为单条无分支位运算，并针对原地修改场景精简地址与缓存路径：
- **无符号字节补数恒等式与单指令四通道同步处理**：对任意 8 位无符号整数 `x`（`0 <= x <= 255`），`255 - x` 在二进制每一位上都等价于按位取反 `x ^ 0xff`。在小端序（little-endian）显存布局下，一个 RGBA 像素 `[R, G, B, A]` 加载为 32 位无符号整数 `uint32_t` 后，低 24 位 `[23:0]` 恰好依次存放 `R, G, B`，最高 8 位 `[31:24]` 存放 `A`。因此只需执行一条 32 位异或指令 `px ^ 0x00ffffffu`，就能在单周期内同时翻转 `R, G, B` 三个通道并原样保留 `A` 通道，连同第 4 字节整字对齐写回，彻底消除字节级部分写掩码：

```cuda
// 32 位精简下标直接读取 uint4，单指令异或翻转 RGB 三通道后原地合并写回命中 L2 缓存行
const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
if (idx < num_v4) {
    uint4 v = __ldg(img4 + idx);
    v.x ^= 0x00ffffffu;
    v.y ^= 0x00ffffffu;
    v.z ^= 0x00ffffffu;
    v.w ^= 0x00ffffffu;
    img4[idx] = v;
}
```

- **零分支分块 `uint4` 32 位下标快路径与原地写回**：当图像首地址满足 16 字节对齐且像素总数为 4 的倍数时，直接进入仅含 `(img4, num_v4)` 两个参数的 32 位下标核函数，省去 64 位 `size_t` 寄存器对、分块条件分支与尾部余数判断；同时因为同一地址刚刚完成读取并驻留在二级缓存中，直接采用 128 位合并写回原地命中缓存行，把单像素 6 条字节级读写压缩为每 4 像素仅 1 读 1 写两条 128 位宽指令。
- **尾部像素与任意指针偏移分级兜底**：像素总数模 4 余下的 `1 ~ 3` 个尾部像素由带收尾核函数的首块以 32 位整字异或补齐；4 字节对齐与任意字节偏移指针也分别提供整字异或核函数与单字节异或兜底路径。

在官方性能评测规模 `width = 4,096, height = 5,120`（`80.00 MiB` 图像缓冲，约 `167.77 MB` 总读写流量）下（每次计时前刷空 `16 MiB` L2 缓存，取 30 轮正反交替配对中位数）：逐通道字节基线耗时 `0.5931 ms`，`uint4` 掩码异或优化版降至 **`0.5916 ms`**（等效读写带宽 **`283.57 GB/s`**）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`0.71 ms`**，位列 **第 91.9 百分位**。

完整代码：[逐通道字节基线](../../solutions/elementwise/color-inversion-baseline.cu) · [`uint4` 掩码异或流式优化](../../solutions/elementwise/color-inversion-opt.cu)
