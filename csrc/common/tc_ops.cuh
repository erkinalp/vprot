#pragma once

#include "cuda_utils.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace cudesign {

// ============================================================================
// Shared BF16 Tensor Core & Fused Epilogue Kernels (sm_80 / sm_89 / sm_90 / sm_120+)
// ============================================================================

__global__ inline void cast_f32_to_bf16_vec4_kernel(const float* __restrict__ src,
                                                    __nv_bfloat16* __restrict__ dst,
                                                    size_t n) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
        __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst + base);
        d2[0] = lo;
        d2[1] = hi;
    } else {
        for (size_t i = base; i < n; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

__global__ inline void cast_f32_to_bf16_scalar_kernel(const float* __restrict__ src,
                                                      __nv_bfloat16* __restrict__ dst,
                                                      size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

inline void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst,
                                    size_t n, cudaStream_t stream) {
    if (n == 0) return;
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                   ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0);
    if (aligned) {
        size_t n4 = (n + 3) / 4;
        cast_f32_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n);
    } else {
        cast_f32_to_bf16_scalar_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
    }
}

__global__ inline void cast_bf16_to_f32_vec4_kernel(const __nv_bfloat16* __restrict__ src,
                                                    float* __restrict__ dst,
                                                    size_t n) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base + 3 < n) {
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(src + base);
        float2 lo = __bfloat1622float2(s2[0]);
        float2 hi = __bfloat1622float2(s2[1]);
        reinterpret_cast<float4*>(dst)[idx4] = make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        for (size_t i = base; i < n; ++i) {
            dst[i] = __bfloat162float(src[i]);
        }
    }
}

__global__ inline void cast_bf16_to_f32_scalar_kernel(const __nv_bfloat16* __restrict__ src,
                                                      float* __restrict__ dst,
                                                      size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

inline void launch_cast_bf16_to_f32(const __nv_bfloat16* src, float* dst,
                                    size_t n, cudaStream_t stream) {
    if (n == 0) return;
    bool aligned = ((reinterpret_cast<uintptr_t>(src) & 3u) == 0) &&
                   ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (aligned) {
        size_t n4 = (n + 3) / 4;
        cast_bf16_to_f32_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n);
    } else {
        cast_bf16_to_f32_scalar_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
    }
}

// Fused FP32-compute LayerNorm -> BF16 output (eliminates intermediate FP32 buffer + cast pass)
__global__ inline void layernorm_f32_to_bf16_kernel(const float* __restrict__ X,
                                                    const float* __restrict__ W,
                                                    const float* __restrict__ B,
                                                    __nv_bfloat16* __restrict__ Y_bf16,
                                                    int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    __nv_bfloat16* yr = Y_bf16 + static_cast<size_t>(r) * C;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(C);
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = __float2bfloat16_rn(v);
    }
}

inline void launch_layernorm_to_bf16(const float* X, const float* W, const float* B,
                                     __nv_bfloat16* Y_bf16, int rows, int C,
                                     float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_f32_to_bf16_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y_bf16, rows, C, eps);
}

// Fused SiLU(a) * b -> BF16 (BoltzGen Transition)
__global__ inline void silu_mul_to_bf16_kernel(const float* __restrict__ a,
                                               const float* __restrict__ b,
                                               __nv_bfloat16* __restrict__ out,
                                               size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float x = a[idx];
        float sx = x / (1.0f + expf(-x));
        out[idx] = __float2bfloat16_rn(sx * b[idx]);
    }
}

// Fused SwiGLU(sw_in[M, 2H]) * ab_in[M, H] -> BF16 (BoltzGen ConditionedTransitionBlock)
__global__ inline void swiglu_mul_to_bf16_kernel(const float* __restrict__ sw_in,
                                                 const float* __restrict__ ab_in,
                                                 __nv_bfloat16* __restrict__ out,
                                                 size_t M, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        float x = sw_in[r * static_cast<size_t>(2 * H) + c];
        float g = sw_in[r * static_cast<size_t>(2 * H) + H + c];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn((silu_g * x) * ab_in[idx]);
    }
}

// Fused AdaLN combine -> BF16 (optional broadcast over cond_stride > 0 for batched EDM)
__global__ inline void adaln_combine_to_bf16_kernel(const float* __restrict__ a_norm,
                                                    const float* __restrict__ scale_lin,
                                                    const float* __restrict__ bias_lin,
                                                    __nv_bfloat16* __restrict__ out,
                                                    size_t total,
                                                    size_t cond_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t ci = (cond_stride > 0) ? (idx % cond_stride) : idx;
        float sig = 1.0f / (1.0f + expf(-scale_lin[ci]));
        out[idx] = __float2bfloat16_rn(sig * a_norm[idx] + bias_lin[ci]);
    }
}

// Single-pass fused LayerNorm(a) * sigmoid(s_scale) + s_bias -> BF16 (eliminates a_norm HBM buffer!)
__global__ inline void layernorm_adaln_to_bf16_kernel(const float* __restrict__ a,
                                                      const float* __restrict__ s_scale,
                                                      const float* __restrict__ s_bias,
                                                      __nv_bfloat16* __restrict__ out,
                                                      int rows, int C, int cond_rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* ar = a + static_cast<size_t>(r) * C;
    int cr = (cond_rows > 0 && cond_rows < rows) ? (r % cond_rows) : r;
    const float* sc_r = s_scale + static_cast<size_t>(cr) * C;
    const float* bi_r = s_bias + static_cast<size_t>(cr) * C;
    __nv_bfloat16* orow = out + static_cast<size_t>(r) * C;

    __shared__ float s_sum[8];
    __shared__ float s_mean, s_inv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += ar[c];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_sum[w];
        s_mean = tot / static_cast<float>(C);
    }
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float d = ar[c] - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if (lane == 0) s_sum[wid] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_sum[w];
        s_inv = rsqrtf(tot / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (int c = tid; c < C; c += blockDim.x) {
        float an = (ar[c] - mean) * inv;
        float sig = 1.0f / (1.0f + expf(-sc_r[c]));
        orow[c] = __float2bfloat16_rn(sig * an + bi_r[c]);
    }
}

inline void launch_layernorm_adaln_to_bf16(const float* a, const float* s_scale, const float* s_bias,
                                           __nv_bfloat16* out, int rows, int C, int cond_rows,
                                           float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_adaln_to_bf16_kernel<<<rows, threads, 0, stream>>>(a, s_scale, s_bias, out, rows, C, cond_rows, eps);
}

// Fused add_bias + ReLU -> BF16 (RFantibody FFN / SE3 RadialMLP)
__global__ inline void add_bias_relu_to_bf16_kernel(const float* __restrict__ x,
                                                    const float* __restrict__ bias,
                                                    __nv_bfloat16* __restrict__ out,
                                                    size_t rows, int cols) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(cols);
    if (idx < total) {
        float v = x[idx] + (bias ? bias[idx % cols] : 0.0f);
        out[idx] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
    }
}

// Fused LayerNorm + ReLU -> BF16 (SE3 RadialMLP: Linear -> LN -> ReLU -> BF16 Linear!)
__global__ inline void layernorm_relu_to_bf16_kernel(const float* __restrict__ X,
                                                     const float* __restrict__ W,
                                                     const float* __restrict__ B,
                                                     __nv_bfloat16* __restrict__ Y_bf16,
                                                     int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    __nv_bfloat16* yr = Y_bf16 + static_cast<size_t>(r) * C;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        sum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) smem[0] = sum / static_cast<float>(C);
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if (lane == 0) smem[wid] = vsum;
    __syncthreads();
    if (wid == 0) {
        vsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
        if (lane == 0) smem[0] = rsqrtf(vsum / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (W) v *= W[i];
        if (B) v += B[i];
        yr[i] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
    }
}

inline void launch_layernorm_relu_to_bf16(const float* X, const float* W, const float* B,
                                          __nv_bfloat16* Y_bf16, int rows, int C,
                                          float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    layernorm_relu_to_bf16_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y_bf16, rows, C, eps);
}

__global__ inline void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ Y,
                                            const float* __restrict__ bias,
                                            size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] = __float2bfloat16_rn(__bfloat162float(Y[idx]) + bias[idx % N]);
    }
}

__global__ inline void add_bias_f32_tc_kernel(float* __restrict__ Y,
                                              const float* __restrict__ bias,
                                              size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] += bias[idx % N];
    }
}

// ============================================================================
// BF16 Tensor Core GEMMs (FP32 accumulation via CUBLAS_COMPUTE_32F)
// Row-major Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
// ============================================================================

inline void gemm_bf16_nn_t_f32out(cublasHandle_t cublas,
                                  int M, int N, int K,
                                  const __nv_bfloat16* X,
                                  const __nv_bfloat16* W,
                                  float* Y,
                                  float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline void gemm_bf16_nn_t_bf16out(cublasHandle_t cublas,
                                   int M, int N, int K,
                                   const __nv_bfloat16* X,
                                   const __nv_bfloat16* W,
                                   __nv_bfloat16* Y,
                                   float alpha = 1.0f, float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline void linear_bf16_f32out(cublasHandle_t cublas, cudaStream_t stream,
                               const __nv_bfloat16* X_bf16,
                               const __nv_bfloat16* W_bf16,
                               const float* bias_f32,
                               float* Y_f32,
                               int M, int N, int K,
                               float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_bf16_nn_t_f32out(cublas, M, N, K, X_bf16, W_bf16, Y_f32, 1.0f, beta);
    if (bias_f32) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_f32_tc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            Y_f32, bias_f32, static_cast<size_t>(M), N);
    }
}

inline void linear_bf16_bf16out(cublasHandle_t cublas, cudaStream_t stream,
                                const __nv_bfloat16* X_bf16,
                                const __nv_bfloat16* W_bf16,
                                const float* bias_f32,
                                __nv_bfloat16* Y_bf16,
                                int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_bf16_nn_t_bf16out(cublas, M, N, K, X_bf16, W_bf16, Y_bf16, 1.0f, 0.0f);
    if (bias_f32) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            Y_bf16, bias_f32, static_cast<size_t>(M), N);
    }
}

// Helper for FP32 X input -> temporary BF16 cast in arena -> BF16 TC GEMM -> FP32 Y
inline void linear_f32in_bf16tc_f32out(cublasHandle_t cublas, cudaStream_t stream,
                                       const float* X_f32,
                                       const __nv_bfloat16* W_bf16,
                                       const float* bias_f32,
                                       float* Y_f32,
                                       int M, int N, int K,
                                       DeviceArena& scratch,
                                       float beta = 0.0f) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    ArenaScope sc(scratch);
    size_t n_in = static_cast<size_t>(M) * static_cast<size_t>(K);
    __nv_bfloat16* X_bf16 = scratch.alloc<__nv_bfloat16>(n_in);
    launch_cast_f32_to_bf16(X_f32, X_bf16, n_in, stream);
    linear_bf16_f32out(cublas, stream, X_bf16, W_bf16, bias_f32, Y_f32, M, N, K, beta);
}

// ============================================================================
// BF16 Shadow Registry for Zero-Boilerplate Pointer Mapping
// ============================================================================
struct BF16Shadow {
    const float* f32_base = nullptr;
    size_t f32_count = 0;
    const __nv_bfloat16* bf16_base = nullptr;

    bool active() const { return bf16_base != nullptr && f32_base != nullptr; }

    const __nv_bfloat16* map(const float* p) const {
        if (p == nullptr) return nullptr;
        if (!active()) {
            throw std::runtime_error("BF16Shadow::map called while BF16 shadow slab is inactive");
        }
        uintptr_t pa = reinterpret_cast<uintptr_t>(p);
        uintptr_t base = reinterpret_cast<uintptr_t>(f32_base);
        if (pa < base) {
            throw std::runtime_error("BF16Shadow::map pointer precedes FP32 weight slab");
        }
        uintptr_t byte_off = pa - base;
        if ((byte_off % sizeof(float)) != 0 || (byte_off / sizeof(float)) >= f32_count) {
            throw std::runtime_error("BF16Shadow::map pointer outside/misaligned in FP32 weight slab");
        }
        return bf16_base + (byte_off / sizeof(float));
    }
};

} // namespace cudesign
