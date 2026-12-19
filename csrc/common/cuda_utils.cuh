#pragma once

#include "vmm_arena.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudesign {

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error at %s:%d: code %d\n", __FILE__,      \
                    __LINE__, static_cast<int>(st__));                         \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Simple 16-byte aligned flat GPU weight slab loaded from binary pack file.
// File format ("CUDW" v1):
//   [4B magic "CUDW"][u32 version=1][u32 num_tensors][u32 reserved=0]
//   Repeat num_tensors times:
//     [u32 name_len][name bytes][u32 ndim][i64 shape[ndim]][u32 dtype (0=f32,1=bf16,2=f16,3=i32,4=i64)][u64 offset_bytes][u64 nbytes]
//   [raw aligned data slab starting at data_offset]
struct TensorView {
    std::string name;
    std::vector<int64_t> shape;
    uint32_t dtype = 0; // 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    void* d_ptr = nullptr;
    void* d_ptr_bf16 = nullptr;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }

    const float* f32() const { return reinterpret_cast<const float*>(d_ptr); }
    const int32_t* i32() const { return reinterpret_cast<const int32_t*>(d_ptr); }
};

__global__ inline void slab_f32_to_bf16_kernel(const float* __restrict__ src,
                                               __nv_bfloat16* __restrict__ dst,
                                               size_t n) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst + base);
        d2[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
        d2[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

class WeightSlab {
public:
    WeightSlab() = default;
    ~WeightSlab() { release(); }

    WeightSlab(const WeightSlab&) = delete;
    WeightSlab& operator=(const WeightSlab&) = delete;

    void release() {
        if (d_slab_) {
            cudaFree(d_slab_);
            d_slab_ = nullptr;
        }
        if (d_bf16_slab_) {
            cudaFree(d_bf16_slab_);
            d_bf16_slab_ = nullptr;
        }
        slab_bytes_ = 0;
        bf16_bytes_ = 0;
        bf16_only_2d_ = false;
        tensors_.clear();
    }

    void load(const std::string& path, cudaStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("Failed to open weight pack: " + path);
        }
        std::streamoff file_size_off = f.tellg();
        if (file_size_off < 24) {
            throw std::runtime_error("Weight pack too small or unreadable: " + path);
        }
        uint64_t file_size = static_cast<uint64_t>(file_size_off);
        f.seekg(0, std::ios::beg);

        char magic[4];
        f.read(magic, 4);
        if (!f || std::string(magic, 4) != "CUDW") {
            throw std::runtime_error("Invalid weight pack magic in: " + path);
        }
        uint32_t version = 0, num_tensors = 0, reserved = 0;
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&num_tensors), 4);
        f.read(reinterpret_cast<char*>(&reserved), 4);
        if (!f || version != 1 || num_tensors > 1000000u) {
            throw std::runtime_error("Unsupported or invalid weight pack header in: " + path);
        }

        std::vector<TensorView> entries(num_tensors);
        uint64_t max_end = 0;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            uint32_t name_len = 0;
            f.read(reinterpret_cast<char*>(&name_len), 4);
            if (!f || name_len > 4096u) {
                throw std::runtime_error("Invalid tensor name length in: " + path);
            }
            entries[i].name.resize(name_len);
            f.read(entries[i].name.data(), name_len);
            uint32_t ndim = 0;
            f.read(reinterpret_cast<char*>(&ndim), 4);
            if (!f || ndim > 16u) {
                throw std::runtime_error("Invalid tensor ndim in: " + path);
            }
            entries[i].shape.resize(ndim);
            if (ndim > 0) {
                f.read(reinterpret_cast<char*>(entries[i].shape.data()),
                       static_cast<std::streamsize>(static_cast<size_t>(ndim) * sizeof(int64_t)));
            }
            f.read(reinterpret_cast<char*>(&entries[i].dtype), 4);
            f.read(reinterpret_cast<char*>(&entries[i].offset), 8);
            f.read(reinterpret_cast<char*>(&entries[i].nbytes), 8);
            if (!f || entries[i].offset > file_size || entries[i].nbytes > file_size - entries[i].offset) {
                throw std::runtime_error("Tensor offset/size out of bounds in: " + path);
            }
            uint64_t end = entries[i].offset + entries[i].nbytes;
            if (end > max_end) max_end = end;
        }

        uint64_t data_offset = 0;
        f.read(reinterpret_cast<char*>(&data_offset), 8);
        if (!f || max_end == 0 || data_offset > file_size || max_end > file_size - data_offset) {
            throw std::runtime_error("Invalid weight pack data slab bounds in: " + path);
        }
        f.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);

        std::vector<uint8_t> host_buf(max_end);
        f.read(reinterpret_cast<char*>(host_buf.data()), static_cast<std::streamsize>(max_end));
        if (!f) {
            throw std::runtime_error("Truncated weight pack data in: " + path);
        }

        slab_bytes_ = max_end;
        CUDA_CHECK(cudaMalloc(&d_slab_, slab_bytes_));
        if (stream) {
            CUDA_CHECK(cudaMemcpyAsync(d_slab_, host_buf.data(), slab_bytes_, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaMemcpy(d_slab_, host_buf.data(), slab_bytes_, cudaMemcpyHostToDevice));
        }

        auto* base = reinterpret_cast<uint8_t*>(d_slab_);
        for (auto& e : entries) {
            e.d_ptr = base + e.offset;
            tensors_[e.name] = e;
        }
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in weight slab: " + name);
        }
        return it->second;
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const float* f32(const std::string& name) const { return get(name).f32(); }
    const __nv_bfloat16* bf16(const std::string& name) const {
        const auto& tv = get(name);
        if (!d_bf16_slab_) {
            throw std::runtime_error("WeightSlab::bf16 called without BF16 slab initialized for: " + name);
        }
        if (bf16_only_2d_) {
            if (!tv.d_ptr_bf16) {
                throw std::runtime_error("Tensor not stored in BF16 slab: " + name);
            }
            return reinterpret_cast<const __nv_bfloat16*>(tv.d_ptr_bf16);
        }
        return reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const uint8_t*>(d_bf16_slab_) + (tv.offset / 2));
    }
    const float* raw_f32_base() const { return reinterpret_cast<const float*>(d_slab_); }
    size_t raw_f32_count() const { return slab_bytes_ / sizeof(float); }
    const __nv_bfloat16* raw_bf16_base() const { return reinterpret_cast<const __nv_bfloat16*>(d_bf16_slab_); }
    bool has_bf16() const { return d_bf16_slab_ != nullptr; }

    // Build contiguous BF16 shadow of FP32 slab on GPU (keeps original FP32 slab intact; 1-cycle pointer map)
    void build_bf16_shadow(cudaStream_t stream = nullptr) {
        if (!d_slab_ || slab_bytes_ == 0) return;
        if (d_bf16_slab_) return;
        size_t n_f32 = slab_bytes_ / sizeof(float);
        bf16_bytes_ = n_f32 * sizeof(__nv_bfloat16);
        bf16_only_2d_ = false;
        CUDA_CHECK(cudaMalloc(&d_bf16_slab_, bf16_bytes_));
        size_t n4 = (n_f32 + 3) / 4;
        slab_f32_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(d_slab_),
            reinterpret_cast<__nv_bfloat16*>(d_bf16_slab_),
            n_f32);
        CUDA_CHECK(cudaGetLastError());
        if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
        else CUDA_CHECK(cudaDeviceSynchronize());
    }

    uint64_t total_bytes() const { return slab_bytes_ + bf16_bytes_; }
    size_t num_tensors() const { return tensors_.size(); }

private:
    void* d_slab_ = nullptr;
    void* d_bf16_slab_ = nullptr;
    uint64_t slab_bytes_ = 0;
    uint64_t bf16_bytes_ = 0;
    bool bf16_only_2d_ = false;
    std::unordered_map<std::string, TensorView> tensors_;
};

// Virtualized bump-pointer GPU scratch arena (2 MiB CUDA VMM pages, 256-byte alignment,
// non-relocating base pointer for CUDA Graph longevity, with automatic cudaMalloc fallback).
using DeviceArena = VmmArena;

struct ArenaScope {
    DeviceArena& arena;
    size_t saved;
    explicit ArenaScope(DeviceArena& a) : arena(a), saved(a.used()) {}
    ~ArenaScope() { arena.set_used(saved); }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&&) = delete;
    ArenaScope& operator=(ArenaScope&&) = delete;
};

struct StreamCaptureGuard {
    cudaStream_t stream;
    bool active = false;
    explicit StreamCaptureGuard(cudaStream_t s) : stream(s) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        active = true;
    }
    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard(StreamCaptureGuard&&) = delete;
    StreamCaptureGuard& operator=(StreamCaptureGuard&&) = delete;
    void end(cudaGraph_t* out_graph) {
        if (active) {
            active = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, out_graph));
        }
    }
    ~StreamCaptureGuard() {
        if (active) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
        }
    }
};

// Row-major FP32 GEMM wrapper: C[M, N] = alpha * A[M, K] @ B^T[K, N] + beta * C[M, N]
// where A is [M, K] row-major, B is [N, K] row-major (PyTorch Linear weight layout!).
// Uses exact FP32 (CUBLAS_PEDANTIC_MATH / CUBLAS_COMPUTE_32F) for lossless oracle parity.
inline void gemm_nn_t_f32(
    cublasHandle_t handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) {
    // Column-major view: C^T[N, M] = B[K, N]^T @ A[K, M]
    // Since B is [N, K] row-major, in col-major B_cm is [K, N], so B_cm^T is [N, K].
    // A is [M, K] row-major, so in col-major A_cm is [K, M].
    // C is [M, N] row-major, so in col-major C_cm is [N, M].
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_32F, ldb,
        A, CUDA_R_32F, lda,
        &beta,
        C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));
}

// Row-major FP32 GEMM: C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C[M, N]
inline void gemm_nn_f32(
    cublasHandle_t handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) {
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_32F, ldb,
        A, CUDA_R_32F, lda,
        &beta,
        C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));
}

// Common elementwise & normalization kernels
__device__ __forceinline__ float gelu_exact(float x) {
    // Matches torch.nn.GELU(approximate='none')
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ inline void add_bias_gelu_kernel(float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        float v = x[idx] + (bias ? bias[c] : 0.0f);
        x[idx] = gelu_exact(v);
    }
}

__global__ inline void add_bias_kernel(float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        x[idx] += bias[c];
    }
}

// Exact FP32 LayerNorm over the last dimension D (one block per row, D <= 1024).
__global__ inline void layernorm_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta,
                                            float* __restrict__ y,
                                            int rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;

    extern __shared__ float smem[];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += xr[i];
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean = smem[0] / static_cast<float>(D);
    __syncthreads();

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        var_sum += d * d;
    }
    smem[threadIdx.x] = var_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / static_cast<float>(D) + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = v;
    }
}

// Residual + LayerNorm + optional row mask: y[r, c] = mask[r] * LN(a[r, c] + b[r, c])
__global__ inline void residual_layernorm_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ row_mask,
    float* __restrict__ y,
    int rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* ar = a + static_cast<size_t>(row) * D;
    const float* br = b + static_cast<size_t>(row) * D;
    float* yr = y + static_cast<size_t>(row) * D;

    extern __shared__ float smem[];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += ar[i] + br[i];
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean = smem[0] / static_cast<float>(D);
    __syncthreads();

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = (ar[i] + br[i]) - mean;
        var_sum += d * d;
    }
    smem[threadIdx.x] = var_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    float m = row_mask ? row_mask[row] : 1.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = ((ar[i] + br[i]) - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = m * v;
    }
}

inline void launch_layernorm_f32(const float* x, const float* gamma, const float* beta,
                                 float* y, int rows, int D, float eps, cudaStream_t stream) {
    int threads = 128;
    while (threads < D && threads < 512) threads <<= 1;
    layernorm_f32_kernel<<<rows, threads, threads * sizeof(float), stream>>>(
        x, gamma, beta, y, rows, D, eps);
}

inline void launch_residual_layernorm_f32(const float* a, const float* b,
                                          const float* gamma, const float* beta,
                                          const float* row_mask, float* y,
                                          int rows, int D, float eps, cudaStream_t stream) {
    int threads = 128;
    while (threads < D && threads < 512) threads <<= 1;
    residual_layernorm_f32_kernel<<<rows, threads, threads * sizeof(float), stream>>>(
        a, b, gamma, beta, row_mask, y, rows, D, eps);
}

} // namespace cudesign
