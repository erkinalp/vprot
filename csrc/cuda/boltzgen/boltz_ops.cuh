#pragma once

#include "cuda_utils.cuh"
#include "flash_pair_attn.cuh"
#include "fp8_gemm.cuh"
#include "op_profiler.cuh"
#include "tc_ops.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace cudesign {
namespace boltzgen {

static constexpr float kBoltzLnEps = 1e-5f;
static constexpr float kBoltzBnEps = 1e-5f;

// ============================================================================
// Core Elementwise, Normalization, Linear, AdaLN, SwiGLU, Attention Ops (FP32)
// ============================================================================

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K,
                       float beta = 0.0f);

__global__ inline void add_bias_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] += bias[idx % N];
    }
}

__global__ inline void add_bias_relu_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float v = Y[idx] + (bias ? bias[idx % N] : 0.0f);
        Y[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void add_bias_gelu_kernel(float* Y, const float* bias, size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        float x = Y[idx] + (bias ? bias[idx % N] : 0.0f);
        // Exact PyTorch nn.GELU(approximate='none')
        Y[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    }
}

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    float alpha = 1.0f;
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major Y^T[N, M] = W^T[N, K]^T @ X^T[K, M]
    CUBLAS_CHECK(cublasSgemm(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, W, K, X, K, &beta, Y, N));
    if (bias) {
        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
    }
}

inline void linear_relu_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const float* X, const float* W, const float* bias,
                            float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, W, K, X, K, &beta, Y, N));
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    add_bias_relu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
}

inline void linear_gelu_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const float* X, const float* W, const float* bias,
                            float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, W, K, X, K, &beta, Y, N));
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    add_bias_gelu_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, bias, static_cast<size_t>(M), N);
}

// LayerNorm over last dim C (supports affine, weight-only, and non-affine modes)
__global__ inline void boltz_layernorm_kernel(const float* __restrict__ X,
                                              const float* __restrict__ W,
                                              const float* __restrict__ B,
                                              float* __restrict__ Y,
                                              int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    float* yr = Y + static_cast<size_t>(r) * C;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += xr[i];
    // Warp + block reduction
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
        yr[i] = v;
    }
}

inline void launch_layernorm_f32(const float* X, const float* W, const float* B,
                                 float* Y, int rows, int C, cudaStream_t stream,
                                 float eps = kBoltzLnEps) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    boltz_layernorm_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

// Frozen eval BatchNorm1d + residual add: dst[r, c] += (x[r, c] - mean[c]) / sqrt(var[c] + eps) * w[c] + b[c]
__global__ inline void batchnorm1d_eval_resadd_kernel(const float* __restrict__ X,
                                                      const float* __restrict__ W,
                                                      const float* __restrict__ B,
                                                      const float* __restrict__ running_mean,
                                                      const float* __restrict__ running_var,
                                                      float* __restrict__ dst,
                                                      size_t rows, int C, float eps) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(C);
    if (idx < total) {
        int c = static_cast<int>(idx % C);
        float inv_std = rsqrtf(running_var[c] + eps);
        float y = (X[idx] - running_mean[c]) * inv_std * W[c] + B[c];
        dst[idx] += y;
    }
}

inline void launch_batchnorm1d_eval_resadd(const float* X, const float* W, const float* B,
                                           const float* running_mean, const float* running_var,
                                           float* dst, int rows, int C, cudaStream_t stream,
                                           float eps = kBoltzBnEps) {
    if (rows <= 0 || C <= 0) return;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(C);
    batchnorm1d_eval_resadd_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        X, W, B, running_mean, running_var, dst, static_cast<size_t>(rows), C, eps);
}

__global__ inline void adaln_combine_kernel(const float* __restrict__ a_norm,
                                            const float* __restrict__ scale_lin,
                                            const float* __restrict__ bias_lin,
                                            float* __restrict__ out,
                                            size_t total,
                                            size_t cond_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t ci = (cond_stride > 0) ? (idx % cond_stride) : idx;
        float sig = 1.0f / (1.0f + expf(-scale_lin[ci]));
        out[idx] = sig * a_norm[idx] + bias_lin[ci];
    }
}

__global__ inline void swiglu_mul_kernel(const float* __restrict__ sw_in, // [M, 2*H]
                                         const float* __restrict__ ab_in, // [M, H]
                                         float* __restrict__ out,         // [M, H]
                                         size_t M, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        // Exact match to boltzgen/model/modules/utils.py:SwiGLU:
        //   x, gates = x.chunk(2, dim=-1); return F.silu(gates) * x
        float x = sw_in[r * static_cast<size_t>(2 * H) + c];
        float g = sw_in[r * static_cast<size_t>(2 * H) + H + c];
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = (silu_g * x) * ab_in[idx];
    }
}

__global__ inline void sigmoid_gate_resadd_kernel(float* __restrict__ a,
                                                  const float* __restrict__ proj_s,
                                                  const float* __restrict__ delta,
                                                  size_t total,
                                                  size_t cond_stride = 0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t ci = (cond_stride > 0) ? (idx % cond_stride) : idx;
        float g = 1.0f / (1.0f + expf(-proj_s[ci]));
        a[idx] += g * delta[idx];
    }
}

__global__ inline void sigmoid_mul_inplace_kernel(float* __restrict__ o,
                                                  const float* __restrict__ g_lin,
                                                  size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float g = 1.0f / (1.0f + expf(-g_lin[idx]));
        o[idx] *= g;
    }
}

__global__ inline void add_inplace_kernel(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] += src[idx];
}

// ============================================================================
// Exact FP32 Multi-Head Attention with Pair Bias (Windowed or Dense)
//   Q: [B, Q_len, H, hd]
//   K: [B, K_len, H, hd]
//   V: [B, K_len, H, hd]
//   bias: [B, Q_len, K_len, num_layers * H] (sliced at layer_idx * H)
//   mask: [B, K_len] (1.0 = valid, 0.0 = masked -> -1e6)
//   Out: [B, Q_len, H, hd]
// ============================================================================
__global__ inline void attn_pair_bias_f32_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ bias,
    const float* __restrict__ mask,
    float* __restrict__ O,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off, float inf_val,
    int bias_batch_mod = 0) {
    int q_global = blockIdx.x; // 0 .. B * Q_len - 1
    int h = blockIdx.y;        // 0 .. H - 1
    int b = q_global / Q_len;
    if (b >= B || h >= H) return;
    int q_local = q_global - b * Q_len;
    int b_bias = (bias_batch_mod > 0) ? (b % bias_batch_mod) : b;
    size_t q_bias = static_cast<size_t>(b_bias) * Q_len + q_local;

    int D = H * hd;
    const float* q_vec = Q + (static_cast<size_t>(q_global) * D) + h * hd;
    const float* k_base = K + static_cast<size_t>(b) * K_len * D + h * hd;
    const float* v_base = V + static_cast<size_t>(b) * K_len * D + h * hd;
    const float* m_base = mask ? (mask + static_cast<size_t>(b_bias) * K_len) : nullptr;
    const float* bias_row = bias
        ? (bias + (q_bias * K_len) * bias_stride_h + bias_head_off + h)
        : nullptr;

    float scale = rsqrtf(static_cast<float>(hd));

    // Online softmax over K_len in FP32 (threads parallelize across hd!)
    extern __shared__ float smem[];
    float* s_q = smem;               // [hd]
    float* s_acc = smem + hd;        // [hd]
    float* s_red = smem + 2 * hd;    // [blockDim.x]

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        s_q[d] = q_vec[d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int kj = 0; kj < K_len; ++kj) {
        const float* k_vec = k_base + static_cast<size_t>(kj) * D;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            dot += s_q[d] * k_vec[d];
        }
        s_red[threadIdx.x] = dot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
            __syncthreads();
        }
        float score = s_red[0] * scale;
        if (bias_row) score += bias_row[static_cast<size_t>(kj) * bias_stride_h];
        if (m_base) score += (1.0f - m_base[kj]) * (-inf_val);

        float m_new = fmaxf(m_max, score);
        float alpha = (kj == 0) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float* v_vec = v_base + static_cast<size_t>(kj) * D;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            s_acc[d] = s_acc[d] * alpha + p * v_vec[d];
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* o_vec = O + (static_cast<size_t>(q_global) * D) + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        o_vec[d] = s_acc[d] * inv_l;
    }
}

inline void launch_attn_pair_bias_f32(
    const float* Q, const float* K, const float* V,
    const float* bias, const float* mask, float* O,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    cudaStream_t stream, float inf_val = 1e6f, int bias_batch_mod = 0) {
    dim3 grid(B * Q_len, H);
    int threads = (hd <= 32) ? 32 : 64; // power of 2 >= hd (hd is 24, 32, or 48)
    size_t smem_bytes = static_cast<size_t>(2 * hd + threads) * sizeof(float);
    attn_pair_bias_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        Q, K, V, bias, mask, O, B, Q_len, K_len, H, hd, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);
}

// ============================================================================
// Structured Weight Views for DiffusionTransformerLayer (reused by Atom & Token)
// ============================================================================
struct AdaLNWeights {
    const float* s_norm_w = nullptr;   // [D_cond] (no bias!)
    const float* s_scale_w = nullptr;  // [D, D_cond]
    const float* s_scale_b = nullptr;  // [D]
    const float* s_bias_w = nullptr;   // [D, D_cond] (no bias!)
};

struct ConditionedTransitionWeights {
    AdaLNWeights adaln;
    const float* swish_gate_w = nullptr; // [2 * H_inner, D]
    const float* a_to_b_w = nullptr;     // [H_inner, D]
    const float* b_to_a_w = nullptr;     // [D, H_inner]
    const float* out_proj_w = nullptr;   // [D, D_cond]
    const float* out_proj_b = nullptr;   // [D]
};

struct DiffTransformerLayerWeights {
    AdaLNWeights adaln;
    const float* proj_q_w = nullptr;   // [D, D]
    const float* proj_q_b = nullptr;   // [D]
    const float* proj_k_w = nullptr;   // [D, D]
    const float* proj_v_w = nullptr;   // [D, D]
    const float* proj_g_w = nullptr;   // [D, D]
    const float* proj_o_w = nullptr;   // [D, D]
    const float* out_proj_w = nullptr; // [D, D_cond]
    const float* out_proj_b = nullptr; // [D]
    ConditionedTransitionWeights transition;
};

inline void run_adaln_f32(cublasHandle_t cublas, cudaStream_t stream,
                          const float* a, const float* s,
                          const AdaLNWeights& w, float* out,
                          int rows, int D, int D_cond, DeviceArena& scratch,
                          int cond_rows = 0) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    float* a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* s_norm = scratch.alloc<float>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_f32(a, nullptr, nullptr, a_norm, rows, D, stream);
    launch_layernorm_f32(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, stream);
    linear_f32(cublas, stream, s_norm, w.s_scale_w, w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_f32(cublas, stream, s_norm, w.s_bias_w, nullptr, s_bias, s_rows, D, D_cond);

    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    adaln_combine_kernel<<<(total + 255) / 256, 256, 0, stream>>>(a_norm, s_scale, s_bias, out, total, cstride);
}

inline void run_conditioned_transition_resadd_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s,
    const ConditionedTransitionWeights& w,
    int rows, int D, int D_cond, int expansion_factor, DeviceArena& scratch,
    int cond_rows = 0) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H_inner = D * expansion_factor;
    float* a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    run_adaln_f32(cublas, stream, a, s, w.adaln, a_mod, rows, D, D_cond, scratch, s_rows);

    float* sw_lin = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_inner));
    float* ab_lin = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    float* b_mid = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    float* gate_lin = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    linear_f32(cublas, stream, a_mod, w.swish_gate_w, nullptr, sw_lin, rows, 2 * H_inner, D);
    linear_f32(cublas, stream, a_mod, w.a_to_b_w, nullptr, ab_lin, rows, H_inner, D);
    size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
    swiglu_mul_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(sw_lin, ab_lin, b_mid, static_cast<size_t>(rows), H_inner);

    linear_f32(cublas, stream, b_mid, w.b_to_a_w, nullptr, b_out, rows, D, H_inner);
    linear_f32(cublas, stream, s, w.out_proj_w, w.out_proj_b, gate_lin, s_rows, D, D_cond);
    size_t total_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    sigmoid_gate_resadd_kernel<<<(total_d + 255) / 256, 256, 0, stream>>>(a, gate_lin, b_out, total_d, cstride);
}

// Gather windowed keys [B_samp, K_win, 128, D] from flat [B_samp, M, D] with exact src = 32*k - 48 + j
__global__ inline void gather_atom_keys_batched_kernel(const float* __restrict__ src_arr,
                                                       float* __restrict__ dst_arr,
                                                       int B_samp, int K_win, int M, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    dst_arr[idx] = (src >= 0 && src < M)
        ? src_arr[(static_cast<size_t>(bs) * M + src) * D + d]
        : 0.0f;
}

inline void launch_gather_atom_keys(const float* src, float* dst, int K_win, int M, int D, cudaStream_t stream,
                                    int B_samp = 1) {
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (total == 0) return;
    gather_atom_keys_batched_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, dst, B_samp, K_win, M, D);
}

inline void run_diff_transformer_layer_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a,              // [B_samp * B_win * Q_len, D] (in/out)
    const float* s,        // [B_win * Q_len, D_cond] (shared across B_samp!)
    const float* bias,     // [B_win, Q_len, K_len, bias_stride_h]
    const float* mask_k,   // [B_win, K_len] (already gathered if windowed!)
    const DiffTransformerLayerWeights& w,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys, // if true: Q_len=32, K_len=128, gather k_in per sample from [B_samp, B_win*32, D]
    DeviceArena& scratch,
    int B_samp = 1) {
    ArenaScope scope(scratch);
    int base_rows_q = B_win * Q_len;
    int rows_q = B_samp * base_rows_q;
    int rows_k = B_samp * B_win * K_len;
    int hd = D / num_heads;

    {
        ArenaScope s_attn(scratch);
        float* b_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        run_adaln_f32(cublas, stream, a, s, w.adaln, b_mod, rows_q, D, D_cond, scratch, base_rows_q);

        const float* k_in = b_mod;
        if (windowed_atom_keys) {
            float* k_gath = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
            launch_gather_atom_keys(b_mod, k_gath, B_win, base_rows_q, D, stream, B_samp);
            k_in = k_gath;
        }

        float* Q = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* K = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        float* V = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* O = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        float* out_gate = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);

        linear_f32(cublas, stream, b_mod, w.proj_q_w, w.proj_q_b, Q, rows_q, D, D);
        linear_f32(cublas, stream, k_in, w.proj_k_w, nullptr, K, rows_k, D, D);
        linear_f32(cublas, stream, k_in, w.proj_v_w, nullptr, V, rows_k, D, D);
        linear_f32(cublas, stream, b_mod, w.proj_g_w, nullptr, G, rows_q, D, D);

        launch_attn_pair_bias_f32(Q, K, V, bias, mask_k, O, B_samp * B_win, Q_len, K_len, num_heads, hd,
                                  bias_stride_h, bias_head_off, stream, 1e6f, (B_samp > 1) ? B_win : 0);

        size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
        sigmoid_mul_inplace_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(O, G, total_q);
        linear_f32(cublas, stream, O, w.proj_o_w, nullptr, O_proj, rows_q, D, D);
        linear_f32(cublas, stream, s, w.out_proj_w, w.out_proj_b, out_gate, base_rows_q, D, D_cond);
        sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
    }

    run_conditioned_transition_resadd_f32(cublas, stream, a, s, w.transition, rows_q, D, D_cond, 2, scratch, base_rows_q);
}

inline DiffTransformerLayerWeights bind_diff_transformer_layer(const WeightSlab& slab, const std::string& pfx) {
    DiffTransformerLayerWeights w;
    w.adaln.s_norm_w = slab.f32(pfx + "adaln.s_norm.weight");
    w.adaln.s_scale_w = slab.f32(pfx + "adaln.s_scale.weight");
    w.adaln.s_scale_b = slab.f32(pfx + "adaln.s_scale.bias");
    w.adaln.s_bias_w = slab.f32(pfx + "adaln.s_bias.weight");
    w.proj_q_w = slab.f32(pfx + "pair_bias_attn.proj_q.weight");
    w.proj_q_b = slab.f32(pfx + "pair_bias_attn.proj_q.bias");
    w.proj_k_w = slab.f32(pfx + "pair_bias_attn.proj_k.weight");
    w.proj_v_w = slab.f32(pfx + "pair_bias_attn.proj_v.weight");
    w.proj_g_w = slab.f32(pfx + "pair_bias_attn.proj_g.weight");
    w.proj_o_w = slab.f32(pfx + "pair_bias_attn.proj_o.weight");
    w.out_proj_w = slab.f32(pfx + "output_projection_linear.weight");
    w.out_proj_b = slab.f32(pfx + "output_projection_linear.bias");
    w.transition.adaln.s_norm_w = slab.f32(pfx + "transition.adaln.s_norm.weight");
    w.transition.adaln.s_scale_w = slab.f32(pfx + "transition.adaln.s_scale.weight");
    w.transition.adaln.s_scale_b = slab.f32(pfx + "transition.adaln.s_scale.bias");
    w.transition.adaln.s_bias_w = slab.f32(pfx + "transition.adaln.s_bias.weight");
    w.transition.swish_gate_w = slab.f32(pfx + "transition.swish_gate.0.weight");
    w.transition.a_to_b_w = slab.f32(pfx + "transition.a_to_b.weight");
    w.transition.b_to_a_w = slab.f32(pfx + "transition.b_to_a.weight");
    w.transition.out_proj_w = slab.f32(pfx + "transition.output_projection.0.weight");
    w.transition.out_proj_b = slab.f32(pfx + "transition.output_projection.0.bias");
    return w;
}

// ============================================================================
// BF16 Tensor Core Fast Path Ops (BoltzGen --fast: BF16 TC + FP32 residuals)
// ============================================================================

__global__ inline void gather_atom_keys_batched_bf16_kernel(const __nv_bfloat16* __restrict__ src_arr,
                                                            __nv_bfloat16* __restrict__ dst_arr,
                                                            int B_samp, int K_win, int M, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    dst_arr[idx] = (src >= 0 && src < M)
        ? src_arr[(static_cast<size_t>(bs) * M + src) * D + d]
        : __float2bfloat16_rn(0.0f);
}

inline void launch_gather_atom_keys_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                         int K_win, int M, int D, cudaStream_t stream,
                                         int B_samp = 1) {
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (total == 0) return;
    gather_atom_keys_batched_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, dst, B_samp, K_win, M, D);
}

__global__ inline void pack_bnhd_to_bhnd_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                                     __nv_bfloat16* __restrict__ dst,
                                                     int B, int L, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * H * L * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int l = static_cast<int>(tmp % L);
    tmp /= L;
    int h = static_cast<int>(tmp % H);
    int b = static_cast<int>(tmp / H);
    int D = H * hd;
    dst[idx] = src[(static_cast<size_t>(b) * L + l) * D + h * hd + d];
}

__global__ inline void pack_kv_bnhd_to_bhnd_bf16_kernel(const __nv_bfloat16* __restrict__ K_src,
                                                        const __nv_bfloat16* __restrict__ V_src,
                                                        __nv_bfloat16* __restrict__ K_dst,
                                                        __nv_bfloat16* __restrict__ V_dst,
                                                        int B, int L, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * H * L * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int l = static_cast<int>(tmp % L);
    tmp /= L;
    int h = static_cast<int>(tmp % H);
    int b = static_cast<int>(tmp / H);
    int D = H * hd;
    size_t s = (static_cast<size_t>(b) * L + l) * D + h * hd + d;
    K_dst[idx] = K_src[s];
    V_dst[idx] = V_src[s];
}

// 1-warp-per-row bias + mask + softmax -> BF16 (zero __syncthreads, pure warp shuffles!)
__global__ inline void attn_bias_mask_softmax_bf16_kernel(
    float* __restrict__ S_f32,          // [B*H, Q_len, K_len] (scratch in/out)
    __nv_bfloat16* __restrict__ P_bf16, // [B*H, Q_len, K_len]
    const float* __restrict__ bias,     // [B_bias, Q_len, K_len, bias_stride_h] or nullptr
    const float* __restrict__ mask,     // [B_bias, K_len] or nullptr
    int B, int Q_len, int K_len, int H,
    int bias_stride_h, int bias_head_off, float inf_val,
    int bias_batch_mod = 0) {
    size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    size_t num_rows = static_cast<size_t>(B) * H * Q_len;
    if (warp_id >= num_rows) return;
    int lane = threadIdx.x & 31;

    int q = static_cast<int>(warp_id % Q_len);
    size_t bh = warp_id / Q_len;
    int h = static_cast<int>(bh % H);
    int b = static_cast<int>(bh / H);
    int b_bias = (bias_batch_mod > 0) ? (b % bias_batch_mod) : b;
    size_t q_bias = static_cast<size_t>(b_bias) * Q_len + q;

    float* s_row = S_f32 + warp_id * K_len;
    __nv_bfloat16* p_row = P_bf16 + warp_id * K_len;
    const float* b_row = bias ? (bias + (q_bias * K_len) * bias_stride_h + bias_head_off + h) : nullptr;
    const float* m_row = mask ? (mask + static_cast<size_t>(b_bias) * K_len) : nullptr;

    float mx = -1e30f;
    for (int k = lane; k < K_len; k += 32) {
        float v = s_row[k];
        if (b_row) v += b_row[static_cast<size_t>(k) * bias_stride_h];
        if (m_row) v += (1.0f - m_row[k]) * (-inf_val);
        s_row[k] = v;
        if (v > mx) mx = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffff, mx, off);
        if (o > mx) mx = o;
    }

    float sum = 0.0f;
    for (int k = lane; k < K_len; k += 32) {
        float e = expf(s_row[k] - mx);
        s_row[k] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int k = lane; k < K_len; k += 32) {
        p_row[k] = __float2bfloat16_rn(s_row[k] * inv);
    }
}

__global__ inline void attn_unpack_gate_to_bf16_kernel(
    const float* __restrict__ O_p,      // [B*H, Q_len, hd]
    const float* __restrict__ G_f32,    // [B, Q_len, H*hd]
    __nv_bfloat16* __restrict__ O_bf16, // [B, Q_len, H*hd]
    int B, int Q_len, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * Q_len * H * hd;
    if (idx >= total) return;
    int D = H * hd;
    int c = static_cast<int>(idx % D);
    size_t bq = idx / D;
    int q = static_cast<int>(bq % Q_len);
    int b = static_cast<int>(bq / Q_len);
    int h = c / hd;
    int d = c % hd;
    float o = O_p[((static_cast<size_t>(b) * H + h) * Q_len + q) * hd + d];
    float gv = 1.0f / (1.0f + expf(-G_f32[idx]));
    O_bf16[idx] = __float2bfloat16_rn(o * gv);
}

struct PrecomputedLayerCond {
    const float* attn_scale = nullptr;   // [base_rows_q, D]
    const float* attn_bias = nullptr;    // [base_rows_q, D]
    const float* attn_gate = nullptr;    // [base_rows_q, D]
    const float* trans_scale = nullptr;  // [base_rows_q, D]
    const float* trans_bias = nullptr;   // [base_rows_q, D]
    const float* trans_gate = nullptr;   // [base_rows_q, D]
};

// Fused windowed atom gather + [B_samp, M, H*hd] -> [B_samp*K_win, H, 128, hd] K/V pack!
// Eliminates 4x redundant proj_k/proj_v GEMMs on duplicated window atoms (exact since proj_k/v have no bias!).
__global__ inline void gather_pack_kv_windowed_bf16_kernel(
    const __nv_bfloat16* __restrict__ K_flat, // [B_samp, M, H*hd]
    const __nv_bfloat16* __restrict__ V_flat, // [B_samp, M, H*hd]
    __nv_bfloat16* __restrict__ K_dst,        // [B_samp*K_win, H, 128, hd]
    __nv_bfloat16* __restrict__ V_dst,        // [B_samp*K_win, H, 128, hd]
    int B_samp, int K_win, int M, int H, int hd) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * K_win * H * 128 * hd;
    if (idx >= total) return;
    int d = static_cast<int>(idx % hd);
    size_t tmp = idx / hd;
    int j = static_cast<int>(tmp % 128);
    tmp /= 128;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int k = static_cast<int>(tmp % K_win);
    int bs = static_cast<int>(tmp / K_win);
    int src = k * 32 - 48 + j;
    if (src >= 0 && src < M) {
        size_t s = (static_cast<size_t>(bs) * M + src) * (H * hd) + h * hd + d;
        K_dst[idx] = K_flat[s];
        V_dst[idx] = V_flat[s];
    } else {
        __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        K_dst[idx] = z;
        V_dst[idx] = z;
    }
}

// Batched BF16 Tensor Core AttentionPairBias -> gated O_bf16 [B, Q_len, H*hd]
// When windowed_flat_kv=true, K_bf16/V_bf16 have flat layout [B_samp, M, H*hd] (4x smaller!)
// and are gathered + packed into [B_samp*K_win, H, 128, hd] on the fly.
inline void launch_attn_pair_bias_bf16_tc(
    cublasHandle_t cublas, cudaStream_t stream,
    const __nv_bfloat16* Q_bf16, const __nv_bfloat16* K_bf16, const __nv_bfloat16* V_bf16,
    const float* G_f32, const float* bias, const float* mask,
    __nv_bfloat16* O_bf16,
    int B, int Q_len, int K_len, int H, int hd,
    int bias_stride_h, int bias_head_off,
    DeviceArena& scratch, float inf_val = 1e6f, int bias_batch_mod = 0,
    bool windowed_flat_kv = false, int B_samp_win = 1, int K_win_cnt = 0, int M_atoms = 0) {
    ArenaScope sc(scratch);
    int BH = B * H;
    size_t q_tot = static_cast<size_t>(BH) * Q_len * hd;
    size_t kv_tot = static_cast<size_t>(BH) * K_len * hd;
    size_t s_tot = static_cast<size_t>(BH) * Q_len * K_len;

    __nv_bfloat16* Q_p = scratch.alloc<__nv_bfloat16>(q_tot);
    __nv_bfloat16* K_p = scratch.alloc<__nv_bfloat16>(kv_tot);
    __nv_bfloat16* V_p = scratch.alloc<__nv_bfloat16>(kv_tot);
    float* S_f32 = scratch.alloc<float>(s_tot);
    __nv_bfloat16* P_bf16 = scratch.alloc<__nv_bfloat16>(s_tot);
    float* O_p = scratch.alloc<float>(q_tot);

    pack_bnhd_to_bhnd_bf16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(Q_bf16, Q_p, B, Q_len, H, hd);
    if (windowed_flat_kv) {
        gather_pack_kv_windowed_bf16_kernel<<<(kv_tot + 255) / 256, 256, 0, stream>>>(
            K_bf16, V_bf16, K_p, V_p, B_samp_win, K_win_cnt, M_atoms, H, hd);
    } else {
        pack_kv_bnhd_to_bhnd_bf16_kernel<<<(kv_tot + 255) / 256, 256, 0, stream>>>(K_bf16, V_bf16, K_p, V_p, B, K_len, H, hd);
    }

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        K_len, Q_len, hd, &scale,
        K_p, CUDA_R_16BF, hd, static_cast<long long>(K_len) * hd,
        Q_p, CUDA_R_16BF, hd, static_cast<long long>(Q_len) * hd,
        &zero,
        S_f32, CUDA_R_32F, K_len, static_cast<long long>(Q_len) * K_len,
        BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    size_t num_rows = static_cast<size_t>(BH) * Q_len;
    size_t sm_threads = num_rows * 32;
    attn_bias_mask_softmax_bf16_kernel<<<(sm_threads + 127) / 128, 128, 0, stream>>>(
        S_f32, P_bf16, bias, mask, B, Q_len, K_len, H, bias_stride_h, bias_head_off, inf_val, bias_batch_mod);

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        hd, Q_len, K_len, &one,
        V_p, CUDA_R_16BF, hd, static_cast<long long>(K_len) * hd,
        P_bf16, CUDA_R_16BF, K_len, static_cast<long long>(Q_len) * K_len,
        &zero,
        O_p, CUDA_R_32F, hd, static_cast<long long>(Q_len) * hd,
        BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    attn_unpack_gate_to_bf16_kernel<<<(q_tot + 255) / 256, 256, 0, stream>>>(O_p, G_f32, O_bf16, B, Q_len, H, hd);
}

inline void run_adaln_bf16(cublasHandle_t cublas, cudaStream_t stream,
                           const float* a, const float* s,
                           const AdaLNWeights& w, const BF16Shadow& sh,
                           __nv_bfloat16* out_bf16,
                           int rows, int D, int D_cond, DeviceArena& scratch,
                           int cond_rows = 0,
                           const float* pre_scale = nullptr,
                           const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_bf16(a, pre_scale, pre_bias, out_bf16, rows, D, s_rows, kBoltzLnEps, stream);
        return;
    }
    ArenaScope scope(scratch);
    __nv_bfloat16* s_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_to_bf16(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_scale_w), w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_bias_w), nullptr, s_bias, s_rows, D, D_cond);

    launch_layernorm_adaln_to_bf16(a, s_scale, s_bias, out_bf16, rows, D, s_rows, kBoltzLnEps, stream);
}

inline void run_conditioned_transition_resadd_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __nv_bfloat16* s_bf16,
    const ConditionedTransitionWeights& w, const BF16Shadow& sh,
    int rows, int D, int D_cond, int expansion_factor, DeviceArena& scratch,
    int cond_rows = 0,
    const float* pre_scale = nullptr,
    const float* pre_bias = nullptr,
    const float* pre_gate = nullptr,
    const MergedCondTransCache* ct_cache = nullptr) {
    ArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H_inner = D * expansion_factor;
    __nv_bfloat16* a_mod = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * D);
    run_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, a_mod, rows, D, D_cond, scratch, s_rows, pre_scale, pre_bias);

    __nv_bfloat16* b_mid = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * H_inner);
    float* b_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    const MergedCondTransPacked* mct = ct_cache ? ct_cache->find(w.swish_gate_w) : nullptr;

    if (mct) {
        size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
        __nv_bfloat16* merged_b = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows) * (3 * H_inner));
        linear_bf16_bf16out(cublas, stream, a_mod, mct->d_w3_bf16, nullptr, merged_b, rows, 3 * H_inner, D);
        swiglu_3way_bf16_to_bf16_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
            merged_b, b_mid, static_cast<size_t>(rows), H_inner);
        linear_bf16_f32out(cublas, stream, b_mid, sh.map(w.b_to_a_w), nullptr, b_out, rows, D, H_inner);
    } else {
        float* sw_lin = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_inner));
        float* ab_lin = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
        linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.swish_gate_w), nullptr, sw_lin, rows, 2 * H_inner, D);
        linear_bf16_f32out(cublas, stream, a_mod, sh.map(w.a_to_b_w), nullptr, ab_lin, rows, H_inner, D);
        size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
        swiglu_mul_to_bf16_kernel<<<(total_h + 255) / 256, 256, 0, stream>>>(
            sw_lin, ab_lin, b_mid, static_cast<size_t>(rows), H_inner);
        linear_bf16_f32out(cublas, stream, b_mid, sh.map(w.b_to_a_w), nullptr, b_out, rows, D, H_inner);
    }

    const float* gate_lin = pre_gate;
    if (!gate_lin) {
        float* g_tmp = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
        linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, s_rows, D, D_cond);
        gate_lin = g_tmp;
    }
    size_t total_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    sigmoid_gate_resadd_kernel<<<(total_d + 255) / 256, 256, 0, stream>>>(a, gate_lin, b_out, total_d, cstride);
}

inline void run_adaln_f16(cublasHandle_t cublas, cudaStream_t stream,
                          const float* a, const float* s,
                          const AdaLNWeights& w, const BF16Shadow& sh,
                          __half* out_f16,
                          int rows, int D, int D_cond, DeviceArena& scratch,
                          int cond_rows = 0,
                          const float* pre_scale = nullptr,
                          const float* pre_bias = nullptr) {
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    if (pre_scale && pre_bias) {
        launch_layernorm_adaln_to_f16(a, pre_scale, pre_bias, out_f16, rows, D, s_rows, kBoltzLnEps, stream);
        return;
    }
    ArenaScope scope(scratch);
    __nv_bfloat16* s_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(s_rows) * D_cond);
    float* s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    float* s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_to_bf16(s, w.s_norm_w, nullptr, s_norm, s_rows, D_cond, kBoltzLnEps, stream);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_scale_w), w.s_scale_b, s_scale, s_rows, D, D_cond);
    linear_bf16_f32out(cublas, stream, s_norm, sh.map(w.s_bias_w), nullptr, s_bias, s_rows, D, D_cond);

    launch_layernorm_adaln_to_f16(a, s_scale, s_bias, out_f16, rows, D, s_rows, kBoltzLnEps, stream);
}

inline void run_diff_transformer_layer_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    float* a, const float* s_f32, const __nv_bfloat16* s_bf16,
    const float* bias, const float* mask_k,
    const DiffTransformerLayerWeights& w, const BF16Shadow& sh,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys, DeviceArena& scratch,
    int B_samp = 1,
    const PrecomputedLayerCond* pre_cond = nullptr,
    const FusedAttnCache* attn_cache = nullptr,
    const __half* bias_h16 = nullptr,
    int K_stride_h16 = 0,
    const MergedCondTransCache* ct_cache = nullptr) {
    ArenaScope scope(scratch);
    int base_rows_q = B_win * Q_len;
    int rows_q = B_samp * base_rows_q;
    int hd = D / num_heads;

    const FusedAttnPacked* fap = (attn_cache && bias_h16) ? attn_cache->find(w.proj_q_w) : nullptr;
    if (fap && ((windowed_atom_keys && hd == 32 && Q_len == 32 && K_len == 128) ||
                (!windowed_atom_keys && hd == 48 && Q_len == K_len))) {
        __half* b_mod_f16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D);
        {
            CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.adaln" : "bg.dit.adaln", stream);
            run_adaln_f16(cublas, stream, a, s_f32, w.adaln, sh, b_mod_f16, rows_q, D, D_cond, scratch, base_rows_q,
                          pre_cond ? pre_cond->attn_scale : nullptr,
                          pre_cond ? pre_cond->attn_bias : nullptr);
        }

        float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        {
            CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.flash_attn" : "bg.dit.flash_attn", stream);
            if (windowed_atom_keys) {
                launch_flash_atom_attn(cublas, stream, b_mod_f16, w.proj_q_b, bias_h16, mask_k,
                                       *fap, O_proj, B_samp, B_win, base_rows_q, num_heads, hd, scratch);
            } else {
                launch_flash_dit_attn(cublas, stream, b_mod_f16, w.proj_q_b, bias_h16, mask_k,
                                      *fap, O_proj, B_samp, Q_len, K_stride_h16, num_heads, hd, scratch);
            }
        }

        {
            CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.out_gate" : "bg.dit.out_gate", stream);
            const float* out_gate = (pre_cond && pre_cond->attn_gate) ? pre_cond->attn_gate : nullptr;
            if (!out_gate) {
                float* g_tmp = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);
                linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, base_rows_q, D, D_cond);
                out_gate = g_tmp;
            }
            size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
            size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
            sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
        }

        {
            CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.cond_trans" : "bg.dit.cond_trans", stream);
            run_conditioned_transition_resadd_bf16(
                cublas, stream, a, s_f32, s_bf16, w.transition, sh, rows_q, D, D_cond, 2, scratch, base_rows_q,
                pre_cond ? pre_cond->trans_scale : nullptr,
                pre_cond ? pre_cond->trans_bias : nullptr,
                pre_cond ? pre_cond->trans_gate : nullptr,
                ct_cache);
        }
        return;
    }

    __nv_bfloat16* b_mod = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * D);
    {
        CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.adaln" : "bg.dit.adaln", stream);
        run_adaln_bf16(cublas, stream, a, s_f32, w.adaln, sh, b_mod, rows_q, D, D_cond, scratch, base_rows_q,
                       pre_cond ? pre_cond->attn_scale : nullptr,
                       pre_cond ? pre_cond->attn_bias : nullptr);
    }

    // For windowed_atom_keys, proj_k and proj_v have no bias (W*0=0), so projecting on flat
    // rows_q (B_samp*M) and gathering into windows during pack is mathematically identical and 4x faster!
    __nv_bfloat16* Q = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * D);
    __nv_bfloat16* K = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * D);
    __nv_bfloat16* V = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * D);
    float* G = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
    __nv_bfloat16* O_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(rows_q) * D);
    float* O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);

    {
        CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.qkvg_proj" : "bg.dit.qkvg_proj", stream);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_q_w), w.proj_q_b, Q, rows_q, D, D);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_k_w), nullptr, K, rows_q, D, D);
        linear_bf16_bf16out(cublas, stream, b_mod, sh.map(w.proj_v_w), nullptr, V, rows_q, D, D);
        linear_bf16_f32out(cublas, stream, b_mod, sh.map(w.proj_g_w), nullptr, G, rows_q, D, D);
    }

    {
        CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.attn_tc" : "bg.dit.attn_tc", stream);
        launch_attn_pair_bias_bf16_tc(cublas, stream, Q, K, V, G, bias, mask_k, O_bf16,
                                      B_samp * B_win, Q_len, K_len, num_heads, hd, bias_stride_h, bias_head_off,
                                      scratch, 1e6f, (B_samp > 1) ? B_win : 0,
                                      windowed_atom_keys, B_samp, B_win, base_rows_q);
    }

    {
        CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.out_proj" : "bg.dit.out_proj", stream);
        linear_bf16_f32out(cublas, stream, O_bf16, sh.map(w.proj_o_w), nullptr, O_proj, rows_q, D, D);
        const float* out_gate = (pre_cond && pre_cond->attn_gate) ? pre_cond->attn_gate : nullptr;
        if (!out_gate) {
            float* g_tmp = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);
            linear_bf16_f32out(cublas, stream, s_bf16, sh.map(w.out_proj_w), w.out_proj_b, g_tmp, base_rows_q, D, D_cond);
            out_gate = g_tmp;
        }
        size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
        sigmoid_gate_resadd_kernel<<<(total_q + 255) / 256, 256, 0, stream>>>(a, out_gate, O_proj, total_q, cstride);
    }

    {
        CUDESIGN_PROF_SCOPE(windowed_atom_keys ? "bg.atom.cond_trans" : "bg.dit.cond_trans", stream);
        run_conditioned_transition_resadd_bf16(
            cublas, stream, a, s_f32, s_bf16, w.transition, sh, rows_q, D, D_cond, 2, scratch, base_rows_q,
            pre_cond ? pre_cond->trans_scale : nullptr,
            pre_cond ? pre_cond->trans_bias : nullptr,
            pre_cond ? pre_cond->trans_gate : nullptr,
            ct_cache);
    }
}

} // namespace boltzgen
} // namespace cudesign
