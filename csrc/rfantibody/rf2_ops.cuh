#pragma once

#include "cuda_utils.cuh"
#include "se3.cuh"
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace cudesign {
namespace rfantibody {

constexpr float kRfLnEps = 1e-5f;

// ============================================================================
// Basic elementwise, linear, activation & normalization helpers
// ============================================================================

__global__ inline void add_bias_relu_kernel(float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float v = x[idx] + (bias ? bias[idx % cols] : 0.0f);
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ inline void add_bias_sigmoid_kernel(float* __restrict__ x,
                                               const float* __restrict__ bias,
                                               int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        float v = x[idx] + (bias ? bias[idx % cols] : 0.0f);
        x[idx] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ inline void mul_inplace_kernel(float* __restrict__ a,
                                          const float* __restrict__ b,
                                          int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] *= b[idx];
}

__global__ inline void add_inplace_kernel(float* __restrict__ a,
                                          const float* __restrict__ b,
                                          int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] += b[idx];
}

__global__ inline void add_gated_inplace_kernel(float* __restrict__ dst,
                                                const float* __restrict__ gate,
                                                const float* __restrict__ val,
                                                int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += gate[idx] * val[idx];
}

__global__ inline void mul_scale_kernel(float* __restrict__ a, float s, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] *= s;
}

__global__ inline void relu_inplace_kernel(float* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && x[idx] < 0.0f) x[idx] = 0.0f;
}

__global__ inline void add_arrays_kernel(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ out,
                                         int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

inline void linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                       const float* x, const float* w, const float* b,
                       float* y, int M, int N, int K,
                       bool with_relu = false, bool with_sigmoid = false) {
    gemm_nn_t_f32(cublas, M, N, K, x, K, w, K, y, N);
    int total = M * N;
    int blocks = (total + 255) / 256;
    if (with_relu) {
        add_bias_relu_kernel<<<blocks, 256, 0, stream>>>(y, b, M, N);
    } else if (with_sigmoid) {
        add_bias_sigmoid_kernel<<<blocks, 256, 0, stream>>>(y, b, M, N);
    } else if (b != nullptr) {
        add_bias_kernel<<<blocks, 256, 0, stream>>>(y, b, M, N);
    }
}

// FeedForwardLayer: out = linear2(relu(linear1(LN(x))))
struct FFNWeights {
    const float *norm_w, *norm_b;
    const float *l1_w, *l1_b;
    const float *l2_w, *l2_b;
};

inline void run_ffn_add_f32(cublasHandle_t cublas, cudaStream_t stream,
                            float* x_inout, const FFNWeights& w,
                            int rows, int D, int D_ff,
                            float* scratch_norm, float* scratch_ff, float* scratch_out) {
    launch_layernorm_f32(x_inout, w.norm_w, w.norm_b, scratch_norm, rows, D, kRfLnEps, stream);
    linear_f32(cublas, stream, scratch_norm, w.l1_w, w.l1_b, scratch_ff, rows, D_ff, D, true, false);
    linear_f32(cublas, stream, scratch_ff, w.l2_w, w.l2_b, scratch_out, rows, D, D_ff, false, false);
    int n = rows * D;
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x_inout, scratch_out, n);
}

// ============================================================================
// Geometry, RBF & Positional Encodings
// ============================================================================

// Compute Cb [L, 3] from backbone xyz [L, stride_atoms, 3] (atoms 0=N, 1=CA, 2=C)
__global__ inline void rf_get_cb_kernel(const float* __restrict__ xyz,
                                        float* __restrict__ cb,
                                        int L, int stride_atoms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* base = xyz + static_cast<size_t>(i) * stride_atoms * 3;
    float nx = base[0], ny = base[1], nz = base[2];
    float cax = base[3], cay = base[4], caz = base[5];
    float cx = base[6], cy = base[7], cz = base[8];
    float bx = cax - nx, by = cay - ny, bz = caz - nz;
    float cxv = cx - cax, cyv = cy - cay, czv = cz - caz;
    float ax = by * czv - bz * cyv;
    float ay = bz * cxv - bx * czv;
    float az = bx * cyv - by * cxv;
    cb[i * 3 + 0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cxv + cax;
    cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cyv + cay;
    cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * czv + caz;
}

// Pairwise RBF [L, L, D_count] from coords [L, atom_stride, 3] at atom_offset
// Optionally multiplied by mask_2d [L, L] and/or added to SeqSep embedding [65, D_count]
__global__ inline void pairwise_rbf_kernel(
    const float* __restrict__ xyz,     // [L, atom_stride, 3]
    const float* __restrict__ mask_2d, // [L, L] or nullptr
    const int32_t* __restrict__ idx,   // [L] or nullptr (if pos_emb != nullptr)
    const float* __restrict__ pos_emb, // [65, D_count] or nullptr
    float* __restrict__ out,           // [L, L, D_count]
    int L, int atom_stride, int atom_offset,
    int D_count, float D_min, float D_max, float D_sigma) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= L * L) return;
    int i = pair_idx / L;
    int j = pair_idx % L;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrtf(dx * dx + dy * dy + dz * dz);

    float m = mask_2d ? mask_2d[pair_idx] : 1.0f;
    float step = (D_count > 1) ? (D_max - D_min) / static_cast<float>(D_count - 1) : 0.0f;
    float inv_sigma = 1.0f / D_sigma;

    int bin = 0;
    if (pos_emb && idx) {
        int sep = idx[j] - idx[i];
        bin = min(max(sep + 32, 0), 64);
    }

    float* dst = out + static_cast<size_t>(pair_idx) * D_count;
    for (int k = 0; k < D_count; ++k) {
        float mu = D_min + step * static_cast<float>(k);
        float z = (d - mu) * inv_sigma;
        float val = m * expf(-z * z);
        if (pos_emb) val += pos_emb[bin * D_count + k];
        dst[k] = val;
    }
}

// Pairwise RBF + signed sequence separation [L, L, D_count + 1] (used in Str2Str)
__global__ inline void pairwise_rbf_seqsep_kernel(
    const float* __restrict__ xyz,   // [L, atom_stride, 3]
    const int32_t* __restrict__ idx, // [L]
    float* __restrict__ out,         // [L, L, D_count + 1]
    int L, int atom_stride, int atom_offset,
    int D_count, float D_min, float D_max, float D_sigma) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= L * L) return;
    int i = pair_idx / L;
    int j = pair_idx % L;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    float dx = pi[0] - pj[0];
    float dy = pi[1] - pj[1];
    float dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrtf(dx * dx + dy * dy + dz * dz);

    float step = (D_count > 1) ? (D_max - D_min) / static_cast<float>(D_count - 1) : 0.0f;
    float inv_sigma = 1.0f / D_sigma;

    float* dst = out + static_cast<size_t>(pair_idx) * (D_count + 1);
    for (int k = 0; k < D_count; ++k) {
        float mu = D_min + step * static_cast<float>(k);
        float z = (d - mu) * inv_sigma;
        dst[k] = expf(-z * z);
    }
    int sep = idx[j] - idx[i];
    float s = 0.0f;
    if (sep == 1) s = 1.0f;
    else if (sep == -1) s = -1.0f;
    dst[D_count] = s;
}

// Apply current (R, T) to centered xyz_in [L, 3, 3]:
//   xyz[i, a] = R[i] @ xyz_in[i, a] + T[i]
__global__ inline void apply_rigid_bb_kernel(const float* __restrict__ R,      // [L, 3, 3]
                                             const float* __restrict__ T,      // [L, 3]
                                             const float* __restrict__ xyz_in, // [L, 3, 3]
                                             float* __restrict__ xyz_out,      // [L, 3, 3]
                                             int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* Ri = R + i * 9;
    const float* Ti = T + i * 3;
    const float* xi = xyz_in + i * 9;
    float* xo = xyz_out + i * 9;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float x = xi[a * 3 + 0], y = xi[a * 3 + 1], z = xi[a * 3 + 2];
        xo[a * 3 + 0] = Ri[0] * x + Ri[1] * y + Ri[2] * z + Ti[0];
        xo[a * 3 + 1] = Ri[3] * x + Ri[4] * y + Ri[5] * z + Ti[1];
        xo[a * 3 + 2] = Ri[6] * x + Ri[7] * y + Ri[8] * z + Ti[2];
    }
}

// Update (R, T) from SE3 l1 output [L, 2, 3]:
//   RF2_Ab:        trans_scale = 10.0f,  rot_scale = 1.0f
//   RFdiffusion:   trans_scale = 0.1f,   rot_scale = 0.01f
//   Q = normalize([1, qx, qy, qz]), R_new = Qs2Rs(Q) @ R_in, T_new = dT + T_in
__global__ inline void update_rigid_from_se3_kernel(
    const float* __restrict__ shift_l1,   // [L, 2, 3]
    const uint8_t* __restrict__ motif_mask, // [L] or nullptr (1 = frozen)
    float* __restrict__ R_inout,          // [L, 3, 3]
    float* __restrict__ T_inout,          // [L, 3]
    int L, float trans_scale, float rot_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    if (motif_mask && motif_mask[i]) return;

    const float* s = shift_l1 + i * 6;
    float tx = s[0] * trans_scale;
    float ty = s[1] * trans_scale;
    float tz = s[2] * trans_scale;
    float rx = s[3] * rot_scale;
    float ry = s[4] * rot_scale;
    float rz = s[5] * rot_scale;

    float inv_norm = rsqrtf(1.0f + rx * rx + ry * ry + rz * rz);
    float qa = inv_norm;
    float qb = rx * inv_norm;
    float qc = ry * inv_norm;
    float qd = rz * inv_norm;

    float dR[9];
    dR[0] = qa * qa + qb * qb - qc * qc - qd * qd;
    dR[1] = 2.0f * (qb * qc - qa * qd);
    dR[2] = 2.0f * (qb * qd + qa * qc);
    dR[3] = 2.0f * (qb * qc + qa * qd);
    dR[4] = qa * qa - qb * qb + qc * qc - qd * qd;
    dR[5] = 2.0f * (qc * qd - qa * qb);
    dR[6] = 2.0f * (qb * qd - qa * qc);
    dR[7] = 2.0f * (qc * qd + qa * qb);
    dR[8] = qa * qa - qb * qb - qc * qc + qd * qd;

    float* Ri = R_inout + i * 9;
    float oldR[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) oldR[k] = Ri[k];

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Ri[r * 3 + c] = dR[r * 3 + 0] * oldR[0 * 3 + c]
                          + dR[r * 3 + 1] * oldR[1 * 3 + c]
                          + dR[r * 3 + 2] * oldR[2 * 3 + c];
        }
    }

    float* Ti = T_inout + i * 3;
    Ti[0] += tx;
    Ti[1] += ty;
    Ti[2] += tz;
}

// ============================================================================
// Attention & Triangle Kernels (strict FP32)
// ============================================================================

// Softmax over last dim N for [rows, N] in-place (one block per row)
__global__ inline void softmax_rows_f32_kernel(float* __restrict__ x, int rows, int N) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* xr = x + static_cast<size_t>(r) * N;
    extern __shared__ float smem[];

    float lmax = -FLT_MAX;
    for (int i = threadIdx.x; i < N; i += blockDim.x) lmax = fmaxf(lmax, xr[i]);
    smem[threadIdx.x] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    float gmax = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float e = expf(xr[i] - gmax);
        xr[i] = e;
        lsum += e;
    }
    smem[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) xr[i] *= inv_sum;
}

inline void launch_softmax_rows_f32(float* x, int rows, int N, cudaStream_t stream) {
    int threads = 128;
    while (threads < N && threads < 512) threads <<= 1;
    softmax_rows_f32_kernel<<<rows, threads, threads * sizeof(float), stream>>>(x, rows, N);
}

// Transpose [L, L, C] -> [L, L, C] swapping axes 0 and 1
__global__ inline void transpose_pair_ij_kernel(const float* __restrict__ src,
                                                float* __restrict__ dst,
                                                int L, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * C;
    if (idx >= total) return;
    int c = idx % C;
    int p = idx / C;
    int i = p / L;
    int j = p % L;
    dst[(static_cast<size_t>(j) * L + i) * C + c] = src[idx];
}

// Add transposed bias [L, L, H] into [H, L, L]: attn[h, i, j] += bias[i, j, h]
__global__ inline void add_bias_to_hll_kernel(float* __restrict__ attn_hll,
                                              const float* __restrict__ bias_llh,
                                              int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * L * L;
    if (idx >= total) return;
    int j = idx % L;
    int hi = idx / L;
    int i = hi % L;
    int h = hi / L;
    attn_hll[idx] += bias_llh[(static_cast<size_t>(i) * L + j) * H + h];
}

// Permute [L, H, D] -> [H, L, D]
__global__ inline void permute_lhd_to_hld_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int lh = idx / D;
    int h = lh % H;
    int l = lh / H;
    dst[(h * L + l) * D + d] = src[idx];
}

// Permute [H, L, D] -> [L, H, D] and multiply by gate [L, H*D]
__global__ inline void permute_hld_to_lhd_gated_kernel(const float* __restrict__ src_hld,
                                                       const float* __restrict__ gate_lhd,
                                                       float* __restrict__ dst_lhd,
                                                       int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int lh = idx / D;
    int h = lh % H;
    int l = lh / H;
    dst_lhd[idx] = src_hld[(h * L + l) * D + d] * gate_lhd[idx];
}

// Permute [N, L, H, D] -> [H, L, N, D] (used for tied axial attention Q/K)
__global__ inline void permute_nlhd_to_hlnd_kernel(const float* __restrict__ src,
                                                   float* __restrict__ dst,
                                                   int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[(((static_cast<size_t>(h) * L + l) * N + n) * D) + d] = src[idx];
}

// Permute [N, L, H, D] -> [H, N, L, D] (used for tied axial attention V)
__global__ inline void permute_nlhd_to_hnld_kernel(const float* __restrict__ src,
                                                   float* __restrict__ dst,
                                                   int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] = src[idx];
}

// Permute [H, N, L, D] -> [N, L, H, D] with gate [N, L, H*D]
__global__ inline void permute_hnld_to_nlhd_gated_kernel(const float* __restrict__ src,
                                                         const float* __restrict__ gate,
                                                         float* __restrict__ dst,
                                                         int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * L * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int l = rem % L;
    int n = rem / L;
    dst[idx] = src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * gate[idx];
}

// Permute [H, N, L, D] -> [L, N, H, D] with gate [L, N, H*D] (RFdiffusion BiasedAxialAttention 'bijh,bkjhd->bikhd')
__global__ inline void permute_hnld_to_lnhd_gated_kernel(const float* __restrict__ src,
                                                         const float* __restrict__ gate,
                                                         float* __restrict__ dst,
                                                         int N, int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * N * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int rem = idx / D;
    int h = rem % H;
    rem /= H;
    int n = rem % N;
    int l = rem / N;
    dst[idx] = src[(((static_cast<size_t>(h) * N + n) * L + l) * D) + d] * gate[idx];
}

// Permute [L, L, D] -> [D, L, L] (used for TriangleMultiplication)
__global__ inline void permute_lld_to_dll_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * D;
    if (idx >= total) return;
    int d = idx % D;
    int p = idx / D;
    dst[static_cast<size_t>(d) * (L * L) + p] = src[idx];
}

// Permute [D, L, L] -> [L, L, D]
__global__ inline void permute_dll_to_lld_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * D;
    if (idx >= total) return;
    int d = idx % D;
    int p = idx / D;
    dst[idx] = src[static_cast<size_t>(d) * (L * L) + p];
}

// Outer product [L, D_h] x [L, D_h] -> [L, L, D_h * D_h] (used in MSA2Pair and PairStr2Pair gate)
__global__ inline void outer_product_ll_kernel(const float* __restrict__ left,
                                               const float* __restrict__ right,
                                               float* __restrict__ out,
                                               int L, int Dh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Dh2 = Dh * Dh;
    int total = L * L * Dh2;
    if (idx >= total) return;
    int ab = idx % Dh2;
    int a = ab / Dh;
    int b = ab % Dh;
    int p = idx / Dh2;
    int i = p / L;
    int j = p % L;
    out[idx] = left[i * Dh + a] * right[j * Dh + b];
}

// Broadcast [L, D] into [L, H, D] and multiply by gate [L, H*D] (MSAColGlobalAttention for N=1)
__global__ inline void broadcast_v_gated_kernel(const float* __restrict__ V,    // [L, D]
                                                const float* __restrict__ gate, // [L, H*D]
                                                float* __restrict__ out,        // [L, H*D]
                                                int L, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * H * D) return;
    int d = idx % D;
    int l = idx / (H * D);
    out[idx] = V[l * D + d] * gate[idx];
}

// ============================================================================
// High-level RoseTTAFold2 / RFdiffusion Block Ops (strict FP32, N=1 single-seq)
// ============================================================================

struct MSARowAttnWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *norm_pair_w, *norm_pair_b;
    const float *to_q_w, *to_k_w, *to_v_w, *to_b_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

// MSARowAttentionWithBias for B=1, N=1 (seq_weight softmax over N=1 is identically 1.0)
inline void run_msa_row_attn_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* msa_inout,      // [L, d_msa]
    const float* pair_in,  // [L, L, d_pair]
    const MSARowAttnWeights& w,
    int L, int d_msa, int d_pair, int H, int D,
    DeviceArena& scratch) {
    size_t saved = scratch.used();
    int HD = H * D;
    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* pair_n = scratch.alloc<float>(static_cast<size_t>(L) * L * d_pair);
    float* Q = scratch.alloc<float>(L * HD);
    float* K = scratch.alloc<float>(L * HD);
    float* V = scratch.alloc<float>(L * HD);
    float* G = scratch.alloc<float>(L * HD);
    float* Qh = scratch.alloc<float>(H * L * D);
    float* Kh = scratch.alloc<float>(H * L * D);
    float* Vh = scratch.alloc<float>(H * L * D);
    float* B_llh = scratch.alloc<float>(static_cast<size_t>(L) * L * H);
    float* attn = scratch.alloc<float>(static_cast<size_t>(H) * L * L);
    float* out_h = scratch.alloc<float>(H * L * D);
    float* out_l = scratch.alloc<float>(L * HD);
    float* res = scratch.alloc<float>(L * d_msa);

    launch_layernorm_f32(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
    launch_layernorm_f32(pair_in, w.norm_pair_w, w.norm_pair_b, pair_n, L * L, d_pair, kRfLnEps, stream);

    linear_f32(cublas, stream, msa_n, w.to_q_w, nullptr, Q, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_k_w, nullptr, K, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, V, L, HD, d_msa);
    linear_f32(cublas, stream, msa_n, w.to_g_w, w.to_g_b, G, L, HD, d_msa, false, true);
    linear_f32(cublas, stream, pair_n, w.to_b_w, nullptr, B_llh, L * L, H, d_pair);

    int lhd = L * HD;
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(Q, Qh, L, H, D);
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(K, Kh, L, H, D);
    permute_lhd_to_hld_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(V, Vh, L, H, D);

    // attn[h, i, j] = (1/sqrt(D)) * sum_d Qh[h, i, d] * Kh[h, j, d]
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    float zero = 0.0f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        L, L, D, &scale,
        Kh, CUDA_R_32F, D, static_cast<long long>(L) * D,
        Qh, CUDA_R_32F, D, static_cast<long long>(L) * D,
        &zero,
        attn, CUDA_R_32F, L, static_cast<long long>(L) * L,
        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

    add_bias_to_hll_kernel<<<(H * L * L + 255) / 256, 256, 0, stream>>>(attn, B_llh, L, H);
    launch_softmax_rows_f32(attn, H * L, L, stream);

    // out_h[h, i, d] = sum_j attn[h, i, j] * Vh[h, j, d]
    float one = 1.0f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, L, L, &one,
        Vh, CUDA_R_32F, D, static_cast<long long>(L) * D,
        attn, CUDA_R_32F, L, static_cast<long long>(L) * L,
        &zero,
        out_h, CUDA_R_32F, D, static_cast<long long>(L) * D,
        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

    permute_hld_to_lhd_gated_kernel<<<(lhd + 255) / 256, 256, 0, stream>>>(out_h, G, out_l, L, H, D);
    linear_f32(cublas, stream, out_l, w.to_out_w, w.to_out_b, res, L, d_msa, HD);
    add_inplace_kernel<<<(L * d_msa + 255) / 256, 256, 0, stream>>>(msa_inout, res, L * d_msa);

    // Restore arena watermark via reset? Caller manages reset; we leave bump pointer or add pop if needed.
    (void)saved;
}

struct MSAColAttnWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *to_v_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

// MSAColAttention (use_global=false) or MSAColGlobalAttention (use_global=true) for N=1
inline void run_msa_col_attn_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* msa_inout, const MSAColAttnWeights& w,
    int L, int d_msa, int H, int D, bool use_global,
    DeviceArena& scratch) {
    int HD = H * D;
    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* G = scratch.alloc<float>(L * HD);
    float* out_l = scratch.alloc<float>(L * HD);
    float* res = scratch.alloc<float>(L * d_msa);

    launch_layernorm_f32(msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa, kRfLnEps, stream);
    linear_f32(cublas, stream, msa_n, w.to_g_w, w.to_g_b, G, L, HD, d_msa, false, true);

    if (use_global) {
        float* V = scratch.alloc<float>(L * D);
        linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, V, L, D, d_msa);
        broadcast_v_gated_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(V, G, out_l, L, H, D);
    } else {
        linear_f32(cublas, stream, msa_n, w.to_v_w, nullptr, out_l, L, HD, d_msa);
        mul_inplace_kernel<<<(L * HD + 255) / 256, 256, 0, stream>>>(out_l, G, L * HD);
    }
    linear_f32(cublas, stream, out_l, w.to_out_w, w.to_out_b, res, L, d_msa, HD);
    add_inplace_kernel<<<(L * d_msa + 255) / 256, 256, 0, stream>>>(msa_inout, res, L * d_msa);
}

struct MSA2PairWeights {
    const float *norm_w, *norm_b;
    const float *proj_left_w, *proj_left_b;
    const float *proj_right_w, *proj_right_b;
    const float *proj_out_w, *proj_out_b;
};

// MSA2Pair for B=1, N=1
inline void run_msa2pair_n1_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* msa_in, // [L, d_msa]
    float* pair_inout,   // [L, L, d_pair]
    const MSA2PairWeights& w,
    int L, int d_msa, int d_pair, int d_hidden,
    DeviceArena& scratch) {
    int Dh2 = d_hidden * d_hidden;
    float* msa_n = scratch.alloc<float>(L * d_msa);
    float* left = scratch.alloc<float>(L * d_hidden);
    float* right = scratch.alloc<float>(L * d_hidden);
    float* outer = scratch.alloc<float>(static_cast<size_t>(L) * L * Dh2);
    float* out = scratch.alloc<float>(static_cast<size_t>(L) * L * d_pair);

    launch_layernorm_f32(msa_in, w.norm_w, w.norm_b, msa_n, L, d_msa, kRfLnEps, stream);
    linear_f32(cublas, stream, msa_n, w.proj_left_w, w.proj_left_b, left, L, d_hidden, d_msa);
    linear_f32(cublas, stream, msa_n, w.proj_right_w, w.proj_right_b, right, L, d_hidden, d_msa);
    outer_product_ll_kernel<<<(L * L * Dh2 + 255) / 256, 256, 0, stream>>>(left, right, outer, L, d_hidden);
    linear_f32(cublas, stream, outer, w.proj_out_w, w.proj_out_b, out, L * L, d_pair, Dh2);
    add_inplace_kernel<<<(L * L * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out, L * L * d_pair);
}

struct TriMulWeights {
    const float *norm_w, *norm_b;
    const float *left_proj_w, *left_proj_b;
    const float *right_proj_w, *right_proj_b;
    const float *left_gate_w, *left_gate_b;
    const float *right_gate_w, *right_gate_b;
    const float *gate_w, *gate_b;
    const float *norm_out_w, *norm_out_b;
    const float *out_proj_w, *out_proj_b;
};

// RF2 TriangleMultiplication (with 1/L scaling matching rf2/network/Attention_module.py!)
inline void run_trimul_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* pair_inout, // [L, L, d_pair]
    const TriMulWeights& w,
    int L, int d_pair, int d_hidden, bool outgoing,
    DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    float* out_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);

    launch_layernorm_f32(pair_inout, w.norm_w, w.norm_b, pair_n, LL, d_pair, kRfLnEps, stream);

    {
        ArenaScope s_gemm(scratch);
        float* left_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        float* right_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        {
            ArenaScope s_proj(scratch);
            float* buf = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
            float* tmp_g = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);

            linear_f32(cublas, stream, pair_n, w.left_proj_w, w.left_proj_b, buf, LL, d_hidden, d_pair);
            linear_f32(cublas, stream, pair_n, w.left_gate_w, w.left_gate_b, tmp_g, LL, d_hidden, d_pair, false, true);
            mul_inplace_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, tmp_g, LL * d_hidden);
            permute_lld_to_dll_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, left_d, L, d_hidden);

            linear_f32(cublas, stream, pair_n, w.right_proj_w, w.right_proj_b, buf, LL, d_hidden, d_pair);
            linear_f32(cublas, stream, pair_n, w.right_gate_w, w.right_gate_b, tmp_g, LL, d_hidden, d_pair, false, true);
            mul_inplace_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, tmp_g, LL * d_hidden);
            permute_lld_to_dll_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(buf, right_d, L, d_hidden);
        }

        float alpha = 1.0f / static_cast<float>(L);
        float zero = 0.0f;
        if (outgoing) {
            // out_d[d, i, j] = (1/L) * sum_k left_d[d, i, k] * right_d[d, j, k]
            // Row-major C = A @ B^T => Col-major C^T = B @ A^T: op(B)=T, op(A)=N
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                L, L, L, &alpha,
                right_d, CUDA_R_32F, L, LL,
                left_d, CUDA_R_32F, L, LL,
                &zero,
                out_d, CUDA_R_32F, L, LL,
                d_hidden, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        } else {
            // out_d[d, i, j] = (1/L) * sum_k left_d[d, k, i] * right_d[d, k, j]
            // Row-major C = A^T @ B => Col-major C^T = B^T @ A: op(B)=N, op(A)=T
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                L, L, L, &alpha,
                right_d, CUDA_R_32F, L, LL,
                left_d, CUDA_R_32F, L, LL,
                &zero,
                out_d, CUDA_R_32F, L, LL,
                d_hidden, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    float* out_lld = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    float* out_ln = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    float* out_proj = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    float* gate = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

    permute_dll_to_lld_kernel<<<(LL * d_hidden + 255) / 256, 256, 0, stream>>>(out_d, out_lld, L, d_hidden);
    launch_layernorm_f32(out_lld, w.norm_out_w, w.norm_out_b, out_ln, LL, d_hidden, kRfLnEps, stream);
    linear_f32(cublas, stream, out_ln, w.out_proj_w, w.out_proj_b, out_proj, LL, d_pair, d_hidden);
    linear_f32(cublas, stream, pair_n, w.gate_w, w.gate_b, gate, LL, d_pair, d_pair, false, true);
    add_gated_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, gate, out_proj, LL * d_pair);
}

struct BiasedAxialAttnWeights {
    const float *norm_pair_w, *norm_pair_b;
    const float *norm_bias_w, *norm_bias_b;
    const float *to_q_w, *to_k_w, *to_v_w, *to_b_w;
    const float *to_g_w, *to_g_b;
    const float *to_out_w, *to_out_b;
};

// Tied BiasedAxialAttention (is_row=true or false)
// RF2_Ab: sqrt_l_norm=false (1/(L*sqrt(D))), transpose_out_ni=false (out[n,i])
// RFdiffusion_Ab: sqrt_l_norm=true (1/(sqrt(L)*sqrt(D))), transpose_out_ni=true (out[i,n])
inline void run_biased_axial_attn_add_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    float* pair_inout,     // [L, L, d_pair]
    const float* bias_in,  // [L, L, d_bias]
    const BiasedAxialAttnWeights& w,
    int L, int d_pair, int d_bias, int H, int D, bool is_row,
    DeviceArena& scratch,
    bool sqrt_l_norm = false,
    bool transpose_out_ni = false) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int HD = H * D;
    int total_qkv = LL * HD;

    // Live across attention: G, V_hnld, attn
    float* G = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
    float* V_hnld = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    float* attn = scratch.alloc<float>(static_cast<size_t>(H) * LL);

    // 1. Compute attention matrix (Q, K, B, pair_n, bias_n all freed once attn is ready!)
    {
        ArenaScope s_qkb(scratch);
        float* B_llh = scratch.alloc<float>(static_cast<size_t>(LL) * H);
        {
            ArenaScope s_b(scratch);
            const float* bias_src = bias_in;
            if (is_row) {
                float* bias_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
                transpose_pair_ij_kernel<<<(LL * d_bias + 255) / 256, 256, 0, stream>>>(bias_in, bias_t, L, d_bias);
                bias_src = bias_t;
            }
            float* bias_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
            launch_layernorm_f32(bias_src, w.norm_bias_w, w.norm_bias_b, bias_n, LL, d_bias, kRfLnEps, stream);
            linear_f32(cublas, stream, bias_n, w.to_b_w, nullptr, B_llh, LL, H, d_bias);
        }

        float* Q_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        float* K_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        {
            ArenaScope s_proj(scratch);
            float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
            {
                ArenaScope s_pt(scratch);
                const float* pair_src = pair_inout;
                if (is_row) {
                    float* pair_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
                    transpose_pair_ij_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, pair_t, L, d_pair);
                    pair_src = pair_t;
                }
                launch_layernorm_f32(pair_src, w.norm_pair_w, w.norm_pair_b, pair_n, LL, d_pair, kRfLnEps, stream);
            }

            linear_f32(cublas, stream, pair_n, w.to_g_w, w.to_g_b, G, LL, HD, d_pair, false, true);

            float* tmp_qkv = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
            linear_f32(cublas, stream, pair_n, w.to_q_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hlnd_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, Q_hlnd, L, L, H, D);

            linear_f32(cublas, stream, pair_n, w.to_k_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hlnd_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, K_hlnd, L, L, H, D);

            linear_f32(cublas, stream, pair_n, w.to_v_w, nullptr, tmp_qkv, LL, HD, d_pair);
            permute_nlhd_to_hnld_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(tmp_qkv, V_hnld, L, L, H, D);
        }

        // Tied attention: attn[h, i, j] = scale * sum_{n,d} Q_hlnd[h, i, n*D+d] * K_hlnd[h, j, n*D+d]
        int LD = L * D;
        float denom_l = sqrt_l_norm ? sqrtf(static_cast<float>(L)) : static_cast<float>(L);
        float scale = 1.0f / (denom_l * sqrtf(static_cast<float>(D)));
        float zero = 0.0f;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            L, L, LD, &scale,
            K_hlnd, CUDA_R_32F, LD, static_cast<long long>(L) * LD,
            Q_hlnd, CUDA_R_32F, LD, static_cast<long long>(L) * LD,
            &zero,
            attn, CUDA_R_32F, L, LL,
            H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        add_bias_to_hll_kernel<<<(H * LL + 255) / 256, 256, 0, stream>>>(attn, B_llh, L, H);
        launch_softmax_rows_f32(attn, H * L, L, stream);
    }

    // 2. out_hnld[h, n, i, d] = sum_j attn[h, i, j] * V_hnld[h, n, j, d]
    float* out_hnld = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    float* out_nlhd = scratch.alloc<float>(static_cast<size_t>(LL) * HD);
    float* out_p = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

    float one = 1.0f;
    float zero = 0.0f;
    for (int h = 0; h < H; ++h) {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, L, L, &one,
            V_hnld + static_cast<size_t>(h) * LL * D, CUDA_R_32F, D, static_cast<long long>(L) * D,
            attn + static_cast<size_t>(h) * LL, CUDA_R_32F, L, 0,
            &zero,
            out_hnld + static_cast<size_t>(h) * LL * D, CUDA_R_32F, D, static_cast<long long>(L) * D,
            L, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    if (transpose_out_ni) {
        permute_hnld_to_lnhd_gated_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(out_hnld, G, out_nlhd, L, L, H, D);
    } else {
        permute_hnld_to_nlhd_gated_kernel<<<(total_qkv + 255) / 256, 256, 0, stream>>>(out_hnld, G, out_nlhd, L, L, H, D);
    }
    linear_f32(cublas, stream, out_nlhd, w.to_out_w, w.to_out_b, out_p, LL, d_pair, HD);

    if (is_row) {
        float* out_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
        transpose_pair_ij_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(out_p, out_t, L, d_pair);
        add_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out_t, LL * d_pair);
    } else {
        add_inplace_kernel<<<(LL * d_pair + 255) / 256, 256, 0, stream>>>(pair_inout, out_p, LL * d_pair);
    }
}

struct SCPredWeights {
    const float *norm_s0_w, *norm_s0_b;
    const float *norm_si_w, *norm_si_b;
    const float *lin_s0_w, *lin_s0_b;
    const float *lin_si_w, *lin_si_b;
    const float *lin1_w, *lin1_b;
    const float *lin2_w, *lin2_b;
    const float *lin3_w, *lin3_b;
    const float *lin4_w, *lin4_b;
    const float *lin_out_w, *lin_out_b;
};

// SCPred: predicts [L, 10, 2] torsion angles
// Note: RFdiffusion SCPred uses in-place F.relu_(si) before residual add; RF2 uses out-of-place F.relu(si)!
inline void run_sc_pred_f32(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* seq_in,   // [L, d_msa]
    const float* state_in, // [L, d_state]
    const SCPredWeights& w,
    float* alpha_out,      // [L, 20]
    int L, int d_msa, int d_state, int d_hidden,
    DeviceArena& scratch,
    bool inplace_relu = false) {
    float* seq_n = scratch.alloc<float>(L * d_msa);
    float* st_n = scratch.alloc<float>(L * d_state);
    float* si = scratch.alloc<float>(L * d_hidden);
    float* tmp = scratch.alloc<float>(L * d_hidden);
    float* act = scratch.alloc<float>(L * d_hidden);

    launch_layernorm_f32(seq_in, w.norm_s0_w, w.norm_s0_b, seq_n, L, d_msa, kRfLnEps, stream);
    launch_layernorm_f32(state_in, w.norm_si_w, w.norm_si_b, st_n, L, d_state, kRfLnEps, stream);
    linear_f32(cublas, stream, seq_n, w.lin_s0_w, w.lin_s0_b, si, L, d_hidden, d_msa);
    linear_f32(cublas, stream, st_n, w.lin_si_w, w.lin_si_b, tmp, L, d_hidden, d_state);
    int n = L * d_hidden;
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, tmp, n);

    // Block 1: si += lin2(relu(lin1(relu(si))))
    if (inplace_relu) {
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
        linear_f32(cublas, stream, si, w.lin1_w, w.lin1_b, tmp, L, d_hidden, d_hidden, true, false);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(act, si, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(act, n);
        linear_f32(cublas, stream, act, w.lin1_w, w.lin1_b, tmp, L, d_hidden, d_hidden, true, false);
    }
    linear_f32(cublas, stream, tmp, w.lin2_w, w.lin2_b, act, L, d_hidden, d_hidden);
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, act, n);

    // Block 2: si += lin4(relu(lin3(relu(si))))
    if (inplace_relu) {
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
        linear_f32(cublas, stream, si, w.lin3_w, w.lin3_b, tmp, L, d_hidden, d_hidden, true, false);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(act, si, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(act, n);
        linear_f32(cublas, stream, act, w.lin3_w, w.lin3_b, tmp, L, d_hidden, d_hidden, true, false);
    }
    linear_f32(cublas, stream, tmp, w.lin4_w, w.lin4_b, act, L, d_hidden, d_hidden);
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, act, n);

    // Out: lin_out(relu(si))
    relu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(si, n);
    linear_f32(cublas, stream, si, w.lin_out_w, w.lin_out_b, alpha_out, L, 20, d_hidden);
}

// ============================================================================
// Graph builders (zero DGL!) matching rf2/network/util_module.py
// ============================================================================

// Full off-diagonal graph: all (i, j) with i != j (exact match with make_full_graph & make_topk_graph(top_k=-1))
__global__ inline void build_full_graph_edges_kernel(
    const float* __restrict__ xyz,      // [L, atom_stride, 3]
    const float* __restrict__ pair_e,   // [L, L, E_dim]
    int32_t* __restrict__ src_out,      // [L*(L-1)]
    int32_t* __restrict__ dst_out,      // [L*(L-1)]
    float* __restrict__ rel_pos_out,    // [L*(L-1), 3]
    float* __restrict__ edge_feat_out,  // [L*(L-1), E_dim]
    int L, int atom_stride, int atom_offset, int E_dim) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int E = L * (L - 1);
    if (e >= E) return;
    int i = e / (L - 1);
    int r = e % (L - 1);
    int j = (r < i) ? r : (r + 1);

    src_out[e] = i;
    dst_out[e] = j;
    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
    rel_pos_out[e * 3 + 0] = pj[0] - pi[0];
    rel_pos_out[e * 3 + 1] = pj[1] - pi[1];
    rel_pos_out[e * 3 + 2] = pj[2] - pi[2];

    const float* ef_src = pair_e + (static_cast<size_t>(i) * L + j) * E_dim;
    float* ef_dst = edge_feat_out + static_cast<size_t>(e) * E_dim;
    for (int c = 0; c < E_dim; ++c) ef_dst[c] = ef_src[c];
}

// Compute boolean adjacency cond[i, j] matching make_topk_graph(xyz, pair, idx, top_k, kmin=32, eps=1e-6)
__global__ inline void compute_topk_adj_kernel(
    const float* __restrict__ xyz,    // [L, atom_stride, 3]
    const int32_t* __restrict__ idx,  // [L]
    float* __restrict__ D_work,       // [L, L] scratch
    uint8_t* __restrict__ adj,        // [L, L] output 0/1
    int L, int atom_stride, int atom_offset, int top_k, int kmin) {
    int i = blockIdx.x;
    if (i >= L) return;
    int tid = threadIdx.x;
    int eff_k = (top_k <= 0 || top_k >= L - 1) ? (L - 1) : top_k;

    const float* pi = xyz + (static_cast<size_t>(i) * atom_stride + atom_offset) * 3;
    float xi = pi[0], yi = pi[1], zi = pi[2];
    int idxi = idx[i];
    float* row = D_work + static_cast<size_t>(i) * L;
    uint8_t* arow = adj + static_cast<size_t>(i) * L;

    for (int j = tid; j < L; j += blockDim.x) {
        if (i == j) {
            row[j] = 1e9f;
            arow[j] = 0;
        } else {
            const float* pj = xyz + (static_cast<size_t>(j) * atom_stride + atom_offset) * 3;
            float dx = xi - pj[0], dy = yi - pj[1], dz = zi - pj[2];
            int sep = abs(idx[j] - idxi);
            row[j] = sqrtf(dx * dx + dy * dy + dz * dz) + static_cast<float>(sep) * 1e-6f;
            arow[j] = (sep < kmin) ? 1 : 0;
        }
    }
    __syncthreads();

    if (eff_k == L - 1) {
        for (int j = tid; j < L; j += blockDim.x) {
            if (i != j) arow[j] = 1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    for (int k = 0; k < eff_k; ++k) {
        float bv = FLT_MAX;
        int bj = L;
        for (int j = tid; j < L; j += blockDim.x) {
            float v = row[j];
            if (v < bv || (v == bv && j < bj)) {
                bv = v;
                bj = j;
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bj;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] < s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int chosen = s_idx[0];
            if (chosen < L) {
                arow[chosen] = 1;
                row[chosen] = FLT_MAX;
            }
        }
        __syncthreads();
    }
}

} // namespace rfantibody
} // namespace cudesign
