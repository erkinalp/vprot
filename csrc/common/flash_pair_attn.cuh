#pragma once
// Shared FlashAttention-2 with Pair Bias & Sigmoid Output Gate (FlashAttnPairBias).
// Adapted from sokrypton/colabfold-cuda (af3/src/flash.cuh):
//
//   "THE BEER-WARE LICENSE" (Revision 42):
//   Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
//   retain this notice you can do whatever you want with this stuff. If we meet
//   some day, and you think this stuff is worth it, you can buy me a beer in
//   return.
//
// Generalized cleanly for cuDesign's BoltzGen-1 Pairformer TriAttn (starting & zero-transpose ending),
// 24-layer EDM DiT (D=48, H=16, batched B>=1), and 6-layer AtomEncoder/AtomDecoder
// (D=32, H=4, Q=32, K=128 with on-the-fly windowed atom KV indexing!).

#include "cuda_utils.cuh"
#include "mma_ptx.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cudesign {

// Pre-packed FP16 fused QKV+G weights [4*D_tot, C_in] + O weight [C_out, D_tot] for FlashAttnPairBias
struct FusedAttnPacked {
    int C_in = 0;
    int D_tot = 0; // H * hd
    int C_out = 0;
    __half* d_wqkvg = nullptr; // [4 * D_tot, C_in] row-major FP16
    __half* d_wo = nullptr;    // [C_out, D_tot] row-major FP16
    __half* d_wbias = nullptr; // [H, C_in] row-major FP16 (optional, used by TriAttn)
};

namespace detail {

__global__ inline void pack_qkvgo_f16_kernel(
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const float* __restrict__ gw,
    const float* __restrict__ ow,
    const float* __restrict__ bw,
    __half* __restrict__ dst_qkvg,
    __half* __restrict__ dst_o,
    __half* __restrict__ dst_b,
    int C_in, int D_tot, int C_out, int H_bias) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_q = static_cast<size_t>(D_tot) * C_in;
    size_t n_qkvg = 4 * n_q;
    size_t n_o = static_cast<size_t>(C_out) * D_tot;
    size_t n_b = bw ? (static_cast<size_t>(H_bias) * C_in) : 0;
    if (idx < n_qkvg) {
        int part = static_cast<int>(idx / n_q);
        size_t off = idx - static_cast<size_t>(part) * n_q;
        const float* src = (part == 0) ? qw : (part == 1 ? kw : (part == 2 ? vw : gw));
        dst_qkvg[idx] = __float2half_rn(src[off]);
    } else if (idx < n_qkvg + n_o) {
        dst_o[idx - n_qkvg] = __float2half_rn(ow[idx - n_qkvg]);
    } else if (idx < n_qkvg + n_o + n_b) {
        dst_b[idx - n_qkvg - n_o] = __float2half_rn(bw[idx - n_qkvg - n_o]);
    }
}

// Convert FP32 LN(X) directly to FP16 [rows, C] (exact FP32 stats!)
__global__ inline void layernorm_f32_to_f16_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    __half* __restrict__ Y,
    int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + static_cast<size_t>(r) * C;
    __half* yr = Y + static_cast<size_t>(r) * C;
    __shared__ float s_sum[8];
    __shared__ float s_mean, s_inv;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += xr[c];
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
        float d = xr[c] - mean;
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
        float v = (xr[c] - mean) * inv;
        if (W) v *= W[c];
        if (B) v += B[c];
        yr[c] = __float2half_rn(v);
    }
}

// Single-pass fused LayerNorm(a) * sigmoid(s_scale) + s_bias -> FP16
__global__ inline void layernorm_adaln_to_f16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ s_scale,
    const float* __restrict__ s_bias,
    __half* __restrict__ out,
    int rows, int C, int cond_rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* ar = a + static_cast<size_t>(r) * C;
    int cr = (cond_rows > 0 && cond_rows < rows) ? (r % cond_rows) : r;
    const float* sc_r = s_scale + static_cast<size_t>(cr) * C;
    const float* bi_r = s_bias + static_cast<size_t>(cr) * C;
    __half* orow = out + static_cast<size_t>(r) * C;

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
        orow[c] = __float2half_rn(sig * an + bi_r[c]);
    }
}

// Transpose [B_bias, Q, K, H] (FP32) -> [H, B_bias, Q, K_stride] (FP16 * LOG2E).
// If transpose_qk=true (TriAttnEnd): reads [k, q, h] when writing [h, q, k]!
__global__ inline void pack_bias_log2e_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int B_bias, int Q, int K, int K_stride, int H, bool transpose_qk) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(H) * B_bias * Q * K_stride;
    if (idx >= total) return;
    int k = static_cast<int>(idx % K_stride);
    size_t tmp = idx / K_stride;
    int q = static_cast<int>(tmp % Q);
    tmp /= Q;
    int b = static_cast<int>(tmp % B_bias);
    int h = static_cast<int>(tmp / B_bias);
    if (k >= K) {
        dst[idx] = __float2half_rn(0.0f);
        return;
    }
    size_t s_idx;
    if (transpose_qk) {
        // B_bias == 1, Q == K
        s_idx = (static_cast<size_t>(k) * Q + q) * H + h;
    } else {
        s_idx = ((static_cast<size_t>(b) * Q + q) * K + k) * H + h;
    }
    dst[idx] = __float2half_rn(src[s_idx] * ptx::kLog2E);
}

inline void linear_f16_f16out(cublasHandle_t cublas, cudaStream_t stream,
                              const __half* X, const __half* W,
                              __half* Y, int M, int N, int K, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline void linear_f16_f32out(cublasHandle_t cublas, cudaStream_t stream,
                              const __half* X, const __half* W,
                              float* Y, int M, int N, int K, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

template <int D>
__host__ __device__ constexpr int fa_ldk() {
    return (D == 32) ? 32 : (D + 8);
}

template <int D>
__device__ __forceinline__ int fa_kv_off(int r, int c) {
    if constexpr (D == 32) return r * 32 + (c ^ (((r >> 1) & 3) << 3));
    else return r * (D + 8) + c;
}

template <int D, int WARPS, int BK>
__host__ __device__ constexpr size_t fa_stage_bytes() {
    return (static_cast<size_t>(2) * BK * fa_ldk<D>()
          + static_cast<size_t>(16 * WARPS) * (BK + 8)) * sizeof(__half)
         + static_cast<size_t>(BK) * sizeof(float);
}

// ============================================================================
// Core SRAM-Tiled FlashAttention-2 with Pair Bias & Sigmoid Output Gate
//
// Modes:
//   - STRIDED=false, WINDOWED_KV=false: Dense [B_rows, Q_len, 4*W] -> [B_rows, Q_len, W]
//       Used for TriAttnStart (B_rows=N, Q=K=N, D=32) & DiT (B_rows=B_samp, Q=K=N, D=48).
//   - STRIDED=true, WINDOWED_KV=false: Strided rows/positions for zero-transpose TriAttnEnd!
//       qkvg[pos * posStride + row * rowStride + role*W + h*D]
//   - WINDOWED_KV=true (STRIDED=false): BoltzGen AtomEnc/AtomDec (Q_len=32, K_len=128, D=32)!
//       qkvg is flat [B_samp, M_atoms, 4*W], K/V gathered on the fly via src = k_win*32 - 48 + j!
// ============================================================================
template <int D, int WARPS, int BK, bool HAS_MASK, bool STRIDED, bool WINDOWED_KV>
__global__ void __launch_bounds__(WARPS * 32) flash_pair_attn_kernel(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ bias_h16, // [H, B_bias, Q_len, K_stride] (pre-scaled by LOG2E!)
    const float* __restrict__ mask,      // [B_mask, K_len] or [N, N] for TriAttn
    const float* __restrict__ q_bias,    // [H*D] or nullptr
    __half* __restrict__ out,            // [B_rows, Q_len, W] (or strided)
    int Q_len, int K_len, int K_stride, int H,
    int B_rows, int B_bias, int M_atoms, int K_win,
    bool tr_mask, int mask_row_stride, float scale, float neg_inf_log2,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride) {

    constexpr int BQ = 16 * WARPS;
    constexpr int LDK = fa_ldk<D>();
    constexpr int LDB = BK + 8;
    constexpr int NT = WARPS * 32;
    constexpr size_t STAGE = fa_stage_bytes<D, WARPS, BK>();

    extern __shared__ __align__(16) unsigned char smem[];
    auto Kst = [&](int s) -> __half* { return reinterpret_cast<__half*>(smem + s * STAGE); };
    auto Vst = [&](int s) -> __half* { return Kst(s) + BK * LDK; };
    auto Bst = [&](int s) -> __half* { return Vst(s) + BK * LDK; };
    auto Mst = [&](int s) -> float* { return reinterpret_cast<float*>(Bst(s) + BQ * LDB); };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    // Head is slowest index in blockIdx.y so bias planes stay L2-hot across rows!
    const int h = static_cast<int>(blockIdx.y / B_rows);
    const int r = static_cast<int>(blockIdx.y % B_rows);
    const int b_bias = (B_bias == 1) ? 0 : (r % B_bias);

    const int W = H * D;
    const int W4 = 4 * W;
    const int q0 = static_cast<int>(blockIdx.x) * BQ;
    const bool warp_live = (q0 + warp * 16 < Q_len);

    // For WINDOWED_KV: r = bs * K_win + kw
    const int bs_win = WINDOWED_KV ? (r / K_win) : 0;
    const int kw_win = WINDOWED_KV ? (r % K_win) : 0;

    auto q_base_ptr = [&]() -> const __half* {
        if constexpr (STRIDED) return qkvg + static_cast<size_t>(r) * rowStride + h * D;
        else if constexpr (WINDOWED_KV) return qkvg + (static_cast<size_t>(bs_win) * M_atoms + kw_win * 32) * W4 + h * D;
        else return qkvg + static_cast<size_t>(r) * Q_len * W4 + h * D;
    };
    const __half* base = q_base_ptr();
    const __half* bias_plane = bias_h16 + (static_cast<size_t>(h) * B_bias + b_bias) * Q_len * K_stride;

    auto pos_off = [&](int p) -> size_t {
        if constexpr (STRIDED) return static_cast<size_t>(p) * posStride;
        else return static_cast<size_t>(p) * W4;
    };
    auto out_off = [&](int p) -> size_t {
        if constexpr (STRIDED) return static_cast<size_t>(r) * outRowStride + static_cast<size_t>(p) * outPosStride + h * D;
        else return (static_cast<size_t>(r) * Q_len + p) * W + h * D;
    };

    constexpr int KV_CHUNKS = BK * (D / 8);
    constexpr int KV_PER = (KV_CHUNKS + NT - 1) / NT;
    constexpr int B_CHUNKS = BQ * (BK / 8);
    static_assert(B_CHUNKS % NT == 0, "B_CHUNKS must be divisible by NT");
    constexpr int B_PER = B_CHUNKS / NT;

    auto issue = [&](int j0, int st) {
        __half* Ks = Kst(st);
        __half* Vs = Vst(st);
        __half* Bs = Bst(st);
        float* Ms = Mst(st);

        #pragma unroll
        for (int k = 0; k < KV_PER; ++k) {
            int u = k * NT + threadIdx.x;
            if (KV_CHUNKS % NT != 0 && u >= KV_CHUNKS) break;
            int jj = u / (D / 8);
            int c = (u % (D / 8)) * 8;
            int jg = j0 + jj;
            int dst_off = fa_kv_off<D>(jj, c);
            if constexpr (WINDOWED_KV) {
                int src_atom = kw_win * 32 - 48 + jg;
                bool ok = (jg < K_len && src_atom >= 0 && src_atom < M_atoms);
                const __half* kvp = ok ? (qkvg + (static_cast<size_t>(bs_win) * M_atoms + src_atom) * W4 + W + h * D + c) : base;
                ptx::cp_async16(Ks + dst_off, kvp, ok);
                ptx::cp_async16(Vs + dst_off, kvp + W, ok);
            } else {
                bool ok = (jg < K_len);
                const __half* kvp = ok ? (base + pos_off(jg) + W + c) : base;
                ptx::cp_async16(Ks + dst_off, kvp, ok);
                ptx::cp_async16(Vs + dst_off, kvp + W, ok);
            }
        }

        #pragma unroll
        for (int k = 0; k < B_PER; ++k) {
            int u = k * NT + threadIdx.x;
            int qi = u / (BK / 8);
            int c = (u % (BK / 8)) * 8;
            int i = q0 + qi;
            int jg = j0 + c;
            bool ok = (i < Q_len && jg < K_stride);
            const __half* bp = ok ? (bias_plane + static_cast<size_t>(i) * K_stride + jg) : bias_plane;
            ptx::cp_async16(Bs + qi * LDB + c, bp, ok);
        }

        if constexpr (HAS_MASK) {
            #pragma unroll
            for (int jj = static_cast<int>(threadIdx.x); jj < BK; jj += NT) {
                int jg = j0 + jj;
                if (jg >= K_len) {
                    Ms[jj] = -1e9f;
                } else if (mask) {
                    float mv;
                    if constexpr (WINDOWED_KV) {
                        mv = mask[static_cast<size_t>(b_bias) * K_len + jg];
                    } else if (tr_mask) {
                        mv = mask[static_cast<size_t>(jg) * K_len + r];
                    } else {
                        mv = mask[static_cast<size_t>(r) * mask_row_stride + jg];
                    }
                    Ms[jj] = (mv > 0.5f) ? 0.0f : neg_inf_log2;
                } else {
                    Ms[jj] = 0.0f;
                }
            }
        }
        ptx::cp_commit();
    };

    // Issue tile 0 prefetch while loading Q fragments into registers!
    issue(0, 0);

    const int i0 = q0 + warp * 16 + g;
    const int i1 = i0 + 8;
    const float q_scale = scale * ptx::kLog2E;
    auto load_q2 = [&](int i, int e) -> uint32_t {
        if (i >= Q_len) return 0u;
        __half2 v = *reinterpret_cast<const __half2*>(base + pos_off(i) + e);
        float2 f = __half22float2(v);
        if (q_bias) {
            f.x += q_bias[h * D + e];
            f.y += q_bias[h * D + e + 1];
        }
        return ptx::pack_h2(f.x * q_scale, f.y * q_scale);
    };
    uint32_t qa[D / 16][4];
    #pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
        int e = ks * 16 + tig * 2;
        qa[ks][0] = load_q2(i0, e);
        qa[ks][1] = load_q2(i1, e);
        qa[ks][2] = load_q2(i0, e + 8);
        qa[ks][3] = load_q2(i1, e + 8);
    }

    float o[D / 8][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float lsum0 = 0.0f, lsum1 = 0.0f;
    const int tiles = (K_len + BK - 1) / BK;

    for (int tile = 0; tile < tiles; ++tile) {
        int st = tile & 1;
        ptx::cp_wait<0>();
        __syncthreads();
        if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);

        if (warp_live) {
            const __half* Ks = Kst(st);
            const __half* Vs = Vst(st);
            const __half* Bs = Bst(st);
            const float* Ms = Mst(st);
            const __half* rowp = Bs + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;

            float sv[BK / 8][4];
            #pragma unroll
            for (int nt = 0; nt < BK / 8; nt += 2) {
                uint32_t r4[4];
                ptx::ldsm4(r4, rowp + nt * 8);
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    int jj = (nt + s) * 8 + tig * 2;
                    float2 u = __half22float2(ptx::as_h2(r4[2 * s]));
                    float2 v = __half22float2(ptx::as_h2(r4[2 * s + 1]));
                    if constexpr (HAS_MASK) {
                        float ma = Ms[jj];
                        float mb = Ms[jj + 1];
                        u.x += ma; u.y += mb;
                        v.x += ma; v.y += mb;
                    } else if (tile == tiles - 1) {
                        int jg = tile * BK + jj;
                        if (jg >= K_len) { u.x = v.x = -1e9f; }
                        if (jg + 1 >= K_len) { u.y = v.y = -1e9f; }
                    }
                    sv[nt + s][0] = u.x; sv[nt + s][1] = u.y;
                    sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
                }

                if constexpr (D == 48) {
                    uint32_t kb0[4], kb1[4], kb2[4];
                    ptx::ldsm4(kb0, Ks + (nt * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
                    ptx::ldsm4(kb1, Ks + ((nt + 1) * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
                    ptx::ldsm4(kb2, Ks + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LDK + 32 + ((lane >> 3) & 1) * 8);
                    ptx::mma16816_f32_f16(sv[nt],     qa[0], kb0[0], kb0[1]);
                    ptx::mma16816_f32_f16(sv[nt],     qa[1], kb0[2], kb0[3]);
                    ptx::mma16816_f32_f16(sv[nt + 1], qa[0], kb1[0], kb1[1]);
                    ptx::mma16816_f32_f16(sv[nt + 1], qa[1], kb1[2], kb1[3]);
                    ptx::mma16816_f32_f16(sv[nt],     qa[2], kb2[0], kb2[1]);
                    ptx::mma16816_f32_f16(sv[nt + 1], qa[2], kb2[2], kb2[3]);
                } else {
                    static_assert(D == 32, "Only D=32 and D=48 supported");
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        uint32_t kb[4];
                        ptx::ldsm4(kb, Ks + fa_kv_off<32>((nt + s) * 8 + (lane & 7), (lane >> 3) * 8));
                        ptx::mma16816_f32_f16(sv[nt + s], qa[0], kb[0], kb[1]);
                        ptx::mma16816_f32_f16(sv[nt + s], qa[1], kb[2], kb[3]);
                    }
                }
            }

            // Tree reduction for tile row maxima
            float r0m[BK / 8], r1m[BK / 8];
            #pragma unroll
            for (int nt = 0; nt < BK / 8; ++nt) {
                r0m[nt] = fmaxf(sv[nt][0], sv[nt][1]);
                r1m[nt] = fmaxf(sv[nt][2], sv[nt][3]);
            }
            #pragma unroll
            for (int cnt = BK / 8; cnt > 1; cnt = (cnt + 1) / 2) {
                #pragma unroll
                for (int nt = 0; nt < cnt / 2; ++nt) {
                    r0m[nt] = fmaxf(r0m[nt], r0m[cnt - 1 - nt]);
                    r1m[nt] = fmaxf(r1m[nt], r1m[cnt - 1 - nt]);
                }
            }
            float t0 = r0m[0], t1 = r1m[0];
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 1));
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 1));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 2));

            uint32_t vb[2][4];
            ptx::ldsm4t(vb[0], Vs + fa_kv_off<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));

            float n0, n1;
            if (tile == 0) {
                n0 = t0; n1 = t1;
                m0 = n0; m1 = n1;
            } else {
                n0 = fmaxf(m0, t0); n1 = fmaxf(m1, t1);
                float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
                m0 = n0; m1 = n1;
                #pragma unroll
                for (int et = 0; et < D / 8; ++et) {
                    o[et][0] *= c0; o[et][1] *= c0;
                    o[et][2] *= c1; o[et][3] *= c1;
                }
                lsum0 *= c0;
                lsum1 *= c1;
            }

            // Compute P = 2^(S - max) via ex2.approx.f16x2 and accumulate O += P @ V
            #pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                uint32_t pa[4] = {
                    ptx::ex2_f16x2(ptx::pack_h2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)),
                    ptx::ex2_f16x2(ptx::pack_h2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                    ptx::ex2_f16x2(ptx::pack_h2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                    ptx::ex2_f16x2(ptx::pack_h2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1))
                };
                // Row sum of P using MMA with all-ones B fragment!
                {
                    float ls[4] = {lsum0, 0.0f, lsum1, 0.0f};
                    ptx::mma16816_f32_f16(ls, pa, ptx::kOnesH2, ptx::kOnesH2);
                    lsum0 = ls[0];
                    lsum1 = ls[2];
                }
                #pragma unroll
                for (int et = 0; et < D / 8; et += 2) {
                    const int cur = (t * (D / 16) + (et >> 1)) & 1;
                    if (et + 2 < D / 8) {
                        ptx::ldsm4t(vb[cur ^ 1], Vs + fa_kv_off<D>(
                            t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                            (et + 2 + (lane >> 4)) * 8));
                    } else if (t + 1 < BK / 16) {
                        ptx::ldsm4t(vb[cur ^ 1], Vs + fa_kv_off<D>(
                            (t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                            (lane >> 4) * 8));
                    }
                    ptx::mma16816_f32_f16(o[et],     pa, vb[cur][0], vb[cur][1]);
                    ptx::mma16816_f32_f16(o[et + 1], pa, vb[cur][2], vb[cur][3]);
                }
            }
        }
    }

    if (!warp_live) return;
    float inv0 = (lsum0 > 0.0f) ? (1.0f / lsum0) : 0.0f;
    float inv1 = (lsum1 > 0.0f) ? (1.0f / lsum1) : 0.0f;

    // Load output gates from qkvg[3*W..] first, then write gated FP16 output!
    __half2 ga[D / 8], gb[D / 8];
    #pragma unroll
    for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        ga[et] = (i0 < Q_len) ? *reinterpret_cast<const __half2*>(base + pos_off(i0) + 3 * W + e) : __half2{};
        gb[et] = (i1 < Q_len) ? *reinterpret_cast<const __half2*>(base + pos_off(i1) + 3 * W + e) : __half2{};
    }
    #pragma unroll
    for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        float2 a = __half22float2(ga[et]);
        float2 b = __half22float2(gb[et]);
        if (i0 < Q_len) {
            *reinterpret_cast<__half2*>(out + out_off(i0) + e) =
                __floats2half2_rn(o[et][0] * inv0 * ptx::fast_sigmoid(a.x),
                                  o[et][1] * inv0 * ptx::fast_sigmoid(a.y));
        }
        if (i1 < Q_len) {
            *reinterpret_cast<__half2*>(out + out_off(i1) + e) =
                __floats2half2_rn(o[et][2] * inv1 * ptx::fast_sigmoid(b.x),
                                  o[et][3] * inv1 * ptx::fast_sigmoid(b.y));
        }
    }
}

} // namespace detail

// Owned cache of fused QKV+G+O (+bias) FP16 weights for TriAttn, DiT, and AtomEnc/Dec
class FusedAttnCache {
public:
    FusedAttnCache() = default;
    ~FusedAttnCache() { clear(); }
    FusedAttnCache(const FusedAttnCache&) = delete;
    FusedAttnCache& operator=(const FusedAttnCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedAttnPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add(const float* qw, const float* kw, const float* vw, const float* gw,
             const float* ow, const float* bw,
             int C_in, int D_tot, int C_out, int H_bias, cudaStream_t stream) {
        if (by_key_.count(qw)) return;
        size_t n_qkvg = static_cast<size_t>(4) * D_tot * C_in;
        size_t n_o = static_cast<size_t>(C_out) * D_tot;
        size_t n_b = bw ? (static_cast<size_t>(H_bias) * C_in) : 0;
        size_t tot = n_qkvg + n_o + n_b;
        __half* slab = nullptr;
        CUDA_CHECK(cudaMalloc(&slab, tot * sizeof(__half)));
        allocs_.push_back(slab);
        FusedAttnPacked pw;
        pw.C_in = C_in;
        pw.D_tot = D_tot;
        pw.C_out = C_out;
        pw.d_wqkvg = slab;
        pw.d_wo = slab + n_qkvg;
        pw.d_wbias = bw ? (slab + n_qkvg + n_o) : nullptr;
        detail::pack_qkvgo_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            qw, kw, vw, gw, ow, bw, pw.d_wqkvg, pw.d_wo, pw.d_wbias, C_in, D_tot, C_out, H_bias);
        by_key_[qw] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedAttnPacked> by_key_;
};

// Launchers
inline void launch_layernorm_to_f16(const float* X, const float* W, const float* B,
                                    __half* Y, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    detail::layernorm_f32_to_f16_kernel<<<rows, threads, 0, stream>>>(X, W, B, Y, rows, C, eps);
}

inline void launch_layernorm_adaln_to_f16(const float* a, const float* s_scale, const float* s_bias,
                                          __half* out, int rows, int C, int cond_rows,
                                          float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    detail::layernorm_adaln_to_f16_kernel<<<rows, threads, 0, stream>>>(a, s_scale, s_bias, out, rows, C, cond_rows, eps);
}

inline void launch_pack_bias_log2e_f16(const float* src, __half* dst,
                                       int B_bias, int Q, int K, int K_stride, int H,
                                       bool transpose_qk, cudaStream_t stream) {
    size_t tot = static_cast<size_t>(H) * B_bias * Q * K_stride;
    if (tot == 0) return;
    detail::pack_bias_log2e_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        src, dst, B_bias, Q, K, K_stride, H, transpose_qk);
}

// 1. BoltzGen Pairformer Triangle Attention (Starting & ZERO-TRANSPOSE Ending!)
inline void launch_fused_triattn_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_z, const float* d_mask,
    const float* ln_w, const float* ln_b,
    const FusedAttnPacked& pw,
    int N, int C, int hd, int H, bool starting, float ln_eps,
    DeviceArena& scratch) {
    ArenaScope scope(scratch);
    const int NN = N * N;
    const int D_tot = H * hd;
    const int N_pad8 = ((N + 7) / 8) * 8;

    __half* x_ln = scratch.alloc<__half>(static_cast<size_t>(NN) * C);
    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(NN) * 4 * D_tot);
    float* b_raw = scratch.alloc<float>(static_cast<size_t>(NN) * H);
    __half* b_h16 = scratch.alloc<__half>(static_cast<size_t>(H) * N * N_pad8);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(NN) * D_tot);

    launch_layernorm_to_f16(d_z, ln_w, ln_b, x_ln, NN, C, ln_eps, stream);
    detail::linear_f16_f16out(cublas, stream, x_ln, pw.d_wqkvg, qkvg, NN, 4 * D_tot, C);
    detail::linear_f16_f32out(cublas, stream, x_ln, pw.d_wbias, b_raw, NN, H, C);
    // Starting: b_h16[h, q, k] = b_raw[q, k, h] * LOG2E; Ending: b_h16[h, q, k] = b_raw[k, q, h] * LOG2E
    launch_pack_bias_log2e_f16(b_raw, b_h16, 1, N, N, N_pad8, H, !starting, stream);

    constexpr int WARPS = 4;
    constexpr int BQ = 16 * WARPS;
    constexpr int BK = 64;
    constexpr size_t SMEM = 2 * detail::fa_stage_bytes<32, WARPS, BK>();
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float neg_inf_log2 = -1e6f * ptx::kLog2E; // strictly > -1e9f OOB padding sentinel
    dim3 grid((N + BQ - 1) / BQ, N * H);

    if (starting) {
        detail::flash_pair_attn_kernel<32, WARPS, BK, true, false, false><<<grid, WARPS * 32, SMEM, stream>>>(
            qkvg, b_h16, d_mask, nullptr, o_h16,
            N, N, N_pad8, H, N, 1, 0, 0,
            /*tr_mask=*/false, /*mask_row_stride=*/N, scale, neg_inf_log2,
            0, 0, 0, 0);
    } else {
        // ZERO-TRANSPOSE Ending Node: row r is column j, pos p is row i -> offset = p*N*4W + r*4W!
        size_t row_s = static_cast<size_t>(4) * D_tot;
        size_t pos_s = static_cast<size_t>(N) * 4 * D_tot;
        size_t out_row_s = static_cast<size_t>(D_tot);
        size_t out_pos_s = static_cast<size_t>(N) * D_tot;
        detail::flash_pair_attn_kernel<32, WARPS, BK, true, true, false><<<grid, WARPS * 32, SMEM, stream>>>(
            qkvg, b_h16, d_mask, nullptr, o_h16,
            N, N, N_pad8, H, N, 1, 0, 0,
            /*tr_mask=*/true, /*mask_row_stride=*/N, scale, neg_inf_log2,
            row_s, pos_s, out_row_s, out_pos_s);
    }

    // Add directly into d_z (zero transpose needed even for Ending Node!)
    detail::linear_f16_f32out(cublas, stream, o_h16, pw.d_wo, d_z, NN, C, D_tot, /*beta=*/1.0f);
}

// 2. BoltzGen DiT AttentionPairBias (D=48, H=16, B_samp>=1) with fused QKV+G & pre-packed FP16 bias
inline void launch_flash_dit_attn(
    cublasHandle_t cublas, cudaStream_t stream,
    const __half* b_mod, const float* q_bias,
    const __half* bias_h16, const float* mask_k,
    const FusedAttnPacked& pw,
    float* O_proj,
    int B_samp, int N, int N_pad8, int H, int hd,
    DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int rows_q = B_samp * N;
    int D_tot = H * hd;

    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(rows_q) * 4 * D_tot);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D_tot);

    detail::linear_f16_f16out(cublas, stream, b_mod, pw.d_wqkvg, qkvg, rows_q, 4 * D_tot, D_tot);

    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float neg_inf_log2 = -1e6f * ptx::kLog2E;
    if (B_samp <= 2) {
        constexpr int WARPS = 1; // BQ=16 -> 176 CTAs at B=1, N=176 (saturates all SMs!)
        constexpr int BQ = 16;
        constexpr int BK = 48;
        constexpr size_t SMEM = 2 * detail::fa_stage_bytes<48, WARPS, BK>();
        dim3 grid((N + BQ - 1) / BQ, B_samp * H);
        detail::flash_pair_attn_kernel<48, WARPS, BK, true, false, false><<<grid, WARPS * 32, SMEM, stream>>>(
            qkvg, bias_h16, mask_k, q_bias, o_h16,
            N, N, N_pad8, H, B_samp, 1, 0, 0,
            false, /*mask_row_stride=*/0, scale, neg_inf_log2, 0, 0, 0, 0);
    } else {
        constexpr int WARPS = 4; // BQ=64 -> high reuse per tile for B>=3
        constexpr int BQ = 64;
        constexpr int BK = 48;
        constexpr size_t SMEM = 2 * detail::fa_stage_bytes<48, WARPS, BK>();
        dim3 grid((N + BQ - 1) / BQ, B_samp * H);
        detail::flash_pair_attn_kernel<48, WARPS, BK, true, false, false><<<grid, WARPS * 32, SMEM, stream>>>(
            qkvg, bias_h16, mask_k, q_bias, o_h16,
            N, N, N_pad8, H, B_samp, 1, 0, 0,
            false, /*mask_row_stride=*/0, scale, neg_inf_log2, 0, 0, 0, 0);
    }

    detail::linear_f16_f32out(cublas, stream, o_h16, pw.d_wo, O_proj, rows_q, D_tot, D_tot);
}

// 3. BoltzGen AtomEnc / AtomDec Windowed Attention (D=32, H=4, Q=32, K=128, on-the-fly KV gather!)
inline void launch_flash_atom_attn(
    cublasHandle_t cublas, cudaStream_t stream,
    const __half* b_mod, const float* q_bias,
    const __half* bias_h16, const float* mask_k,
    const FusedAttnPacked& pw,
    float* O_proj,
    int B_samp, int K_win, int M_atoms, int H, int hd,
    DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int rows_q = B_samp * M_atoms;
    int D_tot = H * hd;

    __half* qkvg = scratch.alloc<__half>(static_cast<size_t>(rows_q) * 4 * D_tot);
    __half* o_h16 = scratch.alloc<__half>(static_cast<size_t>(rows_q) * D_tot);

    // 1 single GEMM on M atoms (4x smaller than 4*M windowed keys!)
    detail::linear_f16_f16out(cublas, stream, b_mod, pw.d_wqkvg, qkvg, rows_q, 4 * D_tot, D_tot);

    constexpr int WARPS = 2; // BQ=32 == Q_len (whole 32-atom query window in 1 CTA!)
    constexpr int BK = 64;   // 2 tiles for K=128
    constexpr size_t SMEM = 2 * detail::fa_stage_bytes<32, WARPS, BK>();
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float neg_inf_log2 = -1e6f * ptx::kLog2E;
    dim3 grid(1, B_samp * K_win * H);
    detail::flash_pair_attn_kernel<32, WARPS, BK, true, false, true><<<grid, WARPS * 32, SMEM, stream>>>(
        qkvg, bias_h16, mask_k, q_bias, o_h16,
        32, 128, 128, H, B_samp * K_win, K_win, M_atoms, K_win,
        false, /*mask_row_stride=*/128, scale, neg_inf_log2, 0, 0, 0, 0);

    detail::linear_f16_f32out(cublas, stream, o_h16, pw.d_wo, O_proj, rows_q, D_tot, D_tot);
}

} // namespace cudesign
