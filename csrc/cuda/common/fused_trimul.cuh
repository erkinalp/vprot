#pragma once
// Shared Fused Triangle Multiplication (FusedTriMul) for BoltzGen-1 & RFantibody.
// Adapts the mma.sync / cp.async fused TriIn + persistent TriOut design from
// sokrypton/colabfold-cuda (af3/src/fusedtriangle.cuh):
//
//   "THE BEER-WARE LICENSE" (Revision 42):
//   Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
//   retain this notice you can do whatever you want with this stuff. If we meet
//   some day, and you think this stuff is worth it, you can buy me a beer in
//   return.
//
// Generalized cleanly to arbitrary (C_IN, C_HID) pairs:
//   - (128, 128, false): BoltzGen Pairformer & MSA
//   - ( 64,  64, false): BoltzGen TokenDistance
//   - (128,  32, true ): RFantibody RF2_Ab IterBlock (40 blocks)
//   - ( 64,  32, true ): RFantibody RF2_Ab TemplateStack
// Handles arbitrary N (including odd L in RFantibody via 8-aligned channel stride cs)
// and arbitrary contraction scale (alpha=1.0 for BoltzGen, alpha=1/L for RFantibody).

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

// Pre-packed FP16 weights for a single TriMul layer (built once at load/fast-mode, graph-capture safe!)
struct FusedTriMulPacked {
    int C_in = 0;
    int C_hid = 0;
    bool has_bias = false;
    __half* d_win = nullptr;       // [steps, 2, C_in, 32] contiguous tiles: (4*C_hid + C_in) * C_in halves
    __half* d_wout = nullptr;      // [C_hid, C_in] transposed [k=0..C_hid-1, o=0..C_in-1]
    float* d_bin = nullptr;        // [4*C_hid + C_in] FP32 interleaved biases (nullptr if !has_bias)
    const float* d_bout = nullptr; // [C_in] out_proj bias (borrowed pointer from WeightSlab, or nullptr)
};

namespace detail {

// Pack BoltzGen-style weights (C_in == C_hid == C):
// p_in [2C, C], g_in [2C, C], g_out [C, C], p_out [C, C]
__global__ inline void pack_trimul_boltzgen_kernel(
    const float* __restrict__ p_in_w,
    const float* __restrict__ g_in_w,
    const float* __restrict__ g_out_w,
    const float* __restrict__ p_out_w,
    __half* __restrict__ win_out,
    __half* __restrict__ wout_out,
    int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_in = static_cast<size_t>(5) * C * C;
    size_t n_out = static_cast<size_t>(C) * C;
    if (idx < n_in) {
        size_t tile_sz = static_cast<size_t>(2) * C * 32;
        int step = static_cast<int>(idx / tile_sz);
        size_t rem = idx - static_cast<size_t>(step) * tile_sz;
        int half_idx = static_cast<int>(rem / (static_cast<size_t>(C) * 32));
        rem -= static_cast<size_t>(half_idx) * C * 32;
        int k = static_cast<int>(rem / 32);
        int c32 = static_cast<int>(rem % 32);

        float val = 0.0f;
        int ab_steps = C / 16;
        if (step < ab_steps) {
            int ch = step * 16 + (c32 >> 1);
            int is_b = c32 & 1;
            const float* src = (half_idx == 0) ? p_in_w : g_in_w;
            int row = (is_b ? C : 0) + ch;
            val = src[static_cast<size_t>(row) * C + k];
        } else {
            int gstep = step - ab_steps;
            int row = gstep * 64 + half_idx * 32 + c32;
            val = g_out_w[static_cast<size_t>(row) * C + k];
        }
        win_out[idx] = __float2half_rn(val);
    } else if (idx < n_in + n_out) {
        size_t r = idx - n_in;
        int k = static_cast<int>(r / C);
        int o = static_cast<int>(r % C);
        wout_out[r] = __float2half_rn(p_out_w[static_cast<size_t>(o) * C + k]);
    }
}

// Pack RFantibody-style weights (general C_in, C_hid):
// left/right proj & gate: [C_hid, C_in], g_out: [C_in, C_in], p_out: [C_in, C_hid]
__global__ inline void pack_trimul_rf_kernel(
    const float* __restrict__ left_p_w,
    const float* __restrict__ right_p_w,
    const float* __restrict__ left_g_w,
    const float* __restrict__ right_g_w,
    const float* __restrict__ g_out_w,
    const float* __restrict__ p_out_w,
    const float* __restrict__ left_p_b,
    const float* __restrict__ right_p_b,
    const float* __restrict__ left_g_b,
    const float* __restrict__ right_g_b,
    const float* __restrict__ g_out_b,
    __half* __restrict__ win_out,
    __half* __restrict__ wout_out,
    float* __restrict__ bin_out,
    int C_in, int C_hid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_in = static_cast<size_t>(4 * C_hid + C_in) * C_in;
    size_t n_out = static_cast<size_t>(C_hid) * C_in;
    if (idx < n_in) {
        size_t tile_sz = static_cast<size_t>(2) * C_in * 32;
        int step = static_cast<int>(idx / tile_sz);
        size_t rem = idx - static_cast<size_t>(step) * tile_sz;
        int half_idx = static_cast<int>(rem / (static_cast<size_t>(C_in) * 32));
        rem -= static_cast<size_t>(half_idx) * C_in * 32;
        int k = static_cast<int>(rem / 32);
        int c32 = static_cast<int>(rem % 32);

        float val = 0.0f;
        int ab_steps = C_hid / 16;
        if (step < ab_steps) {
            int ch = step * 16 + (c32 >> 1);
            int is_b = c32 & 1;
            const float* src = (half_idx == 0)
                ? (is_b ? right_p_w : left_p_w)
                : (is_b ? right_g_w : left_g_w);
            val = src[static_cast<size_t>(ch) * C_in + k];
        } else {
            int gstep = step - ab_steps;
            int row = gstep * 64 + half_idx * 32 + c32;
            val = g_out_w[static_cast<size_t>(row) * C_in + k];
        }
        win_out[idx] = __float2half_rn(val);
    } else if (idx < n_in + n_out) {
        size_t r = idx - n_in;
        int k = static_cast<int>(r / C_in); // 0..C_hid-1
        int o = static_cast<int>(r % C_in); // 0..C_in-1
        wout_out[r] = __float2half_rn(p_out_w[static_cast<size_t>(o) * C_hid + k]);
    }
    size_t nb = static_cast<size_t>(4 * C_hid + C_in);
    if (idx < nb) {
        int i = static_cast<int>(idx);
        int ab_b = 4 * C_hid;
        if (i < ab_b) {
            int step = i / 64;
            int rem = i % 64;
            int half_idx = rem / 32;
            int c32 = rem % 32;
            int ch = step * 16 + (c32 >> 1);
            int is_b = c32 & 1;
            const float* src = (half_idx == 0)
                ? (is_b ? right_p_b : left_p_b)
                : (is_b ? right_g_b : left_g_b);
            bin_out[i] = src ? src[ch] : 0.0f;
        } else {
            int c = i - ab_b;
            bin_out[i] = g_out_b ? g_out_b[c] : 0.0f;
        }
    }
}

// ============================================================================
// Fused TriMul Input Kernel:
//   z [NN, C_IN] FP32 -> LN -> [p_a, p_b, g_a, g_b (C_HID), g_out (C_IN)]
//   writes channel-major BF16 A_cnn [C_HID, cs], B_cnn [C_HID, cs] and FP16 t2 [NN, C_IN]
// ============================================================================
template <int C_IN, int C_HID, int WARPS, bool HAS_BIAS>
__global__ void __launch_bounds__(WARPS * 32) fused_trimul_in_kernel(
    const float* __restrict__ z,          // [NN, C_IN]
    const float* __restrict__ mask,       // [NN] or nullptr
    const float* __restrict__ ln_w,       // [C_IN]
    const float* __restrict__ ln_b,       // [C_IN]
    const __half* __restrict__ win,       // [STEPS, 2, C_IN, 32]
    const float* __restrict__ bin,        // [4*C_HID + C_IN] if HAS_BIAS else nullptr
    __nv_bfloat16* __restrict__ A_cnn,    // [C_HID, cs]
    __nv_bfloat16* __restrict__ B_cnn,    // [C_HID, cs]
    __half* __restrict__ t2,              // [NN, C_IN]
    size_t NN, size_t cs, float ln_eps) {

    static_assert(C_IN % 64 == 0 && C_HID % 16 == 0, "C_IN multiple of 64, C_HID multiple of 16");
    constexpr int R = 16 * WARPS;
    constexpr int NTH = 32 * WARPS;
    constexpr int LDX = C_IN + 8;
    constexpr int TI_NC = 32;
    constexpr int KS = C_IN / 16;
    constexpr int LDT = R + 8;
    constexpr int AB_STEPS = C_HID / 16;
    constexpr int STEPS = AB_STEPS + C_IN / 64;
    constexpr size_t STAGE_HALVES = static_cast<size_t>(2) * C_IN * TI_NC;

    extern __shared__ __align__(16) unsigned char smem[];
    static_assert(2 * 16 * LDT * sizeof(__nv_bfloat16) <= R * LDX * sizeof(__half), "Ta/Tb fit in Xs");
    __half* Xs = reinterpret_cast<__half*>(smem);
    __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* Tb = Ta + 16 * LDT;
    __half* Wstages = Xs + R * LDX;
    auto W0 = [&](int s) -> __half* { return Wstages + s * STAGE_HALVES; };
    auto W1 = [&](int s) -> __half* { return W0(s) + C_IN * TI_NC; };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * R;

    const int k0 = static_cast<int>(threadIdx.x) / (TI_NC / 8);
    const int c0_8 = (static_cast<int>(threadIdx.x) % (TI_NC / 8)) * 8;
    const int sw0 = ptx::stage_swizzle<TI_NC>(k0, c0_8);
    auto issue_w = [&](int step, int st) {
        const __half* src0 = win + static_cast<size_t>(step) * STAGE_HALVES;
        const __half* src1 = src0 + C_IN * TI_NC;
        __half* dst0 = W0(st);
        __half* dst1 = W1(st);
        constexpr int ITERS = (C_IN * (TI_NC / 8) + NTH - 1) / NTH;
        constexpr int K_STEP = NTH / (TI_NC / 8);
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int k = k0 + it * K_STEP;
            if ((C_IN * (TI_NC / 8)) % NTH != 0 && k >= C_IN) break;
            int off_sw = sw0 + it * K_STEP * TI_NC;
            int off_gl = k * TI_NC + c0_8;
            ptx::cp_async16(dst0 + off_sw, src0 + off_gl, true);
            ptx::cp_async16(dst1 + off_sw, src1 + off_gl, true);
        }
        ptx::cp_commit();
    };

    issue_w(0, 0);

    // Exact FP32 LayerNorm into Xs [R, LDX]
    {
        constexpr int K_PER_LANE = C_IN / 32;
        float sc[K_PER_LANE], of[K_PER_LANE];
        #pragma unroll
        for (int k = 0; k < K_PER_LANE; ++k) {
            int ch = lane + 32 * k;
            sc[k] = ln_w[ch];
            of[k] = ln_b ? ln_b[ch] : 0.0f;
        }
        constexpr int RPW = R / WARPS;
        constexpr int B_FLIGHT = (RPW % 4 == 0) ? 4 : ((RPW % 2 == 0) ? 2 : 1);
        for (int base = 0; base < RPW; base += B_FLIGHT) {
            float v[B_FLIGHT][K_PER_LANE];
            #pragma unroll
            for (int b = 0; b < B_FLIGHT; ++b) {
                size_t r = row0 + warp + (base + b) * WARPS;
                const float* zr = (r < NN) ? (z + r * C_IN + lane) : nullptr;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    v[b][k] = zr ? zr[32 * k] : 0.0f;
                }
            }
            #pragma unroll
            for (int b = 0; b < B_FLIGHT; ++b) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) s += v[b][k];
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                float mean = s / static_cast<float>(C_IN);
                float q = 0.0f;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    float d = v[b][k] - mean;
                    q += d * d;
                }
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);
                float inv = rsqrtf(q / static_cast<float>(C_IN) + ln_eps);
                __half* xrow = Xs + (warp + (base + b) * WARPS) * LDX + lane;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    xrow[32 * k] = __float2half_rn((v[b][k] - mean) * inv * sc[k] + of[k]);
                }
            }
        }
    }
    __syncthreads();

    uint32_t xa[KS][4];
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        ptx::ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    }

    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const size_t gr0 = row0 + lr0;
    const size_t gr1 = row0 + lr1;
    const float m0 = (gr0 < NN) ? (mask ? __ldg(mask + gr0) : 1.0f) : 0.0f;
    const float m1 = (gr1 < NN) ? (mask ? __ldg(mask + gr1) : 1.0f) : 0.0f;

    const int ch0 = static_cast<int>(threadIdx.x) / (R / 8);
    const int r8 = (static_cast<int>(threadIdx.x) % (R / 8)) * 8;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int cl = (lane >> 4) * 8;

    for (int step = 0; step < STEPS; ++step) {
        int st = step & 1;
        ptx::cp_wait<0>();
        __syncthreads();
        if (step + 1 < STEPS) issue_w(step + 1, st ^ 1);

        const bool gating = (step >= AB_STEPS);
        const __half* w0 = W0(st);
        const __half* w1 = W1(st);

        float2 bp[TI_NC / 8], bq[TI_NC / 8];
        if constexpr (HAS_BIAS) {
            #pragma unroll
            for (int nt = 0; nt < TI_NC / 8; ++nt) {
                int col_off = nt * 8 + tig * 2;
                if (!gating) {
                    bp[nt] = __ldg(reinterpret_cast<const float2*>(bin + step * 64 + col_off));
                    bq[nt] = __ldg(reinterpret_cast<const float2*>(bin + step * 64 + 32 + col_off));
                } else {
                    int gcol = 4 * C_HID + (step - AB_STEPS) * 64 + col_off;
                    bp[nt] = __ldg(reinterpret_cast<const float2*>(bin + gcol));
                    bq[nt] = __ldg(reinterpret_cast<const float2*>(bin + gcol + 32));
                }
            }
        }

        float p[TI_NC / 8][4] = {};
        float q[TI_NC / 8][4] = {};
        constexpr int N2 = TI_NC / 16;
        constexpr int M_STEPS = KS * N2;
        uint32_t f0[4], f1[4];
        ptx::ldsm4t(f0, w0 + ptx::stage_swizzle<TI_NC>(kl, cl));
        #pragma unroll
        for (int s = 0; s < M_STEPS; ++s) {
            const int ks = s / N2;
            const int n2 = s % N2;
            ptx::ldsm4t(f1, w1 + ptx::stage_swizzle<TI_NC>(ks * 16 + kl, n2 * 16 + cl));
            ptx::mma16816_f32_f16(p[2 * n2],     xa[ks], f0[0], f0[1]);
            ptx::mma16816_f32_f16(p[2 * n2 + 1], xa[ks], f0[2], f0[3]);
            if (s + 1 < M_STEPS) {
                const int nks = (s + 1) / N2;
                const int nn2 = (s + 1) % N2;
                ptx::ldsm4t(f0, w0 + ptx::stage_swizzle<TI_NC>(nks * 16 + kl, nn2 * 16 + cl));
            }
            ptx::mma16816_f32_f16(q[2 * n2],     xa[ks], f1[0], f1[1]);
            ptx::mma16816_f32_f16(q[2 * n2 + 1], xa[ks], f1[2], f1[3]);
        }

        if constexpr (HAS_BIAS) {
            #pragma unroll
            for (int nt = 0; nt < TI_NC / 8; ++nt) {
                p[nt][0] += bp[nt].x; p[nt][1] += bp[nt].y;
                p[nt][2] += bp[nt].x; p[nt][3] += bp[nt].y;
                q[nt][0] += bq[nt].x; q[nt][1] += bq[nt].y;
                q[nt][2] += bq[nt].x; q[nt][3] += bq[nt].y;
            }
        }

        if (gating) {
            int c0 = (step - AB_STEPS) * 64;
            __half* Ys = Xs + warp * 16 * LDX;
            constexpr int W2 = 64;
            #pragma unroll
            for (int nt = 0; nt < TI_NC / 8; ++nt) {
                int c = nt * 8 + tig * 2;
                *reinterpret_cast<__half2*>(Ys + g * LDX + c) = __floats2half2_rn(p[nt][0], p[nt][1]);
                *reinterpret_cast<__half2*>(Ys + (g + 8) * LDX + c) = __floats2half2_rn(p[nt][2], p[nt][3]);
                *reinterpret_cast<__half2*>(Ys + g * LDX + TI_NC + c) = __floats2half2_rn(q[nt][0], q[nt][1]);
                *reinterpret_cast<__half2*>(Ys + (g + 8) * LDX + TI_NC + c) = __floats2half2_rn(q[nt][2], q[nt][3]);
            }
            __syncwarp();
            const int r_base = lane / (W2 / 8);
            const int c_off = (lane % (W2 / 8)) * 8;
            #pragma unroll
            for (int i = 0; i < 16 * (W2 / 8) / 32; ++i) {
                int r = i * (32 / (W2 / 8)) + r_base;
                size_t grow = row0 + warp * 16 + r;
                if (grow < NN) {
                    *reinterpret_cast<uint4*>(t2 + grow * C_IN + c0 + c_off) =
                        *reinterpret_cast<const uint4*>(Ys + r * LDX + c_off);
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < TI_NC / 8; ++nt) {
                int ch = nt * 4 + tig;
                Ta[ch * LDT + lr0] = __float2bfloat16_rn(p[nt][0] * ptx::fast_sigmoid(q[nt][0]) * m0);
                Tb[ch * LDT + lr0] = __float2bfloat16_rn(p[nt][1] * ptx::fast_sigmoid(q[nt][1]) * m0);
                Ta[ch * LDT + lr1] = __float2bfloat16_rn(p[nt][2] * ptx::fast_sigmoid(q[nt][2]) * m1);
                Tb[ch * LDT + lr1] = __float2bfloat16_rn(p[nt][3] * ptx::fast_sigmoid(q[nt][3]) * m1);
            }
            __syncthreads();
            if (row0 + r8 < NN) {
                const bool full8 = (row0 + r8 + 8 <= NN);
                constexpr int S_ITERS = (16 * (R / 8) + NTH - 1) / NTH;
                constexpr int CH_STEP = NTH / (R / 8);
                #pragma unroll
                for (int it = 0; it < S_ITERS; ++it) {
                    int ch = ch0 + it * CH_STEP;
                    if ((16 * (R / 8)) % NTH != 0 && ch >= 16) break;
                    size_t at = static_cast<size_t>(step * 16 + ch) * cs + row0 + r8;
                    if (full8) {
                        *reinterpret_cast<uint4*>(A_cnn + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
                        *reinterpret_cast<uint4*>(B_cnn + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
                    } else {
                        for (int e = 0; e < 8 && row0 + r8 + e < NN; ++e) {
                            A_cnn[at + e] = Ta[ch * LDT + r8 + e];
                            B_cnn[at + e] = Tb[ch * LDT + r8 + e];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Persistent Fused TriMul Output Kernel:
//   prod [C_HID, cs] -> transpose + LN(C_HID) -> W_out [C_HID, C_IN] -> * sigmoid(t2) -> z += out
// ============================================================================
template <int C_IN, int C_HID, int WARPS, typename TP, bool HAS_BIAS>
__global__ void __launch_bounds__(WARPS * 32) fused_trimul_out_persistent_kernel(
    const TP* __restrict__ prod,          // [C_HID, cs]
    const float* __restrict__ cn_w,       // [C_HID]
    const float* __restrict__ cn_b,       // [C_HID]
    const __half* __restrict__ wout,      // [C_HID, C_IN]
    const float* __restrict__ bout,       // [C_IN] if HAS_BIAS else nullptr
    const __half* __restrict__ t2,        // [NN, C_IN]
    float* __restrict__ z,                // [NN, C_IN] in/out
    size_t NN, size_t cs, float ln_eps) {

    static_assert(C_IN % 16 == 0 && C_HID % 32 == 0, "C_IN multiple of 16, C_HID multiple of 32");
    constexpr int PV = 16 / sizeof(TP);
    constexpr int R = 16 * WARPS;
    constexpr int NTH = 32 * WARPS;
    constexpr int LDP = R + PV;
    constexpr int LDX = C_HID + 8;
    constexpr int LDW = C_IN + 8;
    constexpr int KS = C_HID / 16;
    constexpr int NT = C_IN / 8;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* Ws = reinterpret_cast<__half*>(smem);                 // [C_HID, LDW]
    __half* Xs = Ws + C_HID * LDW;                                // [R, LDX]
    TP* Pst = reinterpret_cast<TP*>(Xs + R * LDX);                // [2, C_HID, LDP]
    float* Ns = reinterpret_cast<float*>(Pst + 2 * C_HID * LDP);  // [2, C_HID]

    for (int c = threadIdx.x; c < C_HID; c += NTH) {
        Ns[c] = cn_w[c];
        Ns[C_HID + c] = cn_b ? cn_b[c] : 0.0f;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const size_t tiles = (NN + R - 1) / R;

    // Load W_out [C_HID, C_IN] into Ws once for the persistent CTA!
    {
        const int k0 = static_cast<int>(threadIdx.x) / (C_IN / 8);
        const int c0 = (static_cast<int>(threadIdx.x) % (C_IN / 8)) * 8;
        constexpr int W_ITERS = (C_HID * (C_IN / 8) + NTH - 1) / NTH;
        constexpr int WK_STEP = NTH / (C_IN / 8);
        #pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int k = k0 + it * WK_STEP;
            if ((C_HID * (C_IN / 8)) % NTH != 0 && k >= C_HID) break;
            ptx::cp_async16(Ws + k * LDW + c0, wout + static_cast<size_t>(k) * C_IN + c0, true);
        }
    }

    const int c0_p = static_cast<int>(threadIdx.x) / (R / PV);
    const int r0_p = (static_cast<int>(threadIdx.x) % (R / PV)) * PV;
    auto issue_p = [&](size_t tile, int st) {
        TP* Ps = Pst + st * C_HID * LDP;
        size_t row = tile * R + r0_p;
        bool full = (row + PV <= cs);
        const TP* src_base = prod + (full ? row : 0);
        constexpr int P_ITERS = (C_HID * (R / PV) + NTH - 1) / NTH;
        constexpr int PC_STEP = NTH / (R / PV);
        #pragma unroll
        for (int it = 0; it < P_ITERS; ++it) {
            int c = c0_p + it * PC_STEP;
            if ((C_HID * (R / PV)) % NTH != 0 && c >= C_HID) break;
            ptx::cp_async16(Ps + c * LDP + r0_p, src_base + static_cast<size_t>(c) * cs, full);
        }
        ptx::cp_commit();
    };

    size_t tile = blockIdx.x;
    if (tile < tiles) issue_p(tile, 0);
    else ptx::cp_commit();

    for (int it = 0; tile < tiles; ++it, tile += gridDim.x) {
        int st = it & 1;
        size_t next = tile + gridDim.x;
        if (next < tiles) {
            issue_p(next, st ^ 1);
            ptx::cp_wait<1>();
        } else {
            ptx::cp_wait<0>();
        }
        __syncthreads();

        const TP* Ps = Pst + st * C_HID * LDP;
        constexpr int K_PER_LANE = C_HID / 32;
        for (int r = warp; r < R; r += WARPS) {
            float v[K_PER_LANE];
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_PER_LANE; ++k) {
                v[k] = static_cast<float>(Ps[(lane + 32 * k) * LDP + r]);
                s += v[k];
            }
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            float mean = s / static_cast<float>(C_HID);
            float q = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_PER_LANE; ++k) {
                float d = v[k] - mean;
                q += d * d;
            }
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);
            float inv = rsqrtf(q / static_cast<float>(C_HID) + ln_eps);
            #pragma unroll
            for (int k = 0; k < K_PER_LANE; ++k) {
                int c = lane + 32 * k;
                Xs[r * LDX + c] = __float2half_rn((v[k] - mean) * inv * Ns[c] + Ns[C_HID + c]);
            }
        }
        __syncthreads();

        uint32_t xa[KS][4];
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            ptx::ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
        }

        float acc[NT][4] = {};
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
        const int cl = (lane >> 4) * 8;
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            #pragma unroll
            for (int et = 0; et < NT; et += 2) {
                uint32_t f[4];
                ptx::ldsm4t(f, Ws + (ks * 16 + kl) * LDW + et * 8 + cl);
                ptx::mma16816_f32_f16(acc[et],     xa[ks], f[0], f[1]);
                ptx::mma16816_f32_f16(acc[et + 1], xa[ks], f[2], f[3]);
            }
        }

        const size_t gr0 = tile * R + warp * 16 + g;
        const size_t gr1 = gr0 + 8;
        #pragma unroll
        for (int et = 0; et < NT; ++et) {
            int c = et * 8 + tig * 2;
            float ob0 = 0.0f, ob1 = 0.0f;
            if constexpr (HAS_BIAS) {
                if (bout) {
                    ob0 = __ldg(bout + c);
                    ob1 = __ldg(bout + c + 1);
                }
            }
            if (gr0 < NN) {
                float2 gt = __half22float2(*reinterpret_cast<const __half2*>(t2 + gr0 * C_IN + c));
                float2 v = *reinterpret_cast<const float2*>(z + gr0 * C_IN + c);
                v.x += (acc[et][0] + ob0) * ptx::fast_sigmoid(gt.x);
                v.y += (acc[et][1] + ob1) * ptx::fast_sigmoid(gt.y);
                *reinterpret_cast<float2*>(z + gr0 * C_IN + c) = v;
            }
            if (gr1 < NN) {
                float2 gt = __half22float2(*reinterpret_cast<const __half2*>(t2 + gr1 * C_IN + c));
                float2 v = *reinterpret_cast<const float2*>(z + gr1 * C_IN + c);
                v.x += (acc[et][2] + ob0) * ptx::fast_sigmoid(gt.x);
                v.y += (acc[et][3] + ob1) * ptx::fast_sigmoid(gt.y);
                *reinterpret_cast<float2*>(z + gr1 * C_IN + c) = v;
            }
        }
        if (next < tiles) __syncthreads();
    }
}

template <int C_IN, int WARPS>
constexpr size_t fused_trimul_in_smem_bytes() {
    constexpr int R = 16 * WARPS;
    constexpr int LDX = C_IN + 8;
    constexpr size_t STAGE = static_cast<size_t>(2) * C_IN * 32 * sizeof(__half);
    return static_cast<size_t>(R) * LDX * sizeof(__half) + 2 * STAGE;
}

template <int C_IN, int C_HID, int WARPS, typename TP>
constexpr size_t fused_trimul_out_smem_bytes() {
    constexpr int PV = 16 / sizeof(TP);
    constexpr int R = 16 * WARPS;
    constexpr int LDP = R + PV;
    constexpr int LDX = C_HID + 8;
    constexpr int LDW = C_IN + 8;
    return (static_cast<size_t>(C_HID) * LDW + static_cast<size_t>(R) * LDX) * sizeof(__half)
         + static_cast<size_t>(2) * C_HID * LDP * sizeof(TP)
         + static_cast<size_t>(2) * C_HID * sizeof(float);
}

inline int cached_sm_count() {
    static int sm_cnt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 64;
    if (sm_cnt[dev] == 0) {
        int cnt = 0;
        cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev);
        sm_cnt[dev] = (cnt > 0) ? cnt : 64;
    }
    return sm_cnt[dev];
}

template <int C_IN, int C_HID, bool HAS_BIAS>
inline void launch_fused_trimul_impl(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_z, const float* d_mask,
    const float* norm_in_w, const float* norm_in_b,
    const float* norm_out_w, const float* norm_out_b,
    const FusedTriMulPacked& pw,
    int N, bool outgoing, float alpha, float ln_eps,
    DeviceArena& scratch) {
    if (N <= 0) return;
    ArenaScope scope(scratch);
    const size_t NN = static_cast<size_t>(N) * N;
    const size_t cs = ((NN + 7) / 8) * 8;

    __nv_bfloat16* A_cnn = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(C_HID) * cs);
    __nv_bfloat16* B_cnn = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(C_HID) * cs);
    __nv_bfloat16* C_cnn = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(C_HID) * cs);
    __half* t2 = scratch.alloc<__half>(NN * C_IN);

    constexpr int IN_WARPS = 4;
    constexpr int IN_R = 16 * IN_WARPS;
    constexpr size_t IN_SMEM = fused_trimul_in_smem_bytes<C_IN, IN_WARPS>();
    int in_blocks = static_cast<int>((NN + IN_R - 1) / IN_R);
    fused_trimul_in_kernel<C_IN, C_HID, IN_WARPS, HAS_BIAS><<<in_blocks, IN_WARPS * 32, IN_SMEM, stream>>>(
        d_z, d_mask, norm_in_w, norm_in_b, pw.d_win, pw.d_bin, A_cnn, B_cnn, t2, NN, cs, ln_eps);

    float beta = 0.0f;
    long long stride = static_cast<long long>(cs);
    if (outgoing) {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, N, N, &alpha,
            B_cnn, CUDA_R_16BF, N, stride,
            A_cnn, CUDA_R_16BF, N, stride,
            &beta,
            C_cnn, CUDA_R_16BF, N, stride,
            C_HID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            N, N, N, &alpha,
            B_cnn, CUDA_R_16BF, N, stride,
            A_cnn, CUDA_R_16BF, N, stride,
            &beta,
            C_cnn, CUDA_R_16BF, N, stride,
            C_HID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    constexpr int OUT_WARPS = 4;
    constexpr int OUT_R = 16 * OUT_WARPS;
    constexpr size_t OUT_SMEM = fused_trimul_out_smem_bytes<C_IN, C_HID, OUT_WARPS, __nv_bfloat16>();
    int total_tiles = static_cast<int>((NN + OUT_R - 1) / OUT_R);
    int max_grid = cached_sm_count() * ((OUT_SMEM <= 48 * 1024) ? 4 : 2);
    int out_blocks = (total_tiles < max_grid) ? total_tiles : max_grid;
    fused_trimul_out_persistent_kernel<C_IN, C_HID, OUT_WARPS, __nv_bfloat16, HAS_BIAS>
        <<<out_blocks, OUT_WARPS * 32, OUT_SMEM, stream>>>(
            C_cnn, norm_out_w, norm_out_b, pw.d_wout, pw.d_bout, t2, d_z, NN, cs, ln_eps);
}

inline void ensure_fused_trimul_kernel_attrs() {
    static bool done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    (void)cached_sm_count(); // warm SM count outside CUDA graph capture
    if (done[dev]) return;
    auto set_pair = [](auto fn_in, size_t smem_in, auto fn_out, size_t smem_out) {
        if (smem_in > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(fn_in, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_in)));
        }
        if (smem_out > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(fn_out, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_out)));
        }
    };
    set_pair(fused_trimul_in_kernel<128, 128, 4, false>, fused_trimul_in_smem_bytes<128, 4>(),
             fused_trimul_out_persistent_kernel<128, 128, 4, __nv_bfloat16, false>, fused_trimul_out_smem_bytes<128, 128, 4, __nv_bfloat16>());
    set_pair(fused_trimul_in_kernel<64, 64, 4, false>, fused_trimul_in_smem_bytes<64, 4>(),
             fused_trimul_out_persistent_kernel<64, 64, 4, __nv_bfloat16, false>, fused_trimul_out_smem_bytes<64, 64, 4, __nv_bfloat16>());
    set_pair(fused_trimul_in_kernel<128, 32, 4, true>, fused_trimul_in_smem_bytes<128, 4>(),
             fused_trimul_out_persistent_kernel<128, 32, 4, __nv_bfloat16, true>, fused_trimul_out_smem_bytes<128, 32, 4, __nv_bfloat16>());
    set_pair(fused_trimul_in_kernel<64, 32, 4, true>, fused_trimul_in_smem_bytes<64, 4>(),
             fused_trimul_out_persistent_kernel<64, 32, 4, __nv_bfloat16, true>, fused_trimul_out_smem_bytes<64, 32, 4, __nv_bfloat16>());
    done[dev] = true;
}

} // namespace detail

// Owned slab of packed FusedTriMul weights (built once at model load / fast-mode activation)
class FusedTriMulCache {
public:
    FusedTriMulCache() = default;
    ~FusedTriMulCache() { clear(); }
    FusedTriMulCache(const FusedTriMulCache&) = delete;
    FusedTriMulCache& operator=(const FusedTriMulCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedTriMulPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    // Register a BoltzGen TriMul layer (keyed by p_in_w pointer, C_in == C_hid == C)
    void add_boltzgen(const float* p_in_w, const float* g_in_w,
                      const float* g_out_w, const float* p_out_w,
                      int C, cudaStream_t stream) {
        if (C != 64 && C != 128) return;
        detail::ensure_fused_trimul_kernel_attrs();
        if (by_key_.count(p_in_w)) return;
        size_t n_in = static_cast<size_t>(5) * C * C;
        size_t n_out = static_cast<size_t>(C) * C;
        __half* slab = nullptr;
        CUDA_CHECK(cudaMalloc(&slab, (n_in + n_out) * sizeof(__half)));
        allocs_.push_back(slab);
        FusedTriMulPacked pw;
        pw.C_in = C;
        pw.C_hid = C;
        pw.has_bias = false;
        pw.d_win = slab;
        pw.d_wout = slab + n_in;
        size_t tot = n_in + n_out;
        detail::pack_trimul_boltzgen_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            p_in_w, g_in_w, g_out_w, p_out_w, pw.d_win, pw.d_wout, C);
        by_key_[p_in_w] = pw;
    }

    // Register an RFantibody TriMul layer (keyed by left_proj_w pointer)
    void add_rf(const float* left_p_w, const float* right_p_w,
                const float* left_g_w, const float* right_g_w,
                const float* g_out_w, const float* p_out_w,
                const float* left_p_b, const float* right_p_b,
                const float* left_g_b, const float* right_g_b,
                const float* g_out_b, const float* p_out_b,
                int C_in, int C_hid, cudaStream_t stream) {
        if (!((C_in == 128 || C_in == 64) && C_hid == 32)) return;
        detail::ensure_fused_trimul_kernel_attrs();
        if (by_key_.count(left_p_w)) return;
        size_t n_in = static_cast<size_t>(4 * C_hid + C_in) * C_in;
        size_t n_out = static_cast<size_t>(C_hid) * C_in;
        __half* slab = nullptr;
        float* bslab = nullptr;
        CUDA_CHECK(cudaMalloc(&slab, (n_in + n_out) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&bslab, static_cast<size_t>(4 * C_hid + C_in) * sizeof(float)));
        allocs_.push_back(slab);
        allocs_.push_back(bslab);
        FusedTriMulPacked pw;
        pw.C_in = C_in;
        pw.C_hid = C_hid;
        pw.has_bias = true;
        pw.d_win = slab;
        pw.d_wout = slab + n_in;
        pw.d_bin = bslab;
        pw.d_bout = p_out_b;
        size_t tot = n_in + n_out;
        detail::pack_trimul_rf_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            left_p_w, right_p_w, left_g_w, right_g_w, g_out_w, p_out_w,
            left_p_b, right_p_b, left_g_b, right_g_b, g_out_b,
            pw.d_win, pw.d_wout, pw.d_bin, C_in, C_hid);
        by_key_[left_p_w] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedTriMulPacked> by_key_;
};

// Public dispatcher for both BoltzGen & RFantibody
inline void launch_fused_trimul_resadd(
    cublasHandle_t cublas, cudaStream_t stream,
    float* d_z, const float* d_mask,
    const float* norm_in_w, const float* norm_in_b,
    const float* norm_out_w, const float* norm_out_b,
    const FusedTriMulPacked& pw,
    int N, bool outgoing, float alpha, float ln_eps,
    DeviceArena& scratch) {
    if (pw.C_in == 128 && pw.C_hid == 128 && !pw.has_bias) {
        detail::launch_fused_trimul_impl<128, 128, false>(
            cublas, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw, N, outgoing, alpha, ln_eps, scratch);
    } else if (pw.C_in == 64 && pw.C_hid == 64 && !pw.has_bias) {
        detail::launch_fused_trimul_impl<64, 64, false>(
            cublas, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw, N, outgoing, alpha, ln_eps, scratch);
    } else if (pw.C_in == 128 && pw.C_hid == 32 && pw.has_bias) {
        detail::launch_fused_trimul_impl<128, 32, true>(
            cublas, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw, N, outgoing, alpha, ln_eps, scratch);
    } else if (pw.C_in == 64 && pw.C_hid == 32 && pw.has_bias) {
        detail::launch_fused_trimul_impl<64, 32, true>(
            cublas, stream, d_z, d_mask, norm_in_w, norm_in_b, norm_out_w, norm_out_b,
            pw, N, outgoing, alpha, ln_eps, scratch);
    } else {
        throw std::runtime_error("launch_fused_trimul_resadd: unsupported (C_in, C_hid, has_bias)");
    }
}

} // namespace cudesign
