#pragma once
// Shared Single-Kernel Fused Transition (FusedTransition) for BoltzGen-1 & RFantibody.
// Adapts sokrypton/colabfold-cuda (af3/src/fusedtransition.cuh):
//
//   "THE BEER-WARE LICENSE" (Revision 42):
//   Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
//   retain this notice you can do whatever you want with this stuff. If we meet
//   some day, and you think this stuff is worth it, you can buy me a beer in
//   return.
//
//   x += Act(LN(x) W1 [+ b1]) W2 [+ b2]
// where Act is either SwiGLU (RELU=false, BoltzGen: silu(x W1a) * (x W1b))
// or ReLU (RELU=true, RFantibody: relu(x W1a + b1)).
// The entire 4C/8C intermediate stays in registers and NEVER touches HBM!

#include "cuda_utils.cuh"
#include "mma_ptx.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cudesign {

struct FusedTransitionPacked {
    int C = 0;
    int I = 0;
    bool is_relu = false;
    __half* d_w1t = nullptr;   // [(is_relu?1:2) * (I/16) * C * 16] tiled FP16
    __half* d_w2 = nullptr;    // [I, C] transposed FP16
    const float* d_b1 = nullptr; // [I] (if is_relu)
    const float* d_b2 = nullptr; // [C] (if is_relu)
};

namespace detail {

template <int C>
__device__ __forceinline__ int w2_swizzle(int k, int c) {
    static_assert(C == 64 || C == 128, "C must be 64 or 128");
    return k * C + (c ^ ((k & 7) << 3));
}

template <int C, int NC, bool RELU>
__host__ __device__ constexpr size_t ft_stage_bytes() {
    return (static_cast<size_t>(RELU ? 1 : 2) * C * NC + static_cast<size_t>(NC) * C) * sizeof(__half);
}

// Pack SwiGLU (fc1_w [I,C], fc2_w [I,C], fc3_w [C,I]) or ReLU (fc1_w [I,C], fc2_w=nullptr, fc3_w [C,I])
__global__ inline void pack_transition_f16_kernel(
    const float* __restrict__ fc1_w,
    const float* __restrict__ fc2_w, // nullptr if RELU
    const float* __restrict__ fc3_w, // [C, I]
    __half* __restrict__ dst_w1t,
    __half* __restrict__ dst_w2,
    int C, int I, int NC, bool is_relu) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n1 = static_cast<size_t>(C) * I;
    size_t n1_tot = is_relu ? n1 : (2 * n1);
    size_t n2 = static_cast<size_t>(I) * C;
    if (idx < n1_tot) {
        bool second = (!is_relu && idx >= n1);
        size_t r = second ? (idx - n1) : idx;
        int c_nc = static_cast<int>(r % NC);
        size_t rest = r / NC;
        int k = static_cast<int>(rest % C);
        int j = static_cast<int>(rest / C);
        int h = j * NC + c_nc;
        const float* src = second ? fc2_w : fc1_w;
        dst_w1t[idx] = __float2half_rn(src[static_cast<size_t>(h) * C + k]);
    } else if (idx < n1_tot + n2) {
        size_t r = idx - n1_tot;
        int h = static_cast<int>(r / C);
        int o = static_cast<int>(r % C);
        dst_w2[r] = __float2half_rn(fc3_w[static_cast<size_t>(o) * I + h]);
    }
}

template <int C, int WARPS, bool RELU, int NC = 16>
__global__ void __launch_bounds__(WARPS * 32, 2) fused_transition_kernel(
    float* __restrict__ x,              // [rows, C] in/out
    const float* __restrict__ ln_w,     // [C]
    const float* __restrict__ ln_b,     // [C] or nullptr
    const __half* __restrict__ W1t,     // [(RELU?1:2), I/NC, C, NC]
    const __half* __restrict__ W2,      // [I, C]
    const float* __restrict__ b1,       // [I] if RELU else nullptr
    const float* __restrict__ b2,       // [C] if RELU else nullptr
    size_t rows, int I, float ln_eps) {

    constexpr int R = 16 * WARPS;
    constexpr int NTH = 32 * WARPS;
    constexpr int LDX = C + 8;
    constexpr int KS = C / 16;
    constexpr int NT = C / 8;
    constexpr size_t STAGE = ft_stage_bytes<C, NC, RELU>();

    extern __shared__ __align__(16) unsigned char smem[];
    __half* Xs = reinterpret_cast<__half*>(smem); // [R, LDX]
    unsigned char* stages = smem + static_cast<size_t>(R) * LDX * sizeof(__half);
    auto W1a = [&](int s) -> __half* { return reinterpret_cast<__half*>(stages + s * STAGE); };
    auto W1b = [&](int s) -> __half* { return W1a(s) + (RELU ? 0 : C * NC); };
    auto W2s = [&](int s) -> __half* { return W1b(s) + C * NC; };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * R;
    const int chunks = I / NC;

    constexpr int IT1 = (C * (NC / 8) + NTH - 1) / NTH;
    constexpr int IT2 = (NC * (C / 8) + NTH - 1) / NTH;
    static_assert((NTH / (NC / 8)) % 8 == 0 && (NTH / (C / 8)) % 8 == 0, "swizzle preservation");
    const int k0_1 = static_cast<int>(threadIdx.x) / (NC / 8);
    const int c0_1 = (static_cast<int>(threadIdx.x) % (NC / 8)) * 8;
    const int sw1 = ptx::stage_swizzle<NC>(k0_1, c0_1);
    const int k0_2 = static_cast<int>(threadIdx.x) / (C / 8);
    const int c0_2 = (static_cast<int>(threadIdx.x) % (C / 8)) * 8;
    const int sw2 = w2_swizzle<C>(k0_2, c0_2);

    auto issue = [&](int j, int st) {
        __half* a = W1a(st) + sw1;
        __half* b = W1b(st) + sw1;
        __half* w2 = W2s(st) + sw2;
        const __half* src1 = W1t + (static_cast<size_t>(j) * C + k0_1) * NC + c0_1;
        const __half* src2 = W2 + static_cast<size_t>(j * NC + k0_2) * C + c0_2;
        #pragma unroll
        for (int it = 0; it < IT1; ++it) {
            int off = it * (NTH / (NC / 8)) * NC;
            ptx::cp_async16(a + off, src1 + off, true);
            if constexpr (!RELU) {
                ptx::cp_async16(b + off, src1 + off + static_cast<size_t>(C) * I, true);
            }
        }
        #pragma unroll
        for (int it = 0; it < IT2; ++it) {
            int off = it * (NTH / (C / 8)) * C;
            ptx::cp_async16(w2 + off, src2 + off, true);
        }
        ptx::cp_commit();
    };

    issue(0, 0);

    // Exact FP32 LayerNorm into Xs [R, LDX]
    {
        constexpr int K_PER_LANE = C / 32;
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
                const float* xr = (r < rows) ? (x + r * C + lane) : nullptr;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    v[b][k] = xr ? xr[32 * k] : 0.0f;
                }
            }
            #pragma unroll
            for (int b = 0; b < B_FLIGHT; ++b) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) s += v[b][k];
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                float mean = s / static_cast<float>(C);
                float q = 0.0f;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    float d = v[b][k] - mean;
                    q += d * d;
                }
                for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);
                float inv = rsqrtf(q / static_cast<float>(C) + ln_eps);
                __half* xrow = Xs + (warp + (base + b) * WARPS) * LDX + lane;
                #pragma unroll
                for (int k = 0; k < K_PER_LANE; ++k) {
                    xrow[32 * k] = __float2half_rn((v[b][k] - mean) * inv * sc[k] + of[k]);
                }
            }
        }
    }

    ptx::cp_wait<0>();
    __syncthreads();
    if (1 < chunks) issue(1, 1);

    uint32_t xa[KS][4];
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        ptx::ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    }

    float acc[NT][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int cl = (lane >> 4) * 8;

    for (int j = 0; j < chunks; ++j) {
        int st = j & 1;
        if (j > 0) {
            ptx::cp_wait<0>();
            __syncthreads();
            if (j + 1 < chunks) issue(j + 1, st ^ 1);
        }

        const __half* a = W1a(st);
        const __half* b = W1b(st);
        const __half* w2 = W2s(st);

        float2 b1v[NC / 8];
        if constexpr (RELU) {
            #pragma unroll
            for (int nt = 0; nt < NC / 8; ++nt) {
                b1v[nt] = b1 ? __ldg(reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2)) : make_float2(0.0f, 0.0f);
            }
        }

        float ha[NC / 8][4] = {};
        float hb[NC / 8][4] = {};
        constexpr int N2 = NC / 16;
        constexpr int STEPS1 = KS * N2;
        uint32_t fa[2][4], fb[2][4];
        ptx::ldsm4t(fa[0], a + ptx::stage_swizzle<NC>(kl, cl));
        if constexpr (!RELU) ptx::ldsm4t(fb[0], b + ptx::stage_swizzle<NC>(kl, cl));
        #pragma unroll
        for (int s = 0; s < STEPS1; ++s) {
            const int cur = s & 1;
            const int ks = s / N2;
            const int n2 = s % N2;
            if (s + 1 < STEPS1) {
                const int nks = (s + 1) / N2;
                const int nn2 = (s + 1) % N2;
                ptx::ldsm4t(fa[cur ^ 1], a + ptx::stage_swizzle<NC>(nks * 16 + kl, nn2 * 16 + cl));
                if constexpr (!RELU) ptx::ldsm4t(fb[cur ^ 1], b + ptx::stage_swizzle<NC>(nks * 16 + kl, nn2 * 16 + cl));
            }
            ptx::mma16816_f32_f16(ha[2 * n2],     xa[ks], fa[cur][0], fa[cur][1]);
            ptx::mma16816_f32_f16(ha[2 * n2 + 1], xa[ks], fa[cur][2], fa[cur][3]);
            if constexpr (!RELU) {
                ptx::mma16816_f32_f16(hb[2 * n2],     xa[ks], fb[cur][0], fb[cur][1]);
                ptx::mma16816_f32_f16(hb[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
            }
        }

        // Apply SwiGLU or ReLU in registers -> pack straight into MMA A fragments for W2!
        #pragma unroll
        for (int t = 0; t < NC / 16; ++t) {
            uint32_t vb[2][4];
            ptx::ldsm4t(vb[0], w2 + w2_swizzle<C>(t * 16 + kl, cl));
            auto gate = [&](int nt, int e) -> float {
                if constexpr (RELU) {
                    float bv = (e & 1) ? b1v[nt].y : b1v[nt].x;
                    float v = ha[nt][e] + bv;
                    return (v > 0.0f) ? v : 0.0f;
                } else {
                    float v = ha[nt][e];
                    return v * ptx::fast_sigmoid(v) * hb[nt][e];
                }
            };
            uint32_t pa[4] = {
                ptx::pack_h2(gate(2 * t, 0),     gate(2 * t, 1)),
                ptx::pack_h2(gate(2 * t, 2),     gate(2 * t, 3)),
                ptx::pack_h2(gate(2 * t + 1, 0), gate(2 * t + 1, 1)),
                ptx::pack_h2(gate(2 * t + 1, 2), gate(2 * t + 1, 3))
            };
            #pragma unroll
            for (int et = 0; et < NT; et += 2) {
                const int cur = (et >> 1) & 1;
                if (et + 2 < NT) {
                    ptx::ldsm4t(vb[cur ^ 1], w2 + w2_swizzle<C>(t * 16 + kl, (et + 2) * 8 + cl));
                }
                ptx::mma16816_f32_f16(acc[et],     pa, vb[cur][0], vb[cur][1]);
                ptx::mma16816_f32_f16(acc[et + 1], pa, vb[cur][2], vb[cur][3]);
            }
        }
    }

    // Write residual x += acc (+ b2)
    const size_t gr0 = row0 + warp * 16 + g;
    const size_t gr1 = gr0 + 8;
    #pragma unroll
    for (int et = 0; et < NT; ++et) {
        int c = et * 8 + tig * 2;
        float ob0 = 0.0f, ob1 = 0.0f;
        if constexpr (RELU) {
            if (b2) {
                ob0 = __ldg(b2 + c);
                ob1 = __ldg(b2 + c + 1);
            }
        }
        if (gr0 < rows) {
            float2 v = *reinterpret_cast<const float2*>(x + gr0 * C + c);
            v.x += acc[et][0] + ob0;
            v.y += acc[et][1] + ob1;
            *reinterpret_cast<float2*>(x + gr0 * C + c) = v;
        }
        if (gr1 < rows) {
            float2 v = *reinterpret_cast<const float2*>(x + gr1 * C + c);
            v.x += acc[et][2] + ob0;
            v.y += acc[et][3] + ob1;
            *reinterpret_cast<float2*>(x + gr1 * C + c) = v;
        }
    }
}

template <int C, int WARPS, bool RELU, int NC = 16>
constexpr size_t fused_transition_smem_bytes() {
    constexpr int R = 16 * WARPS;
    constexpr int LDX = C + 8;
    return static_cast<size_t>(R) * LDX * sizeof(__half) + 2 * ft_stage_bytes<C, NC, RELU>();
}

} // namespace detail

class FusedTransitionCache {
public:
    FusedTransitionCache() = default;
    ~FusedTransitionCache() { clear(); }
    FusedTransitionCache(const FusedTransitionCache&) = delete;
    FusedTransitionCache& operator=(const FusedTransitionCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const FusedTransitionPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add_swiglu(const float* fc1_w, const float* fc2_w, const float* fc3_w,
                    int C, int I, cudaStream_t stream) {
        if ((C != 64 && C != 128) || (I % 16 != 0)) return;
        if (by_key_.count(fc1_w)) return;
        size_t n1 = static_cast<size_t>(2) * C * I;
        size_t n2 = static_cast<size_t>(I) * C;
        __half* slab = nullptr;
        CUDA_CHECK(cudaMalloc(&slab, (n1 + n2) * sizeof(__half)));
        allocs_.push_back(slab);
        FusedTransitionPacked pw;
        pw.C = C;
        pw.I = I;
        pw.is_relu = false;
        pw.d_w1t = slab;
        pw.d_w2 = slab + n1;
        size_t tot = n1 + n2;
        detail::pack_transition_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            fc1_w, fc2_w, fc3_w, pw.d_w1t, pw.d_w2, C, I, 16, false);
        by_key_[fc1_w] = pw;
    }

    void add_relu(const float* l1_w, const float* l1_b, const float* l2_w, const float* l2_b,
                  int C, int I, cudaStream_t stream) {
        if ((C != 64 && C != 128) || (I % 16 != 0)) return;
        if (by_key_.count(l1_w)) return;
        size_t n1 = static_cast<size_t>(C) * I;
        size_t n2 = static_cast<size_t>(I) * C;
        __half* slab = nullptr;
        CUDA_CHECK(cudaMalloc(&slab, (n1 + n2) * sizeof(__half)));
        allocs_.push_back(slab);
        FusedTransitionPacked pw;
        pw.C = C;
        pw.I = I;
        pw.is_relu = true;
        pw.d_w1t = slab;
        pw.d_w2 = slab + n1;
        pw.d_b1 = l1_b;
        pw.d_b2 = l2_b;
        size_t tot = n1 + n2;
        detail::pack_transition_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            l1_w, nullptr, l2_w, pw.d_w1t, pw.d_w2, C, I, 16, true);
        by_key_[l1_w] = pw;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, FusedTransitionPacked> by_key_;
};

inline void launch_fused_transition_resadd(
    cudaStream_t stream,
    float* d_x, const float* ln_w, const float* ln_b,
    const FusedTransitionPacked& pw, size_t rows, float ln_eps) {
    if (rows == 0 || pw.I < 16) return;
    constexpr int WARPS = 4;
    constexpr int R = 16 * WARPS;
    int blocks = static_cast<int>((rows + R - 1) / R);
    if (pw.C == 128) {
        if (pw.is_relu) {
            constexpr size_t SMEM = detail::fused_transition_smem_bytes<128, WARPS, true, 16>();
            detail::fused_transition_kernel<128, WARPS, true, 16><<<blocks, WARPS * 32, SMEM, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1t, pw.d_w2, pw.d_b1, pw.d_b2, rows, pw.I, ln_eps);
        } else {
            constexpr size_t SMEM = detail::fused_transition_smem_bytes<128, WARPS, false, 16>();
            detail::fused_transition_kernel<128, WARPS, false, 16><<<blocks, WARPS * 32, SMEM, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1t, pw.d_w2, nullptr, nullptr, rows, pw.I, ln_eps);
        }
    } else if (pw.C == 64) {
        if (pw.is_relu) {
            constexpr size_t SMEM = detail::fused_transition_smem_bytes<64, WARPS, true, 16>();
            detail::fused_transition_kernel<64, WARPS, true, 16><<<blocks, WARPS * 32, SMEM, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1t, pw.d_w2, pw.d_b1, pw.d_b2, rows, pw.I, ln_eps);
        } else {
            constexpr size_t SMEM = detail::fused_transition_smem_bytes<64, WARPS, false, 16>();
            detail::fused_transition_kernel<64, WARPS, false, 16><<<blocks, WARPS * 32, SMEM, stream>>>(
                d_x, ln_w, ln_b, pw.d_w1t, pw.d_w2, nullptr, nullptr, rows, pw.I, ln_eps);
        }
    } else {
        throw std::runtime_error("launch_fused_transition_resadd: unsupported C (expected 64 or 128)");
    }
}

} // namespace cudesign
