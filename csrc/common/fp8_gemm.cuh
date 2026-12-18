#pragma once
// Shared Merged 3-Way CondTrans GEMM & Fused 3-Way SwiGLU Epilogue for BoltzGen DiT.
// Merges [swish_gate_w (2H, D); a_to_b_w (H, D)] -> [3H, D] BF16 into a single GEMM
// + fused 3-way SwiGLU epilogue (silu(g) * x * ab) -> BF16 [rows, H].
// Note: FP8 e4m3 was A/B tested on RTX PRO 6000 Blackwell (Job 4954468) and rejected
// (slower at M=176..2816 and 1.9x higher r_update RMSD than BF16).

#include "cuda_utils.cuh"
#include "tc_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cudesign {

// Fused 3-way SwiGLU on a merged [rows, 3*H] BF16 tensor:
//   cols [0..H-1] = x, cols [H..2H-1] = g, cols [2H..3H-1] = ab
//   out[r, c] = bf16((silu(g) * x) * ab)
__global__ inline void swiglu_3way_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ merged, // [rows, 3*H]
    __nv_bfloat16* __restrict__ out,          // [rows, H]
    size_t rows, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = rows * static_cast<size_t>(H);
    if (idx < total) {
        size_t r = idx / H;
        int c = static_cast<int>(idx % H);
        size_t base = r * static_cast<size_t>(3 * H);
        float x = __bfloat162float(merged[base + c]);
        float g = __bfloat162float(merged[base + H + c]);
        float ab = __bfloat162float(merged[base + 2 * H + c]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn((silu_g * x) * ab);
    }
}

namespace ct_detail {

__global__ inline void pack_merged_3way_bf16_kernel(
    const float* __restrict__ w_sw,  // [2*H, D]
    const float* __restrict__ w_ab,  // [H, D]
    __nv_bfloat16* __restrict__ dst, // [3*H, D]
    int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t n_sw = static_cast<size_t>(2 * H) * D;
    size_t n_ab = static_cast<size_t>(H) * D;
    if (idx < n_sw) {
        dst[idx] = __float2bfloat16_rn(w_sw[idx]);
    } else if (idx < n_sw + n_ab) {
        dst[idx] = __float2bfloat16_rn(w_ab[idx - n_sw]);
    }
}

} // namespace ct_detail

struct MergedCondTransPacked {
    int D = 0;
    int H = 0;
    __nv_bfloat16* d_w3_bf16 = nullptr; // [3*H, D] merged BF16
};

class MergedCondTransCache {
public:
    MergedCondTransCache() = default;
    ~MergedCondTransCache() { clear(); }
    MergedCondTransCache(const MergedCondTransCache&) = delete;
    MergedCondTransCache& operator=(const MergedCondTransCache&) = delete;

    void clear() {
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        by_key_.clear();
    }

    bool empty() const { return by_key_.empty(); }

    const MergedCondTransPacked* find(const void* key) const {
        auto it = by_key_.find(key);
        return (it != by_key_.end()) ? &it->second : nullptr;
    }

    void add(const float* w_sw, const float* w_ab, const float* /*w_down*/,
             int D, int H, cudaStream_t stream) {
        if (by_key_.count(w_sw)) return;
        MergedCondTransPacked p;
        p.D = D;
        p.H = H;
        size_t n3 = static_cast<size_t>(3 * H) * D;
        CUDA_CHECK(cudaMalloc(&p.d_w3_bf16, n3 * sizeof(__nv_bfloat16)));
        allocs_.push_back(p.d_w3_bf16);
        ct_detail::pack_merged_3way_bf16_kernel<<<(n3 + 255) / 256, 256, 0, stream>>>(
            w_sw, w_ab, p.d_w3_bf16, H, D);
        by_key_[w_sw] = p;
    }

private:
    std::vector<void*> allocs_;
    std::unordered_map<const void*, MergedCondTransPacked> by_key_;
};

} // namespace cudesign
