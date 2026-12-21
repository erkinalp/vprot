#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "vmm_arena.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace cudesign;

namespace {

__global__ void saxpy_scale_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   float alpha,
                                   float beta,
                                   size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * alpha + beta;
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    VmmArena arena(2ULL << 30);  // 2 GiB VA reservation (0 physical)
    constexpr size_t kSmallBytes = 4ULL << 20;   // 4 MiB
    constexpr size_t kLargeBytes = 128ULL << 20; // 128 MiB

    size_t free_before = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));

    // 1. Reserve 4 MiB and capture a CUDA Graph over buffers in [0, 4 MiB)
    arena.reserve(kSmallBytes);
    require(arena.vmm_active(), "CUDA VMM should be active on this GPU/driver");
    require(arena.granularity() >= (2ULL << 20), "VMM granularity should be >= 2 MiB");

    const void* base_small = arena.base();
    uint64_t epoch_small = arena.mapping_epoch();
    require(base_small != nullptr, "VmmArena base must be non-null");

    constexpr size_t kN = 262144;  // 1 MiB of floats
    arena.reset();
    float* d_in = arena.alloc<float>(kN);
    float* d_out = arena.alloc<float>(kN);

    std::vector<float> h_in(kN), h_out(kN);
    for (size_t i = 0; i < kN; ++i) h_in[i] = static_cast<float>(i % 1024) * 0.25f;
    CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), kN * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Capture graph at 4 MiB mapping
    LruGraphPool pool(2);
    GraphKey key_a{kN, 1, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    cudaGraph_t g_a = nullptr;
    cudaGraphExec_t exec_a = nullptr;
    {
        StreamCaptureGuard cap(stream);
        saxpy_scale_kernel<<<(kN + 255) / 256, 256, 0, stream>>>(d_in, d_out, 2.5f, 1.25f, kN);
        cap.end(&g_a);
    }
    CUDA_CHECK(cudaGraphInstantiate(&exec_a, g_a, nullptr, nullptr, 0));
    pool.put(key_a, g_a, exec_a);

    // 2. Grow VmmArena from 4 MiB -> 128 MiB IN PLACE (must NOT relocate base or bump epoch!)
    arena.reserve(kLargeBytes);
    const void* base_large = arena.base();
    uint64_t epoch_large = arena.mapping_epoch();
    require(base_large == base_small, "VmmArena::reserve(128 MiB) must preserve base() pointer");
    require(epoch_large == epoch_small, "VmmArena growth must NOT increment mapping_epoch");
    require(arena.mapped_bytes() >= kLargeBytes, "VmmArena mapped_bytes must be >= 128 MiB");

    size_t free_after_grow = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_grow, &total_mem));

    // 3. Touch the newly mapped 128 MiB tail region to prove physical backing works end-to-end
    {
        ArenaScope sc(arena);
        constexpr size_t kTailN = 16ULL * 1024 * 1024;  // 64 MiB
        float* d_tail = arena.alloc<float>(kTailN);
        CUDA_CHECK(cudaMemsetAsync(d_tail, 0, kTailN * sizeof(float), stream));
        saxpy_scale_kernel<<<(kTailN + 255) / 256, 256, 0, stream>>>(d_tail, d_tail, 1.0f, 3.5f, kTailN);
        float last_val = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&last_val, d_tail + (kTailN - 1), sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::fabs(last_val - 3.5f) < 1e-6f, "Tail physical page write/read failed");
    }

    // 4. Replay the ORIGINAL 4 MiB CUDA Graph WITHOUT re-capture after growing to 128 MiB!
    for (size_t i = 0; i < kN; ++i) h_in[i] = static_cast<float>((i * 7) % 1024) * 0.5f;
    CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), kN * sizeof(float), cudaMemcpyHostToDevice, stream));
    cudaGraphExec_t hit = pool.get(key_a);
    require(hit == exec_a, "LruGraphPool must hit key_a after VMM growth");
    CUDA_CHECK(cudaGraphLaunch(hit, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, kN * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float max_err = 0.0f;
    for (size_t i = 0; i < kN; ++i) {
        float ref = h_in[i] * 2.5f + 1.25f;
        float err = std::fabs(h_out[i] - ref);
        if (err > max_err) max_err = err;
    }
    require(max_err < 1e-5f, "Replayed CUDA Graph output mismatch after VMM growth");

    // 5. Verify LRU GraphPool eviction with capacity=2 (insert key_b and key_c)
    GraphKey key_b{kN, 2, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    GraphKey key_c{kN, 3, 0, reinterpret_cast<uintptr_t>(arena.base()), arena.mapping_epoch(), 0};
    auto capture_scale = [&](float alpha, float beta, const GraphKey& k) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        StreamCaptureGuard cap(stream);
        saxpy_scale_kernel<<<(kN + 255) / 256, 256, 0, stream>>>(d_in, d_out, alpha, beta, kN);
        cap.end(&g);
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        pool.put(k, g, ex);
    };
    capture_scale(3.0f, 0.5f, key_b);
    // Touch key_a so key_b becomes LRU
    require(pool.get(key_a) != nullptr, "key_a should still be cached");
    // Insert key_c -> should evict key_b
    capture_scale(4.0f, -1.0f, key_c);
    require(pool.get(key_b) == nullptr, "key_b should have been LRU-evicted");
    require(pool.get(key_a) != nullptr, "key_a should remain after key_c insertion");
    require(pool.get(key_c) != nullptr, "key_c should be cached");
    auto pstats = pool.stats();
    require(pstats.evictions == 1 && pstats.entries == 2, "Unexpected GraphPool eviction stats");

    // 6. Verify trim_physical() genuinely returns physical VRAM to the GPU driver
    arena.reset();
    size_t reclaimed_partial = arena.trim_physical(kSmallBytes);
    size_t mapped_after_partial = arena.mapped_bytes();
    require(reclaimed_partial >= (100ULL << 20), "Partial trim should reclaim >= 100 MiB");
    require(mapped_after_partial <= (20ULL << 20), "Mapped bytes after partial trim should be small");
    require(arena.mapping_epoch() == epoch_large + 1, "trim_physical must increment mapping_epoch");

    size_t reclaimed_rest = arena.trim_physical(0);
    require(arena.mapped_bytes() == 0, "trim_physical(0) must unmap all physical pages");
    size_t free_after_trim = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_trim, &total_mem));
    size_t vram_recovered = (free_after_trim > free_after_grow) ? (free_after_trim - free_after_grow) : 0;
    require(vram_recovered >= (100ULL << 20), "cudaMemGetInfo must show >= 100 MiB physical VRAM recovered");

    // 7. Re-grow after full trim and verify clean operation
    pool.clear();
    arena.reserve(8ULL << 20);
    require(arena.base() == base_small, "VA base should remain stable even after trim(0) + re-grow");
    float* d_check = arena.alloc<float>(1024);
    CUDA_CHECK(cudaMemsetAsync(d_check, 0, 1024 * sizeof(float), stream));
    saxpy_scale_kernel<<<4, 256, 0, stream>>>(d_check, d_check, 1.0f, 7.0f, 1024);
    float check_val = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&check_val, d_check + 512, sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::fabs(check_val - 7.0f) < 1e-6f, "Post-trim re-grow kernel check failed");

    auto vstats = arena.stats();
    printf("{\"ok\": true, \"vmm_active\": %s, \"granularity_mb\": %.2f, \"va_reserved_mb\": %.2f, "
           "\"base_preserved\": true, \"graph_replay_max_err\": %.3e, "
           "\"reclaimed_mb\": %.2f, \"driver_vram_recovered_mb\": %.2f, "
           "\"graph_pool_hits\": %llu, \"graph_pool_misses\": %llu, \"graph_pool_evictions\": %llu, "
           "\"grow_events\": %llu, \"trim_events\": %llu}\n",
           vstats.vmm_active ? "true" : "false",
           vstats.granularity_bytes / (1024.0 * 1024.0),
           vstats.va_reserved_bytes / (1024.0 * 1024.0),
           max_err,
           (reclaimed_partial + reclaimed_rest) / (1024.0 * 1024.0),
           vram_recovered / (1024.0 * 1024.0),
           static_cast<unsigned long long>(pstats.hits),
           static_cast<unsigned long long>(pstats.misses),
           static_cast<unsigned long long>(pstats.evictions),
           static_cast<unsigned long long>(vstats.grow_events),
           static_cast<unsigned long long>(vstats.trim_events));

    pool.clear();
    arena.release();
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
