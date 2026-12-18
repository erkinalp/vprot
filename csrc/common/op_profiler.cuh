#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cudesign {

// Lightweight opt-in GPU op profiler activated ONLY when CUDESIGN_PROFILE_OPS=1.
// Automatically skips timing during CUDA Graph capture and has zero overhead when disabled.
class OpProfiler {
public:
    struct Stat {
        double total_ms = 0.0;
        int64_t calls = 0;
    };

    static OpProfiler& instance() {
        static OpProfiler inst;
        return inst;
    }

    static bool enabled() {
        static const bool on = []() {
            const char* env = std::getenv("CUDESIGN_PROFILE_OPS");
            return env && env[0] == '1';
        }();
        return on;
    }

    void record(const char* name, double ms) {
        auto& s = stats_[name];
        s.total_ms += ms;
        s.calls += 1;
    }

    void reset() {
        stats_.clear();
    }

    void print_summary(const char* header = "cuDesign Op Profile") const {
        if (stats_.empty()) return;
        std::vector<std::pair<std::string, Stat>> items(stats_.begin(), stats_.end());
        double grand = 0.0;
        for (const auto& kv : items) grand += kv.second.total_ms;
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.second.total_ms > b.second.total_ms;
        });
        fprintf(stderr, "\n=== %s (sum=%.2f ms) ===\n", header, grand);
        fprintf(stderr, "%-32s %10s %8s %10s %7s\n", "Op", "Total(ms)", "Calls", "Avg(ms)", "Share");
        for (const auto& kv : items) {
            double avg = (kv.second.calls > 0) ? (kv.second.total_ms / kv.second.calls) : 0.0;
            double pct = (grand > 0.0) ? (100.0 * kv.second.total_ms / grand) : 0.0;
            fprintf(stderr, "%-32s %10.3f %8lld %10.4f %6.2f%%\n",
                    kv.first.c_str(), kv.second.total_ms,
                    static_cast<long long>(kv.second.calls), avg, pct);
        }
        fprintf(stderr, "==========================================\n");
    }

private:
    OpProfiler() = default;
    ~OpProfiler() {
        if (enabled() && !stats_.empty()) {
            print_summary();
        }
    }
    std::unordered_map<std::string, Stat> stats_;
};

class ScopedOpTimer {
public:
    ScopedOpTimer(const char* name, cudaStream_t stream) : name_(name), stream_(stream), active_(false) {
        if (!OpProfiler::enabled()) return;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream_, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cudaEventCreate(&start_) == cudaSuccess) {
            if (cudaEventCreate(&stop_) == cudaSuccess) {
                cudaEventRecord(start_, stream_);
                active_ = true;
            } else {
                cudaEventDestroy(start_);
            }
        }
    }

    ~ScopedOpTimer() {
        if (!active_) return;
        cudaEventRecord(stop_, stream_);
        cudaEventSynchronize(stop_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_, stop_);
        OpProfiler::instance().record(name_, static_cast<double>(ms));
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

private:
    const char* name_;
    cudaStream_t stream_;
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
    bool active_;
};

} // namespace cudesign

#define CUDESIGN_PROF_CONCAT_INNER(a, b) a##b
#define CUDESIGN_PROF_CONCAT(a, b) CUDESIGN_PROF_CONCAT_INNER(a, b)
#define CUDESIGN_PROF_SCOPE(name, stream) \
    ::cudesign::ScopedOpTimer CUDESIGN_PROF_CONCAT(_cd_prof_, __LINE__)(name, stream)
