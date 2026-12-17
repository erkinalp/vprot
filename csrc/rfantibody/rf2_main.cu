#include "rf2_engine.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace cudesign;
using namespace cudesign::rfantibody;

namespace {

template <typename T>
std::vector<T> read_raw(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", p.c_str());
        std::exit(EXIT_FAILURE);
    }
    size_t n = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> out(n / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string cmd = (argc >= 2) ? argv[1] : "";
    std::string weights_path, fix_dir, out_dir;
    int L = 0, recycles = 1, iters = 3;
    bool fast_mode = false, use_graph = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--recycles" && i + 1 < argc) recycles = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-cuda-graph") use_graph = false;
        else { fprintf(stderr, "Unknown flag: %s\n", a.c_str()); return 1; }
    }
    if (cmd.empty() || weights_path.empty() || fix_dir.empty() || L <= 0 || recycles < 0 || iters < 1) {
        fprintf(stderr,
                "Usage:\n"
                "  cudesign-rf2 verify --weights <rf2_ab.cudw> --fixture-dir <dir> --L <L> --recycles <R> [--out-dir <dir>] [--fast|--exact] [--no-cuda-graph]\n"
                "  cudesign-rf2 bench  --weights <rf2_ab.cudw> --fixture-dir <dir> --L <L> --recycles <R> [--iters 3] [--fast|--exact] [--no-cuda-graph]\n");
        return 1;
    }

    auto msa_latent = read_raw<float>(fix_dir + "/msa_latent.f32");
    auto msa_full = read_raw<float>(fix_dir + "/msa_full.f32");
    auto seq = read_raw<int32_t>(fix_dir + "/seq.i32");
    auto idx = read_raw<int32_t>(fix_dir + "/idx.i32");
    auto t1d = read_raw<float>(fix_dir + "/t1d.f32");
    auto t2d = read_raw<float>(fix_dir + "/t2d.f32");
    auto xyz_t_ca = read_raw<float>(fix_dir + "/xyz_t_ca.f32");
    auto alpha_t = read_raw<float>(fix_dir + "/alpha_t.f32");
    auto mask_t = read_raw<float>(fix_dir + "/mask_t.f32");
    auto same_chain = read_raw<float>(fix_dir + "/same_chain.f32");
    auto xyz_prev_bb = read_raw<float>(fix_dir + "/xyz_prev_bb.f32");
    auto mask_recycle = read_raw<float>(fix_dir + "/mask_recycle.f32");

    RF2Inputs in;
    in.L = L;
    in.msa_latent = msa_latent.data();
    in.msa_full = msa_full.data();
    in.seq = seq.data();
    in.idx = idx.data();
    in.t1d = t1d.data();
    in.t2d = t2d.data();
    in.xyz_t_ca = xyz_t_ca.data();
    in.alpha_t = alpha_t.data();
    in.mask_t = mask_t.data();
    in.same_chain = same_chain.data();
    in.xyz_prev_bb = xyz_prev_bb.data();
    in.mask_recycle = mask_recycle.data();

    RF2AbEngine eng;
    auto t_load0 = std::chrono::high_resolution_clock::now();
    eng.load_weights(weights_path, RF2Config(), fast_mode);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    printf("[cudesign-rf2] Loaded %s (%s) in %.1f ms\n",
           weights_path.c_str(), fast_mode ? "bf16-fast" : "fp32-exact", load_ms);

    if (cmd == "verify") {
        RF2DebugDump dbg;
        dbg.out_dir = out_dir.empty() ? fix_dir : out_dir;
        dbg.dump_cycle0_stages = true;
        int best_idx = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto res = eng.predict(in, recycles, best_idx, &dbg, use_graph);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (const auto& r : res) {
            printf("[cudesign-rf2] cycle %d: pLDDT=%.6f, i_pAE=%.6f\n", r.cycle, r.mean_plddt, r.i_pae);
        }
        printf("[cudesign-rf2] verify complete (%s, graph=%d, L=%d, recycles=%d, best_cycle=%d) in %.1f ms (%.1f ms/cycle)\n",
               fast_mode ? "bf16-fast" : "fp32-exact", use_graph ? 1 : 0, L, recycles, best_idx, ms, ms / (recycles + 1));
    } else if (cmd == "bench") {
        int best_idx = 0;
        // Warmup
        (void)eng.predict(in, recycles, best_idx, nullptr, use_graph);
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            (void)eng.predict(in, recycles, best_idx, nullptr, use_graph);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        printf("[cudesign-rf2] bench (%s, graph=%d, L=%d, recycles=%d, %d cycles): %.2f ms/design (%.2f ms/cycle), gpu_used=%.1f MiB\n",
               fast_mode ? "bf16-fast" : "fp32-exact", use_graph ? 1 : 0, L, recycles, recycles + 1, ms, ms / (recycles + 1), used_mib);
    }
    return 0;
}
