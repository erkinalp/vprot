#include "rfdiff_engine.cuh"

#include <chrono>
#include <cmath>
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

struct StepData {
    std::vector<float> msa_latent, msa_full, seq_oh, xyz_in, t1d, t2d, xyz_t_ca, alpha_t, msa_prev;
    std::vector<int32_t> idx;
};

StepData load_step(const std::string& dir, const std::string& prefix) {
    StepData d;
    d.msa_latent = read_raw<float>(dir + "/" + prefix + "_msa_latent.f32");
    d.msa_full = read_raw<float>(dir + "/" + prefix + "_msa_full.f32");
    d.seq_oh = read_raw<float>(dir + "/" + prefix + "_seq_onehot.f32");
    d.xyz_in = read_raw<float>(dir + "/" + prefix + "_xyz_in_bb.f32");
    d.idx = read_raw<int32_t>(dir + "/" + prefix + "_idx.i32");
    d.t1d = read_raw<float>(dir + "/" + prefix + "_t1d.f32");
    d.t2d = read_raw<float>(dir + "/" + prefix + "_t2d.f32");
    d.xyz_t_ca = read_raw<float>(dir + "/" + prefix + "_xyz_t_ca.f32");
    d.alpha_t = read_raw<float>(dir + "/" + prefix + "_alpha_t.f32");
    d.msa_prev = read_raw<float>(dir + "/" + prefix + "_msa_prev.f32");
    return d;
}

RFdiffStepInputs as_inputs(const StepData& d, int L, const uint8_t* motif_mask, bool has_msa_prev) {
    RFdiffStepInputs in;
    in.L = L;
    in.msa_latent = d.msa_latent.data();
    in.msa_full = d.msa_full.data();
    in.seq_onehot = d.seq_oh.data();
    in.xyz_in_bb = d.xyz_in.data();
    in.idx = d.idx.data();
    in.t1d = d.t1d.data();
    in.t2d = d.t2d.data();
    in.xyz_t_ca = d.xyz_t_ca.data();
    in.alpha_t = d.alpha_t.data();
    in.msa_prev = has_msa_prev ? d.msa_prev.data() : nullptr;
    in.motif_mask = motif_mask;
    return in;
}

} // namespace

int main(int argc, char** argv) {
    std::string cmd = (argc >= 2) ? argv[1] : "";
    std::string weights_path, fix_dir, out_dir;
    int L = 0, steps = 50;
    bool use_graph = false, fast_mode = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--cuda-graph") use_graph = true;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag: %s\n", a.c_str()); return 1; }
    }
    if (cmd.empty() || weights_path.empty() || fix_dir.empty() || L <= 0 || steps < 1) {
        fprintf(stderr,
                "Usage:\n"
                "  cudesign-rfdiff verify --weights <rfdiffusion_ab.cudw> --fixture-dir <dir> --L <L> [--out-dir <dir>] [--cuda-graph] [--fast|--exact]\n"
                "  cudesign-rfdiff bench  --weights <rfdiffusion_ab.cudw> --fixture-dir <dir> --L <L> [--steps 50] [--cuda-graph] [--fast|--exact]\n");
        return 1;
    }

    RFdiffAbEngine eng;
    auto t_load0 = std::chrono::high_resolution_clock::now();
    eng.load_weights(weights_path, RFdiffConfig{}, fast_mode);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    printf("[cudesign-rfdiff] Loaded %s (%s) in %.1f ms\n",
           weights_path.c_str(), fast_mode ? "bf16-fast" : "fp32-exact", load_ms);

    auto diff_mask = read_raw<uint8_t>(fix_dir + "/diffusion_mask.u8");
    auto s50 = load_step(fix_dir, "s50");
    auto s49 = load_step(fix_dir, "s49");

    if (cmd == "verify") {
        std::string dump_dir = out_dir.empty() ? fix_dir : out_dir;
        // Step t=50 (non-selfcond) with stage dumps
        RFdiffDebugDump dbg50{dump_dir, "s50", true};
        auto t0 = std::chrono::high_resolution_clock::now();
        auto out50 = eng.forward_step(as_inputs(s50, L, diff_mask.data(), false), false, &dbg50);
        auto t1 = std::chrono::high_resolution_clock::now();
        printf("[cudesign-rfdiff] step t=50 (%s, eager): mean_pLDDT=%.6f in %.1f ms\n",
               fast_mode ? "bf16-fast" : "fp32-exact", out50.mean_plddt,
               std::chrono::duration<double, std::milli>(t1 - t0).count());

        // Step t=49 (selfcond) eager
        RFdiffDebugDump dbg49{dump_dir, "s49", false};
        auto t2 = std::chrono::high_resolution_clock::now();
        auto out49 = eng.forward_step(as_inputs(s49, L, diff_mask.data(), true), false, &dbg49);
        auto t3 = std::chrono::high_resolution_clock::now();
        printf("[cudesign-rfdiff] step t=49 (%s, eager, selfcond): mean_pLDDT=%.6f in %.1f ms\n",
               fast_mode ? "bf16-fast" : "fp32-exact", out49.mean_plddt,
               std::chrono::duration<double, std::milli>(t3 - t2).count());

        // Verify whole-step CUDA Graph matches eager bit-for-bit on t=49!
        auto out49_g = eng.forward_step(as_inputs(s49, L, diff_mask.data(), true), true, nullptr);
        float max_graph_diff = 0.0f;
        for (size_t i = 0; i < out49.px0_bb.size(); ++i) {
            max_graph_diff = std::max(max_graph_diff, std::fabs(out49.px0_bb[i] - out49_g.px0_bb[i]));
        }
        printf("[cudesign-rfdiff] CUDA Graph vs eager max_abs(px0_bb)=%.3e\n", max_graph_diff);

        // Verify native GPU xyz_to_t2d + correct_selfcond against upstream s49_t2d.f32
        auto xyz_true = read_raw<float>(fix_dir + "/xyz_true_bb.f32");
        auto loop_mask = read_raw<uint8_t>(fix_dir + "/loop_mask.u8");
        auto target_mask = read_raw<uint8_t>(fix_dir + "/target_mask.u8");
        auto interchain_mask = read_raw<uint8_t>(fix_dir + "/interchain_mask.u8");
        int LL = L * L;
        std::vector<uint8_t> const_mask2d(LL, 0);
        for (int i = 0; i < L; ++i) {
            bool ti = target_mask[i] != 0;
            bool di = (!ti) && (loop_mask[i] == 0);
            for (int j = 0; j < L; ++j) {
                bool tj = target_mask[j] != 0;
                bool dj = (!tj) && (loop_mask[j] == 0);
                bool ic = interchain_mask[static_cast<size_t>(i) * L + j] != 0;
                const_mask2d[static_cast<size_t>(i) * L + j] = ((ti && tj) || (di && dj && !ic)) ? 1 : 0;
            }
        }
        float *d_xt = nullptr, *d_px0 = nullptr, *d_t2d_true = nullptr, *d_t2d_sc = nullptr;
        uint8_t* d_cm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xt, L * 9 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_px0, L * 9 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_t2d_true, static_cast<size_t>(LL) * 45 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_t2d_sc, static_cast<size_t>(LL) * 45 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cm, LL * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_xt, xyz_true.data(), L * 9 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_px0, out50.px0_bb.data(), L * 9 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cm, const_mask2d.data(), LL * sizeof(uint8_t), cudaMemcpyHostToDevice));
        compute_xyz_to_t2d_gpu(d_xt, d_t2d_true, L, eng.stream());
        compute_t2d_selfcond_gpu(d_px0, d_t2d_true, d_cm, d_t2d_sc, L, eng.stream());
        std::vector<float> h_t2d_sc(static_cast<size_t>(LL) * 45);
        CUDA_CHECK(cudaMemcpyAsync(h_t2d_sc.data(), d_t2d_sc, h_t2d_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, eng.stream()));
        CUDA_CHECK(cudaStreamSynchronize(eng.stream()));
        std::ofstream f(dump_dir + "/cu_s49_t2d.f32", std::ios::binary);
        f.write(reinterpret_cast<const char*>(h_t2d_sc.data()), static_cast<std::streamsize>(h_t2d_sc.size() * sizeof(float)));
        CUDA_CHECK(cudaFree(d_xt));
        CUDA_CHECK(cudaFree(d_px0));
        CUDA_CHECK(cudaFree(d_t2d_true));
        CUDA_CHECK(cudaFree(d_t2d_sc));
        CUDA_CHECK(cudaFree(d_cm));
    } else if (cmd == "bench") {
        auto in49 = as_inputs(s49, L, diff_mask.data(), true);
        // Warmup (captures graph if use_graph=true)
        (void)eng.forward_step(in49, use_graph, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int s = 0; s < steps; ++s) {
            (void)eng.forward_step(in49, use_graph, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("[cudesign-rfdiff] bench (%s, L=%d, steps=%d, cuda_graph=%s): %.1f ms total (%.2f ms/step), gpu_used=%.1f MiB\n",
               fast_mode ? "bf16-fast" : "fp32-exact", L, steps, use_graph ? "ON" : "OFF", total_ms, total_ms / steps, used_mib);
    }

    return 0;
}
