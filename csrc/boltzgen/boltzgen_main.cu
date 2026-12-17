#include "boltzgen_engine.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cudesign::boltzgen;

namespace {

template <typename T>
std::vector<T> read_raw(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open " + p);
    size_t n = static_cast<size_t>(f.tellg());
    if (n % sizeof(T) != 0) {
        throw std::runtime_error("File size not divisible by element size: " + p);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> out(n / sizeof(T));
    if (n > 0) f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    return out;
}

template <typename T>
void write_raw(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to write " + p);
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

BoltzGenHostInputs load_fixture(const std::string& dir, int M, int N, int S_msa) {
    BoltzGenHostInputs in;
    in.M = M;
    in.N = N;
    in.S_msa = S_msa;
    in.atom_feats = read_raw<float>(dir + "/atom_feats.f32");
    in.ref_pos = read_raw<float>(dir + "/ref_pos.f32");
    in.atom_pad_mask = read_raw<float>(dir + "/atom_pad_mask.f32");
    in.ref_space_uid = read_raw<int32_t>(dir + "/ref_space_uid.i32");
    in.atom_to_tok_idx = read_raw<int32_t>(dir + "/atom_to_tok_idx.i32");
    in.res_type = read_raw<float>(dir + "/res_type.f32");
    in.profile_del = read_raw<float>(dir + "/profile_del.f32");
    in.method_feature = read_raw<int32_t>(dir + "/method_feature.i32");
    in.modified = read_raw<int32_t>(dir + "/modified.i32");
    in.cyclic = read_raw<float>(dir + "/cyclic.f32");
    in.mol_type = read_raw<int32_t>(dir + "/mol_type.i32");
    in.design_mask = read_raw<int32_t>(dir + "/design_mask.i32");
    in.binding_type = read_raw<int32_t>(dir + "/binding_type.i32");
    in.ss_type = read_raw<int32_t>(dir + "/ss_type.i32");
    in.token_pad_mask = read_raw<float>(dir + "/token_pad_mask.f32");
    in.feature_asym_id = read_raw<int32_t>(dir + "/feature_asym_id.i32");
    in.feature_res_index = read_raw<int32_t>(dir + "/feature_res_index.i32");
    in.entity_id = read_raw<int32_t>(dir + "/entity_id.i32");
    in.token_index = read_raw<int32_t>(dir + "/token_index.i32");
    in.sym_id = read_raw<int32_t>(dir + "/sym_id.i32");
    in.token_bonds = read_raw<float>(dir + "/token_bonds.f32");
    in.type_bonds = read_raw<int32_t>(dir + "/type_bonds.i32");
    in.contact_conditioning = read_raw<float>(dir + "/contact_conditioning.f32");
    in.contact_threshold = read_raw<float>(dir + "/contact_threshold.f32");
    in.token_distance_mask = read_raw<float>(dir + "/token_distance_mask.f32");
    in.center_coords = read_raw<float>(dir + "/center_coords.f32");
    in.bb4_coords = read_raw<float>(dir + "/bb4_coords.f32");
    in.msa_feat = read_raw<float>(dir + "/msa_feat.f32");
    in.msa_mask = read_raw<float>(dir + "/msa_mask.f32");
    return in;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3;
    float sigma = 16.0f;
    bool test_graph = true;
    bool fast_mode = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--S" && i + 1 < argc) S_msa = std::stoi(argv[++i]);
        else if (a == "--recycles" && i + 1 < argc) recycles = std::stoi(argv[++i]);
        else if (a == "--sigma" && i + 1 < argc) sigma = std::stof(argv[++i]);
        else if (a == "--no-cuda-graph") test_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for verify: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty() || M <= 0 || N <= 0 || recycles < 0) {
        fprintf(stderr, "Usage: cudesign-boltzgen verify --weights <cudw> --fixture <dir> --out-dir <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--sigma 16.0] [--fast|--exact]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine engine;
    engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    BoltzGenDebugDump dbg;
    engine.prepare_design(in, recycles, &dbg);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto r_noisy = read_raw<float>(fixture_dir + "/r_noisy.f32");
    std::vector<float> x_den_eager, r_upd_eager;
    engine.denoise_step(r_noisy.data(), sigma, /*use_cuda_graph=*/false, x_den_eager, &r_upd_eager);
    auto t3 = std::chrono::high_resolution_clock::now();

    float graph_max_diff = 0.0f;
    if (test_graph) {
        std::vector<float> x_den_graph;
        engine.denoise_step(r_noisy.data(), sigma, /*use_cuda_graph=*/true, x_den_graph);
        for (size_t i = 0; i < x_den_eager.size(); ++i) {
            graph_max_diff = std::max(graph_max_diff, std::fabs(x_den_eager[i] - x_den_graph[i]));
        }
    }

    write_raw(out_dir + "/cu_s_inputs.f32", dbg.s_inputs);
    write_raw(out_dir + "/cu_rel_pos.f32", dbg.rel_pos);
    write_raw(out_dir + "/cu_z_init.f32", dbg.z_init);
    write_raw(out_dir + "/cu_td_a_ij.f32", dbg.td_a_ij);
    write_raw(out_dir + "/cu_s_trunk.f32", dbg.s_trunk);
    write_raw(out_dir + "/cu_z_trunk.f32", dbg.z_trunk);
    write_raw(out_dir + "/cu_dc_q.f32", dbg.dc_q);
    write_raw(out_dir + "/cu_dc_c.f32", dbg.dc_c);
    write_raw(out_dir + "/cu_dc_tok_bias.f32", dbg.dc_tok_bias);
    write_raw(out_dir + "/cu_r_update.f32", r_upd_eager);
    write_raw(out_dir + "/cu_x_denoised.f32", x_den_eager);
    BoltzGenSamplerParams sp500;
    sp500.num_sampling_steps = 500;
    write_raw(out_dir + "/cu_sigmas_500.f32", BoltzGenEngine::build_sigma_schedule(sp500));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double step_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[cudesign-boltzgen] verify complete: M=%d N=%d S=%d rec=%d | load=%.1fms trunk+cond=%.1fms step=%.2fms | graph_vs_eager=%.3e | gpu_used=%.1f MiB\n",
           M, N, S_msa, recycles, load_ms, trunk_ms, step_ms, graph_max_diff, used_mib);
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, fixture_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3, steps = 50;
    bool use_graph = true;
    bool fast_mode = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--S" && i + 1 < argc) S_msa = std::stoi(argv[++i]);
        else if (a == "--recycles" && i + 1 < argc) recycles = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (a == "--no-cuda-graph") use_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for bench: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || fixture_dir.empty() || M <= 0 || N <= 0 || steps <= 0 || recycles < 0) {
        fprintf(stderr, "Usage: cudesign-boltzgen bench --weights <cudw> --fixture <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--steps 50] [--fast|--exact]\n");
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine engine;
    engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    // Warmup trunk once before timing steady-state trunk+cond
    engine.prepare_design(in, recycles);
    auto t1b = std::chrono::high_resolution_clock::now();
    engine.prepare_design(in, recycles);
    auto t2 = std::chrono::high_resolution_clock::now();

    BoltzGenSamplerParams sp;
    sp.num_sampling_steps = steps;
    std::vector<float> coords;
    // Warmup graph capture on 1 step
    std::vector<float> dummy_r(static_cast<size_t>(M) * 3, 0.0f), dummy_out;
    engine.denoise_step(dummy_r.data(), 16.0f, use_graph, dummy_out);

    auto t3 = std::chrono::high_resolution_clock::now();
    engine.sample_trajectory(sp, 42, use_graph, coords);
    auto t4 = std::chrono::high_resolution_clock::now();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1b).count();
    double diff_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    printf("[cudesign-boltzgen] bench (%s): M=%d N=%d rec=%d steps=%d graph=%d | load=%.1fms trunk+cond=%.1fms diff=%.1fms (%.2fms/step) | gpu_used=%.1f MiB\n",
           fast_mode ? "bf16-fast" : "fp32-exact", M, N, recycles, steps, use_graph ? 1 : 0,
           load_ms, trunk_ms, diff_ms, diff_ms / steps, used_mib);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = (argc >= 2) ? argv[1] : "";
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        fprintf(stderr,
                "cudesign-boltzgen: Native C++/CUDA BoltzGen-1 all-atom Pairformer + EDM engine\n"
                "Subcommands:\n"
                "  verify   Verify stage-by-stage strict FP32 parity against boltzgen1_diverse.ckpt\n"
                "  bench    Benchmark trunk + CUDA-Graphed EDM sampling latency & VRAM\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
