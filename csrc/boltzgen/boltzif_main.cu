#include "boltzif_engine.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

BoltzIFHostInputs load_fixture_inputs(const std::string& dir, int M, int N) {
    BoltzIFHostInputs in;
    in.M = M;
    in.N = N;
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
    in.valid_mask = read_raw<uint8_t>(dir + "/valid_mask.u8");
    in.center_coords = read_raw<float>(dir + "/center_coords.f32");
    in.bb4_coords = read_raw<float>(dir + "/bb4_coords.f32");
    in.asym_id = read_raw<int32_t>(dir + "/asym_id.i32");
    in.res_index = read_raw<int32_t>(dir + "/res_index.i32");
    in.token_bonds = read_raw<float>(dir + "/token_bonds.f32");
    in.type_bonds = read_raw<int32_t>(dir + "/type_bonds.i32");
    in.design_mask = read_raw<uint8_t>(dir + "/design_mask.u8");
    in.res_type_clone = read_raw<int32_t>(dir + "/res_type_clone.i32");
    std::string cm_path = dir + "/constraint_mask.f32";
    if (std::filesystem::exists(cm_path)) {
        in.constraint_mask = read_raw<float>(cm_path);
    }
    return in;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int M = 0, N = 0, B = 1;
    float temp = 0.1f;
    bool greedy = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) { temp = std::stof(argv[++i]); greedy = false; }
        else if (a == "--greedy") greedy = true;
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty() || M <= 0 || N <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzif verify --weights <cudw> --fixture <dir> --out-dir <dir> --M <M> --N <N> [--B 1] [--greedy | --temp 0.1]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzIFEngine engine;
    engine.load_weights(weights);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture_inputs(fixture_dir, M, N);
    BoltzIFEncodedState dbg;
    engine.encode(in, &dbg);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<int32_t> forced_orders;
    std::string ord_path = fixture_dir + "/forced_orders.i32";
    if (std::filesystem::exists(ord_path)) forced_orders = read_raw<int32_t>(ord_path);

    std::vector<float> forced_u;
    std::string u_path = fixture_dir + "/forced_uniforms.f32";
    if (std::filesystem::exists(u_path)) forced_u = read_raw<float>(u_path);

    BoltzIFSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy;

    std::vector<int32_t> out_toks;
    std::vector<float> out_logits;
    engine.sample_batched(B, in, opts, out_toks, &out_logits,
                          forced_orders.empty() ? nullptr : forced_orders.data(),
                          forced_u.empty() ? nullptr : forced_u.data());
    auto t3 = std::chrono::high_resolution_clock::now();

    write_raw(out_dir + "/cu_s_inputs.f32", dbg.h_s_inputs);
    write_raw(out_dir + "/cu_s_enc.f32", dbg.h_s_enc);
    write_raw(out_dir + "/cu_z_enc.f32", dbg.h_z_enc);
    write_raw(out_dir + "/cu_src_knn.i32", dbg.src_knn);
    write_raw(out_dir + "/cu_tokens.i32", out_toks);
    write_raw(out_dir + "/cu_logits.f32", out_logits);

    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double enc_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[cudesign-boltzif] verify complete: M=%d N=%d Nv=%d K=%d B=%d | load=%.2fms encode=%.2fms decode=%.2fms -> %s\n",
           M, N, dbg.N_valid, dbg.K, B, load_ms, enc_ms, dec_ms, out_dir.c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, fixture_dir;
    int M = 0, N = 0, B = 64, iters = 10;
    float temp = 0.1f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
    }
    if (weights.empty() || fixture_dir.empty() || M <= 0 || N <= 0 || B <= 0 || iters <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzif bench --weights <cudw> --fixture <dir> --M <M> --N <N> [--B 64] [--iters 10]\n");
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzIFEngine engine;
    engine.load_weights(weights);
    auto t1 = std::chrono::high_resolution_clock::now();
    auto in = load_fixture_inputs(fixture_dir, M, N);

    BoltzIFSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = false;
    std::vector<int32_t> out_toks;

    // Warmup
    engine.encode(in);
    engine.sample_batched(B, in, opts, out_toks);

    auto tb0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        opts.seed = 100 + it;
        engine.encode(in);
        engine.sample_batched(B, in, opts, out_toks);
    }
    auto tb1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / iters;
    double seq_per_s = (B * 1000.0) / avg_ms;

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    printf("[cudesign-boltzif] bench: M=%d N=%d B=%d | load=%.2fms | avg=%.2fms (%.1f seq/s) | gpu_used=%.1f MiB\n",
           M, N, B, load_ms, avg_ms, seq_per_s, used_mib);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = (argc >= 2) ? argv[1] : "";
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        fprintf(stderr,
                "cudesign-boltzif: Native C++/CUDA BoltzIF all-atom inverse folding engine\n"
                "Subcommands:\n"
                "  verify   Verify exact FP32 parity against upstream boltzgen1_ifold.ckpt fixture\n"
                "  bench    Benchmark batched all-atom inverse folding throughput (seq/s)\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
