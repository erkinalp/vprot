#include "se3_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace vprot;
using namespace vprot::metal;
using namespace vprot::rfantibody;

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

template <typename T>
void write_raw(const std::string& p, const T* data, size_t count) {
    std::ofstream f(p, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write %s\n", p.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode, dir;
    int L = 32;
    bool check_fast = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--check-fast") check_fast = true;
    }
    if (mode.empty() || dir.empty()) {
        fprintf(stderr, "Usage: vprot-test-se3 --mode rf2|rfdiff --dir <fixture_dir> --L <L> [--check-fast]\n");
        return 1;
    }

    SE3Config cfg;
    if (mode == "rf2") {
        cfg.num_layers = 1;
        cfg.num_channels = 48;
        cfg.num_degrees = 2;
        cfg.num_heads = 4;
        cfg.channels_div = 4;
        cfg.l0_in = 32;
        cfg.l0_out = 32;
        cfg.l1_in = 2;
        cfg.l1_out = 2;
        cfg.edge_dim = 32;
        cfg.populate_edge = PopulateEdgeMode::ARCSIN;
        cfg.final_layer = FinalLayerMode::LIN;
    } else if (mode == "rfdiff") {
        cfg.num_layers = 1;
        cfg.num_channels = 32;
        cfg.num_degrees = 2;
        cfg.num_heads = 4;
        cfg.channels_div = 4;
        cfg.l0_in = 8;
        cfg.l0_out = 8;
        cfg.l1_in = 3;
        cfg.l1_out = 2;
        cfg.edge_dim = 32;
        cfg.populate_edge = PopulateEdgeMode::LIN;
        cfg.final_layer = FinalLayerMode::CONV;
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }

    auto src = read_raw<int32_t>(dir + "/src.i32");
    auto dst = read_raw<int32_t>(dir + "/dst.i32");
    auto rel_pos = read_raw<float>(dir + "/rel_pos.f32");
    auto x0 = read_raw<float>(dir + "/x0.f32");
    auto x1 = read_raw<float>(dir + "/x1.f32");
    auto e0 = read_raw<float>(dir + "/e0.f32");
    int E = static_cast<int>(src.size());

    MetalContext ctx;
    register_rf_metal_shaders(ctx, true);

    MetalWeightSlab slab;
    slab.load(dir + "/se3_weights.cudw");
    if (check_fast) slab.build_f16_shadow();
    SE3Weights w = bind_se3_weights_metal(slab, "", cfg);

    MetalArena io_arena;
    io_arena.reserve(64ULL * 1024 * 1024);
    MetalArena scratch;
    scratch.reserve(128ULL * 1024 * 1024);

    MetalSlice d_src = io_arena.alloc<int32_t>(E);
    MetalSlice d_dst = io_arena.alloc<int32_t>(E);
    MetalSlice d_dst_off = io_arena.alloc<int32_t>(L + 1);
    MetalSlice d_dst_eid = io_arena.alloc<int32_t>(E);
    MetalSlice d_rp = io_arena.alloc<float>(static_cast<size_t>(E) * 3);
    MetalSlice d_x0 = io_arena.alloc<float>(x0.size());
    MetalSlice d_x1 = io_arena.alloc<float>(x1.size());
    MetalSlice d_e0 = io_arena.alloc<float>(e0.size());
    MetalSlice d_out0 = io_arena.alloc<float>(static_cast<size_t>(L) * cfg.l0_out);
    MetalSlice d_out1 = io_arena.alloc<float>(static_cast<size_t>(L) * cfg.l1_out * 3);
    MetalSlice d_bi0 = io_arena.alloc<float>(static_cast<size_t>(E) * 8);
    MetalSlice d_bi1 = io_arena.alloc<float>(static_cast<size_t>(E) * 48);
    MetalSlice d_bo0 = io_arena.alloc<float>(static_cast<size_t>(E) * 8);
    MetalSlice d_bo1 = io_arena.alloc<float>(static_cast<size_t>(E) * 48);

    std::memcpy(d_src.ptr<int32_t>(), src.data(), src.size() * sizeof(int32_t));
    std::memcpy(d_dst.ptr<int32_t>(), dst.data(), dst.size() * sizeof(int32_t));
    std::memcpy(d_rp.ptr<float>(), rel_pos.data(), rel_pos.size() * sizeof(float));
    std::memcpy(d_x0.ptr<float>(), x0.data(), x0.size() * sizeof(float));
    std::memcpy(d_x1.ptr<float>(), x1.data(), x1.size() * sizeof(float));
    std::memcpy(d_e0.ptr<float>(), e0.data(), e0.size() * sizeof(float));

    ctx.begin_batch();
    compute_se3_basis_deg1_metal(ctx, d_rp, E, &d_bi0, &d_bi1, &d_bo0, &d_bo1);
    build_dst_csr_metal(ctx, d_dst, L, E, d_dst_off, d_dst_eid, scratch);
    SE3Graph graph{L, E, d_src, d_dst, d_rp, d_dst_off, d_dst_eid};
    se3_transformer_forward_metal(ctx, cfg, w, graph, d_x0, d_x1, d_e0, d_out0, d_out1,
                                  PrecisionMode::Exact, scratch);
    ctx.commit_and_wait();

    write_raw(dir + "/cu_basis_in0.f32", d_bi0.ptr<float>(), static_cast<size_t>(E) * 8);
    write_raw(dir + "/cu_basis_in1.f32", d_bi1.ptr<float>(), static_cast<size_t>(E) * 48);
    write_raw(dir + "/cu_basis_out0.f32", d_bo0.ptr<float>(), static_cast<size_t>(E) * 8);
    write_raw(dir + "/cu_basis_out1.f32", d_bo1.ptr<float>(), static_cast<size_t>(E) * 48);
    write_raw(dir + "/cu_out0.f32", d_out0.ptr<float>(), static_cast<size_t>(L) * cfg.l0_out);
    write_raw(dir + "/cu_out1.f32", d_out1.ptr<float>(), static_cast<size_t>(L) * cfg.l1_out * 3);

    printf("Wrote zero-DGL Metal SE3Transformer outputs to %s (mode=%s, L=%d, E=%d, device=%s)\n",
           dir.c_str(), mode.c_str(), L, E, ctx.device_name().c_str());

    if (check_fast) {
        std::vector<float> ex0(d_out0.ptr<float>(), d_out0.ptr<float>() + L * cfg.l0_out);
        std::vector<float> ex1(d_out1.ptr<float>(), d_out1.ptr<float>() + L * cfg.l1_out * 3);
        scratch.reset();
        ctx.begin_batch();
        se3_transformer_forward_metal(ctx, cfg, w, graph, d_x0, d_x1, d_e0, d_out0, d_out1,
                                      PrecisionMode::Fast, scratch);
        ctx.commit_and_wait();
        const float* f0 = d_out0.ptr<float>();
        const float* f1 = d_out1.ptr<float>();
        float max_d0 = 0.0f, max_d1 = 0.0f;
        for (size_t i = 0; i < ex0.size(); ++i) max_d0 = std::max(max_d0, std::fabs(ex0[i] - f0[i]));
        for (size_t i = 0; i < ex1.size(); ++i) max_d1 = std::max(max_d1, std::fabs(ex1[i] - f1[i]));
        printf("[vprot-test-se3 metal] fast factorized vs exact: max_abs(out0)=%.3e max_abs(out1)=%.3e\n", max_d0, max_d1);
        if (!std::isfinite(max_d0) || !std::isfinite(max_d1) || max_d0 > 5e-2f || max_d1 > 5e-2f) {
            fprintf(stderr, "ERROR: fast SE3 parity failed!\n");
            return 2;
        }
    }
    return 0;
}
