#include "se3.cuh"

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

template <typename T>
void write_raw(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write %s\n", p.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

} // namespace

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
        fprintf(stderr, "Usage: cudesign-test-se3 --mode rf2|rfdiff --dir <fixture_dir> --L <L>\n");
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

    cudaStream_t stream;
    cublasHandle_t cublas;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_PEDANTIC_MATH));

    WeightSlab slab;
    slab.load(dir + "/se3_weights.cudw", stream);
    SE3Weights w = bind_se3_weights(slab, "", cfg);

    DeviceArena scratch;
    scratch.reserve(128ULL * 1024 * 1024);

    int32_t *d_src, *d_dst, *d_dst_off, *d_dst_eid;
    float *d_rp, *d_x0, *d_x1, *d_e0, *d_out0, *d_out1;
    CUDA_CHECK(cudaMalloc(&d_src, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dst_off, (L + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dst_eid, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rp, E * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x0, x0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x1, x1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_e0, e0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out0, L * cfg.l0_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, L * cfg.l1_out * 3 * sizeof(float)));

    CUDA_CHECK(cudaMemcpyAsync(d_src, src.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_dst, dst.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_rp, rel_pos.data(), E * 3 * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x0, x0.data(), x0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x1, x1.data(), x1.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_e0, e0.data(), e0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    // 1. Verify equivariant bases first
    float *d_bi0, *d_bi1, *d_bo0, *d_bo1;
    CUDA_CHECK(cudaMalloc(&d_bi0, E * 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bi1, E * 48 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bo0, E * 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bo1, E * 48 * sizeof(float)));
    compute_se3_basis_deg1(d_rp, E, d_bi0, d_bi1, d_bo0, d_bo1, stream);

    std::vector<float> h_bi0(E * 8), h_bi1(E * 48), h_bo0(E * 8), h_bo1(E * 48);
    CUDA_CHECK(cudaMemcpyAsync(h_bi0.data(), d_bi0, h_bi0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_bi1.data(), d_bi1, h_bi1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_bo0.data(), d_bo0, h_bo0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_bo1.data(), d_bo1, h_bo1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // 2. Build zero-DGL destination CSR & run full SE3Transformer forward
    scratch.reset();
    build_dst_csr(d_dst, L, E, d_dst_off, d_dst_eid, scratch, stream);
    SE3Graph graph{L, E, d_src, d_dst, d_rp, d_dst_off, d_dst_eid};

    scratch.reset();
    se3_transformer_forward_f32(cublas, stream, cfg, w, graph, d_x0, d_x1, d_e0, d_out0, d_out1, scratch);

    std::vector<float> h_out0(L * cfg.l0_out), h_out1(L * cfg.l1_out * 3);
    CUDA_CHECK(cudaMemcpyAsync(h_out0.data(), d_out0, h_out0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out1.data(), d_out1, h_out1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    write_raw(dir + "/cu_basis_in0.f32", h_bi0);
    write_raw(dir + "/cu_basis_in1.f32", h_bi1);
    write_raw(dir + "/cu_basis_out0.f32", h_bo0);
    write_raw(dir + "/cu_basis_out1.f32", h_bo1);
    write_raw(dir + "/cu_out0.f32", h_out0);
    write_raw(dir + "/cu_out1.f32", h_out1);

    printf("Wrote zero-DGL CUDA SE3Transformer outputs to %s (mode=%s, L=%d, E=%d)\n",
           dir.c_str(), mode.c_str(), L, E);

    if (check_fast) {
        slab.build_bf16_shadow(stream);
        BF16Shadow shadow{slab.raw_f32_base(), slab.raw_f32_count(), slab.raw_bf16_base()};
        CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));
        scratch.reset();
        se3_transformer_forward_f32(cublas, stream, cfg, w, graph, d_x0, d_x1, d_e0, d_out0, d_out1, scratch, &shadow);
        std::vector<float> f_out0(L * cfg.l0_out), f_out1(L * cfg.l1_out * 3);
        CUDA_CHECK(cudaMemcpyAsync(f_out0.data(), d_out0, f_out0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(f_out1.data(), d_out1, f_out1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float max_d0 = 0.0f, max_d1 = 0.0f;
        for (size_t i = 0; i < h_out0.size(); ++i) max_d0 = std::max(max_d0, std::fabs(h_out0[i] - f_out0[i]));
        for (size_t i = 0; i < h_out1.size(); ++i) max_d1 = std::max(max_d1, std::fabs(h_out1[i] - f_out1[i]));
        printf("[cudesign-test-se3] fast factorized vs exact: max_abs(out0)=%.3e max_abs(out1)=%.3e\n", max_d0, max_d1);
        if (!std::isfinite(max_d0) || !std::isfinite(max_d1) || max_d0 > 5e-2f || max_d1 > 5e-2f) {
            fprintf(stderr, "ERROR: fast SE3 parity failed!\n");
            return 2;
        }
    }

    cudaFree(d_bi0); cudaFree(d_bi1); cudaFree(d_bo0); cudaFree(d_bo1);
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_dst_off); cudaFree(d_dst_eid);
    cudaFree(d_rp); cudaFree(d_x0); cudaFree(d_x1); cudaFree(d_e0); cudaFree(d_out0); cudaFree(d_out1);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return 0;
}
