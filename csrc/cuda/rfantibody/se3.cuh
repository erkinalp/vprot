#pragma once

#include "cuda_utils.cuh"
#include "tc_ops.cuh"
#include <cstdint>
#include <string>

namespace cudesign {
namespace rfantibody {

enum class PopulateEdgeMode {
    LIN = 0,     // r
    ARCSIN = 1,  // arcsinh(max(r, 4.0) - 4.0) / 3.0  (RF2_Ab)
    LOG = 2,     // log(1 + r)
    ZERO = 3     // 0.0
};

enum class FinalLayerMode {
    LIN = 0,   // LinearSE3 (RF2_Ab)
    CONV = 1   // ConvSE3 with self_interaction + sum_over_edge (RFdiffusion_Ab)
};

struct SE3Config {
    int num_layers = 1;
    int num_channels = 48;
    int num_degrees = 2; // degrees {0, 1}
    int num_heads = 4;
    int channels_div = 4;
    int l0_in = 32;
    int l0_out = 32;
    int l1_in = 2;
    int l1_out = 2;
    int edge_dim = 32;
    int mid_dim = 32;
    PopulateEdgeMode populate_edge = PopulateEdgeMode::ARCSIN;
    FinalLayerMode final_layer = FinalLayerMode::LIN;
};

struct RadialMLPWeights {
    const float *w0, *b0; // [mid, edge_dim+1], [mid]
    const float *ln0_w, *ln0_b;
    const float *w1, *b1; // [mid, mid], [mid]
    const float *ln1_w, *ln1_b;
    const float *w2;      // [c_out * c_in * freq, mid] (no bias)
};

struct SE3Weights {
    // graph_modules.0 (AttentionBlockSE3)
    RadialMLPWeights kv_in0;
    RadialMLPWeights kv_in1;
    const float *q_w0, *q_w1;         // [C_val, l0_in], [C_val, l1_in]
    const float *proj_w0, *proj_w1;   // [C_hid, C_val + l0_in], [C_hid, C_val + l1_in]

    // graph_modules.1 (NormSE3)
    const float *gn_w, *gn_b;         // [2 * C_hid]

    // graph_modules.2 (LinearSE3 or ConvSE3)
    const float *fin_lin_w0, *fin_lin_w1; // [l0_out, C_hid], [l1_out, C_hid]
    RadialMLPWeights fin_conv_out0;
    RadialMLPWeights fin_conv_out1;
    const float *fin_self_w0, *fin_self_w1; // [l0_out, C_hid], [l1_out, C_hid]
};

// Zero-DGL sparse graph representation on GPU (CSR by destination node for deterministic pooling).
struct SE3Graph {
    int N = 0;               // number of nodes
    int E = 0;               // number of directed edges
    const int32_t* d_src = nullptr;       // [E]
    const int32_t* d_dst = nullptr;       // [E]
    const float* d_rel_pos = nullptr;     // [E, 3] = xyz[dst] - xyz[src]
    const int32_t* d_dst_offsets = nullptr;  // [N + 1]
    const int32_t* d_dst_edge_ids = nullptr; // [E] edge indices grouped by dst
};

// Load SE3Weights from a WeightSlab given key prefix (e.g. "" or "simulator.main_block.0.str2str.se3.se3.")
SE3Weights bind_se3_weights(const WeightSlab& slab, const std::string& prefix, const SE3Config& cfg);

// Build CSR-by-destination index (d_dst_offsets [N+1], d_dst_edge_ids [E]) on GPU from (d_src, d_dst).
void build_dst_csr(const int32_t* d_dst, int N, int E,
                   int32_t* d_dst_offsets, int32_t* d_dst_edge_ids,
                   DeviceArena& scratch, cudaStream_t stream);

// Deterministic zero-atomicAdd closed-form CSR builder for full off-diagonal graphs (E = N*(N-1)).
void build_full_graph_dst_csr(int N, int32_t* d_dst_offsets, int32_t* d_dst_edge_ids, cudaStream_t stream);

// Compute exact e3nn-compatible equivariant bases for max_degree=1:
//   basis_in0  [E, 1, 2, 4] (optional, pass nullptr to skip)
//   basis_in1  [E, 3, 4, 4] (optional)
//   basis_out0 [E, 4, 2, 1] (optional)
//   basis_out1 [E, 4, 4, 3] (optional)
void compute_se3_basis_deg1(const float* d_rel_pos, int E,
                            float* d_basis_in0,
                            float* d_basis_in1,
                            float* d_basis_out0,
                            float* d_basis_out1,
                            cudaStream_t stream,
                            bool fast_fp32_basis = false);

// Run full zero-DGL SE3Transformer forward pass (strict FP32, or BF16 TC + FP32 basis when bf16 != nullptr):
//   d_x0:   [N, l0_in]
//   d_x1:   [N, l1_in, 3]
//   d_e0:   [E, edge_dim]
//   d_out0: [N, l0_out]
//   d_out1: [N, l1_out, 3]
void se3_transformer_forward_f32(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const SE3Config& cfg,
    const SE3Weights& w,
    const SE3Graph& graph,
    const float* d_x0,
    const float* d_x1,
    const float* d_e0,
    float* d_out0,
    float* d_out1,
    DeviceArena& scratch,
    const BF16Shadow* bf16 = nullptr);

} // namespace rfantibody
} // namespace cudesign
