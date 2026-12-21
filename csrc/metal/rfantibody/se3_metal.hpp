#pragma once

#include "metal_ctx.hpp"
#include "rf_ops_metal.hpp"
#include <cstdint>
#include <string>

namespace vprot {
namespace rfantibody {

enum class PopulateEdgeMode {
    LIN = 0,     // r
    ARCSIN = 1,  // arcsinh(max(r, 4.0) - 4.0) / 3.0 (RF2_Ab)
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
    int num_degrees = 2;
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
    WeightMat w0, w1, w2;
    metal::MetalSlice b0, ln0_w, ln0_b, b1, ln1_w, ln1_b;
};

struct SE3Weights {
    RadialMLPWeights kv_in0;
    RadialMLPWeights kv_in1;
    metal::MetalSlice q_w0, q_w1;
    metal::MetalSlice proj_w0, proj_w1;

    metal::MetalSlice gn_w, gn_b;

    metal::MetalSlice fin_lin_w0, fin_lin_w1;
    RadialMLPWeights fin_conv_out0;
    RadialMLPWeights fin_conv_out1;
    metal::MetalSlice fin_self_w0, fin_self_w1;
};

struct SE3Graph {
    int N = 0;
    int E = 0;
    metal::MetalSlice d_src;
    metal::MetalSlice d_dst;
    metal::MetalSlice d_rel_pos;
    metal::MetalSlice d_dst_offsets;
    metal::MetalSlice d_dst_edge_ids;
};

SE3Weights bind_se3_weights_metal(const metal::MetalWeightSlab& slab,
                                  const std::string& prefix,
                                  const SE3Config& cfg);

void build_dst_csr_metal(metal::MetalContext& ctx,
                         const metal::MetalSlice& d_dst, int N, int E,
                         const metal::MetalSlice& d_dst_offsets,
                         const metal::MetalSlice& d_dst_edge_ids,
                         metal::MetalArena& scratch);

void build_full_graph_dst_csr_metal(metal::MetalContext& ctx, int N,
                                    const metal::MetalSlice& d_dst_offsets,
                                    const metal::MetalSlice& d_dst_edge_ids);

void compute_se3_basis_deg1_metal(metal::MetalContext& ctx,
                                  const metal::MetalSlice& d_rel_pos, int E,
                                  const metal::MetalSlice* d_basis_in0,
                                  const metal::MetalSlice* d_basis_in1,
                                  const metal::MetalSlice* d_basis_out0,
                                  const metal::MetalSlice* d_basis_out1);

void se3_transformer_forward_metal(metal::MetalContext& ctx,
                                   const SE3Config& cfg,
                                   const SE3Weights& w,
                                   const SE3Graph& graph,
                                   const metal::MetalSlice& d_x0,
                                   const metal::MetalSlice& d_x1,
                                   const metal::MetalSlice& d_e0,
                                   const metal::MetalSlice& d_out0,
                                   const metal::MetalSlice& d_out1,
                                   metal::PrecisionMode mode,
                                   metal::MetalArena& scratch);

}  // namespace rfantibody
}  // namespace vprot
