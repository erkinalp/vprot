#pragma once

#include "metal_ctx.hpp"
#include <cstdint>
#include <string>

namespace vprot {
namespace rfantibody {

constexpr float kRfLnEps = 1e-5f;

// Register embedded RFantibody MSL shaders on a MetalContext (idempotent per context).
void register_rf_metal_shaders(metal::MetalContext& ctx, bool exact_math);

// Weight pair holding FP32 slice and optional FP16 shadow slice for MPS GEMM.
struct WeightMat {
    metal::MetalSlice f32;
    metal::MetalSlice f16;
    const metal::MetalSlice* f16_ptr() const { return f16.valid() ? &f16 : nullptr; }
};

inline WeightMat bind_mat(const metal::MetalWeightSlab& s, const std::string& key) {
    WeightMat w{};
    w.f32 = s.f32(key);
    if (s.has_f16()) w.f16 = s.f16(key);
    return w;
}

// ============================================================================
// Basic Metal Ops
// ============================================================================

void rf_linear(metal::MetalContext& ctx,
               const metal::MetalSlice& x,
               const WeightMat& w,
               const metal::MetalSlice* bias,
               const metal::MetalSlice& y,
               int M, int N, int K,
               metal::PrecisionMode mode,
               metal::MetalArena& scratch,
               int act = 0, // 0=none, 1=relu, 2=sigmoid
               float beta = 0.0f);

void rf_layernorm(metal::MetalContext& ctx,
                  const metal::MetalSlice& x,
                  const metal::MetalSlice& w,
                  const metal::MetalSlice& b,
                  const metal::MetalSlice& y,
                  int rows, int cols,
                  bool relu_out = false);

void rf_softmax_rows(metal::MetalContext& ctx,
                     const metal::MetalSlice& x,
                     int rows, int cols);

void rf_add_inplace(metal::MetalContext& ctx, const metal::MetalSlice& a, const metal::MetalSlice& b, size_t n);
void rf_mul_inplace(metal::MetalContext& ctx, const metal::MetalSlice& a, const metal::MetalSlice& b, size_t n);
void rf_add_gated_inplace(metal::MetalContext& ctx, const metal::MetalSlice& dst,
                          const metal::MetalSlice& gate, const metal::MetalSlice& val, size_t n);
void rf_relu_inplace(metal::MetalContext& ctx, const metal::MetalSlice& x, size_t n);
void rf_add_arrays(metal::MetalContext& ctx, const metal::MetalSlice& a, const metal::MetalSlice& b,
                   const metal::MetalSlice& out, size_t n);

void rf_get_cb(metal::MetalContext& ctx, const metal::MetalSlice& xyz, const metal::MetalSlice& cb,
               int L, int stride_atoms);
void rf_pairwise_rbf(metal::MetalContext& ctx,
                     const metal::MetalSlice& xyz,
                     const metal::MetalSlice* mask_2d,
                     const metal::MetalSlice* idx,
                     const metal::MetalSlice* pos_emb,
                     const metal::MetalSlice& out,
                     int L, int atom_stride, int atom_offset,
                     int D_count, float D_min, float D_max, float D_sigma);
void rf_pairwise_rbf_seqsep(metal::MetalContext& ctx,
                            const metal::MetalSlice& xyz,
                            const metal::MetalSlice& idx,
                            const metal::MetalSlice& out,
                            int L, int atom_stride, int atom_offset,
                            int D_count, float D_min, float D_max, float D_sigma);
void rf_apply_rigid_bb(metal::MetalContext& ctx, const metal::MetalSlice& R, const metal::MetalSlice& T,
                       const metal::MetalSlice& xyz_in, const metal::MetalSlice& xyz_out, int L);
void rf_update_rigid_from_se3(metal::MetalContext& ctx, const metal::MetalSlice& shift_l1,
                              const metal::MetalSlice* motif_mask,
                              const metal::MetalSlice& R_inout, const metal::MetalSlice& T_inout,
                              int L, float trans_scale, float rot_scale);
void rf_outer_product_ll(metal::MetalContext& ctx, const metal::MetalSlice& left, const metal::MetalSlice& right,
                         const metal::MetalSlice& out, int L, int Dh);
void rf_concat_pair_1d_1d(metal::MetalContext& ctx, const metal::MetalSlice& pair_in, const metal::MetalSlice& feat_1d,
                          const metal::MetalSlice& out, int L, int d_pair, int d_1d);
void rf_concat_last_dim(metal::MetalContext& ctx, const metal::MetalSlice& a, const metal::MetalSlice& b,
                        const metal::MetalSlice& out, int rows, int da, int db);
void rf_init_rigid_from_bb(metal::MetalContext& ctx, const metal::MetalSlice& xyz_prev,
                           const metal::MetalSlice& R_out, const metal::MetalSlice& T_out,
                           const metal::MetalSlice& xyz_centered, int L);
void rf_build_full_graph_edges(metal::MetalContext& ctx,
                               const metal::MetalSlice& xyz, const metal::MetalSlice& pair_e,
                               const metal::MetalSlice& src_out, const metal::MetalSlice& dst_out,
                               const metal::MetalSlice& rel_pos_out, const metal::MetalSlice& edge_feat_out,
                               int L, int atom_stride, int atom_offset, int E_dim);
void rf_compute_topk_adj(metal::MetalContext& ctx,
                         const metal::MetalSlice& xyz, const metal::MetalSlice& idx,
                         const metal::MetalSlice& D_work, const metal::MetalSlice& adj,
                         int L, int atom_stride, int atom_offset, int top_k, int kmin);
void rf_count_adj_rows(metal::MetalContext& ctx, const metal::MetalSlice& adj, const metal::MetalSlice& row_counts, int L);
void rf_fill_topk_edges(metal::MetalContext& ctx,
                        const metal::MetalSlice& adj, const metal::MetalSlice& row_offsets,
                        const metal::MetalSlice& xyz, const metal::MetalSlice& pair_e,
                        const metal::MetalSlice& src_out, const metal::MetalSlice& dst_out,
                        const metal::MetalSlice& rel_pos_out, const metal::MetalSlice& edge_feat_out,
                        int L, int E_dim);

// ============================================================================
// High-Level Block Weights & Ops (FFN, MSARowAttn, MSAColAttn, MSA2Pair, TriMul, BiasedAxialAttn, SCPred)
// ============================================================================

struct FFNWeights {
    metal::MetalSlice norm_w, norm_b;
    WeightMat l1_w, l2_w;
    metal::MetalSlice l1_b, l2_b;
};

struct MSARowAttnWeights {
    metal::MetalSlice norm_msa_w, norm_msa_b;
    metal::MetalSlice norm_pair_w, norm_pair_b;
    WeightMat to_q_w, to_k_w, to_v_w, to_b_w, to_g_w, to_out_w;
    metal::MetalSlice to_g_b, to_out_b;
};

struct MSAColAttnWeights {
    metal::MetalSlice norm_msa_w, norm_msa_b;
    WeightMat to_v_w, to_g_w, to_out_w;
    metal::MetalSlice to_g_b, to_out_b;
};

struct MSA2PairWeights {
    metal::MetalSlice norm_w, norm_b;
    WeightMat proj_left_w, proj_right_w, proj_out_w;
    metal::MetalSlice proj_left_b, proj_right_b, proj_out_b;
};

struct TriMulWeights {
    metal::MetalSlice norm_w, norm_b;
    WeightMat left_proj_w, right_proj_w, left_gate_w, right_gate_w, gate_w, out_proj_w;
    metal::MetalSlice left_proj_b, right_proj_b, left_gate_b, right_gate_b, gate_b, out_proj_b;
    metal::MetalSlice norm_out_w, norm_out_b;
};

struct BiasedAxialAttnWeights {
    metal::MetalSlice norm_pair_w, norm_pair_b;
    metal::MetalSlice norm_bias_w, norm_bias_b;
    WeightMat to_q_w, to_k_w, to_v_w, to_b_w, to_g_w, to_out_w;
    metal::MetalSlice to_g_b, to_out_b;
};

struct SCPredWeights {
    metal::MetalSlice norm_s0_w, norm_s0_b;
    metal::MetalSlice norm_si_w, norm_si_b;
    WeightMat lin_s0_w, lin_si_w, lin1_w, lin2_w, lin3_w, lin4_w, lin_out_w;
    metal::MetalSlice lin_s0_b, lin_si_b, lin1_b, lin2_b, lin3_b, lin4_b, lin_out_b;
};

FFNWeights bind_ffn_metal(const metal::MetalWeightSlab& s, const std::string& p);
MSARowAttnWeights bind_msa_row_attn_metal(const metal::MetalWeightSlab& s, const std::string& p);
MSAColAttnWeights bind_msa_col_attn_metal(const metal::MetalWeightSlab& s, const std::string& p);
MSA2PairWeights bind_msa2pair_metal(const metal::MetalWeightSlab& s, const std::string& p);
TriMulWeights bind_trimul_metal(const metal::MetalWeightSlab& s, const std::string& p);
BiasedAxialAttnWeights bind_biased_axial_metal(const metal::MetalWeightSlab& s, const std::string& p);
SCPredWeights bind_sc_pred_metal(const metal::MetalWeightSlab& s, const std::string& p);

void run_ffn_add_metal(metal::MetalContext& ctx,
                       const metal::MetalSlice& x_inout,
                       const FFNWeights& w,
                       int rows, int D, int D_ff,
                       metal::PrecisionMode mode,
                       metal::MetalArena& scratch);

void run_msa_row_attn_n1_add_metal(metal::MetalContext& ctx,
                                   const metal::MetalSlice& msa_inout,
                                   const metal::MetalSlice& pair_in,
                                   const MSARowAttnWeights& w,
                                   int L, int d_msa, int d_pair, int H, int D,
                                   metal::PrecisionMode mode,
                                   metal::MetalArena& scratch);

void run_msa_col_attn_n1_add_metal(metal::MetalContext& ctx,
                                   const metal::MetalSlice& msa_inout,
                                   const MSAColAttnWeights& w,
                                   int L, int d_msa, int H, int D, bool use_global,
                                   metal::PrecisionMode mode,
                                   metal::MetalArena& scratch);

void run_msa2pair_n1_add_metal(metal::MetalContext& ctx,
                               const metal::MetalSlice& msa_in,
                               const metal::MetalSlice& pair_inout,
                               const MSA2PairWeights& w,
                               int L, int d_msa, int d_pair, int d_hidden,
                               metal::PrecisionMode mode,
                               metal::MetalArena& scratch);

void run_trimul_add_metal(metal::MetalContext& ctx,
                          const metal::MetalSlice& pair_inout,
                          const TriMulWeights& w,
                          int L, int d_pair, int d_hidden, bool outgoing,
                          metal::PrecisionMode mode,
                          metal::MetalArena& scratch);

void run_biased_axial_attn_add_metal(metal::MetalContext& ctx,
                                     const metal::MetalSlice& pair_inout,
                                     const metal::MetalSlice& bias_in,
                                     const BiasedAxialAttnWeights& w,
                                     int L, int d_pair, int d_bias, int H, int D,
                                     bool is_row,
                                     bool sqrt_l_norm,
                                     bool transpose_out_ni,
                                     metal::PrecisionMode mode,
                                     metal::MetalArena& scratch);

void run_sc_pred_metal(metal::MetalContext& ctx,
                       const metal::MetalSlice& seq_in,
                       const metal::MetalSlice& state_in,
                       const SCPredWeights& w,
                       const metal::MetalSlice& alpha_out,
                       int L, int d_msa, int d_state, int d_hidden,
                       metal::PrecisionMode mode,
                       metal::MetalArena& scratch,
                       bool inplace_relu = false);

}  // namespace rfantibody
}  // namespace vprot
