#include "rf_ops_metal.hpp"

#include <algorithm>
#include <cmath>

namespace vprot {
namespace metal {
extern const char* RF_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace rfantibody {

using namespace vprot::metal;

void register_rf_metal_shaders(MetalContext& ctx, bool exact_math) {
    ctx.register_source("rf_metal", vprot::metal::RF_METAL_MSL, exact_math);
}

void rf_linear(MetalContext& ctx,
               const MetalSlice& x,
               const WeightMat& w,
               const MetalSlice* bias,
               const MetalSlice& y,
               int M, int N, int K,
               PrecisionMode mode,
               MetalArena& scratch,
               int act,
               float beta) {
    // MetalContext::linear supports act=0 (none), 1 (relu), 2 (gelu), NOT sigmoid.
    // For sigmoid (act==2 here), run linear with act=0 and no bias, then rf_add_bias_act_kernel(act=2).
    if (act == 2) {
        ctx.linear(M, N, K, x, w.f32, w.f16_ptr(), nullptr, y, mode, &scratch, 0, beta);
        struct { uint32_t rows, cols, has_bias, act; } p{
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), bias ? 1u : 0u, 2u
        };
        MetalSlice b_bind = bias ? *bias : y;
        ctx.dispatch_1d("rf_add_bias_act_kernel", static_cast<size_t>(M) * N, 256,
                        {{y, 0}, {b_bind, 1}}, &p, sizeof(p), 2);
        return;
    }
    ctx.linear(M, N, K, x, w.f32, w.f16_ptr(), bias, y, mode, &scratch, act, beta);
}

void rf_layernorm(MetalContext& ctx,
                  const MetalSlice& x,
                  const MetalSlice& w,
                  const MetalSlice& b,
                  const MetalSlice& y,
                  int rows, int cols,
                  bool relu_out) {
    if (rows <= 0) return;
    struct { uint32_t rows, cols; float eps; uint32_t relu_out; } p{
        static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), kRfLnEps, relu_out ? 1u : 0u
    };
    uint32_t tg = 64;
    while (tg < static_cast<uint32_t>(cols) && tg < 256u) tg <<= 1u;
    ctx.dispatch_grid("rf_layernorm_f32_kernel", static_cast<uint32_t>(rows), 1, 1, tg, 1, 1,
                      {{x, 0}, {w, 1}, {b, 2}, {y, 3}}, &p, sizeof(p), 4);
}

void rf_softmax_rows(MetalContext& ctx, const MetalSlice& x, int rows, int cols) {
    if (rows <= 0) return;
    struct { uint32_t rows, cols; } p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)};
    uint32_t tg = 128;
    while (tg < static_cast<uint32_t>(cols) && tg < 512u) tg <<= 1u;
    ctx.dispatch_grid("rf_softmax_rows_f32_kernel", static_cast<uint32_t>(rows), 1, 1, tg, 1, 1,
                      {{x, 0}}, &p, sizeof(p), 1);
}

void rf_add_inplace(MetalContext& ctx, const MetalSlice& a, const MetalSlice& b, size_t n) {
    if (n == 0) return;
    uint32_t nu = static_cast<uint32_t>(n);
    ctx.dispatch_1d("rf_add_inplace_kernel", n, 256, {{a, 0}, {b, 1}}, &nu, sizeof(nu), 2);
}

void rf_mul_inplace(MetalContext& ctx, const MetalSlice& a, const MetalSlice& b, size_t n) {
    if (n == 0) return;
    uint32_t nu = static_cast<uint32_t>(n);
    ctx.dispatch_1d("rf_mul_inplace_kernel", n, 256, {{a, 0}, {b, 1}}, &nu, sizeof(nu), 2);
}

void rf_add_gated_inplace(MetalContext& ctx, const MetalSlice& dst,
                          const MetalSlice& gate, const MetalSlice& val, size_t n) {
    if (n == 0) return;
    uint32_t nu = static_cast<uint32_t>(n);
    ctx.dispatch_1d("rf_add_gated_inplace_kernel", n, 256, {{dst, 0}, {gate, 1}, {val, 2}}, &nu, sizeof(nu), 3);
}

void rf_relu_inplace(MetalContext& ctx, const MetalSlice& x, size_t n) {
    if (n == 0) return;
    uint32_t nu = static_cast<uint32_t>(n);
    ctx.dispatch_1d("rf_relu_inplace_kernel", n, 256, {{x, 0}}, &nu, sizeof(nu), 1);
}

void rf_add_arrays(MetalContext& ctx, const MetalSlice& a, const MetalSlice& b,
                   const MetalSlice& out, size_t n) {
    if (n == 0) return;
    uint32_t nu = static_cast<uint32_t>(n);
    ctx.dispatch_1d("rf_add_arrays_kernel", n, 256, {{a, 0}, {b, 1}, {out, 2}}, &nu, sizeof(nu), 3);
}

void rf_get_cb(MetalContext& ctx, const MetalSlice& xyz, const MetalSlice& cb, int L, int stride_atoms) {
    struct { uint32_t L, stride_atoms; } p{static_cast<uint32_t>(L), static_cast<uint32_t>(stride_atoms)};
    ctx.dispatch_1d("rf_get_cb_kernel", L, 256, {{xyz, 0}, {cb, 1}}, &p, sizeof(p), 2);
}

void rf_pairwise_rbf(MetalContext& ctx,
                     const MetalSlice& xyz,
                     const MetalSlice* mask_2d,
                     const MetalSlice* idx,
                     const MetalSlice* pos_emb,
                     const MetalSlice& out,
                     int L, int atom_stride, int atom_offset,
                     int D_count, float D_min, float D_max, float D_sigma) {
    struct {
        uint32_t L, atom_stride, atom_offset, D_count;
        float D_min, D_max, D_sigma;
        uint32_t has_mask, has_pos;
    } p{
        static_cast<uint32_t>(L), static_cast<uint32_t>(atom_stride),
        static_cast<uint32_t>(atom_offset), static_cast<uint32_t>(D_count),
        D_min, D_max, D_sigma,
        mask_2d ? 1u : 0u, (idx && pos_emb) ? 1u : 0u
    };
    MetalSlice m_b = mask_2d ? *mask_2d : xyz;
    MetalSlice i_b = idx ? *idx : xyz;
    MetalSlice p_b = pos_emb ? *pos_emb : xyz;
    ctx.dispatch_1d("rf_pairwise_rbf_kernel", static_cast<size_t>(L) * L, 256,
                    {{xyz, 0}, {m_b, 1}, {i_b, 2}, {p_b, 3}, {out, 4}}, &p, sizeof(p), 5);
}

void rf_pairwise_rbf_seqsep(MetalContext& ctx,
                            const MetalSlice& xyz,
                            const MetalSlice& idx,
                            const MetalSlice& out,
                            int L, int atom_stride, int atom_offset,
                            int D_count, float D_min, float D_max, float D_sigma) {
    struct {
        uint32_t L, atom_stride, atom_offset, D_count;
        float D_min, D_max, D_sigma;
        uint32_t has_mask, has_pos;
    } p{
        static_cast<uint32_t>(L), static_cast<uint32_t>(atom_stride),
        static_cast<uint32_t>(atom_offset), static_cast<uint32_t>(D_count),
        D_min, D_max, D_sigma, 0u, 0u
    };
    ctx.dispatch_1d("rf_pairwise_rbf_seqsep_kernel", static_cast<size_t>(L) * L, 256,
                    {{xyz, 0}, {idx, 1}, {out, 2}}, &p, sizeof(p), 3);
}

void rf_apply_rigid_bb(MetalContext& ctx, const MetalSlice& R, const MetalSlice& T,
                       const MetalSlice& xyz_in, const MetalSlice& xyz_out, int L) {
    uint32_t lu = static_cast<uint32_t>(L);
    ctx.dispatch_1d("rf_apply_rigid_bb_kernel", L, 256,
                    {{R, 0}, {T, 1}, {xyz_in, 2}, {xyz_out, 3}}, &lu, sizeof(lu), 4);
}

void rf_update_rigid_from_se3(MetalContext& ctx, const MetalSlice& shift_l1,
                              const MetalSlice* motif_mask,
                              const MetalSlice& R_inout, const MetalSlice& T_inout,
                              int L, float trans_scale, float rot_scale) {
    struct { uint32_t L; float trans_scale, rot_scale; uint32_t has_motif_mask; } p{
        static_cast<uint32_t>(L), trans_scale, rot_scale, motif_mask ? 1u : 0u
    };
    MetalSlice mm = motif_mask ? *motif_mask : shift_l1;
    ctx.dispatch_1d("rf_update_rigid_from_se3_kernel", L, 256,
                    {{shift_l1, 0}, {mm, 1}, {R_inout, 2}, {T_inout, 3}}, &p, sizeof(p), 4);
}

void rf_outer_product_ll(MetalContext& ctx, const MetalSlice& left, const MetalSlice& right,
                         const MetalSlice& out, int L, int Dh) {
    struct { uint32_t L, C; } p{static_cast<uint32_t>(L), static_cast<uint32_t>(Dh)};
    ctx.dispatch_1d("rf_outer_product_ll_kernel", static_cast<size_t>(L) * L * Dh * Dh, 256,
                    {{left, 0}, {right, 1}, {out, 2}}, &p, sizeof(p), 3);
}

void rf_concat_pair_1d_1d(MetalContext& ctx, const MetalSlice& pair_in, const MetalSlice& feat_1d,
                          const MetalSlice& out, int L, int d_pair, int d_1d) {
    struct { uint32_t L, d_pair, d_1d; } p{
        static_cast<uint32_t>(L), static_cast<uint32_t>(d_pair), static_cast<uint32_t>(d_1d)
    };
    ctx.dispatch_1d("rf_concat_pair_1d_1d_kernel",
                    static_cast<size_t>(L) * L * (d_pair + 2 * d_1d), 256,
                    {{pair_in, 0}, {feat_1d, 1}, {out, 2}}, &p, sizeof(p), 3);
}

void rf_concat_last_dim(MetalContext& ctx, const MetalSlice& a, const MetalSlice& b,
                        const MetalSlice& out, int rows, int da, int db) {
    struct { uint32_t rows, da, db; } p{
        static_cast<uint32_t>(rows), static_cast<uint32_t>(da), static_cast<uint32_t>(db)
    };
    ctx.dispatch_1d("rf_concat_last_dim_kernel", static_cast<size_t>(rows) * (da + db), 256,
                    {{a, 0}, {b, 1}, {out, 2}}, &p, sizeof(p), 3);
}

void rf_init_rigid_from_bb(MetalContext& ctx, const MetalSlice& xyz_prev,
                           const MetalSlice& R_out, const MetalSlice& T_out,
                           const MetalSlice& xyz_centered, int L) {
    uint32_t lu = static_cast<uint32_t>(L);
    ctx.dispatch_1d("rf_init_rigid_from_bb_kernel", L, 256,
                    {{xyz_prev, 0}, {R_out, 1}, {T_out, 2}, {xyz_centered, 3}}, &lu, sizeof(lu), 4);
}

void rf_build_full_graph_edges(MetalContext& ctx,
                               const MetalSlice& xyz, const MetalSlice& pair_e,
                               const MetalSlice& src_out, const MetalSlice& dst_out,
                               const MetalSlice& rel_pos_out, const MetalSlice& edge_feat_out,
                               int L, int atom_stride, int atom_offset, int E_dim) {
    size_t E = static_cast<size_t>(L) * std::max(L - 1, 0);
    if (E == 0) return;
    struct { uint32_t L, atom_stride, atom_offset, E_dim; } p{
        static_cast<uint32_t>(L), static_cast<uint32_t>(atom_stride),
        static_cast<uint32_t>(atom_offset), static_cast<uint32_t>(E_dim)
    };
    ctx.dispatch_1d("rf_build_full_graph_edges_kernel", E, 256,
                    {{xyz, 0}, {pair_e, 1}, {src_out, 2}, {dst_out, 3}, {rel_pos_out, 4}, {edge_feat_out, 5}},
                    &p, sizeof(p), 6);
}

void rf_compute_topk_adj(MetalContext& ctx,
                         const MetalSlice& xyz, const MetalSlice& idx,
                         const MetalSlice& D_work, const MetalSlice& adj,
                         int L, int atom_stride, int atom_offset, int top_k, int kmin) {
    struct { uint32_t L, atom_stride, atom_offset; int32_t top_k, kmin; } p{
        static_cast<uint32_t>(L), static_cast<uint32_t>(atom_stride), static_cast<uint32_t>(atom_offset),
        top_k, kmin
    };
    ctx.dispatch_grid("rf_compute_topk_adj_kernel", static_cast<uint32_t>(L), 1, 1, 256, 1, 1,
                      {{xyz, 0}, {idx, 1}, {D_work, 2}, {adj, 3}}, &p, sizeof(p), 4);
}

void rf_count_adj_rows(MetalContext& ctx, const MetalSlice& adj, const MetalSlice& row_counts, int L) {
    uint32_t lu = static_cast<uint32_t>(L);
    ctx.dispatch_1d("rf_count_adj_rows_kernel", L, 256, {{adj, 0}, {row_counts, 1}}, &lu, sizeof(lu), 2);
}

void rf_fill_topk_edges(MetalContext& ctx,
                        const MetalSlice& adj, const MetalSlice& row_offsets,
                        const MetalSlice& xyz, const MetalSlice& pair_e,
                        const MetalSlice& src_out, const MetalSlice& dst_out,
                        const MetalSlice& rel_pos_out, const MetalSlice& edge_feat_out,
                        int L, int E_dim) {
    struct { uint32_t L, C; } p{static_cast<uint32_t>(L), static_cast<uint32_t>(E_dim)};
    ctx.dispatch_1d("rf_fill_topk_edges_kernel", L, 256,
                    {{adj, 0}, {row_offsets, 1}, {xyz, 2}, {pair_e, 3},
                     {src_out, 4}, {dst_out, 5}, {rel_pos_out, 6}, {edge_feat_out, 7}},
                    &p, sizeof(p), 8);
}

// ============================================================================
// Weight Binding Helpers
// ============================================================================

FFNWeights bind_ffn_metal(const MetalWeightSlab& s, const std::string& p) {
    FFNWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.l1_w = bind_mat(s, p + "linear1.weight");
    w.l1_b = s.f32(p + "linear1.bias");
    w.l2_w = bind_mat(s, p + "linear2.weight");
    w.l2_b = s.f32(p + "linear2.bias");
    return w;
}

MSARowAttnWeights bind_msa_row_attn_metal(const MetalWeightSlab& s, const std::string& p) {
    MSARowAttnWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.to_q_w = bind_mat(s, p + "to_q.weight");
    w.to_k_w = bind_mat(s, p + "to_k.weight");
    w.to_v_w = bind_mat(s, p + "to_v.weight");
    w.to_b_w = bind_mat(s, p + "to_b.weight");
    w.to_g_w = bind_mat(s, p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = bind_mat(s, p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

MSAColAttnWeights bind_msa_col_attn_metal(const MetalWeightSlab& s, const std::string& p) {
    MSAColAttnWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.to_v_w = bind_mat(s, p + "to_v.weight");
    w.to_g_w = bind_mat(s, p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = bind_mat(s, p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

MSA2PairWeights bind_msa2pair_metal(const MetalWeightSlab& s, const std::string& p) {
    MSA2PairWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.proj_left_w = bind_mat(s, p + "proj_left.weight");
    w.proj_left_b = s.f32(p + "proj_left.bias");
    w.proj_right_w = bind_mat(s, p + "proj_right.weight");
    w.proj_right_b = s.f32(p + "proj_right.bias");
    w.proj_out_w = bind_mat(s, p + "proj_out.weight");
    w.proj_out_b = s.f32(p + "proj_out.bias");
    return w;
}

TriMulWeights bind_trimul_metal(const MetalWeightSlab& s, const std::string& p) {
    TriMulWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.left_proj_w = bind_mat(s, p + "left_proj.weight");
    w.left_proj_b = s.f32(p + "left_proj.bias");
    w.right_proj_w = bind_mat(s, p + "right_proj.weight");
    w.right_proj_b = s.f32(p + "right_proj.bias");
    w.left_gate_w = bind_mat(s, p + "left_gate.weight");
    w.left_gate_b = s.f32(p + "left_gate.bias");
    w.right_gate_w = bind_mat(s, p + "right_gate.weight");
    w.right_gate_b = s.f32(p + "right_gate.bias");
    w.gate_w = bind_mat(s, p + "gate.weight");
    w.gate_b = s.f32(p + "gate.bias");
    w.norm_out_w = s.f32(p + "norm_out.weight");
    w.norm_out_b = s.f32(p + "norm_out.bias");
    w.out_proj_w = bind_mat(s, p + "out_proj.weight");
    w.out_proj_b = s.f32(p + "out_proj.bias");
    return w;
}

BiasedAxialAttnWeights bind_biased_axial_metal(const MetalWeightSlab& s, const std::string& p) {
    BiasedAxialAttnWeights w{};
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_bias_w = s.f32(p + "norm_bias.weight");
    w.norm_bias_b = s.f32(p + "norm_bias.bias");
    w.to_q_w = bind_mat(s, p + "to_q.weight");
    w.to_k_w = bind_mat(s, p + "to_k.weight");
    w.to_v_w = bind_mat(s, p + "to_v.weight");
    w.to_b_w = bind_mat(s, p + "to_b.weight");
    w.to_g_w = bind_mat(s, p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = bind_mat(s, p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

SCPredWeights bind_sc_pred_metal(const MetalWeightSlab& s, const std::string& p) {
    SCPredWeights w{};
    w.norm_s0_w = s.f32(p + "norm_s0.weight");
    w.norm_s0_b = s.f32(p + "norm_s0.bias");
    w.norm_si_w = s.f32(p + "norm_si.weight");
    w.norm_si_b = s.f32(p + "norm_si.bias");
    w.lin_s0_w = bind_mat(s, p + "linear_s0.weight");
    w.lin_s0_b = s.f32(p + "linear_s0.bias");
    w.lin_si_w = bind_mat(s, p + "linear_si.weight");
    w.lin_si_b = s.f32(p + "linear_si.bias");
    w.lin1_w = bind_mat(s, p + "linear_1.weight");
    w.lin1_b = s.f32(p + "linear_1.bias");
    w.lin2_w = bind_mat(s, p + "linear_2.weight");
    w.lin2_b = s.f32(p + "linear_2.bias");
    w.lin3_w = bind_mat(s, p + "linear_3.weight");
    w.lin3_b = s.f32(p + "linear_3.bias");
    w.lin4_w = bind_mat(s, p + "linear_4.weight");
    w.lin4_b = s.f32(p + "linear_4.bias");
    w.lin_out_w = bind_mat(s, p + "linear_out.weight");
    w.lin_out_b = s.f32(p + "linear_out.bias");
    return w;
}

// ============================================================================
// High-Level Block Implementations
// ============================================================================

void run_ffn_add_metal(MetalContext& ctx,
                       const MetalSlice& x_inout,
                       const FFNWeights& w,
                       int rows, int D, int D_ff,
                       PrecisionMode mode,
                       MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice sn = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    MetalSlice sff = scratch.alloc<float>(static_cast<size_t>(rows) * D_ff);
    rf_layernorm(ctx, x_inout, w.norm_w, w.norm_b, sn, rows, D);
    rf_linear(ctx, sn, w.l1_w, &w.l1_b, sff, rows, D_ff, D, mode, scratch, /*act=*/1);
    rf_linear(ctx, sff, w.l2_w, &w.l2_b, x_inout, rows, D, D_ff, mode, scratch, /*act=*/0, /*beta=*/1.0f);
}

void run_msa_row_attn_n1_add_metal(MetalContext& ctx,
                                   const MetalSlice& msa_inout,
                                   const MetalSlice& pair_in,
                                   const MSARowAttnWeights& w,
                                   int L, int d_msa, int d_pair, int H, int D,
                                   PrecisionMode mode,
                                   MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    size_t LL = static_cast<size_t>(L) * L;
    int HD = H * D;
    MetalSlice msa_n = scratch.alloc<float>(static_cast<size_t>(L) * d_msa);
    MetalSlice pair_n = scratch.alloc<float>(LL * d_pair);
    MetalSlice Q = scratch.alloc<float>(static_cast<size_t>(L) * HD);
    MetalSlice K = scratch.alloc<float>(static_cast<size_t>(L) * HD);
    MetalSlice V = scratch.alloc<float>(static_cast<size_t>(L) * HD);
    MetalSlice G = scratch.alloc<float>(static_cast<size_t>(L) * HD);
    MetalSlice Qh = scratch.alloc<float>(static_cast<size_t>(H) * L * D);
    MetalSlice Kh = scratch.alloc<float>(static_cast<size_t>(H) * L * D);
    MetalSlice Vh = scratch.alloc<float>(static_cast<size_t>(H) * L * D);
    MetalSlice B_llh = scratch.alloc<float>(LL * H);
    MetalSlice attn = scratch.alloc<float>(static_cast<size_t>(H) * LL);
    MetalSlice out_h = scratch.alloc<float>(static_cast<size_t>(H) * L * D);
    MetalSlice out_l = Q; // reuse

    rf_layernorm(ctx, msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa);
    rf_layernorm(ctx, pair_in, w.norm_pair_w, w.norm_pair_b, pair_n, static_cast<int>(LL), d_pair);

    rf_linear(ctx, msa_n, w.to_q_w, nullptr, Q, L, HD, d_msa, mode, scratch);
    rf_linear(ctx, msa_n, w.to_k_w, nullptr, K, L, HD, d_msa, mode, scratch);
    rf_linear(ctx, msa_n, w.to_v_w, nullptr, V, L, HD, d_msa, mode, scratch);
    rf_linear(ctx, msa_n, w.to_g_w, &w.to_g_b, G, L, HD, d_msa, mode, scratch, /*act=*/2);
    rf_linear(ctx, pair_n, w.to_b_w, nullptr, B_llh, static_cast<int>(LL), H, d_pair, mode, scratch);

    struct { uint32_t A, B, C, D; } p3{
        static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(D), 0u
    };
    size_t lhd = static_cast<size_t>(L) * HD;
    ctx.dispatch_1d("rf_permute_lhd_to_hld_kernel", lhd, 256, {{Q, 0}, {Qh, 1}}, &p3, sizeof(p3), 2);
    ctx.dispatch_1d("rf_permute_lhd_to_hld_kernel", lhd, 256, {{K, 0}, {Kh, 1}}, &p3, sizeof(p3), 2);
    ctx.dispatch_1d("rf_permute_lhd_to_hld_kernel", lhd, 256, {{V, 0}, {Vh, 1}}, &p3, sizeof(p3), 2);

    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    bool use_f16 = (mode == PrecisionMode::Fast);
    if (use_f16) {
        MetalArenaScope sf(scratch);
        MetalSlice Qh16 = scratch.alloc<uint16_t>(lhd);
        MetalSlice Kh16 = scratch.alloc<uint16_t>(lhd);
        ctx.cast_f32_to_f16(Qh, Qh16, lhd);
        ctx.cast_f32_to_f16(Kh, Kh16, lhd);
        ctx.gemm_batched(H, false, true, L, L, D,
                         Qh16, static_cast<size_t>(L) * D,
                         Kh16, static_cast<size_t>(L) * D,
                         attn, LL, scale, 0.0f, true);
    } else {
        ctx.gemm_batched(H, false, true, L, L, D,
                         Qh, static_cast<size_t>(L) * D,
                         Kh, static_cast<size_t>(L) * D,
                         attn, LL, scale, 0.0f, false);
    }

    struct { uint32_t L, C; } pb{static_cast<uint32_t>(L), static_cast<uint32_t>(H)};
    ctx.dispatch_1d("rf_add_bias_to_hll_kernel", static_cast<size_t>(H) * LL, 256,
                    {{attn, 0}, {B_llh, 1}}, &pb, sizeof(pb), 2);
    rf_softmax_rows(ctx, attn, H * L, L);

    if (use_f16) {
        MetalArenaScope sf(scratch);
        MetalSlice attn16 = scratch.alloc<uint16_t>(static_cast<size_t>(H) * LL);
        MetalSlice Vh16 = scratch.alloc<uint16_t>(lhd);
        ctx.cast_f32_to_f16(attn, attn16, static_cast<size_t>(H) * LL);
        ctx.cast_f32_to_f16(Vh, Vh16, lhd);
        ctx.gemm_batched(H, false, false, L, D, L,
                         attn16, LL,
                         Vh16, static_cast<size_t>(L) * D,
                         out_h, static_cast<size_t>(L) * D, 1.0f, 0.0f, true);
    } else {
        ctx.gemm_batched(H, false, false, L, D, L,
                         attn, LL,
                         Vh, static_cast<size_t>(L) * D,
                         out_h, static_cast<size_t>(L) * D, 1.0f, 0.0f, false);
    }

    ctx.dispatch_1d("rf_permute_hld_to_lhd_gated_kernel", lhd, 256,
                    {{out_h, 0}, {G, 1}, {out_l, 2}}, &p3, sizeof(p3), 3);
    rf_linear(ctx, out_l, w.to_out_w, &w.to_out_b, msa_inout, L, d_msa, HD, mode, scratch, 0, 1.0f);
}

void run_msa_col_attn_n1_add_metal(MetalContext& ctx,
                                   const MetalSlice& msa_inout,
                                   const MSAColAttnWeights& w,
                                   int L, int d_msa, int H, int D, bool use_global,
                                   PrecisionMode mode,
                                   MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    int HD = H * D;
    MetalSlice msa_n = scratch.alloc<float>(static_cast<size_t>(L) * d_msa);
    MetalSlice G = scratch.alloc<float>(static_cast<size_t>(L) * HD);
    MetalSlice out_l = scratch.alloc<float>(static_cast<size_t>(L) * HD);

    rf_layernorm(ctx, msa_inout, w.norm_msa_w, w.norm_msa_b, msa_n, L, d_msa);
    rf_linear(ctx, msa_n, w.to_g_w, &w.to_g_b, G, L, HD, d_msa, mode, scratch, /*act=*/2);

    if (use_global) {
        MetalSlice V = scratch.alloc<float>(static_cast<size_t>(L) * D);
        rf_linear(ctx, msa_n, w.to_v_w, nullptr, V, L, D, d_msa, mode, scratch);
        struct { uint32_t A, B, C, D; } p3{
            static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(D), 0u
        };
        ctx.dispatch_1d("rf_broadcast_v_gated_kernel", static_cast<size_t>(L) * HD, 256,
                        {{V, 0}, {G, 1}, {out_l, 2}}, &p3, sizeof(p3), 3);
    } else {
        rf_linear(ctx, msa_n, w.to_v_w, nullptr, out_l, L, HD, d_msa, mode, scratch);
        rf_mul_inplace(ctx, out_l, G, static_cast<size_t>(L) * HD);
    }
    rf_linear(ctx, out_l, w.to_out_w, &w.to_out_b, msa_inout, L, d_msa, HD, mode, scratch, 0, 1.0f);
}

void run_msa2pair_n1_add_metal(MetalContext& ctx,
                               const MetalSlice& msa_in,
                               const MetalSlice& pair_inout,
                               const MSA2PairWeights& w,
                               int L, int d_msa, int d_pair, int d_hidden,
                               PrecisionMode mode,
                               MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    size_t LL = static_cast<size_t>(L) * L;
    int Dh2 = d_hidden * d_hidden;
    MetalSlice msa_n = scratch.alloc<float>(static_cast<size_t>(L) * d_msa);
    MetalSlice left = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
    MetalSlice right = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
    MetalSlice outer = scratch.alloc<float>(LL * Dh2);

    rf_layernorm(ctx, msa_in, w.norm_w, w.norm_b, msa_n, L, d_msa);
    rf_linear(ctx, msa_n, w.proj_left_w, &w.proj_left_b, left, L, d_hidden, d_msa, mode, scratch);
    rf_linear(ctx, msa_n, w.proj_right_w, &w.proj_right_b, right, L, d_hidden, d_msa, mode, scratch);
    rf_outer_product_ll(ctx, left, right, outer, L, d_hidden);
    rf_linear(ctx, outer, w.proj_out_w, &w.proj_out_b, pair_inout,
              static_cast<int>(LL), d_pair, Dh2, mode, scratch, 0, 1.0f);
}

void run_trimul_add_metal(MetalContext& ctx,
                          const MetalSlice& pair_inout,
                          const TriMulWeights& w,
                          int L, int d_pair, int d_hidden, bool outgoing,
                          PrecisionMode mode,
                          MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    int LL = L * L;
    MetalSlice pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    MetalSlice out_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
    rf_layernorm(ctx, pair_inout, w.norm_w, w.norm_b, pair_n, LL, d_pair);

    struct { uint32_t L, C; } pd{static_cast<uint32_t>(L), static_cast<uint32_t>(d_hidden)};
    {
        MetalArenaScope sg(scratch);
        MetalSlice left_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        MetalSlice right_d = scratch.alloc<float>(static_cast<size_t>(d_hidden) * LL);
        {
            MetalArenaScope sp(scratch);
            MetalSlice buf = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
            MetalSlice tmp_g = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);

            rf_linear(ctx, pair_n, w.left_proj_w, &w.left_proj_b, buf, LL, d_hidden, d_pair, mode, scratch);
            rf_linear(ctx, pair_n, w.left_gate_w, &w.left_gate_b, tmp_g, LL, d_hidden, d_pair, mode, scratch, 2);
            rf_mul_inplace(ctx, buf, tmp_g, static_cast<size_t>(LL) * d_hidden);
            ctx.dispatch_1d("rf_permute_lld_to_dll_kernel", static_cast<size_t>(LL) * d_hidden, 256,
                            {{buf, 0}, {left_d, 1}}, &pd, sizeof(pd), 2);

            rf_linear(ctx, pair_n, w.right_proj_w, &w.right_proj_b, buf, LL, d_hidden, d_pair, mode, scratch);
            rf_linear(ctx, pair_n, w.right_gate_w, &w.right_gate_b, tmp_g, LL, d_hidden, d_pair, mode, scratch, 2);
            rf_mul_inplace(ctx, buf, tmp_g, static_cast<size_t>(LL) * d_hidden);
            ctx.dispatch_1d("rf_permute_lld_to_dll_kernel", static_cast<size_t>(LL) * d_hidden, 256,
                            {{buf, 0}, {right_d, 1}}, &pd, sizeof(pd), 2);
        }

        float alpha = 1.0f / static_cast<float>(L);
        bool use_f16 = (mode == PrecisionMode::Fast);
        if (use_f16) {
            MetalArenaScope sf(scratch);
            size_t tot = static_cast<size_t>(d_hidden) * LL;
            MetalSlice l16 = scratch.alloc<uint16_t>(tot);
            MetalSlice r16 = scratch.alloc<uint16_t>(tot);
            ctx.cast_f32_to_f16(left_d, l16, tot);
            ctx.cast_f32_to_f16(right_d, r16, tot);
            if (outgoing) {
                // out[d, i, j] = (1/L) * sum_k left[d, i, k] * right[d, j, k]
                ctx.gemm_batched(d_hidden, false, true, L, L, L,
                                 l16, LL, r16, LL, out_d, LL, alpha, 0.0f, true);
            } else {
                // out[d, i, j] = (1/L) * sum_k left[d, k, i] * right[d, k, j]
                ctx.gemm_batched(d_hidden, true, false, L, L, L,
                                 l16, LL, r16, LL, out_d, LL, alpha, 0.0f, true);
            }
        } else {
            if (outgoing) {
                ctx.gemm_batched(d_hidden, false, true, L, L, L,
                                 left_d, LL, right_d, LL, out_d, LL, alpha, 0.0f, false);
            } else {
                ctx.gemm_batched(d_hidden, true, false, L, L, L,
                                 left_d, LL, right_d, LL, out_d, LL, alpha, 0.0f, false);
            }
        }
    }

    MetalSlice out_lld = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    MetalSlice out_ln = scratch.alloc<float>(static_cast<size_t>(LL) * d_hidden);
    MetalSlice out_proj = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
    MetalSlice gate = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);

    ctx.dispatch_1d("rf_permute_dll_to_lld_kernel", static_cast<size_t>(LL) * d_hidden, 256,
                    {{out_d, 0}, {out_lld, 1}}, &pd, sizeof(pd), 2);
    rf_layernorm(ctx, out_lld, w.norm_out_w, w.norm_out_b, out_ln, LL, d_hidden);
    rf_linear(ctx, out_ln, w.out_proj_w, &w.out_proj_b, out_proj, LL, d_pair, d_hidden, mode, scratch);
    rf_linear(ctx, pair_n, w.gate_w, &w.gate_b, gate, LL, d_pair, d_pair, mode, scratch, 2);
    rf_add_gated_inplace(ctx, pair_inout, gate, out_proj, static_cast<size_t>(LL) * d_pair);
}

void run_biased_axial_attn_add_metal(MetalContext& ctx,
                                     const MetalSlice& pair_inout,
                                     const MetalSlice& bias_in,
                                     const BiasedAxialAttnWeights& w,
                                     int L, int d_pair, int d_bias, int H, int D,
                                     bool is_row,
                                     bool sqrt_l_norm,
                                     bool transpose_out_ni,
                                     PrecisionMode mode,
                                     MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    int LL = L * L;
    int HD = H * D;
    size_t total_qkv = static_cast<size_t>(LL) * HD;
    bool use_f16 = (mode == PrecisionMode::Fast);

    MetalSlice G = scratch.alloc<float>(total_qkv);
    MetalSlice V_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    MetalSlice attn = scratch.alloc<float>(static_cast<size_t>(H) * LL);

    struct { uint32_t A, B, C, D; } p4{
        static_cast<uint32_t>(L), static_cast<uint32_t>(L),
        static_cast<uint32_t>(H), static_cast<uint32_t>(D)
    };

    {
        MetalArenaScope s_qkb(scratch);
        MetalSlice B_llh = scratch.alloc<float>(static_cast<size_t>(LL) * H);
        {
            MetalArenaScope s_b(scratch);
            MetalSlice bias_src = bias_in;
            if (is_row) {
                MetalSlice bias_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
                struct { uint32_t L, C; } pt{static_cast<uint32_t>(L), static_cast<uint32_t>(d_bias)};
                ctx.dispatch_1d("rf_transpose_pair_ij_kernel", static_cast<size_t>(LL) * d_bias, 256,
                                {{bias_in, 0}, {bias_t, 1}}, &pt, sizeof(pt), 2);
                bias_src = bias_t;
            }
            MetalSlice bias_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_bias);
            rf_layernorm(ctx, bias_src, w.norm_bias_w, w.norm_bias_b, bias_n, LL, d_bias);
            rf_linear(ctx, bias_n, w.to_b_w, nullptr, B_llh, LL, H, d_bias, mode, scratch);
        }

        MetalSlice Q_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        MetalSlice K_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
        {
            MetalArenaScope s_proj(scratch);
            MetalSlice pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
            {
                MetalArenaScope s_pt(scratch);
                MetalSlice pair_src = pair_inout;
                if (is_row) {
                    MetalSlice pair_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
                    struct { uint32_t L, C; } pt{static_cast<uint32_t>(L), static_cast<uint32_t>(d_pair)};
                    ctx.dispatch_1d("rf_transpose_pair_ij_kernel", static_cast<size_t>(LL) * d_pair, 256,
                                    {{pair_inout, 0}, {pair_t, 1}}, &pt, sizeof(pt), 2);
                    pair_src = pair_t;
                }
                rf_layernorm(ctx, pair_src, w.norm_pair_w, w.norm_pair_b, pair_n, LL, d_pair);
            }
            rf_linear(ctx, pair_n, w.to_g_w, &w.to_g_b, G, LL, HD, d_pair, mode, scratch, 2);

            MetalSlice tmp_qkv = scratch.alloc<float>(total_qkv);
            rf_linear(ctx, pair_n, w.to_q_w, nullptr, tmp_qkv, LL, HD, d_pair, mode, scratch);
            ctx.dispatch_1d("rf_permute_nlhd_to_hlnd_kernel", total_qkv, 256,
                            {{tmp_qkv, 0}, {Q_hlnd, 1}}, &p4, sizeof(p4), 2);

            rf_linear(ctx, pair_n, w.to_k_w, nullptr, tmp_qkv, LL, HD, d_pair, mode, scratch);
            ctx.dispatch_1d("rf_permute_nlhd_to_hlnd_kernel", total_qkv, 256,
                            {{tmp_qkv, 0}, {K_hlnd, 1}}, &p4, sizeof(p4), 2);

            rf_linear(ctx, pair_n, w.to_v_w, nullptr, tmp_qkv, LL, HD, d_pair, mode, scratch);
            ctx.dispatch_1d("rf_permute_nlhd_to_hlnd_kernel", total_qkv, 256,
                            {{tmp_qkv, 0}, {V_hlnd, 1}}, &p4, sizeof(p4), 2);
        }

        // Tied attention: attn[h, i, j] = scale * sum_{n,d} Q_hlnd[h, i, n*D+d] * K_hlnd[h, j, n*D+d]
        int LD = L * D;
        float denom_l = sqrt_l_norm ? std::sqrt(static_cast<float>(L)) : static_cast<float>(L);
        float scale = 1.0f / (denom_l * std::sqrt(static_cast<float>(D)));
        if (use_f16) {
            MetalArenaScope sf(scratch);
            MetalSlice Q16 = scratch.alloc<uint16_t>(total_qkv);
            MetalSlice K16 = scratch.alloc<uint16_t>(total_qkv);
            ctx.cast_f32_to_f16(Q_hlnd, Q16, total_qkv);
            ctx.cast_f32_to_f16(K_hlnd, K16, total_qkv);
            ctx.gemm_batched(H, false, true, L, L, LD,
                             Q16, static_cast<size_t>(L) * LD,
                             K16, static_cast<size_t>(L) * LD,
                             attn, LL, scale, 0.0f, true);
        } else {
            ctx.gemm_batched(H, false, true, L, L, LD,
                             Q_hlnd, static_cast<size_t>(L) * LD,
                             K_hlnd, static_cast<size_t>(L) * LD,
                             attn, LL, scale, 0.0f, false);
        }
        struct { uint32_t L, C; } pb{static_cast<uint32_t>(L), static_cast<uint32_t>(H)};
        ctx.dispatch_1d("rf_add_bias_to_hll_kernel", static_cast<size_t>(H) * LL, 256,
                        {{attn, 0}, {B_llh, 1}}, &pb, sizeof(pb), 2);
        rf_softmax_rows(ctx, attn, H * L, L);
    }

    // Single H-batched GEMM: out_hlnd[h, i, n*D+d] = sum_j attn[h, i, j] * V_hlnd[h, j, n*D+d]
    MetalSlice out_hlnd = scratch.alloc<float>(static_cast<size_t>(H) * LL * D);
    MetalSlice out_nlhd = scratch.alloc<float>(total_qkv);
    int LD = L * D;
    if (use_f16) {
        MetalArenaScope sf(scratch);
        MetalSlice attn16 = scratch.alloc<uint16_t>(static_cast<size_t>(H) * LL);
        MetalSlice V16 = scratch.alloc<uint16_t>(total_qkv);
        ctx.cast_f32_to_f16(attn, attn16, static_cast<size_t>(H) * LL);
        ctx.cast_f32_to_f16(V_hlnd, V16, total_qkv);
        ctx.gemm_batched(H, false, false, L, LD, L,
                         attn16, LL,
                         V16, static_cast<size_t>(L) * LD,
                         out_hlnd, static_cast<size_t>(L) * LD, 1.0f, 0.0f, true);
    } else {
        ctx.gemm_batched(H, false, false, L, LD, L,
                         attn, LL,
                         V_hlnd, static_cast<size_t>(L) * LD,
                         out_hlnd, static_cast<size_t>(L) * LD, 1.0f, 0.0f, false);
    }

    if (transpose_out_ni) {
        ctx.dispatch_1d("rf_permute_hlnd_to_lnhd_gated_kernel", total_qkv, 256,
                        {{out_hlnd, 0}, {G, 1}, {out_nlhd, 2}}, &p4, sizeof(p4), 3);
    } else {
        ctx.dispatch_1d("rf_permute_hlnd_to_nlhd_gated_kernel", total_qkv, 256,
                        {{out_hlnd, 0}, {G, 1}, {out_nlhd, 2}}, &p4, sizeof(p4), 3);
    }

    if (is_row) {
        MetalSlice out_p = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
        MetalSlice out_t = scratch.alloc<float>(static_cast<size_t>(LL) * d_pair);
        rf_linear(ctx, out_nlhd, w.to_out_w, &w.to_out_b, out_p, LL, d_pair, HD, mode, scratch);
        struct { uint32_t L, C; } pt{static_cast<uint32_t>(L), static_cast<uint32_t>(d_pair)};
        ctx.dispatch_1d("rf_transpose_pair_ij_kernel", static_cast<size_t>(LL) * d_pair, 256,
                        {{out_p, 0}, {out_t, 1}}, &pt, sizeof(pt), 2);
        rf_add_inplace(ctx, pair_inout, out_t, static_cast<size_t>(LL) * d_pair);
    } else {
        rf_linear(ctx, out_nlhd, w.to_out_w, &w.to_out_b, pair_inout, LL, d_pair, HD, mode, scratch, 0, 1.0f);
    }
}

void run_sc_pred_metal(MetalContext& ctx,
                       const MetalSlice& seq_in,
                       const MetalSlice& state_in,
                       const SCPredWeights& w,
                       const MetalSlice& alpha_out,
                       int L, int d_msa, int d_state, int d_hidden,
                       PrecisionMode mode,
                       MetalArena& scratch,
                       bool inplace_relu) {
    MetalArenaScope sc(scratch);
    MetalSlice seq_n = scratch.alloc<float>(static_cast<size_t>(L) * d_msa);
    MetalSlice st_n = scratch.alloc<float>(static_cast<size_t>(L) * d_state);
    MetalSlice si = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
    MetalSlice tmp = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);
    MetalSlice act = scratch.alloc<float>(static_cast<size_t>(L) * d_hidden);

    rf_layernorm(ctx, seq_in, w.norm_s0_w, w.norm_s0_b, seq_n, L, d_msa);
    rf_layernorm(ctx, state_in, w.norm_si_w, w.norm_si_b, st_n, L, d_state);
    rf_linear(ctx, seq_n, w.lin_s0_w, &w.lin_s0_b, si, L, d_hidden, d_msa, mode, scratch);
    rf_linear(ctx, st_n, w.lin_si_w, &w.lin_si_b, tmp, L, d_hidden, d_state, mode, scratch);
    size_t n = static_cast<size_t>(L) * d_hidden;
    rf_add_inplace(ctx, si, tmp, n);

    // Block 1
    if (inplace_relu) {
        rf_relu_inplace(ctx, si, n);
        rf_linear(ctx, si, w.lin1_w, &w.lin1_b, tmp, L, d_hidden, d_hidden, mode, scratch, 1);
    } else {
        ctx.copy(act, si, n * sizeof(float));
        rf_relu_inplace(ctx, act, n);
        rf_linear(ctx, act, w.lin1_w, &w.lin1_b, tmp, L, d_hidden, d_hidden, mode, scratch, 1);
    }
    rf_linear(ctx, tmp, w.lin2_w, &w.lin2_b, si, L, d_hidden, d_hidden, mode, scratch, 0, 1.0f);

    // Block 2
    if (inplace_relu) {
        rf_relu_inplace(ctx, si, n);
        rf_linear(ctx, si, w.lin3_w, &w.lin3_b, tmp, L, d_hidden, d_hidden, mode, scratch, 1);
    } else {
        ctx.copy(act, si, n * sizeof(float));
        rf_relu_inplace(ctx, act, n);
        rf_linear(ctx, act, w.lin3_w, &w.lin3_b, tmp, L, d_hidden, d_hidden, mode, scratch, 1);
    }
    rf_linear(ctx, tmp, w.lin4_w, &w.lin4_b, si, L, d_hidden, d_hidden, mode, scratch, 0, 1.0f);

    // Output
    rf_relu_inplace(ctx, si, n);
    rf_linear(ctx, si, w.lin_out_w, &w.lin_out_b, alpha_out, L, 20, d_hidden, mode, scratch);
}

}  // namespace rfantibody
}  // namespace vprot
