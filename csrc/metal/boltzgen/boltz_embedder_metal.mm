#include "boltz_embedder_metal.hpp"

#include <algorithm>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* BOLTZ_EMBEDDER_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace boltzgen {

using namespace vprot::metal;

namespace {

constexpr float kBoltzLnEps = 1e-5f;

struct LayerNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
    int32_t has_mask;
};

struct ElemParams {
    uint64_t total;
    uint64_t cond_stride;
};

struct SwiGluParams {
    uint64_t M;
    uint32_t H;
};

struct AtomPairInitParams {
    int32_t K_win;
    int32_t M;
    int32_t atom_z;
};

struct GatherAtomKeysParams {
    int32_t B_samp;
    int32_t K_win;
    int32_t M;
    int32_t D;
};

struct AttnPairBiasParams {
    int32_t B;
    int32_t Q_len;
    int32_t K_len;
    int32_t H;
    int32_t hd;
    int32_t bias_stride_h;
    int32_t bias_head_off;
    int32_t has_bias;
    int32_t has_mask;
    float inf_val;
    int32_t bias_batch_mod;
};

struct PoolDetParams {
    int32_t M;
    int32_t N;
    int32_t D;
};

struct TokenCondParams {
    int32_t N;
    int32_t D;
    uint32_t flags;
};

void launch_layernorm_metal(MetalContext& ctx,
                            const MetalSlice& X,
                            const MetalSlice& W,
                            const MetalSlice& B,
                            const MetalSlice& Y,
                            int rows, int C,
                            float eps = kBoltzLnEps) {
    if (rows <= 0) return;
    uint32_t threads = (C <= 64) ? 64 : ((C <= 128) ? 128 : 256);
    LayerNormParams p{
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(C),
        eps,
        W.valid() ? 1 : 0,
        B.valid() ? 1 : 0,
        0,
    };
    ctx.dispatch_grid("layernorm_f32_kernel",
                      static_cast<uint32_t>(rows), 1, 1,
                      threads, 1, 1,
                      {{X, 0}, {W, 1}, {B, 2}, {Y, 3}},
                      &p, sizeof(p), 4,
                      threads * sizeof(float));
}

void launch_gather_atom_keys_metal(MetalContext& ctx,
                                   const MetalSlice& src,
                                   const MetalSlice& dst,
                                   int K_win, int M, int D,
                                   int B_samp = 1) {
    size_t total = static_cast<size_t>(B_samp) * K_win * 128 * D;
    if (total == 0) return;
    GatherAtomKeysParams p{B_samp, K_win, M, D};
    ctx.dispatch_1d("boltz_gather_atom_keys_kernel", total, 256,
                    {{src, 0}, {dst, 1}}, &p, sizeof(p), 2);
}

void launch_attn_pair_bias_metal(MetalContext& ctx,
                                 const MetalSlice& Q,
                                 const MetalSlice& K,
                                 const MetalSlice& V,
                                 const MetalSlice& bias,
                                 const MetalSlice& mask,
                                 const MetalSlice& O,
                                 int B, int Q_len, int K_len, int H, int hd,
                                 int bias_stride_h, int bias_head_off,
                                 float inf_val = 1e6f, int bias_batch_mod = 0) {
    uint32_t threads = (hd <= 32) ? 32 : 64;
    size_t smem = static_cast<size_t>(2 * hd + threads) * sizeof(float);
    AttnPairBiasParams p{
        B, Q_len, K_len, H, hd,
        bias_stride_h, bias_head_off,
        bias.valid() ? 1 : 0,
        mask.valid() ? 1 : 0,
        inf_val, bias_batch_mod,
    };
    ctx.dispatch_grid("boltz_attn_pair_bias_f32_kernel",
                      static_cast<uint32_t>(B * Q_len), static_cast<uint32_t>(H), 1,
                      threads, 1, 1,
                      {{Q, 0}, {K, 1}, {V, 2}, {bias, 3}, {mask, 4}, {O, 5}},
                      &p, sizeof(p), 6, smem);
}

void run_adaln_metal(MetalContext& ctx,
                     const MetalSlice& a, const MetalSlice& s,
                     const AdaLNWeightsMetal& w,
                     const MetalSlice& out,
                     int rows, int D, int D_cond,
                     PrecisionMode mode,
                     MetalArena& scratch,
                     MetalArena* f16_scratch,
                     int cond_rows = 0) {
    MetalArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    auto a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    auto s_norm = scratch.alloc<float>(static_cast<size_t>(s_rows) * D_cond);
    auto s_scale = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
    auto s_bias = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);

    launch_layernorm_metal(ctx, a, MetalSlice{}, MetalSlice{}, a_norm, rows, D);
    launch_layernorm_metal(ctx, s, w.s_norm_w, MetalSlice{}, s_norm, s_rows, D_cond);
    ctx.linear(s_rows, D, D_cond, s_norm, w.s_scale_w, &w.s_scale_w16, &w.s_scale_b, s_scale, mode, f16_scratch);
    ctx.linear(s_rows, D, D_cond, s_norm, w.s_bias_w, &w.s_bias_w16, nullptr, s_bias, mode, f16_scratch);

    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    ElemParams ep{total, cstride};
    ctx.dispatch_1d("adaln_combine_kernel", total, 256,
                    {{a_norm, 0}, {s_scale, 1}, {s_bias, 2}, {out, 3}}, &ep, sizeof(ep), 4);
}

void run_adaln_precomp_metal(MetalContext& ctx,
                             const MetalSlice& a,
                             const MetalSlice& s_scale,
                             const MetalSlice& s_bias,
                             const MetalSlice& out,
                             int rows, int D,
                             MetalArena& scratch,
                             int cond_rows = 0) {
    MetalArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    auto a_norm = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    launch_layernorm_metal(ctx, a, MetalSlice{}, MetalSlice{}, a_norm, rows, D);
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    ElemParams ep{total, cstride};
    ctx.dispatch_1d("adaln_combine_kernel", total, 256,
                    {{a_norm, 0}, {s_scale, 1}, {s_bias, 2}, {out, 3}}, &ep, sizeof(ep), 4);
}

void run_conditioned_transition_resadd_metal(
    MetalContext& ctx,
    const MetalSlice& a, const MetalSlice& s,
    const ConditionedTransitionWeightsMetal& w,
    int rows, int D, int D_cond, int expansion_factor,
    PrecisionMode mode,
    MetalArena& scratch,
    MetalArena* f16_scratch,
    int cond_rows = 0,
    const PrecomputedLayerCondMetal* precomp = nullptr) {
    MetalArenaScope scope(scratch);
    int s_rows = (cond_rows > 0) ? cond_rows : rows;
    int H_inner = D * expansion_factor;
    auto a_mod = scratch.alloc<float>(static_cast<size_t>(rows) * D);
    if (precomp) {
        run_adaln_precomp_metal(ctx, a, precomp->trans_scale, precomp->trans_bias, a_mod, rows, D, scratch, s_rows);
    } else {
        run_adaln_metal(ctx, a, s, w.adaln, a_mod, rows, D, D_cond, mode, scratch, f16_scratch, s_rows);
    }

    auto sw_lin = scratch.alloc<float>(static_cast<size_t>(rows) * (2 * H_inner));
    auto ab_lin = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    auto b_mid = scratch.alloc<float>(static_cast<size_t>(rows) * H_inner);
    auto b_out = scratch.alloc<float>(static_cast<size_t>(rows) * D);

    ctx.linear(rows, 2 * H_inner, D, a_mod, w.swish_gate_w, &w.swish_gate_w16, nullptr, sw_lin, mode, f16_scratch);
    ctx.linear(rows, H_inner, D, a_mod, w.a_to_b_w, &w.a_to_b_w16, nullptr, ab_lin, mode, f16_scratch);

    size_t total_h = static_cast<size_t>(rows) * static_cast<size_t>(H_inner);
    SwiGluParams sgp{static_cast<uint64_t>(rows), static_cast<uint32_t>(H_inner)};
    ctx.dispatch_1d("swiglu_mul_kernel", total_h, 256,
                    {{sw_lin, 0}, {ab_lin, 1}, {b_mid, 2}}, &sgp, sizeof(sgp), 3);

    ctx.linear(rows, D, H_inner, b_mid, w.b_to_a_w, &w.b_to_a_w16, nullptr, b_out, mode, f16_scratch);
    MetalSlice gate_slice;
    if (precomp) {
        gate_slice = precomp->trans_gate;
    } else {
        gate_slice = scratch.alloc<float>(static_cast<size_t>(s_rows) * D);
        ctx.linear(s_rows, D, D_cond, s, w.out_proj_w, &w.out_proj_w16, &w.out_proj_b, gate_slice, mode, f16_scratch);
    }

    size_t total_d = static_cast<size_t>(rows) * static_cast<size_t>(D);
    size_t cstride = (s_rows < rows) ? (static_cast<size_t>(s_rows) * static_cast<size_t>(D)) : 0;
    ElemParams ep{total_d, cstride};
    ctx.dispatch_1d("sigmoid_gate_resadd_kernel", total_d, 256,
                    {{a, 0}, {gate_slice, 1}, {b_out, 2}}, &ep, sizeof(ep), 3);
}

}  // namespace

void register_boltz_embedder_shaders(MetalContext& ctx, bool exact_math) {
    ctx.register_source("boltz_embedder_metal", BOLTZ_EMBEDDER_METAL_MSL, exact_math);
}

void launch_layernorm_boltz_metal(MetalContext& ctx,
                                  const MetalSlice& x,
                                  const MetalSlice& gamma,
                                  const MetalSlice& beta,
                                  const MetalSlice& y,
                                  int rows, int D) {
    launch_layernorm_metal(ctx, x, gamma, beta, y, rows, D, kBoltzLnEps);
}

void launch_gather_atom_keys_boltz_metal(MetalContext& ctx,
                                         const MetalSlice& src,
                                         const MetalSlice& dst,
                                         int K_win, int M, int D, int B_samp) {
    launch_gather_atom_keys_metal(ctx, src, dst, K_win, M, D, B_samp);
}

void launch_attn_pair_bias_boltz_metal(MetalContext& ctx,
                                       const MetalSlice& Q,
                                       const MetalSlice& K,
                                       const MetalSlice& V,
                                       const MetalSlice& bias,
                                       const MetalSlice& mask,
                                       const MetalSlice& O,
                                       int B, int Q_len, int K_len, int H, int hd,
                                       int bias_stride_h, int bias_head_off,
                                       float inf_val, int bias_batch_mod) {
    launch_attn_pair_bias_metal(ctx, Q, K, V, bias, mask, O, B, Q_len, K_len, H, hd,
                                bias_stride_h, bias_head_off, inf_val, bias_batch_mod);
}

DiffTransformerLayerWeightsMetal bind_diff_transformer_layer_metal(
    const MetalWeightSlab& slab, const std::string& pfx, bool use_f16) {
    auto f16 = [&](const std::string& n) -> MetalSlice {
        return use_f16 ? slab.f16(n) : MetalSlice{};
    };
    DiffTransformerLayerWeightsMetal w;
    w.adaln.s_norm_w = slab.f32(pfx + "adaln.s_norm.weight");
    w.adaln.s_scale_w = slab.f32(pfx + "adaln.s_scale.weight");
    w.adaln.s_scale_w16 = f16(pfx + "adaln.s_scale.weight");
    w.adaln.s_scale_b = slab.f32(pfx + "adaln.s_scale.bias");
    w.adaln.s_bias_w = slab.f32(pfx + "adaln.s_bias.weight");
    w.adaln.s_bias_w16 = f16(pfx + "adaln.s_bias.weight");

    w.proj_q_w = slab.f32(pfx + "pair_bias_attn.proj_q.weight");
    w.proj_q_w16 = f16(pfx + "pair_bias_attn.proj_q.weight");
    w.proj_q_b = slab.f32(pfx + "pair_bias_attn.proj_q.bias");
    w.proj_k_w = slab.f32(pfx + "pair_bias_attn.proj_k.weight");
    w.proj_k_w16 = f16(pfx + "pair_bias_attn.proj_k.weight");
    w.proj_v_w = slab.f32(pfx + "pair_bias_attn.proj_v.weight");
    w.proj_v_w16 = f16(pfx + "pair_bias_attn.proj_v.weight");
    w.proj_g_w = slab.f32(pfx + "pair_bias_attn.proj_g.weight");
    w.proj_g_w16 = f16(pfx + "pair_bias_attn.proj_g.weight");
    w.proj_o_w = slab.f32(pfx + "pair_bias_attn.proj_o.weight");
    w.proj_o_w16 = f16(pfx + "pair_bias_attn.proj_o.weight");
    w.out_proj_w = slab.f32(pfx + "output_projection_linear.weight");
    w.out_proj_w16 = f16(pfx + "output_projection_linear.weight");
    w.out_proj_b = slab.f32(pfx + "output_projection_linear.bias");

    w.transition.adaln.s_norm_w = slab.f32(pfx + "transition.adaln.s_norm.weight");
    w.transition.adaln.s_scale_w = slab.f32(pfx + "transition.adaln.s_scale.weight");
    w.transition.adaln.s_scale_w16 = f16(pfx + "transition.adaln.s_scale.weight");
    w.transition.adaln.s_scale_b = slab.f32(pfx + "transition.adaln.s_scale.bias");
    w.transition.adaln.s_bias_w = slab.f32(pfx + "transition.adaln.s_bias.weight");
    w.transition.adaln.s_bias_w16 = f16(pfx + "transition.adaln.s_bias.weight");
    w.transition.swish_gate_w = slab.f32(pfx + "transition.swish_gate.0.weight");
    w.transition.swish_gate_w16 = f16(pfx + "transition.swish_gate.0.weight");
    w.transition.a_to_b_w = slab.f32(pfx + "transition.a_to_b.weight");
    w.transition.a_to_b_w16 = f16(pfx + "transition.a_to_b.weight");
    w.transition.b_to_a_w = slab.f32(pfx + "transition.b_to_a.weight");
    w.transition.b_to_a_w16 = f16(pfx + "transition.b_to_a.weight");
    w.transition.out_proj_w = slab.f32(pfx + "transition.output_projection.0.weight");
    w.transition.out_proj_w16 = f16(pfx + "transition.output_projection.0.weight");
    w.transition.out_proj_b = slab.f32(pfx + "transition.output_projection.0.bias");
    return w;
}

InputEmbedderWeightsMetal bind_input_embedder_metal(
    const MetalWeightSlab& slab, const InputEmbedderConfig& cfg,
    bool use_f16, const std::string& pfx) {
    auto f16 = [&](const std::string& n) -> MetalSlice {
        return use_f16 ? slab.f16(n) : MetalSlice{};
    };
    InputEmbedderWeightsMetal w;
    w.embed_atom_w = slab.f32(pfx + "atom_encoder.embed_atom_features.weight");
    w.embed_atom_w16 = f16(pfx + "atom_encoder.embed_atom_features.weight");
    w.embed_atom_b = slab.f32(pfx + "atom_encoder.embed_atom_features.bias");
    w.pair_ref_pos_w = slab.f32(pfx + "atom_encoder.embed_atompair_ref_pos.weight");
    w.pair_ref_dist_w = slab.f32(pfx + "atom_encoder.embed_atompair_ref_dist.weight");
    w.pair_mask_w = slab.f32(pfx + "atom_encoder.embed_atompair_mask.weight");
    w.c_to_p_k_w = slab.f32(pfx + "atom_encoder.c_to_p_trans_k.1.weight");
    w.c_to_p_k_w16 = f16(pfx + "atom_encoder.c_to_p_trans_k.1.weight");
    w.c_to_p_q_w = slab.f32(pfx + "atom_encoder.c_to_p_trans_q.1.weight");
    w.c_to_p_q_w16 = f16(pfx + "atom_encoder.c_to_p_trans_q.1.weight");
    w.p_mlp_1_w = slab.f32(pfx + "atom_encoder.p_mlp.1.weight");
    w.p_mlp_1_w16 = f16(pfx + "atom_encoder.p_mlp.1.weight");
    w.p_mlp_3_w = slab.f32(pfx + "atom_encoder.p_mlp.3.weight");
    w.p_mlp_3_w16 = f16(pfx + "atom_encoder.p_mlp.3.weight");
    w.p_mlp_5_w = slab.f32(pfx + "atom_encoder.p_mlp.5.weight");
    w.p_mlp_5_w16 = f16(pfx + "atom_encoder.p_mlp.5.weight");

    w.enc_proj_z_ln_w = slab.f32(pfx + "atom_enc_proj_z.0.weight");
    w.enc_proj_z_ln_b = slab.f32(pfx + "atom_enc_proj_z.0.bias");
    w.enc_proj_z_w = slab.f32(pfx + "atom_enc_proj_z.1.weight");
    w.enc_proj_z_w16 = f16(pfx + "atom_enc_proj_z.1.weight");

    w.atom_layers.resize(cfg.atom_encoder_depth);
    for (int l = 0; l < cfg.atom_encoder_depth; ++l) {
        std::string lpfx = pfx + "atom_attention_encoder.atom_encoder.diffusion_transformer.layers."
                         + std::to_string(l) + ".";
        w.atom_layers[l] = bind_diff_transformer_layer_metal(slab, lpfx, use_f16);
    }
    w.atom_to_token_w = slab.f32(pfx + "atom_attention_encoder.atom_to_token_trans.0.weight");
    w.atom_to_token_w16 = f16(pfx + "atom_attention_encoder.atom_to_token_trans.0.weight");

    w.res_type_w = slab.f32(pfx + "res_type_encoding.weight");
    w.msa_profile_w = slab.f32(pfx + "msa_profile_encoding.weight");
    if (cfg.add_method_conditioning) w.method_emb_w = slab.f32(pfx + "method_conditioning_init.weight");
    if (cfg.add_modified_flag) w.modified_emb_w = slab.f32(pfx + "modified_conditioning_init.weight");
    if (cfg.add_cyclic_flag) w.cyclic_w = slab.f32(pfx + "cyclic_conditioning_init.weight");
    if (cfg.add_mol_type_feat) w.mol_type_emb_w = slab.f32(pfx + "mol_type_conditioning_init.weight");
    if (cfg.add_design_mask_flag) w.design_mask_emb_w = slab.f32(pfx + "design_mask_conditioning_init.weight");
    if (cfg.add_binding_specification) w.binding_emb_w = slab.f32(pfx + "binding_specification_conditioning_init.weight");
    if (cfg.add_ss_specification) w.ss_emb_w = slab.f32(pfx + "ss_specification_init.weight");
    return w;
}

void run_diff_transformer_layer_metal(
    MetalContext& ctx,
    const MetalSlice& a,
    const MetalSlice& s,
    const MetalSlice& bias,
    const MetalSlice& mask_k,
    const DiffTransformerLayerWeightsMetal& w,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys,
    PrecisionMode mode,
    MetalArena& scratch,
    MetalArena* f16_scratch,
    int B_samp,
    const PrecomputedLayerCondMetal* precomp) {
    MetalArenaScope scope(scratch);
    int base_rows_q = B_win * Q_len;
    int rows_q = B_samp * base_rows_q;
    int rows_k = B_samp * B_win * K_len;
    int hd = D / num_heads;

    {
        MetalArenaScope s_attn(scratch);
        auto b_mod = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        if (precomp) {
            run_adaln_precomp_metal(ctx, a, precomp->attn_scale, precomp->attn_bias, b_mod, rows_q, D, scratch, base_rows_q);
        } else {
            run_adaln_metal(ctx, a, s, w.adaln, b_mod, rows_q, D, D_cond, mode, scratch, f16_scratch, base_rows_q);
        }

        MetalSlice k_in = b_mod;
        if (windowed_atom_keys) {
            auto k_gath = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
            launch_gather_atom_keys_metal(ctx, b_mod, k_gath, B_win, base_rows_q, D, B_samp);
            k_in = k_gath;
        }

        auto Q = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        auto K = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        auto V = scratch.alloc<float>(static_cast<size_t>(rows_k) * D);
        auto G = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        auto O = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);
        auto O_proj = scratch.alloc<float>(static_cast<size_t>(rows_q) * D);

        ctx.linear(rows_q, D, D, b_mod, w.proj_q_w, &w.proj_q_w16, &w.proj_q_b, Q, mode, f16_scratch);
        ctx.linear(rows_k, D, D, k_in, w.proj_k_w, &w.proj_k_w16, nullptr, K, mode, f16_scratch);
        ctx.linear(rows_k, D, D, k_in, w.proj_v_w, &w.proj_v_w16, nullptr, V, mode, f16_scratch);
        ctx.linear(rows_q, D, D, b_mod, w.proj_g_w, &w.proj_g_w16, nullptr, G, mode, f16_scratch);

        launch_attn_pair_bias_metal(ctx, Q, K, V, bias, mask_k, O,
                                    B_samp * B_win, Q_len, K_len, num_heads, hd,
                                    bias_stride_h, bias_head_off, 1e6f, (B_samp > 1) ? B_win : 0);

        size_t total_q = static_cast<size_t>(rows_q) * static_cast<size_t>(D);
        size_t cstride = (B_samp > 1) ? (static_cast<size_t>(base_rows_q) * static_cast<size_t>(D)) : 0;
        ElemParams ep_mul{total_q, 0};
        ctx.dispatch_1d("sigmoid_mul_inplace_kernel", total_q, 256,
                        {{O, 0}, {G, 1}}, &ep_mul, sizeof(ep_mul), 2);
        ctx.linear(rows_q, D, D, O, w.proj_o_w, &w.proj_o_w16, nullptr, O_proj, mode, f16_scratch);
        MetalSlice out_gate;
        if (precomp) {
            out_gate = precomp->attn_gate;
        } else {
            out_gate = scratch.alloc<float>(static_cast<size_t>(base_rows_q) * D);
            ctx.linear(base_rows_q, D, D_cond, s, w.out_proj_w, &w.out_proj_w16, &w.out_proj_b, out_gate, mode, f16_scratch);
        }
        ElemParams ep_res{total_q, cstride};
        ctx.dispatch_1d("sigmoid_gate_resadd_kernel", total_q, 256,
                        {{a, 0}, {out_gate, 1}, {O_proj, 2}}, &ep_res, sizeof(ep_res), 3);
    }

    run_conditioned_transition_resadd_metal(ctx, a, s, w.transition, rows_q, D, D_cond, 2,
                                            mode, scratch, f16_scratch, base_rows_q, precomp);
}

void run_input_embedder_metal(
    MetalContext& ctx,
    const InputEmbedderMetalInputs& in,
    const InputEmbedderWeightsMetal& w,
    const InputEmbedderConfig& cfg,
    const MetalSlice& d_s_out,
    PrecisionMode mode,
    MetalArena& scratch,
    MetalArena* f16_scratch) {
    MetalArenaScope scope(scratch);
    int M = in.M;
    int N = in.N;
    int K_win = M / 32;
    int D_a = cfg.atom_s;
    int D_z = cfg.atom_z;
    int D_t = cfg.token_s;
    int n_bias_ch = cfg.atom_encoder_depth * cfg.atom_encoder_heads;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    // 1. AtomEncoder: c = embed_atom_features(atom_feats), q = c
    auto d_c = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
    auto d_q = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
    ctx.linear(M, D_a, cfg.atom_feature_dim, in.d_atom_feats,
               w.embed_atom_w, &w.embed_atom_w16, &w.embed_atom_b, d_c, mode, f16_scratch);
    ctx.copy(d_q, d_c, static_cast<size_t>(M) * D_a * sizeof(float));

    auto d_p = scratch.alloc<float>(num_pairs * D_z);
    {
        MetalArenaScope sp(scratch);
        auto d_c_relu = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
        ctx.copy(d_c_relu, d_c, static_cast<size_t>(M) * D_a * sizeof(float));
        ElemParams rp{static_cast<uint64_t>(M) * D_a, 0};
        ctx.dispatch_1d("relu_inplace_kernel", static_cast<size_t>(M) * D_a, 256,
                        {{d_c_relu, 0}}, &rp, sizeof(rp), 1);

        auto d_cq = scratch.alloc<float>(static_cast<size_t>(M) * D_z);
        auto d_ck = scratch.alloc<float>(static_cast<size_t>(M) * D_z);
        ctx.linear(M, D_z, D_a, d_c_relu, w.c_to_p_q_w, &w.c_to_p_q_w16, nullptr, d_cq, mode, f16_scratch);
        ctx.linear(M, D_z, D_a, d_c_relu, w.c_to_p_k_w, &w.c_to_p_k_w16, nullptr, d_ck, mode, f16_scratch);

        AtomPairInitParams ap{K_win, M, D_z};
        ctx.dispatch_1d("boltz_atom_pair_init_kernel", num_pairs, 256,
                        {{in.d_ref_pos, 0}, {in.d_atom_pad_mask, 1}, {in.d_ref_space_uid, 2},
                         {w.pair_ref_pos_w, 3}, {w.pair_ref_dist_w, 4}, {w.pair_mask_w, 5},
                         {d_cq, 6}, {d_ck, 7}, {d_p, 8}},
                        &ap, sizeof(ap), 9);

        // p = p + p_mlp(p): ReLU -> L1 -> ReLU -> L3 -> ReLU -> L5
        auto d_p1 = scratch.alloc<float>(num_pairs * D_z);
        auto d_p2 = scratch.alloc<float>(num_pairs * D_z);
        ctx.copy(d_p1, d_p, num_pairs * D_z * sizeof(float));
        ElemParams prp{num_pairs * static_cast<size_t>(D_z), 0};
        ctx.dispatch_1d("relu_inplace_kernel", num_pairs * D_z, 256,
                        {{d_p1, 0}}, &prp, sizeof(prp), 1);
        ctx.linear(static_cast<int>(num_pairs), D_z, D_z, d_p1, w.p_mlp_1_w, &w.p_mlp_1_w16, nullptr, d_p2, mode, f16_scratch, /*act=*/1);
        ctx.linear(static_cast<int>(num_pairs), D_z, D_z, d_p2, w.p_mlp_3_w, &w.p_mlp_3_w16, nullptr, d_p1, mode, f16_scratch, /*act=*/1);
        ctx.linear(static_cast<int>(num_pairs), D_z, D_z, d_p1, w.p_mlp_5_w, &w.p_mlp_5_w16, nullptr, d_p, mode, f16_scratch, /*act=*/0, /*beta=*/1.0f);
    }

    // 2. atom_enc_proj_z: LayerNorm(16) -> LinearNoBias(16 -> depth * heads)
    auto d_bias = scratch.alloc<float>(num_pairs * n_bias_ch);
    {
        MetalArenaScope sb(scratch);
        auto d_p_ln = scratch.alloc<float>(num_pairs * D_z);
        launch_layernorm_metal(ctx, d_p, w.enc_proj_z_ln_w, w.enc_proj_z_ln_b, d_p_ln, static_cast<int>(num_pairs), D_z);
        ctx.linear(static_cast<int>(num_pairs), n_bias_ch, D_z, d_p_ln,
                   w.enc_proj_z_w, &w.enc_proj_z_w16, nullptr, d_bias, mode, f16_scratch);
    }

    // 3. AtomAttentionEncoder
    auto d_mask_k = scratch.alloc<float>(static_cast<size_t>(K_win) * 128);
    launch_gather_atom_keys_metal(ctx, in.d_atom_pad_mask, d_mask_k, K_win, M, 1);

    for (int l = 0; l < cfg.atom_encoder_depth; ++l) {
        run_diff_transformer_layer_metal(
            ctx, d_q, d_c, d_bias, d_mask_k, w.atom_layers[l],
            K_win, 32, 128, D_a, D_a, cfg.atom_encoder_heads,
            n_bias_ch, l * cfg.atom_encoder_heads, true, mode, scratch, f16_scratch);
    }

    // 4. atom_to_token_trans + deterministic mean-pool to tokens
    {
        MetalArenaScope sp(scratch);
        auto d_q_to_a = scratch.alloc<float>(static_cast<size_t>(M) * D_t);
        ctx.linear(M, D_t, D_a, d_q, w.atom_to_token_w, &w.atom_to_token_w16, nullptr, d_q_to_a, mode, f16_scratch, /*act=*/1);
        PoolDetParams pp{M, N, D_t};
        ctx.dispatch_grid("boltz_atom_to_token_pool_det_kernel",
                          static_cast<uint32_t>(N), 1, 1,
                          256, 1, 1,
                          {{d_q_to_a, 0}, {in.d_atom_to_tok_idx, 1}, {d_s_out, 2}},
                          &pp, sizeof(pp), 3,
                          static_cast<size_t>(D_t) * sizeof(float));
    }

    // 5. Add res_type_encoding + msa_profile_encoding + token conditionings
    ctx.linear(N, D_t, 33, in.d_res_type, w.res_type_w, nullptr, nullptr, d_s_out, PrecisionMode::Exact, nullptr, 0, /*beta=*/1.0f);
    ctx.linear(N, D_t, 34, in.d_profile_del, w.msa_profile_w, nullptr, nullptr, d_s_out, PrecisionMode::Exact, nullptr, 0, /*beta=*/1.0f);

    uint32_t flags = 0;
    if (w.method_emb_w.valid() && in.d_method_feature.valid()) flags |= 1u;
    if (w.modified_emb_w.valid() && in.d_modified.valid()) flags |= 2u;
    if (w.cyclic_w.valid() && in.d_cyclic.valid()) flags |= 4u;
    if (w.mol_type_emb_w.valid() && in.d_mol_type.valid()) flags |= 8u;
    if (w.design_mask_emb_w.valid() && in.d_design_mask.valid()) flags |= 16u;
    if (w.binding_emb_w.valid() && in.d_binding_type.valid()) flags |= 32u;
    if (w.ss_emb_w.valid() && in.d_ss_type.valid()) flags |= 64u;

    TokenCondParams tcp{N, D_t, flags};
    ctx.dispatch_1d("boltz_add_token_conditionings_kernel", static_cast<size_t>(N) * D_t, 256,
                    {{d_s_out, 0},
                     {in.d_method_feature, 1}, {w.method_emb_w, 2},
                     {in.d_modified, 3}, {w.modified_emb_w, 4},
                     {in.d_cyclic, 5}, {w.cyclic_w, 6},
                     {in.d_mol_type, 7}, {w.mol_type_emb_w, 8},
                     {in.d_design_mask, 9}, {w.design_mask_emb_w, 10},
                     {in.d_binding_type, 11}, {w.binding_emb_w, 12},
                     {in.d_ss_type, 13}, {w.ss_emb_w, 14}},
                    &tcp, sizeof(tcp), 15);
}

}  // namespace boltzgen
}  // namespace vprot
