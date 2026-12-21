#pragma once

#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace boltzgen {

struct InputEmbedderConfig {
    int atom_s = 128;
    int atom_z = 16;
    int token_s = 384;
    int token_z = 128;
    int atom_feature_dim = 388;
    int atom_encoder_depth = 1;  // 1 for BoltzIF, 3 for BoltzGen
    int atom_encoder_heads = 4;
    bool add_method_conditioning = true;
    bool add_modified_flag = true;
    bool add_cyclic_flag = true;
    bool add_mol_type_feat = true;
    bool add_design_mask_flag = false;
    bool add_binding_specification = false;
    bool add_ss_specification = false;
};

struct AdaLNWeightsMetal {
    metal::MetalSlice s_norm_w;
    metal::MetalSlice s_scale_w, s_scale_w16, s_scale_b;
    metal::MetalSlice s_bias_w, s_bias_w16;
};

struct ConditionedTransitionWeightsMetal {
    AdaLNWeightsMetal adaln;
    metal::MetalSlice swish_gate_w, swish_gate_w16;
    metal::MetalSlice a_to_b_w, a_to_b_w16;
    metal::MetalSlice b_to_a_w, b_to_a_w16;
    metal::MetalSlice out_proj_w, out_proj_w16, out_proj_b;
};

struct DiffTransformerLayerWeightsMetal {
    AdaLNWeightsMetal adaln;
    metal::MetalSlice proj_q_w, proj_q_w16, proj_q_b;
    metal::MetalSlice proj_k_w, proj_k_w16;
    metal::MetalSlice proj_v_w, proj_v_w16;
    metal::MetalSlice proj_g_w, proj_g_w16;
    metal::MetalSlice proj_o_w, proj_o_w16;
    metal::MetalSlice out_proj_w, out_proj_w16, out_proj_b;
    ConditionedTransitionWeightsMetal transition;
};

struct InputEmbedderWeightsMetal {
    metal::MetalSlice embed_atom_w, embed_atom_w16, embed_atom_b;
    metal::MetalSlice pair_ref_pos_w;
    metal::MetalSlice pair_ref_dist_w;
    metal::MetalSlice pair_mask_w;
    metal::MetalSlice c_to_p_k_w, c_to_p_k_w16;
    metal::MetalSlice c_to_p_q_w, c_to_p_q_w16;
    metal::MetalSlice p_mlp_1_w, p_mlp_1_w16;
    metal::MetalSlice p_mlp_3_w, p_mlp_3_w16;
    metal::MetalSlice p_mlp_5_w, p_mlp_5_w16;

    metal::MetalSlice enc_proj_z_ln_w, enc_proj_z_ln_b;
    metal::MetalSlice enc_proj_z_w, enc_proj_z_w16;

    std::vector<DiffTransformerLayerWeightsMetal> atom_layers;
    metal::MetalSlice atom_to_token_w, atom_to_token_w16;

    metal::MetalSlice res_type_w;
    metal::MetalSlice msa_profile_w;
    metal::MetalSlice method_emb_w;
    metal::MetalSlice modified_emb_w;
    metal::MetalSlice cyclic_w;
    metal::MetalSlice mol_type_emb_w;
    metal::MetalSlice design_mask_emb_w;
    metal::MetalSlice binding_emb_w;
    metal::MetalSlice ss_emb_w;
};

struct InputEmbedderMetalInputs {
    int M = 0;
    int N = 0;
    metal::MetalSlice d_atom_feats;
    metal::MetalSlice d_ref_pos;
    metal::MetalSlice d_atom_pad_mask;
    metal::MetalSlice d_ref_space_uid;
    metal::MetalSlice d_atom_to_tok_idx;
    metal::MetalSlice d_res_type;
    metal::MetalSlice d_profile_del;
    metal::MetalSlice d_method_feature;
    metal::MetalSlice d_modified;
    metal::MetalSlice d_cyclic;
    metal::MetalSlice d_mol_type;
    metal::MetalSlice d_design_mask;
    metal::MetalSlice d_binding_type;
    metal::MetalSlice d_ss_type;
};

struct PrecomputedLayerCondMetal {
    metal::MetalSlice attn_scale;
    metal::MetalSlice attn_bias;
    metal::MetalSlice attn_gate;
    metal::MetalSlice trans_scale;
    metal::MetalSlice trans_bias;
    metal::MetalSlice trans_gate;
};

void register_boltz_embedder_shaders(metal::MetalContext& ctx, bool exact_math);

void launch_layernorm_boltz_metal(metal::MetalContext& ctx,
                                  const metal::MetalSlice& x,
                                  const metal::MetalSlice& gamma,
                                  const metal::MetalSlice& beta,
                                  const metal::MetalSlice& y,
                                  int rows, int D);

void launch_gather_atom_keys_boltz_metal(metal::MetalContext& ctx,
                                         const metal::MetalSlice& src,
                                         const metal::MetalSlice& dst,
                                         int K_win, int M, int D, int B_samp = 1);

void launch_attn_pair_bias_boltz_metal(metal::MetalContext& ctx,
                                       const metal::MetalSlice& Q,
                                       const metal::MetalSlice& K,
                                       const metal::MetalSlice& V,
                                       const metal::MetalSlice& bias,
                                       const metal::MetalSlice& mask,
                                       const metal::MetalSlice& O,
                                       int B, int Q_len, int K_len, int H, int hd,
                                       int bias_stride_h, int bias_head_off,
                                       float inf_val = 1e6f, int bias_batch_mod = 0);

DiffTransformerLayerWeightsMetal bind_diff_transformer_layer_metal(
    const metal::MetalWeightSlab& slab, const std::string& pfx, bool use_f16);

InputEmbedderWeightsMetal bind_input_embedder_metal(
    const metal::MetalWeightSlab& slab, const InputEmbedderConfig& cfg,
    bool use_f16, const std::string& pfx = "input_embedder.");

void run_diff_transformer_layer_metal(
    metal::MetalContext& ctx,
    const metal::MetalSlice& a,
    const metal::MetalSlice& s,
    const metal::MetalSlice& bias,
    const metal::MetalSlice& mask_k,
    const DiffTransformerLayerWeightsMetal& w,
    int B_win, int Q_len, int K_len, int D, int D_cond, int num_heads,
    int bias_stride_h, int bias_head_off,
    bool windowed_atom_keys,
    metal::PrecisionMode mode,
    metal::MetalArena& scratch,
    metal::MetalArena* f16_scratch,
    int B_samp = 1,
    const PrecomputedLayerCondMetal* precomp = nullptr);

void run_input_embedder_metal(
    metal::MetalContext& ctx,
    const InputEmbedderMetalInputs& in,
    const InputEmbedderWeightsMetal& w,
    const InputEmbedderConfig& cfg,
    const metal::MetalSlice& d_s_out,
    metal::PrecisionMode mode,
    metal::MetalArena& scratch,
    metal::MetalArena* f16_scratch);

}  // namespace boltzgen
}  // namespace vprot
