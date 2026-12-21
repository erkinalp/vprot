#include "boltzgen_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vprot {
namespace metal {
extern const char* BOLTZGEN_METAL_MSL;
}  // namespace metal
}  // namespace vprot

namespace vprot {
namespace boltzgen {

using namespace vprot::metal;

namespace {

struct BgElemParams {
    uint64_t total;
    uint64_t stride;
};

struct BgNMParams {
    int32_t N;
    int32_t C;
};

struct BgTriQkvParams {
    int32_t i0;
    int32_t ci;
    int32_t N;
    int32_t H;
    int32_t hd;
};

struct BgTriSmParams {
    int32_t i0;
    int32_t ci;
    int32_t N;
    int32_t H;
    int32_t has_mask;
};

struct BgPwaSmParams {
    int32_t N;
    int32_t H;
    int32_t has_mask;
};

struct BgPwaSumParams {
    int32_t S;
    int32_t N;
    int32_t H;
    int32_t hd;
};

struct BgOpmParams {
    int32_t S;
    int32_t N;
    int32_t C_h;
};

struct BgContactInParams {
    int32_t N;
    float cmin;
    float cmax;
};

struct BgDistEncParams {
    int32_t N;
    float g_coeff;
};

struct BgConcatParams {
    int32_t rows;
    int32_t Da;
    int32_t Db;
};

struct BgBcastTokAtomParams {
    int32_t B_samp;
    int32_t M;
    int32_t N;
    int32_t D;
};

struct BgDcAtomPairParams {
    int32_t K_win;
    int32_t M;
    int32_t N;
    int32_t atom_z;
};

struct BgStridedColsParams {
    uint64_t rows;
    int32_t sub_cols;
    int32_t total_cols;
    int32_t col_off;
};

struct BgFourierParams {
    int32_t D;
};

struct BgEdmInitParams {
    int32_t B_samp;
    int32_t M;
    float sigma0;
    uint64_t base_seed;
};

struct BgEdmPreParams {
    int32_t M;
    uint32_t step;
    uint64_t base_seed;
    float noise_std;
    float c_in;
    float c_noise;
    int32_t coord_aug;
};

struct BgEdmPostParams {
    int32_t M;
    float c_skip;
    float c_out;
    float coeff;
    int32_t do_kabsch;
};

struct CommonElemParams {
    uint64_t total;
    uint64_t cond_stride;
};

void dispatch_add_inplace(MetalContext& ctx, const MetalSlice& dst, const MetalSlice& src, size_t total) {
    if (total == 0) return;
    BgElemParams p{static_cast<uint64_t>(total), 0};
    ctx.dispatch_1d("bg_add_inplace_kernel", total, 256, {{dst, 0}, {src, 1}}, &p, sizeof(p), 2);
}

void dispatch_relu_inplace(MetalContext& ctx, const MetalSlice& x, size_t total) {
    if (total == 0) return;
    CommonElemParams p{static_cast<uint64_t>(total), 0};
    ctx.dispatch_1d("relu_inplace_kernel", total, 256, {{x, 0}}, &p, sizeof(p), 1);
}

void dispatch_sigmoid_mul_inplace(MetalContext& ctx, const MetalSlice& out, const MetalSlice& gate, size_t total) {
    if (total == 0) return;
    CommonElemParams p{static_cast<uint64_t>(total), 0};
    ctx.dispatch_1d("sigmoid_mul_inplace_kernel", total, 256, {{out, 0}, {gate, 1}}, &p, sizeof(p), 2);
}

void dispatch_sigmoid_gate_resadd(MetalContext& ctx, const MetalSlice& dst, const MetalSlice& gate, const MetalSlice& val, size_t total) {
    if (total == 0) return;
    CommonElemParams p{static_cast<uint64_t>(total), 0};
    ctx.dispatch_1d("sigmoid_gate_resadd_kernel", total, 256, {{dst, 0}, {gate, 1}, {val, 2}}, &p, sizeof(p), 3);
}

}  // namespace

BoltzGenEngine::BoltzGenEngine() = default;
BoltzGenEngine::~BoltzGenEngine() = default;

void BoltzGenEngine::load_weights(const std::string& cudw_path, const BoltzGenConfig& cfg, bool fast_mode) {
    cfg_ = cfg;
    fast_mode_ = fast_mode;
    mode_ = fast_mode ? PrecisionMode::Fast : PrecisionMode::Exact;
    bool exact_math = !fast_mode;
    register_boltz_embedder_shaders(ctx_, exact_math);
    ctx_.register_source("boltzgen_metal", BOLTZGEN_METAL_MSL, exact_math);

    cur_M_ = 0;
    cur_N_ = 0;
    step_batch_cap_ = 0;
    atom_enc_cond_.clear();
    atom_dec_cond_.clear();

    slab_.load(cudw_path);
    if (fast_mode_) {
        slab_.build_f16_shadow();
    }

    auto f16 = [&](const std::string& n) -> MetalSlice {
        return fast_mode_ ? slab_.f16(n) : MetalSlice{};
    };
    auto bind_trans = [&](const std::string& pfx) -> TransitionW {
        return TransitionW{
            slab_.f32(pfx + "norm.weight"),
            slab_.f32(pfx + "norm.bias"),
            slab_.f32(pfx + "fc1.weight"), f16(pfx + "fc1.weight"),
            slab_.f32(pfx + "fc2.weight"), f16(pfx + "fc2.weight"),
            slab_.f32(pfx + "fc3.weight"), f16(pfx + "fc3.weight"),
        };
    };
    auto bind_tm = [&](const std::string& pfx) -> TriMulW {
        return TriMulW{
            slab_.f32(pfx + "norm_in.weight"),
            slab_.f32(pfx + "norm_in.bias"),
            slab_.f32(pfx + "p_in.weight"), f16(pfx + "p_in.weight"),
            slab_.f32(pfx + "g_in.weight"), f16(pfx + "g_in.weight"),
            slab_.f32(pfx + "norm_out.weight"),
            slab_.f32(pfx + "norm_out.bias"),
            slab_.f32(pfx + "p_out.weight"), f16(pfx + "p_out.weight"),
            slab_.f32(pfx + "g_out.weight"), f16(pfx + "g_out.weight"),
        };
    };
    auto bind_ta = [&](const std::string& pfx) -> TriAttnW {
        return TriAttnW{
            slab_.f32(pfx + "layer_norm.weight"),
            slab_.f32(pfx + "layer_norm.bias"),
            slab_.f32(pfx + "linear.weight"), f16(pfx + "linear.weight"),
            slab_.f32(pfx + "mha.linear_q.weight"), f16(pfx + "mha.linear_q.weight"),
            slab_.f32(pfx + "mha.linear_k.weight"), f16(pfx + "mha.linear_k.weight"),
            slab_.f32(pfx + "mha.linear_v.weight"), f16(pfx + "mha.linear_v.weight"),
            slab_.f32(pfx + "mha.linear_g.weight"), f16(pfx + "mha.linear_g.weight"),
            slab_.f32(pfx + "mha.linear_o.weight"), f16(pfx + "mha.linear_o.weight"),
        };
    };
    auto bind_pf_noseq = [&](const std::string& pfx) -> PairformerNoSeqW {
        return PairformerNoSeqW{
            bind_tm(pfx + "tri_mul_out."),
            bind_tm(pfx + "tri_mul_in."),
            bind_ta(pfx + "tri_att_start."),
            bind_ta(pfx + "tri_att_end."),
            bind_trans(pfx + "transition_z."),
        };
    };
    auto bind_proj_ln = [&](const std::string& pfx) -> ProjLNW {
        return ProjLNW{
            slab_.f32(pfx + "0.weight"),
            slab_.f32(pfx + "0.bias"),
            slab_.f32(pfx + "1.weight"), f16(pfx + "1.weight"),
        };
    };

    w_ = Weights{};
    w_.embedder = bind_input_embedder_metal(slab_, cfg_.embedder, fast_mode_, "input_embedder.");
    w_.s_init_w = slab_.f32("s_init.weight"); w_.s_init_w16 = f16("s_init.weight");
    w_.z_init_1_w = slab_.f32("z_init_1.weight"); w_.z_init_1_w16 = f16("z_init_1.weight");
    w_.z_init_2_w = slab_.f32("z_init_2.weight"); w_.z_init_2_w16 = f16("z_init_2.weight");
    w_.rel_pos_w = slab_.f32("rel_pos.linear_layer.weight"); w_.rel_pos_w16 = f16("rel_pos.linear_layer.weight");
    w_.token_bonds_w = slab_.f32("token_bonds.weight");
    w_.token_bonds_type_w = slab_.f32("token_bonds_type.weight");
    w_.cc_unspec = slab_.f32("contact_conditioning.encoding_unspecified");
    w_.cc_unsel = slab_.f32("contact_conditioning.encoding_unselected");
    w_.cc_fourier_w = slab_.f32("contact_conditioning.fourier_embedding.proj.weight");
    w_.cc_fourier_b = slab_.f32("contact_conditioning.fourier_embedding.proj.bias");
    w_.cc_enc_w = slab_.f32("contact_conditioning.encoder.weight"); w_.cc_enc_w16 = f16("contact_conditioning.encoder.weight");
    w_.cc_enc_b = slab_.f32("contact_conditioning.encoder.bias");
    w_.s_norm_w = slab_.f32("s_norm.weight");
    w_.s_norm_b = slab_.f32("s_norm.bias");
    w_.s_recycle_w = slab_.f32("s_recycle.weight"); w_.s_recycle_w16 = f16("s_recycle.weight");
    w_.z_norm_w = slab_.f32("z_norm.weight");
    w_.z_norm_b = slab_.f32("z_norm.bias");
    w_.z_recycle_w = slab_.f32("z_recycle.weight"); w_.z_recycle_w16 = f16("z_recycle.weight");

    // TokenDistanceModule
    w_.td_z_norm_w = slab_.f32("token_distance_module.z_norm.weight");
    w_.td_z_norm_b = slab_.f32("token_distance_module.z_norm.bias");
    w_.td_v_norm_w = slab_.f32("token_distance_module.v_norm.weight");
    w_.td_v_norm_b = slab_.f32("token_distance_module.v_norm.bias");
    w_.td_z_proj_w = slab_.f32("token_distance_module.z_proj.weight"); w_.td_z_proj_w16 = f16("token_distance_module.z_proj.weight");
    w_.td_a_proj_w = slab_.f32("token_distance_module.a_proj.weight"); w_.td_a_proj_w16 = f16("token_distance_module.a_proj.weight");
    w_.td_u_proj_w = slab_.f32("token_distance_module.u_proj.weight"); w_.td_u_proj_w16 = f16("token_distance_module.u_proj.weight");
    w_.td_gauss_offset = slab_.f32("token_distance_module.token_distance_encoder.distance_gaussian_smearing.offset");
    w_.td_dist_trans = bind_trans("token_distance_module.token_distance_encoder.distance_token_bias_trans.");
    w_.td_layers.resize(cfg_.token_distance_blocks);
    for (int l = 0; l < cfg_.token_distance_blocks; ++l) {
        w_.td_layers[l] = bind_pf_noseq("token_distance_module.pairformer.layers." + std::to_string(l) + ".");
    }

    // MSAModule
    w_.msa_s_proj_w = slab_.f32("msa_module.s_proj.weight"); w_.msa_s_proj_w16 = f16("msa_module.s_proj.weight");
    w_.msa_proj_w = slab_.f32("msa_module.msa_proj.weight"); w_.msa_proj_w16 = f16("msa_module.msa_proj.weight");
    w_.msa_layers.resize(cfg_.msa_blocks);
    for (int l = 0; l < cfg_.msa_blocks; ++l) {
        std::string p = "msa_module.layers." + std::to_string(l) + ".";
        MSALayerW ml{};
        ml.msa_transition = bind_trans(p + "msa_transition.");
        ml.pwa_norm_m_w = slab_.f32(p + "pair_weighted_averaging.norm_m.weight");
        ml.pwa_norm_m_b = slab_.f32(p + "pair_weighted_averaging.norm_m.bias");
        ml.pwa_norm_z_w = slab_.f32(p + "pair_weighted_averaging.norm_z.weight");
        ml.pwa_norm_z_b = slab_.f32(p + "pair_weighted_averaging.norm_z.bias");
        ml.pwa_proj_m_w = slab_.f32(p + "pair_weighted_averaging.proj_m.weight"); ml.pwa_proj_m_w16 = f16(p + "pair_weighted_averaging.proj_m.weight");
        ml.pwa_proj_g_w = slab_.f32(p + "pair_weighted_averaging.proj_g.weight"); ml.pwa_proj_g_w16 = f16(p + "pair_weighted_averaging.proj_g.weight");
        ml.pwa_proj_z_w = slab_.f32(p + "pair_weighted_averaging.proj_z.weight"); ml.pwa_proj_z_w16 = f16(p + "pair_weighted_averaging.proj_z.weight");
        ml.pwa_proj_o_w = slab_.f32(p + "pair_weighted_averaging.proj_o.weight"); ml.pwa_proj_o_w16 = f16(p + "pair_weighted_averaging.proj_o.weight");
        ml.opm_norm_w = slab_.f32(p + "outer_product_mean.norm.weight");
        ml.opm_norm_b = slab_.f32(p + "outer_product_mean.norm.bias");
        ml.opm_proj_a_w = slab_.f32(p + "outer_product_mean.proj_a.weight"); ml.opm_proj_a_w16 = f16(p + "outer_product_mean.proj_a.weight");
        ml.opm_proj_b_w = slab_.f32(p + "outer_product_mean.proj_b.weight"); ml.opm_proj_b_w16 = f16(p + "outer_product_mean.proj_b.weight");
        ml.opm_proj_o_w = slab_.f32(p + "outer_product_mean.proj_o.weight"); ml.opm_proj_o_w16 = f16(p + "outer_product_mean.proj_o.weight");
        ml.opm_proj_o_b = slab_.f32(p + "outer_product_mean.proj_o.bias");
        ml.pairformer = bind_pf_noseq(p + "pairformer_layer.");
        w_.msa_layers[l] = std::move(ml);
    }

    // PairformerModule (64 blocks)
    w_.pf_layers.resize(cfg_.pairformer_blocks);
    for (int l = 0; l < cfg_.pairformer_blocks; ++l) {
        std::string p = "pairformer_module.layers." + std::to_string(l) + ".";
        PairformerLayerW pl{};
        pl.pair = bind_pf_noseq(p);
        pl.pre_norm_s_w = slab_.f32(p + "pre_norm_s.weight");
        pl.pre_norm_s_b = slab_.f32(p + "pre_norm_s.bias");
        pl.attn_q_w = slab_.f32(p + "attention.proj_q.weight"); pl.attn_q_w16 = f16(p + "attention.proj_q.weight");
        pl.attn_q_b = slab_.f32(p + "attention.proj_q.bias");
        pl.attn_k_w = slab_.f32(p + "attention.proj_k.weight"); pl.attn_k_w16 = f16(p + "attention.proj_k.weight");
        pl.attn_v_w = slab_.f32(p + "attention.proj_v.weight"); pl.attn_v_w16 = f16(p + "attention.proj_v.weight");
        pl.attn_g_w = slab_.f32(p + "attention.proj_g.weight"); pl.attn_g_w16 = f16(p + "attention.proj_g.weight");
        pl.attn_o_w = slab_.f32(p + "attention.proj_o.weight"); pl.attn_o_w16 = f16(p + "attention.proj_o.weight");
        pl.attn_z_ln_w = slab_.f32(p + "attention.proj_z.0.weight");
        pl.attn_z_ln_b = slab_.f32(p + "attention.proj_z.0.bias");
        pl.attn_z_w = slab_.f32(p + "attention.proj_z.1.weight"); pl.attn_z_w16 = f16(p + "attention.proj_z.1.weight");
        pl.transition_s = bind_trans(p + "transition_s.");
        w_.pf_layers[l] = std::move(pl);
    }

    // DiffusionConditioning
    w_.dc_pw_ln_w = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.0.weight");
    w_.dc_pw_ln_b = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.0.bias");
    w_.dc_pw_lin_w = slab_.f32("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.1.weight");
    w_.dc_pw_lin_w16 = f16("diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.1.weight");
    w_.dc_pw_trans[0] = bind_trans("diffusion_conditioning.pairwise_conditioner.transitions.0.");
    w_.dc_pw_trans[1] = bind_trans("diffusion_conditioning.pairwise_conditioner.transitions.1.");
    w_.dc_ae_embed_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atom_features.weight");
    w_.dc_ae_embed_w16 = f16("diffusion_conditioning.atom_encoder.embed_atom_features.weight");
    w_.dc_ae_embed_b = slab_.f32("diffusion_conditioning.atom_encoder.embed_atom_features.bias");
    w_.dc_ae_pos_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_ref_pos.weight");
    w_.dc_ae_dist_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_ref_dist.weight");
    w_.dc_ae_mask_w = slab_.f32("diffusion_conditioning.atom_encoder.embed_atompair_mask.weight");
    w_.dc_ae_s2c_ln_w = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.0.weight");
    w_.dc_ae_s2c_ln_b = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.0.bias");
    w_.dc_ae_s2c_lin_w = slab_.f32("diffusion_conditioning.atom_encoder.s_to_c_trans.1.weight");
    w_.dc_ae_s2c_lin_w16 = f16("diffusion_conditioning.atom_encoder.s_to_c_trans.1.weight");
    w_.dc_ae_z2p_ln_w = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.0.weight");
    w_.dc_ae_z2p_ln_b = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.0.bias");
    w_.dc_ae_z2p_lin_w = slab_.f32("diffusion_conditioning.atom_encoder.z_to_p_trans.1.weight");
    w_.dc_ae_z2p_lin_w16 = f16("diffusion_conditioning.atom_encoder.z_to_p_trans.1.weight");
    w_.dc_ae_c2pk_w = slab_.f32("diffusion_conditioning.atom_encoder.c_to_p_trans_k.1.weight");
    w_.dc_ae_c2pk_w16 = f16("diffusion_conditioning.atom_encoder.c_to_p_trans_k.1.weight");
    w_.dc_ae_c2pq_w = slab_.f32("diffusion_conditioning.atom_encoder.c_to_p_trans_q.1.weight");
    w_.dc_ae_c2pq_w16 = f16("diffusion_conditioning.atom_encoder.c_to_p_trans_q.1.weight");
    w_.dc_ae_pmlp1_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.1.weight"); w_.dc_ae_pmlp1_w16 = f16("diffusion_conditioning.atom_encoder.p_mlp.1.weight");
    w_.dc_ae_pmlp3_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.3.weight"); w_.dc_ae_pmlp3_w16 = f16("diffusion_conditioning.atom_encoder.p_mlp.3.weight");
    w_.dc_ae_pmlp5_w = slab_.f32("diffusion_conditioning.atom_encoder.p_mlp.5.weight"); w_.dc_ae_pmlp5_w16 = f16("diffusion_conditioning.atom_encoder.p_mlp.5.weight");

    w_.dc_atom_enc_proj_z.resize(cfg_.atom_encoder_depth);
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l)
        w_.dc_atom_enc_proj_z[l] = bind_proj_ln("diffusion_conditioning.atom_enc_proj_z." + std::to_string(l) + ".");
    w_.dc_atom_dec_proj_z.resize(cfg_.atom_decoder_depth);
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l)
        w_.dc_atom_dec_proj_z[l] = bind_proj_ln("diffusion_conditioning.atom_dec_proj_z." + std::to_string(l) + ".");
    w_.dc_token_trans_proj_z.resize(cfg_.token_transformer_depth);
    for (int l = 0; l < cfg_.token_transformer_depth; ++l)
        w_.dc_token_trans_proj_z[l] = bind_proj_ln("diffusion_conditioning.token_trans_proj_z." + std::to_string(l) + ".");

    // DiffusionModule (score_model)
    std::string sm = "structure_module.score_model.";
    w_.sc_norm_w = slab_.f32(sm + "single_conditioner.norm_single.weight");
    w_.sc_norm_b = slab_.f32(sm + "single_conditioner.norm_single.bias");
    w_.sc_embed_w = slab_.f32(sm + "single_conditioner.single_embed.weight");
    w_.sc_embed_w16 = f16(sm + "single_conditioner.single_embed.weight");
    w_.sc_embed_b = slab_.f32(sm + "single_conditioner.single_embed.bias");
    w_.sc_fourier_w = slab_.f32(sm + "single_conditioner.fourier_embed.proj.weight");
    w_.sc_fourier_b = slab_.f32(sm + "single_conditioner.fourier_embed.proj.bias");
    w_.sc_fourier_ln_w = slab_.f32(sm + "single_conditioner.norm_fourier.weight");
    w_.sc_fourier_ln_b = slab_.f32(sm + "single_conditioner.norm_fourier.bias");
    w_.sc_fourier_to_s_w = slab_.f32(sm + "single_conditioner.fourier_to_single.weight");
    w_.sc_fourier_to_s_w16 = f16(sm + "single_conditioner.fourier_to_single.weight");
    w_.sc_trans[0] = bind_trans(sm + "single_conditioner.transitions.0.");
    w_.sc_trans[1] = bind_trans(sm + "single_conditioner.transitions.1.");

    w_.dm_r_to_q_w = slab_.f32(sm + "atom_attention_encoder.r_to_q_trans.weight");
    w_.dm_r_to_q_w16 = f16(sm + "atom_attention_encoder.r_to_q_trans.weight");
    w_.dm_atom_enc_layers.resize(cfg_.atom_encoder_depth);
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
        w_.dm_atom_enc_layers[l] = bind_diff_transformer_layer_metal(
            slab_, sm + "atom_attention_encoder.atom_encoder.diffusion_transformer.layers." + std::to_string(l) + ".", fast_mode_);
    }
    w_.dm_atom_to_tok_w = slab_.f32(sm + "atom_attention_encoder.atom_to_token_trans.0.weight");
    w_.dm_atom_to_tok_w16 = f16(sm + "atom_attention_encoder.atom_to_token_trans.0.weight");
    w_.dm_s_to_a_ln_w = slab_.f32(sm + "s_to_a_linear.0.weight");
    w_.dm_s_to_a_ln_b = slab_.f32(sm + "s_to_a_linear.0.bias");
    w_.dm_s_to_a_lin_w = slab_.f32(sm + "s_to_a_linear.1.weight");
    w_.dm_s_to_a_lin_w16 = f16(sm + "s_to_a_linear.1.weight");

    std::string tt_pfx = slab_.has(sm + "token_transformer_layers.0.layers.0.adaln.s_norm.weight")
        ? (sm + "token_transformer_layers.0.layers.")
        : (sm + "token_transformer.layers.");
    w_.dm_token_layers.resize(cfg_.token_transformer_depth);
    for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
        w_.dm_token_layers[l] = bind_diff_transformer_layer_metal(slab_, tt_pfx + std::to_string(l) + ".", fast_mode_);
    }
    w_.dm_a_norm_w = slab_.f32(sm + "a_norm.weight");
    w_.dm_a_norm_b = slab_.f32(sm + "a_norm.bias");

    w_.dm_a_to_q_w = slab_.f32(sm + "atom_attention_decoder.a_to_q_trans.weight");
    w_.dm_a_to_q_w16 = f16(sm + "atom_attention_decoder.a_to_q_trans.weight");
    w_.dm_atom_dec_layers.resize(cfg_.atom_decoder_depth);
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
        w_.dm_atom_dec_layers[l] = bind_diff_transformer_layer_metal(
            slab_, sm + "atom_attention_decoder.atom_decoder.diffusion_transformer.layers." + std::to_string(l) + ".", fast_mode_);
    }
    w_.dm_pos_ln_w = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.0.weight");
    w_.dm_pos_ln_b = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.0.bias");
    w_.dm_pos_lin_w = slab_.f32(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.1.weight");
    w_.dm_pos_lin_w16 = f16(sm + "atom_attention_decoder.atom_feat_to_atom_pos_update.1.weight");
}

// ============================================================================
// Trunk Building Blocks
// ============================================================================

void BoltzGenEngine::run_transition(const MetalSlice& X, const TransitionW& w, const MetalSlice& Y,
                                    int rows, int D, int H, int D_out, float beta_out) {
    MetalArenaScope scope(scratch_);
    auto x_ln = scratch_.alloc<float>(static_cast<size_t>(rows) * D);
    auto h1 = scratch_.alloc<float>(static_cast<size_t>(rows) * H);
    auto h2 = scratch_.alloc<float>(static_cast<size_t>(rows) * H);

    launch_layernorm_boltz_metal(ctx_, X, w.norm_w, w.norm_b, x_ln, rows, D);
    ctx_.linear(rows, H, D, x_ln, w.fc1_w, &w.fc1_w16, nullptr, h1, mode_, &f16_scratch_);
    ctx_.linear(rows, H, D, x_ln, w.fc2_w, &w.fc2_w16, nullptr, h2, mode_, &f16_scratch_);
    size_t tot_h = static_cast<size_t>(rows) * H;
    BgElemParams ep{static_cast<uint64_t>(tot_h), 0};
    ctx_.dispatch_1d("bg_silu_mul_kernel", tot_h, 256, {{h1, 0}, {h2, 1}}, &ep, sizeof(ep), 2);
    ctx_.linear(rows, D_out, H, h1, w.fc3_w, &w.fc3_w16, nullptr, Y, mode_, &f16_scratch_, 0, beta_out);
}

void BoltzGenEngine::run_trimul_resadd(const MetalSlice& d_z, const MetalSlice& d_mask,
                                       const TriMulW& w, int N, int C, bool outgoing) {
    MetalArenaScope scope(scratch_);
    size_t NN = static_cast<size_t>(N) * N;
    size_t tot = NN * C;

    auto z_ln = scratch_.alloc<float>(tot);
    auto p_in = scratch_.alloc<float>(NN * 2 * C);
    auto g_in = scratch_.alloc<float>(NN * 2 * C);
    auto C_cnn = scratch_.alloc<float>(tot);

    launch_layernorm_boltz_metal(ctx_, d_z, w.norm_in_w, w.norm_in_b, z_ln, static_cast<int>(NN), C);
    ctx_.linear(static_cast<int>(NN), 2 * C, C, z_ln, w.p_in_w, &w.p_in_w16, nullptr, p_in, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), 2 * C, C, z_ln, w.g_in_w, &w.g_in_w16, nullptr, g_in, mode_, &f16_scratch_);

    BgTriSmParams tsp{0, 0, N, C, d_mask.valid() ? 1 : 0};
    if (fast_mode_) {
        MetalArenaScope fs(f16_scratch_);
        auto A_cnn = f16_scratch_.alloc<uint16_t>(tot);
        auto B_cnn = f16_scratch_.alloc<uint16_t>(tot);
        ctx_.dispatch_1d("bg_trimul_gate_split_f16_kernel", tot, 256,
                         {{p_in, 0}, {g_in, 1}, {d_mask, 2}, {A_cnn, 3}, {B_cnn, 4}},
                         &tsp, sizeof(tsp), 5);
        // Outgoing: C[i,j] = sum_k A[i,k] * B[j,k] = A @ B^T (transA=false, transB=true)
        // Incoming: C[i,j] = sum_k A[k,i] * B[k,j] = A^T @ B (transA=true, transB=false)
        ctx_.gemm_batched(C, !outgoing, outgoing, N, N, N,
                          A_cnn, NN, B_cnn, NN, C_cnn, NN, 1.0f, 0.0f, /*use_f16=*/true);
    } else {
        auto A_cnn = scratch_.alloc<float>(tot);
        auto B_cnn = scratch_.alloc<float>(tot);
        ctx_.dispatch_1d("bg_trimul_gate_split_kernel", tot, 256,
                         {{p_in, 0}, {g_in, 1}, {d_mask, 2}, {A_cnn, 3}, {B_cnn, 4}},
                         &tsp, sizeof(tsp), 5);
        ctx_.gemm_batched(C, !outgoing, outgoing, N, N, N,
                          A_cnn, NN, B_cnn, NN, C_cnn, NN, 1.0f, 0.0f, /*use_f16=*/false);
    }

    auto c_nnc = scratch_.alloc<float>(tot);
    auto c_ln = scratch_.alloc<float>(tot);
    auto p_out = scratch_.alloc<float>(tot);
    auto g_out = scratch_.alloc<float>(tot);

    BgNMParams nmp{N, C};
    ctx_.dispatch_1d("bg_transpose_cnn_to_nnc_kernel", tot, 256, {{C_cnn, 0}, {c_nnc, 1}}, &nmp, sizeof(nmp), 2);
    launch_layernorm_boltz_metal(ctx_, c_nnc, w.norm_out_w, w.norm_out_b, c_ln, static_cast<int>(NN), C);
    ctx_.linear(static_cast<int>(NN), C, C, c_ln, w.p_out_w, &w.p_out_w16, nullptr, p_out, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), C, C, z_ln, w.g_out_w, &w.g_out_w16, nullptr, g_out, mode_, &f16_scratch_);
    dispatch_sigmoid_gate_resadd(ctx_, d_z, g_out, p_out, tot);
}

void BoltzGenEngine::run_triattn_resadd(const MetalSlice& d_z, const MetalSlice& d_mask,
                                        const TriAttnW& w, int N, int C, int hd, int H, bool starting) {
    MetalArenaScope scope(scratch_);
    size_t NN = static_cast<size_t>(N) * N;
    int D = H * hd;

    MetalSlice x_work = d_z;
    MetalSlice m_work = d_mask;
    if (!starting) {
        x_work = scratch_.alloc<float>(NN * C);
        BgNMParams p_z{N, C};
        ctx_.dispatch_1d("bg_transpose_pair_ij_kernel", NN * C, 256, {{d_z, 0}, {x_work, 1}}, &p_z, sizeof(p_z), 2);
        if (d_mask.valid()) {
            m_work = scratch_.alloc<float>(NN);
            BgNMParams p_m{N, 1};
            ctx_.dispatch_1d("bg_transpose_pair_ij_kernel", NN, 256, {{d_mask, 0}, {m_work, 1}}, &p_m, sizeof(p_m), 2);
        }
    }

    auto x_ln = scratch_.alloc<float>(NN * C);
    auto Q = scratch_.alloc<float>(NN * D);
    auto K = scratch_.alloc<float>(NN * D);
    auto V = scratch_.alloc<float>(NN * D);
    auto G = scratch_.alloc<float>(NN * D);
    auto B_tri = scratch_.alloc<float>(NN * H);
    auto O = scratch_.alloc<float>(NN * D);

    launch_layernorm_boltz_metal(ctx_, x_work, w.ln_w, w.ln_b, x_ln, static_cast<int>(NN), C);
    ctx_.linear(static_cast<int>(NN), D, C, x_ln, w.q_w, &w.q_w16, nullptr, Q, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), D, C, x_ln, w.k_w, &w.k_w16, nullptr, K, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), D, C, x_ln, w.v_w, &w.v_w16, nullptr, V, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), D, C, x_ln, w.g_w, &w.g_w16, nullptr, G, mode_, &f16_scratch_);
    ctx_.linear(static_cast<int>(NN), H, C, x_ln, w.bias_w, &w.bias_w16, nullptr, B_tri, mode_, &f16_scratch_);

    int chunk_i = std::min(N, 64);
    size_t max_qkv = static_cast<size_t>(chunk_i) * H * N * hd;
    size_t max_scores = static_cast<size_t>(chunk_i) * H * NN;
    auto S_ch = scratch_.alloc<float>(max_scores);
    auto O_ch = scratch_.alloc<float>(max_qkv);
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    size_t stride_nhd = static_cast<size_t>(N) * hd;

    if (fast_mode_) {
        MetalArenaScope fs(f16_scratch_);
        auto Q_ch = f16_scratch_.alloc<uint16_t>(max_qkv);
        auto K_ch = f16_scratch_.alloc<uint16_t>(max_qkv);
        auto V_ch = f16_scratch_.alloc<uint16_t>(max_qkv);
        auto S_f16 = f16_scratch_.alloc<uint16_t>(max_scores);

        for (int i0 = 0; i0 < N; i0 += chunk_i) {
            int ci = std::min(chunk_i, N - i0);
            int batch_cnt = ci * H;
            size_t tot_ch = static_cast<size_t>(batch_cnt) * N * hd;
            BgTriQkvParams qp{i0, ci, N, H, hd};
            ctx_.dispatch_1d("bg_tri_qkv_pack_f16_kernel", tot_ch, 256,
                             {{Q, 0}, {K, 1}, {V, 2}, {Q_ch, 3}, {K_ch, 4}, {V_ch, 5}}, &qp, sizeof(qp), 6);
            ctx_.gemm_batched(batch_cnt, false, true, N, N, hd,
                              Q_ch, stride_nhd, K_ch, stride_nhd, S_ch, NN, scale, 0.0f, /*use_f16=*/true);
            BgTriSmParams sp{i0, ci, N, H, m_work.valid() ? 1 : 0};
            ctx_.dispatch_grid("bg_tri_bias_mask_softmax_to_f16_kernel",
                               static_cast<uint32_t>(batch_cnt * N), 1, 1, 128, 1, 1,
                               {{S_ch, 0}, {S_f16, 1}, {B_tri, 2}, {m_work, 3}}, &sp, sizeof(sp), 4,
                               128 * sizeof(float));
            ctx_.gemm_batched(batch_cnt, false, false, N, hd, N,
                              S_f16, NN, V_ch, stride_nhd, O_ch, stride_nhd, 1.0f, 0.0f, /*use_f16=*/true);
            ctx_.dispatch_1d("bg_tri_out_unpack_gate_kernel", tot_ch, 256,
                             {{O_ch, 0}, {G, 1}, {O, 2}}, &qp, sizeof(qp), 3);
        }
    } else {
        auto Q_ch = scratch_.alloc<float>(max_qkv);
        auto K_ch = scratch_.alloc<float>(max_qkv);
        auto V_ch = scratch_.alloc<float>(max_qkv);

        for (int i0 = 0; i0 < N; i0 += chunk_i) {
            int ci = std::min(chunk_i, N - i0);
            int batch_cnt = ci * H;
            size_t tot_ch = static_cast<size_t>(batch_cnt) * N * hd;
            BgTriQkvParams qp{i0, ci, N, H, hd};
            ctx_.dispatch_1d("bg_tri_qkv_pack_kernel", tot_ch, 256,
                             {{Q, 0}, {K, 1}, {V, 2}, {Q_ch, 3}, {K_ch, 4}, {V_ch, 5}}, &qp, sizeof(qp), 6);
            ctx_.gemm_batched(batch_cnt, false, true, N, N, hd,
                              Q_ch, stride_nhd, K_ch, stride_nhd, S_ch, NN, scale, 0.0f, /*use_f16=*/false);
            BgTriSmParams sp{i0, ci, N, H, m_work.valid() ? 1 : 0};
            ctx_.dispatch_grid("bg_tri_bias_mask_softmax_kernel",
                               static_cast<uint32_t>(batch_cnt * N), 1, 1, 128, 1, 1,
                               {{S_ch, 0}, {B_tri, 1}, {m_work, 2}}, &sp, sizeof(sp), 3,
                               128 * sizeof(float));
            ctx_.gemm_batched(batch_cnt, false, false, N, hd, N,
                              S_ch, NN, V_ch, stride_nhd, O_ch, stride_nhd, 1.0f, 0.0f, /*use_f16=*/false);
            ctx_.dispatch_1d("bg_tri_out_unpack_gate_kernel", tot_ch, 256,
                             {{O_ch, 0}, {G, 1}, {O, 2}}, &qp, sizeof(qp), 3);
        }
    }

    if (starting) {
        ctx_.linear(static_cast<int>(NN), C, D, O, w.o_w, &w.o_w16, nullptr, d_z, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
    } else {
        auto o_proj = scratch_.alloc<float>(NN * C);
        auto o_t = scratch_.alloc<float>(NN * C);
        ctx_.linear(static_cast<int>(NN), C, D, O, w.o_w, &w.o_w16, nullptr, o_proj, mode_, &f16_scratch_);
        BgNMParams p_z{N, C};
        ctx_.dispatch_1d("bg_transpose_pair_ij_kernel", NN * C, 256, {{o_proj, 0}, {o_t, 1}}, &p_z, sizeof(p_z), 2);
        dispatch_add_inplace(ctx_, d_z, o_t, NN * C);
    }
}

void BoltzGenEngine::run_pairformer_noseq_layer(const MetalSlice& d_z, const MetalSlice& d_pair_mask,
                                                const PairformerNoSeqW& w, int N, int C, int tri_hd, int tri_h) {
    run_trimul_resadd(d_z, d_pair_mask, w.tri_mul_out, N, C, true);
    run_trimul_resadd(d_z, d_pair_mask, w.tri_mul_in, N, C, false);
    run_triattn_resadd(d_z, d_pair_mask, w.tri_att_start, N, C, tri_hd, tri_h, true);
    run_triattn_resadd(d_z, d_pair_mask, w.tri_att_end, N, C, tri_hd, tri_h, false);
    run_transition(d_z, w.transition_z, d_z, N * N, C, C * 4, C, /*beta_out=*/1.0f);
}

void BoltzGenEngine::run_pairformer_layer(const MetalSlice& d_s, const MetalSlice& d_z,
                                          const MetalSlice& d_mask, const MetalSlice& d_pair_mask,
                                          const PairformerLayerW& w, int N, int C_s, int C_z, int n_heads_s,
                                          int tri_hd, int tri_h) {
    run_pairformer_noseq_layer(d_z, d_pair_mask, w.pair, N, C_z, tri_hd, tri_h);

    {
        MetalArenaScope sc(scratch_);
        size_t NN = static_cast<size_t>(N) * N;
        int hd = C_s / n_heads_s;
        auto s_ln = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);
        auto z_ln = scratch_.alloc<float>(NN * C_z);
        auto z_bias = scratch_.alloc<float>(NN * n_heads_s);
        auto Q = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);
        auto K = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);
        auto V = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);
        auto G = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);
        auto O = scratch_.alloc<float>(static_cast<size_t>(N) * C_s);

        launch_layernorm_boltz_metal(ctx_, d_s, w.pre_norm_s_w, w.pre_norm_s_b, s_ln, N, C_s);
        launch_layernorm_boltz_metal(ctx_, d_z, w.attn_z_ln_w, w.attn_z_ln_b, z_ln, static_cast<int>(NN), C_z);
        ctx_.linear(static_cast<int>(NN), n_heads_s, C_z, z_ln, w.attn_z_w, &w.attn_z_w16, nullptr, z_bias, mode_, &f16_scratch_);

        ctx_.linear(N, C_s, C_s, s_ln, w.attn_q_w, &w.attn_q_w16, &w.attn_q_b, Q, mode_, &f16_scratch_);
        ctx_.linear(N, C_s, C_s, s_ln, w.attn_k_w, &w.attn_k_w16, nullptr, K, mode_, &f16_scratch_);
        ctx_.linear(N, C_s, C_s, s_ln, w.attn_v_w, &w.attn_v_w16, nullptr, V, mode_, &f16_scratch_);
        ctx_.linear(N, C_s, C_s, s_ln, w.attn_g_w, &w.attn_g_w16, nullptr, G, mode_, &f16_scratch_);

        launch_attn_pair_bias_boltz_metal(ctx_, Q, K, V, z_bias, d_mask, O, 1, N, N, n_heads_s, hd, n_heads_s, 0);
        dispatch_sigmoid_mul_inplace(ctx_, O, G, static_cast<size_t>(N) * C_s);
        ctx_.linear(N, C_s, C_s, O, w.attn_o_w, &w.attn_o_w16, nullptr, d_s, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
    }

    run_transition(d_s, w.transition_s, d_s, N, C_s, C_s * 4, C_s, /*beta_out=*/1.0f);
}

// ============================================================================
// Buffer Management
// ============================================================================

void BoltzGenEngine::alloc_design_buffers(int M, int N) {
    if (cur_M_ == M && cur_N_ == N) return;
    size_t NN = static_cast<size_t>(N) * N;
    int K_win = M / 32;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    buf_s_inputs_.allocate(static_cast<size_t>(N) * cfg_.token_s * sizeof(float));
    buf_s_trunk_.allocate(static_cast<size_t>(N) * cfg_.token_s * sizeof(float));
    buf_z_trunk_.allocate(NN * cfg_.token_z * sizeof(float));
    buf_rel_pos_.allocate(NN * cfg_.token_z * sizeof(float));
    buf_s_base_.allocate(static_cast<size_t>(N) * cfg_.tfmr_s * sizeof(float));
    buf_dc_q_.allocate(static_cast<size_t>(M) * cfg_.atom_s * sizeof(float));
    buf_dc_c_.allocate(static_cast<size_t>(M) * cfg_.atom_s * sizeof(float));
    buf_atom_enc_bias_.allocate(num_pairs * cfg_.atom_encoder_depth * cfg_.atom_encoder_heads * sizeof(float));
    buf_atom_dec_bias_.allocate(num_pairs * cfg_.atom_decoder_depth * cfg_.atom_decoder_heads * sizeof(float));
    buf_tok_trans_bias_.allocate(NN * cfg_.token_transformer_depth * cfg_.token_transformer_heads * sizeof(float));
    buf_atom_mask_.allocate(static_cast<size_t>(M) * sizeof(float));
    buf_atom_mask_k_.allocate(static_cast<size_t>(K_win) * 128 * sizeof(float));
    buf_tok_mask_.allocate(static_cast<size_t>(N) * sizeof(float));
    buf_pair_mask_.allocate(NN * sizeof(float));
    buf_atom_to_tok_.allocate(static_cast<size_t>(M) * sizeof(int32_t));
    buf_tok_atom_off_.allocate((static_cast<size_t>(N) + 1) * sizeof(int32_t));
    buf_tok_atom_idx_.allocate(static_cast<size_t>(M) * sizeof(int32_t));
    buf_step_r_in_.allocate(static_cast<size_t>(M) * 3 * sizeof(float));
    buf_step_c_noise_.allocate(256);
    buf_step_r_out_.allocate(static_cast<size_t>(M) * 3 * sizeof(float));
    buf_sampler_x_.allocate(static_cast<size_t>(M) * 3 * sizeof(float));

    int n_atom_layers = cfg_.atom_encoder_depth + cfg_.atom_decoder_depth;
    size_t ma_bytes = ((static_cast<size_t>(M) * cfg_.atom_s * sizeof(float) + 255) / 256) * 256;
    buf_atom_cond_slab_.allocate(static_cast<size_t>(n_atom_layers) * 6 * ma_bytes);
    step_batch_cap_ = 1;
    cur_M_ = M;
    cur_N_ = N;
}

void BoltzGenEngine::ensure_step_buffers(int B_samp) {
    if (B_samp <= 0) throw std::runtime_error("BoltzGenEngine: B_samp must be > 0");
    if (B_samp > step_batch_cap_) {
        size_t bytes = static_cast<size_t>(B_samp) * cur_M_ * 3 * sizeof(float);
        buf_step_r_in_.allocate(bytes);
        buf_step_r_out_.allocate(bytes);
        buf_sampler_x_.allocate(bytes);
        step_batch_cap_ = B_samp;
    }
    size_t Bz = static_cast<size_t>(B_samp);
    size_t Mz = static_cast<size_t>(cur_M_);
    size_t Nz = static_cast<size_t>(cur_N_);
    size_t peak_atom = (Bz * Mz * 28ULL * cfg_.atom_s + (Bz + 2ULL) * Nz * cfg_.tfmr_s + 2ULL * Mz * cfg_.atom_s) * sizeof(float);
    size_t peak_tok = (Bz * Mz * cfg_.atom_s + 3ULL * Nz * cfg_.tfmr_s + Bz * Nz * 20ULL * cfg_.tfmr_s) * sizeof(float);
    size_t need = std::max(peak_atom, peak_tok) + 64ULL * 1024 * 1024;
    scratch_.reserve(need);
    if (fast_mode_) {
        f16_scratch_.reserve(std::max<size_t>(64ULL * 1024 * 1024, need / 2));
    }
}

// ============================================================================
// prepare_design (InputEmbedder + RelPos + Recycling Trunk + DiffusionConditioning)
// ============================================================================

void BoltzGenEngine::prepare_design(const BoltzGenHostInputs& in, int recycling_steps, BoltzGenDebugDump* dbg) {
    int M = in.M;
    int N = in.N;
    int S_msa = in.S_msa;
    if (M <= 0 || M % 32 != 0 || N <= 0 || S_msa <= 0) {
        throw std::runtime_error("BoltzGenEngine::prepare_design: invalid M/N/S");
    }
    size_t Mz = static_cast<size_t>(M);
    size_t Nz = static_cast<size_t>(N);
    size_t NN = Nz * Nz;
    size_t SN = static_cast<size_t>(S_msa) * Nz;

    size_t peak_embed_dc = Mz * 7200 * sizeof(float) + NN * 1024 * sizeof(float);
    size_t peak_dte = NN * 3200 * sizeof(float) + Nz * 1024 * sizeof(float);
    size_t peak_msa = NN * 2400 * sizeof(float) + SN * 1200 * sizeof(float);
    size_t peak_tri = NN * (2000 + static_cast<size_t>(std::min(N, 64)) * 8) * sizeof(float);
    size_t scratch_bytes = std::max<size_t>({
        256ULL * 1024 * 1024,
        peak_embed_dc + 64ULL * 1024 * 1024,
        peak_dte + 64ULL * 1024 * 1024,
        peak_msa + 64ULL * 1024 * 1024,
        peak_tri + 64ULL * 1024 * 1024,
    });
    scratch_.reserve(scratch_bytes);
    scratch_.reset();
    if (fast_mode_) {
        f16_scratch_.reserve(std::max<size_t>(128ULL * 1024 * 1024, scratch_bytes / 2));
        f16_scratch_.reset();
    }
    alloc_design_buffers(M, N);

    // Populate persistent shared-memory input buffers
    std::memcpy(buf_atom_mask_.data<float>(), in.atom_pad_mask.data(), Mz * sizeof(float));
    std::memcpy(buf_tok_mask_.data<float>(), in.token_pad_mask.data(), Nz * sizeof(float));
    std::memcpy(buf_atom_to_tok_.data<int32_t>(), in.atom_to_tok_idx.data(), Mz * sizeof(int32_t));
    {
        float* pm = buf_pair_mask_.data<float>();
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                pm[static_cast<size_t>(i) * N + j] = in.token_pad_mask[i] * in.token_pad_mask[j];
    }
    {
        std::vector<int32_t> tok_off(Nz + 1, 0);
        for (int m = 0; m < M; ++m) {
            int t = in.atom_to_tok_idx[m];
            if (t >= 0 && t < N) tok_off[t + 1]++;
        }
        for (int t = 0; t < N; ++t) tok_off[t + 1] += tok_off[t];
        std::vector<int32_t> tok_idx(Mz, -1);
        std::vector<int32_t> cur = tok_off;
        for (int m = 0; m < M; ++m) {
            int t = in.atom_to_tok_idx[m];
            if (t >= 0 && t < N) tok_idx[cur[t]++] = m;
        }
        std::memcpy(buf_tok_atom_off_.data<int32_t>(), tok_off.data(), (Nz + 1) * sizeof(int32_t));
        std::memcpy(buf_tok_atom_idx_.data<int32_t>(), tok_idx.data(), Mz * sizeof(int32_t));
    }

    MetalArenaScope scope(scratch_);
    auto d_s_inputs = buf_slice(buf_s_inputs_);
    auto d_s_trunk = buf_slice(buf_s_trunk_);
    auto d_z_trunk = buf_slice(buf_z_trunk_);
    auto d_rel_pos = buf_slice(buf_rel_pos_);
    auto d_atom_mask = buf_slice(buf_atom_mask_);
    auto d_atom_mask_k = buf_slice(buf_atom_mask_k_);
    auto d_tok_mask = buf_slice(buf_tok_mask_);
    auto d_pair_mask = buf_slice(buf_pair_mask_);
    auto d_atom_to_tok = buf_slice(buf_atom_to_tok_);

    // Batch 1: InputEmbedder + RelPos + z_init + td_a_ij + msa_init
    auto d_s_init = scratch_.alloc<float>(Nz * cfg_.token_s);
    auto d_z_init = scratch_.alloc<float>(NN * cfg_.token_z);
    auto d_td_a_ij = scratch_.alloc<float>(NN * cfg_.token_distance_dim);
    auto d_m_init = scratch_.alloc<float>(SN * cfg_.msa_s);
    auto d_msa_mask = scratch_.alloc<float>(SN);
    std::memcpy(d_msa_mask.ptr<float>(), in.msa_mask.data(), SN * sizeof(float));

    // Step 1: InputEmbedder (flush its own CB so scratch reuse with host memcpy is clean)
    {
        MetalArenaScope es(scratch_);
        InputEmbedderMetalInputs ein{};
        ein.M = M;
        ein.N = N;
        ein.d_atom_feats = scratch_.alloc<float>(Mz * 388);
        ein.d_ref_pos = scratch_.alloc<float>(Mz * 3);
        ein.d_atom_pad_mask = d_atom_mask;
        ein.d_ref_space_uid = scratch_.alloc<int32_t>(Mz);
        ein.d_atom_to_tok_idx = d_atom_to_tok;
        ein.d_res_type = scratch_.alloc<float>(Nz * 33);
        ein.d_profile_del = scratch_.alloc<float>(Nz * 34);
        ein.d_method_feature = scratch_.alloc<int32_t>(Nz);
        ein.d_modified = scratch_.alloc<int32_t>(Nz);
        ein.d_cyclic = scratch_.alloc<float>(Nz);
        ein.d_mol_type = scratch_.alloc<int32_t>(Nz);
        ein.d_design_mask = scratch_.alloc<int32_t>(Nz);
        ein.d_binding_type = scratch_.alloc<int32_t>(Nz);
        ein.d_ss_type = scratch_.alloc<int32_t>(Nz);

        std::memcpy(ein.d_atom_feats.ptr<float>(), in.atom_feats.data(), Mz * 388 * sizeof(float));
        std::memcpy(ein.d_ref_pos.ptr<float>(), in.ref_pos.data(), Mz * 3 * sizeof(float));
        std::memcpy(ein.d_ref_space_uid.ptr<int32_t>(), in.ref_space_uid.data(), Mz * sizeof(int32_t));
        std::memcpy(ein.d_res_type.ptr<float>(), in.res_type.data(), Nz * 33 * sizeof(float));
        std::memcpy(ein.d_profile_del.ptr<float>(), in.profile_del.data(), Nz * 34 * sizeof(float));
        std::memcpy(ein.d_method_feature.ptr<int32_t>(), in.method_feature.data(), Nz * sizeof(int32_t));
        std::memcpy(ein.d_modified.ptr<int32_t>(), in.modified.data(), Nz * sizeof(int32_t));
        std::memcpy(ein.d_cyclic.ptr<float>(), in.cyclic.data(), Nz * sizeof(float));
        std::memcpy(ein.d_mol_type.ptr<int32_t>(), in.mol_type.data(), Nz * sizeof(int32_t));
        std::memcpy(ein.d_design_mask.ptr<int32_t>(), in.design_mask.data(), Nz * sizeof(int32_t));
        std::memcpy(ein.d_binding_type.ptr<int32_t>(), in.binding_type.data(), Nz * sizeof(int32_t));
        std::memcpy(ein.d_ss_type.ptr<int32_t>(), in.ss_type.data(), Nz * sizeof(int32_t));

        ctx_.begin_batch();
        launch_gather_atom_keys_boltz_metal(ctx_, d_atom_mask, d_atom_mask_k, M / 32, M, 1);
        run_input_embedder_metal(ctx_, ein, w_.embedder, cfg_.embedder, d_s_inputs, mode_, scratch_, &f16_scratch_);
        ctx_.commit_and_wait();
    }

    // Step 2 & 3: RelativePositionEncoder + s_init + z_init
    {
        MetalArenaScope rs(scratch_);
        auto d_rp_in = scratch_.alloc<float>(NN * 139);
        float* h_rp = d_rp_in.ptr<float>();
        std::memset(h_rp, 0, NN * 139 * sizeof(float));
        bool any_cyc = false;
        for (float c : in.cyclic) if (c > 0.0f) any_cyc = true;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float* row = h_rp + (static_cast<size_t>(i) * N + j) * 139;
                bool same_ch = (in.feature_asym_id[i] == in.feature_asym_id[j]);
                bool same_res = (in.feature_res_index[i] == in.feature_res_index[j]);
                bool same_ent = (in.entity_id[i] == in.entity_id[j]);

                int dr = in.feature_res_index[i] - in.feature_res_index[j];
                if (any_cyc) {
                    float period = (in.cyclic[j] > 0.0f) ? in.cyclic[j] : 10000.0f;
                    dr = static_cast<int>(std::llround(dr - period * std::nearbyint(static_cast<double>(dr) / period)));
                }
                int r_bin = same_ch ? std::min(std::max(dr + 32, 0), 64) : 65;
                row[r_bin] = 1.0f;

                int dt = in.token_index[i] - in.token_index[j] + 32;
                int t_bin = (same_ch && same_res) ? std::min(std::max(dt, 0), 64) : 65;
                row[66 + t_bin] = 1.0f;

                row[132] = same_ent ? 1.0f : 0.0f;

                int dc = in.sym_id[i] - in.sym_id[j] + 2;
                int c_bin = same_ent ? std::min(std::max(dc, 0), 4) : 5;
                row[133 + c_bin] = 1.0f;
            }
        }

        auto d_z1 = scratch_.alloc<float>(Nz * cfg_.token_z);
        auto d_z2 = scratch_.alloc<float>(Nz * cfg_.token_z);
        auto d_tb = scratch_.alloc<float>(NN);
        auto d_tbt = scratch_.alloc<int32_t>(NN);
        auto d_cc = scratch_.alloc<float>(NN * 5);
        auto d_ct = scratch_.alloc<float>(NN);
        auto d_cc_in = scratch_.alloc<float>(NN * 132);
        auto d_cc_out = scratch_.alloc<float>(NN * cfg_.token_z);
        std::memcpy(d_tb.ptr<float>(), in.token_bonds.data(), NN * sizeof(float));
        std::memcpy(d_tbt.ptr<int32_t>(), in.type_bonds.data(), NN * sizeof(int32_t));
        std::memcpy(d_cc.ptr<float>(), in.contact_conditioning.data(), NN * 5 * sizeof(float));
        std::memcpy(d_ct.ptr<float>(), in.contact_threshold.data(), NN * sizeof(float));

        ctx_.begin_batch();
        ctx_.linear(static_cast<int>(NN), cfg_.token_z, 139, d_rp_in, w_.rel_pos_w, &w_.rel_pos_w16, nullptr, d_rel_pos, PrecisionMode::Exact, nullptr);
        ctx_.linear(N, cfg_.token_s, cfg_.token_s, d_s_inputs, w_.s_init_w, &w_.s_init_w16, nullptr, d_s_init, PrecisionMode::Exact, nullptr);
        ctx_.linear(N, cfg_.token_z, cfg_.token_s, d_s_inputs, w_.z_init_1_w, &w_.z_init_1_w16, nullptr, d_z1, PrecisionMode::Exact, nullptr);
        ctx_.linear(N, cfg_.token_z, cfg_.token_s, d_s_inputs, w_.z_init_2_w, &w_.z_init_2_w16, nullptr, d_z2, PrecisionMode::Exact, nullptr);

        size_t tot_z = NN * cfg_.token_z;
        BgNMParams z_p{N, cfg_.token_z};
        ctx_.dispatch_1d("bg_z_init_outer_sum_kernel", tot_z, 256, {{d_z1, 0}, {d_z2, 1}, {d_z_init, 2}}, &z_p, sizeof(z_p), 3);
        dispatch_add_inplace(ctx_, d_z_init, d_rel_pos, tot_z);
        ctx_.dispatch_1d("bg_add_token_bonds_type_kernel", tot_z, 256,
                         {{d_z_init, 0}, {d_tb, 1}, {w_.token_bonds_w, 2}, {d_tbt, 3}, {w_.token_bonds_type_w, 4}},
                         &z_p, sizeof(z_p), 5);

        BgContactInParams cip{N, cfg_.cutoff_min, cfg_.cutoff_max};
        ctx_.dispatch_1d("bg_build_contact_cond_in_kernel", NN, 256,
                         {{d_cc, 0}, {d_ct, 1}, {w_.cc_fourier_w, 2}, {w_.cc_fourier_b, 3}, {d_cc_in, 4}},
                         &cip, sizeof(cip), 5);
        ctx_.linear(static_cast<int>(NN), cfg_.token_z, 132, d_cc_in, w_.cc_enc_w, &w_.cc_enc_w16, &w_.cc_enc_b, d_cc_out, PrecisionMode::Exact, nullptr);
        ctx_.dispatch_1d("bg_apply_contact_cond_out_kernel", tot_z, 256,
                         {{d_z_init, 0}, {d_cc_out, 1}, {d_cc, 2}, {w_.cc_unspec, 3}, {w_.cc_unsel, 4}},
                         &z_p, sizeof(z_p), 5);
        ctx_.commit_and_wait();
    }

    // Step 4: Precompute TokenDistance a_ij and MSA m_init
    {
        MetalArenaScope ts(scratch_);
        auto d_bb4 = scratch_.alloc<float>(Nz * 12);
        auto d_cc = scratch_.alloc<float>(Nz * 3);
        auto d_td_m = scratch_.alloc<float>(NN);
        auto d_dte_in = scratch_.alloc<float>(4 * NN * 161);
        auto d_dte_out = scratch_.alloc<float>(4 * NN * 128);
        std::memcpy(d_bb4.ptr<float>(), in.bb4_coords.data(), Nz * 12 * sizeof(float));
        std::memcpy(d_cc.ptr<float>(), in.center_coords.data(), Nz * 3 * sizeof(float));
        std::memcpy(d_td_m.ptr<float>(), in.token_distance_mask.data(), NN * sizeof(float));

        auto d_mf = scratch_.alloc<float>(SN * 36);
        auto d_sp = scratch_.alloc<float>(Nz * cfg_.msa_s);
        std::memcpy(d_mf.ptr<float>(), in.msa_feat.data(), SN * 36 * sizeof(float));

        ctx_.begin_batch();
        float gstep = 2.0f / 31.0f;
        float gcoeff = -0.5f / (gstep * gstep);
        BgDistEncParams dep{N, gcoeff};
        ctx_.dispatch_1d("bg_build_dist_tok_enc_in_kernel", 4 * NN, 256,
                         {{d_bb4, 0}, {d_rel_pos, 1}, {w_.td_gauss_offset, 2}, {d_dte_in, 3}}, &dep, sizeof(dep), 4);
        run_transition(d_dte_in, w_.td_dist_trans, d_dte_out, static_cast<int>(4 * NN), 161, 128, 128);
        auto d_td_550 = scratch_.alloc<float>(NN * 550);
        BgNMParams tdp{N, 0};
        ctx_.dispatch_1d("bg_assemble_td_a_in_kernel", NN, 256,
                         {{d_cc, 0}, {d_dte_out, 1}, {d_td_m, 2}, {d_td_550, 3}}, &tdp, sizeof(tdp), 4);
        ctx_.linear(static_cast<int>(NN), cfg_.token_distance_dim, 550, d_td_550, w_.td_a_proj_w, &w_.td_a_proj_w16, nullptr, d_td_a_ij, mode_, &f16_scratch_);

        ctx_.linear(static_cast<int>(SN), cfg_.msa_s, 36, d_mf, w_.msa_proj_w, &w_.msa_proj_w16, nullptr, d_m_init, PrecisionMode::Exact, nullptr);
        ctx_.linear(N, cfg_.msa_s, cfg_.token_s, d_s_inputs, w_.msa_s_proj_w, &w_.msa_s_proj_w16, nullptr, d_sp, PrecisionMode::Exact, nullptr);
        BgOpmParams msa_bp{S_msa, N, cfg_.msa_s};
        ctx_.dispatch_1d("bg_broadcast_add_s_to_msa_kernel", SN * cfg_.msa_s, 256,
                         {{d_m_init, 0}, {d_sp, 1}}, &msa_bp, sizeof(msa_bp), 2);
        ctx_.commit_and_wait();
    }

    if (dbg) {
        dbg->s_inputs.assign(d_s_inputs.ptr<float>(), d_s_inputs.ptr<float>() + Nz * cfg_.token_s);
        dbg->rel_pos.assign(d_rel_pos.ptr<float>(), d_rel_pos.ptr<float>() + NN * cfg_.token_z);
        dbg->z_init.assign(d_z_init.ptr<float>(), d_z_init.ptr<float>() + NN * cfg_.token_z);
        dbg->td_a_ij.assign(d_td_a_ij.ptr<float>(), d_td_a_ij.ptr<float>() + NN * cfg_.token_distance_dim);
    }

    // Step 5: Recycling Trunk (recycling_steps + 1 passes)
    std::memset(d_s_trunk.ptr<float>(), 0, Nz * cfg_.token_s * sizeof(float));
    std::memset(d_z_trunk.ptr<float>(), 0, NN * cfg_.token_z * sizeof(float));

    for (int rec = 0; rec <= recycling_steps; ++rec) {
        ctx_.begin_batch();
        // s = s_init + s_recycle(s_norm(s)), z = z_init + z_recycle(z_norm(z))
        {
            MetalArenaScope rs(scratch_);
            auto d_sn = scratch_.alloc<float>(Nz * cfg_.token_s);
            auto d_zn = scratch_.alloc<float>(NN * cfg_.token_z);
            launch_layernorm_boltz_metal(ctx_, d_s_trunk, w_.s_norm_w, w_.s_norm_b, d_sn, N, cfg_.token_s);
            launch_layernorm_boltz_metal(ctx_, d_z_trunk, w_.z_norm_w, w_.z_norm_b, d_zn, static_cast<int>(NN), cfg_.token_z);
            ctx_.copy(d_s_trunk, d_s_init, Nz * cfg_.token_s * sizeof(float));
            ctx_.copy(d_z_trunk, d_z_init, NN * cfg_.token_z * sizeof(float));
            ctx_.linear(N, cfg_.token_s, cfg_.token_s, d_sn, w_.s_recycle_w, &w_.s_recycle_w16, nullptr, d_s_trunk, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
            ctx_.linear(static_cast<int>(NN), cfg_.token_z, cfg_.token_z, d_zn, w_.z_recycle_w, &w_.z_recycle_w16, nullptr, d_z_trunk, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
        }

        // TokenDistanceModule
        {
            MetalArenaScope ts(scratch_);
            int C_td = cfg_.token_distance_dim;
            auto v_in = scratch_.alloc<float>(NN * C_td);
            auto v_pf = scratch_.alloc<float>(NN * C_td);
            auto z_ln = scratch_.alloc<float>(NN * cfg_.token_z);
            ctx_.copy(v_in, d_td_a_ij, NN * C_td * sizeof(float));
            launch_layernorm_boltz_metal(ctx_, d_z_trunk, w_.td_z_norm_w, w_.td_z_norm_b, z_ln, static_cast<int>(NN), cfg_.token_z);
            ctx_.linear(static_cast<int>(NN), C_td, cfg_.token_z, z_ln, w_.td_z_proj_w, &w_.td_z_proj_w16, nullptr, v_in, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
            ctx_.copy(v_pf, v_in, NN * C_td * sizeof(float));
            for (int l = 0; l < cfg_.token_distance_blocks; ++l) {
                run_pairformer_noseq_layer(v_pf, d_pair_mask, w_.td_layers[l], N, C_td, cfg_.pairwise_head_width, cfg_.pairwise_num_heads);
            }
            size_t tot_v = NN * C_td;
            dispatch_add_inplace(ctx_, v_in, v_pf, tot_v);
            launch_layernorm_boltz_metal(ctx_, v_in, w_.td_v_norm_w, w_.td_v_norm_b, v_pf, static_cast<int>(NN), C_td);
            dispatch_relu_inplace(ctx_, v_pf, tot_v);
            ctx_.linear(static_cast<int>(NN), cfg_.token_z, C_td, v_pf, w_.td_u_proj_w, &w_.td_u_proj_w16, nullptr, d_z_trunk, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
        }

        // MSAModule (4 blocks)
        {
            MetalArenaScope ms(scratch_);
            int C_m = cfg_.msa_s;
            int C_z = cfg_.token_z;
            auto d_z_msa = scratch_.alloc<float>(NN * C_z);
            auto d_m = scratch_.alloc<float>(SN * C_m);
            ctx_.copy(d_z_msa, d_z_trunk, NN * C_z * sizeof(float));
            ctx_.copy(d_m, d_m_init, SN * C_m * sizeof(float));

            for (int l = 0; l < cfg_.msa_blocks; ++l) {
                const auto& ml = w_.msa_layers[l];
                // 1) PairWeightedAveraging
                {
                    MetalArenaScope ps(scratch_);
                    int SN_i = S_msa * N;
                    auto m_ln = scratch_.alloc<float>(static_cast<size_t>(SN_i) * C_m);
                    auto z_ln = scratch_.alloc<float>(NN * C_z);
                    auto v_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);
                    auto g_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);
                    auto b_z = scratch_.alloc<float>(NN * 8);
                    auto w_z = scratch_.alloc<float>(8 * NN);
                    auto o_m = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 256);

                    launch_layernorm_boltz_metal(ctx_, d_m, ml.pwa_norm_m_w, ml.pwa_norm_m_b, m_ln, SN_i, C_m);
                    launch_layernorm_boltz_metal(ctx_, d_z_msa, ml.pwa_norm_z_w, ml.pwa_norm_z_b, z_ln, static_cast<int>(NN), C_z);
                    ctx_.linear(SN_i, 256, C_m, m_ln, ml.pwa_proj_m_w, &ml.pwa_proj_m_w16, nullptr, v_m, mode_, &f16_scratch_);
                    ctx_.linear(SN_i, 256, C_m, m_ln, ml.pwa_proj_g_w, &ml.pwa_proj_g_w16, nullptr, g_m, mode_, &f16_scratch_);
                    ctx_.linear(static_cast<int>(NN), 8, C_z, z_ln, ml.pwa_proj_z_w, &ml.pwa_proj_z_w16, nullptr, b_z, mode_, &f16_scratch_);

                    BgPwaSmParams psm{N, 8, d_pair_mask.valid() ? 1 : 0};
                    ctx_.dispatch_grid("bg_pwa_softmax_kernel", static_cast<uint32_t>(N), 8, 1, 64, 1, 1,
                                       {{b_z, 0}, {d_pair_mask, 1}, {w_z, 2}}, &psm, sizeof(psm), 3, 64 * sizeof(float));
                    BgPwaSumParams psum{S_msa, N, 8, 32};
                    ctx_.dispatch_grid("bg_pwa_weighted_sum_gate_kernel", static_cast<uint32_t>(SN_i), 8, 1, 32, 1, 1,
                                       {{w_z, 0}, {v_m, 1}, {g_m, 2}, {o_m, 3}}, &psum, sizeof(psum), 4);
                    ctx_.linear(SN_i, C_m, 256, o_m, ml.pwa_proj_o_w, &ml.pwa_proj_o_w16, nullptr, d_m, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
                }
                // 2) MSA Transition
                run_transition(d_m, ml.msa_transition, d_m, S_msa * N, C_m, C_m * 4, C_m, /*beta_out=*/1.0f);
                // 3) OuterProductMean
                {
                    MetalArenaScope os(scratch_);
                    int SN_i = S_msa * N;
                    auto m_ln = scratch_.alloc<float>(static_cast<size_t>(SN_i) * C_m);
                    auto pa = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 32);
                    auto pb = scratch_.alloc<float>(static_cast<size_t>(SN_i) * 32);
                    auto z_opm = scratch_.alloc<float>(NN * 1024);

                    launch_layernorm_boltz_metal(ctx_, d_m, ml.opm_norm_w, ml.opm_norm_b, m_ln, SN_i, C_m);
                    ctx_.linear(SN_i, 32, C_m, m_ln, ml.opm_proj_a_w, &ml.opm_proj_a_w16, nullptr, pa, mode_, &f16_scratch_);
                    ctx_.linear(SN_i, 32, C_m, m_ln, ml.opm_proj_b_w, &ml.opm_proj_b_w16, nullptr, pb, mode_, &f16_scratch_);
                    BgOpmParams opm_p{S_msa, N, 32};
                    ctx_.dispatch_1d("bg_opm_mask_mul_kernel", static_cast<size_t>(SN_i) * 32, 256,
                                     {{pa, 0}, {pb, 1}, {d_msa_mask, 2}}, &opm_p, sizeof(opm_p), 3);
                    ctx_.dispatch_grid("bg_opm_compute_kernel", static_cast<uint32_t>(NN), 1, 1, 256, 1, 1,
                                       {{pa, 0}, {pb, 1}, {d_msa_mask, 2}, {z_opm, 3}}, &opm_p, sizeof(opm_p), 4);
                    ctx_.linear(static_cast<int>(NN), C_z, 1024, z_opm, ml.opm_proj_o_w, &ml.opm_proj_o_w16, &ml.opm_proj_o_b, d_z_msa, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
                }
                // 4) PairformerNoSeqLayer
                run_pairformer_noseq_layer(d_z_msa, d_pair_mask, ml.pairformer, N, C_z, cfg_.pairwise_head_width, cfg_.pairwise_num_heads);
            }
            dispatch_add_inplace(ctx_, d_z_trunk, d_z_msa, NN * C_z);
        }
        ctx_.commit_and_wait();

        // PairformerModule (64 blocks): commit every 16 blocks to stay well within macOS command buffer watchdog!
        for (int b0 = 0; b0 < cfg_.pairformer_blocks; b0 += 16) {
            int b1 = std::min(cfg_.pairformer_blocks, b0 + 16);
            ctx_.begin_batch();
            for (int l = b0; l < b1; ++l) {
                run_pairformer_layer(d_s_trunk, d_z_trunk, d_tok_mask, d_pair_mask,
                                     w_.pf_layers[l], N, cfg_.token_s, cfg_.token_z, cfg_.pairformer_heads,
                                     cfg_.pairwise_head_width, cfg_.pairwise_num_heads);
            }
            ctx_.commit_and_wait();
        }
    }

    if (dbg) {
        dbg->s_trunk.assign(d_s_trunk.ptr<float>(), d_s_trunk.ptr<float>() + Nz * cfg_.token_s);
        dbg->z_trunk.assign(d_z_trunk.ptr<float>(), d_z_trunk.ptr<float>() + NN * cfg_.token_z);
    }

    // Step 6: DiffusionConditioning + step-invariant SingleConditioning s_base + AtomEnc/Dec AdaLN precomp
    run_diffusion_conditioning_on_device(in, dbg);
}

// ============================================================================
// DiffusionConditioning + Step-Invariant SingleConditioning + Precomputed AdaLN
// ============================================================================

void BoltzGenEngine::run_diffusion_conditioning_on_device(const BoltzGenHostInputs& in, BoltzGenDebugDump* dbg) {
    MetalArenaScope scope(scratch_);
    int M = cur_M_;
    int N = cur_N_;
    size_t Mz = static_cast<size_t>(M);
    size_t Nz = static_cast<size_t>(N);
    size_t NN = Nz * Nz;
    int K_win = M / 32;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    auto d_s_inputs = buf_slice(buf_s_inputs_);
    auto d_s_trunk = buf_slice(buf_s_trunk_);
    auto d_z_trunk = buf_slice(buf_z_trunk_);
    auto d_rel_pos = buf_slice(buf_rel_pos_);
    auto d_s_base = buf_slice(buf_s_base_);
    auto d_dc_q = buf_slice(buf_dc_q_);
    auto d_dc_c = buf_slice(buf_dc_c_);
    auto d_atom_enc_bias = buf_slice(buf_atom_enc_bias_);
    auto d_atom_dec_bias = buf_slice(buf_atom_dec_bias_);
    auto d_tok_trans_bias = buf_slice(buf_tok_trans_bias_);
    auto d_atom_mask = buf_slice(buf_atom_mask_);
    auto d_atom_to_tok = buf_slice(buf_atom_to_tok_);

    auto d_af = scratch_.alloc<float>(Mz * 388);
    auto d_rp = scratch_.alloc<float>(Mz * 3);
    auto d_uid = scratch_.alloc<int32_t>(Mz);
    std::memcpy(d_af.ptr<float>(), in.atom_feats.data(), Mz * 388 * sizeof(float));
    std::memcpy(d_rp.ptr<float>(), in.ref_pos.data(), Mz * 3 * sizeof(float));
    std::memcpy(d_uid.ptr<int32_t>(), in.ref_space_uid.data(), Mz * sizeof(int32_t));

    ctx_.begin_batch();

    // 1. PairwiseConditioning
    auto d_z_cond = scratch_.alloc<float>(NN * cfg_.token_z);
    {
        MetalArenaScope ps(scratch_);
        auto d_cat = scratch_.alloc<float>(NN * 2 * cfg_.token_z);
        auto d_ln = scratch_.alloc<float>(NN * 2 * cfg_.token_z);
        BgConcatParams cp{static_cast<int32_t>(NN), cfg_.token_z, cfg_.token_z};
        ctx_.dispatch_1d("bg_concat_last_dim_kernel", NN * 2 * cfg_.token_z, 256,
                         {{d_z_trunk, 0}, {d_rel_pos, 1}, {d_cat, 2}}, &cp, sizeof(cp), 3);
        launch_layernorm_boltz_metal(ctx_, d_cat, w_.dc_pw_ln_w, w_.dc_pw_ln_b, d_ln, static_cast<int>(NN), 2 * cfg_.token_z);
        ctx_.linear(static_cast<int>(NN), cfg_.token_z, 2 * cfg_.token_z, d_ln, w_.dc_pw_lin_w, &w_.dc_pw_lin_w16, nullptr, d_z_cond, mode_, &f16_scratch_);
    }
    run_transition(d_z_cond, w_.dc_pw_trans[0], d_z_cond, static_cast<int>(NN), cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, 1.0f);
    run_transition(d_z_cond, w_.dc_pw_trans[1], d_z_cond, static_cast<int>(NN), cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, 1.0f);

    // 2. AtomEncoder(structure_prediction=True) -> d_dc_q, d_dc_c, d_p
    auto d_p = scratch_.alloc<float>(num_pairs * cfg_.atom_z);
    {
        MetalArenaScope as(scratch_);
        ctx_.linear(M, cfg_.atom_s, 388, d_af, w_.dc_ae_embed_w, &w_.dc_ae_embed_w16, &w_.dc_ae_embed_b, d_dc_c, PrecisionMode::Exact, nullptr);
        ctx_.copy(d_dc_q, d_dc_c, Mz * cfg_.atom_s * sizeof(float));

        auto d_s_ln = scratch_.alloc<float>(Nz * cfg_.token_s);
        auto d_s2c = scratch_.alloc<float>(Nz * cfg_.atom_s);
        launch_layernorm_boltz_metal(ctx_, d_s_trunk, w_.dc_ae_s2c_ln_w, w_.dc_ae_s2c_ln_b, d_s_ln, N, cfg_.token_s);
        ctx_.linear(N, cfg_.atom_s, cfg_.token_s, d_s_ln, w_.dc_ae_s2c_lin_w, &w_.dc_ae_s2c_lin_w16, nullptr, d_s2c, PrecisionMode::Exact, nullptr);
        BgBcastTokAtomParams btp{1, M, N, cfg_.atom_s};
        ctx_.dispatch_1d("bg_broadcast_tok_to_atom_add_kernel", Mz * cfg_.atom_s, 256,
                         {{d_dc_c, 0}, {d_s2c, 1}, {d_atom_to_tok, 2}}, &btp, sizeof(btp), 3);

        auto d_z_ln = scratch_.alloc<float>(NN * cfg_.token_z);
        auto d_z2p = scratch_.alloc<float>(NN * cfg_.atom_z);
        launch_layernorm_boltz_metal(ctx_, d_z_cond, w_.dc_ae_z2p_ln_w, w_.dc_ae_z2p_ln_b, d_z_ln, static_cast<int>(NN), cfg_.token_z);
        ctx_.linear(static_cast<int>(NN), cfg_.atom_z, cfg_.token_z, d_z_ln, w_.dc_ae_z2p_lin_w, &w_.dc_ae_z2p_lin_w16, nullptr, d_z2p, PrecisionMode::Exact, nullptr);

        auto d_c_relu = scratch_.alloc<float>(Mz * cfg_.atom_s);
        ctx_.copy(d_c_relu, d_dc_c, Mz * cfg_.atom_s * sizeof(float));
        dispatch_relu_inplace(ctx_, d_c_relu, Mz * cfg_.atom_s);
        auto d_cq = scratch_.alloc<float>(Mz * cfg_.atom_z);
        auto d_ck = scratch_.alloc<float>(Mz * cfg_.atom_z);
        ctx_.linear(M, cfg_.atom_z, cfg_.atom_s, d_c_relu, w_.dc_ae_c2pq_w, &w_.dc_ae_c2pq_w16, nullptr, d_cq, PrecisionMode::Exact, nullptr);
        ctx_.linear(M, cfg_.atom_z, cfg_.atom_s, d_c_relu, w_.dc_ae_c2pk_w, &w_.dc_ae_c2pk_w16, nullptr, d_ck, PrecisionMode::Exact, nullptr);

        BgDcAtomPairParams dap{K_win, M, N, cfg_.atom_z};
        ctx_.dispatch_1d("bg_dc_atom_pair_init_kernel", num_pairs, 256,
                         {{d_rp, 0}, {d_atom_mask, 1}, {d_uid, 2}, {d_atom_to_tok, 3},
                          {w_.dc_ae_pos_w, 4}, {w_.dc_ae_dist_w, 5}, {w_.dc_ae_mask_w, 6},
                          {d_z2p, 7}, {d_cq, 8}, {d_ck, 9}, {d_p, 10}},
                         &dap, sizeof(dap), 11);

        size_t tot_p = num_pairs * cfg_.atom_z;
        auto d_p1 = scratch_.alloc<float>(tot_p);
        auto d_p2 = scratch_.alloc<float>(tot_p);
        ctx_.copy(d_p1, d_p, tot_p * sizeof(float));
        dispatch_relu_inplace(ctx_, d_p1, tot_p);
        ctx_.linear(static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z, d_p1, w_.dc_ae_pmlp1_w, &w_.dc_ae_pmlp1_w16, nullptr, d_p2, mode_, &f16_scratch_, /*act=*/1);
        ctx_.linear(static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z, d_p2, w_.dc_ae_pmlp3_w, &w_.dc_ae_pmlp3_w16, nullptr, d_p1, mode_, &f16_scratch_, /*act=*/1);
        ctx_.linear(static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z, d_p1, w_.dc_ae_pmlp5_w, &w_.dc_ae_pmlp5_w16, nullptr, d_p, mode_, &f16_scratch_, /*act=*/0, /*beta=*/1.0f);
    }

    // 3. Project per-layer attention pair biases
    {
        MetalArenaScope bs(scratch_);
        auto d_p_ln = scratch_.alloc<float>(num_pairs * cfg_.atom_z);
        auto d_sub = scratch_.alloc<float>(num_pairs * cfg_.atom_encoder_heads);
        int tot_enc_h = cfg_.atom_encoder_depth * cfg_.atom_encoder_heads;
        for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
            launch_layernorm_boltz_metal(ctx_, d_p, w_.dc_atom_enc_proj_z[l].ln_w, w_.dc_atom_enc_proj_z[l].ln_b,
                                         d_p_ln, static_cast<int>(num_pairs), cfg_.atom_z);
            ctx_.linear(static_cast<int>(num_pairs), cfg_.atom_encoder_heads, cfg_.atom_z, d_p_ln,
                        w_.dc_atom_enc_proj_z[l].lin_w, &w_.dc_atom_enc_proj_z[l].lin_w16, nullptr, d_sub, mode_, &f16_scratch_);
            BgStridedColsParams scp{num_pairs, cfg_.atom_encoder_heads, tot_enc_h, l * cfg_.atom_encoder_heads};
            ctx_.dispatch_1d("bg_write_strided_cols_kernel", num_pairs * cfg_.atom_encoder_heads, 256,
                             {{d_sub, 0}, {d_atom_enc_bias, 1}}, &scp, sizeof(scp), 2);
        }
        int tot_dec_h = cfg_.atom_decoder_depth * cfg_.atom_decoder_heads;
        for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
            launch_layernorm_boltz_metal(ctx_, d_p, w_.dc_atom_dec_proj_z[l].ln_w, w_.dc_atom_dec_proj_z[l].ln_b,
                                         d_p_ln, static_cast<int>(num_pairs), cfg_.atom_z);
            ctx_.linear(static_cast<int>(num_pairs), cfg_.atom_decoder_heads, cfg_.atom_z, d_p_ln,
                        w_.dc_atom_dec_proj_z[l].lin_w, &w_.dc_atom_dec_proj_z[l].lin_w16, nullptr, d_sub, mode_, &f16_scratch_);
            BgStridedColsParams scp{num_pairs, cfg_.atom_decoder_heads, tot_dec_h, l * cfg_.atom_decoder_heads};
            ctx_.dispatch_1d("bg_write_strided_cols_kernel", num_pairs * cfg_.atom_decoder_heads, 256,
                             {{d_sub, 0}, {d_atom_dec_bias, 1}}, &scp, sizeof(scp), 2);
        }
    }
    {
        MetalArenaScope ts(scratch_);
        auto d_z_ln = scratch_.alloc<float>(NN * cfg_.token_z);
        auto d_sub = scratch_.alloc<float>(NN * cfg_.token_transformer_heads);
        int tot_tok_h = cfg_.token_transformer_depth * cfg_.token_transformer_heads;
        for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
            launch_layernorm_boltz_metal(ctx_, d_z_cond, w_.dc_token_trans_proj_z[l].ln_w, w_.dc_token_trans_proj_z[l].ln_b,
                                         d_z_ln, static_cast<int>(NN), cfg_.token_z);
            ctx_.linear(static_cast<int>(NN), cfg_.token_transformer_heads, cfg_.token_z, d_z_ln,
                        w_.dc_token_trans_proj_z[l].lin_w, &w_.dc_token_trans_proj_z[l].lin_w16, nullptr, d_sub, mode_, &f16_scratch_);
            BgStridedColsParams scp{NN, cfg_.token_transformer_heads, tot_tok_h, l * cfg_.token_transformer_heads};
            ctx_.dispatch_1d("bg_write_strided_cols_kernel", NN * cfg_.token_transformer_heads, 256,
                             {{d_sub, 0}, {d_tok_trans_bias, 1}}, &scp, sizeof(scp), 2);
        }
    }

    // 4. Precompute step-invariant SingleConditioning s_base
    {
        MetalArenaScope ss(scratch_);
        auto d_cat = scratch_.alloc<float>(Nz * cfg_.tfmr_s);
        auto d_ln = scratch_.alloc<float>(Nz * cfg_.tfmr_s);
        BgConcatParams cp{N, cfg_.token_s, cfg_.token_s};
        ctx_.dispatch_1d("bg_concat_last_dim_kernel", Nz * cfg_.tfmr_s, 256,
                         {{d_s_trunk, 0}, {d_s_inputs, 1}, {d_cat, 2}}, &cp, sizeof(cp), 3);
        launch_layernorm_boltz_metal(ctx_, d_cat, w_.sc_norm_w, w_.sc_norm_b, d_ln, N, cfg_.tfmr_s);
        ctx_.linear(N, cfg_.tfmr_s, cfg_.tfmr_s, d_ln, w_.sc_embed_w, &w_.sc_embed_w16, &w_.sc_embed_b, d_s_base, PrecisionMode::Exact, nullptr);
    }

    // 5. Precompute step-invariant AtomEncoder & AtomDecoder AdaLN + out_gate
    {
        MetalArenaScope ac(scratch_);
        size_t ma_elems = Mz * cfg_.atom_s;
        size_t ma_bytes = ((ma_elems * sizeof(float) + 255) / 256) * 256;
        auto d_c_norm = scratch_.alloc<float>(ma_elems);
        auto slab = buf_slice(buf_atom_cond_slab_);
        size_t off = 0;
        auto next_slice = [&]() -> MetalSlice {
            auto s = slab.subslice(off, ma_elems * sizeof(float));
            off += ma_bytes;
            return s;
        };
        auto precompute_layer = [&](const DiffTransformerLayerWeightsMetal& lw) -> PrecomputedLayerCondMetal {
            PrecomputedLayerCondMetal pc;
            pc.attn_scale = next_slice();
            pc.attn_bias = next_slice();
            pc.attn_gate = next_slice();
            pc.trans_scale = next_slice();
            pc.trans_bias = next_slice();
            pc.trans_gate = next_slice();

            launch_layernorm_boltz_metal(ctx_, d_dc_c, lw.adaln.s_norm_w, MetalSlice{}, d_c_norm, M, cfg_.atom_s);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_c_norm, lw.adaln.s_scale_w, &lw.adaln.s_scale_w16, &lw.adaln.s_scale_b, pc.attn_scale, PrecisionMode::Exact, nullptr);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_c_norm, lw.adaln.s_bias_w, &lw.adaln.s_bias_w16, nullptr, pc.attn_bias, PrecisionMode::Exact, nullptr);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_dc_c, lw.out_proj_w, &lw.out_proj_w16, &lw.out_proj_b, pc.attn_gate, PrecisionMode::Exact, nullptr);

            launch_layernorm_boltz_metal(ctx_, d_dc_c, lw.transition.adaln.s_norm_w, MetalSlice{}, d_c_norm, M, cfg_.atom_s);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_c_norm, lw.transition.adaln.s_scale_w, &lw.transition.adaln.s_scale_w16, &lw.transition.adaln.s_scale_b, pc.trans_scale, PrecisionMode::Exact, nullptr);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_c_norm, lw.transition.adaln.s_bias_w, &lw.transition.adaln.s_bias_w16, nullptr, pc.trans_bias, PrecisionMode::Exact, nullptr);
            ctx_.linear(M, cfg_.atom_s, cfg_.atom_s, d_dc_c, lw.transition.out_proj_w, &lw.transition.out_proj_w16, &lw.transition.out_proj_b, pc.trans_gate, PrecisionMode::Exact, nullptr);
            return pc;
        };
        atom_enc_cond_.resize(cfg_.atom_encoder_depth);
        for (int l = 0; l < cfg_.atom_encoder_depth; ++l) atom_enc_cond_[l] = precompute_layer(w_.dm_atom_enc_layers[l]);
        atom_dec_cond_.resize(cfg_.atom_decoder_depth);
        for (int l = 0; l < cfg_.atom_decoder_depth; ++l) atom_dec_cond_[l] = precompute_layer(w_.dm_atom_dec_layers[l]);
    }

    ctx_.commit_and_wait();

    if (dbg) {
        dbg->dc_q.assign(d_dc_q.ptr<float>(), d_dc_q.ptr<float>() + Mz * cfg_.atom_s);
        dbg->dc_c.assign(d_dc_c.ptr<float>(), d_dc_c.ptr<float>() + Mz * cfg_.atom_s);
        dbg->dc_tok_bias.assign(d_tok_trans_bias.ptr<float>(),
                                d_tok_trans_bias.ptr<float>() + NN * cfg_.token_transformer_depth * cfg_.token_transformer_heads);
    }
}

// ============================================================================
// DiffusionModule (score_model) Forward Step (Batched B >= 1)
// ============================================================================

void BoltzGenEngine::run_score_model_on_device(int B_samp) {
    scratch_.reset();
    if (fast_mode_) f16_scratch_.reset();
    MetalArenaScope scope(scratch_);

    int M = cur_M_;
    int N = cur_N_;
    int BM = B_samp * M;
    int BN = B_samp * N;
    int K_win = M / 32;
    int D_a = cfg_.atom_s;
    int D_t = cfg_.tfmr_s;

    auto d_s_base = buf_slice(buf_s_base_);
    auto d_dc_q = buf_slice(buf_dc_q_);
    auto d_dc_c = buf_slice(buf_dc_c_);
    auto d_atom_enc_bias = buf_slice(buf_atom_enc_bias_);
    auto d_atom_dec_bias = buf_slice(buf_atom_dec_bias_);
    auto d_tok_trans_bias = buf_slice(buf_tok_trans_bias_);
    auto d_atom_mask_k = buf_slice(buf_atom_mask_k_);
    auto d_tok_mask = buf_slice(buf_tok_mask_);
    auto d_atom_to_tok = buf_slice(buf_atom_to_tok_);
    auto d_tok_atom_off = buf_slice(buf_tok_atom_off_);
    auto d_tok_atom_idx = buf_slice(buf_tok_atom_idx_);
    auto d_step_r_in = buf_slice(buf_step_r_in_);
    auto d_step_c_noise = buf_slice(buf_step_c_noise_);
    auto d_step_r_out = buf_slice(buf_step_r_out_);

    // 1. SingleConditioning(c_noise, s_base) -> d_s [N, 768]
    auto d_s = scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
    {
        MetalArenaScope fs(scratch_);
        auto d_f = scratch_.alloc<float>(cfg_.dim_fourier);
        auto d_fln = scratch_.alloc<float>(cfg_.dim_fourier);
        auto d_f2s = scratch_.alloc<float>(D_t);
        BgFourierParams fp{cfg_.dim_fourier};
        ctx_.dispatch_1d("bg_fourier_embed_1_kernel", cfg_.dim_fourier, 256,
                         {{d_step_c_noise, 0}, {w_.sc_fourier_w, 1}, {w_.sc_fourier_b, 2}, {d_f, 3}}, &fp, sizeof(fp), 4);
        launch_layernorm_boltz_metal(ctx_, d_f, w_.sc_fourier_ln_w, w_.sc_fourier_ln_b, d_fln, 1, cfg_.dim_fourier);
        ctx_.linear(1, D_t, cfg_.dim_fourier, d_fln, w_.sc_fourier_to_s_w, &w_.sc_fourier_to_s_w16, nullptr, d_f2s, PrecisionMode::Exact, nullptr);
        BgNMParams bp{N, D_t};
        ctx_.dispatch_1d("bg_broadcast_add_vec_to_rows_kernel", static_cast<size_t>(N) * D_t, 256,
                         {{d_s_base, 0}, {d_f2s, 1}, {d_s, 2}}, &bp, sizeof(bp), 3);
    }
    run_transition(d_s, w_.sc_trans[0], d_s, N, D_t, 2 * D_t, D_t, 1.0f);
    run_transition(d_s, w_.sc_trans[1], d_s, N, D_t, 2 * D_t, D_t, 1.0f);

    // 2. AtomAttentionEncoder
    auto d_q = scratch_.alloc<float>(static_cast<size_t>(BM) * D_a);
    if (B_samp == 1) {
        ctx_.copy(d_q, d_dc_q, static_cast<size_t>(M) * D_a * sizeof(float));
    } else {
        size_t stride_q = static_cast<size_t>(M) * D_a;
        BgElemParams tp{static_cast<uint64_t>(B_samp) * stride_q, static_cast<uint64_t>(stride_q)};
        ctx_.dispatch_1d("bg_tile_f32_kernel", static_cast<size_t>(B_samp) * stride_q, 256,
                         {{d_dc_q, 0}, {d_q, 1}}, &tp, sizeof(tp), 2);
    }
    ctx_.linear(BM, D_a, 3, d_step_r_in, w_.dm_r_to_q_w, &w_.dm_r_to_q_w16, nullptr, d_q, PrecisionMode::Exact, nullptr, 0, /*beta=*/1.0f);

    int tot_enc_h = cfg_.atom_encoder_depth * cfg_.atom_encoder_heads;
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
        const PrecomputedLayerCondMetal* pc = fast_mode_ ? &atom_enc_cond_[l] : &atom_enc_cond_[l];
        run_diff_transformer_layer_metal(
            ctx_, d_q, d_dc_c, d_atom_enc_bias, d_atom_mask_k, w_.dm_atom_enc_layers[l],
            K_win, 32, 128, D_a, D_a, cfg_.atom_encoder_heads,
            tot_enc_h, l * cfg_.atom_encoder_heads, /*windowed_atom_keys=*/true,
            mode_, scratch_, &f16_scratch_, B_samp, pc);
    }

    auto d_a = scratch_.alloc<float>(static_cast<size_t>(BN) * D_t);
    {
        MetalArenaScope ps(scratch_);
        auto d_q2a = scratch_.alloc<float>(static_cast<size_t>(BM) * D_t);
        ctx_.linear(BM, D_t, D_a, d_q, w_.dm_atom_to_tok_w, &w_.dm_atom_to_tok_w16, nullptr, d_q2a, mode_, &f16_scratch_, /*act=*/1);
        BgBcastTokAtomParams pool_p{B_samp, M, N, D_t};
        ctx_.dispatch_1d("bg_dm_atom_to_tok_pool_csr_kernel", static_cast<size_t>(BN) * D_t, 256,
                         {{d_q2a, 0}, {d_tok_atom_off, 1}, {d_tok_atom_idx, 2}, {d_a, 3}}, &pool_p, sizeof(pool_p), 4);

        auto d_s_ln = scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
        launch_layernorm_boltz_metal(ctx_, d_s, w_.dm_s_to_a_ln_w, w_.dm_s_to_a_ln_b, d_s_ln, N, D_t);
        if (B_samp == 1) {
            ctx_.linear(N, D_t, D_t, d_s_ln, w_.dm_s_to_a_lin_w, &w_.dm_s_to_a_lin_w16, nullptr, d_a, mode_, &f16_scratch_, 0, /*beta=*/1.0f);
        } else {
            auto d_s2a = scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
            ctx_.linear(N, D_t, D_t, d_s_ln, w_.dm_s_to_a_lin_w, &w_.dm_s_to_a_lin_w16, nullptr, d_s2a, mode_, &f16_scratch_);
            BgElemParams abp{static_cast<uint64_t>(BN) * D_t, static_cast<uint64_t>(N) * D_t};
            ctx_.dispatch_1d("bg_add_bcast_f32_kernel", static_cast<size_t>(BN) * D_t, 256,
                             {{d_a, 0}, {d_s2a, 1}}, &abp, sizeof(abp), 2);
        }
    }

    // 3. 24-layer DiffusionTransformer(dim=768, heads=16)
    int tot_tok_h = cfg_.token_transformer_depth * cfg_.token_transformer_heads;
    for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
        run_diff_transformer_layer_metal(
            ctx_, d_a, d_s, d_tok_trans_bias, d_tok_mask, w_.dm_token_layers[l],
            1, N, N, D_t, D_t, cfg_.token_transformer_heads,
            tot_tok_h, l * cfg_.token_transformer_heads, /*windowed_atom_keys=*/false,
            mode_, scratch_, &f16_scratch_, B_samp, nullptr);
    }

    // 4. a_norm -> AtomAttentionDecoder
    {
        MetalArenaScope ds(scratch_);
        auto d_a_ln = scratch_.alloc<float>(static_cast<size_t>(BN) * D_t);
        auto d_a2q = scratch_.alloc<float>(static_cast<size_t>(BN) * D_a);
        launch_layernorm_boltz_metal(ctx_, d_a, w_.dm_a_norm_w, w_.dm_a_norm_b, d_a_ln, BN, D_t);
        ctx_.linear(BN, D_a, D_t, d_a_ln, w_.dm_a_to_q_w, &w_.dm_a_to_q_w16, nullptr, d_a2q, mode_, &f16_scratch_);
        BgBcastTokAtomParams btp{B_samp, M, N, D_a};
        ctx_.dispatch_1d("bg_broadcast_tok_to_atom_add_kernel", static_cast<size_t>(BM) * D_a, 256,
                         {{d_q, 0}, {d_a2q, 1}, {d_atom_to_tok, 2}}, &btp, sizeof(btp), 3);
    }

    int tot_dec_h = cfg_.atom_decoder_depth * cfg_.atom_decoder_heads;
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
        run_diff_transformer_layer_metal(
            ctx_, d_q, d_dc_c, d_atom_dec_bias, d_atom_mask_k, w_.dm_atom_dec_layers[l],
            K_win, 32, 128, D_a, D_a, cfg_.atom_decoder_heads,
            tot_dec_h, l * cfg_.atom_decoder_heads, /*windowed_atom_keys=*/true,
            mode_, scratch_, &f16_scratch_, B_samp, &atom_dec_cond_[l]);
    }

    auto d_q_ln = scratch_.alloc<float>(static_cast<size_t>(BM) * D_a);
    launch_layernorm_boltz_metal(ctx_, d_q, w_.dm_pos_ln_w, w_.dm_pos_ln_b, d_q_ln, BM, D_a);
    ctx_.linear(BM, 3, D_a, d_q_ln, w_.dm_pos_lin_w, &w_.dm_pos_lin_w16, nullptr, d_step_r_out, PrecisionMode::Exact, nullptr);
}

// ============================================================================
// Public Denoising & EDM Sampling APIs
// ============================================================================

std::vector<float> BoltzGenEngine::build_sigma_schedule(const BoltzGenSamplerParams& p) {
    int n = p.num_sampling_steps;
    if (n <= 0) throw std::runtime_error("build_sigma_schedule: num_sampling_steps must be > 0");
    std::vector<double> t(n);
    if (p.dilated_schedule) {
        double start = p.time_dilation_start;
        double end = p.time_dilation_end;
        double dilation = p.time_dilation;
        double x = end - start;
        double l = start;
        double u = 1.0 - end;
        if (l + u <= 0.0 || dilation <= 0.0 || (dilation - 1.0) * x > l + u) {
            throw std::runtime_error("build_sigma_schedule: invalid dilation parameters");
        }
        double inv_dilation = 1.0 / dilation;
        double ratio = (l + u + (1.0 - dilation) * x) / (l + u);
        double inv_ratio = 1.0 / ratio;
        double lprime = l * ratio;
        double xprime = x * dilation;
        for (int i = 0; i < n; ++i) {
            double ts = (n > 1) ? static_cast<double>(i) / (n - 1) : 0.0;
            if (ts < lprime) t[i] = ts * inv_ratio;
            else if (ts < lprime + xprime) t[i] = (ts - lprime) * inv_dilation + l;
            else t[i] = (ts - (lprime + xprime)) * inv_ratio + l + x;
        }
    } else {
        for (int i = 0; i < n; ++i) t[i] = (n > 1) ? static_cast<double>(i) / (n - 1) : 0.0;
    }

    double inv_rho = 1.0 / p.rho;
    double smax_r = std::pow(static_cast<double>(p.sigma_max), inv_rho);
    double smin_r = std::pow(static_cast<double>(p.sigma_min), inv_rho);
    std::vector<float> sigmas(n + 1);
    for (int i = 0; i < n; ++i) {
        double sig = std::pow(smax_r + t[i] * (smin_r - smax_r), static_cast<double>(p.rho));
        sigmas[i] = static_cast<float>(sig * p.sigma_data);
    }
    sigmas[n] = 0.0f;
    return sigmas;
}

void BoltzGenEngine::denoise_step(const float* h_r_noisy, float sigma, bool use_cuda_graph,
                                  std::vector<float>& out_x_denoised,
                                  std::vector<float>* out_r_update) {
    denoise_step_batched(1, h_r_noisy, sigma, use_cuda_graph, out_x_denoised, out_r_update);
}

void BoltzGenEngine::denoise_step_batched(int B_samp, const float* h_r_noisy, float sigma, bool /*use_cuda_graph*/,
                                          std::vector<float>& out_x_denoised,
                                          std::vector<float>* out_r_update) {
    if (cur_M_ <= 0) throw std::runtime_error("BoltzGenEngine::denoise_step_batched: call prepare_design() first");
    ensure_step_buffers(B_samp);
    int M = cur_M_;
    size_t n_floats = static_cast<size_t>(B_samp) * M * 3;
    double sd = cfg_.sigma_data;
    double sig = sigma;
    double denom = sig * sig + sd * sd;
    float c_skip = static_cast<float>((sd * sd) / denom);
    float c_out = static_cast<float>((sig * sd) / std::sqrt(denom));
    float c_in = static_cast<float>(1.0 / std::sqrt(denom));
    float c_noise = static_cast<float>(0.25 * std::log(sig / sd));

    float* r_in_ptr = buf_step_r_in_.data<float>();
    for (size_t i = 0; i < n_floats; ++i) r_in_ptr[i] = h_r_noisy[i] * c_in;
    buf_step_c_noise_.data<float>()[0] = c_noise;

    ctx_.begin_batch();
    run_score_model_on_device(B_samp);
    ctx_.commit_and_wait();

    const float* r_upd_ptr = buf_step_r_out_.data<float>();
    out_x_denoised.resize(n_floats);
    for (size_t i = 0; i < n_floats; ++i) {
        out_x_denoised[i] = c_skip * h_r_noisy[i] + c_out * r_upd_ptr[i];
    }
    if (out_r_update) {
        out_r_update->assign(r_upd_ptr, r_upd_ptr + n_floats);
    }
}

void BoltzGenEngine::sample_trajectory(const BoltzGenSamplerParams& params, uint64_t seed,
                                       bool use_cuda_graph, std::vector<float>& out_coords) {
    sample_trajectories_batched(1, params, seed, use_cuda_graph, out_coords);
}

void BoltzGenEngine::sample_trajectories_batched(int B_samp, const BoltzGenSamplerParams& params, uint64_t seed,
                                                 bool /*use_cuda_graph*/, std::vector<float>& out_coords) {
    if (cur_M_ <= 0) throw std::runtime_error("BoltzGenEngine::sample_trajectories_batched: call prepare_design() first");
    if (B_samp <= 0) throw std::runtime_error("BoltzGenEngine::sample_trajectories_batched: B_samp must be > 0");
    ensure_step_buffers(B_samp);

    int M = cur_M_;
    size_t n_floats = static_cast<size_t>(B_samp) * M * 3;
    auto sigmas = build_sigma_schedule(params);
    int n_steps = params.num_sampling_steps;
    double sd = cfg_.sigma_data;

    auto d_sampler_x = buf_slice(buf_sampler_x_);
    auto d_step_r_in = buf_slice(buf_step_r_in_);
    auto d_step_c_noise = buf_slice(buf_step_c_noise_);
    auto d_step_r_out = buf_slice(buf_step_r_out_);
    auto d_atom_mask = buf_slice(buf_atom_mask_);

    ctx_.begin_batch();
    BgEdmInitParams ip{B_samp, M, sigmas[0], seed};
    ctx_.dispatch_1d("bg_edm_init_noise_kernel", static_cast<size_t>(B_samp) * M, 256,
                     {{d_sampler_x, 0}}, &ip, sizeof(ip), 1);
    ctx_.commit_and_wait();

    // Flush every 4 steps so command buffers stay well below macOS GPU watchdog while minimizing syncs
    constexpr int kFlushEvery = 4;
    for (int step = 0; step < n_steps; ++step) {
        if (step % kFlushEvery == 0) ctx_.begin_batch();

        float sigma_tm = sigmas[step];
        float sigma_t = sigmas[step + 1];
        float gamma = (sigma_t > params.gamma_min) ? params.gamma_0 : 0.0f;
        float t_hat = sigma_tm * (1.0f + gamma);
        double ns = static_cast<double>(params.noise_scale);
        double noise_var = ns * ns * std::max(0.0, static_cast<double>(t_hat) * t_hat - static_cast<double>(sigma_tm) * sigma_tm);
        float noise_std = static_cast<float>(ns * std::sqrt(noise_var));

        double sig = static_cast<double>(t_hat);
        double denom = sig * sig + sd * sd;
        float c_skip = static_cast<float>((sd * sd) / denom);
        float c_out = static_cast<float>((sig * sd) / std::sqrt(denom));
        float c_in = static_cast<float>(1.0 / std::sqrt(denom));
        float c_noise = static_cast<float>(0.25 * std::log(sig / sd));
        float coeff = params.step_scale * (sigma_t - t_hat) / t_hat;

        BgEdmPreParams pre_p{M, static_cast<uint32_t>(step), seed, noise_std, c_in, c_noise,
                             params.coordinate_augmentation ? 1 : 0};
        ctx_.dispatch_grid("bg_edm_pre_step_kernel", static_cast<uint32_t>(B_samp), 1, 1, 256, 1, 1,
                           {{d_sampler_x, 0}, {d_step_r_in, 1}, {d_step_c_noise, 2}, {d_atom_mask, 3}},
                           &pre_p, sizeof(pre_p), 4);

        run_score_model_on_device(B_samp);

        BgEdmPostParams post_p{M, c_skip, c_out, coeff, params.alignment_reverse_diff ? 1 : 0};
        ctx_.dispatch_grid("bg_edm_post_step_kabsch_euler_kernel", static_cast<uint32_t>(B_samp), 1, 1, 256, 1, 1,
                           {{d_sampler_x, 0}, {d_step_r_out, 1}, {d_atom_mask, 2}},
                           &post_p, sizeof(post_p), 3);

        if ((step + 1) % kFlushEvery == 0 || step + 1 == n_steps) {
            ctx_.commit_and_wait();
        }
    }

    const float* x_ptr = buf_sampler_x_.data<float>();
    out_coords.assign(x_ptr, x_ptr + n_floats);
}

}  // namespace boltzgen
}  // namespace vprot
