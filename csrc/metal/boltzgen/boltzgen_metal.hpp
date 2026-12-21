#pragma once

#include "boltz_embedder_metal.hpp"
#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace boltzgen {

struct BoltzGenConfig {
    InputEmbedderConfig embedder;
    int token_s = 384;
    int token_z = 128;
    int atom_s = 128;
    int atom_z = 16;
    int msa_s = 64;
    int msa_blocks = 4;
    int token_distance_dim = 64;
    int token_distance_blocks = 2;
    int pairformer_blocks = 64;
    int pairformer_heads = 16;
    int pairwise_head_width = 32;
    int pairwise_num_heads = 4;
    int tfmr_s = 768;
    int dim_fourier = 256;
    int atom_encoder_depth = 3;
    int atom_encoder_heads = 4;
    int token_transformer_depth = 24;
    int token_transformer_heads = 16;
    int atom_decoder_depth = 3;
    int atom_decoder_heads = 4;
    float sigma_data = 16.0f;
    float cutoff_min = 4.0f;
    float cutoff_max = 20.0f;

    BoltzGenConfig() {
        embedder.atom_encoder_depth = 3;
        embedder.atom_encoder_heads = 4;
        embedder.add_method_conditioning = true;
        embedder.add_modified_flag = true;
        embedder.add_cyclic_flag = true;
        embedder.add_mol_type_feat = true;
        embedder.add_design_mask_flag = true;
        embedder.add_binding_specification = true;
        embedder.add_ss_specification = true;
    }
};

struct BoltzGenHostInputs {
    int M = 0;
    int N = 0;
    int S_msa = 1;

    std::vector<float> atom_feats;
    std::vector<float> ref_pos;
    std::vector<float> atom_pad_mask;
    std::vector<int32_t> ref_space_uid;
    std::vector<int32_t> atom_to_tok_idx;
    std::vector<float> res_type;
    std::vector<float> profile_del;
    std::vector<int32_t> method_feature;
    std::vector<int32_t> modified;
    std::vector<float> cyclic;
    std::vector<int32_t> mol_type;
    std::vector<int32_t> design_mask;
    std::vector<int32_t> binding_type;
    std::vector<int32_t> ss_type;

    std::vector<float> token_pad_mask;
    std::vector<int32_t> feature_asym_id;
    std::vector<int32_t> feature_res_index;
    std::vector<int32_t> entity_id;
    std::vector<int32_t> token_index;
    std::vector<int32_t> sym_id;
    std::vector<float> token_bonds;
    std::vector<int32_t> type_bonds;
    std::vector<float> contact_conditioning;
    std::vector<float> contact_threshold;
    std::vector<float> token_distance_mask;
    std::vector<float> center_coords;
    std::vector<float> bb4_coords;
    std::vector<float> msa_feat;
    std::vector<float> msa_mask;
};

struct BoltzGenSamplerParams {
    int num_sampling_steps = 500;
    float sigma_min = 0.0004f;
    float sigma_max = 160.0f;
    float sigma_data = 16.0f;
    float rho = 7.0f;
    float gamma_0 = 0.8f;
    float gamma_min = 1.0f;
    float noise_scale = 0.95f;
    float step_scale = 1.8f;
    bool dilated_schedule = true;
    float time_dilation = 2.667f;
    float time_dilation_start = 0.6f;
    float time_dilation_end = 0.8f;
    bool coordinate_augmentation = true;
    bool alignment_reverse_diff = true;
};

struct BoltzGenDebugDump {
    std::vector<float> s_inputs;
    std::vector<float> z_init;
    std::vector<float> rel_pos;
    std::vector<float> td_a_ij;
    std::vector<float> s_trunk;
    std::vector<float> z_trunk;
    std::vector<float> dc_q;
    std::vector<float> dc_c;
    std::vector<float> dc_tok_bias;
    std::vector<float> r_update;
    std::vector<float> x_denoised;
};

class BoltzGenEngine {
public:
    BoltzGenEngine();
    ~BoltzGenEngine();

    BoltzGenEngine(const BoltzGenEngine&) = delete;
    BoltzGenEngine& operator=(const BoltzGenEngine&) = delete;

    void load_weights(const std::string& cudw_path, const BoltzGenConfig& cfg = BoltzGenConfig{},
                      bool fast_mode = true);

    bool fast_mode() const { return fast_mode_; }

    void prepare_design(const BoltzGenHostInputs& in, int recycling_steps = 3,
                        BoltzGenDebugDump* dbg = nullptr);

    void denoise_step(const float* h_r_noisy, float sigma, bool use_cuda_graph,
                      std::vector<float>& out_x_denoised,
                      std::vector<float>* out_r_update = nullptr);

    void denoise_step_batched(int B_samp, const float* h_r_noisy, float sigma, bool use_cuda_graph,
                              std::vector<float>& out_x_denoised,
                              std::vector<float>* out_r_update = nullptr);

    void sample_trajectory(const BoltzGenSamplerParams& params, uint64_t seed,
                           bool use_cuda_graph, std::vector<float>& out_coords);

    void sample_trajectories_batched(int B_samp, const BoltzGenSamplerParams& params, uint64_t seed,
                                     bool use_cuda_graph, std::vector<float>& out_coords);

    static std::vector<float> build_sigma_schedule(const BoltzGenSamplerParams& params);

    metal::MetalMemStats vmm_stats() const { return scratch_.stats(); }
    size_t trim_scratch() {
        scratch_.reset();
        f16_scratch_.reset();
        return scratch_.trim_physical(0) + f16_scratch_.trim_physical(0);
    }
    std::string device_name() const { return ctx_.device_name(); }

private:
    struct TransitionW {
        metal::MetalSlice norm_w, norm_b;
        metal::MetalSlice fc1_w, fc1_w16;
        metal::MetalSlice fc2_w, fc2_w16;
        metal::MetalSlice fc3_w, fc3_w16;
    };

    struct TriMulW {
        metal::MetalSlice norm_in_w, norm_in_b;
        metal::MetalSlice p_in_w, p_in_w16;
        metal::MetalSlice g_in_w, g_in_w16;
        metal::MetalSlice norm_out_w, norm_out_b;
        metal::MetalSlice p_out_w, p_out_w16;
        metal::MetalSlice g_out_w, g_out_w16;
    };

    struct TriAttnW {
        metal::MetalSlice ln_w, ln_b;
        metal::MetalSlice bias_w, bias_w16;
        metal::MetalSlice q_w, q_w16;
        metal::MetalSlice k_w, k_w16;
        metal::MetalSlice v_w, v_w16;
        metal::MetalSlice g_w, g_w16;
        metal::MetalSlice o_w, o_w16;
    };

    struct PairformerNoSeqW {
        TriMulW tri_mul_out;
        TriMulW tri_mul_in;
        TriAttnW tri_att_start;
        TriAttnW tri_att_end;
        TransitionW transition_z;
    };

    struct PairformerLayerW {
        PairformerNoSeqW pair;
        metal::MetalSlice pre_norm_s_w, pre_norm_s_b;
        metal::MetalSlice attn_q_w, attn_q_w16, attn_q_b;
        metal::MetalSlice attn_k_w, attn_k_w16;
        metal::MetalSlice attn_v_w, attn_v_w16;
        metal::MetalSlice attn_g_w, attn_g_w16;
        metal::MetalSlice attn_o_w, attn_o_w16;
        metal::MetalSlice attn_z_ln_w, attn_z_ln_b;
        metal::MetalSlice attn_z_w, attn_z_w16;
        TransitionW transition_s;
    };

    struct MSALayerW {
        TransitionW msa_transition;
        metal::MetalSlice pwa_norm_m_w, pwa_norm_m_b;
        metal::MetalSlice pwa_norm_z_w, pwa_norm_z_b;
        metal::MetalSlice pwa_proj_m_w, pwa_proj_m_w16;
        metal::MetalSlice pwa_proj_g_w, pwa_proj_g_w16;
        metal::MetalSlice pwa_proj_z_w, pwa_proj_z_w16;
        metal::MetalSlice pwa_proj_o_w, pwa_proj_o_w16;
        metal::MetalSlice opm_norm_w, opm_norm_b;
        metal::MetalSlice opm_proj_a_w, opm_proj_a_w16;
        metal::MetalSlice opm_proj_b_w, opm_proj_b_w16;
        metal::MetalSlice opm_proj_o_w, opm_proj_o_w16, opm_proj_o_b;
        PairformerNoSeqW pairformer;
    };

    struct ProjLNW {
        metal::MetalSlice ln_w, ln_b;
        metal::MetalSlice lin_w, lin_w16;
    };

    struct Weights {
        InputEmbedderWeightsMetal embedder;
        metal::MetalSlice s_init_w, s_init_w16;
        metal::MetalSlice z_init_1_w, z_init_1_w16;
        metal::MetalSlice z_init_2_w, z_init_2_w16;
        metal::MetalSlice rel_pos_w, rel_pos_w16;
        metal::MetalSlice token_bonds_w, token_bonds_type_w;
        metal::MetalSlice cc_unspec, cc_unsel, cc_fourier_w, cc_fourier_b;
        metal::MetalSlice cc_enc_w, cc_enc_w16, cc_enc_b;
        metal::MetalSlice s_norm_w, s_norm_b, s_recycle_w, s_recycle_w16;
        metal::MetalSlice z_norm_w, z_norm_b, z_recycle_w, z_recycle_w16;

        metal::MetalSlice td_z_norm_w, td_z_norm_b, td_v_norm_w, td_v_norm_b;
        metal::MetalSlice td_z_proj_w, td_z_proj_w16;
        metal::MetalSlice td_a_proj_w, td_a_proj_w16;
        metal::MetalSlice td_u_proj_w, td_u_proj_w16;
        metal::MetalSlice td_gauss_offset;
        TransitionW td_dist_trans;
        std::vector<PairformerNoSeqW> td_layers;

        metal::MetalSlice msa_s_proj_w, msa_s_proj_w16;
        metal::MetalSlice msa_proj_w, msa_proj_w16;
        std::vector<MSALayerW> msa_layers;

        std::vector<PairformerLayerW> pf_layers;

        metal::MetalSlice dc_pw_ln_w, dc_pw_ln_b, dc_pw_lin_w, dc_pw_lin_w16;
        TransitionW dc_pw_trans[2];
        metal::MetalSlice dc_ae_embed_w, dc_ae_embed_w16, dc_ae_embed_b;
        metal::MetalSlice dc_ae_pos_w, dc_ae_dist_w, dc_ae_mask_w;
        metal::MetalSlice dc_ae_s2c_ln_w, dc_ae_s2c_ln_b, dc_ae_s2c_lin_w, dc_ae_s2c_lin_w16;
        metal::MetalSlice dc_ae_z2p_ln_w, dc_ae_z2p_ln_b, dc_ae_z2p_lin_w, dc_ae_z2p_lin_w16;
        metal::MetalSlice dc_ae_c2pk_w, dc_ae_c2pk_w16, dc_ae_c2pq_w, dc_ae_c2pq_w16;
        metal::MetalSlice dc_ae_pmlp1_w, dc_ae_pmlp1_w16;
        metal::MetalSlice dc_ae_pmlp3_w, dc_ae_pmlp3_w16;
        metal::MetalSlice dc_ae_pmlp5_w, dc_ae_pmlp5_w16;
        std::vector<ProjLNW> dc_atom_enc_proj_z;
        std::vector<ProjLNW> dc_atom_dec_proj_z;
        std::vector<ProjLNW> dc_token_trans_proj_z;

        metal::MetalSlice sc_norm_w, sc_norm_b, sc_embed_w, sc_embed_w16, sc_embed_b;
        metal::MetalSlice sc_fourier_w, sc_fourier_b, sc_fourier_ln_w, sc_fourier_ln_b;
        metal::MetalSlice sc_fourier_to_s_w, sc_fourier_to_s_w16;
        TransitionW sc_trans[2];
        metal::MetalSlice dm_r_to_q_w, dm_r_to_q_w16;
        std::vector<DiffTransformerLayerWeightsMetal> dm_atom_enc_layers;
        metal::MetalSlice dm_atom_to_tok_w, dm_atom_to_tok_w16;
        metal::MetalSlice dm_s_to_a_ln_w, dm_s_to_a_ln_b, dm_s_to_a_lin_w, dm_s_to_a_lin_w16;
        std::vector<DiffTransformerLayerWeightsMetal> dm_token_layers;
        metal::MetalSlice dm_a_norm_w, dm_a_norm_b;
        metal::MetalSlice dm_a_to_q_w, dm_a_to_q_w16;
        std::vector<DiffTransformerLayerWeightsMetal> dm_atom_dec_layers;
        metal::MetalSlice dm_pos_ln_w, dm_pos_ln_b, dm_pos_lin_w, dm_pos_lin_w16;
    };

    static metal::MetalSlice buf_slice(const metal::MetalBuffer& b) {
        return metal::MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
    }

    void run_transition(const metal::MetalSlice& X, const TransitionW& w, const metal::MetalSlice& Y,
                        int rows, int D, int H, int D_out, float beta_out = 0.0f);
    void run_trimul_resadd(const metal::MetalSlice& d_z, const metal::MetalSlice& d_mask,
                           const TriMulW& w, int N, int C, bool outgoing);
    void run_triattn_resadd(const metal::MetalSlice& d_z, const metal::MetalSlice& d_mask,
                            const TriAttnW& w, int N, int C, int hd, int H, bool starting);
    void run_pairformer_noseq_layer(const metal::MetalSlice& d_z, const metal::MetalSlice& d_pair_mask,
                                    const PairformerNoSeqW& w, int N, int C, int tri_hd, int tri_h);
    void run_pairformer_layer(const metal::MetalSlice& d_s, const metal::MetalSlice& d_z,
                              const metal::MetalSlice& d_mask, const metal::MetalSlice& d_pair_mask,
                              const PairformerLayerW& w, int N, int C_s, int C_z, int n_heads_s,
                              int tri_hd, int tri_h);

    void alloc_design_buffers(int M, int N);
    void ensure_step_buffers(int B_samp);
    void run_diffusion_conditioning_on_device(const BoltzGenHostInputs& in, BoltzGenDebugDump* dbg);
    void run_score_model_on_device(int B_samp);

    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    bool fast_mode_ = true;
    metal::PrecisionMode mode_ = metal::PrecisionMode::Fast;
    BoltzGenConfig cfg_;
    Weights w_;
    metal::MetalArena scratch_;
    metal::MetalArena f16_scratch_;

    int cur_M_ = 0;
    int cur_N_ = 0;
    int step_batch_cap_ = 0;

    metal::MetalBuffer buf_s_inputs_;
    metal::MetalBuffer buf_s_trunk_;
    metal::MetalBuffer buf_z_trunk_;
    metal::MetalBuffer buf_rel_pos_;
    metal::MetalBuffer buf_s_base_;
    metal::MetalBuffer buf_dc_q_;
    metal::MetalBuffer buf_dc_c_;
    metal::MetalBuffer buf_atom_enc_bias_;
    metal::MetalBuffer buf_atom_dec_bias_;
    metal::MetalBuffer buf_tok_trans_bias_;
    metal::MetalBuffer buf_atom_mask_;
    metal::MetalBuffer buf_atom_mask_k_;
    metal::MetalBuffer buf_tok_mask_;
    metal::MetalBuffer buf_pair_mask_;
    metal::MetalBuffer buf_atom_to_tok_;
    metal::MetalBuffer buf_tok_atom_off_;
    metal::MetalBuffer buf_tok_atom_idx_;
    metal::MetalBuffer buf_step_r_in_;
    metal::MetalBuffer buf_step_c_noise_;
    metal::MetalBuffer buf_step_r_out_;
    metal::MetalBuffer buf_sampler_x_;
    metal::MetalBuffer buf_atom_cond_slab_;

    std::vector<PrecomputedLayerCondMetal> atom_enc_cond_;
    std::vector<PrecomputedLayerCondMetal> atom_dec_cond_;
};

}  // namespace boltzgen
}  // namespace vprot
