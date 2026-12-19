#pragma once

#include "boltz_embedder.cuh"
#include "boltz_ops.cuh"
#include "fused_transition.cuh"
#include "fused_trimul.cuh"
#include "graph_pool.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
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

struct TransitionWeights {
    const float *norm_w, *norm_b;
    const float *fc1_w, *fc2_w, *fc3_w;
};

struct TriMulWeights {
    const float *norm_in_w, *norm_in_b;
    const float *p_in_w, *g_in_w;
    const float *norm_out_w, *norm_out_b;
    const float *p_out_w, *g_out_w;
};

struct TriAttnWeights {
    const float *ln_w, *ln_b;
    const float *bias_w; // [H, C]
    const float *q_w, *k_w, *v_w, *g_w, *o_w;
};

struct PairformerNoSeqLayerWeights {
    TriMulWeights tri_mul_out;
    TriMulWeights tri_mul_in;
    TriAttnWeights tri_att_start;
    TriAttnWeights tri_att_end;
    TransitionWeights transition_z;
};

struct PairformerLayerWeights {
    PairformerNoSeqLayerWeights pair;
    const float *pre_norm_s_w, *pre_norm_s_b;
    const float *attn_q_w, *attn_q_b, *attn_k_w, *attn_v_w, *attn_g_w, *attn_o_w;
    const float *attn_z_ln_w, *attn_z_ln_b, *attn_z_w;
    TransitionWeights transition_s;
};

struct MSALayerWeights {
    TransitionWeights msa_transition;
    const float *pwa_norm_m_w, *pwa_norm_m_b;
    const float *pwa_norm_z_w, *pwa_norm_z_b;
    const float *pwa_proj_m_w, *pwa_proj_g_w, *pwa_proj_z_w, *pwa_proj_o_w;
    const float *opm_norm_w, *opm_norm_b;
    const float *opm_proj_a_w, *opm_proj_b_w, *opm_proj_o_w, *opm_proj_o_b;
    PairformerNoSeqLayerWeights pairformer;
};

struct ProjLNWeights {
    const float *ln_w, *ln_b, *lin_w;
};

struct BoltzGenWeights {
    InputEmbedderWeights embedder;

    // Trunk init & recycle
    const float *s_init_w;
    const float *z_init_1_w, *z_init_2_w;
    const float *rel_pos_w;
    const float *token_bonds_w, *token_bonds_type_w;
    const float *cc_unspec, *cc_unsel, *cc_fourier_w, *cc_fourier_b, *cc_enc_w, *cc_enc_b;
    const float *s_norm_w, *s_norm_b, *s_recycle_w;
    const float *z_norm_w, *z_norm_b, *z_recycle_w;

    // TokenDistanceModule
    const float *td_z_norm_w, *td_z_norm_b, *td_v_norm_w, *td_v_norm_b;
    const float *td_z_proj_w, *td_a_proj_w, *td_u_proj_w;
    const float *td_gauss_offset;
    TransitionWeights td_dist_trans;
    std::vector<PairformerNoSeqLayerWeights> td_layers;

    // MSAModule
    const float *msa_s_proj_w, *msa_proj_w;
    std::vector<MSALayerWeights> msa_layers;

    // PairformerModule (64 blocks)
    std::vector<PairformerLayerWeights> pf_layers;

    // DiffusionConditioning
    const float *dc_pw_ln_w, *dc_pw_ln_b, *dc_pw_lin_w;
    TransitionWeights dc_pw_trans[2];
    const float *dc_ae_embed_w, *dc_ae_embed_b;
    const float *dc_ae_pos_w, *dc_ae_dist_w, *dc_ae_mask_w;
    const float *dc_ae_s2c_ln_w, *dc_ae_s2c_ln_b, *dc_ae_s2c_lin_w;
    const float *dc_ae_z2p_ln_w, *dc_ae_z2p_ln_b, *dc_ae_z2p_lin_w;
    const float *dc_ae_c2pk_w, *dc_ae_c2pq_w;
    const float *dc_ae_pmlp1_w, *dc_ae_pmlp3_w, *dc_ae_pmlp5_w;
    std::vector<ProjLNWeights> dc_atom_enc_proj_z;
    std::vector<ProjLNWeights> dc_atom_dec_proj_z;
    std::vector<ProjLNWeights> dc_token_trans_proj_z;

    // DiffusionModule (score_model)
    const float *sc_norm_w, *sc_norm_b, *sc_embed_w, *sc_embed_b;
    const float *sc_fourier_w, *sc_fourier_b, *sc_fourier_ln_w, *sc_fourier_ln_b, *sc_fourier_to_s_w;
    TransitionWeights sc_trans[2];
    const float *dm_r_to_q_w;
    std::vector<DiffTransformerLayerWeights> dm_atom_enc_layers;
    const float *dm_atom_to_tok_w;
    const float *dm_s_to_a_ln_w, *dm_s_to_a_ln_b, *dm_s_to_a_lin_w;
    std::vector<DiffTransformerLayerWeights> dm_token_layers;
    const float *dm_a_norm_w, *dm_a_norm_b;
    const float *dm_a_to_q_w;
    std::vector<DiffTransformerLayerWeights> dm_atom_dec_layers;
    const float *dm_pos_ln_w, *dm_pos_ln_b, *dm_pos_lin_w;
};

struct BoltzGenHostInputs {
    int M = 0;     // padded atom count (multiple of 32)
    int N = 0;     // token count
    int S_msa = 1; // MSA row count

    // InputEmbedder features
    std::vector<float> atom_feats;        // [M, 388]
    std::vector<float> ref_pos;           // [M, 3]
    std::vector<float> atom_pad_mask;     // [M]
    std::vector<int32_t> ref_space_uid;   // [M]
    std::vector<int32_t> atom_to_tok_idx; // [M] (-1 for pad)
    std::vector<float> res_type;          // [N, 33]
    std::vector<float> profile_del;       // [N, 34]
    std::vector<int32_t> method_feature;  // [N]
    std::vector<int32_t> modified;        // [N]
    std::vector<float> cyclic;            // [N]
    std::vector<int32_t> mol_type;        // [N]
    std::vector<int32_t> design_mask;     // [N]
    std::vector<int32_t> binding_type;    // [N]
    std::vector<int32_t> ss_type;         // [N]

    // Pairwise / relpos / contact / token_distance / MSA features
    std::vector<float> token_pad_mask;       // [N]
    std::vector<int32_t> feature_asym_id;    // [N]
    std::vector<int32_t> feature_res_index;  // [N]
    std::vector<int32_t> entity_id;          // [N]
    std::vector<int32_t> token_index;        // [N]
    std::vector<int32_t> sym_id;             // [N]
    std::vector<float> token_bonds;          // [N, N]
    std::vector<int32_t> type_bonds;         // [N, N]
    std::vector<float> contact_conditioning; // [N, N, 5]
    std::vector<float> contact_threshold;    // [N, N]
    std::vector<float> token_distance_mask;  // [N, N]
    std::vector<float> center_coords;        // [N, 3]
    std::vector<float> bb4_coords;           // [N, 4, 3]
    std::vector<float> msa_feat;             // [S_msa, N, 36] (one_hot(msa,33) + has_del + del_val + is_paired)
    std::vector<float> msa_mask;             // [S_msa, N]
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
    std::vector<float> s_inputs;        // [N, 384]
    std::vector<float> z_init;          // [N, N, 128]
    std::vector<float> rel_pos;         // [N, N, 128]
    std::vector<float> td_a_ij;         // [N, N, 64]
    std::vector<float> s_trunk;         // [N, 384]
    std::vector<float> z_trunk;         // [N, N, 128]
    std::vector<float> dc_q;            // [M, 128]
    std::vector<float> dc_c;            // [M, 128]
    std::vector<float> dc_tok_bias;     // [N, N, 384]
    std::vector<float> r_update;        // [M, 3]
    std::vector<float> x_denoised;      // [M, 3]
};

// Shared trunk helpers implemented in boltzgen_trunk.cu
void run_transition_f32(cublasHandle_t cublas, cudaStream_t stream,
                        const float* X, const TransitionWeights& w, float* Y,
                        int rows, int D, int H, int D_out, DeviceArena& scratch,
                        float beta_out = 0.0f);

void run_transition_bf16(cublasHandle_t cublas, cudaStream_t stream,
                         const float* X, const TransitionWeights& w, const BF16Shadow& sh,
                         float* Y, int rows, int D, int H, int D_out, DeviceArena& scratch,
                         float beta_out = 0.0f,
                         const FusedTransitionCache* trans_cache = nullptr);

void run_pairformer_noseq_layer_f32(cublasHandle_t cublas, cudaStream_t stream,
                                    float* d_z, const float* d_pair_mask,
                                    const PairformerNoSeqLayerWeights& w,
                                    int N, int C, int tri_h_width, int tri_n_heads,
                                    DeviceArena& scratch);

void run_pairformer_noseq_layer_bf16(cublasHandle_t cublas, cudaStream_t stream,
                                     float* d_z, const float* d_pair_mask,
                                     const PairformerNoSeqLayerWeights& w, const BF16Shadow& sh,
                                     int N, int C, int tri_h_width, int tri_n_heads,
                                     DeviceArena& scratch,
                                     const FusedTriMulCache* trimul_cache = nullptr,
                                     const FusedAttnCache* attn_cache = nullptr,
                                     const FusedTransitionCache* trans_cache = nullptr);

void run_pairformer_layer_f32(cublasHandle_t cublas, cudaStream_t stream,
                              float* d_s, float* d_z,
                              const float* d_mask, const float* d_pair_mask,
                              const PairformerLayerWeights& w,
                              int N, int C_s, int C_z, int n_heads_s,
                              int tri_h_width, int tri_n_heads,
                              DeviceArena& scratch);

void run_pairformer_layer_bf16(cublasHandle_t cublas, cudaStream_t stream,
                               float* d_s, float* d_z,
                               const float* d_mask, const float* d_pair_mask,
                               const PairformerLayerWeights& w, const BF16Shadow& sh,
                               int N, int C_s, int C_z, int n_heads_s,
                               int tri_h_width, int tri_n_heads,
                               DeviceArena& scratch,
                               const FusedTriMulCache* trimul_cache = nullptr,
                               const FusedAttnCache* attn_cache = nullptr,
                               const FusedTransitionCache* trans_cache = nullptr);

class BoltzGenEngine {
public:
    BoltzGenEngine();
    ~BoltzGenEngine();

    void load_weights(const std::string& cudw_path, const BoltzGenConfig& cfg = BoltzGenConfig{},
                      bool fast_mode = true);

    // Toggle BF16 Tensor Core fast mode (requires BF16 shadow; auto-built on demand)
    void set_fast_mode(bool enabled);
    bool fast_mode() const { return fast_mode_; }

    // Run full recycling trunk + DiffusionConditioning; keeps trunk & conditioning resident on GPU!
    void prepare_design(const BoltzGenHostInputs& in, int recycling_steps = 3,
                        BoltzGenDebugDump* dbg = nullptr);

    // Single EDM preconditioned denoising step on resident trunk + conditioning
    void denoise_step(const float* h_r_noisy, float sigma, bool use_cuda_graph,
                      std::vector<float>& out_x_denoised,
                      std::vector<float>* out_r_update = nullptr);

    // Batched EDM preconditioned denoising step for B_samp independent trajectories
    // sharing the resident trunk & conditioning (h_r_noisy: [B_samp, M, 3])
    void denoise_step_batched(int B_samp, const float* h_r_noisy, float sigma, bool use_cuda_graph,
                              std::vector<float>& out_x_denoised,
                              std::vector<float>* out_r_update = nullptr);

    // Full EDM reverse diffusion sampling trajectory (e.g. 500 dilated-Karras steps) -> [M, 3]
    void sample_trajectory(const BoltzGenSamplerParams& params, uint64_t seed,
                           bool use_cuda_graph, std::vector<float>& out_coords);

    // Batched EDM reverse diffusion sampling for B_samp trajectories in parallel -> [B_samp, M, 3]
    void sample_trajectories_batched(int B_samp, const BoltzGenSamplerParams& params, uint64_t seed,
                                     bool use_cuda_graph, std::vector<float>& out_coords);

    static std::vector<float> build_sigma_schedule(const BoltzGenSamplerParams& params);

    cudaStream_t stream() const { return stream_; }
    VmmStats vmm_stats() const { return scratch_.stats(); }
    GraphPoolStats diff_graph_stats() const { return diff_graph_pool_.stats(); }
    GraphPoolStats pf_graph_stats() const { return pf_graph_pool_.stats(); }
    size_t trim_scratch() {
        destroy_diff_graph();
        scratch_.reset();
        return scratch_.trim_physical(0);
    }

private:
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    WeightSlab slab_;
    BF16Shadow shadow_;
    FusedTriMulCache trimul_cache_;
    FusedAttnCache attn_cache_;
    FusedTransitionCache trans_cache_;
    MergedCondTransCache cond_trans_cache_;
    bool fast_mode_ = false;
    BoltzGenConfig cfg_;
    BoltzGenWeights w_;
    DeviceArena scratch_;

    // Resident design state for denoising loop + CUDA Graph capture
    int cur_M_ = 0;
    int cur_N_ = 0;
    std::vector<float> h_atom_mask_;

    // Fixed-address GPU buffers (graph-capture safe!)
    float* d_s_inputs_ = nullptr;        // [N, 384]
    float* d_s_trunk_ = nullptr;         // [N, 384]
    float* d_z_trunk_ = nullptr;         // [N, N, 128]
    float* d_rel_pos_ = nullptr;         // [N, N, 128]
    float* d_s_base_ = nullptr;          // [N, 768] (step-invariant SingleConditioning prefix!)
    float* d_dc_q_ = nullptr;            // [M, 128]
    float* d_dc_c_ = nullptr;            // [M, 128]
    float* d_atom_enc_bias_ = nullptr;   // [K_win, 32, 128, 12]
    float* d_atom_dec_bias_ = nullptr;   // [K_win, 32, 128, 12]
    float* d_tok_trans_bias_ = nullptr;  // [N, N, 384]
    __half* d_atom_enc_bias_h16_ = nullptr;  // [3, 4, K_win, 32, 128] (* LOG2E)
    __half* d_atom_dec_bias_h16_ = nullptr;  // [3, 4, K_win, 32, 128] (* LOG2E)
    __half* d_tok_trans_bias_h16_ = nullptr; // [24, 16, N, N_pad8] (* LOG2E)
    float* d_atom_mask_ = nullptr;       // [M]
    float* d_atom_mask_k_ = nullptr;     // [K_win, 128]
    float* d_tok_mask_ = nullptr;        // [N]
    float* d_pair_mask_ = nullptr;       // [N, N]
    int32_t* d_atom_to_tok_ = nullptr;   // [M]
    int32_t* d_tok_atom_off_ = nullptr;  // [N + 1] CSR offsets for deterministic atom->token pooling
    int32_t* d_tok_atom_idx_ = nullptr;  // [M] CSR atom indices per token

    // Graph-captured step I/O buffers (dynamically sized for B_samp >= 1)
    float* d_step_r_in_ = nullptr;       // [step_batch_cap_, M, 3] (pre-scaled c_in * r_noisy)
    float* d_step_c_noise_ = nullptr;    // [1]
    float* d_step_r_out_ = nullptr;      // [step_batch_cap_, M, 3] (r_update)
    float* d_sampler_x_ = nullptr;       // [step_batch_cap_, M, 3] GPU-resident EDM trajectory coords
    int step_batch_cap_ = 0;

    // Precomputed step-invariant conditioning for AtomEncoder (3) + AtomDecoder (3) layers
    float* d_atom_cond_slab_ = nullptr;
    std::vector<PrecomputedLayerCond> atom_enc_cond_;
    std::vector<PrecomputedLayerCond> atom_dec_cond_;

    LruGraphPool diff_graph_pool_{16};
    LruGraphPool pf_graph_pool_{8};

    void destroy_diff_graph();
    void ensure_fused_caches();
    void free_design_buffers();
    void alloc_design_buffers(int M, int N);
    void ensure_step_buffers(int B_samp);
    void run_diffusion_conditioning_on_device(const BoltzGenHostInputs& in, BoltzGenDebugDump* dbg);
    void run_score_model_on_device(int B_samp);
};

} // namespace boltzgen
} // namespace cudesign
