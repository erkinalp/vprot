#pragma once

#include "metal_ctx.hpp"
#include "rf_ops_metal.hpp"
#include "se3_metal.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
namespace rfantibody {

struct RFdiffConfig {
    int n_extra_block = 4;
    int n_main_block = 32;
    int n_ref_block = 4;
    int d_msa = 256;
    int d_msa_full = 64;
    int d_pair = 128;
    int d_templ = 64;
    int n_head_msa = 8;
    int n_head_pair = 4;
    int n_head_templ = 4;
    int d_hidden = 32;
    int d_hidden_templ = 32;
    int d_t1d = 23;
    int d_t2d = 45;
    int d_rbf = 36;
    bool freeze_track_motif = false;

    SE3Config se3_full{
        /*num_layers=*/1, /*num_channels=*/32, /*num_degrees=*/2,
        /*num_heads=*/4, /*channels_div=*/4,
        /*l0_in=*/8, /*l0_out=*/8, /*l1_in=*/3, /*l1_out=*/2,
        /*edge_dim=*/32, /*mid_dim=*/32,
        PopulateEdgeMode::LIN, FinalLayerMode::CONV
    };
    SE3Config se3_topk{
        /*num_layers=*/1, /*num_channels=*/32, /*num_degrees=*/2,
        /*num_heads=*/4, /*channels_div=*/4,
        /*l0_in=*/64, /*l0_out=*/64, /*l1_in=*/3, /*l1_out=*/2,
        /*edge_dim=*/64, /*mid_dim=*/32,
        PopulateEdgeMode::LIN, FinalLayerMode::CONV
    };
};

struct RFdiffPairStr2PairWeights {
    WeightMat emb_rbf_w, proj_rbf_w;
    metal::MetalSlice emb_rbf_b, proj_rbf_b;
    BiasedAxialAttnWeights row_attn;
    BiasedAxialAttnWeights col_attn;
    FFNWeights ff;
};

struct RFdiffStr2StrWeights {
    metal::MetalSlice norm_msa_w, norm_msa_b;
    metal::MetalSlice norm_pair_w, norm_pair_b;
    metal::MetalSlice norm_state_w, norm_state_b;
    WeightMat embed_x_w, embed_e1_w, embed_e2_w;
    metal::MetalSlice embed_x_b, embed_e1_b, embed_e2_b;
    metal::MetalSlice norm_node_w, norm_node_b;
    metal::MetalSlice norm_edge1_w, norm_edge1_b;
    metal::MetalSlice norm_edge2_w, norm_edge2_b;
    SE3Weights se3;
    SCPredWeights sc_pred;
};

struct RFdiffIterBlockWeights {
    metal::MetalSlice m2m_norm_pair_w, m2m_norm_pair_b;
    WeightMat m2m_proj_pair_w, m2m_proj_state_w;
    metal::MetalSlice m2m_proj_pair_b, m2m_proj_state_b;
    metal::MetalSlice m2m_norm_state_w, m2m_norm_state_b;
    MSARowAttnWeights m2m_row_attn;
    MSAColAttnWeights m2m_col_attn;
    FFNWeights m2m_ff;
    MSA2PairWeights m2p;
    RFdiffPairStr2PairWeights p2p;
    RFdiffStr2StrWeights s2s;
};

struct RFdiffWeights {
    WeightMat lat_emb_w;
    metal::MetalSlice lat_emb_b;
    metal::MetalSlice lat_emb_q_w, lat_emb_left_w, lat_emb_right_w, lat_emb_state_w, lat_pos_emb_w;

    WeightMat full_emb_w;
    metal::MetalSlice full_emb_b, full_emb_q_w;

    WeightMat rec_proj_dist_w;
    metal::MetalSlice rec_proj_dist_b;
    metal::MetalSlice rec_norm_pair_w, rec_norm_pair_b;
    metal::MetalSlice rec_norm_msa_w, rec_norm_msa_b;
    metal::MetalSlice rec_norm_state_w, rec_norm_state_b;

    WeightMat tmpl_emb_w;
    metal::MetalSlice tmpl_emb_b;
    std::vector<RFdiffPairStr2PairWeights> tmpl_blocks;
    metal::MetalSlice tmpl_stack_norm_w, tmpl_stack_norm_b;
    WeightMat tmpl_attn_v_w, tmpl_attn_out_w;
    metal::MetalSlice tmpl_attn_out_b;
    WeightMat tmpl_emb_t1d_w, tmpl_proj_t1d_w, tmpl_attn_tor_v_w, tmpl_attn_tor_out_w;
    metal::MetalSlice tmpl_emb_t1d_b, tmpl_proj_t1d_b, tmpl_attn_tor_out_b;

    WeightMat sim_proj_state_w, sim_proj_state2_w;
    metal::MetalSlice sim_proj_state_b, sim_proj_state2_b;
    std::vector<RFdiffIterBlockWeights> extra_blocks;
    std::vector<RFdiffIterBlockWeights> main_blocks;
    RFdiffStr2StrWeights str_refiner;

    WeightMat aa_proj_w, lddt_proj_w;
    metal::MetalSlice aa_proj_b, lddt_proj_b;
};

struct RFdiffStepInputs {
    int L = 0;
    const float* msa_latent = nullptr;   // [L, 48]
    const float* msa_full = nullptr;     // [L, 25]
    const float* seq_onehot = nullptr;   // [L, 22]
    const float* xyz_in_bb = nullptr;    // [L, 3, 3]
    const int32_t* idx = nullptr;        // [L]
    const float* t1d = nullptr;          // [L, 23]
    const float* t2d = nullptr;          // [L, L, 45]
    const float* xyz_t_ca = nullptr;     // [L, 3]
    const float* alpha_t = nullptr;      // [L, 30]
    const float* msa_prev = nullptr;     // [L, 256] or nullptr
    const uint8_t* motif_mask = nullptr; // [L] or nullptr
};

struct RFdiffStepOutput {
    std::vector<float> px0_bb;     // [L, 3, 3]
    std::vector<float> msa_out;    // [L, 256]
    std::vector<float> pair_out;   // [L, L, 128]
    std::vector<float> state_out;  // [L, 64]
    std::vector<float> alpha;      // [L, 20]
    std::vector<float> logits_aa;  // [L, 21]
    std::vector<float> plddt;      // [L]
    float mean_plddt = 0.0f;
};

struct RFdiffDebugDump {
    std::string out_dir;
    std::string prefix;
    bool dump_stages = false;
};

struct ReverseDiffuserParams {
    int T = 50;
    float b_0 = 0.01f;
    float b_T = 0.07f;
    float crd_scale = 0.25f;
    float min_sigma = 0.02f;
    float min_b = 1.5f;
    float max_b = 2.5f;
    float noise_scale_ca = 1.0f;
    float noise_scale_frame = 1.0f;
};

void compute_xyz_to_t2d_metal(metal::MetalContext& ctx,
                              const metal::MetalSlice& d_xyz_bb,
                              const metal::MetalSlice& d_t2d_45,
                              int L,
                              metal::MetalArena& scratch);

void compute_t2d_selfcond_metal(metal::MetalContext& ctx,
                                const metal::MetalSlice& d_px0_bb,
                                const metal::MetalSlice& d_t2d_true,
                                const metal::MetalSlice& d_const_mask2d,
                                const metal::MetalSlice& d_t2d_out,
                                int L,
                                metal::MetalArena& scratch);

void reverse_diffusion_step_host(const float* xt_bb,
                                 const float* px0_bb,
                                 const uint8_t* diffusion_mask,
                                 int L, int t,
                                 const ReverseDiffuserParams& params,
                                 uint64_t rng_seed,
                                 float* xt_next_bb);

class RFdiffAbEngine {
public:
    RFdiffAbEngine();
    ~RFdiffAbEngine();

    RFdiffAbEngine(const RFdiffAbEngine&) = delete;
    RFdiffAbEngine& operator=(const RFdiffAbEngine&) = delete;

    void load_weights(const std::string& cudw_path, const RFdiffConfig& cfg = RFdiffConfig{}, bool fast_mode = true);

    void set_fast_mode(bool enabled);
    bool fast_mode() const { return fast_mode_; }

    RFdiffStepOutput forward_step(const RFdiffStepInputs& in,
                                  bool use_cuda_graph = false,
                                  const RFdiffDebugDump* debug = nullptr);

    void sample_trajectory(const float* xyz_true_bb,
                           const float* xyz_init_bb,
                           const float* seq_init_onehot,
                           const int32_t* idx,
                           const uint8_t* loop_mask,
                           const uint8_t* target_mask,
                           const uint8_t* interchain_mask,
                           const uint8_t* diffusion_mask,
                           const float* hotspots,
                           const float* alpha_t_init,
                           int L,
                           const ReverseDiffuserParams& diff_params,
                           uint64_t seed,
                           bool use_cuda_graph,
                           std::vector<float>& out_final_bb,
                           float& out_mean_plddt);

    const RFdiffConfig& config() const { return cfg_; }
    metal::MetalContext& ctx() { return ctx_; }
    metal::MetalArena& scratch() { return scratch_; }
    metal::MetalMemStats vmm_stats() const { return scratch_.stats(); }
    std::string device_name() const { return ctx_.device_name(); }
    size_t trim_scratch() {
        ws_L_ = 0;
        scratch_.reset();
        return scratch_.trim_physical(0);
    }

private:
    metal::PrecisionMode precision() const {
        return fast_mode_ ? metal::PrecisionMode::Fast : metal::PrecisionMode::Exact;
    }
    void ensure_workspace(int L);
    void flush_batch();
    void dump_slice_f32(const std::string& path, const metal::MetalSlice& s, size_t count);

    void run_trunk_on_device(int L, const RFdiffDebugDump* debug);

    void run_pair_str_to_pair(const metal::MetalSlice& d_pair,
                              const metal::MetalSlice& d_rbf,
                              const RFdiffPairStr2PairWeights& w,
                              int L, int C_pair, int n_head, int C_hidden);

    void run_str2str(const metal::MetalSlice& d_msa,
                     const metal::MetalSlice& d_pair,
                     const metal::MetalSlice& d_R,
                     const metal::MetalSlice& d_T,
                     const metal::MetalSlice& d_xyz,
                     const metal::MetalSlice& d_state_inout,
                     const metal::MetalSlice* d_alpha_out,
                     const metal::MetalSlice& d_idx,
                     const metal::MetalSlice& d_motif_mask,
                     const RFdiffStr2StrWeights& w, const SE3Config& se3_cfg,
                     int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc);

    void run_iter_block(const metal::MetalSlice& d_msa,
                        const metal::MetalSlice& d_pair,
                        const metal::MetalSlice& d_R,
                        const metal::MetalSlice& d_T,
                        const metal::MetalSlice& d_xyz_in,
                        const metal::MetalSlice& d_state,
                        const metal::MetalSlice& d_idx,
                        const metal::MetalSlice& d_motif_mask,
                        const RFdiffIterBlockWeights& w,
                        int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col);

    RFdiffConfig cfg_{};
    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    bool fast_mode_ = false;
    bool shaders_exact_ = true;
    RFdiffWeights w_{};
    metal::MetalArena scratch_;

    int ws_L_ = 0;
    size_t ws_base_offset_ = 0;
    metal::MetalSlice d_msa_lat_in_, d_msa_full_in_, d_seq_oh_;
    metal::MetalSlice d_xyz_in_bb_, d_t1d_, d_t2d_;
    metal::MetalSlice d_xyz_t_ca_, d_alpha_t_, d_msa_prev_;
    metal::MetalSlice d_idx_, d_motif_mask_;

    metal::MetalSlice d_msa_, d_msa_full_, d_pair_;
    metal::MetalSlice d_state_top_, d_state_full_;
    metal::MetalSlice d_R_, d_T_, d_xyz_centered_, d_xyz_cur_;
    metal::MetalSlice d_alpha_, d_logits_aa_, d_plddt_;
};

}  // namespace rfantibody
}  // namespace vprot
