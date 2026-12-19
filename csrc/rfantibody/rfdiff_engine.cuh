#pragma once

#include "cuda_utils.cuh"
#include "graph_pool.cuh"
#include "rf2_ops.cuh"
#include "se3.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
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

// RFdiffusion PairStr2Pair (no TriMul, no state gate: emb_rbf -> relu -> proj_rbf -> row_attn -> col_attn -> ff)
struct RFdiffPairStr2PairWeights {
    const float *emb_rbf_w, *emb_rbf_b;
    const float *proj_rbf_w, *proj_rbf_b;
    BiasedAxialAttnWeights row_attn;
    BiasedAxialAttnWeights col_attn;
    FFNWeights ff;
};

// RFdiffusion Str2Str (embed_x(cat(msa,state)), embed_e1(pair), embed_e2(cat(e1,rbf36,seqsep)), SE3 CONV)
struct RFdiffStr2StrWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *norm_pair_w, *norm_pair_b;
    const float *norm_state_w, *norm_state_b;
    const float *embed_x_w, *embed_x_b;
    const float *embed_e1_w, *embed_e1_b;
    const float *embed_e2_w, *embed_e2_b;
    const float *norm_node_w, *norm_node_b;
    const float *norm_edge1_w, *norm_edge1_b;
    const float *norm_edge2_w, *norm_edge2_b;
    SE3Weights se3;
    SCPredWeights sc_pred;
};

struct RFdiffIterBlockWeights {
    // msa2msa
    const float *m2m_norm_pair_w, *m2m_norm_pair_b;
    const float *m2m_proj_pair_w, *m2m_proj_pair_b;
    const float *m2m_norm_state_w, *m2m_norm_state_b;
    const float *m2m_proj_state_w, *m2m_proj_state_b;
    MSARowAttnWeights m2m_row_attn;
    MSAColAttnWeights m2m_col_attn;
    FFNWeights m2m_ff;
    // msa2pair
    MSA2PairWeights m2p;
    // pair2pair
    RFdiffPairStr2PairWeights p2p;
    // str2str
    RFdiffStr2StrWeights s2s;
};

struct RFdiffWeights {
    // latent_emb
    const float *lat_emb_w, *lat_emb_b;
    const float *lat_emb_q_w;
    const float *lat_emb_left_w, *lat_emb_right_w, *lat_emb_state_w;
    const float *lat_pos_emb_w;
    // full_emb
    const float *full_emb_w, *full_emb_b, *full_emb_q_w;
    // recycle
    const float *rec_proj_dist_w, *rec_proj_dist_b;
    const float *rec_norm_pair_w, *rec_norm_pair_b;
    const float *rec_norm_msa_w, *rec_norm_msa_b;
    const float *rec_norm_state_w, *rec_norm_state_b;
    // templ_emb
    const float *tmpl_emb_w, *tmpl_emb_b;
    std::vector<RFdiffPairStr2PairWeights> tmpl_blocks;
    const float *tmpl_stack_norm_w, *tmpl_stack_norm_b;
    const float *tmpl_attn_v_w, *tmpl_attn_out_w, *tmpl_attn_out_b;
    const float *tmpl_emb_t1d_w, *tmpl_emb_t1d_b;
    const float *tmpl_proj_t1d_w, *tmpl_proj_t1d_b;
    const float *tmpl_attn_tor_v_w, *tmpl_attn_tor_out_w, *tmpl_attn_tor_out_b;
    // simulator
    const float *sim_proj_state_w, *sim_proj_state_b;
    const float *sim_proj_state2_w, *sim_proj_state2_b;
    std::vector<RFdiffIterBlockWeights> extra_blocks;
    std::vector<RFdiffIterBlockWeights> main_blocks;
    RFdiffStr2StrWeights str_refiner;
    // heads
    const float *aa_proj_w, *aa_proj_b;
    const float *lddt_proj_w, *lddt_proj_b;
};

struct RFdiffStepInputs {
    int L = 0;
    const float* msa_latent = nullptr;   // [L, 48]
    const float* msa_full = nullptr;     // [L, 25]
    const float* seq_onehot = nullptr;   // [L, 22]
    const float* xyz_in_bb = nullptr;    // [L, 3, 3] (N, CA, C)
    const int32_t* idx = nullptr;        // [L]
    const float* t1d = nullptr;          // [L, 23]
    const float* t2d = nullptr;          // [L, L, 45]
    const float* xyz_t_ca = nullptr;     // [L, 3]
    const float* alpha_t = nullptr;      // [L, 30]
    const float* msa_prev = nullptr;     // [L, 256] or nullptr (zeros)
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

// Native GPU xyz_to_t2d + single_T_correct_selfcond (used for resident self-conditioning)
void compute_t2d_selfcond_gpu(
    const float* d_px0_bb,         // [L, 3, 3]
    const float* d_t2d_true,       // [L, L, 45] (with channel 44 = 0)
    const uint8_t* d_const_mask2d, // [L, L] (1 where target_mask2d || binder_mask2d)
    float* d_t2d_out,              // [L, L, 45]
    int L, cudaStream_t stream);

// Compute 44-dim t2d from backbone [L, 3, 3] (N, CA, C) on GPU (matching rfdiffusion/kinematics.py)
void compute_xyz_to_t2d_gpu(
    const float* d_xyz_bb, // [L, 3, 3]
    float* d_t2d_45,       // [L, L, 45] (fills 0..43, sets 44=0)
    int L, cudaStream_t stream);

// Exact Euclidean + IGSO(3) reverse diffusion step (t -> t-1) on host for 100% lossless schedule matching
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

void reverse_diffusion_step_host(
    const float* xt_bb,             // [L, 3, 3]
    const float* px0_bb,            // [L, 3, 3]
    const uint8_t* diffusion_mask,  // [L] (1 = motif/fixed, 0 = diffused)
    int L, int t,                   // t in [T, ..., 2]
    const ReverseDiffuserParams& params,
    uint64_t rng_seed,
    float* xt_next_bb);             // [L, 3, 3]

class RFdiffAbEngine {
public:
    RFdiffAbEngine();
    ~RFdiffAbEngine();

    RFdiffAbEngine(const RFdiffAbEngine&) = delete;
    RFdiffAbEngine& operator=(const RFdiffAbEngine&) = delete;

    void load_weights(const std::string& cudw_path, const RFdiffConfig& cfg = RFdiffConfig{}, bool fast_mode = true);

    void set_fast_mode(bool enabled);
    bool fast_mode() const { return fast_mode_; }

    // Single denoising step (strict FP32; optional CUDA Graph capture for the fixed-topology trunk!)
    RFdiffStepOutput forward_step(const RFdiffStepInputs& in,
                                  bool use_cuda_graph = false,
                                  const RFdiffDebugDump* debug = nullptr);

    // Resident T-step antibody/nanobody backbone denoising (returns final backbone [L, 3, 3] + mean pLDDT)
    // Uses whole-step CUDA Graph capture for the trunk across all T steps!
    void sample_trajectory(const float* xyz_true_bb,        // [L, 3, 3]
                           const float* xyz_init_bb,        // [L, 3, 3]
                           const float* seq_init_onehot,    // [L, 22]
                           const int32_t* idx,              // [L]
                           const uint8_t* loop_mask,        // [L]
                           const uint8_t* target_mask,      // [L]
                           const uint8_t* interchain_mask,  // [L, L]
                           const uint8_t* diffusion_mask,   // [L]
                           const float* hotspots,           // [L]
                           const float* alpha_t_init,       // [L, 30]
                           int L,
                           const ReverseDiffuserParams& diff_params,
                           uint64_t seed,
                           bool use_cuda_graph,
                           std::vector<float>& out_final_bb,
                           float& out_mean_plddt);

    const RFdiffConfig& config() const { return cfg_; }
    cudaStream_t stream() const { return stream_; }
    VmmStats vmm_stats() const { return scratch_.stats(); }
    GraphPoolStats graph_stats() const { return trunk_graph_pool_.stats(); }
    size_t trim_scratch() {
        destroy_graph();
        ws_L_ = 0;
        scratch_.reset();
        return scratch_.trim_physical(0);
    }

private:
    const BF16Shadow* opt_bf16() const { return (fast_mode_ && shadow_.active()) ? &shadow_ : nullptr; }
    const FusedTransitionCache* opt_trans_cache() const { return (fast_mode_ && !trans_cache_.empty()) ? &trans_cache_ : nullptr; }
    const AxialAttnCache* opt_axial_cache() const { return (fast_mode_ && !axial_cache_.empty()) ? &axial_cache_ : nullptr; }
    void ensure_fused_caches();
    void ensure_workspace(int L);
    void destroy_graph();

    void run_trunk_on_device(int L, const RFdiffDebugDump* debug);

    void run_pair_str_to_pair(float* d_pair, const float* d_rbf,
                              const RFdiffPairStr2PairWeights& w,
                              int L, int C_pair, int n_head, int C_hidden,
                              DeviceArena& scratch);

    void run_str2str(const float* d_msa, const float* d_pair,
                     float* d_R, float* d_T, const float* d_xyz,
                     float* d_state_inout, float* d_alpha_out,
                     const int32_t* d_idx, const uint8_t* d_motif_mask,
                     const RFdiffStr2StrWeights& w, const SE3Config& se3_cfg,
                     int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc,
                     DeviceArena& scratch);

    void run_iter_block(float* d_msa, float* d_pair,
                        float* d_R, float* d_T, const float* d_xyz_in,
                        float* d_state, const int32_t* d_idx, const uint8_t* d_motif_mask,
                        const RFdiffIterBlockWeights& w,
                        int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col,
                        DeviceArena& scratch);

    RFdiffConfig cfg_{};
    WeightSlab slab_;
    BF16Shadow shadow_{};
    FusedTransitionCache trans_cache_;
    AxialAttnCache axial_cache_;
    bool fast_mode_ = false;
    RFdiffWeights w_{};
    DeviceArena scratch_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    // Persistent fixed-address device buffers (enables CUDA Graph capture for trunk!)
    int ws_L_ = 0;
    size_t ws_base_offset_ = 0;
    float *d_msa_lat_in_ = nullptr, *d_msa_full_in_ = nullptr, *d_seq_oh_ = nullptr;
    float *d_xyz_in_bb_ = nullptr, *d_t1d_ = nullptr, *d_t2d_ = nullptr;
    float *d_xyz_t_ca_ = nullptr, *d_alpha_t_ = nullptr, *d_msa_prev_ = nullptr;
    int32_t *d_idx_ = nullptr;
    uint8_t *d_motif_mask_ = nullptr;

    float *d_msa_ = nullptr, *d_msa_full_ = nullptr, *d_pair_ = nullptr;
    float *d_state_top_ = nullptr, *d_state_full_ = nullptr;
    float *d_R_ = nullptr, *d_T_ = nullptr, *d_xyz_centered_ = nullptr, *d_xyz_cur_ = nullptr;
    float *d_alpha_ = nullptr, *d_logits_aa_ = nullptr, *d_plddt_ = nullptr;

    LruGraphPool trunk_graph_pool_{16};
};

} // namespace rfantibody
} // namespace cudesign
