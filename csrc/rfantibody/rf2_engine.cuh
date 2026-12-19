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

struct RF2Config {
    int n_extra_block = 4;
    int n_main_block = 36;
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
    int d_t2d = 44;
    int d_rbf = 64;

    SE3Config se3_full;
    SE3Config se3_topk;

    RF2Config() {
        se3_full.num_layers = 1;
        se3_full.num_channels = 48;
        se3_full.num_degrees = 2;
        se3_full.num_heads = 4;
        se3_full.channels_div = 4;
        se3_full.l0_in = 32;
        se3_full.l0_out = 32;
        se3_full.l1_in = 2;
        se3_full.l1_out = 2;
        se3_full.edge_dim = 32;
        se3_full.populate_edge = PopulateEdgeMode::ARCSIN;
        se3_full.final_layer = FinalLayerMode::LIN;

        se3_topk.num_layers = 1;
        se3_topk.num_channels = 128;
        se3_topk.num_degrees = 2;
        se3_topk.num_heads = 4;
        se3_topk.channels_div = 4;
        se3_topk.l0_in = 64;
        se3_topk.l0_out = 64;
        se3_topk.l1_in = 2;
        se3_topk.l1_out = 2;
        se3_topk.edge_dim = 64;
        se3_topk.populate_edge = PopulateEdgeMode::ARCSIN;
        se3_topk.final_layer = FinalLayerMode::LIN;
    }
};

struct PairStr2PairWeights {
    const float *norm_state_w, *norm_state_b;
    const float *proj_left_w, *proj_left_b;
    const float *proj_right_w, *proj_right_b;
    const float *to_gate_w, *to_gate_b;
    const float *emb_rbf_w, *emb_rbf_b;
    TriMulWeights tri_out;
    TriMulWeights tri_in;
    BiasedAxialAttnWeights row_attn;
    BiasedAxialAttnWeights col_attn;
    FFNWeights ff;
};

struct Str2StrWeights {
    const float *norm_msa_w, *norm_msa_b;
    const float *norm_pair_w, *norm_pair_b;
    const float *norm_state_w, *norm_state_b;
    const float *embed_node1_w, *embed_node1_b;
    const float *embed_node2_w, *embed_node2_b;
    FFNWeights ff_node;
    const float *norm_node_w, *norm_node_b;
    const float *embed_edge1_w, *embed_edge1_b;
    const float *embed_edge2_w, *embed_edge2_b;
    FFNWeights ff_edge;
    const float *norm_edge_w, *norm_edge_b;
    SE3Weights se3;
    SCPredWeights sc_pred;
};

struct IterBlockWeights {
    const float *pos_emb_w; // [65, 64]
    // msa2msa
    const float *m2m_norm_pair_w, *m2m_norm_pair_b;
    const float *m2m_emb_rbf_w, *m2m_emb_rbf_b;
    const float *m2m_norm_state_w, *m2m_norm_state_b;
    const float *m2m_proj_state_w, *m2m_proj_state_b;
    MSARowAttnWeights m2m_row_attn;
    MSAColAttnWeights m2m_col_attn;
    FFNWeights m2m_ff;
    // msa2pair
    MSA2PairWeights m2p;
    // pair2pair
    PairStr2PairWeights p2p;
    // str2str
    Str2StrWeights s2s;
};

struct RF2Weights {
    // latent_emb
    const float *lat_emb_w, *lat_emb_b;
    const float *lat_emb_q_w, *lat_emb_left_w, *lat_emb_right_w, *lat_emb_state_w;
    const float *lat_pos_emb_w;
    // full_emb
    const float *full_emb_w, *full_emb_b;
    const float *full_emb_q_w;
    // recycle
    const float *rec_proj_dist_w, *rec_proj_dist_b;
    const float *rec_norm_pair_w, *rec_norm_pair_b;
    const float *rec_norm_msa_w, *rec_norm_msa_b;
    const float *rec_norm_state_w, *rec_norm_state_b;
    // templ_emb
    const float *tmpl_emb_w, *tmpl_emb_b;
    const float *tmpl_stack_proj_t1d_w, *tmpl_stack_proj_t1d_b;
    std::vector<PairStr2PairWeights> tmpl_blocks;
    const float *tmpl_stack_norm_w, *tmpl_stack_norm_b;
    const float *tmpl_attn_v_w, *tmpl_attn_out_w, *tmpl_attn_out_b;
    const float *tmpl_proj_t1d_w, *tmpl_proj_t1d_b;
    const float *tmpl_attn_tor_v_w, *tmpl_attn_tor_out_w, *tmpl_attn_tor_out_b;
    // simulator
    const float *sim_proj_state_w, *sim_proj_state_b;
    const float *sim_proj_state2_w, *sim_proj_state2_b;
    std::vector<IterBlockWeights> extra_blocks;
    std::vector<IterBlockWeights> main_blocks;
    Str2StrWeights str_refiner;
    // heads
    const float *pae_proj_w, *pae_proj_b;
    const float *lddt_norm_w, *lddt_norm_b;
    const float *lddt_l1_w, *lddt_l1_b;
    const float *lddt_l2_w, *lddt_l2_b;
    const float *lddt_proj_w, *lddt_proj_b;
};

struct RF2Inputs {
    int L = 0;
    const float* msa_latent = nullptr;   // [L, 48]
    const float* msa_full = nullptr;     // [L, 25]
    const int32_t* seq = nullptr;        // [L]
    const int32_t* idx = nullptr;        // [L]
    const float* t1d = nullptr;          // [L, 23]
    const float* t2d = nullptr;          // [L, L, 44]
    const float* xyz_t_ca = nullptr;     // [L, 3]
    const float* alpha_t = nullptr;      // [L, 30]
    const float* mask_t = nullptr;       // [L, L]
    const float* same_chain = nullptr;   // [L, L]
    const float* xyz_prev_bb = nullptr;  // [L, 3, 3]
    const float* mask_recycle = nullptr; // [L, L]
};

struct RF2CycleResult {
    int cycle = 0;
    float mean_plddt = 0.0f;
    float i_pae = 0.0f;
    std::vector<float> xyz_bb;      // [L, 3, 3]
    std::vector<float> alpha;       // [L, 10, 2]
    std::vector<float> logits_pae;  // [L, L, 64]
    std::vector<float> logits_lddt; // [L, 50]
};

struct RF2DebugDump {
    std::string out_dir;
    bool dump_cycle0_stages = false;
};

class RF2AbEngine {
public:
    RF2AbEngine();
    ~RF2AbEngine();

    RF2AbEngine(const RF2AbEngine&) = delete;
    RF2AbEngine& operator=(const RF2AbEngine&) = delete;

    void load_weights(const std::string& cudw_path, const RF2Config& cfg = RF2Config(), bool fast_mode = true);

    void set_fast_mode(bool enabled);
    bool fast_mode() const { return fast_mode_; }

    // Run num_recycles + 1 cycles (matching AbPredictor loop) resident on GPU.
    // Returns per-cycle results (and populates best_idx).
    std::vector<RF2CycleResult> predict(const RF2Inputs& in,
                                        int num_recycles,
                                        int& best_cycle_idx,
                                        const RF2DebugDump* debug = nullptr,
                                        bool use_cuda_graph = true);

    const RF2Config& config() const { return cfg_; }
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
    const FusedTriMulCache* opt_trimul_cache() const { return (fast_mode_ && !trimul_cache_.empty()) ? &trimul_cache_ : nullptr; }
    const FusedTransitionCache* opt_trans_cache() const { return (fast_mode_ && !trans_cache_.empty()) ? &trans_cache_ : nullptr; }
    const AxialAttnCache* opt_axial_cache() const { return (fast_mode_ && !axial_cache_.empty()) ? &axial_cache_ : nullptr; }
    void ensure_fused_caches();
    void ensure_workspace(int L);
    void destroy_graph();

    void run_cycle_trunk_on_device(int L, bool apply_mask_recycle, const RF2DebugDump* debug);

    void run_pair_str_to_pair(float* d_pair, const float* d_rbf, const float* d_state,
                              const PairStr2PairWeights& w,
                              int L, int C_pair, int n_head, int C_hidden, int C_state,
                              DeviceArena& scratch);

    void run_str2str(const float* d_msa, const float* d_pair,
                     float* d_R, float* d_T, const float* d_xyz,
                     float* d_state_inout, float* d_alpha_out,
                     const int32_t* d_idx, const Str2StrWeights& w, const SE3Config& se3_cfg,
                     int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc,
                     DeviceArena& scratch);

    void run_iter_block(float* d_msa, float* d_pair,
                        float* d_R, float* d_T, const float* d_xyz_in,
                        float* d_state, const int32_t* d_idx,
                        const IterBlockWeights& w,
                        int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col,
                        DeviceArena& scratch);

    RF2Config cfg_;
    WeightSlab slab_;
    BF16Shadow shadow_{};
    FusedTriMulCache trimul_cache_;
    FusedTransitionCache trans_cache_;
    AxialAttnCache axial_cache_;
    bool fast_mode_ = false;
    RF2Weights w_{};
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    DeviceArena scratch_;

    // Persistent fixed-address workspace (enables whole-cycle CUDA Graph capture!)
    int ws_L_ = 0;
    size_t ws_base_offset_ = 0;
    float *d_msa_lat_in_ = nullptr, *d_msa_full_in_ = nullptr;
    int32_t *d_seq_ = nullptr, *d_idx_ = nullptr;
    float *d_t1d_ = nullptr, *d_t2d_ = nullptr, *d_xyz_t_ = nullptr, *d_alpha_t_ = nullptr;
    float *d_mask_t_ = nullptr, *d_mask_rec_ = nullptr;
    float *d_msa_prev_ = nullptr, *d_pair_prev_ = nullptr, *d_state_prev_ = nullptr, *d_xyz_prev_ = nullptr;
    float *d_templ_pair_add_ = nullptr, *d_templ_state_add_ = nullptr;
    float *d_msa_ = nullptr, *d_msa_full_ = nullptr, *d_pair_ = nullptr;
    float *d_state_top_ = nullptr, *d_state_full_ = nullptr;
    float *d_R_ = nullptr, *d_T_ = nullptr, *d_xyz_in_ = nullptr, *d_xyz_cur_ = nullptr;
    float *d_alpha_ = nullptr, *d_logits_pae_ = nullptr, *d_logits_lddt_ = nullptr;

    LruGraphPool trunk_graph_pool_{16};
};

} // namespace rfantibody
} // namespace cudesign
