#pragma once

#include "metal_ctx.hpp"
#include "rf_ops_metal.hpp"
#include "se3_metal.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vprot {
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
    metal::MetalSlice norm_state_w, norm_state_b;
    WeightMat proj_left_w, proj_right_w, to_gate_w, emb_rbf_w;
    metal::MetalSlice proj_left_b, proj_right_b, to_gate_b, emb_rbf_b;
    TriMulWeights tri_out;
    TriMulWeights tri_in;
    BiasedAxialAttnWeights row_attn;
    BiasedAxialAttnWeights col_attn;
    FFNWeights ff;
};

struct Str2StrWeights {
    metal::MetalSlice norm_msa_w, norm_msa_b;
    metal::MetalSlice norm_pair_w, norm_pair_b;
    metal::MetalSlice norm_state_w, norm_state_b;
    WeightMat embed_node1_w, embed_node2_w;
    metal::MetalSlice embed_node1_b, embed_node2_b;
    FFNWeights ff_node;
    metal::MetalSlice norm_node_w, norm_node_b;
    WeightMat embed_edge1_w, embed_edge2_w;
    metal::MetalSlice embed_edge1_b, embed_edge2_b;
    FFNWeights ff_edge;
    metal::MetalSlice norm_edge_w, norm_edge_b;
    SE3Weights se3;
    SCPredWeights sc_pred;
};

struct IterBlockWeights {
    metal::MetalSlice pos_emb_w;
    metal::MetalSlice m2m_norm_pair_w, m2m_norm_pair_b;
    WeightMat m2m_emb_rbf_w;
    metal::MetalSlice m2m_emb_rbf_b;
    metal::MetalSlice m2m_norm_state_w, m2m_norm_state_b;
    WeightMat m2m_proj_state_w;
    metal::MetalSlice m2m_proj_state_b;
    MSARowAttnWeights m2m_row_attn;
    MSAColAttnWeights m2m_col_attn;
    FFNWeights m2m_ff;
    MSA2PairWeights m2p;
    PairStr2PairWeights p2p;
    Str2StrWeights s2s;
};

struct RF2Weights {
    WeightMat lat_emb_w;
    metal::MetalSlice lat_emb_b;
    metal::MetalSlice lat_emb_q_w, lat_emb_left_w, lat_emb_right_w, lat_emb_state_w;
    metal::MetalSlice lat_pos_emb_w;

    WeightMat full_emb_w;
    metal::MetalSlice full_emb_b, full_emb_q_w;

    WeightMat rec_proj_dist_w;
    metal::MetalSlice rec_proj_dist_b;
    metal::MetalSlice rec_norm_pair_w, rec_norm_pair_b;
    metal::MetalSlice rec_norm_msa_w, rec_norm_msa_b;
    metal::MetalSlice rec_norm_state_w, rec_norm_state_b;

    WeightMat tmpl_emb_w, tmpl_stack_proj_t1d_w;
    metal::MetalSlice tmpl_emb_b, tmpl_stack_proj_t1d_b;
    std::vector<PairStr2PairWeights> tmpl_blocks;
    metal::MetalSlice tmpl_stack_norm_w, tmpl_stack_norm_b;
    WeightMat tmpl_attn_v_w, tmpl_attn_out_w;
    metal::MetalSlice tmpl_attn_out_b;
    WeightMat tmpl_proj_t1d_w, tmpl_attn_tor_v_w, tmpl_attn_tor_out_w;
    metal::MetalSlice tmpl_proj_t1d_b, tmpl_attn_tor_out_b;

    WeightMat sim_proj_state_w, sim_proj_state2_w;
    metal::MetalSlice sim_proj_state_b, sim_proj_state2_b;
    std::vector<IterBlockWeights> extra_blocks;
    std::vector<IterBlockWeights> main_blocks;
    Str2StrWeights str_refiner;

    WeightMat pae_proj_w, lddt_l1_w, lddt_l2_w, lddt_proj_w;
    metal::MetalSlice pae_proj_b, lddt_norm_w, lddt_norm_b, lddt_l1_b, lddt_l2_b, lddt_proj_b;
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

    std::vector<RF2CycleResult> predict(const RF2Inputs& in,
                                        int num_recycles,
                                        int& best_cycle_idx,
                                        const RF2DebugDump* debug = nullptr,
                                        bool use_cuda_graph = true);

    const RF2Config& config() const { return cfg_; }
    metal::MetalContext& ctx() { return ctx_; }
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

    void run_cycle_trunk_on_device(int L, bool apply_mask_recycle, const RF2DebugDump* debug);

    void run_pair_str_to_pair(const metal::MetalSlice& d_pair,
                              const metal::MetalSlice& d_rbf,
                              const metal::MetalSlice& d_state,
                              const PairStr2PairWeights& w,
                              int L, int C_pair, int n_head, int C_hidden, int C_state);

    void run_str2str(const metal::MetalSlice& d_msa,
                     const metal::MetalSlice& d_pair,
                     const metal::MetalSlice& d_R,
                     const metal::MetalSlice& d_T,
                     const metal::MetalSlice& d_xyz,
                     const metal::MetalSlice& d_state_inout,
                     const metal::MetalSlice* d_alpha_out,
                     const metal::MetalSlice& d_idx,
                     const Str2StrWeights& w, const SE3Config& se3_cfg,
                     int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc);

    void run_iter_block(const metal::MetalSlice& d_msa,
                        const metal::MetalSlice& d_pair,
                        const metal::MetalSlice& d_R,
                        const metal::MetalSlice& d_T,
                        const metal::MetalSlice& d_xyz_in,
                        const metal::MetalSlice& d_state,
                        const metal::MetalSlice& d_idx,
                        const IterBlockWeights& w,
                        int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col);

    RF2Config cfg_;
    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    bool fast_mode_ = false;
    bool shaders_exact_ = true;
    RF2Weights w_{};
    metal::MetalArena scratch_;

    int ws_L_ = 0;
    size_t ws_base_offset_ = 0;
    metal::MetalSlice d_msa_lat_in_, d_msa_full_in_;
    metal::MetalSlice d_seq_, d_idx_;
    metal::MetalSlice d_t1d_, d_t2d_, d_xyz_t_, d_alpha_t_;
    metal::MetalSlice d_mask_t_, d_mask_rec_;
    metal::MetalSlice d_msa_prev_, d_pair_prev_, d_state_prev_, d_xyz_prev_;
    metal::MetalSlice d_templ_pair_add_, d_templ_state_add_;
    metal::MetalSlice d_msa_, d_msa_full_, d_pair_;
    metal::MetalSlice d_state_top_, d_state_full_;
    metal::MetalSlice d_R_, d_T_, d_xyz_in_, d_xyz_cur_;
    metal::MetalSlice d_alpha_, d_logits_pae_, d_logits_lddt_;
};

}  // namespace rfantibody
}  // namespace vprot
