#include "rf2_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vprot {
namespace rfantibody {

using namespace vprot::metal;

namespace {

PairStr2PairWeights bind_p2p(const MetalWeightSlab& s, const std::string& p) {
    PairStr2PairWeights w{};
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.proj_left_w = bind_mat(s, p + "proj_left.weight");
    w.proj_left_b = s.f32(p + "proj_left.bias");
    w.proj_right_w = bind_mat(s, p + "proj_right.weight");
    w.proj_right_b = s.f32(p + "proj_right.bias");
    w.to_gate_w = bind_mat(s, p + "to_gate.weight");
    w.to_gate_b = s.f32(p + "to_gate.bias");
    w.emb_rbf_w = bind_mat(s, p + "emb_rbf.weight");
    w.emb_rbf_b = s.f32(p + "emb_rbf.bias");
    w.tri_out = bind_trimul_metal(s, p + "tri_mul_out.");
    w.tri_in = bind_trimul_metal(s, p + "tri_mul_in.");
    w.row_attn = bind_biased_axial_metal(s, p + "row_attn.");
    w.col_attn = bind_biased_axial_metal(s, p + "col_attn.");
    w.ff = bind_ffn_metal(s, p + "ff.");
    return w;
}

Str2StrWeights bind_s2s(const MetalWeightSlab& s, const std::string& p, const SE3Config& se3_cfg) {
    Str2StrWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.embed_node1_w = bind_mat(s, p + "embed_node1.weight");
    w.embed_node1_b = s.f32(p + "embed_node1.bias");
    w.embed_node2_w = bind_mat(s, p + "embed_node2.weight");
    w.embed_node2_b = s.f32(p + "embed_node2.bias");
    w.ff_node = bind_ffn_metal(s, p + "ff_node.");
    w.norm_node_w = s.f32(p + "norm_node.weight");
    w.norm_node_b = s.f32(p + "norm_node.bias");
    w.embed_edge1_w = bind_mat(s, p + "embed_edge1.weight");
    w.embed_edge1_b = s.f32(p + "embed_edge1.bias");
    w.embed_edge2_w = bind_mat(s, p + "embed_edge2.weight");
    w.embed_edge2_b = s.f32(p + "embed_edge2.bias");
    w.ff_edge = bind_ffn_metal(s, p + "ff_edge.");
    w.norm_edge_w = s.f32(p + "norm_edge.weight");
    w.norm_edge_b = s.f32(p + "norm_edge.bias");
    w.se3 = bind_se3_weights_metal(s, p + "se3.se3.", se3_cfg);
    w.sc_pred = bind_sc_pred_metal(s, p + "sc_predictor.");
    return w;
}

IterBlockWeights bind_iter(const MetalWeightSlab& s, const std::string& p, const SE3Config& se3_cfg) {
    IterBlockWeights w{};
    w.pos_emb_w = s.f32(p + "pos.emb.weight");
    std::string m2m = p + "msa2msa.";
    w.m2m_norm_pair_w = s.f32(m2m + "norm_pair.weight");
    w.m2m_norm_pair_b = s.f32(m2m + "norm_pair.bias");
    w.m2m_emb_rbf_w = bind_mat(s, m2m + "emb_rbf.weight");
    w.m2m_emb_rbf_b = s.f32(m2m + "emb_rbf.bias");
    w.m2m_norm_state_w = s.f32(m2m + "norm_state.weight");
    w.m2m_norm_state_b = s.f32(m2m + "norm_state.bias");
    w.m2m_proj_state_w = bind_mat(s, m2m + "proj_state.weight");
    w.m2m_proj_state_b = s.f32(m2m + "proj_state.bias");
    w.m2m_row_attn = bind_msa_row_attn_metal(s, m2m + "row_attn.");
    w.m2m_col_attn = bind_msa_col_attn_metal(s, m2m + "col_attn.");
    w.m2m_ff = bind_ffn_metal(s, m2m + "ff.");
    w.m2p = bind_msa2pair_metal(s, p + "msa2pair.");
    w.p2p = bind_p2p(s, p + "pair2pair.");
    w.s2s = bind_s2s(s, p + "str2str.", se3_cfg);
    return w;
}

void compute_rf2_metrics_host(const std::vector<float>& logits_pae,
                              const std::vector<float>& logits_lddt,
                              const float* same_chain,
                              int L, float& out_plddt, float& out_ipae) {
    double plddt_sum = 0.0;
    for (int i = 0; i < L; ++i) {
        const float* r = logits_lddt.data() + i * 50;
        float mx = r[0];
        for (int b = 1; b < 50; ++b) mx = std::max(mx, r[b]);
        double s = 0.0, acc = 0.0;
        for (int b = 0; b < 50; ++b) {
            double e = std::exp(static_cast<double>(r[b] - mx));
            s += e;
            double bin = (1.0 / 50.0) + (1.0 - 1.0 / 50.0) * (static_cast<double>(b) / 49.0) - 0.01;
            acc += e * bin;
        }
        plddt_sum += acc / s;
    }
    out_plddt = static_cast<float>(plddt_sum / L);

    double ipae_sum = 0.0;
    int64_t ipae_cnt = 0;
    for (int p = 0; p < L * L; ++p) {
        if (same_chain[p] >= 0.5f) continue;
        const float* r = logits_pae.data() + static_cast<size_t>(p) * 64;
        float mx = r[0];
        for (int b = 1; b < 64; ++b) mx = std::max(mx, r[b]);
        double s = 0.0, acc = 0.0;
        for (int b = 0; b < 64; ++b) {
            double e = std::exp(static_cast<double>(r[b] - mx));
            s += e;
            double bin = 0.5 + (31.5 - 0.5) * (static_cast<double>(b) / 63.0);
            acc += e * bin;
        }
        ipae_sum += acc / s;
        ++ipae_cnt;
    }
    out_ipae = ipae_cnt > 0 ? static_cast<float>(ipae_sum / ipae_cnt) : 0.0f;
}

}  // namespace

RF2AbEngine::RF2AbEngine() {
    register_rf_metal_shaders(ctx_, true);
    shaders_exact_ = true;
}

RF2AbEngine::~RF2AbEngine() = default;

void RF2AbEngine::set_fast_mode(bool enabled) {
    if (enabled && !slab_.has_f16()) {
        slab_.build_f16_shadow();
    }
    fast_mode_ = enabled;
}

void RF2AbEngine::flush_batch() {
    if (ctx_.in_batch()) {
        ctx_.commit_and_wait();
        ctx_.begin_batch();
    }
}

void RF2AbEngine::dump_slice_f32(const std::string& path, const MetalSlice& s, size_t count) {
    flush_batch();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(s.ptr<float>()), static_cast<std::streamsize>(count * sizeof(float)));
}

void RF2AbEngine::load_weights(const std::string& cudw_path, const RF2Config& cfg, bool fast_mode) {
    ws_L_ = 0;
    cfg_ = cfg;
    fast_mode_ = fast_mode;
    bool want_exact = !fast_mode;
    if (shaders_exact_ != want_exact) {
        register_rf_metal_shaders(ctx_, want_exact);
        shaders_exact_ = want_exact;
    }

    slab_.load(cudw_path);
    if (fast_mode) {
        slab_.build_f16_shadow();
    }

    w_.lat_emb_w = bind_mat(slab_, "latent_emb.emb.weight");
    w_.lat_emb_b = slab_.f32("latent_emb.emb.bias");
    w_.lat_emb_q_w = slab_.f32("latent_emb.emb_q.weight");
    w_.lat_emb_left_w = slab_.f32("latent_emb.emb_left.weight");
    w_.lat_emb_right_w = slab_.f32("latent_emb.emb_right.weight");
    w_.lat_emb_state_w = slab_.f32("latent_emb.emb_state.weight");
    w_.lat_pos_emb_w = slab_.f32("latent_emb.pos.emb.weight");

    w_.full_emb_w = bind_mat(slab_, "full_emb.emb.weight");
    w_.full_emb_b = slab_.f32("full_emb.emb.bias");
    w_.full_emb_q_w = slab_.f32("full_emb.emb_q.weight");

    w_.rec_proj_dist_w = bind_mat(slab_, "recycle.proj_dist.weight");
    w_.rec_proj_dist_b = slab_.f32("recycle.proj_dist.bias");
    w_.rec_norm_pair_w = slab_.f32("recycle.norm_pair.weight");
    w_.rec_norm_pair_b = slab_.f32("recycle.norm_pair.bias");
    w_.rec_norm_msa_w = slab_.f32("recycle.norm_msa.weight");
    w_.rec_norm_msa_b = slab_.f32("recycle.norm_msa.bias");
    w_.rec_norm_state_w = slab_.f32("recycle.norm_state.weight");
    w_.rec_norm_state_b = slab_.f32("recycle.norm_state.bias");

    w_.tmpl_emb_w = bind_mat(slab_, "templ_emb.emb.weight");
    w_.tmpl_emb_b = slab_.f32("templ_emb.emb.bias");
    w_.tmpl_stack_proj_t1d_w = bind_mat(slab_, "templ_emb.templ_stack.proj_t1d.weight");
    w_.tmpl_stack_proj_t1d_b = slab_.f32("templ_emb.templ_stack.proj_t1d.bias");
    w_.tmpl_blocks.resize(2);
    for (int i = 0; i < 2; ++i) {
        w_.tmpl_blocks[i] = bind_p2p(slab_, "templ_emb.templ_stack.block." + std::to_string(i) + ".");
    }
    w_.tmpl_stack_norm_w = slab_.f32("templ_emb.templ_stack.norm.weight");
    w_.tmpl_stack_norm_b = slab_.f32("templ_emb.templ_stack.norm.bias");
    w_.tmpl_attn_v_w = bind_mat(slab_, "templ_emb.attn.to_v.weight");
    w_.tmpl_attn_out_w = bind_mat(slab_, "templ_emb.attn.to_out.weight");
    w_.tmpl_attn_out_b = slab_.f32("templ_emb.attn.to_out.bias");
    w_.tmpl_proj_t1d_w = bind_mat(slab_, "templ_emb.proj_t1d.weight");
    w_.tmpl_proj_t1d_b = slab_.f32("templ_emb.proj_t1d.bias");
    w_.tmpl_attn_tor_v_w = bind_mat(slab_, "templ_emb.attn_tor.to_v.weight");
    w_.tmpl_attn_tor_out_w = bind_mat(slab_, "templ_emb.attn_tor.to_out.weight");
    w_.tmpl_attn_tor_out_b = slab_.f32("templ_emb.attn_tor.to_out.bias");

    w_.sim_proj_state_w = bind_mat(slab_, "simulator.proj_state.weight");
    w_.sim_proj_state_b = slab_.f32("simulator.proj_state.bias");
    w_.sim_proj_state2_w = bind_mat(slab_, "simulator.proj_state2.weight");
    w_.sim_proj_state2_b = slab_.f32("simulator.proj_state2.bias");

    w_.extra_blocks.resize(cfg_.n_extra_block);
    for (int i = 0; i < cfg_.n_extra_block; ++i) {
        w_.extra_blocks[i] = bind_iter(slab_, "simulator.extra_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.main_blocks.resize(cfg_.n_main_block);
    for (int i = 0; i < cfg_.n_main_block; ++i) {
        w_.main_blocks[i] = bind_iter(slab_, "simulator.main_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.str_refiner = bind_s2s(slab_, "simulator.str_refiner.", cfg_.se3_topk);

    w_.pae_proj_w = bind_mat(slab_, "pae_pred.proj.weight");
    w_.pae_proj_b = slab_.f32("pae_pred.proj.bias");
    w_.lddt_norm_w = slab_.f32("lddt_pred.norm.weight");
    w_.lddt_norm_b = slab_.f32("lddt_pred.norm.bias");
    w_.lddt_l1_w = bind_mat(slab_, "lddt_pred.linear_1.weight");
    w_.lddt_l1_b = slab_.f32("lddt_pred.linear_1.bias");
    w_.lddt_l2_w = bind_mat(slab_, "lddt_pred.linear_2.weight");
    w_.lddt_l2_b = slab_.f32("lddt_pred.linear_2.bias");
    w_.lddt_proj_w = bind_mat(slab_, "lddt_pred.proj.weight");
    w_.lddt_proj_b = slab_.f32("lddt_pred.proj.bias");
}

void RF2AbEngine::ensure_workspace(int L) {
    if (ws_L_ == L) return;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    size_t scratch_bytes = std::max<size_t>(
        512ULL * 1024 * 1024,
        static_cast<size_t>(LL) * 2000 * sizeof(float) + 512ULL * 1024 * 1024);
    scratch_.reserve(scratch_bytes);
    scratch_.reset();

    d_msa_lat_in_ = scratch_.alloc<float>(static_cast<size_t>(L) * 48);
    d_msa_full_in_ = scratch_.alloc<float>(static_cast<size_t>(L) * 25);
    d_seq_ = scratch_.alloc<int32_t>(L);
    d_idx_ = scratch_.alloc<int32_t>(L);
    d_t1d_ = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.d_t1d);
    d_t2d_ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_t2d);
    d_xyz_t_ = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
    d_alpha_t_ = scratch_.alloc<float>(static_cast<size_t>(L) * 30);
    d_mask_t_ = scratch_.alloc<float>(LL);
    d_mask_rec_ = scratch_.alloc<float>(LL);

    d_msa_prev_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
    d_pair_prev_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_prev_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
    d_xyz_prev_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);

    d_templ_pair_add_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_templ_state_add_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);

    d_msa_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
    d_msa_full_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa_full);
    d_pair_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_top_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
    d_state_full_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_full);
    d_R_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_T_ = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
    d_xyz_in_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_xyz_cur_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_alpha_ = scratch_.alloc<float>(static_cast<size_t>(L) * 20);
    d_logits_pae_ = scratch_.alloc<float>(static_cast<size_t>(LL) * 64);
    d_logits_lddt_ = scratch_.alloc<float>(static_cast<size_t>(L) * 50);

    ws_base_offset_ = scratch_.used();
    ws_L_ = L;
}

void RF2AbEngine::run_pair_str_to_pair(const MetalSlice& d_pair,
                                       const MetalSlice& d_rbf,
                                       const MetalSlice& d_state,
                                       const PairStr2PairWeights& w,
                                       int L, int C_pair, int n_head, int C_hidden, int C_state) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    constexpr int d_hid_st = 16;
    PrecisionMode pm = precision();

    // Exact match with rf2/network/Track_module.py (strides=None else branch calls norm_state TWICE!)
    MetalSlice rbf_proj = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    {
        MetalArenaScope s_gate(scratch_);
        MetalSlice st1 = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
        MetalSlice st2 = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
        MetalSlice left = scratch_.alloc<float>(static_cast<size_t>(L) * d_hid_st);
        MetalSlice right = scratch_.alloc<float>(static_cast<size_t>(L) * d_hid_st);
        MetalSlice outer = scratch_.alloc<float>(static_cast<size_t>(LL) * (d_hid_st * d_hid_st));
        MetalSlice gate = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);

        rf_layernorm(ctx_, d_state, w.norm_state_w, w.norm_state_b, st1, L, C_state);
        rf_layernorm(ctx_, st1, w.norm_state_w, w.norm_state_b, st2, L, C_state);
        rf_linear(ctx_, st2, w.proj_left_w, &w.proj_left_b, left, L, d_hid_st, C_state, pm, scratch_);
        rf_linear(ctx_, st2, w.proj_right_w, &w.proj_right_b, right, L, d_hid_st, C_state, pm, scratch_);
        rf_outer_product_ll(ctx_, left, right, outer, L, d_hid_st);
        rf_linear(ctx_, outer, w.to_gate_w, &w.to_gate_b, gate, LL, C_pair, d_hid_st * d_hid_st, pm, scratch_, 2);
        rf_linear(ctx_, d_rbf, w.emb_rbf_w, &w.emb_rbf_b, rbf_proj, LL, C_pair, cfg_.d_rbf, pm, scratch_);
        rf_mul_inplace(ctx_, rbf_proj, gate, static_cast<size_t>(LL) * C_pair);
    }

    run_trimul_add_metal(ctx_, d_pair, w.tri_out, L, C_pair, C_hidden, true, pm, scratch_);
    run_trimul_add_metal(ctx_, d_pair, w.tri_in, L, C_pair, C_hidden, false, pm, scratch_);
    run_biased_axial_attn_add_metal(ctx_, d_pair, rbf_proj, w.row_attn,
                                    L, C_pair, C_pair, n_head, C_hidden, true, false, false, pm, scratch_);
    run_biased_axial_attn_add_metal(ctx_, d_pair, rbf_proj, w.col_attn,
                                    L, C_pair, C_pair, n_head, C_hidden, false, false, false, pm, scratch_);
    run_ffn_add_metal(ctx_, d_pair, w.ff, LL, C_pair, 2 * C_pair, pm, scratch_);
}

void RF2AbEngine::run_str2str(const MetalSlice& d_msa,
                              const MetalSlice& d_pair,
                              const MetalSlice& d_R,
                              const MetalSlice& d_T,
                              const MetalSlice& d_xyz,
                              const MetalSlice& d_state_inout,
                              const MetalSlice* d_alpha_out,
                              const MetalSlice& d_idx,
                              const Str2StrWeights& w, const SE3Config& se3_cfg,
                              int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    int n_node = se3_cfg.l0_in;
    int n_edge = se3_cfg.edge_dim;
    PrecisionMode pm = precision();

    // 1. Node features
    MetalSlice seq_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
    MetalSlice state_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
    MetalSlice node = scratch_.alloc<float>(static_cast<size_t>(L) * n_node);
    MetalSlice node_tmp = scratch_.alloc<float>(static_cast<size_t>(L) * n_node);
    MetalSlice node_ln = scratch_.alloc<float>(static_cast<size_t>(L) * n_node);

    rf_layernorm(ctx_, d_msa, w.norm_msa_w, w.norm_msa_b, seq_n, L, C_msa);
    rf_layernorm(ctx_, d_state_inout, w.norm_state_w, w.norm_state_b, state_n, L, C_state);
    rf_linear(ctx_, seq_n, w.embed_node1_w, &w.embed_node1_b, node, L, n_node, C_msa, pm, scratch_);
    rf_linear(ctx_, state_n, w.embed_node2_w, &w.embed_node2_b, node_tmp, L, n_node, C_state, pm, scratch_);
    rf_add_inplace(ctx_, node, node_tmp, static_cast<size_t>(L) * n_node);
    run_ffn_add_metal(ctx_, node, w.ff_node, L, n_node, 2 * n_node, pm, scratch_);
    rf_layernorm(ctx_, node, w.norm_node_w, w.norm_node_b, node_ln, L, n_node);

    // 2. Edge features
    MetalSlice edge_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);
    {
        MetalArenaScope se_s(scratch_);
        MetalSlice pair_n = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice rbf_seq = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 1));
        MetalSlice edge = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);
        MetalSlice edge_tmp = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);

        rf_pairwise_rbf_seqsep(ctx_, d_xyz, d_idx, rbf_seq, L, 3, 1, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        rf_layernorm(ctx_, d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair);
        rf_linear(ctx_, pair_n, w.embed_edge1_w, &w.embed_edge1_b, edge, LL, n_edge, C_pair, pm, scratch_);
        rf_linear(ctx_, rbf_seq, w.embed_edge2_w, &w.embed_edge2_b, edge_tmp, LL, n_edge, cfg_.d_rbf + 1, pm, scratch_);
        rf_add_inplace(ctx_, edge, edge_tmp, static_cast<size_t>(LL) * n_edge);
        run_ffn_add_metal(ctx_, edge, w.ff_edge, LL, n_edge, 2 * n_edge, pm, scratch_);
        rf_layernorm(ctx_, edge, w.norm_edge_w, w.norm_edge_b, edge_ln, LL, n_edge);
    }

    // 3. Build zero-DGL graph
    int E = 0;
    MetalSlice d_src, d_dst, d_rel_pos, d_edge_feats;
    if (top_k <= 0 || top_k >= L - 1) {
        E = L * (L - 1);
        d_src = scratch_.alloc<int32_t>(std::max(E, 1));
        d_dst = scratch_.alloc<int32_t>(std::max(E, 1));
        d_rel_pos = scratch_.alloc<float>(static_cast<size_t>(std::max(E, 1)) * 3);
        d_edge_feats = scratch_.alloc<float>(static_cast<size_t>(std::max(E, 1)) * n_edge);
        rf_build_full_graph_edges(ctx_, d_xyz, edge_ln, d_src, d_dst, d_rel_pos, d_edge_feats, L, 3, 1, n_edge);
    } else {
        MetalSlice d_D = scratch_.alloc<float>(LL);
        MetalSlice d_adj = scratch_.alloc<uint8_t>(LL);
        MetalSlice d_rcnt = scratch_.alloc<int32_t>(L);
        MetalSlice d_roff = scratch_.alloc<int32_t>(L + 1);
        rf_compute_topk_adj(ctx_, d_xyz, d_idx, d_D, d_adj, L, 3, 1, top_k, 32);
        rf_count_adj_rows(ctx_, d_adj, d_rcnt, L);
        flush_batch(); // unified memory read without memcpy!
        const int32_t* cnt = d_rcnt.ptr<int32_t>();
        int32_t* off = d_roff.ptr<int32_t>();
        off[0] = 0;
        for (int i = 0; i < L; ++i) off[i + 1] = off[i] + cnt[i];
        E = off[L];
        d_src = scratch_.alloc<int32_t>(std::max(E, 1));
        d_dst = scratch_.alloc<int32_t>(std::max(E, 1));
        d_rel_pos = scratch_.alloc<float>(static_cast<size_t>(std::max(E, 1)) * 3);
        d_edge_feats = scratch_.alloc<float>(static_cast<size_t>(std::max(E, 1)) * n_edge);
        rf_fill_topk_edges(ctx_, d_adj, d_roff, d_xyz, edge_ln, d_src, d_dst, d_rel_pos, d_edge_feats, L, n_edge);
    }

    MetalSlice d_dst_off = scratch_.alloc<int32_t>(L + 1);
    MetalSlice d_dst_eid = scratch_.alloc<int32_t>(std::max(E, 1));
    if (top_k <= 0 || top_k >= L - 1) {
        build_full_graph_dst_csr_metal(ctx_, L, d_dst_off, d_dst_eid);
    } else {
        build_dst_csr_metal(ctx_, d_dst, L, E, d_dst_off, d_dst_eid, scratch_);
    }

    // 4. SE(3)-Transformer forward
    MetalSlice d_l1 = scratch_.alloc<float>(static_cast<size_t>(L) * 6);
    MetalSlice d_shift0 = scratch_.alloc<float>(static_cast<size_t>(L) * se3_cfg.l0_out);
    MetalSlice d_shift1 = scratch_.alloc<float>(static_cast<size_t>(L) * se3_cfg.l1_out * 3);
    uint32_t lu = static_cast<uint32_t>(L);
    ctx_.dispatch_1d("rf2_extract_l1_kernel", L, 256, {{d_xyz, 0}, {d_l1, 1}}, &lu, sizeof(lu), 2);

    SE3Graph graph{L, E, d_src, d_dst, d_rel_pos, d_dst_off, d_dst_eid};
    se3_transformer_forward_metal(ctx_, se3_cfg, w.se3, graph, node_ln, d_l1, d_edge_feats,
                                  d_shift0, d_shift1, pm, scratch_);

    // 5. Update state and rigid frames
    rf_add_arrays(ctx_, state_n, d_shift0, d_state_inout, static_cast<size_t>(L) * C_state);
    rf_update_rigid_from_se3(ctx_, d_shift1, nullptr, d_R, d_T, L, 10.0f, 1.0f);

    if (compute_sc && d_alpha_out) {
        run_sc_pred_metal(ctx_, d_msa, d_state_inout, w.sc_pred, *d_alpha_out, L, C_msa, C_state, 128, pm, scratch_);
    }
}

void RF2AbEngine::run_iter_block(const MetalSlice& d_msa,
                                 const MetalSlice& d_pair,
                                 const MetalSlice& d_R,
                                 const MetalSlice& d_T,
                                 const MetalSlice& d_xyz_in,
                                 const MetalSlice& d_state,
                                 const MetalSlice& d_idx,
                                 const IterBlockWeights& w,
                                 int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    int C_pair = cfg_.d_pair;
    int C_state = cfg_.se3_full.l0_out;
    PrecisionMode pm = precision();

    MetalSlice d_xyz = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_rbf = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
    rf_apply_rigid_bb(ctx_, d_R, d_T, d_xyz_in, d_xyz, L);
    rf_pairwise_rbf(ctx_, d_xyz, nullptr, &d_idx, &w.pos_emb_w, d_rbf, L, 3, 1, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);

    // msa2msa
    {
        MetalArenaScope m2m_s(scratch_);
        MetalSlice pair_rbf = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice rbf_emb = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        rf_layernorm(ctx_, d_pair, w.m2m_norm_pair_w, w.m2m_norm_pair_b, pair_rbf, LL, C_pair);
        rf_linear(ctx_, d_rbf, w.m2m_emb_rbf_w, &w.m2m_emb_rbf_b, rbf_emb, LL, C_pair, cfg_.d_rbf, pm, scratch_);
        rf_add_inplace(ctx_, pair_rbf, rbf_emb, static_cast<size_t>(LL) * C_pair);

        MetalSlice st_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
        rf_layernorm(ctx_, d_state, w.m2m_norm_state_w, w.m2m_norm_state_b, st_n, L, C_state);
        rf_linear(ctx_, st_n, w.m2m_proj_state_w, &w.m2m_proj_state_b, d_msa, L, C_msa, C_state, pm, scratch_, 0, 1.0f);

        run_msa_row_attn_n1_add_metal(ctx_, d_msa, pair_rbf, w.m2m_row_attn,
                                      L, C_msa, C_pair, n_head_msa, C_hidden_msa, pm, scratch_);
        run_msa_col_attn_n1_add_metal(ctx_, d_msa, w.m2m_col_attn,
                                      L, C_msa, n_head_msa, C_hidden_msa, use_global_col, pm, scratch_);
        run_ffn_add_metal(ctx_, d_msa, w.m2m_ff, L, C_msa, 4 * C_msa, pm, scratch_);
    }

    run_msa2pair_n1_add_metal(ctx_, d_msa, d_pair, w.m2p, L, C_msa, C_pair, cfg_.d_hidden / 2, pm, scratch_);
    run_pair_str_to_pair(d_pair, d_rbf, d_state, w.p2p, L, C_pair, cfg_.n_head_pair, cfg_.d_hidden, C_state);
    run_str2str(d_msa, d_pair, d_R, d_T, d_xyz, d_state, nullptr, d_idx,
                w.s2s, cfg_.se3_full, L, C_msa, C_pair, C_state, -1, false);
}

void RF2AbEngine::run_cycle_trunk_on_device(int L, bool apply_mask_recycle, const RF2DebugDump* debug) {
    MetalArenaScope trunk_scope(scratch_);
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;
    PrecisionMode pm = precision();

    // 1. latent_emb + full_emb
    rf_linear(ctx_, d_msa_lat_in_, w_.lat_emb_w, &w_.lat_emb_b, d_msa_, L, C_msa, 48, pm, scratch_);
    struct { uint32_t L, C; } p_lm{static_cast<uint32_t>(L), static_cast<uint32_t>(C_msa)};
    ctx_.dispatch_1d("rf2_add_seq_emb_kernel", static_cast<size_t>(L) * C_msa, 256,
                     {{d_msa_, 0}, {d_seq_, 1}, {w_.lat_emb_q_w, 2}}, &p_lm, sizeof(p_lm), 3);

    struct { uint32_t L, C; } p_lp{static_cast<uint32_t>(L), static_cast<uint32_t>(C_pair)};
    ctx_.dispatch_1d("rf2_init_pair_emb_kernel", static_cast<size_t>(LL) * C_pair, 256,
                     {{d_seq_, 0}, {d_idx_, 1}, {w_.lat_emb_left_w, 2}, {w_.lat_emb_right_w, 3},
                      {w_.lat_pos_emb_w, 4}, {d_pair_, 5}}, &p_lp, sizeof(p_lp), 6);

    struct { uint32_t L, C; } p_ls{static_cast<uint32_t>(L), static_cast<uint32_t>(C_state_top)};
    ctx_.dispatch_1d("rf2_lookup_emb_kernel", static_cast<size_t>(L) * C_state_top, 256,
                     {{d_seq_, 0}, {w_.lat_emb_state_w, 1}, {d_state_top_, 2}}, &p_ls, sizeof(p_ls), 3);

    rf_linear(ctx_, d_msa_full_in_, w_.full_emb_w, &w_.full_emb_b, d_msa_full_, L, C_msa_full, 25, pm, scratch_);
    struct { uint32_t L, C; } p_lf{static_cast<uint32_t>(L), static_cast<uint32_t>(C_msa_full)};
    ctx_.dispatch_1d("rf2_add_seq_emb_kernel", static_cast<size_t>(L) * C_msa_full, 256,
                     {{d_msa_full_, 0}, {d_seq_, 1}, {w_.full_emb_q_w, 2}}, &p_lf, sizeof(p_lf), 3);

    // 2. Recycling
    {
        MetalArenaScope rec_s(scratch_);
        MetalSlice msa_r = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
        MetalSlice pair_r = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice st_r = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
        MetalSlice cb = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
        MetalSlice dist_cb = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        MetalSlice cat_d = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 2 * C_state_top));

        rf_layernorm(ctx_, d_state_prev_, w_.rec_norm_state_w, w_.rec_norm_state_b, st_r, L, C_state_top);
        rf_layernorm(ctx_, d_msa_prev_, w_.rec_norm_msa_w, w_.rec_norm_msa_b, msa_r, L, C_msa);
        rf_layernorm(ctx_, d_pair_prev_, w_.rec_norm_pair_w, w_.rec_norm_pair_b, pair_r, LL, C_pair);

        rf_get_cb(ctx_, d_xyz_prev_, cb, L, 3);
        rf_pairwise_rbf(ctx_, cb, apply_mask_recycle ? &d_mask_rec_ : nullptr, nullptr, nullptr, dist_cb,
                        L, 1, 0, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        rf_concat_pair_1d_1d(ctx_, dist_cb, st_r, cat_d, L, cfg_.d_rbf, C_state_top);
        rf_linear(ctx_, cat_d, w_.rec_proj_dist_w, &w_.rec_proj_dist_b, pair_r,
                  LL, C_pair, cfg_.d_rbf + 2 * C_state_top, pm, scratch_, 0, 1.0f);

        rf_add_inplace(ctx_, d_msa_, msa_r, static_cast<size_t>(L) * C_msa);
        rf_add_inplace(ctx_, d_pair_, pair_r, static_cast<size_t>(LL) * C_pair);
        rf_add_inplace(ctx_, d_state_top_, st_r, static_cast<size_t>(L) * C_state_top);
    }

    // 3. Add precomputed template embeddings
    rf_add_inplace(ctx_, d_pair_, d_templ_pair_add_, static_cast<size_t>(LL) * C_pair);
    rf_add_inplace(ctx_, d_state_top_, d_templ_state_add_, static_cast<size_t>(L) * C_state_top);

    if (debug && debug->dump_cycle0_stages) {
        dump_slice_f32(debug->out_dir + "/cu_c0_templ_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
        dump_slice_f32(debug->out_dir + "/cu_c0_templ_state.f32", d_state_top_, static_cast<size_t>(L) * C_state_top);
    }

    // 4. Simulator (4 extra + 36 main blocks)
    rf_init_rigid_from_bb(ctx_, d_xyz_prev_, d_R_, d_T_, d_xyz_in_, L);
    rf_linear(ctx_, d_state_top_, w_.sim_proj_state_w, &w_.sim_proj_state_b,
              d_state_full_, L, C_state_full, C_state_top, pm, scratch_);

    for (int b = 0; b < cfg_.n_extra_block; ++b) {
        run_iter_block(d_msa_full_, d_pair_, d_R_, d_T_, d_xyz_in_, d_state_full_, d_idx_,
                       w_.extra_blocks[b], L, C_msa_full, cfg_.n_head_msa, 8, true);
        if (debug && debug->dump_cycle0_stages && b == 0) {
            dump_slice_f32(debug->out_dir + "/cu_c0_extra0_msa.f32", d_msa_full_, static_cast<size_t>(L) * C_msa_full);
            dump_slice_f32(debug->out_dir + "/cu_c0_extra0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
            dump_slice_f32(debug->out_dir + "/cu_c0_extra0_state.f32", d_state_full_, static_cast<size_t>(L) * C_state_full);
        }
    }
    flush_batch();
    if (debug && debug->dump_cycle0_stages) {
        dump_slice_f32(debug->out_dir + "/cu_c0_extra_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
    }

    for (int b = 0; b < cfg_.n_main_block; ++b) {
        run_iter_block(d_msa_, d_pair_, d_R_, d_T_, d_xyz_in_, d_state_full_, d_idx_,
                       w_.main_blocks[b], L, C_msa, cfg_.n_head_msa, cfg_.d_hidden, false);
        if (debug && debug->dump_cycle0_stages && b == 0) {
            dump_slice_f32(debug->out_dir + "/cu_c0_main0_msa.f32", d_msa_, static_cast<size_t>(L) * C_msa);
            dump_slice_f32(debug->out_dir + "/cu_c0_main0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
        }
        if ((b + 1) % 6 == 0) flush_batch();
    }
    if (debug && debug->dump_cycle0_stages) {
        dump_slice_f32(debug->out_dir + "/cu_c0_main_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
    }

    rf_linear(ctx_, d_state_full_, w_.sim_proj_state2_w, &w_.sim_proj_state2_b,
              d_state_top_, L, C_state_top, C_state_full, pm, scratch_);
}

std::vector<RF2CycleResult> RF2AbEngine::predict(const RF2Inputs& in,
                                                 int num_recycles,
                                                 int& best_cycle_idx,
                                                 const RF2DebugDump* debug,
                                                 bool /*use_cuda_graph*/) {
    int L = in.L;
    if (L <= 0 || L > 2048) throw std::runtime_error("RF2AbEngine::predict: L must be in [1, 2048]");
    if (num_recycles < 0 || num_recycles > 50) throw std::runtime_error("RF2AbEngine::predict: num_recycles in [0, 50]");

    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    PrecisionMode pm = precision();

    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);

    // Unified memory direct upload
    std::memcpy(d_msa_lat_in_.ptr<float>(), in.msa_latent, static_cast<size_t>(L) * 48 * sizeof(float));
    std::memcpy(d_msa_full_in_.ptr<float>(), in.msa_full, static_cast<size_t>(L) * 25 * sizeof(float));
    std::memcpy(d_seq_.ptr<int32_t>(), in.seq, static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_idx_.ptr<int32_t>(), in.idx, static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_t1d_.ptr<float>(), in.t1d, static_cast<size_t>(L) * cfg_.d_t1d * sizeof(float));
    std::memcpy(d_t2d_.ptr<float>(), in.t2d, static_cast<size_t>(LL) * cfg_.d_t2d * sizeof(float));
    std::memcpy(d_xyz_t_.ptr<float>(), in.xyz_t_ca, static_cast<size_t>(L) * 3 * sizeof(float));
    std::memcpy(d_alpha_t_.ptr<float>(), in.alpha_t, static_cast<size_t>(L) * 30 * sizeof(float));
    std::memcpy(d_mask_t_.ptr<float>(), in.mask_t, static_cast<size_t>(LL) * sizeof(float));
    std::memcpy(d_xyz_prev_.ptr<float>(), in.xyz_prev_bb, static_cast<size_t>(L) * 9 * sizeof(float));
    if (in.mask_recycle) {
        std::memcpy(d_mask_rec_.ptr<float>(), in.mask_recycle, static_cast<size_t>(LL) * sizeof(float));
    } else {
        std::memset(d_mask_rec_.ptr<float>(), 0, static_cast<size_t>(LL) * sizeof(float));
    }
    std::memset(d_msa_prev_.ptr<float>(), 0, static_cast<size_t>(L) * C_msa * sizeof(float));
    std::memset(d_pair_prev_.ptr<float>(), 0, static_cast<size_t>(LL) * C_pair * sizeof(float));
    std::memset(d_state_prev_.ptr<float>(), 0, static_cast<size_t>(L) * C_state_top * sizeof(float));

    ctx_.begin_batch();

    // Precompute invariant template additions (T=1 exact!)
    {
        MetalArenaScope tmpl_s(scratch_);
        int d_t_in = cfg_.d_t2d + 2 * cfg_.d_t1d;
        MetalSlice templ_in = scratch_.alloc<float>(static_cast<size_t>(LL) * d_t_in);
        MetalSlice templ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        MetalSlice templ_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        MetalSlice rbf_t = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        MetalSlice t_state = scratch_.alloc<float>(static_cast<size_t>(L) * 32);

        rf_concat_pair_1d_1d(ctx_, d_t2d_, d_t1d_, templ_in, L, cfg_.d_t2d, cfg_.d_t1d);
        rf_linear(ctx_, templ_in, w_.tmpl_emb_w, &w_.tmpl_emb_b, templ, LL, cfg_.d_templ, d_t_in, pm, scratch_);
        rf_pairwise_rbf(ctx_, d_xyz_t_, &d_mask_t_, nullptr, nullptr, rbf_t, L, 1, 0, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        rf_linear(ctx_, d_t1d_, w_.tmpl_stack_proj_t1d_w, &w_.tmpl_stack_proj_t1d_b,
                  t_state, L, 32, cfg_.d_t1d, pm, scratch_);

        for (int b = 0; b < 2; ++b) {
            run_pair_str_to_pair(templ, rbf_t, t_state, w_.tmpl_blocks[b],
                                 L, cfg_.d_templ, cfg_.n_head_templ, cfg_.d_hidden_templ, 32);
        }
        rf_layernorm(ctx_, templ, w_.tmpl_stack_norm_w, w_.tmpl_stack_norm_b, templ_ln, LL, cfg_.d_templ);

        int hd_t = cfg_.n_head_templ * cfg_.d_hidden_templ;
        MetalSlice tv = scratch_.alloc<float>(static_cast<size_t>(LL) * hd_t);
        rf_linear(ctx_, templ_ln, w_.tmpl_attn_v_w, nullptr, tv, LL, hd_t, cfg_.d_templ, pm, scratch_);
        rf_linear(ctx_, tv, w_.tmpl_attn_out_w, &w_.tmpl_attn_out_b, d_templ_pair_add_, LL, C_pair, hd_t, pm, scratch_);

        MetalSlice t1d_a = scratch_.alloc<float>(static_cast<size_t>(L) * (cfg_.d_t1d + 30));
        MetalSlice t1d_tor = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.d_templ);
        MetalSlice tor_v = scratch_.alloc<float>(static_cast<size_t>(L) * hd_t);
        rf_concat_last_dim(ctx_, d_t1d_, d_alpha_t_, t1d_a, L, cfg_.d_t1d, 30);
        rf_linear(ctx_, t1d_a, w_.tmpl_proj_t1d_w, &w_.tmpl_proj_t1d_b,
                  t1d_tor, L, cfg_.d_templ, cfg_.d_t1d + 30, pm, scratch_);
        rf_linear(ctx_, t1d_tor, w_.tmpl_attn_tor_v_w, nullptr, tor_v, L, hd_t, cfg_.d_templ, pm, scratch_);
        rf_linear(ctx_, tor_v, w_.tmpl_attn_tor_out_w, &w_.tmpl_attn_tor_out_b,
                  d_templ_state_add_, L, C_state_top, hd_t, pm, scratch_);
    }
    flush_batch();

    std::vector<RF2CycleResult> results;
    results.reserve(num_recycles + 1);
    best_cycle_idx = 0;
    float best_plddt = -1.0f;

    for (int cyc = 0; cyc <= num_recycles; ++cyc) {
        MetalArenaScope cyc_scope(scratch_);
        run_cycle_trunk_on_device(L, (cyc == 0 && in.mask_recycle != nullptr), (cyc == 0) ? debug : nullptr);

        for (int r = 0; r < cfg_.n_ref_block; ++r) {
            rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_in_, d_xyz_cur_, L);
            bool last_ref = (r == cfg_.n_ref_block - 1);
            run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_,
                        last_ref ? &d_alpha_ : nullptr,
                        d_idx_, w_.str_refiner, cfg_.se3_topk, L, C_msa, C_pair, C_state_top, 64, last_ref);
        }

        rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_in_, d_xyz_cur_, L);

        // Auxiliary heads: PAE & LDDT
        rf_linear(ctx_, d_pair_, w_.pae_proj_w, &w_.pae_proj_b, d_logits_pae_, LL, 64, C_pair, pm, scratch_);
        {
            MetalArenaScope ld_s(scratch_);
            MetalSlice st_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
            MetalSlice h1 = scratch_.alloc<float>(static_cast<size_t>(L) * 128);
            MetalSlice h2 = scratch_.alloc<float>(static_cast<size_t>(L) * 128);
            rf_layernorm(ctx_, d_state_top_, w_.lddt_norm_w, w_.lddt_norm_b, st_n, L, C_state_top);
            rf_linear(ctx_, st_n, w_.lddt_l1_w, &w_.lddt_l1_b, h1, L, 128, C_state_top, pm, scratch_, 1);
            rf_linear(ctx_, h1, w_.lddt_l2_w, &w_.lddt_l2_b, h2, L, 128, 128, pm, scratch_, 1);
            rf_linear(ctx_, h2, w_.lddt_proj_w, &w_.lddt_proj_b, d_logits_lddt_, L, 50, 128, pm, scratch_);
        }

        ctx_.commit_and_wait();

        if (debug && debug->dump_cycle0_stages && cyc == 0) {
            dump_slice_f32(debug->out_dir + "/cu_c0_msa_out.f32", d_msa_, static_cast<size_t>(L) * C_msa);
            dump_slice_f32(debug->out_dir + "/cu_c0_pair_out.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
            dump_slice_f32(debug->out_dir + "/cu_c0_state_out.f32", d_state_top_, static_cast<size_t>(L) * C_state_top);
            dump_slice_f32(debug->out_dir + "/cu_c0_alpha.f32", d_alpha_, static_cast<size_t>(L) * 20);
            dump_slice_f32(debug->out_dir + "/cu_c0_xyz_bb.f32", d_xyz_cur_, static_cast<size_t>(L) * 9);
            dump_slice_f32(debug->out_dir + "/cu_c0_logits_pae.f32", d_logits_pae_, static_cast<size_t>(LL) * 64);
            dump_slice_f32(debug->out_dir + "/cu_c0_logits_lddt.f32", d_logits_lddt_, static_cast<size_t>(L) * 50);
        }

        RF2CycleResult res;
        res.cycle = cyc;
        res.xyz_bb.assign(d_xyz_cur_.ptr<float>(), d_xyz_cur_.ptr<float>() + L * 9);
        res.alpha.assign(d_alpha_.ptr<float>(), d_alpha_.ptr<float>() + L * 20);
        res.logits_pae.assign(d_logits_pae_.ptr<float>(), d_logits_pae_.ptr<float>() + static_cast<size_t>(LL) * 64);
        res.logits_lddt.assign(d_logits_lddt_.ptr<float>(), d_logits_lddt_.ptr<float>() + L * 50);
        compute_rf2_metrics_host(res.logits_pae, res.logits_lddt, in.same_chain, L, res.mean_plddt, res.i_pae);

        if (res.mean_plddt > best_plddt) {
            best_plddt = res.mean_plddt;
            best_cycle_idx = cyc;
        }
        if (debug && cyc == num_recycles) {
            dump_slice_f32(debug->out_dir + "/cu_final_xyz_bb.f32", d_xyz_cur_, static_cast<size_t>(L) * 9);
            dump_slice_f32(debug->out_dir + "/cu_final_logits_pae.f32", d_logits_pae_, static_cast<size_t>(LL) * 64);
            dump_slice_f32(debug->out_dir + "/cu_final_logits_lddt.f32", d_logits_lddt_, static_cast<size_t>(L) * 50);
        }
        results.push_back(std::move(res));

        if (cyc < num_recycles) {
            ctx_.begin_batch();
            ctx_.copy(d_msa_prev_, d_msa_, static_cast<size_t>(L) * C_msa * sizeof(float));
            ctx_.copy(d_pair_prev_, d_pair_, static_cast<size_t>(LL) * C_pair * sizeof(float));
            ctx_.copy(d_state_prev_, d_state_top_, static_cast<size_t>(L) * C_state_top * sizeof(float));
            uint32_t lu = static_cast<uint32_t>(L);
            ctx_.dispatch_1d("rf2_idealize_bb_kernel", L, 256,
                             {{d_seq_, 0}, {d_xyz_cur_, 1}, {d_xyz_prev_, 2}}, &lu, sizeof(lu), 3);
        }
    }

    return results;
}

}  // namespace rfantibody
}  // namespace vprot
