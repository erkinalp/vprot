#include "se3_metal.hpp"

#include <algorithm>

namespace vprot {
namespace rfantibody {

using namespace vprot::metal;

namespace {

RadialMLPWeights bind_radial(const MetalWeightSlab& s, const std::string& p) {
    RadialMLPWeights r{};
    r.w0 = bind_mat(s, p + "radial_func.net.0.weight");
    r.b0 = s.f32(p + "radial_func.net.0.bias");
    r.ln0_w = s.f32(p + "radial_func.net.1.weight");
    r.ln0_b = s.f32(p + "radial_func.net.1.bias");
    r.w1 = bind_mat(s, p + "radial_func.net.3.weight");
    r.b1 = s.f32(p + "radial_func.net.3.bias");
    r.ln1_w = s.f32(p + "radial_func.net.4.weight");
    r.ln1_b = s.f32(p + "radial_func.net.4.bias");
    r.w2 = bind_mat(s, p + "radial_func.net.6.weight");
    return r;
}

void run_radial_mlp_hid(MetalContext& ctx,
                        const MetalSlice& inv_edge,
                        const RadialMLPWeights& w,
                        const MetalSlice& hid_out,
                        int E, int in_dim, int mid_dim,
                        PrecisionMode mode,
                        MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice tmp1 = scratch.alloc<float>(static_cast<size_t>(E) * mid_dim);
    MetalSlice tmp2 = scratch.alloc<float>(static_cast<size_t>(E) * mid_dim);
    rf_linear(ctx, inv_edge, w.w0, &w.b0, tmp1, E, mid_dim, in_dim, mode, scratch);
    rf_layernorm(ctx, tmp1, w.ln0_w, w.ln0_b, tmp2, E, mid_dim, /*relu_out=*/true);
    rf_linear(ctx, tmp2, w.w1, &w.b1, tmp1, E, mid_dim, mid_dim, mode, scratch);
    rf_layernorm(ctx, tmp1, w.ln1_w, w.ln1_b, hid_out, E, mid_dim, /*relu_out=*/true);
}

void run_radial_mlp_full(MetalContext& ctx,
                         const MetalSlice& inv_edge,
                         const RadialMLPWeights& w,
                         const MetalSlice& out,
                         int E_chunk, int in_dim, int mid_dim, int out_dim,
                         PrecisionMode mode,
                         MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice hid = scratch.alloc<float>(static_cast<size_t>(E_chunk) * mid_dim);
    run_radial_mlp_hid(ctx, inv_edge, w, hid, E_chunk, in_dim, mid_dim, mode, scratch);
    rf_linear(ctx, hid, w.w2, nullptr, out, E_chunk, out_dim, mid_dim, mode, scratch);
}

void run_se3_linear(MetalContext& ctx,
                    const MetalSlice& x, const MetalSlice& W, const MetalSlice& out,
                    int N, int c_in, int c_out, int dim) {
    struct { uint32_t N, c_in, c_out, dim; } p{
        static_cast<uint32_t>(N), static_cast<uint32_t>(c_in),
        static_cast<uint32_t>(c_out), static_cast<uint32_t>(dim)
    };
    ctx.dispatch_1d("se3_linear_kernel", static_cast<size_t>(N) * c_out * dim, 256,
                    {{x, 0}, {W, 1}, {out, 2}}, &p, sizeof(p), 3);
}

}  // namespace

SE3Weights bind_se3_weights_metal(const MetalWeightSlab& slab,
                                  const std::string& prefix,
                                  const SE3Config& cfg) {
    SE3Weights w{};
    std::string g0 = prefix + "graph_modules.0.";
    w.kv_in0 = bind_radial(slab, g0 + "to_key_value.conv_in.0.");
    w.kv_in1 = bind_radial(slab, g0 + "to_key_value.conv_in.1.");
    w.q_w0 = slab.f32(g0 + "to_query.weights.0");
    w.q_w1 = slab.f32(g0 + "to_query.weights.1");
    w.proj_w0 = slab.f32(g0 + "project.weights.0");
    w.proj_w1 = slab.f32(g0 + "project.weights.1");

    std::string g1 = prefix + "graph_modules.1.";
    w.gn_w = slab.f32(g1 + "group_norm.weight");
    w.gn_b = slab.f32(g1 + "group_norm.bias");

    std::string g2 = prefix + "graph_modules.2.";
    if (cfg.final_layer == FinalLayerMode::LIN) {
        w.fin_lin_w0 = slab.f32(g2 + "weights.0");
        w.fin_lin_w1 = slab.f32(g2 + "weights.1");
    } else {
        w.fin_conv_out0 = bind_radial(slab, g2 + "conv_out.0.");
        w.fin_conv_out1 = bind_radial(slab, g2 + "conv_out.1.");
        w.fin_self_w0 = slab.f32(g2 + "to_kernel_self.0");
        w.fin_self_w1 = slab.f32(g2 + "to_kernel_self.1");
    }
    return w;
}

void build_dst_csr_metal(MetalContext& ctx,
                         const MetalSlice& d_dst, int N, int E,
                         const MetalSlice& d_dst_offsets,
                         const MetalSlice& d_dst_edge_ids,
                         MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice counts = scratch.alloc<int32_t>(std::max(N, 1));
    MetalSlice cursors = scratch.alloc<int32_t>(std::max(N, 1));
    ctx.fill_zero(counts, static_cast<size_t>(std::max(N, 1)) * sizeof(int32_t));
    if (E > 0) {
        uint32_t eu = static_cast<uint32_t>(E);
        ctx.dispatch_1d("se3_count_dst_kernel", E, 256, {{d_dst, 0}, {counts, 1}}, &eu, sizeof(eu), 2);
    }
    int32_t ni = N;
    ctx.dispatch_1d("se3_exclusive_scan_small_kernel", 1, 1,
                    {{counts, 0}, {d_dst_offsets, 1}, {cursors, 2}}, &ni, sizeof(ni), 3);
    if (E > 0) {
        uint32_t eu = static_cast<uint32_t>(E);
        ctx.dispatch_1d("se3_scatter_dst_edges_kernel", E, 256,
                        {{d_dst, 0}, {cursors, 1}, {d_dst_edge_ids, 2}}, &eu, sizeof(eu), 3);
    }
}

void build_full_graph_dst_csr_metal(MetalContext& ctx, int N,
                                    const MetalSlice& d_dst_offsets,
                                    const MetalSlice& d_dst_edge_ids) {
    int total = std::max(N + 1, N * std::max(N - 1, 0));
    if (total <= 0) return;
    int32_t ni = N;
    ctx.dispatch_1d("se3_build_full_graph_dst_csr_kernel", total, 256,
                    {{d_dst_offsets, 0}, {d_dst_edge_ids, 1}}, &ni, sizeof(ni), 2);
}

void compute_se3_basis_deg1_metal(MetalContext& ctx,
                                  const MetalSlice& d_rel_pos, int E,
                                  const MetalSlice* d_basis_in0,
                                  const MetalSlice* d_basis_in1,
                                  const MetalSlice* d_basis_out0,
                                  const MetalSlice* d_basis_out1) {
    if (E <= 0) return;
    uint32_t mask = (d_basis_in0 ? 1u : 0u) | (d_basis_in1 ? 2u : 0u)
                  | (d_basis_out0 ? 4u : 0u) | (d_basis_out1 ? 8u : 0u);
    struct { uint32_t E, write_mask; } p{static_cast<uint32_t>(E), mask};
    MetalSlice b0 = d_basis_in0 ? *d_basis_in0 : d_rel_pos;
    MetalSlice b1 = d_basis_in1 ? *d_basis_in1 : d_rel_pos;
    MetalSlice b2 = d_basis_out0 ? *d_basis_out0 : d_rel_pos;
    MetalSlice b3 = d_basis_out1 ? *d_basis_out1 : d_rel_pos;
    ctx.dispatch_1d("se3_compute_basis_deg1_kernel", E, 256,
                    {{d_rel_pos, 0}, {b0, 1}, {b1, 2}, {b2, 3}, {b3, 4}}, &p, sizeof(p), 5);
}

void se3_transformer_forward_metal(MetalContext& ctx,
                                   const SE3Config& cfg,
                                   const SE3Weights& w,
                                   const SE3Graph& graph,
                                   const MetalSlice& d_x0,
                                   const MetalSlice& d_x1,
                                   const MetalSlice& d_e0,
                                   const MetalSlice& d_out0,
                                   const MetalSlice& d_out1,
                                   PrecisionMode mode,
                                   MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    int N = graph.N;
    int E = graph.E;
    int C_hid = cfg.num_channels;
    int C_val = C_hid / cfg.channels_div;
    int E_in = cfg.edge_dim + 1;
    int mid = cfg.mid_dim;
    int d_head = (C_val / cfg.num_heads) * 4;
    bool use_fast = (mode == PrecisionMode::Fast);
    bool use_factorized = use_fast && (mid == 32) && (cfg.l1_in <= 4) && (d_head <= 32);

    // 1. Populated invariant edge features [E, edge_dim + 1]
    MetalSlice d_inv_edge = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * E_in);
    if (E > 0) {
        struct { uint32_t E, E_dim, mode; } pe{
            static_cast<uint32_t>(E), static_cast<uint32_t>(cfg.edge_dim),
            static_cast<uint32_t>(cfg.populate_edge)
        };
        ctx.dispatch_1d("se3_populate_edge_features_kernel", E, 256,
                        {{d_e0, 0}, {graph.d_rel_pos, 1}, {d_inv_edge, 2}}, &pe, sizeof(pe), 3);
    }

    // 2. ConvSE3 (to_key_value) -> d_kv (FP16 in factorized fast mode, FP32 in exact mode)
    MetalSlice d_kv_f16;
    MetalSlice d_kv;
    if (use_factorized) {
        d_kv_f16 = scratch.alloc<uint16_t>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4);
        if (E > 0) {
            MetalArenaScope s_kv(scratch);
            size_t tot_t0 = static_cast<size_t>(N) * (2 * C_val) * 2 * mid;
            MetalSlice d_T0 = scratch.alloc<float>(tot_t0);
            struct { uint32_t N, c_in, c_out, mid; } pf{
                static_cast<uint32_t>(N), static_cast<uint32_t>(cfg.l0_in),
                static_cast<uint32_t>(2 * C_val), static_cast<uint32_t>(mid)
            };
            ctx.dispatch_1d("se3_factorize_in0_kernel", tot_t0, 256,
                            {{d_x0, 0}, {w.kv_in0.w2.f32, 1}, {d_T0, 2}}, &pf, sizeof(pf), 3);

            MetalSlice d_hid0 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
            MetalSlice d_hid1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
            run_radial_mlp_hid(ctx, d_inv_edge, w.kv_in0, d_hid0, E, E_in, mid, mode, scratch);
            run_radial_mlp_hid(ctx, d_inv_edge, w.kv_in1, d_hid1, E, E_in, mid, mode, scratch);

            // 128 threads = 4 simdgroups = 4 edges per threadgroup
            uint32_t tgs = static_cast<uint32_t>((E + 3) / 4);
            struct { uint32_t E, c_out, c_in1; } pkv{
                static_cast<uint32_t>(E), static_cast<uint32_t>(2 * C_val), static_cast<uint32_t>(cfg.l1_in)
            };
            ctx.dispatch_grid("se3_fused_kv01_simd_kernel", tgs, 1, 1, 128, 1, 1,
                              {{d_T0, 0}, {d_x1, 1}, {w.kv_in1.w2.f32, 2}, {d_hid0, 3}, {d_hid1, 4},
                               {graph.d_src, 5}, {graph.d_rel_pos, 6}, {d_kv_f16, 7}},
                              &pkv, sizeof(pkv), 8);
        }
    } else {
        d_kv = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4);
        MetalArenaScope s_kv(scratch);
        constexpr int kEdgeChunk = 32768;
        int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
        int rw0_dim = (2 * C_val) * cfg.l0_in * 2;
        int rw1_dim = (2 * C_val) * cfg.l1_in * 4;
        int rw_max = std::max(rw0_dim, rw1_dim);

        MetalSlice d_b_in0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
        MetalSlice d_b_in1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
        MetalSlice d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);

        for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
            int ec = std::min(kEdgeChunk, E - e0_idx);
            MetalSlice rp_c = graph.d_rel_pos.subslice(static_cast<size_t>(e0_idx) * 3 * sizeof(float),
                                                       static_cast<size_t>(ec) * 3 * sizeof(float));
            compute_se3_basis_deg1_metal(ctx, rp_c, ec, &d_b_in0, &d_b_in1, nullptr, nullptr);

            MetalSlice inv_e_c = d_inv_edge.subslice(static_cast<size_t>(e0_idx) * E_in * sizeof(float),
                                                     static_cast<size_t>(ec) * E_in * sizeof(float));
            MetalSlice src_c = graph.d_src.subslice(static_cast<size_t>(e0_idx) * sizeof(int32_t),
                                                    static_cast<size_t>(ec) * sizeof(int32_t));
            MetalSlice kv_c = d_kv.subslice(static_cast<size_t>(e0_idx) * (2 * C_val) * 4 * sizeof(float),
                                            static_cast<size_t>(ec) * (2 * C_val) * 4 * sizeof(float));

            size_t tot_kv = static_cast<size_t>(ec) * (2 * C_val) * 4;
            run_radial_mlp_full(ctx, inv_e_c, w.kv_in0, d_rw, ec, E_in, mid, rw0_dim, mode, scratch);
            struct { uint32_t E_chunk, c_in, c_out, in_dim, freq, out_dim, accumulate; } pvc0{
                static_cast<uint32_t>(ec), static_cast<uint32_t>(cfg.l0_in), static_cast<uint32_t>(2 * C_val),
                1u, 2u, 4u, 0u
            };
            ctx.dispatch_1d("se3_versatile_conv_single_deg_kernel", tot_kv, 256,
                            {{d_x0, 0}, {src_c, 1}, {d_rw, 2}, {d_b_in0, 3}, {kv_c, 4}},
                            &pvc0, sizeof(pvc0), 5);

            run_radial_mlp_full(ctx, inv_e_c, w.kv_in1, d_rw, ec, E_in, mid, rw1_dim, mode, scratch);
            struct { uint32_t E_chunk, c_in, c_out, in_dim, freq, out_dim, accumulate; } pvc1{
                static_cast<uint32_t>(ec), static_cast<uint32_t>(cfg.l1_in), static_cast<uint32_t>(2 * C_val),
                3u, 4u, 4u, 1u
            };
            ctx.dispatch_1d("se3_versatile_conv_single_deg_kernel", tot_kv, 256,
                            {{d_x1, 0}, {src_c, 1}, {d_rw, 2}, {d_b_in1, 3}, {kv_c, 4}},
                            &pvc1, sizeof(pvc1), 5);
        }
    }

    // 3. Query projection + fuse Q [N, C_val, 4]
    MetalSlice d_q0 = scratch.alloc<float>(static_cast<size_t>(N) * C_val);
    MetalSlice d_q1 = scratch.alloc<float>(static_cast<size_t>(N) * C_val * 3);
    MetalSlice d_Q = scratch.alloc<float>(static_cast<size_t>(N) * C_val * 4);
    run_se3_linear(ctx, d_x0, w.q_w0, d_q0, N, cfg.l0_in, C_val, 1);
    run_se3_linear(ctx, d_x1, w.q_w1, d_q1, N, cfg.l1_in, C_val, 3);
    struct { uint32_t N, C_val; } pq{static_cast<uint32_t>(N), static_cast<uint32_t>(C_val)};
    ctx.dispatch_1d("se3_fuse_q01_kernel", static_cast<size_t>(N) * C_val, 256,
                    {{d_q0, 0}, {d_q1, 1}, {d_Q, 2}}, &pq, sizeof(pq), 3);

    // 4. Zero-DGL Fused AttentionSE3
    MetalSlice d_z0 = scratch.alloc<float>(static_cast<size_t>(N) * C_val);
    MetalSlice d_z1 = scratch.alloc<float>(static_cast<size_t>(N) * C_val * 3);
    struct { uint32_t N, C_val, num_heads; } pa{
        static_cast<uint32_t>(N), static_cast<uint32_t>(C_val), static_cast<uint32_t>(cfg.num_heads)
    };
    if (use_factorized) {
        ctx.dispatch_grid("se3_fused_attention_online_f16_kernel",
                          static_cast<uint32_t>(N * cfg.num_heads), 1, 1, 128, 1, 1,
                          {{d_kv_f16, 0}, {d_Q, 1}, {graph.d_dst_offsets, 2}, {graph.d_dst_edge_ids, 3},
                           {d_z0, 4}, {d_z1, 5}}, &pa, sizeof(pa), 6);
    } else {
        ctx.dispatch_grid("se3_fused_attention_f32_kernel",
                          static_cast<uint32_t>(N * cfg.num_heads), 1, 1, 128, 1, 1,
                          {{d_kv, 0}, {d_Q, 1}, {graph.d_dst_offsets, 2}, {graph.d_dst_edge_ids, 3},
                           {d_z0, 4}, {d_z1, 5}}, &pa, sizeof(pa), 6);
    }

    // 5. Residual concat [z, x] + project LinearSE3 -> h0 [N, C_hid], h1 [N, C_hid, 3]
    int cat0 = C_val + cfg.l0_in;
    int cat1 = C_val + cfg.l1_in;
    MetalSlice d_cat0 = scratch.alloc<float>(static_cast<size_t>(N) * cat0);
    MetalSlice d_cat1 = scratch.alloc<float>(static_cast<size_t>(N) * cat1 * 3);
    MetalSlice d_h0 = scratch.alloc<float>(static_cast<size_t>(N) * C_hid);
    MetalSlice d_h1 = scratch.alloc<float>(static_cast<size_t>(N) * C_hid * 3);

    struct { uint32_t N, ca, cb, dim; } pc0{
        static_cast<uint32_t>(N), static_cast<uint32_t>(C_val), static_cast<uint32_t>(cfg.l0_in), 1u
    };
    struct { uint32_t N, ca, cb, dim; } pc1{
        static_cast<uint32_t>(N), static_cast<uint32_t>(C_val), static_cast<uint32_t>(cfg.l1_in), 3u
    };
    ctx.dispatch_1d("se3_concat_channels_kernel", static_cast<size_t>(N) * cat0, 256,
                    {{d_z0, 0}, {d_x0, 1}, {d_cat0, 2}}, &pc0, sizeof(pc0), 3);
    ctx.dispatch_1d("se3_concat_channels_kernel", static_cast<size_t>(N) * cat1 * 3, 256,
                    {{d_z1, 0}, {d_x1, 1}, {d_cat1, 2}}, &pc1, sizeof(pc1), 3);

    run_se3_linear(ctx, d_cat0, w.proj_w0, d_h0, N, cat0, C_hid, 1);
    run_se3_linear(ctx, d_cat1, w.proj_w1, d_h1, N, cat1, C_hid, 3);

    // 6. NormSE3
    uint32_t n_tg = 64;
    while (n_tg < static_cast<uint32_t>(C_hid) && n_tg < 256u) n_tg <<= 1u;
    struct { uint32_t N, C_hid; } pn{static_cast<uint32_t>(N), static_cast<uint32_t>(C_hid)};
    ctx.dispatch_grid("se3_norm_deg1_kernel", static_cast<uint32_t>(N), 1, 1, n_tg, 1, 1,
                      {{d_h0, 0}, {d_h1, 1}, {w.gn_w, 2}, {w.gn_b, 3}}, &pn, sizeof(pn), 4);

    // 7. Final layer: LinearSE3 (RF2_Ab) or ConvSE3 (RFdiffusion_Ab)
    if (cfg.final_layer == FinalLayerMode::LIN) {
        run_se3_linear(ctx, d_h0, w.fin_lin_w0, d_out0, N, C_hid, cfg.l0_out, 1);
        run_se3_linear(ctx, d_h1, w.fin_lin_w1, d_out1, N, C_hid, cfg.l1_out, 3);
    } else {
        MetalSlice d_eout0 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l0_out);
        MetalSlice d_eout1 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l1_out * 3);

        if (use_factorized) {
            if (E > 0) {
                MetalArenaScope s_fin(scratch);
                size_t tot_tf0 = static_cast<size_t>(N) * cfg.l0_out * 4 * mid;
                size_t tot_tf1 = static_cast<size_t>(N) * cfg.l1_out * 10 * mid;
                MetalSlice d_Tf0 = scratch.alloc<float>(tot_tf0);
                MetalSlice d_Tf1 = scratch.alloc<float>(tot_tf1);
                struct { uint32_t N, c_in, c_out, mid; } pf0{
                    static_cast<uint32_t>(N), static_cast<uint32_t>(C_hid),
                    static_cast<uint32_t>(cfg.l0_out), static_cast<uint32_t>(mid)
                };
                struct { uint32_t N, c_in, c_out, mid; } pf1{
                    static_cast<uint32_t>(N), static_cast<uint32_t>(C_hid),
                    static_cast<uint32_t>(cfg.l1_out), static_cast<uint32_t>(mid)
                };
                ctx.dispatch_1d("se3_factorize_fin0_kernel", tot_tf0, 256,
                                {{d_h0, 0}, {d_h1, 1}, {w.fin_conv_out0.w2.f32, 2}, {d_Tf0, 3}},
                                &pf0, sizeof(pf0), 4);
                ctx.dispatch_1d("se3_factorize_fin1_kernel", tot_tf1, 256,
                                {{d_h0, 0}, {d_h1, 1}, {w.fin_conv_out1.w2.f32, 2}, {d_Tf1, 3}},
                                &pf1, sizeof(pf1), 4);

                MetalSlice d_hid0 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
                MetalSlice d_hid1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
                run_radial_mlp_hid(ctx, d_inv_edge, w.fin_conv_out0, d_hid0, E, E_in, mid, mode, scratch);
                run_radial_mlp_hid(ctx, d_inv_edge, w.fin_conv_out1, d_hid1, E, E_in, mid, mode, scratch);

                uint32_t tgs = static_cast<uint32_t>((E + 3) / 4);
                struct { uint32_t E, l0_out, l1_out; } pfc{
                    static_cast<uint32_t>(E), static_cast<uint32_t>(cfg.l0_out), static_cast<uint32_t>(cfg.l1_out)
                };
                ctx.dispatch_grid("se3_fused_fin_conv_simd_kernel", tgs, 1, 1, 128, 1, 1,
                                  {{d_Tf0, 0}, {d_Tf1, 1}, {d_hid0, 2}, {d_hid1, 3},
                                   {graph.d_src, 4}, {graph.d_rel_pos, 5}, {d_eout0, 6}, {d_eout1, 7}},
                                  &pfc, sizeof(pfc), 8);
            }
        } else {
            MetalArenaScope s_fin(scratch);
            constexpr int kEdgeChunk = 32768;
            int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
            int rw_f0 = cfg.l0_out * C_hid * 2;
            int rw_f1 = cfg.l1_out * C_hid * 4;
            int rw_max = std::max(rw_f0, rw_f1);

            MetalSlice d_b_out0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
            MetalSlice d_b_out1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
            MetalSlice d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);

            for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
                int ec = std::min(kEdgeChunk, E - e0_idx);
                MetalSlice rp_c = graph.d_rel_pos.subslice(static_cast<size_t>(e0_idx) * 3 * sizeof(float),
                                                           static_cast<size_t>(ec) * 3 * sizeof(float));
                compute_se3_basis_deg1_metal(ctx, rp_c, ec, nullptr, nullptr, &d_b_out0, &d_b_out1);

                MetalSlice inv_e_c = d_inv_edge.subslice(static_cast<size_t>(e0_idx) * E_in * sizeof(float),
                                                         static_cast<size_t>(ec) * E_in * sizeof(float));
                MetalSlice src_c = graph.d_src.subslice(static_cast<size_t>(e0_idx) * sizeof(int32_t),
                                                        static_cast<size_t>(ec) * sizeof(int32_t));
                MetalSlice eo0_c = d_eout0.subslice(static_cast<size_t>(e0_idx) * cfg.l0_out * sizeof(float),
                                                    static_cast<size_t>(ec) * cfg.l0_out * sizeof(float));
                MetalSlice eo1_c = d_eout1.subslice(static_cast<size_t>(e0_idx) * cfg.l1_out * 3 * sizeof(float),
                                                    static_cast<size_t>(ec) * cfg.l1_out * 3 * sizeof(float));

                run_radial_mlp_full(ctx, inv_e_c, w.fin_conv_out0, d_rw, ec, E_in, mid, rw_f0, mode, scratch);
                struct { uint32_t E_chunk, c_in, c_out, in_dim, freq, out_dim, accumulate; } pf0{
                    static_cast<uint32_t>(ec), static_cast<uint32_t>(C_hid), static_cast<uint32_t>(cfg.l0_out),
                    4u, 2u, 1u, 0u
                };
                ctx.dispatch_1d("se3_versatile_conv_fused_in_kernel", static_cast<size_t>(ec) * cfg.l0_out, 256,
                                {{d_h0, 0}, {d_h1, 1}, {src_c, 2}, {d_rw, 3}, {d_b_out0, 4}, {eo0_c, 5}},
                                &pf0, sizeof(pf0), 6);

                run_radial_mlp_full(ctx, inv_e_c, w.fin_conv_out1, d_rw, ec, E_in, mid, rw_f1, mode, scratch);
                struct { uint32_t E_chunk, c_in, c_out, in_dim, freq, out_dim, accumulate; } pf1{
                    static_cast<uint32_t>(ec), static_cast<uint32_t>(C_hid), static_cast<uint32_t>(cfg.l1_out),
                    4u, 4u, 3u, 0u
                };
                ctx.dispatch_1d("se3_versatile_conv_fused_in_kernel", static_cast<size_t>(ec) * cfg.l1_out * 3, 256,
                                {{d_h0, 0}, {d_h1, 1}, {src_c, 2}, {d_rw, 3}, {d_b_out1, 4}, {eo1_c, 5}},
                                &pf1, sizeof(pf1), 6);
            }
        }

        // Self-interaction + CSR sum pooling
        MetalSlice d_self0 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l0_out);
        MetalSlice d_self1 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l1_out * 3);
        run_se3_linear(ctx, d_h0, w.fin_self_w0, d_self0, N, C_hid, cfg.l0_out, 1);
        run_se3_linear(ctx, d_h1, w.fin_self_w1, d_self1, N, C_hid, cfg.l1_out, 3);

        struct { uint32_t N, c_out, dim; } pp0{static_cast<uint32_t>(N), static_cast<uint32_t>(cfg.l0_out), 1u};
        struct { uint32_t N, c_out, dim; } pp1{static_cast<uint32_t>(N), static_cast<uint32_t>(cfg.l1_out), 3u};
        ctx.dispatch_1d("se3_conv_pool_self_kernel", static_cast<size_t>(N) * cfg.l0_out, 256,
                        {{d_eout0, 0}, {d_self0, 1}, {graph.d_dst_offsets, 2}, {graph.d_dst_edge_ids, 3}, {d_out0, 4}},
                        &pp0, sizeof(pp0), 5);
        ctx.dispatch_1d("se3_conv_pool_self_kernel", static_cast<size_t>(N) * cfg.l1_out * 3, 256,
                        {{d_eout1, 0}, {d_self1, 1}, {graph.d_dst_offsets, 2}, {graph.d_dst_edge_ids, 3}, {d_out1, 4}},
                        &pp1, sizeof(pp1), 5);
    }
}

}  // namespace rfantibody
}  // namespace vprot
