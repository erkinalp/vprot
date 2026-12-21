#include "rf2_engine.cuh"
#include "op_profiler.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace cudesign {
namespace rfantibody {

namespace {

// ============================================================================
// RF2-specific embedding, recycling, template & head kernels
// ============================================================================

// Add query embedding emb_q[seq[i]] to msa [L, D]
__global__ void add_seq_emb_kernel(float* __restrict__ msa,        // [L, D]
                                   const int32_t* __restrict__ seq, // [L]
                                   const float* __restrict__ emb_q, // [22, D]
                                   int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * D) return;
    int i = idx / D;
    int c = idx % D;
    msa[idx] += emb_q[seq[i] * D + c];
}

// Initial pair [L, L, d_pair] = emb_left[seq[j]] + emb_right[seq[i]] + pos_emb[clamp(idx[j]-idx[i]+32, 0, 64)]
// Exact match with rf2/network/Embeddings.py lines 98-101!
__global__ void init_pair_emb_kernel(const int32_t* __restrict__ seq,
                                     const int32_t* __restrict__ res_idx,
                                     const float* __restrict__ emb_left,
                                     const float* __restrict__ emb_right,
                                     const float* __restrict__ pos_emb,
                                     float* __restrict__ pair_out,
                                     int L, int d_pair) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * d_pair;
    if (idx >= total) return;
    int c = idx % d_pair;
    int p = idx / d_pair;
    int i = p / L;
    int j = p % L;
    int sep = res_idx[j] - res_idx[i];
    int bin = min(max(sep + 32, 0), 64);
    pair_out[idx] = emb_left[seq[j] * d_pair + c]
                  + emb_right[seq[i] * d_pair + c]
                  + pos_emb[bin * d_pair + c];
}

// Lookup state [L, d_state] = emb_state[seq[i]]
__global__ void lookup_emb_kernel(const int32_t* __restrict__ seq,
                                  const float* __restrict__ emb,
                                  float* __restrict__ out,
                                  int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * D) return;
    int i = idx / D;
    int c = idx % D;
    out[idx] = emb[seq[i] * D + c];
}

// Concat [dist_CB (64), state[i] (64), state[j] (64)] -> [L, L, 192]
__global__ void concat_recycle_dist_kernel(const float* __restrict__ dist_cb, // [L, L, d_rbf]
                                           const float* __restrict__ state,   // [L, d_state]
                                           float* __restrict__ out,           // [L, L, d_rbf + 2*d_state]
                                           int L, int d_rbf, int d_state) {
    int out_dim = d_rbf + 2 * d_state;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * out_dim;
    if (idx >= total) return;
    int c = idx % out_dim;
    int p = idx / out_dim;
    int i = p / L;
    int j = p % L;
    if (c < d_rbf) {
        out[idx] = dist_cb[static_cast<size_t>(p) * d_rbf + c];
    } else if (c < d_rbf + d_state) {
        out[idx] = state[i * d_state + (c - d_rbf)];
    } else {
        out[idx] = state[j * d_state + (c - d_rbf - d_state)];
    }
}

// Concat [t2d (44), t1d[i] (23), t1d[j] (23)] -> [L, L, 90]
__global__ void concat_templ_2d_kernel(const float* __restrict__ t2d, // [L, L, d_t2d]
                                       const float* __restrict__ t1d, // [L, d_t1d]
                                       float* __restrict__ out,       // [L, L, d_t2d + 2*d_t1d]
                                       int L, int d_t2d, int d_t1d) {
    int out_dim = d_t2d + 2 * d_t1d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * out_dim;
    if (idx >= total) return;
    int c = idx % out_dim;
    int p = idx / out_dim;
    int i = p / L;
    int j = p % L;
    if (c < d_t2d) {
        out[idx] = t2d[static_cast<size_t>(p) * d_t2d + c];
    } else if (c < d_t2d + d_t1d) {
        out[idx] = t1d[i * d_t1d + (c - d_t2d)];
    } else {
        out[idx] = t1d[j * d_t1d + (c - d_t2d - d_t1d)];
    }
}

// Concat [t1d (23), alpha_t (30)] -> [L, 53]
__global__ void concat_t1d_alpha_kernel(const float* __restrict__ t1d,
                                        const float* __restrict__ alpha_t,
                                        float* __restrict__ out,
                                        int L, int d_t1d, int d_tor) {
    int D = d_t1d + d_tor;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * D) return;
    int i = idx / D;
    int c = idx % D;
    out[idx] = (c < d_t1d) ? t1d[i * d_t1d + c] : alpha_t[i * d_tor + (c - d_t1d)];
}

// Initialize R_in = I_3, T_in = xyz_prev[:, 1, :], xyz_in = xyz_prev[:, :3, :] - T_in
__global__ void init_rigid_from_bb_kernel(const float* __restrict__ xyz_prev, // [L, 3, 3]
                                          float* __restrict__ R_out,          // [L, 3, 3]
                                          float* __restrict__ T_out,          // [L, 3]
                                          float* __restrict__ xyz_centered,   // [L, 3, 3]
                                          int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    float* R = R_out + i * 9;
    R[0] = 1; R[1] = 0; R[2] = 0;
    R[3] = 0; R[4] = 1; R[5] = 0;
    R[6] = 0; R[7] = 0; R[8] = 1;

    const float* xp = xyz_prev + i * 9;
    float cax = xp[3], cay = xp[4], caz = xp[5];
    T_out[i * 3 + 0] = cax;
    T_out[i * 3 + 1] = cay;
    T_out[i * 3 + 2] = caz;

    float* xc = xyz_centered + i * 9;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        xc[a * 3 + 0] = xp[a * 3 + 0] - cax;
        xc[a * 3 + 1] = xp[a * 3 + 1] - cay;
        xc[a * 3 + 2] = xp[a * 3 + 2] - caz;
    }
}

// Extract l1_feats [L, 2, 3] = [N - CA, C - CA] from xyz [L, 3, 3]
__global__ void extract_rf2_l1_kernel(const float* __restrict__ xyz, // [L, 3, 3]
                                      float* __restrict__ l1_out,    // [L, 2, 3]
                                      int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* x = xyz + i * 9;
    float cax = x[3], cay = x[4], caz = x[5];
    float* o = l1_out + i * 6;
    o[0] = x[0] - cax; o[1] = x[1] - cay; o[2] = x[2] - caz;
    o[3] = x[6] - cax; o[4] = x[7] - cay; o[5] = x[8] - caz;
}

// Idealize N, CA, C backbone coordinates matching XYZConverter.compute_all_atom(non_ideal=True)
// Used between RF2_Ab recycles (100% lossless match with upstream!)
__global__ void idealize_bb_rf2_kernel(const int32_t* __restrict__ seq,  // [L]
                                       const float* __restrict__ xyz_in, // [L, 3, 3]
                                       float* __restrict__ xyz_out,      // [L, 3, 3]
                                       int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    constexpr float eps = 1e-8f;
    constexpr float costgt = -0.3615972101688385f;

    const float* xi = xyz_in + i * 9;
    float nx = xi[0], ny = xi[1], nz = xi[2];
    float cax = xi[3], cay = xi[4], caz = xi[5];
    float cx = xi[6], cy = xi[7], cz = xi[8];

    float v1x = cx - cax, v1y = cy - cay, v1z = cz - caz;
    float v2x = nx - cax, v2y = ny - cay, v2z = nz - caz;

    float n1 = sqrtf(v1x * v1x + v1y * v1y + v1z * v1z) + eps;
    float e1x = v1x / n1, e1y = v1y / n1, e1z = v1z / n1;

    float dot12 = e1x * v2x + e1y * v2y + e1z * v2z;
    float u2x = v2x - dot12 * e1x;
    float u2y = v2y - dot12 * e1y;
    float u2z = v2z - dot12 * e1z;
    float n2 = sqrtf(u2x * u2x + u2y * u2y + u2z * u2z) + eps;
    float e2x = u2x / n2, e2y = u2y / n2, e2z = u2z / n2;

    // non_ideal=True split angle correction (only e1, e2 needed since N, CA, C have z=0 in ideal frame)
    float nv2 = sqrtf(v2x * v2x + v2y * v2y + v2z * v2z) + eps;
    float v2nx = v2x / nv2, v2ny = v2y / nv2, v2nz = v2z / nv2;
    float cosref = fminf(fmaxf(e1x * v2nx + e1y * v2ny + e1z * v2nz, -1.0f), 1.0f);
    float cos2del = fminf(fmaxf(
        cosref * costgt + sqrtf((1.0f - cosref * cosref) * (1.0f - costgt * costgt) + eps),
        -1.0f), 1.0f);
    float cosdel = sqrtf(0.5f * (1.0f + cos2del) + eps);
    float sgn = (costgt - cosref > 0.0f) ? 1.0f : ((costgt - cosref < 0.0f) ? -1.0f : 0.0f);
    float sindel = sgn * sqrtf(1.0f - 0.5f * (1.0f + cos2del) + eps);

    // R = [e1, e2, e3] @ [[cosdel, -sindel, 0], [sindel, cosdel, 0], [0, 0, 1]]
    float r00 = e1x * cosdel + e2x * sindel;
    float r01 = -e1x * sindel + e2x * cosdel;
    float r10 = e1y * cosdel + e2y * sindel;
    float r11 = -e1y * sindel + e2y * cosdel;
    float r20 = e1z * cosdel + e2z * sindel;
    float r21 = -e1z * sindel + e2z * cosdel;

    // Ideal base coords: N=(-0.5272, 1.3593, 0), CA=(0,0,0), C=(seq==10 ? 1.525 : 1.5233, 0, 0)
    constexpr float Nx = -0.5272f, Ny = 1.3593f;
    float Cx = (seq[i] == 10) ? 1.525f : 1.5233f;

    float* xo = xyz_out + i * 9;
    xo[0] = r00 * Nx + r01 * Ny + cax;
    xo[1] = r10 * Nx + r11 * Ny + cay;
    xo[2] = r20 * Nx + r21 * Ny + caz;
    xo[3] = cax;
    xo[4] = cay;
    xo[5] = caz;
    xo[6] = r00 * Cx + cax;
    xo[7] = r10 * Cx + cay;
    xo[8] = r20 * Cx + caz;
}

// Compact boolean adjacency [L, L] into CSR-by-src row offsets & edge list
__global__ void count_adj_rows_kernel(const uint8_t* __restrict__ adj, int32_t* __restrict__ row_counts, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const uint8_t* arow = adj + static_cast<size_t>(i) * L;
    int cnt = 0;
    for (int j = 0; j < L; ++j) cnt += arow[j];
    row_counts[i] = cnt;
}

__global__ void fill_topk_edges_kernel(const uint8_t* __restrict__ adj,
                                       const int32_t* __restrict__ row_offsets,
                                       const float* __restrict__ xyz,      // [L, 3, 3]
                                       const float* __restrict__ pair_e,   // [L, L, E_dim]
                                       int32_t* __restrict__ src_out,
                                       int32_t* __restrict__ dst_out,
                                       float* __restrict__ rel_pos_out,
                                       float* __restrict__ edge_feat_out,
                                       int L, int E_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    int pos = row_offsets[i];
    const uint8_t* arow = adj + static_cast<size_t>(i) * L;
    const float* pi = xyz + i * 9 + 3; // CA
    for (int j = 0; j < L; ++j) {
        if (!arow[j]) continue;
        src_out[pos] = i;
        dst_out[pos] = j;
        const float* pj = xyz + j * 9 + 3;
        rel_pos_out[pos * 3 + 0] = pj[0] - pi[0];
        rel_pos_out[pos * 3 + 1] = pj[1] - pi[1];
        rel_pos_out[pos * 3 + 2] = pj[2] - pi[2];
        const float* ef_src = pair_e + (static_cast<size_t>(i) * L + j) * E_dim;
        float* ef_dst = edge_feat_out + static_cast<size_t>(pos) * E_dim;
        for (int c = 0; c < E_dim; ++c) ef_dst[c] = ef_src[c];
        ++pos;
    }
}

// ============================================================================
// Weight binding helpers
// ============================================================================

FFNWeights bind_ffn(const WeightSlab& s, const std::string& p) {
    FFNWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.l1_w = s.f32(p + "linear1.weight");
    w.l1_b = s.f32(p + "linear1.bias");
    w.l2_w = s.f32(p + "linear2.weight");
    w.l2_b = s.f32(p + "linear2.bias");
    return w;
}

MSARowAttnWeights bind_msa_row_attn(const WeightSlab& s, const std::string& p) {
    MSARowAttnWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.to_q_w = s.f32(p + "to_q.weight");
    w.to_k_w = s.f32(p + "to_k.weight");
    w.to_v_w = s.f32(p + "to_v.weight");
    w.to_b_w = s.f32(p + "to_b.weight");
    w.to_g_w = s.f32(p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = s.f32(p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

MSAColAttnWeights bind_msa_col_attn(const WeightSlab& s, const std::string& p) {
    MSAColAttnWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.to_v_w = s.f32(p + "to_v.weight");
    w.to_g_w = s.f32(p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = s.f32(p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

MSA2PairWeights bind_msa2pair(const WeightSlab& s, const std::string& p) {
    MSA2PairWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.proj_left_w = s.f32(p + "proj_left.weight");
    w.proj_left_b = s.f32(p + "proj_left.bias");
    w.proj_right_w = s.f32(p + "proj_right.weight");
    w.proj_right_b = s.f32(p + "proj_right.bias");
    w.proj_out_w = s.f32(p + "proj_out.weight");
    w.proj_out_b = s.f32(p + "proj_out.bias");
    return w;
}

TriMulWeights bind_trimul(const WeightSlab& s, const std::string& p) {
    TriMulWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.left_proj_w = s.f32(p + "left_proj.weight");
    w.left_proj_b = s.f32(p + "left_proj.bias");
    w.right_proj_w = s.f32(p + "right_proj.weight");
    w.right_proj_b = s.f32(p + "right_proj.bias");
    w.left_gate_w = s.f32(p + "left_gate.weight");
    w.left_gate_b = s.f32(p + "left_gate.bias");
    w.right_gate_w = s.f32(p + "right_gate.weight");
    w.right_gate_b = s.f32(p + "right_gate.bias");
    w.gate_w = s.f32(p + "gate.weight");
    w.gate_b = s.f32(p + "gate.bias");
    w.norm_out_w = s.f32(p + "norm_out.weight");
    w.norm_out_b = s.f32(p + "norm_out.bias");
    w.out_proj_w = s.f32(p + "out_proj.weight");
    w.out_proj_b = s.f32(p + "out_proj.bias");
    return w;
}

BiasedAxialAttnWeights bind_biased_axial(const WeightSlab& s, const std::string& p) {
    BiasedAxialAttnWeights w{};
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_bias_w = s.f32(p + "norm_bias.weight");
    w.norm_bias_b = s.f32(p + "norm_bias.bias");
    w.to_q_w = s.f32(p + "to_q.weight");
    w.to_k_w = s.f32(p + "to_k.weight");
    w.to_v_w = s.f32(p + "to_v.weight");
    w.to_b_w = s.f32(p + "to_b.weight");
    w.to_g_w = s.f32(p + "to_g.weight");
    w.to_g_b = s.f32(p + "to_g.bias");
    w.to_out_w = s.f32(p + "to_out.weight");
    w.to_out_b = s.f32(p + "to_out.bias");
    return w;
}

PairStr2PairWeights bind_pair_str2pair(const WeightSlab& s, const std::string& p) {
    PairStr2PairWeights w{};
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.proj_left_w = s.f32(p + "proj_left.weight");
    w.proj_left_b = s.f32(p + "proj_left.bias");
    w.proj_right_w = s.f32(p + "proj_right.weight");
    w.proj_right_b = s.f32(p + "proj_right.bias");
    w.to_gate_w = s.f32(p + "to_gate.weight");
    w.to_gate_b = s.f32(p + "to_gate.bias");
    w.emb_rbf_w = s.f32(p + "emb_rbf.weight");
    w.emb_rbf_b = s.f32(p + "emb_rbf.bias");
    w.tri_out = bind_trimul(s, p + "tri_mul_out.");
    w.tri_in = bind_trimul(s, p + "tri_mul_in.");
    w.row_attn = bind_biased_axial(s, p + "row_attn.");
    w.col_attn = bind_biased_axial(s, p + "col_attn.");
    w.ff = bind_ffn(s, p + "ff.");
    return w;
}

SCPredWeights bind_sc_pred(const WeightSlab& s, const std::string& p) {
    SCPredWeights w{};
    w.norm_s0_w = s.f32(p + "norm_s0.weight");
    w.norm_s0_b = s.f32(p + "norm_s0.bias");
    w.norm_si_w = s.f32(p + "norm_si.weight");
    w.norm_si_b = s.f32(p + "norm_si.bias");
    w.lin_s0_w = s.f32(p + "linear_s0.weight");
    w.lin_s0_b = s.f32(p + "linear_s0.bias");
    w.lin_si_w = s.f32(p + "linear_si.weight");
    w.lin_si_b = s.f32(p + "linear_si.bias");
    w.lin1_w = s.f32(p + "linear_1.weight");
    w.lin1_b = s.f32(p + "linear_1.bias");
    w.lin2_w = s.f32(p + "linear_2.weight");
    w.lin2_b = s.f32(p + "linear_2.bias");
    w.lin3_w = s.f32(p + "linear_3.weight");
    w.lin3_b = s.f32(p + "linear_3.bias");
    w.lin4_w = s.f32(p + "linear_4.weight");
    w.lin4_b = s.f32(p + "linear_4.bias");
    w.lin_out_w = s.f32(p + "linear_out.weight");
    w.lin_out_b = s.f32(p + "linear_out.bias");
    return w;
}

Str2StrWeights bind_str2str(const WeightSlab& s, const std::string& p, const SE3Config& se3_cfg) {
    Str2StrWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.embed_node1_w = s.f32(p + "embed_node1.weight");
    w.embed_node1_b = s.f32(p + "embed_node1.bias");
    w.embed_node2_w = s.f32(p + "embed_node2.weight");
    w.embed_node2_b = s.f32(p + "embed_node2.bias");
    w.ff_node = bind_ffn(s, p + "ff_node.");
    w.norm_node_w = s.f32(p + "norm_node.weight");
    w.norm_node_b = s.f32(p + "norm_node.bias");
    w.embed_edge1_w = s.f32(p + "embed_edge1.weight");
    w.embed_edge1_b = s.f32(p + "embed_edge1.bias");
    w.embed_edge2_w = s.f32(p + "embed_edge2.weight");
    w.embed_edge2_b = s.f32(p + "embed_edge2.bias");
    w.ff_edge = bind_ffn(s, p + "ff_edge.");
    w.norm_edge_w = s.f32(p + "norm_edge.weight");
    w.norm_edge_b = s.f32(p + "norm_edge.bias");
    w.se3 = bind_se3_weights(s, p + "se3.se3.", se3_cfg);
    w.sc_pred = bind_sc_pred(s, p + "sc_predictor.");
    return w;
}

IterBlockWeights bind_iter_block(const WeightSlab& s, const std::string& p, const SE3Config& se3_cfg) {
    IterBlockWeights w{};
    w.pos_emb_w = s.f32(p + "pos.emb.weight");
    std::string m2m = p + "msa2msa.";
    w.m2m_norm_pair_w = s.f32(m2m + "norm_pair.weight");
    w.m2m_norm_pair_b = s.f32(m2m + "norm_pair.bias");
    w.m2m_emb_rbf_w = s.f32(m2m + "emb_rbf.weight");
    w.m2m_emb_rbf_b = s.f32(m2m + "emb_rbf.bias");
    w.m2m_norm_state_w = s.f32(m2m + "norm_state.weight");
    w.m2m_norm_state_b = s.f32(m2m + "norm_state.bias");
    w.m2m_proj_state_w = s.f32(m2m + "proj_state.weight");
    w.m2m_proj_state_b = s.f32(m2m + "proj_state.bias");
    w.m2m_row_attn = bind_msa_row_attn(s, m2m + "row_attn.");
    w.m2m_col_attn = bind_msa_col_attn(s, m2m + "col_attn.");
    w.m2m_ff = bind_ffn(s, m2m + "ff.");
    w.m2p = bind_msa2pair(s, p + "msa2pair.");
    w.p2p = bind_pair_str2pair(s, p + "pair2pair.");
    w.s2s = bind_str2str(s, p + "str2str.", se3_cfg);
    return w;
}

void dump_device_f32(const std::string& path, const float* d_ptr, size_t count, cudaStream_t stream) {
    std::vector<float> h(count);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(count * sizeof(float)));
}

void compute_rf2_metrics_host(const std::vector<float>& logits_pae,  // [L, L, 64]
                              const std::vector<float>& logits_lddt, // [L, 50]
                              const float* same_chain,               // [L, L]
                              int L, float& out_plddt, float& out_ipae) {
    // pLDDT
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

    // i_pAE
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

} // namespace

RF2AbEngine::RF2AbEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

RF2AbEngine::~RF2AbEngine() {
    destroy_graph();
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void RF2AbEngine::destroy_graph() {
    trunk_graph_pool_.clear();
}

void RF2AbEngine::ensure_fused_caches() {
    if ((!trimul_cache_.empty() && !trans_cache_.empty() && !axial_cache_.empty()) || w_.main_blocks.empty()) return;
    auto reg_tm = [&](const TriMulWeights& tm, int C_in, int C_hid) {
        trimul_cache_.add_rf(tm.left_proj_w, tm.right_proj_w, tm.left_gate_w, tm.right_gate_w,
                             tm.gate_w, tm.out_proj_w,
                             tm.left_proj_b, tm.right_proj_b, tm.left_gate_b, tm.right_gate_b,
                             tm.gate_b, tm.out_proj_b, C_in, C_hid, stream_);
    };
    auto reg_ff = [&](const FFNWeights& ff, int C, int I) {
        trans_cache_.add_relu(ff.l1_w, ff.l1_b, ff.l2_w, ff.l2_b, C, I, stream_);
    };
    auto reg_ax = [&](const BiasedAxialAttnWeights& ax, int HD, int d_pair) {
        axial_cache_.add(ax.to_q_w, ax.to_k_w, ax.to_v_w, ax.to_g_w, HD, d_pair, stream_);
    };
    int hd_tmpl = cfg_.n_head_templ * cfg_.d_hidden_templ;
    int hd_pair = cfg_.n_head_pair * cfg_.d_hidden;
    for (int b = 0; b < 2; ++b) {
        reg_tm(w_.tmpl_blocks[b].tri_out, cfg_.d_templ, cfg_.d_hidden_templ);
        reg_tm(w_.tmpl_blocks[b].tri_in, cfg_.d_templ, cfg_.d_hidden_templ);
        reg_ax(w_.tmpl_blocks[b].row_attn, hd_tmpl, cfg_.d_templ);
        reg_ax(w_.tmpl_blocks[b].col_attn, hd_tmpl, cfg_.d_templ);
        reg_ff(w_.tmpl_blocks[b].ff, cfg_.d_templ, 2 * cfg_.d_templ);
    }
    for (const auto& eb : w_.extra_blocks) {
        reg_tm(eb.p2p.tri_out, cfg_.d_pair, cfg_.d_hidden);
        reg_tm(eb.p2p.tri_in, cfg_.d_pair, cfg_.d_hidden);
        reg_ax(eb.p2p.row_attn, hd_pair, cfg_.d_pair);
        reg_ax(eb.p2p.col_attn, hd_pair, cfg_.d_pair);
        reg_ff(eb.p2p.ff, cfg_.d_pair, 2 * cfg_.d_pair);
    }
    for (const auto& mb : w_.main_blocks) {
        reg_tm(mb.p2p.tri_out, cfg_.d_pair, cfg_.d_hidden);
        reg_tm(mb.p2p.tri_in, cfg_.d_pair, cfg_.d_hidden);
        reg_ax(mb.p2p.row_attn, hd_pair, cfg_.d_pair);
        reg_ax(mb.p2p.col_attn, hd_pair, cfg_.d_pair);
        reg_ff(mb.p2p.ff, cfg_.d_pair, 2 * cfg_.d_pair);
    }
    reg_ff(w_.str_refiner.ff_edge, cfg_.se3_topk.edge_dim, 2 * cfg_.se3_topk.edge_dim);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void RF2AbEngine::set_fast_mode(bool enabled) {
    if (enabled && !slab_.has_bf16()) {
        slab_.build_bf16_shadow(stream_);
        shadow_ = BF16Shadow{slab_.raw_f32_base(), slab_.raw_f32_count(), slab_.raw_bf16_base()};
    }
    if (enabled) {
        ensure_fused_caches();
    }
    if (fast_mode_ != enabled) {
        destroy_graph();
    }
    fast_mode_ = enabled;
    CUBLAS_CHECK(cublasSetMathMode(cublas_, enabled ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
}

void RF2AbEngine::load_weights(const std::string& cudw_path, const RF2Config& cfg, bool fast_mode) {
    destroy_graph();
    trimul_cache_.clear();
    trans_cache_.clear();
    axial_cache_.clear();
    ws_L_ = 0;
    cfg_ = cfg;
    shadow_ = BF16Shadow{};
    slab_.load(cudw_path, stream_);
    if (fast_mode) {
        slab_.build_bf16_shadow(stream_);
        shadow_ = BF16Shadow{slab_.raw_f32_base(), slab_.raw_f32_count(), slab_.raw_bf16_base()};
    } else {
        shadow_ = BF16Shadow{};
    }
    fast_mode_ = fast_mode;
    CUBLAS_CHECK(cublasSetMathMode(cublas_, fast_mode ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));

    // latent_emb
    w_.lat_emb_w = slab_.f32("latent_emb.emb.weight");
    w_.lat_emb_b = slab_.f32("latent_emb.emb.bias");
    w_.lat_emb_q_w = slab_.f32("latent_emb.emb_q.weight");
    w_.lat_emb_left_w = slab_.f32("latent_emb.emb_left.weight");
    w_.lat_emb_right_w = slab_.f32("latent_emb.emb_right.weight");
    w_.lat_emb_state_w = slab_.f32("latent_emb.emb_state.weight");
    w_.lat_pos_emb_w = slab_.f32("latent_emb.pos.emb.weight");

    // full_emb
    w_.full_emb_w = slab_.f32("full_emb.emb.weight");
    w_.full_emb_b = slab_.f32("full_emb.emb.bias");
    w_.full_emb_q_w = slab_.f32("full_emb.emb_q.weight");

    // recycle
    w_.rec_proj_dist_w = slab_.f32("recycle.proj_dist.weight");
    w_.rec_proj_dist_b = slab_.f32("recycle.proj_dist.bias");
    w_.rec_norm_pair_w = slab_.f32("recycle.norm_pair.weight");
    w_.rec_norm_pair_b = slab_.f32("recycle.norm_pair.bias");
    w_.rec_norm_msa_w = slab_.f32("recycle.norm_msa.weight");
    w_.rec_norm_msa_b = slab_.f32("recycle.norm_msa.bias");
    w_.rec_norm_state_w = slab_.f32("recycle.norm_state.weight");
    w_.rec_norm_state_b = slab_.f32("recycle.norm_state.bias");

    // templ_emb
    w_.tmpl_emb_w = slab_.f32("templ_emb.emb.weight");
    w_.tmpl_emb_b = slab_.f32("templ_emb.emb.bias");
    w_.tmpl_stack_proj_t1d_w = slab_.f32("templ_emb.templ_stack.proj_t1d.weight");
    w_.tmpl_stack_proj_t1d_b = slab_.f32("templ_emb.templ_stack.proj_t1d.bias");
    w_.tmpl_blocks.resize(2);
    for (int i = 0; i < 2; ++i) {
        w_.tmpl_blocks[i] = bind_pair_str2pair(
            slab_, "templ_emb.templ_stack.block." + std::to_string(i) + ".");
    }
    w_.tmpl_stack_norm_w = slab_.f32("templ_emb.templ_stack.norm.weight");
    w_.tmpl_stack_norm_b = slab_.f32("templ_emb.templ_stack.norm.bias");
    w_.tmpl_attn_v_w = slab_.f32("templ_emb.attn.to_v.weight");
    w_.tmpl_attn_out_w = slab_.f32("templ_emb.attn.to_out.weight");
    w_.tmpl_attn_out_b = slab_.f32("templ_emb.attn.to_out.bias");
    w_.tmpl_proj_t1d_w = slab_.f32("templ_emb.proj_t1d.weight");
    w_.tmpl_proj_t1d_b = slab_.f32("templ_emb.proj_t1d.bias");
    w_.tmpl_attn_tor_v_w = slab_.f32("templ_emb.attn_tor.to_v.weight");
    w_.tmpl_attn_tor_out_w = slab_.f32("templ_emb.attn_tor.to_out.weight");
    w_.tmpl_attn_tor_out_b = slab_.f32("templ_emb.attn_tor.to_out.bias");

    // simulator
    w_.sim_proj_state_w = slab_.f32("simulator.proj_state.weight");
    w_.sim_proj_state_b = slab_.f32("simulator.proj_state.bias");
    w_.sim_proj_state2_w = slab_.f32("simulator.proj_state2.weight");
    w_.sim_proj_state2_b = slab_.f32("simulator.proj_state2.bias");

    w_.extra_blocks.resize(cfg_.n_extra_block);
    for (int i = 0; i < cfg_.n_extra_block; ++i) {
        w_.extra_blocks[i] = bind_iter_block(
            slab_, "simulator.extra_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.main_blocks.resize(cfg_.n_main_block);
    for (int i = 0; i < cfg_.n_main_block; ++i) {
        w_.main_blocks[i] = bind_iter_block(
            slab_, "simulator.main_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.str_refiner = bind_str2str(slab_, "simulator.str_refiner.", cfg_.se3_topk);

    // heads
    w_.pae_proj_w = slab_.f32("pae_pred.proj.weight");
    w_.pae_proj_b = slab_.f32("pae_pred.proj.bias");
    w_.lddt_norm_w = slab_.f32("lddt_pred.norm.weight");
    w_.lddt_norm_b = slab_.f32("lddt_pred.norm.bias");
    w_.lddt_l1_w = slab_.f32("lddt_pred.linear_1.weight");
    w_.lddt_l1_b = slab_.f32("lddt_pred.linear_1.bias");
    w_.lddt_l2_w = slab_.f32("lddt_pred.linear_2.weight");
    w_.lddt_l2_b = slab_.f32("lddt_pred.linear_2.bias");
    w_.lddt_proj_w = slab_.f32("lddt_pred.proj.weight");
    w_.lddt_proj_b = slab_.f32("lddt_pred.proj.bias");
    if (fast_mode_) {
        ensure_fused_caches();
    }
}

void RF2AbEngine::ensure_workspace(int L) {
    if (ws_L_ == L) return;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    const void* old_base = scratch_.base();
    size_t scratch_bytes = std::max<size_t>(1024ULL * 1024 * 1024,
                                            static_cast<size_t>(LL) * 1800 * sizeof(float) + 512ULL * 1024 * 1024);
    scratch_.reserve(scratch_bytes);
    if (old_base != nullptr && scratch_.base() != old_base) {
        destroy_graph();
    }
    scratch_.reset();

    d_msa_lat_in_ = scratch_.alloc<float>(L * 48);
    d_msa_full_in_ = scratch_.alloc<float>(L * 25);
    d_seq_ = scratch_.alloc<int32_t>(L);
    d_idx_ = scratch_.alloc<int32_t>(L);
    d_t1d_ = scratch_.alloc<float>(L * cfg_.d_t1d);
    d_t2d_ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_t2d);
    d_xyz_t_ = scratch_.alloc<float>(L * 3);
    d_alpha_t_ = scratch_.alloc<float>(L * 30);
    d_mask_t_ = scratch_.alloc<float>(LL);
    d_mask_rec_ = scratch_.alloc<float>(LL);

    d_msa_prev_ = scratch_.alloc<float>(L * C_msa);
    d_pair_prev_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_prev_ = scratch_.alloc<float>(L * C_state_top);
    d_xyz_prev_ = scratch_.alloc<float>(L * 9);

    d_templ_pair_add_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_templ_state_add_ = scratch_.alloc<float>(L * C_state_top);

    d_msa_ = scratch_.alloc<float>(L * C_msa);
    d_msa_full_ = scratch_.alloc<float>(L * C_msa_full);
    d_pair_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_top_ = scratch_.alloc<float>(L * C_state_top);
    d_state_full_ = scratch_.alloc<float>(L * C_state_full);
    d_R_ = scratch_.alloc<float>(L * 9);
    d_T_ = scratch_.alloc<float>(L * 3);
    d_xyz_in_ = scratch_.alloc<float>(L * 9);
    d_xyz_cur_ = scratch_.alloc<float>(L * 9);
    d_alpha_ = scratch_.alloc<float>(L * 20);
    d_logits_pae_ = scratch_.alloc<float>(static_cast<size_t>(LL) * 64);
    d_logits_lddt_ = scratch_.alloc<float>(L * 50);

    ws_base_offset_ = scratch_.used();
    ws_L_ = L;
}

void RF2AbEngine::run_pair_str_to_pair(float* d_pair, const float* d_rbf, const float* d_state,
                                       const PairStr2PairWeights& w,
                                       int L, int C_pair, int n_head, int C_hidden, int C_state,
                                       DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    constexpr int d_hid_st = 16;
    const BF16Shadow* bf16 = opt_bf16();

    // Exact match with rf2/network/Track_module.py lines 220 & 249 (strides=None else branch calls norm_state TWICE!)
    float* rbf_proj = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
    {
        ArenaScope s_gate(scratch);
        float* st1 = scratch.alloc<float>(L * C_state);
        float* st2 = scratch.alloc<float>(L * C_state);
        float* left = scratch.alloc<float>(L * d_hid_st);
        float* right = scratch.alloc<float>(L * d_hid_st);
        float* gate = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);

        launch_layernorm_f32(d_state, w.norm_state_w, w.norm_state_b, st1, L, C_state, kRfLnEps, stream_);
        launch_layernorm_f32(st1, w.norm_state_w, w.norm_state_b, st2, L, C_state, kRfLnEps, stream_);
        linear_f32(cublas_, stream_, st2, w.proj_left_w, w.proj_left_b, left, L, d_hid_st, C_state);
        linear_f32(cublas_, stream_, st2, w.proj_right_w, w.proj_right_b, right, L, d_hid_st, C_state);

        if (bf16) {
            __nv_bfloat16* outer_b = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(LL) * (d_hid_st * d_hid_st));
            size_t tot_o = static_cast<size_t>(LL) * (d_hid_st * d_hid_st);
            outer_product_ll_to_bf16_kernel<<<(tot_o + 255) / 256, 256, 0, stream_>>>(left, right, outer_b, L, d_hid_st);
            linear_bf16_f32out(cublas_, stream_, outer_b, bf16->map(w.to_gate_w), nullptr, gate, LL, C_pair, d_hid_st * d_hid_st);
            add_bias_sigmoid_kernel<<<(static_cast<size_t>(LL) * C_pair + 255) / 256, 256, 0, stream_>>>(gate, w.to_gate_b, LL, C_pair);
            linear_opt_bf16(cublas_, stream_, d_rbf, w.emb_rbf_w, w.emb_rbf_b, rbf_proj, LL, C_pair, cfg_.d_rbf, scratch, bf16);
        } else {
            float* outer = scratch.alloc<float>(static_cast<size_t>(LL) * (d_hid_st * d_hid_st));
            outer_product_ll_kernel<<<(LL * 256 + 255) / 256, 256, 0, stream_>>>(left, right, outer, L, d_hid_st);
            linear_f32(cublas_, stream_, outer, w.to_gate_w, w.to_gate_b, gate, LL, C_pair, d_hid_st * d_hid_st, false, true);
            linear_f32(cublas_, stream_, d_rbf, w.emb_rbf_w, w.emb_rbf_b, rbf_proj, LL, C_pair, cfg_.d_rbf);
        }
        mul_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(rbf_proj, gate, LL * C_pair);
    }

    // Triangle mults (out, in)
    {
        CUDESIGN_PROF_SCOPE("rf2.p2p.trimul_out", stream_);
        ArenaScope s1(scratch);
        run_trimul_add_f32(cublas_, stream_, d_pair, w.tri_out, L, C_pair, C_hidden, true, scratch, bf16, opt_trimul_cache());
    }
    {
        CUDESIGN_PROF_SCOPE("rf2.p2p.trimul_in", stream_);
        ArenaScope s2(scratch);
        run_trimul_add_f32(cublas_, stream_, d_pair, w.tri_in, L, C_pair, C_hidden, false, scratch, bf16, opt_trimul_cache());
    }
    // Biased axial attention (row, col)
    {
        CUDESIGN_PROF_SCOPE("rf2.p2p.axial_row", stream_);
        ArenaScope s3(scratch);
        run_biased_axial_attn_add_f32(cublas_, stream_, d_pair, rbf_proj, w.row_attn,
                                      L, C_pair, C_pair, n_head, C_hidden, true, scratch, false, false, bf16, opt_axial_cache());
    }
    {
        CUDESIGN_PROF_SCOPE("rf2.p2p.axial_col", stream_);
        ArenaScope s4(scratch);
        run_biased_axial_attn_add_f32(cublas_, stream_, d_pair, rbf_proj, w.col_attn,
                                      L, C_pair, C_pair, n_head, C_hidden, false, scratch, false, false, bf16, opt_axial_cache());
    }
    // FFN (r_ff = 2)
    {
        CUDESIGN_PROF_SCOPE("rf2.p2p.ff", stream_);
        run_ffn_add_arena(cublas_, stream_, d_pair, w.ff, LL, C_pair, 2 * C_pair, scratch, bf16, opt_trans_cache());
    }
}

void RF2AbEngine::run_str2str(const float* d_msa, const float* d_pair,
                              float* d_R, float* d_T, const float* d_xyz,
                              float* d_state_inout, float* d_alpha_out,
                              const int32_t* d_idx, const Str2StrWeights& w, const SE3Config& se3_cfg,
                              int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc,
                              DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int n_node = se3_cfg.l0_in;
    int n_edge = se3_cfg.edge_dim;

    // 1. Node features (Note: state = norm_state(state) overwrites state_n for residual!)
    float* seq_n = scratch.alloc<float>(L * C_msa);
    float* state_n = scratch.alloc<float>(L * C_state);
    float* node = scratch.alloc<float>(L * n_node);
    float* node_tmp = scratch.alloc<float>(L * n_node);
    float* node_ln = scratch.alloc<float>(L * n_node);

    launch_layernorm_f32(d_msa, w.norm_msa_w, w.norm_msa_b, seq_n, L, C_msa, kRfLnEps, stream_);
    launch_layernorm_f32(d_state_inout, w.norm_state_w, w.norm_state_b, state_n, L, C_state, kRfLnEps, stream_);
    linear_f32(cublas_, stream_, seq_n, w.embed_node1_w, w.embed_node1_b, node, L, n_node, C_msa);
    linear_f32(cublas_, stream_, state_n, w.embed_node2_w, w.embed_node2_b, node_tmp, L, n_node, C_state);
    add_inplace_kernel<<<(L * n_node + 255) / 256, 256, 0, stream_>>>(node, node_tmp, L * n_node);
    {
        ArenaScope sn_s(scratch);
        float* f1 = scratch.alloc<float>(L * n_node);
        float* f2 = scratch.alloc<float>(L * 2 * n_node);
        float* f3 = scratch.alloc<float>(L * n_node);
        run_ffn_add_f32(cublas_, stream_, node, w.ff_node, L, n_node, 2 * n_node, f1, f2, f3);
    }
    launch_layernorm_f32(node, w.norm_node_w, w.norm_node_b, node_ln, L, n_node, kRfLnEps, stream_);

    // 2. Edge features [L, L, n_edge]
    const BF16Shadow* bf16 = opt_bf16();
    float* edge_ln = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);
    {
        ArenaScope se_s(scratch);
        float* rbf_seq = scratch.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 1));
        float* edge = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);
        float* edge_tmp = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);

        pairwise_rbf_seqsep_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            d_xyz, d_idx, rbf_seq, L, 3, 1, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        if (bf16) {
            __nv_bfloat16* pair_n = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(LL) * C_pair);
            launch_layernorm_to_bf16(d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair, kRfLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, pair_n, bf16->map(w.embed_edge1_w), w.embed_edge1_b, edge, LL, n_edge, C_pair);
            linear_opt_bf16(cublas_, stream_, rbf_seq, w.embed_edge2_w, w.embed_edge2_b, edge_tmp, LL, n_edge, cfg_.d_rbf + 1, scratch, bf16);
        } else {
            float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
            launch_layernorm_f32(d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair, kRfLnEps, stream_);
            linear_f32(cublas_, stream_, pair_n, w.embed_edge1_w, w.embed_edge1_b, edge, LL, n_edge, C_pair);
            linear_f32(cublas_, stream_, rbf_seq, w.embed_edge2_w, w.embed_edge2_b, edge_tmp, LL, n_edge, cfg_.d_rbf + 1);
        }
        add_inplace_kernel<<<(LL * n_edge + 255) / 256, 256, 0, stream_>>>(edge, edge_tmp, LL * n_edge);
        run_ffn_add_arena(cublas_, stream_, edge, w.ff_edge, LL, n_edge, 2 * n_edge, scratch, bf16, opt_trans_cache());
        launch_layernorm_f32(edge, w.norm_edge_w, w.norm_edge_b, edge_ln, LL, n_edge, kRfLnEps, stream_);
    }

    // 3. Build zero-DGL graph (full off-diagonal if top_k <= 0 or top_k >= L-1, else top_k + kmin=32)
    int E = 0;
    int32_t *d_src = nullptr, *d_dst = nullptr;
    float *d_rel_pos = nullptr, *d_edge_feats = nullptr;

    if (top_k <= 0 || top_k >= L - 1) {
        E = L * (L - 1);
        d_src = scratch.alloc<int32_t>(std::max(E, 1));
        d_dst = scratch.alloc<int32_t>(std::max(E, 1));
        d_rel_pos = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * 3);
        d_edge_feats = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * n_edge);
        if (E > 0) {
            build_full_graph_edges_kernel<<<(E + 255) / 256, 256, 0, stream_>>>(
                d_xyz, edge_ln, d_src, d_dst, d_rel_pos, d_edge_feats, L, 3, 1, n_edge);
        }
    } else {
        float* d_D = scratch.alloc<float>(LL);
        uint8_t* d_adj = scratch.alloc<uint8_t>(LL);
        int32_t* d_rcnt = scratch.alloc<int32_t>(L);
        int32_t* d_roff = scratch.alloc<int32_t>(L + 1);
        compute_topk_adj_kernel<<<L, 256, 0, stream_>>>(d_xyz, d_idx, d_D, d_adj, L, 3, 1, top_k, 32);
        count_adj_rows_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_adj, d_rcnt, L);

        std::vector<int32_t> h_cnt(L), h_off(L + 1);
        CUDA_CHECK(cudaMemcpyAsync(h_cnt.data(), d_rcnt, L * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        h_off[0] = 0;
        for (int i = 0; i < L; ++i) h_off[i + 1] = h_off[i] + h_cnt[i];
        E = h_off[L];

        CUDA_CHECK(cudaMemcpyAsync(d_roff, h_off.data(), (L + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        d_src = scratch.alloc<int32_t>(E);
        d_dst = scratch.alloc<int32_t>(E);
        d_rel_pos = scratch.alloc<float>(static_cast<size_t>(E) * 3);
        d_edge_feats = scratch.alloc<float>(static_cast<size_t>(E) * n_edge);
        fill_topk_edges_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(
            d_adj, d_roff, d_xyz, edge_ln, d_src, d_dst, d_rel_pos, d_edge_feats, L, n_edge);
    }

    int32_t* d_dst_off = scratch.alloc<int32_t>(L + 1);
    int32_t* d_dst_eid = scratch.alloc<int32_t>(std::max(E, 1));
    if (top_k <= 0 || top_k >= L - 1) {
        build_full_graph_dst_csr(L, d_dst_off, d_dst_eid, stream_);
    } else {
        ArenaScope csr_s(scratch);
        build_dst_csr(d_dst, L, E, d_dst_off, d_dst_eid, scratch, stream_);
    }

    // 4. SE(3)-Transformer forward
    float* d_l1 = scratch.alloc<float>(L * 6);
    float* d_shift0 = scratch.alloc<float>(L * se3_cfg.l0_out);
    float* d_shift1 = scratch.alloc<float>(L * se3_cfg.l1_out * 3);
    extract_rf2_l1_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz, d_l1, L);

    SE3Graph graph{L, E, d_src, d_dst, d_rel_pos, d_dst_off, d_dst_eid};
    {
        CUDESIGN_PROF_SCOPE("rf2.s2s.se3", stream_);
        ArenaScope se3_s(scratch);
        se3_transformer_forward_f32(cublas_, stream_, se3_cfg, w.se3, graph,
                                    node_ln, d_l1, d_edge_feats, d_shift0, d_shift1, scratch, bf16);
    }

    // 5. Update state (state = state_n + shift0) and rigid frames (R, T)
    add_arrays_kernel<<<(L * C_state + 255) / 256, 256, 0, stream_>>>(state_n, d_shift0, d_state_inout, L * C_state);
    update_rigid_from_se3_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(
        d_shift1, nullptr, d_R, d_T, L, 10.0f, 1.0f);

    // 6. Optional SCPred (only needed on final refinement iteration!)
    if (compute_sc && d_alpha_out) {
        ArenaScope sc_s(scratch);
        run_sc_pred_f32(cublas_, stream_, d_msa, d_state_inout, w.sc_pred, d_alpha_out, L, C_msa, C_state, 128, scratch);
    }
}

void RF2AbEngine::run_iter_block(float* d_msa, float* d_pair,
                                 float* d_R, float* d_T, const float* d_xyz_in,
                                 float* d_state, const int32_t* d_idx,
                                 const IterBlockWeights& w,
                                 int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col,
                                 DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int C_pair = cfg_.d_pair;
    int C_state = cfg_.se3_full.l0_out;

    // 1. Current BB coordinates xyz = R @ xyz_in + T & rbf_feat = rbf64(CA) + pos(idx)
    float* d_xyz = scratch.alloc<float>(L * 9);
    float* d_rbf = scratch.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
    apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R, d_T, d_xyz_in, d_xyz, L);
    pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
        d_xyz, nullptr, d_idx, w.pos_emb_w, d_rbf, L, 3, 1, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);

    // 2. msa2msa (MSAPairStr2MSA)
    const BF16Shadow* bf16 = opt_bf16();
    {
        CUDESIGN_PROF_SCOPE("rf2.m2m", stream_);
        ArenaScope m2m_s(scratch);
        float* pair_rbf = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
        float* rbf_emb = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
        launch_layernorm_f32(d_pair, w.m2m_norm_pair_w, w.m2m_norm_pair_b, pair_rbf, LL, C_pair, kRfLnEps, stream_);
        linear_opt_bf16(cublas_, stream_, d_rbf, w.m2m_emb_rbf_w, w.m2m_emb_rbf_b, rbf_emb, LL, C_pair, cfg_.d_rbf, scratch, bf16);
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(pair_rbf, rbf_emb, LL * C_pair);

        float* st_n = scratch.alloc<float>(L * C_state);
        float* st_proj = scratch.alloc<float>(L * C_msa);
        launch_layernorm_f32(d_state, w.m2m_norm_state_w, w.m2m_norm_state_b, st_n, L, C_state, kRfLnEps, stream_);
        linear_f32(cublas_, stream_, st_n, w.m2m_proj_state_w, w.m2m_proj_state_b, st_proj, L, C_msa, C_state);
        add_inplace_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa, st_proj, L * C_msa);

        {
            ArenaScope ra_s(scratch);
            run_msa_row_attn_n1_add_f32(cublas_, stream_, d_msa, pair_rbf, w.m2m_row_attn,
                                        L, C_msa, C_pair, n_head_msa, C_hidden_msa, scratch, bf16);
        }
        {
            ArenaScope ca_s(scratch);
            run_msa_col_attn_n1_add_f32(cublas_, stream_, d_msa, w.m2m_col_attn,
                                        L, C_msa, n_head_msa, C_hidden_msa, use_global_col, scratch, bf16);
        }
        run_ffn_add_arena(cublas_, stream_, d_msa, w.m2m_ff, L, C_msa, 4 * C_msa, scratch, bf16);
    }

    // 3. msa2pair
    {
        CUDESIGN_PROF_SCOPE("rf2.m2p", stream_);
        ArenaScope m2p_s(scratch);
        run_msa2pair_n1_add_f32(cublas_, stream_, d_msa, d_pair, w.m2p,
                                L, C_msa, C_pair, cfg_.d_hidden / 2, scratch, bf16);
    }

    // 4. pair2pair
    run_pair_str_to_pair(d_pair, d_rbf, d_state, w.p2p,
                         L, C_pair, cfg_.n_head_pair, cfg_.d_hidden, C_state, scratch);

    // 5. str2str (full graph: top_k = -1, no sc_pred needed for intermediate blocks!)
    {
        CUDESIGN_PROF_SCOPE("rf2.s2s.total", stream_);
        run_str2str(d_msa, d_pair, d_R, d_T, d_xyz, d_state, nullptr, d_idx,
                    w.s2s, cfg_.se3_full, L, C_msa, C_pair, C_state, -1, false, scratch);
    }
}

void RF2AbEngine::run_cycle_trunk_on_device(int L, bool apply_mask_recycle, const RF2DebugDump* debug) {
    ArenaScope trunk_scope(scratch_);
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    // 1. latent_emb + full_emb
    linear_f32(cublas_, stream_, d_msa_lat_in_, w_.lat_emb_w, w_.lat_emb_b, d_msa_, L, C_msa, 48);
    add_seq_emb_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa_, d_seq_, w_.lat_emb_q_w, L, C_msa);
    init_pair_emb_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(
        d_seq_, d_idx_, w_.lat_emb_left_w, w_.lat_emb_right_w, w_.lat_pos_emb_w, d_pair_, L, C_pair);
    lookup_emb_kernel<<<(L * C_state_top + 255) / 256, 256, 0, stream_>>>(
        d_seq_, w_.lat_emb_state_w, d_state_top_, L, C_state_top);

    linear_f32(cublas_, stream_, d_msa_full_in_, w_.full_emb_w, w_.full_emb_b, d_msa_full_, L, C_msa_full, 25);
    add_seq_emb_kernel<<<(L * C_msa_full + 255) / 256, 256, 0, stream_>>>(
        d_msa_full_, d_seq_, w_.full_emb_q_w, L, C_msa_full);

    // 2. Recycling
    {
        ArenaScope rec_s(scratch_);
        float* msa_r = scratch_.alloc<float>(L * C_msa);
        float* pair_r = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        float* st_r = scratch_.alloc<float>(L * C_state_top);
        float* cb = scratch_.alloc<float>(L * 3);
        float* dist_cb = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        float* cat_d = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 2 * C_state_top));
        float* dist_p = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);

        launch_layernorm_f32(d_state_prev_, w_.rec_norm_state_w, w_.rec_norm_state_b,
                             st_r, L, C_state_top, kRfLnEps, stream_);
        launch_layernorm_f32(d_msa_prev_, w_.rec_norm_msa_w, w_.rec_norm_msa_b,
                             msa_r, L, C_msa, kRfLnEps, stream_);
        launch_layernorm_f32(d_pair_prev_, w_.rec_norm_pair_w, w_.rec_norm_pair_b,
                             pair_r, LL, C_pair, kRfLnEps, stream_);

        rf_get_cb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz_prev_, cb, L, 3);
        pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            cb, apply_mask_recycle ? d_mask_rec_ : nullptr, nullptr, nullptr, dist_cb,
            L, 1, 0, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        concat_recycle_dist_kernel<<<(LL * (cfg_.d_rbf + 2 * C_state_top) + 255) / 256, 256, 0, stream_>>>(
            dist_cb, st_r, cat_d, L, cfg_.d_rbf, C_state_top);
        linear_opt_bf16(cublas_, stream_, cat_d, w_.rec_proj_dist_w, w_.rec_proj_dist_b,
                        dist_p, LL, C_pair, cfg_.d_rbf + 2 * C_state_top, scratch_, opt_bf16());
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(pair_r, dist_p, LL * C_pair);

        add_inplace_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa_, msa_r, L * C_msa);
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(d_pair_, pair_r, LL * C_pair);
        add_inplace_kernel<<<(L * C_state_top + 255) / 256, 256, 0, stream_>>>(d_state_top_, st_r, L * C_state_top);
    }

    // 3. Add precomputed template embeddings
    add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(d_pair_, d_templ_pair_add_, LL * C_pair);
    add_inplace_kernel<<<(L * C_state_top + 255) / 256, 256, 0, stream_>>>(d_state_top_, d_templ_state_add_, L * C_state_top);

    if (debug && debug->dump_cycle0_stages) {
        dump_device_f32(debug->out_dir + "/cu_c0_templ_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
        dump_device_f32(debug->out_dir + "/cu_c0_templ_state.f32", d_state_top_, L * C_state_top, stream_);
    }

    // 4. Simulator (40 fixed-topology blocks: 4 extra + 36 main!)
    init_rigid_from_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz_prev_, d_R_, d_T_, d_xyz_in_, L);
    linear_f32(cublas_, stream_, d_state_top_, w_.sim_proj_state_w, w_.sim_proj_state_b,
               d_state_full_, L, C_state_full, C_state_top);

    for (int b = 0; b < cfg_.n_extra_block; ++b) {
        run_iter_block(d_msa_full_, d_pair_, d_R_, d_T_, d_xyz_in_, d_state_full_, d_idx_,
                       w_.extra_blocks[b], L, C_msa_full, cfg_.n_head_msa, 8, true, scratch_);
        if (debug && debug->dump_cycle0_stages && b == 0) {
            dump_device_f32(debug->out_dir + "/cu_c0_extra0_msa.f32", d_msa_full_, L * C_msa_full, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_extra0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_extra0_state.f32", d_state_full_, L * C_state_full, stream_);
        }
    }
    if (debug && debug->dump_cycle0_stages) {
        dump_device_f32(debug->out_dir + "/cu_c0_extra_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
    }

    for (int b = 0; b < cfg_.n_main_block; ++b) {
        run_iter_block(d_msa_, d_pair_, d_R_, d_T_, d_xyz_in_, d_state_full_, d_idx_,
                       w_.main_blocks[b], L, C_msa, cfg_.n_head_msa, cfg_.d_hidden, false, scratch_);
        if (debug && debug->dump_cycle0_stages && b == 0) {
            dump_device_f32(debug->out_dir + "/cu_c0_main0_msa.f32", d_msa_, L * C_msa, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_main0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
        }
    }
    if (debug && debug->dump_cycle0_stages) {
        dump_device_f32(debug->out_dir + "/cu_c0_main_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
    }

    linear_f32(cublas_, stream_, d_state_full_, w_.sim_proj_state2_w, w_.sim_proj_state2_b,
               d_state_top_, L, C_state_top, C_state_full);
}

std::vector<RF2CycleResult> RF2AbEngine::predict(const RF2Inputs& in,
                                                 int num_recycles,
                                                 int& best_cycle_idx,
                                                 const RF2DebugDump* debug,
                                                 bool use_cuda_graph) {
    int L = in.L;
    if (L <= 0 || L > 2048) {
        throw std::runtime_error("RF2AbEngine::predict: L must be in [1, 2048]");
    }
    if (num_recycles < 0 || num_recycles > 50) {
        throw std::runtime_error("RF2AbEngine::predict: num_recycles must be in [0, 50]");
    }
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out; // 64

    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);

    // Upload inputs once
    CUDA_CHECK(cudaMemcpyAsync(d_msa_lat_in_, in.msa_latent, L * 48 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_msa_full_in_, in.msa_full, L * 25 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_, in.seq, L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_idx_, in.idx, L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t1d_, in.t1d, L * cfg_.d_t1d * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t2d_, in.t2d, static_cast<size_t>(LL) * cfg_.d_t2d * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_xyz_t_, in.xyz_t_ca, L * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_alpha_t_, in.alpha_t, L * 30 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mask_t_, in.mask_t, LL * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_xyz_prev_, in.xyz_prev_bb, L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (in.mask_recycle) {
        CUDA_CHECK(cudaMemcpyAsync(d_mask_rec_, in.mask_recycle, LL * sizeof(float), cudaMemcpyHostToDevice, stream_));
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_mask_rec_, 0, LL * sizeof(float), stream_));
    }

    CUDA_CHECK(cudaMemsetAsync(d_msa_prev_, 0, L * C_msa * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_pair_prev_, 0, static_cast<size_t>(LL) * C_pair * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_state_prev_, 0, L * C_state_top * sizeof(float), stream_));

    // Precompute invariant template additions (T=1 exact!)
    {
        ArenaScope tmpl_s(scratch_);
        int d_t_in = cfg_.d_t2d + 2 * cfg_.d_t1d; // 90
        float* templ_in = scratch_.alloc<float>(static_cast<size_t>(LL) * d_t_in);
        float* templ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        float* templ_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        float* rbf_t = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        float* t_state = scratch_.alloc<float>(L * 32);

        concat_templ_2d_kernel<<<(LL * d_t_in + 255) / 256, 256, 0, stream_>>>(
            d_t2d_, d_t1d_, templ_in, L, cfg_.d_t2d, cfg_.d_t1d);
        linear_f32(cublas_, stream_, templ_in, w_.tmpl_emb_w, w_.tmpl_emb_b, templ, LL, cfg_.d_templ, d_t_in);
        pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            d_xyz_t_, d_mask_t_, nullptr, nullptr, rbf_t, L, 1, 0, cfg_.d_rbf, 0.0f, 31.5f, 0.5f);
        linear_f32(cublas_, stream_, d_t1d_, w_.tmpl_stack_proj_t1d_w, w_.tmpl_stack_proj_t1d_b,
                   t_state, L, 32, cfg_.d_t1d);

        for (int b = 0; b < 2; ++b) {
            run_pair_str_to_pair(templ, rbf_t, t_state, w_.tmpl_blocks[b],
                                 L, cfg_.d_templ, cfg_.n_head_templ, cfg_.d_hidden_templ, 32, scratch_);
        }
        launch_layernorm_f32(templ, w_.tmpl_stack_norm_w, w_.tmpl_stack_norm_b,
                             templ_ln, LL, cfg_.d_templ, kRfLnEps, stream_);

        // T=1 attn(pair, templ_ln, templ_ln) -> to_out(to_v(templ_ln))
        int hd_t = cfg_.n_head_templ * cfg_.d_hidden_templ; // 128
        float* tv = scratch_.alloc<float>(static_cast<size_t>(LL) * hd_t);
        linear_f32(cublas_, stream_, templ_ln, w_.tmpl_attn_v_w, nullptr, tv, LL, hd_t, cfg_.d_templ);
        linear_f32(cublas_, stream_, tv, w_.tmpl_attn_out_w, w_.tmpl_attn_out_b, d_templ_pair_add_, LL, C_pair, hd_t);

        // T=1 attn_tor(state, proj_t1d([t1d, alpha_t])) -> to_out(to_v(t1d_tor))
        float* t1d_a = scratch_.alloc<float>(L * (cfg_.d_t1d + 30));
        float* t1d_tor = scratch_.alloc<float>(L * cfg_.d_templ);
        float* tor_v = scratch_.alloc<float>(L * hd_t);
        concat_t1d_alpha_kernel<<<(L * (cfg_.d_t1d + 30) + 255) / 256, 256, 0, stream_>>>(
            d_t1d_, d_alpha_t_, t1d_a, L, cfg_.d_t1d, 30);
        linear_f32(cublas_, stream_, t1d_a, w_.tmpl_proj_t1d_w, w_.tmpl_proj_t1d_b,
                   t1d_tor, L, cfg_.d_templ, cfg_.d_t1d + 30);
        linear_f32(cublas_, stream_, t1d_tor, w_.tmpl_attn_tor_v_w, nullptr, tor_v, L, hd_t, cfg_.d_templ);
        linear_f32(cublas_, stream_, tor_v, w_.tmpl_attn_tor_out_w, w_.tmpl_attn_tor_out_b,
                   d_templ_state_add_, L, C_state_top, hd_t);
    }

    std::vector<RF2CycleResult> results;
    results.reserve(num_recycles + 1);
    best_cycle_idx = 0;
    float best_plddt = -1.0f;

    for (int cyc = 0; cyc <= num_recycles; ++cyc) {
        ArenaScope cyc_scope(scratch_);

        // Cycles 1..num_recycles have 100% identical fixed topology (mask_recycle=nullptr):
        // capture & replay whole 40-block trunk via CUDA Graph!
        if (cyc == 0 || !use_cuda_graph) {
            run_cycle_trunk_on_device(L, (cyc == 0 && in.mask_recycle != nullptr),
                                      (cyc == 0) ? debug : nullptr);
        } else {
            GraphKey gkey{
                static_cast<uint64_t>(L),
                static_cast<uint64_t>(fast_mode_ ? 1 : 0),
                static_cast<uint64_t>(ws_base_offset_),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratch_.base())),
                scratch_.mapping_epoch(),
                0ULL};
            cudaGraphExec_t exec = trunk_graph_pool_.get(gkey);
            if (!exec) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cudaGraph_t g = nullptr;
                StreamCaptureGuard cap(stream_);
                run_cycle_trunk_on_device(L, false, nullptr);
                cap.end(&g);
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                trunk_graph_pool_.put(gkey, g, exec);
            }
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        }

        // Refinement blocks (4 iterations sharing str_refiner weights, top_k = 64)
        for (int r = 0; r < cfg_.n_ref_block; ++r) {
            apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_in_, d_xyz_cur_, L);
            bool last_ref = (r == cfg_.n_ref_block - 1);
            run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_, last_ref ? d_alpha_ : nullptr,
                        d_idx_, w_.str_refiner, cfg_.se3_topk, L, C_msa, C_pair, C_state_top, 64, last_ref, scratch_);
        }

        // Final backbone xyz for this cycle
        apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_in_, d_xyz_cur_, L);

        // 5. Auxiliary heads: PAE & LDDT
        linear_f32(cublas_, stream_, d_pair_, w_.pae_proj_w, w_.pae_proj_b, d_logits_pae_, LL, 64, C_pair);
        {
            ArenaScope ld_s(scratch_);
            float* st_n = scratch_.alloc<float>(L * C_state_top);
            float* h1 = scratch_.alloc<float>(L * 128);
            float* h2 = scratch_.alloc<float>(L * 128);
            launch_layernorm_f32(d_state_top_, w_.lddt_norm_w, w_.lddt_norm_b, st_n, L, C_state_top, kRfLnEps, stream_);
            linear_f32(cublas_, stream_, st_n, w_.lddt_l1_w, w_.lddt_l1_b, h1, L, 128, C_state_top, true, false);
            linear_f32(cublas_, stream_, h1, w_.lddt_l2_w, w_.lddt_l2_b, h2, L, 128, 128, true, false);
            linear_f32(cublas_, stream_, h2, w_.lddt_proj_w, w_.lddt_proj_b, d_logits_lddt_, L, 50, 128);
        }

        if (debug && debug->dump_cycle0_stages && cyc == 0) {
            dump_device_f32(debug->out_dir + "/cu_c0_msa_out.f32", d_msa_, L * C_msa, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_pair_out.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_state_out.f32", d_state_top_, L * C_state_top, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_alpha.f32", d_alpha_, L * 20, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_xyz_bb.f32", d_xyz_cur_, L * 9, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_logits_pae.f32", d_logits_pae_, static_cast<size_t>(LL) * 64, stream_);
            dump_device_f32(debug->out_dir + "/cu_c0_logits_lddt.f32", d_logits_lddt_, L * 50, stream_);
        }

        // Copy cycle outputs to host & compute metrics
        RF2CycleResult res;
        res.cycle = cyc;
        res.xyz_bb.resize(L * 9);
        res.alpha.resize(L * 20);
        res.logits_pae.resize(static_cast<size_t>(LL) * 64);
        res.logits_lddt.resize(L * 50);

        CUDA_CHECK(cudaMemcpyAsync(res.xyz_bb.data(), d_xyz_cur_, L * 9 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(res.alpha.data(), d_alpha_, L * 20 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(res.logits_pae.data(), d_logits_pae_, static_cast<size_t>(LL) * 64 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(res.logits_lddt.data(), d_logits_lddt_, L * 50 * sizeof(float), cudaMemcpyDeviceToHost, stream_));

        // Update recycle buffers on GPU (idealize N/CA/C matching XYZConverter.compute_all_atom(non_ideal=True)!)
        if (cyc < num_recycles) {
            CUDA_CHECK(cudaMemcpyAsync(d_msa_prev_, d_msa_, L * C_msa * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pair_prev_, d_pair_, static_cast<size_t>(LL) * C_pair * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_state_prev_, d_state_top_, L * C_state_top * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            idealize_bb_rf2_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_seq_, d_xyz_cur_, d_xyz_prev_, L);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream_));
        compute_rf2_metrics_host(res.logits_pae, res.logits_lddt, in.same_chain, L, res.mean_plddt, res.i_pae);

        if (res.mean_plddt > best_plddt) {
            best_plddt = res.mean_plddt;
            best_cycle_idx = cyc;
        }
        if (debug && cyc == num_recycles) {
            dump_device_f32(debug->out_dir + "/cu_final_xyz_bb.f32", d_xyz_cur_, L * 9, stream_);
            dump_device_f32(debug->out_dir + "/cu_final_logits_pae.f32", d_logits_pae_, static_cast<size_t>(LL) * 64, stream_);
            dump_device_f32(debug->out_dir + "/cu_final_logits_lddt.f32", d_logits_lddt_, L * 50, stream_);
        }
        results.push_back(std::move(res));
    }

    return results;
}

} // namespace rfantibody
} // namespace cudesign
