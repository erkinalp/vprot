#include "rfdiff_engine.cuh"
#include "ab_pose.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>

namespace cudesign {
namespace rfantibody {

namespace {

constexpr float kRfDiffDMin = 0.0f;
constexpr float kRfDiffDMax = 20.0f;
constexpr float kRfDiffDSigma = 20.0f / 36.0f;

// ============================================================================
// RFdiffusion-specific kernels
// ============================================================================

// pair[i, j, c] = left[j, c] + right[i, c] + pos_emb[clamp(idx[j]-idx[i]+32, 0, 64), c]
__global__ void rfdiff_init_pair_kernel(const float* __restrict__ left,    // [L, d_pair]
                                        const float* __restrict__ right,   // [L, d_pair]
                                        const int32_t* __restrict__ idx,   // [L]
                                        const float* __restrict__ pos_emb, // [65, d_pair]
                                        float* __restrict__ pair_out,      // [L, L, d_pair]
                                        int L, int d_pair) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * d_pair;
    if (tid >= total) return;
    int c = tid % d_pair;
    int p = tid / d_pair;
    int i = p / L;
    int j = p % L;
    int sep = idx[j] - idx[i];
    int bin = min(max(sep + 32, 0), 64);
    pair_out[tid] = left[j * d_pair + c] + right[i * d_pair + c] + pos_emb[bin * d_pair + c];
}

// Concat [dist (d_rbf), state[i] (d_state), state[j] (d_state)] -> [L, L, d_rbf + 2*d_state]
__global__ void rfdiff_concat_recycle_kernel(const float* __restrict__ dist,
                                             const float* __restrict__ state,
                                             float* __restrict__ out,
                                             int L, int d_rbf, int d_state) {
    int out_dim = d_rbf + 2 * d_state;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * out_dim;
    if (tid >= total) return;
    int c = tid % out_dim;
    int p = tid / out_dim;
    int i = p / L;
    int j = p % L;
    if (c < d_rbf) out[tid] = dist[static_cast<size_t>(p) * d_rbf + c];
    else if (c < d_rbf + d_state) out[tid] = state[i * d_state + (c - d_rbf)];
    else out[tid] = state[j * d_state + (c - d_rbf - d_state)];
}

// Concat [t2d (d_t2d), t1d[i] (d_t1d), t1d[j] (d_t1d)] -> [L, L, d_t2d + 2*d_t1d]
__global__ void rfdiff_concat_templ_2d_kernel(const float* __restrict__ t2d,
                                              const float* __restrict__ t1d,
                                              float* __restrict__ out,
                                              int L, int d_t2d, int d_t1d) {
    int out_dim = d_t2d + 2 * d_t1d;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * L * out_dim;
    if (tid >= total) return;
    int c = tid % out_dim;
    int p = tid / out_dim;
    int i = p / L;
    int j = p % L;
    if (c < d_t2d) out[tid] = t2d[static_cast<size_t>(p) * d_t2d + c];
    else if (c < d_t2d + d_t1d) out[tid] = t1d[i * d_t1d + (c - d_t2d)];
    else out[tid] = t1d[j * d_t1d + (c - d_t2d - d_t1d)];
}

// Concat two [rows, da] and [rows, db] tensors along last dim -> [rows, da + db]
__global__ void concat_last_dim_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       int rows, int da, int db) {
    int D = da + db;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= rows * D) return;
    int r = tid / D;
    int c = tid % D;
    out[tid] = (c < da) ? a[static_cast<size_t>(r) * da + c]
                        : b[static_cast<size_t>(r) * db + (c - da)];
}

// Initialize R_in = I_3, T_in = xyz[:,1,:], xyz_centered = xyz - T_in
__global__ void rfdiff_init_rigid_kernel(const float* __restrict__ xyz,
                                         float* __restrict__ R_out,
                                         float* __restrict__ T_out,
                                         float* __restrict__ xyz_centered,
                                         int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    float* R = R_out + i * 9;
    R[0] = 1; R[1] = 0; R[2] = 0;
    R[3] = 0; R[4] = 1; R[5] = 0;
    R[6] = 0; R[7] = 0; R[8] = 1;

    const float* x = xyz + i * 9;
    float cax = x[3], cay = x[4], caz = x[5];
    T_out[i * 3 + 0] = cax;
    T_out[i * 3 + 1] = cay;
    T_out[i * 3 + 2] = caz;

    float* xc = xyz_centered + i * 9;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        xc[a * 3 + 0] = x[a * 3 + 0] - cax;
        xc[a * 3 + 1] = x[a * 3 + 1] - cay;
        xc[a * 3 + 2] = x[a * 3 + 2] - caz;
    }
}

// RFdiffusion Str2Str l1_feats: [L, 3, 3] = [N - CA, 0, C - CA]
__global__ void extract_rfdiff_l1_kernel(const float* __restrict__ xyz,
                                         float* __restrict__ l1_out,
                                         int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* x = xyz + i * 9;
    float cax = x[3], cay = x[4], caz = x[5];
    float* o = l1_out + i * 9;
    o[0] = x[0] - cax; o[1] = x[1] - cay; o[2] = x[2] - caz;
    o[3] = 0.0f;       o[4] = 0.0f;       o[5] = 0.0f;
    o[6] = x[6] - cax; o[7] = x[7] - cay; o[8] = x[8] - caz;
}

// Scalar pLDDT from logits [L, 50]: bins = linspace(0.02, 1.0, 50) (matching RoseTTAFoldModel.py:168!)
__global__ void rfdiff_plddt_kernel(const float* __restrict__ logits, float* __restrict__ plddt_out, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* r = logits + i * 50;
    float mx = r[0];
    for (int b = 1; b < 50; ++b) mx = fmaxf(mx, r[b]);
    float s = 0.0f, acc = 0.0f;
    for (int b = 0; b < 50; ++b) {
        float e = expf(r[b] - mx);
        s += e;
        float bin = 0.02f + 0.98f * (static_cast<float>(b) / 49.0f);
        acc += e * bin;
    }
    plddt_out[i] = acc / s;
}

__global__ void rfdiff_count_adj_rows_kernel(const uint8_t* __restrict__ adj, int32_t* __restrict__ row_counts, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const uint8_t* arow = adj + static_cast<size_t>(i) * L;
    int cnt = 0;
    for (int j = 0; j < L; ++j) cnt += arow[j];
    row_counts[i] = cnt;
}

__global__ void rfdiff_fill_topk_edges_kernel(const uint8_t* __restrict__ adj,
                                              const int32_t* __restrict__ row_offsets,
                                              const float* __restrict__ xyz,
                                              const float* __restrict__ pair_e,
                                              int32_t* __restrict__ src_out,
                                              int32_t* __restrict__ dst_out,
                                              float* __restrict__ rel_pos_out,
                                              float* __restrict__ edge_feat_out,
                                              int L, int E_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    int pos = row_offsets[i];
    const uint8_t* arow = adj + static_cast<size_t>(i) * L;
    const float* pi = xyz + i * 9 + 3;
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
// Native GPU xyz_to_t2d + single_T_correct_selfcond kernels
// ============================================================================
__device__ inline float dev_dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

__device__ inline float dev_dih(float ax, float ay, float az,
                                float bx, float by, float bz,
                                float cx, float cy, float cz,
                                float dx, float dy, float dz) {
    float b0x = ax - bx, b0y = ay - by, b0z = az - bz;
    float b1x = cx - bx, b1y = cy - by, b1z = cz - bz;
    float b2x = dx - cx, b2y = dy - cy, b2z = dz - cz;
    float n1 = sqrtf(b1x * b1x + b1y * b1y + b1z * b1z) + 1e-8f;
    b1x /= n1; b1y /= n1; b1z /= n1;
    float d01 = dev_dot3(b0x, b0y, b0z, b1x, b1y, b1z);
    float d21 = dev_dot3(b2x, b2y, b2z, b1x, b1y, b1z);
    float vx = b0x - d01 * b1x, vy = b0y - d01 * b1y, vz = b0z - d01 * b1z;
    float wx = b2x - d21 * b1x, wy = b2y - d21 * b1y, wz = b2z - d21 * b1z;
    float x = dev_dot3(vx, vy, vz, wx, wy, wz);
    float crx = b1y * vz - b1z * vy;
    float cry = b1z * vx - b1x * vz;
    float crz = b1x * vy - b1y * vx;
    float y = dev_dot3(crx, cry, crz, wx, wy, wz);
    return atan2f(y, x);
}

__device__ inline float dev_ang(float ax, float ay, float az,
                                float bx, float by, float bz,
                                float cx, float cy, float cz) {
    float vx = ax - bx, vy = ay - by, vz = az - bz;
    float wx = cx - bx, wy = cy - by, wz = cz - bz;
    float nv = sqrtf(vx * vx + vy * vy + vz * vz) + 1e-8f;
    float nw = sqrtf(wx * wx + wy * wy + wz * wz) + 1e-8f;
    float cs = dev_dot3(vx / nv, vy / nv, vz / nv, wx / nw, wy / nw, wz / nw);
    cs = fminf(fmaxf(cs, -1.0f), 1.0f);
    return acosf(cs);
}

__global__ void xyz_to_t2d_45_kernel(const float* __restrict__ xyz, // [L, 3, 3]
                                     const float* __restrict__ cb,  // [L, 3]
                                     float* __restrict__ t2d,       // [L, L, 45]
                                     int L) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L * L) return;
    int i = p / L;
    int j = p % L;
    float* out = t2d + static_cast<size_t>(p) * 45;
    for (int c = 0; c < 45; ++c) out[c] = 0.0f;

    float cbi_x = cb[i * 3 + 0], cbi_y = cb[i * 3 + 1], cbi_z = cb[i * 3 + 2];
    float cbj_x = cb[j * 3 + 0], cbj_y = cb[j * 3 + 1], cbj_z = cb[j * 3 + 2];
    float dx = cbi_x - cbj_x, dy = cbi_y - cbj_y, dz = cbi_z - cbj_z;
    float d = (i == j) ? 999.9f : sqrtf(dx * dx + dy * dy + dz * dz);
    if (isnan(d) || d >= 20.0f) d = 999.9f;

    // bucketize against linspace(2.5, 20.0, 36): bin k = first k where d <= 2.5 + 0.5*k
    int bin = 36;
    if (d < 20.0f) {
        for (int k = 0; k < 36; ++k) {
            if (d <= 2.5f + 0.5f * static_cast<float>(k)) {
                bin = k;
                break;
            }
        }
    }
    out[bin] = 1.0f;

    if (d < 20.0f) {
        const float* xi = xyz + i * 9;
        const float* xj = xyz + j * 9;
        float omega = dev_dih(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z, xj[3], xj[4], xj[5]);
        float theta = dev_dih(xi[0], xi[1], xi[2], xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        float phi = dev_ang(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        out[37] = isnan(omega) ? 0.0f : sinf(omega);
        out[38] = isnan(theta) ? 0.0f : sinf(theta);
        out[39] = isnan(phi) ? 0.0f : sinf(phi);
        out[40] = isnan(omega) ? 0.0f : cosf(omega);
        out[41] = isnan(theta) ? 0.0f : cosf(theta);
        out[42] = isnan(phi) ? 0.0f : cosf(phi);
    }
    out[43] = 1.0f;
    out[44] = 0.0f;
}

__global__ void apply_correct_selfcond_kernel(float* __restrict__ t2d,             // [L, L, 45]
                                              const float* __restrict__ t2d_true,  // [L, L, 45]
                                              const uint8_t* __restrict__ cmask2d, // [L, L]
                                              int L) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L * L) return;
    float* dst = t2d + static_cast<size_t>(p) * 45;
    if (cmask2d[p]) {
        const float* src = t2d_true + static_cast<size_t>(p) * 45;
        for (int c = 0; c < 45; ++c) dst[c] = src[c];
    } else {
        dst[43] = 0.0f;
        dst[44] = 1.0f;
    }
}

// ============================================================================
// Weight binding helpers
// ============================================================================
FFNWeights bind_ffn_rd(const WeightSlab& s, const std::string& p) {
    FFNWeights w{};
    w.norm_w = s.f32(p + "norm.weight");
    w.norm_b = s.f32(p + "norm.bias");
    w.l1_w = s.f32(p + "linear1.weight");
    w.l1_b = s.f32(p + "linear1.bias");
    w.l2_w = s.f32(p + "linear2.weight");
    w.l2_b = s.f32(p + "linear2.bias");
    return w;
}

MSARowAttnWeights bind_msa_row_rd(const WeightSlab& s, const std::string& p) {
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

MSAColAttnWeights bind_msa_col_rd(const WeightSlab& s, const std::string& p) {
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

MSA2PairWeights bind_m2p_rd(const WeightSlab& s, const std::string& p) {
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

BiasedAxialAttnWeights bind_axial_rd(const WeightSlab& s, const std::string& p) {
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

RFdiffPairStr2PairWeights bind_p2p_rd(const WeightSlab& s, const std::string& p) {
    RFdiffPairStr2PairWeights w{};
    w.emb_rbf_w = s.f32(p + "emb_rbf.weight");
    w.emb_rbf_b = s.f32(p + "emb_rbf.bias");
    w.proj_rbf_w = s.f32(p + "proj_rbf.weight");
    w.proj_rbf_b = s.f32(p + "proj_rbf.bias");
    w.row_attn = bind_axial_rd(s, p + "row_attn.");
    w.col_attn = bind_axial_rd(s, p + "col_attn.");
    w.ff = bind_ffn_rd(s, p + "ff.");
    return w;
}

SCPredWeights bind_sc_rd(const WeightSlab& s, const std::string& p) {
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

RFdiffStr2StrWeights bind_s2s_rd(const WeightSlab& s, const std::string& p, const SE3Config& cfg) {
    RFdiffStr2StrWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.embed_x_w = s.f32(p + "embed_x.weight");
    w.embed_x_b = s.f32(p + "embed_x.bias");
    w.embed_e1_w = s.f32(p + "embed_e1.weight");
    w.embed_e1_b = s.f32(p + "embed_e1.bias");
    w.embed_e2_w = s.f32(p + "embed_e2.weight");
    w.embed_e2_b = s.f32(p + "embed_e2.bias");
    w.norm_node_w = s.f32(p + "norm_node.weight");
    w.norm_node_b = s.f32(p + "norm_node.bias");
    w.norm_edge1_w = s.f32(p + "norm_edge1.weight");
    w.norm_edge1_b = s.f32(p + "norm_edge1.bias");
    w.norm_edge2_w = s.f32(p + "norm_edge2.weight");
    w.norm_edge2_b = s.f32(p + "norm_edge2.bias");
    w.se3 = bind_se3_weights(s, p + "se3.se3.", cfg);
    w.sc_pred = bind_sc_rd(s, p + "sc_predictor.");
    return w;
}

RFdiffIterBlockWeights bind_iter_rd(const WeightSlab& s, const std::string& p, const SE3Config& cfg) {
    RFdiffIterBlockWeights w{};
    std::string m2m = p + "msa2msa.";
    w.m2m_norm_pair_w = s.f32(m2m + "norm_pair.weight");
    w.m2m_norm_pair_b = s.f32(m2m + "norm_pair.bias");
    w.m2m_proj_pair_w = s.f32(m2m + "proj_pair.weight");
    w.m2m_proj_pair_b = s.f32(m2m + "proj_pair.bias");
    w.m2m_norm_state_w = s.f32(m2m + "norm_state.weight");
    w.m2m_norm_state_b = s.f32(m2m + "norm_state.bias");
    w.m2m_proj_state_w = s.f32(m2m + "proj_state.weight");
    w.m2m_proj_state_b = s.f32(m2m + "proj_state.bias");
    w.m2m_row_attn = bind_msa_row_rd(s, m2m + "row_attn.");
    w.m2m_col_attn = bind_msa_col_rd(s, m2m + "col_attn.");
    w.m2m_ff = bind_ffn_rd(s, m2m + "ff.");
    w.m2p = bind_m2p_rd(s, p + "msa2pair.");
    w.p2p = bind_p2p_rd(s, p + "pair2pair.");
    w.s2s = bind_s2s_rd(s, p + "str2str.", cfg);
    return w;
}

void dump_dev_f32_rd(const std::string& path, const float* d_ptr, size_t count, cudaStream_t stream) {
    std::vector<float> h(count);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(count * sizeof(float)));
}

// ============================================================================
// Exact Host SO(3) / IGSO(3) + Euclidean Reverse Diffusion Helpers
// ============================================================================
struct Mat3 {
    double m[3][3];
};

Mat3 mat3_mul(const Mat3& a, const Mat3& b) {
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += a.m[i][k] * b.m[k][j];
            c.m[i][j] = s;
        }
    return c;
}

Mat3 mat3_transpose(const Mat3& a) {
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c.m[i][j] = a.m[j][i];
    return c;
}

Mat3 rigid_from_3_points_host(const float* n, const float* ca, const float* c) {
    double v1[3] = {c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]};
    double v2[3] = {n[0] - ca[0], n[1] - ca[1], n[2] - ca[2]};
    double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
    double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
    double d12 = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double u2[3] = {v2[0] - d12 * e1[0], v2[1] - d12 * e1[1], v2[2] - d12 * e1[2]};
    double n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) + 1e-8;
    double e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};
    double e3[3] = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    };
    Mat3 R{};
    for (int i = 0; i < 3; ++i) {
        R.m[i][0] = e1[i];
        R.m[i][1] = e2[i];
        R.m[i][2] = e3[i];
    }
    return R;
}

// SO(3) log map: rotation matrix -> axis-angle vector w (|w| = theta in [0, pi])
void so3_log(const Mat3& R, double w[3]) {
    double tr = R.m[0][0] + R.m[1][1] + R.m[2][2];
    double cs = std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)));
    double theta = std::acos(cs);
    if (theta < 1e-6) {
        w[0] = 0.5 * (R.m[2][1] - R.m[1][2]);
        w[1] = 0.5 * (R.m[0][2] - R.m[2][0]);
        w[2] = 0.5 * (R.m[1][0] - R.m[0][1]);
    } else if (theta > 3.14159265358979323846 - 1e-4) {
        // Stable extraction near theta -> pi from symmetric (R + I) / 2 = u * u^T
        double B[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                B[i][j] = 0.5 * (R.m[i][j] + R.m[j][i]) + (i == j ? 1.0 : 0.0);
        int best_c = 0;
        double best_n2 = -1.0;
        for (int c = 0; c < 3; ++c) {
            double n2 = B[0][c] * B[0][c] + B[1][c] * B[1][c] + B[2][c] * B[2][c];
            if (n2 > best_n2) { best_n2 = n2; best_c = c; }
        }
        double inv_n = (best_n2 > 1e-18) ? (1.0 / std::sqrt(best_n2)) : 0.0;
        double ax[3] = {B[0][best_c] * inv_n, B[1][best_c] * inv_n, B[2][best_c] * inv_n};
        double sk[3] = {R.m[2][1] - R.m[1][2], R.m[0][2] - R.m[2][0], R.m[1][0] - R.m[0][1]};
        if (ax[0] * sk[0] + ax[1] * sk[1] + ax[2] * sk[2] < 0.0) {
            ax[0] = -ax[0]; ax[1] = -ax[1]; ax[2] = -ax[2];
        }
        w[0] = theta * ax[0];
        w[1] = theta * ax[1];
        w[2] = theta * ax[2];
    } else {
        double k = theta / (2.0 * std::sin(theta));
        w[0] = k * (R.m[2][1] - R.m[1][2]);
        w[1] = k * (R.m[0][2] - R.m[2][0]);
        w[2] = k * (R.m[1][0] - R.m[0][1]);
    }
}

// SO(3) exp map (Rodrigues): axis-angle vector w -> rotation matrix
Mat3 so3_exp(const double w[3]) {
    double theta = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    Mat3 R{};
    if (theta < 1e-8) {
        R.m[0][0] = 1.0; R.m[0][1] = -w[2]; R.m[0][2] = w[1];
        R.m[1][0] = w[2]; R.m[1][1] = 1.0; R.m[1][2] = -w[0];
        R.m[2][0] = -w[1]; R.m[2][1] = w[0]; R.m[2][2] = 1.0;
        return R;
    }
    double a = std::sin(theta) / theta;
    double b = (1.0 - std::cos(theta)) / (theta * theta);
    double K[3][3] = {
        {0.0, -w[2], w[1]},
        {w[2], 0.0, -w[0]},
        {-w[1], w[0], 0.0},
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double k2 = 0.0;
            for (int k = 0; k < 3; ++k) k2 += K[i][k] * K[k][j];
            R.m[i][j] = (i == j ? 1.0 : 0.0) + a * K[i][j] + b * k2;
        }
    }
    return R;
}

// IGSO(3) score scalar d/d(omega) log f(omega; sigma) matching third_party/RFantibody/src/rfantibody/rfdiffusion/igso3.py:
//   f(omega; sigma) = sum_{l=0}^{L-1} (2l+1) * exp(-l*(l+1) * sigma^2 / 2) * sin((l+0.5)*omega) / sin(omega/2)
double igso3_score_scalar(double omega, double sigma) {
    if (omega < 1e-5) omega = 1e-5;
    double half_eps = 0.5 * sigma * sigma;
    double half_sin = std::sin(0.5 * omega);
    double half_cos = std::cos(0.5 * omega);
    double num = 0.0, den = 0.0;
    for (int l = 0; l < 2000; ++l) {
        double e = std::exp(-static_cast<double>(l * (l + 1)) * half_eps);
        if (e < 1e-14 && l > 8) break;
        double a = (l + 0.5) * omega;
        double sa = std::sin(a);
        double ca = std::cos(a);
        double term = (2.0 * l + 1.0) * e;
        double f_l = term * sa / half_sin;
        double df_l = term * ((l + 0.5) * ca * half_sin - 0.5 * sa * half_cos) / (half_sin * half_sin);
        den += f_l;
        num += df_l;
    }
    if (std::abs(den) < 1e-15) return -omega / (sigma * sigma + 1e-8);
    return num / den;
}

// 3x3 symmetric Jacobi eigendecomposition (A = V * diag(d) * V^T)
void jacobi_sym3(double A[3][3], double V[3][3], double d[3]) {
    for (int i = 0; i < 3; ++i) {
        d[i] = A[i][i];
        for (int j = 0; j < 3; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
        if (off < 1e-14) break;
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int k = 0; k < 3; ++k) {
            int p = pairs[k][0], q = pairs[k][1];
            double apq = A[p][q];
            if (std::fabs(apq) < 1e-15) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;
            double app = A[p][p], aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r == p || r == q) continue;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
            }
            for (int r = 0; r < 3; ++r) {
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = c * vrp - s * vrq;
                V[r][q] = s * vrp + c * vrq;
            }
        }
    }
    for (int i = 0; i < 3; ++i) d[i] = A[i][i];
}

// Align px0 to xt on fixed motif residues via full 3D Kabsch (rotation + translation),
// matching third_party/RFantibody/src/rfantibody/rfdiffusion/inference/utils.py:align_to_xt_motif
void align_px0_to_motif_com(const float* xt_bb, const float* px0_bb,
                            const uint8_t* diffusion_mask, int L,
                            std::vector<float>& px0_aligned) {
    px0_aligned.assign(px0_bb, px0_bb + L * 9);
    if (!diffusion_mask) return;
    double com_xt[3] = {0, 0, 0}, com_x0[3] = {0, 0, 0};
    int cnt = 0;
    for (int i = 0; i < L; ++i) {
        if (!diffusion_mask[i]) continue;
        for (int c = 0; c < 3; ++c) {
            com_xt[c] += xt_bb[i * 9 + 3 + c];
            com_x0[c] += px0_bb[i * 9 + 3 + c];
        }
        ++cnt;
    }
    if (cnt == 0) return;
    for (int c = 0; c < 3; ++c) { com_xt[c] /= cnt; com_x0[c] /= cnt; }

    double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    if (cnt >= 3) {
        double C[3][3] = {};
        for (int i = 0; i < L; ++i) {
            if (!diffusion_mask[i]) continue;
            double p[3] = {px0_bb[i * 9 + 3] - com_x0[0], px0_bb[i * 9 + 4] - com_x0[1], px0_bb[i * 9 + 5] - com_x0[2]};
            double q[3] = {xt_bb[i * 9 + 3] - com_xt[0], xt_bb[i * 9 + 4] - com_xt[1], xt_bb[i * 9 + 5] - com_xt[2]};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    C[r][c] += q[r] * p[c];
        }
        double CtC[3][3] = {};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    CtC[i][j] += C[k][i] * C[k][j];
        double V[3][3], evals[3];
        jacobi_sym3(CtC, V, evals);
        int ord[3] = {0, 1, 2};
        for (int a = 0; a < 3; ++a)
            for (int b = a + 1; b < 3; ++b)
                if (evals[ord[b]] > evals[ord[a]]) std::swap(ord[a], ord[b]);
        double Vs[3][3], sig[3];
        for (int col = 0; col < 3; ++col) {
            sig[col] = std::sqrt(std::max(0.0, evals[ord[col]]));
            for (int row = 0; row < 3; ++row) Vs[row][col] = V[row][ord[col]];
        }
        double detV = Vs[0][0] * (Vs[1][1] * Vs[2][2] - Vs[1][2] * Vs[2][1])
                    - Vs[0][1] * (Vs[1][0] * Vs[2][2] - Vs[1][2] * Vs[2][0])
                    + Vs[0][2] * (Vs[1][0] * Vs[2][1] - Vs[1][1] * Vs[2][0]);
        if (detV < 0.0) {
            for (int row = 0; row < 3; ++row) Vs[row][2] = -Vs[row][2];
        }
        if (sig[0] > 1e-6 && sig[1] > 1e-6) {
            double Us[3][3] = {};
            for (int col = 0; col < 2; ++col) {
                for (int row = 0; row < 3; ++row) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k) s += C[row][k] * Vs[k][col];
                    Us[row][col] = s / sig[col];
                }
            }
            Us[0][2] = Us[1][0] * Us[2][1] - Us[2][0] * Us[1][1];
            Us[1][2] = Us[2][0] * Us[0][1] - Us[0][0] * Us[2][1];
            Us[2][2] = Us[0][0] * Us[1][1] - Us[1][0] * Us[0][1];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k) s += Us[i][k] * Vs[j][k];
                    R[i][j] = s;
                }
            }
        }
    }

    for (int i = 0; i < L; ++i) {
        for (int a = 0; a < 3; ++a) {
            double x = px0_bb[i * 9 + a * 3 + 0] - com_x0[0];
            double y = px0_bb[i * 9 + a * 3 + 1] - com_x0[1];
            double z = px0_bb[i * 9 + a * 3 + 2] - com_x0[2];
            px0_aligned[i * 9 + a * 3 + 0] = static_cast<float>(R[0][0] * x + R[0][1] * y + R[0][2] * z + com_xt[0]);
            px0_aligned[i * 9 + a * 3 + 1] = static_cast<float>(R[1][0] * x + R[1][1] * y + R[1][2] * z + com_xt[1]);
            px0_aligned[i * 9 + a * 3 + 2] = static_cast<float>(R[2][0] * x + R[2][1] * y + R[2][2] * z + com_xt[2]);
        }
    }
}

} // namespace

// ============================================================================
// Public GPU t2d & Host Reverse Diffusion Functions
// ============================================================================

void compute_xyz_to_t2d_gpu(const float* d_xyz_bb, float* d_t2d_45, int L, cudaStream_t stream) {
    float* d_cb = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_cb, L * 3 * sizeof(float), stream));
    rf_get_cb_kernel<<<(L + 255) / 256, 256, 0, stream>>>(d_xyz_bb, d_cb, L, 3);
    xyz_to_t2d_45_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(d_xyz_bb, d_cb, d_t2d_45, L);
    CUDA_CHECK(cudaFreeAsync(d_cb, stream));
}

void compute_t2d_selfcond_gpu(const float* d_px0_bb,
                              const float* d_t2d_true,
                              const uint8_t* d_const_mask2d,
                              float* d_t2d_out,
                              int L, cudaStream_t stream) {
    compute_xyz_to_t2d_gpu(d_px0_bb, d_t2d_out, L, stream);
    apply_correct_selfcond_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        d_t2d_out, d_t2d_true, d_const_mask2d, L);
}

void reverse_diffusion_step_host(const float* xt_bb,
                                 const float* px0_bb,
                                 const uint8_t* diffusion_mask,
                                 int L, int t,
                                 const ReverseDiffuserParams& params,
                                 uint64_t rng_seed,
                                 float* xt_next_bb) {
    // 1. Euclidean beta & alphabar schedule matching diffusion.py:get_beta_schedule
    int T = params.T;
    double b0 = params.b_0 * (200.0 / T);
    double bT = params.b_T * (200.0 / T);
    std::vector<double> beta(T), alphabar(T);
    double prod = 1.0;
    for (int i = 0; i < T; ++i) {
        beta[i] = b0 + (bT - b0) * (T > 1 ? static_cast<double>(i) / (T - 1) : 0.0);
        prod *= (1.0 - beta[i]);
        alphabar[i] = prod;
    }

    int t_idx = t - 1; // 1-indexed t -> 0-indexed
    double ab_prev = (t_idx > 0) ? alphabar[t_idx - 1] : 1.0;
    double ab_cur = alphabar[t_idx];
    double bt = beta[t_idx];
    double sigma_ca = ((1.0 - ab_prev) / (1.0 - ab_cur)) * bt;
    double coeff_x0 = (std::sqrt(ab_prev + 1e-6) * bt) / (1.0 - ab_cur);
    double coeff_xt = (std::sqrt(1.0 - bt + 1e-6) * (1.0 - ab_prev)) / (1.0 - ab_cur);

    // 2. IGSO(3) linear schedule exact match with diffusion.py:386-409,655:
    //    sigma(t) = min_sigma + t * min_b + 0.5 * t^2 * (max_b - min_b)
    //    sigma'(t) = min_b + t * (max_b - min_b)
    //    g(t)^2 * dt = d/dt(sigma(t)^2) * dt = 2 * sigma(t) * sigma'(t) * dt
    double tf = static_cast<double>(t) / static_cast<double>(T);
    double dt = 1.0 / static_cast<double>(T);
    double dsigma_dt = params.min_b + tf * (params.max_b - params.min_b);
    double sigma_rot = params.min_sigma + tf * params.min_b + 0.5 * tf * tf * (params.max_b - params.min_b);
    double step_rot_var = 2.0 * sigma_rot * dsigma_dt * dt;

    std::vector<float> px0_aligned;
    align_px0_to_motif_com(xt_bb, px0_bb, diffusion_mask, L, px0_aligned);

    std::mt19937_64 rng(rng_seed);
    std::normal_distribution<double> norm01(0.0, 1.0);

    for (int i = 0; i < L; ++i) {
        const float* xt = xt_bb + i * 9;
        const float* x0 = px0_aligned.data() + i * 9;
        float* xo = xt_next_bb + i * 9;
        if (diffusion_mask && diffusion_mask[i]) {
            for (int k = 0; k < 9; ++k) xo[k] = xt[k];
            continue;
        }

        // Translation reverse step (scaled by crd_scale)
        double ca_next[3];
        for (int c = 0; c < 3; ++c) {
            double xt_c = xt[3 + c] * params.crd_scale;
            double x0_c = x0[3 + c] * params.crd_scale;
            double mu = coeff_x0 * x0_c + coeff_xt * xt_c;
            double samp = mu + std::sqrt(std::max(0.0, sigma_ca * params.noise_scale_ca)) * norm01(rng);
            ca_next[c] = samp / params.crd_scale;
        }

        // Rotation reverse step on SO(3): Geodesic Euler-Maruyama with IGSO(3) score
        Mat3 R_t = rigid_from_3_points_host(xt, xt + 3, xt + 6);
        Mat3 R_0 = rigid_from_3_points_host(x0, x0 + 3, x0 + 6);
        Mat3 R_rel = mat3_mul(mat3_transpose(R_0), R_t);
        double w_rel[3];
        so3_log(R_rel, w_rel);
        double omega = std::sqrt(w_rel[0] * w_rel[0] + w_rel[1] * w_rel[1] + w_rel[2] * w_rel[2]);
        double score_mag = igso3_score_scalar(omega, sigma_rot);
        double tangent_step[3];
        double noise_std = std::sqrt(step_rot_var) * params.noise_scale_frame;
        for (int c = 0; c < 3; ++c) {
            double axis_c = (omega > 1e-7) ? (w_rel[c] / omega) : 0.0;
            double drift = step_rot_var * score_mag * axis_c; // moves R_t toward R_0 (score_mag < 0)
            tangent_step[c] = drift + noise_std * norm01(rng);
        }
        Mat3 R_next = mat3_mul(R_t, so3_exp(tangent_step));
        Mat3 R_delta = mat3_mul(R_next, mat3_transpose(R_t));

        // Rotate local (N, CA, C) around CA_t and place at ca_next
        for (int a = 0; a < 3; ++a) {
            double lx = xt[a * 3 + 0] - xt[3];
            double ly = xt[a * 3 + 1] - xt[4];
            double lz = xt[a * 3 + 2] - xt[5];
            xo[a * 3 + 0] = static_cast<float>(R_delta.m[0][0] * lx + R_delta.m[0][1] * ly + R_delta.m[0][2] * lz + ca_next[0]);
            xo[a * 3 + 1] = static_cast<float>(R_delta.m[1][0] * lx + R_delta.m[1][1] * ly + R_delta.m[1][2] * lz + ca_next[1]);
            xo[a * 3 + 2] = static_cast<float>(R_delta.m[2][0] * lx + R_delta.m[2][1] * ly + R_delta.m[2][2] * lz + ca_next[2]);
        }
    }
}

// ============================================================================
// RFdiffAbEngine Implementation
// ============================================================================

RFdiffAbEngine::RFdiffAbEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

RFdiffAbEngine::~RFdiffAbEngine() {
    destroy_graph();
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void RFdiffAbEngine::destroy_graph() {
    trunk_graph_pool_.clear();
}

void RFdiffAbEngine::ensure_fused_caches() {
    if ((!trans_cache_.empty() && !axial_cache_.empty()) || w_.main_blocks.empty()) return;
    auto reg_ff = [&](const FFNWeights& ff, int C, int I) {
        trans_cache_.add_relu(ff.l1_w, ff.l1_b, ff.l2_w, ff.l2_b, C, I, stream_);
    };
    auto reg_ax = [&](const BiasedAxialAttnWeights& ax, int HD, int d_pair) {
        axial_cache_.add(ax.to_q_w, ax.to_k_w, ax.to_v_w, ax.to_g_w, HD, d_pair, stream_);
    };
    int hd_tmpl = cfg_.n_head_templ * cfg_.d_hidden_templ;
    int hd_pair = cfg_.n_head_pair * cfg_.d_hidden;
    for (int b = 0; b < 2; ++b) {
        reg_ax(w_.tmpl_blocks[b].row_attn, hd_tmpl, cfg_.d_templ);
        reg_ax(w_.tmpl_blocks[b].col_attn, hd_tmpl, cfg_.d_templ);
        reg_ff(w_.tmpl_blocks[b].ff, cfg_.d_templ, 2 * cfg_.d_templ);
    }
    for (const auto& eb : w_.extra_blocks) {
        reg_ax(eb.p2p.row_attn, hd_pair, cfg_.d_pair);
        reg_ax(eb.p2p.col_attn, hd_pair, cfg_.d_pair);
        reg_ff(eb.p2p.ff, cfg_.d_pair, 2 * cfg_.d_pair);
    }
    for (const auto& mb : w_.main_blocks) {
        reg_ax(mb.p2p.row_attn, hd_pair, cfg_.d_pair);
        reg_ax(mb.p2p.col_attn, hd_pair, cfg_.d_pair);
        reg_ff(mb.p2p.ff, cfg_.d_pair, 2 * cfg_.d_pair);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void RFdiffAbEngine::set_fast_mode(bool enabled) {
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

void RFdiffAbEngine::load_weights(const std::string& cudw_path, const RFdiffConfig& cfg, bool fast_mode) {
    destroy_graph();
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
    w_.tmpl_blocks.resize(2);
    for (int i = 0; i < 2; ++i) {
        w_.tmpl_blocks[i] = bind_p2p_rd(slab_, "templ_emb.templ_stack.block." + std::to_string(i) + ".");
    }
    w_.tmpl_stack_norm_w = slab_.f32("templ_emb.templ_stack.norm.weight");
    w_.tmpl_stack_norm_b = slab_.f32("templ_emb.templ_stack.norm.bias");
    w_.tmpl_attn_v_w = slab_.f32("templ_emb.attn.to_v.weight");
    w_.tmpl_attn_out_w = slab_.f32("templ_emb.attn.to_out.weight");
    w_.tmpl_attn_out_b = slab_.f32("templ_emb.attn.to_out.bias");
    w_.tmpl_emb_t1d_w = slab_.f32("templ_emb.emb_t1d.weight");
    w_.tmpl_emb_t1d_b = slab_.f32("templ_emb.emb_t1d.bias");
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
        w_.extra_blocks[i] = bind_iter_rd(slab_, "simulator.extra_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.main_blocks.resize(cfg_.n_main_block);
    for (int i = 0; i < cfg_.n_main_block; ++i) {
        w_.main_blocks[i] = bind_iter_rd(slab_, "simulator.main_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.str_refiner = bind_s2s_rd(slab_, "simulator.str_refiner.", cfg_.se3_topk);

    // heads
    w_.aa_proj_w = slab_.f32("aa_pred.proj.weight");
    w_.aa_proj_b = slab_.f32("aa_pred.proj.bias");
    w_.lddt_proj_w = slab_.f32("lddt_pred.proj.weight");
    w_.lddt_proj_b = slab_.f32("lddt_pred.proj.bias");
    if (fast_mode_) {
        ensure_fused_caches();
    }
}

void RFdiffAbEngine::ensure_workspace(int L) {
    if (ws_L_ == L) return;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    const void* old_base = scratch_.base();
    size_t scratch_bytes = std::max<size_t>(
        1024ULL * 1024 * 1024,
        static_cast<size_t>(LL) * 1600 * sizeof(float) + 512ULL * 1024 * 1024);
    scratch_.reserve(scratch_bytes);
    if (old_base != nullptr && scratch_.base() != old_base) {
        destroy_graph();
    }
    scratch_.reset();

    // Persistent fixed-address inputs & outputs (safe for CUDA Graph capture!)
    d_msa_lat_in_ = scratch_.alloc<float>(L * 48);
    d_msa_full_in_ = scratch_.alloc<float>(L * 25);
    d_seq_oh_ = scratch_.alloc<float>(L * 22);
    d_xyz_in_bb_ = scratch_.alloc<float>(L * 9);
    d_idx_ = scratch_.alloc<int32_t>(L);
    d_t1d_ = scratch_.alloc<float>(L * cfg_.d_t1d);
    d_t2d_ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_t2d);
    d_xyz_t_ca_ = scratch_.alloc<float>(L * 3);
    d_alpha_t_ = scratch_.alloc<float>(L * 30);
    d_msa_prev_ = scratch_.alloc<float>(L * C_msa);
    d_motif_mask_ = scratch_.alloc<uint8_t>(L);

    d_msa_ = scratch_.alloc<float>(L * C_msa);
    d_msa_full_ = scratch_.alloc<float>(L * C_msa_full);
    d_pair_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_top_ = scratch_.alloc<float>(L * C_state_top);
    d_state_full_ = scratch_.alloc<float>(L * C_state_full);
    d_R_ = scratch_.alloc<float>(L * 9);
    d_T_ = scratch_.alloc<float>(L * 3);
    d_xyz_centered_ = scratch_.alloc<float>(L * 9);
    d_xyz_cur_ = scratch_.alloc<float>(L * 9);
    d_alpha_ = scratch_.alloc<float>(L * 20);
    d_logits_aa_ = scratch_.alloc<float>(L * 21);
    d_plddt_ = scratch_.alloc<float>(L);

    ws_base_offset_ = scratch_.used();
    ws_L_ = L;
}

void RFdiffAbEngine::run_pair_str_to_pair(float* d_pair, const float* d_rbf,
                                          const RFdiffPairStr2PairWeights& w,
                                          int L, int C_pair, int n_head, int C_hidden,
                                          DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    const BF16Shadow* bf16 = opt_bf16();
    float* rbf_proj = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
    {
        ArenaScope s_r(scratch);
        float* rbf_h = scratch.alloc<float>(static_cast<size_t>(LL) * C_hidden);
        linear_opt_bf16(cublas_, stream_, d_rbf, w.emb_rbf_w, w.emb_rbf_b, rbf_h, LL, C_hidden, cfg_.d_rbf, scratch, bf16, true, false);
        linear_opt_bf16(cublas_, stream_, rbf_h, w.proj_rbf_w, w.proj_rbf_b, rbf_proj, LL, C_pair, C_hidden, scratch, bf16);
    }
    // RFdiffusion BiasedAxialAttention: key / sqrt(L), out[i, k] = sum_j attn[i,j] * val[k,j]
    {
        ArenaScope s1(scratch);
        run_biased_axial_attn_add_f32(cublas_, stream_, d_pair, rbf_proj, w.row_attn,
                                      L, C_pair, C_pair, n_head, C_hidden, true, scratch,
                                      /*sqrt_l_norm=*/true, /*transpose_out_ni=*/true, bf16, opt_axial_cache());
    }
    {
        ArenaScope s2(scratch);
        run_biased_axial_attn_add_f32(cublas_, stream_, d_pair, rbf_proj, w.col_attn,
                                      L, C_pair, C_pair, n_head, C_hidden, false, scratch,
                                      /*sqrt_l_norm=*/true, /*transpose_out_ni=*/true, bf16, opt_axial_cache());
    }
    run_ffn_add_arena(cublas_, stream_, d_pair, w.ff, LL, C_pair, 2 * C_pair, scratch, bf16, opt_trans_cache());
}

void RFdiffAbEngine::run_str2str(const float* d_msa, const float* d_pair,
                                 float* d_R, float* d_T, const float* d_xyz,
                                 float* d_state_inout, float* d_alpha_out,
                                 const int32_t* d_idx, const uint8_t* d_motif_mask,
                                 const RFdiffStr2StrWeights& w, const SE3Config& se3_cfg,
                                 int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc,
                                 DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int n_node = se3_cfg.l0_in;
    int n_edge = se3_cfg.edge_dim;

    // 1. Node: norm_node(embed_x(cat(norm_msa(msa), norm_state(state))))
    float* node_ln = scratch.alloc<float>(L * n_node);
    {
        ArenaScope sn_s(scratch);
        float* msa_n = scratch.alloc<float>(L * C_msa);
        float* st_n = scratch.alloc<float>(L * C_state);
        float* cat_n = scratch.alloc<float>(L * (C_msa + C_state));
        float* node_raw = scratch.alloc<float>(L * n_node);
        launch_layernorm_f32(d_msa, w.norm_msa_w, w.norm_msa_b, msa_n, L, C_msa, kRfLnEps, stream_);
        launch_layernorm_f32(d_state_inout, w.norm_state_w, w.norm_state_b, st_n, L, C_state, kRfLnEps, stream_);
        concat_last_dim_kernel<<<(L * (C_msa + C_state) + 255) / 256, 256, 0, stream_>>>(
            msa_n, st_n, cat_n, L, C_msa, C_state);
        linear_f32(cublas_, stream_, cat_n, w.embed_x_w, w.embed_x_b, node_raw, L, n_node, C_msa + C_state);
        launch_layernorm_f32(node_raw, w.norm_node_w, w.norm_node_b, node_ln, L, n_node, kRfLnEps, stream_);
    }

    // 2. Edge: norm_edge2(embed_e2(cat(norm_edge1(embed_e1(norm_pair(pair))), rbf36(CA), seqsep)))
    const BF16Shadow* bf16 = opt_bf16();
    float* edge_ln = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);
    {
        ArenaScope se_s(scratch);
        float* e1 = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);
        float* e1_n = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);
        float* rbf_seq = scratch.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 1));
        float* cat_e = scratch.alloc<float>(static_cast<size_t>(LL) * (n_edge + cfg_.d_rbf + 1));
        float* e2 = scratch.alloc<float>(static_cast<size_t>(LL) * n_edge);

        if (bf16) {
            __nv_bfloat16* pair_n = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(LL) * C_pair);
            launch_layernorm_to_bf16(d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair, kRfLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, pair_n, bf16->map(w.embed_e1_w), w.embed_e1_b, e1, LL, n_edge, C_pair);
        } else {
            float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
            launch_layernorm_f32(d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair, kRfLnEps, stream_);
            linear_f32(cublas_, stream_, pair_n, w.embed_e1_w, w.embed_e1_b, e1, LL, n_edge, C_pair);
        }
        launch_layernorm_f32(e1, w.norm_edge1_w, w.norm_edge1_b, e1_n, LL, n_edge, kRfLnEps, stream_);
        pairwise_rbf_seqsep_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            d_xyz, d_idx, rbf_seq, L, 3, 1, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);
        concat_last_dim_kernel<<<(LL * (n_edge + cfg_.d_rbf + 1) + 255) / 256, 256, 0, stream_>>>(
            e1_n, rbf_seq, cat_e, LL, n_edge, cfg_.d_rbf + 1);
        linear_opt_bf16(cublas_, stream_, cat_e, w.embed_e2_w, w.embed_e2_b, e2, LL, n_edge, n_edge + cfg_.d_rbf + 1, scratch, bf16);
        launch_layernorm_f32(e2, w.norm_edge2_w, w.norm_edge2_b, edge_ln, LL, n_edge, kRfLnEps, stream_);
    }

    // 3. Build zero-DGL graph (full off-diagonal if top_k <= 0 or top_k >= L-1; graph-capture-safe!)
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
        rfdiff_count_adj_rows_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_adj, d_rcnt, L);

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
        rfdiff_fill_topk_edges_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(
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

    // 4. SE(3)-Transformer forward (l1_in = 3: [N-CA, 0, C-CA])
    float* d_l1 = scratch.alloc<float>(L * 9);
    float* d_shift1 = scratch.alloc<float>(L * se3_cfg.l1_out * 3);
    extract_rfdiff_l1_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz, d_l1, L);

    SE3Graph graph{L, E, d_src, d_dst, d_rel_pos, d_dst_off, d_dst_eid};
    {
        ArenaScope se3_s(scratch);
        // RFdiffusion Str2Str overwrites state directly with shift['0'] (no residual!)
        se3_transformer_forward_f32(cublas_, stream_, se3_cfg, w.se3, graph,
                                    node_ln, d_l1, d_edge_feats, d_state_inout, d_shift1, scratch, bf16);
    }

    // 5. Update rigid frames: delTi = offset[:,0]/10, R = offset[:,1]/100
    update_rigid_from_se3_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(
        d_shift1, cfg_.freeze_track_motif ? d_motif_mask : nullptr, d_R, d_T, L, 0.1f, 0.01f);

    if (compute_sc && d_alpha_out) {
        ArenaScope sc_s(scratch);
        run_sc_pred_f32(cublas_, stream_, d_msa, d_state_inout, w.sc_pred, d_alpha_out, L, C_msa, C_state, 128, scratch, /*inplace_relu=*/true);
    }
}

void RFdiffAbEngine::run_iter_block(float* d_msa, float* d_pair,
                                    float* d_R, float* d_T, const float* d_xyz_in,
                                    float* d_state, const int32_t* d_idx, const uint8_t* d_motif_mask,
                                    const RFdiffIterBlockWeights& w,
                                    int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col,
                                    DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int LL = L * L;
    int C_pair = cfg_.d_pair;
    int C_state = cfg_.se3_full.l0_out;

    // 1. Current xyz & rbf36(CA)
    float* d_xyz = scratch.alloc<float>(L * 9);
    float* d_rbf = scratch.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
    apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R, d_T, d_xyz_in, d_xyz, L);
    pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
        d_xyz, nullptr, nullptr, nullptr, d_rbf, L, 3, 1, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);

    // 2. msa2msa: pair = proj_pair(cat(norm_pair(pair), rbf36))
    const BF16Shadow* bf16 = opt_bf16();
    {
        ArenaScope m2m_s(scratch);
        float* pair_proj = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
        {
            ArenaScope p_s(scratch);
            float* pair_n = scratch.alloc<float>(static_cast<size_t>(LL) * C_pair);
            float* cat_p = scratch.alloc<float>(static_cast<size_t>(LL) * (C_pair + cfg_.d_rbf));
            launch_layernorm_f32(d_pair, w.m2m_norm_pair_w, w.m2m_norm_pair_b, pair_n, LL, C_pair, kRfLnEps, stream_);
            concat_last_dim_kernel<<<(LL * (C_pair + cfg_.d_rbf) + 255) / 256, 256, 0, stream_>>>(
                pair_n, d_rbf, cat_p, LL, C_pair, cfg_.d_rbf);
            linear_opt_bf16(cublas_, stream_, cat_p, w.m2m_proj_pair_w, w.m2m_proj_pair_b,
                            pair_proj, LL, C_pair, C_pair + cfg_.d_rbf, scratch, bf16);
        }

        float* st_n = scratch.alloc<float>(L * C_state);
        float* st_proj = scratch.alloc<float>(L * C_msa);
        launch_layernorm_f32(d_state, w.m2m_norm_state_w, w.m2m_norm_state_b, st_n, L, C_state, kRfLnEps, stream_);
        linear_f32(cublas_, stream_, st_n, w.m2m_proj_state_w, w.m2m_proj_state_b, st_proj, L, C_msa, C_state);
        add_inplace_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa, st_proj, L * C_msa);

        {
            ArenaScope ra_s(scratch);
            run_msa_row_attn_n1_add_f32(cublas_, stream_, d_msa, pair_proj, w.m2m_row_attn,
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
        ArenaScope m2p_s(scratch);
        run_msa2pair_n1_add_f32(cublas_, stream_, d_msa, d_pair, w.m2p,
                                L, C_msa, C_pair, cfg_.d_hidden / 2, scratch, bf16);
    }

    // 4. pair2pair
    run_pair_str_to_pair(d_pair, d_rbf, w.p2p, L, C_pair, cfg_.n_head_pair, cfg_.d_hidden, scratch);

    // 5. str2str (full graph: top_k = 0 -> zero host sync!)
    run_str2str(d_msa, d_pair, d_R, d_T, d_xyz, d_state, nullptr, d_idx, d_motif_mask,
                w.s2s, cfg_.se3_full, L, C_msa, C_pair, C_state, 0, false, scratch);
}

void RFdiffAbEngine::run_trunk_on_device(int L, const RFdiffDebugDump* debug) {
    ArenaScope trunk_scope(scratch_);
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    // 1. latent_emb + full_emb (Sergey's one-hot matmul: seq_oh [L, 22] @ W [22, D])
    {
        ArenaScope emb_s(scratch_);
        float* tmp_q = scratch_.alloc<float>(L * C_msa);
        float* left = scratch_.alloc<float>(L * C_pair);
        float* right = scratch_.alloc<float>(L * C_pair);
        float* tmp_qf = scratch_.alloc<float>(L * C_msa_full);

        linear_f32(cublas_, stream_, d_msa_lat_in_, w_.lat_emb_w, w_.lat_emb_b, d_msa_, L, C_msa, 48);
        gemm_nn_f32(cublas_, L, C_msa, 22, d_seq_oh_, 22, w_.lat_emb_q_w, C_msa, tmp_q, C_msa);
        add_inplace_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa_, tmp_q, L * C_msa);

        gemm_nn_f32(cublas_, L, C_pair, 22, d_seq_oh_, 22, w_.lat_emb_left_w, C_pair, left, C_pair);
        gemm_nn_f32(cublas_, L, C_pair, 22, d_seq_oh_, 22, w_.lat_emb_right_w, C_pair, right, C_pair);
        rfdiff_init_pair_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(
            left, right, d_idx_, w_.lat_pos_emb_w, d_pair_, L, C_pair);

        gemm_nn_f32(cublas_, L, C_state_top, 22, d_seq_oh_, 22, w_.lat_emb_state_w, C_state_top, d_state_top_, C_state_top);

        linear_f32(cublas_, stream_, d_msa_full_in_, w_.full_emb_w, w_.full_emb_b, d_msa_full_, L, C_msa_full, 25);
        gemm_nn_f32(cublas_, L, C_msa_full, 22, d_seq_oh_, 22, w_.full_emb_q_w, C_msa_full, tmp_qf, C_msa_full);
        add_inplace_kernel<<<(L * C_msa_full + 255) / 256, 256, 0, stream_>>>(d_msa_full_, tmp_qf, L * C_msa_full);
    }

    // 2. Recycling (pair_prev = 0, state_prev = 0; msa_prev = zeros on t=T or prev msa_out on t<T)
    {
        ArenaScope rec_s(scratch_);
        float* msa_r = scratch_.alloc<float>(L * C_msa);
        float* zeros_st = scratch_.alloc<float>(L * C_state_top);
        float* st_r = scratch_.alloc<float>(L * C_state_top);
        float* zeros_p = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        float* pair_r = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        float* cb = scratch_.alloc<float>(L * 3);
        float* dist_cb = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        float* cat_d = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 2 * C_state_top));
        float* dist_p = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);

        CUDA_CHECK(cudaMemsetAsync(zeros_st, 0, L * C_state_top * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(zeros_p, 0, static_cast<size_t>(LL) * C_pair * sizeof(float), stream_));

        launch_layernorm_f32(zeros_st, w_.rec_norm_state_w, w_.rec_norm_state_b, st_r, L, C_state_top, kRfLnEps, stream_);
        launch_layernorm_f32(d_msa_prev_, w_.rec_norm_msa_w, w_.rec_norm_msa_b, msa_r, L, C_msa, kRfLnEps, stream_);
        launch_layernorm_f32(zeros_p, w_.rec_norm_pair_w, w_.rec_norm_pair_b, pair_r, LL, C_pair, kRfLnEps, stream_);

        rf_get_cb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz_in_bb_, cb, L, 3);
        pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            cb, nullptr, nullptr, nullptr, dist_cb, L, 1, 0, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);
        rfdiff_concat_recycle_kernel<<<(LL * (cfg_.d_rbf + 2 * C_state_top) + 255) / 256, 256, 0, stream_>>>(
            dist_cb, st_r, cat_d, L, cfg_.d_rbf, C_state_top);
        linear_f32(cublas_, stream_, cat_d, w_.rec_proj_dist_w, w_.rec_proj_dist_b,
                   dist_p, LL, C_pair, cfg_.d_rbf + 2 * C_state_top);
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(pair_r, dist_p, LL * C_pair);

        add_inplace_kernel<<<(L * C_msa + 255) / 256, 256, 0, stream_>>>(d_msa_, msa_r, L * C_msa);
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(d_pair_, pair_r, LL * C_pair);
        add_inplace_kernel<<<(L * C_state_top + 255) / 256, 256, 0, stream_>>>(d_state_top_, st_r, L * C_state_top);
    }

    // 3. Templ_emb (T=1)
    {
        ArenaScope tmpl_s(scratch_);
        int d_t_in = cfg_.d_t2d + 2 * cfg_.d_t1d; // 91
        float* templ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        float* rbf_t = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        {
            ArenaScope s_in(scratch_);
            float* templ_in = scratch_.alloc<float>(static_cast<size_t>(LL) * d_t_in);
            rfdiff_concat_templ_2d_kernel<<<(LL * d_t_in + 255) / 256, 256, 0, stream_>>>(
                d_t2d_, d_t1d_, templ_in, L, cfg_.d_t2d, cfg_.d_t1d);
            linear_f32(cublas_, stream_, templ_in, w_.tmpl_emb_w, w_.tmpl_emb_b, templ, LL, cfg_.d_templ, d_t_in);
        }
        pairwise_rbf_kernel<<<(LL + 255) / 256, 256, 0, stream_>>>(
            d_xyz_t_ca_, nullptr, nullptr, nullptr, rbf_t, L, 1, 0, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);

        for (int b = 0; b < 2; ++b) {
            run_pair_str_to_pair(templ, rbf_t, w_.tmpl_blocks[b],
                                 L, cfg_.d_templ, cfg_.n_head_templ, cfg_.d_hidden_templ, scratch_);
        }
        float* templ_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        launch_layernorm_f32(templ, w_.tmpl_stack_norm_w, w_.tmpl_stack_norm_b, templ_ln, LL, cfg_.d_templ, kRfLnEps, stream_);

        int hd_t = cfg_.n_head_templ * cfg_.d_hidden_templ; // 128
        float* tv = scratch_.alloc<float>(static_cast<size_t>(LL) * hd_t);
        float* t_pair_add = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        linear_f32(cublas_, stream_, templ_ln, w_.tmpl_attn_v_w, nullptr, tv, LL, hd_t, cfg_.d_templ);
        linear_f32(cublas_, stream_, tv, w_.tmpl_attn_out_w, w_.tmpl_attn_out_b, t_pair_add, LL, C_pair, hd_t);
        add_inplace_kernel<<<(LL * C_pair + 255) / 256, 256, 0, stream_>>>(d_pair_, t_pair_add, LL * C_pair);

        // 1D torsion embedding: proj_t1d(relu(emb_t1d(cat(t1d, alpha_t)))) -> T=1 attn_tor
        float* t1d_a = scratch_.alloc<float>(L * (cfg_.d_t1d + 30));
        float* t1d_h = scratch_.alloc<float>(L * cfg_.d_templ);
        float* t1d_tor = scratch_.alloc<float>(L * cfg_.d_templ);
        float* tor_v = scratch_.alloc<float>(L * hd_t);
        float* t_st_add = scratch_.alloc<float>(L * C_state_top);
        concat_last_dim_kernel<<<(L * (cfg_.d_t1d + 30) + 255) / 256, 256, 0, stream_>>>(
            d_t1d_, d_alpha_t_, t1d_a, L, cfg_.d_t1d, 30);
        linear_f32(cublas_, stream_, t1d_a, w_.tmpl_emb_t1d_w, w_.tmpl_emb_t1d_b,
                   t1d_h, L, cfg_.d_templ, cfg_.d_t1d + 30, true, false);
        linear_f32(cublas_, stream_, t1d_h, w_.tmpl_proj_t1d_w, w_.tmpl_proj_t1d_b,
                   t1d_tor, L, cfg_.d_templ, cfg_.d_templ);
        linear_f32(cublas_, stream_, t1d_tor, w_.tmpl_attn_tor_v_w, nullptr, tor_v, L, hd_t, cfg_.d_templ);
        linear_f32(cublas_, stream_, tor_v, w_.tmpl_attn_tor_out_w, w_.tmpl_attn_tor_out_b,
                   t_st_add, L, C_state_top, hd_t);
        add_inplace_kernel<<<(L * C_state_top + 255) / 256, 256, 0, stream_>>>(d_state_top_, t_st_add, L * C_state_top);
    }

    if (debug && debug->dump_stages) {
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_templ_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_templ_state.f32", d_state_top_, L * C_state_top, stream_);
    }

    // 4. Simulator: 4 extra_blocks + 32 main_blocks (100% static full-graph topology!)
    rfdiff_init_rigid_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_xyz_in_bb_, d_R_, d_T_, d_xyz_centered_, L);
    linear_f32(cublas_, stream_, d_state_top_, w_.sim_proj_state_w, w_.sim_proj_state_b,
               d_state_full_, L, C_state_full, C_state_top);

    for (int b = 0; b < cfg_.n_extra_block; ++b) {
        run_iter_block(d_msa_full_, d_pair_, d_R_, d_T_, d_xyz_centered_, d_state_full_, d_idx_, d_motif_mask_,
                       w_.extra_blocks[b], L, C_msa_full, cfg_.n_head_msa, 8, true, scratch_);
        if (debug && debug->dump_stages && b == 0) {
            dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_extra0_msa.f32", d_msa_full_, L * C_msa_full, stream_);
            dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_extra0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
            dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_extra0_state.f32", d_state_full_, L * C_state_full, stream_);
        }
    }

    for (int b = 0; b < cfg_.n_main_block; ++b) {
        run_iter_block(d_msa_, d_pair_, d_R_, d_T_, d_xyz_centered_, d_state_full_, d_idx_, d_motif_mask_,
                       w_.main_blocks[b], L, C_msa, cfg_.n_head_msa, cfg_.d_hidden, false, scratch_);
        if (debug && debug->dump_stages && b == 0) {
            dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_main0_msa.f32", d_msa_, L * C_msa, stream_);
            dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_main0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
        }
    }

    linear_f32(cublas_, stream_, d_state_full_, w_.sim_proj_state2_w, w_.sim_proj_state2_b,
               d_state_top_, L, C_state_top, C_state_full);
}

RFdiffStepOutput RFdiffAbEngine::forward_step(const RFdiffStepInputs& in,
                                              bool use_cuda_graph,
                                              const RFdiffDebugDump* debug) {
    int L = in.L;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;

    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);

    // Upload step inputs into fixed-address workspace
    CUDA_CHECK(cudaMemcpyAsync(d_msa_lat_in_, in.msa_latent, L * 48 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_msa_full_in_, in.msa_full, L * 25 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_oh_, in.seq_onehot, L * 22 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_xyz_in_bb_, in.xyz_in_bb, L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_idx_, in.idx, L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t1d_, in.t1d, L * cfg_.d_t1d * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_t2d_, in.t2d, static_cast<size_t>(LL) * cfg_.d_t2d * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_xyz_t_ca_, in.xyz_t_ca, L * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_alpha_t_, in.alpha_t, L * 30 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (in.msa_prev) {
        CUDA_CHECK(cudaMemcpyAsync(d_msa_prev_, in.msa_prev, L * C_msa * sizeof(float), cudaMemcpyHostToDevice, stream_));
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_msa_prev_, 0, L * C_msa * sizeof(float), stream_));
    }
    if (in.motif_mask) {
        CUDA_CHECK(cudaMemcpyAsync(d_motif_mask_, in.motif_mask, L * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_motif_mask_, 0, L * sizeof(uint8_t), stream_));
    }

    // Run fixed-topology trunk (optionally via cached whole-step CUDA Graph!)
    if (use_cuda_graph && !(debug && debug->dump_stages)) {
        GraphKey gkey{
            static_cast<uint64_t>(L),
            static_cast<uint64_t>(fast_mode_ ? 1 : 0),
            static_cast<uint64_t>(ws_base_offset_),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratch_.base())),
            scratch_.mapping_epoch(),
            0ULL};
        cudaGraphExec_t exec = trunk_graph_pool_.get(gkey);
        if (!exec) {
            // Warm up once eagerly so cuBLAS initializes all internal plans before capture
            run_trunk_on_device(L, nullptr);
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            cudaGraph_t g = nullptr;
            StreamCaptureGuard cap(stream_);
            run_trunk_on_device(L, nullptr);
            cap.end(&g);
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            trunk_graph_pool_.put(gkey, g, exec);
        }
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
    } else {
        run_trunk_on_device(L, debug);
    }

    // 5. str_refiner (4 iterations, top_k=64)
    for (int r = 0; r < cfg_.n_ref_block; ++r) {
        apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
        bool last_ref = (r == cfg_.n_ref_block - 1);
        run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_, last_ref ? d_alpha_ : nullptr,
                    d_idx_, d_motif_mask_, w_.str_refiner, cfg_.se3_topk, L, C_msa, C_pair, C_state_top, 64, last_ref, scratch_);
    }

    // Final backbone coords + heads
    apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
    linear_f32(cublas_, stream_, d_msa_, w_.aa_proj_w, w_.aa_proj_b, d_logits_aa_, L, 21, C_msa);
    {
        ArenaScope ld_s(scratch_);
        float* d_lddt_logits = scratch_.alloc<float>(L * 50);
        linear_f32(cublas_, stream_, d_state_top_, w_.lddt_proj_w, w_.lddt_proj_b, d_lddt_logits, L, 50, C_state_top);
        rfdiff_plddt_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_lddt_logits, d_plddt_, L);
    }

    if (debug) {
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_msa_out.f32", d_msa_, L * C_msa, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_pair_out.f32", d_pair_, static_cast<size_t>(LL) * C_pair, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_state_out.f32", d_state_top_, L * C_state_top, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_alpha.f32", d_alpha_, L * 20, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_px0_bb.f32", d_xyz_cur_, L * 9, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_logits_aa.f32", d_logits_aa_, L * 21, stream_);
        dump_dev_f32_rd(debug->out_dir + "/cu_" + debug->prefix + "_plddt.f32", d_plddt_, L, stream_);
    }

    RFdiffStepOutput out;
    out.px0_bb.resize(L * 9);
    out.msa_out.resize(L * C_msa);
    out.pair_out.resize(static_cast<size_t>(LL) * C_pair);
    out.state_out.resize(L * C_state_top);
    out.alpha.resize(L * 20);
    out.logits_aa.resize(L * 21);
    out.plddt.resize(L);

    CUDA_CHECK(cudaMemcpyAsync(out.px0_bb.data(), d_xyz_cur_, L * 9 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.msa_out.data(), d_msa_, L * C_msa * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.pair_out.data(), d_pair_, static_cast<size_t>(LL) * C_pair * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.state_out.data(), d_state_top_, L * C_state_top * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.alpha.data(), d_alpha_, L * 20 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.logits_aa.data(), d_logits_aa_, L * 21 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(out.plddt.data(), d_plddt_, L * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    double psum = 0.0;
    for (int i = 0; i < L; ++i) psum += out.plddt[i];
    out.mean_plddt = static_cast<float>(psum / L);
    return out;
}

void RFdiffAbEngine::sample_trajectory(const float* xyz_true_bb,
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
                                       float& out_mean_plddt) {
    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);
    int LL = L * L;
    int T = diff_params.T;

    // Precompute true t2d + constant selfcond mask on GPU
    float *d_xyz_true = nullptr, *d_t2d_true = nullptr;
    uint8_t* d_const_mask2d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xyz_true, L * 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t2d_true, static_cast<size_t>(LL) * 45 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_const_mask2d, LL * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpyAsync(d_xyz_true, xyz_true_bb, L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    compute_xyz_to_t2d_gpu(d_xyz_true, d_t2d_true, L, stream_);

    std::vector<uint8_t> h_const_mask2d(LL, 0);
    for (int i = 0; i < L; ++i) {
        bool ti = target_mask[i] != 0;
        bool di = (!ti) && (loop_mask[i] == 0);
        for (int j = 0; j < L; ++j) {
            bool tj = target_mask[j] != 0;
            bool dj = (!tj) && (loop_mask[j] == 0);
            bool ic = interchain_mask[static_cast<size_t>(i) * L + j] != 0;
            h_const_mask2d[static_cast<size_t>(i) * L + j] = ((ti && tj) || (di && dj && !ic)) ? 1 : 0;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_const_mask2d, h_const_mask2d.data(), LL * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));

    // Initial masked t2d (for step t=T)
    std::vector<float> h_t2d_init(static_cast<size_t>(LL) * 45);
    CUDA_CHECK(cudaMemcpyAsync(h_t2d_init.data(), d_t2d_true, static_cast<size_t>(LL) * 45 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            if (!h_const_mask2d[static_cast<size_t>(i) * L + j]) {
                float* p = h_t2d_init.data() + (static_cast<size_t>(i) * L + j) * 45;
                for (int c = 0; c < 45; ++c) p[c] = 0.0f;
            }
        }
    }

    // Build constant sequence/MSA features
    std::vector<float> msa_lat(L * 48, 0.0f);
    std::vector<float> msa_full(L * 25, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int c = 0; c < 22; ++c) {
            float v = seq_init_onehot[i * 22 + c];
            msa_lat[i * 48 + c] = v;
            msa_lat[i * 48 + 22 + c] = v;
            msa_full[i * 25 + c] = v;
        }
    }

    std::vector<float> x_t(xyz_init_bb, xyz_init_bb + L * 9);
    std::vector<float> x_t_next(L * 9);
    std::vector<float> t1d(L * 23, 0.0f);
    std::vector<float> alpha_t_cur(alpha_t_init, alpha_t_init + L * 30);
    std::vector<float> xyz_t_ca(L * 3, 0.0f);
    std::vector<float> prev_msa(L * cfg_.d_msa, 0.0f);
    std::vector<float> t2d_cur = h_t2d_init;

    // Upload static inputs once
    CUDA_CHECK(cudaMemcpyAsync(d_msa_lat_in_, msa_lat.data(), L * 48 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_msa_full_in_, msa_full.data(), L * 25 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_oh_, seq_init_onehot, L * 22 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_idx_, idx, L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_alpha_t_, alpha_t_cur.data(), L * 30 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_motif_mask_, diffusion_mask, L * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));

    out_final_bb.resize(L * 9);
    out_mean_plddt = 0.0f;

    for (int t = T; t >= 1; --t) {
        float timestep = 1.0f - static_cast<float>(t) / static_cast<float>(T);
        for (int i = 0; i < L; ++i) {
            float* r = t1d.data() + i * 23;
            for (int c = 0; c < 20; ++c) r[c] = seq_init_onehot[i * 22 + c];
            r[20] = loop_mask[i] ? 1.0f : 0.0f;
            r[21] = target_mask[i] ? 1.0f : timestep;
            r[22] = hotspots[i];
            if (t == T) {
                xyz_t_ca[i * 3 + 0] = x_t[i * 9 + 3];
                xyz_t_ca[i * 3 + 1] = x_t[i * 9 + 4];
                xyz_t_ca[i * 3 + 2] = x_t[i * 9 + 5];
            }
        }
        if (t < T) {
            // Recompute omega/phi backbone torsions from current x_t (matches ab_util.py:569-575 per step)
            compute_rfdiff_alpha_t_from_seq(x_t.data(), seq_init_onehot, L, alpha_t_cur);
            CUDA_CHECK(cudaMemcpyAsync(d_alpha_t_, alpha_t_cur.data(), L * 30 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }

        // Upload per-step inputs (keep selfcond t2d, xyz_t_ca, msa_prev resident on GPU for t < T!)
        CUDA_CHECK(cudaMemcpyAsync(d_xyz_in_bb_, x_t.data(), L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_t1d_, t1d.data(), L * 23 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (t == T) {
            CUDA_CHECK(cudaMemcpyAsync(d_t2d_, t2d_cur.data(), static_cast<size_t>(LL) * 45 * sizeof(float), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_xyz_t_ca_, xyz_t_ca.data(), L * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemsetAsync(d_msa_prev_, 0, L * cfg_.d_msa * sizeof(float), stream_));
        }

        // Run fixed-topology trunk (CUDA Graph pooled across variable L!)
        if (use_cuda_graph) {
            GraphKey gkey{
                static_cast<uint64_t>(L),
                static_cast<uint64_t>(fast_mode_ ? 1 : 0),
                static_cast<uint64_t>(ws_base_offset_),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratch_.base())),
                scratch_.mapping_epoch(),
                0ULL};
            cudaGraphExec_t exec = trunk_graph_pool_.get(gkey);
            if (!exec) {
                run_trunk_on_device(L, nullptr);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cudaGraph_t g = nullptr;
                StreamCaptureGuard cap(stream_);
                run_trunk_on_device(L, nullptr);
                cap.end(&g);
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                trunk_graph_pool_.put(gkey, g, exec);
            }
            CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        } else {
            run_trunk_on_device(L, nullptr);
        }

        // str_refiner (4 iterations)
        for (int r = 0; r < cfg_.n_ref_block; ++r) {
            apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
            run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_, nullptr,
                        d_idx_, d_motif_mask_, w_.str_refiner, cfg_.se3_topk, L, cfg_.d_msa, cfg_.d_pair, cfg_.se3_topk.l0_out, 64, false, scratch_);
        }
        apply_rigid_bb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);

        // Resident GPU self-conditioning update for next step t-1 (zero host roundtrip!)
        if (t > 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_msa_prev_, d_msa_, L * cfg_.d_msa * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            compute_t2d_selfcond_gpu(d_xyz_cur_, d_t2d_true, d_const_mask2d, d_t2d_, L, stream_);
            // Copy CA of d_xyz_cur_ into d_xyz_t_ca_
            CUDA_CHECK(cudaMemcpyAsync(out_final_bb.data(), d_xyz_cur_, L * 9 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int i = 0; i < L; ++i) {
                xyz_t_ca[i * 3 + 0] = out_final_bb[i * 9 + 3];
                xyz_t_ca[i * 3 + 1] = out_final_bb[i * 9 + 4];
                xyz_t_ca[i * 3 + 2] = out_final_bb[i * 9 + 5];
            }
            CUDA_CHECK(cudaMemcpyAsync(d_xyz_t_ca_, xyz_t_ca.data(), L * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));

            reverse_diffusion_step_host(x_t.data(), out_final_bb.data(), diffusion_mask, L, t, diff_params,
                                        seed ^ (static_cast<uint64_t>(t) * 0x9e3779b97f4a7c15ULL), x_t_next.data());
            x_t.swap(x_t_next);
        } else {
            ArenaScope ld_s(scratch_);
            float* d_lddt_logits = scratch_.alloc<float>(L * 50);
            linear_f32(cublas_, stream_, d_state_top_, w_.lddt_proj_w, w_.lddt_proj_b, d_lddt_logits, L, 50, cfg_.se3_topk.l0_out);
            rfdiff_plddt_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_lddt_logits, d_plddt_, L);
            std::vector<float> h_plddt(L);
            CUDA_CHECK(cudaMemcpyAsync(out_final_bb.data(), d_xyz_cur_, L * 9 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_plddt.data(), d_plddt_, L * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            double ps = 0.0;
            for (int i = 0; i < L; ++i) ps += h_plddt[i];
            out_mean_plddt = static_cast<float>(ps / L);
        }
    }

    CUDA_CHECK(cudaFree(d_xyz_true));
    CUDA_CHECK(cudaFree(d_t2d_true));
    CUDA_CHECK(cudaFree(d_const_mask2d));
}

} // namespace rfantibody
} // namespace cudesign
