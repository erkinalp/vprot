#include "rfdiff_metal.hpp"
#include "ab_pose.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace vprot {
namespace rfantibody {

using namespace vprot::metal;

namespace {

constexpr float kRfDiffDMin = 0.0f;
constexpr float kRfDiffDMax = 20.0f;
constexpr float kRfDiffDSigma = 20.0f / 36.0f;

RFdiffPairStr2PairWeights bind_p2p_rd(const MetalWeightSlab& s, const std::string& p) {
    RFdiffPairStr2PairWeights w{};
    w.emb_rbf_w = bind_mat(s, p + "emb_rbf.weight");
    w.emb_rbf_b = s.f32(p + "emb_rbf.bias");
    w.proj_rbf_w = bind_mat(s, p + "proj_rbf.weight");
    w.proj_rbf_b = s.f32(p + "proj_rbf.bias");
    w.row_attn = bind_biased_axial_metal(s, p + "row_attn.");
    w.col_attn = bind_biased_axial_metal(s, p + "col_attn.");
    w.ff = bind_ffn_metal(s, p + "ff.");
    return w;
}

RFdiffStr2StrWeights bind_s2s_rd(const MetalWeightSlab& s, const std::string& p, const SE3Config& cfg) {
    RFdiffStr2StrWeights w{};
    w.norm_msa_w = s.f32(p + "norm_msa.weight");
    w.norm_msa_b = s.f32(p + "norm_msa.bias");
    w.norm_pair_w = s.f32(p + "norm_pair.weight");
    w.norm_pair_b = s.f32(p + "norm_pair.bias");
    w.norm_state_w = s.f32(p + "norm_state.weight");
    w.norm_state_b = s.f32(p + "norm_state.bias");
    w.embed_x_w = bind_mat(s, p + "embed_x.weight");
    w.embed_x_b = s.f32(p + "embed_x.bias");
    w.embed_e1_w = bind_mat(s, p + "embed_e1.weight");
    w.embed_e1_b = s.f32(p + "embed_e1.bias");
    w.embed_e2_w = bind_mat(s, p + "embed_e2.weight");
    w.embed_e2_b = s.f32(p + "embed_e2.bias");
    w.norm_node_w = s.f32(p + "norm_node.weight");
    w.norm_node_b = s.f32(p + "norm_node.bias");
    w.norm_edge1_w = s.f32(p + "norm_edge1.weight");
    w.norm_edge1_b = s.f32(p + "norm_edge1.bias");
    w.norm_edge2_w = s.f32(p + "norm_edge2.weight");
    w.norm_edge2_b = s.f32(p + "norm_edge2.bias");
    w.se3 = bind_se3_weights_metal(s, p + "se3.se3.", cfg);
    w.sc_pred = bind_sc_pred_metal(s, p + "sc_predictor.");
    return w;
}

RFdiffIterBlockWeights bind_iter_rd(const MetalWeightSlab& s, const std::string& p, const SE3Config& cfg) {
    RFdiffIterBlockWeights w{};
    std::string m2m = p + "msa2msa.";
    w.m2m_norm_pair_w = s.f32(m2m + "norm_pair.weight");
    w.m2m_norm_pair_b = s.f32(m2m + "norm_pair.bias");
    w.m2m_proj_pair_w = bind_mat(s, m2m + "proj_pair.weight");
    w.m2m_proj_pair_b = s.f32(m2m + "proj_pair.bias");
    w.m2m_norm_state_w = s.f32(m2m + "norm_state.weight");
    w.m2m_norm_state_b = s.f32(m2m + "norm_state.bias");
    w.m2m_proj_state_w = bind_mat(s, m2m + "proj_state.weight");
    w.m2m_proj_state_b = s.f32(m2m + "proj_state.bias");
    w.m2m_row_attn = bind_msa_row_attn_metal(s, m2m + "row_attn.");
    w.m2m_col_attn = bind_msa_col_attn_metal(s, m2m + "col_attn.");
    w.m2m_ff = bind_ffn_metal(s, m2m + "ff.");
    w.m2p = bind_msa2pair_metal(s, p + "msa2pair.");
    w.p2p = bind_p2p_rd(s, p + "pair2pair.");
    w.s2s = bind_s2s_rd(s, p + "str2str.", cfg);
    return w;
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
        R.m[i][0] = e1[i]; R.m[i][1] = e2[i]; R.m[i][2] = e3[i];
    }
    return R;
}

void so3_log(const Mat3& R, double w[3]) {
    double tr = R.m[0][0] + R.m[1][1] + R.m[2][2];
    double cs = std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)));
    double theta = std::acos(cs);
    if (theta < 1e-6) {
        w[0] = 0.5 * (R.m[2][1] - R.m[1][2]);
        w[1] = 0.5 * (R.m[0][2] - R.m[2][0]);
        w[2] = 0.5 * (R.m[1][0] - R.m[0][1]);
    } else if (theta > 3.14159265358979323846 - 1e-4) {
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
        w[0] = theta * ax[0]; w[1] = theta * ax[1]; w[2] = theta * ax[2];
    } else {
        double k = theta / (2.0 * std::sin(theta));
        w[0] = k * (R.m[2][1] - R.m[1][2]);
        w[1] = k * (R.m[0][2] - R.m[2][0]);
        w[2] = k * (R.m[1][0] - R.m[0][1]);
    }
}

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
        double sa = std::sin(a), ca = std::cos(a);
        double term = (2.0 * l + 1.0) * e;
        den += term * sa / half_sin;
        num += term * ((l + 0.5) * ca * half_sin - 0.5 * sa * half_cos) / (half_sin * half_sin);
    }
    if (std::abs(den) < 1e-15) return -omega / (sigma * sigma + 1e-8);
    return num / den;
}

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
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 3; ++k) s += Us[i][k] * Vs[j][k];
                    R[i][j] = s;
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

}  // namespace

void compute_xyz_to_t2d_metal(MetalContext& ctx,
                              const MetalSlice& d_xyz_bb,
                              const MetalSlice& d_t2d_45,
                              int L,
                              MetalArena& scratch) {
    MetalArenaScope sc(scratch);
    MetalSlice d_cb = scratch.alloc<float>(static_cast<size_t>(L) * 3);
    rf_get_cb(ctx, d_xyz_bb, d_cb, L, 3);
    uint32_t lu = static_cast<uint32_t>(L);
    ctx.dispatch_1d("rfdiff_xyz_to_t2d_45_kernel", static_cast<size_t>(L) * L, 256,
                    {{d_xyz_bb, 0}, {d_cb, 1}, {d_t2d_45, 2}}, &lu, sizeof(lu), 3);
}

void compute_t2d_selfcond_metal(MetalContext& ctx,
                                const MetalSlice& d_px0_bb,
                                const MetalSlice& d_t2d_true,
                                const MetalSlice& d_const_mask2d,
                                const MetalSlice& d_t2d_out,
                                int L,
                                MetalArena& scratch) {
    compute_xyz_to_t2d_metal(ctx, d_px0_bb, d_t2d_out, L, scratch);
    uint32_t lu = static_cast<uint32_t>(L);
    ctx.dispatch_1d("rfdiff_apply_correct_selfcond_kernel", static_cast<size_t>(L) * L, 256,
                    {{d_t2d_out, 0}, {d_t2d_true, 1}, {d_const_mask2d, 2}}, &lu, sizeof(lu), 3);
}

void reverse_diffusion_step_host(const float* xt_bb,
                                 const float* px0_bb,
                                 const uint8_t* diffusion_mask,
                                 int L, int t,
                                 const ReverseDiffuserParams& params,
                                 uint64_t rng_seed,
                                 float* xt_next_bb) {
    int T = params.T;
    double b0 = params.b_0 * (200.0 / T);
    double bT = params.b_T * (200.0 / T);
    std::vector<double> beta(T), alphabar(T);
    double prod = 1.0;
    for (int i = 0; i < T; ++i) {
        beta[i] = std::min(0.999, b0 + (bT - b0) * (T > 1 ? static_cast<double>(i) / (T - 1) : 0.0));
        prod *= (1.0 - beta[i]);
        alphabar[i] = prod;
    }

    int t_idx = t - 1;
    double ab_prev = (t_idx > 0) ? alphabar[t_idx - 1] : 1.0;
    double ab_cur = alphabar[t_idx];
    double bt = beta[t_idx];
    double sigma_ca = ((1.0 - ab_prev) / (1.0 - ab_cur)) * bt;
    double coeff_x0 = (std::sqrt(ab_prev + 1e-6) * bt) / (1.0 - ab_cur);
    double coeff_xt = (std::sqrt(1.0 - bt + 1e-6) * (1.0 - ab_prev)) / (1.0 - ab_cur);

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

        double ca_next[3];
        for (int c = 0; c < 3; ++c) {
            double xt_c = xt[3 + c] * params.crd_scale;
            double x0_c = x0[3 + c] * params.crd_scale;
            double mu = coeff_x0 * x0_c + coeff_xt * xt_c;
            double samp = mu + std::sqrt(std::max(0.0, sigma_ca * params.noise_scale_ca)) * norm01(rng);
            ca_next[c] = samp / params.crd_scale;
        }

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
            double drift = step_rot_var * score_mag * axis_c;
            tangent_step[c] = drift + noise_std * norm01(rng);
        }
        Mat3 R_next = mat3_mul(R_t, so3_exp(tangent_step));
        Mat3 R_delta = mat3_mul(R_next, mat3_transpose(R_t));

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
    register_rf_metal_shaders(ctx_, true);
    shaders_exact_ = true;
}

RFdiffAbEngine::~RFdiffAbEngine() = default;

void RFdiffAbEngine::set_fast_mode(bool enabled) {
    if (enabled && !slab_.has_f16()) slab_.build_f16_shadow();
    fast_mode_ = enabled;
}

void RFdiffAbEngine::flush_batch() {
    if (ctx_.in_batch()) {
        ctx_.commit_and_wait();
        ctx_.begin_batch();
    }
}

void RFdiffAbEngine::dump_slice_f32(const std::string& path, const MetalSlice& s, size_t count) {
    flush_batch();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(s.ptr<float>()), static_cast<std::streamsize>(count * sizeof(float)));
}

void RFdiffAbEngine::load_weights(const std::string& cudw_path, const RFdiffConfig& cfg, bool fast_mode) {
    ws_L_ = 0;
    cfg_ = cfg;
    fast_mode_ = fast_mode;
    bool want_exact = !fast_mode;
    if (shaders_exact_ != want_exact) {
        register_rf_metal_shaders(ctx_, want_exact);
        shaders_exact_ = want_exact;
    }

    slab_.load(cudw_path);
    if (fast_mode) slab_.build_f16_shadow();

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
    w_.tmpl_blocks.resize(2);
    for (int i = 0; i < 2; ++i) {
        w_.tmpl_blocks[i] = bind_p2p_rd(slab_, "templ_emb.templ_stack.block." + std::to_string(i) + ".");
    }
    w_.tmpl_stack_norm_w = slab_.f32("templ_emb.templ_stack.norm.weight");
    w_.tmpl_stack_norm_b = slab_.f32("templ_emb.templ_stack.norm.bias");
    w_.tmpl_attn_v_w = bind_mat(slab_, "templ_emb.attn.to_v.weight");
    w_.tmpl_attn_out_w = bind_mat(slab_, "templ_emb.attn.to_out.weight");
    w_.tmpl_attn_out_b = slab_.f32("templ_emb.attn.to_out.bias");
    w_.tmpl_emb_t1d_w = bind_mat(slab_, "templ_emb.emb_t1d.weight");
    w_.tmpl_emb_t1d_b = slab_.f32("templ_emb.emb_t1d.bias");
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
        w_.extra_blocks[i] = bind_iter_rd(slab_, "simulator.extra_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.main_blocks.resize(cfg_.n_main_block);
    for (int i = 0; i < cfg_.n_main_block; ++i) {
        w_.main_blocks[i] = bind_iter_rd(slab_, "simulator.main_block." + std::to_string(i) + ".", cfg_.se3_full);
    }
    w_.str_refiner = bind_s2s_rd(slab_, "simulator.str_refiner.", cfg_.se3_topk);

    w_.aa_proj_w = bind_mat(slab_, "aa_pred.proj.weight");
    w_.aa_proj_b = slab_.f32("aa_pred.proj.bias");
    w_.lddt_proj_w = bind_mat(slab_, "lddt_pred.proj.weight");
    w_.lddt_proj_b = slab_.f32("lddt_pred.proj.bias");
}

void RFdiffAbEngine::ensure_workspace(int L) {
    if (ws_L_ == L) return;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;

    size_t scratch_bytes = std::max<size_t>(
        512ULL * 1024 * 1024,
        static_cast<size_t>(LL) * 1800 * sizeof(float) + 512ULL * 1024 * 1024);
    scratch_.reserve(scratch_bytes);
    scratch_.reset();

    d_msa_lat_in_ = scratch_.alloc<float>(static_cast<size_t>(L) * 48);
    d_msa_full_in_ = scratch_.alloc<float>(static_cast<size_t>(L) * 25);
    d_seq_oh_ = scratch_.alloc<float>(static_cast<size_t>(L) * 22);
    d_xyz_in_bb_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_idx_ = scratch_.alloc<int32_t>(L);
    d_t1d_ = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.d_t1d);
    d_t2d_ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_t2d);
    d_xyz_t_ca_ = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
    d_alpha_t_ = scratch_.alloc<float>(static_cast<size_t>(L) * 30);
    d_msa_prev_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
    d_motif_mask_ = scratch_.alloc<uint8_t>(L);

    d_msa_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
    d_msa_full_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa_full);
    d_pair_ = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    d_state_top_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
    d_state_full_ = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_full);
    d_R_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_T_ = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
    d_xyz_centered_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_xyz_cur_ = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    d_alpha_ = scratch_.alloc<float>(static_cast<size_t>(L) * 20);
    d_logits_aa_ = scratch_.alloc<float>(static_cast<size_t>(L) * 21);
    d_plddt_ = scratch_.alloc<float>(L);

    ws_base_offset_ = scratch_.used();
    ws_L_ = L;
}

void RFdiffAbEngine::run_pair_str_to_pair(const MetalSlice& d_pair,
                                          const MetalSlice& d_rbf,
                                          const RFdiffPairStr2PairWeights& w,
                                          int L, int C_pair, int n_head, int C_hidden) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    PrecisionMode pm = precision();
    MetalSlice rbf_proj = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
    {
        MetalArenaScope s_r(scratch_);
        MetalSlice rbf_h = scratch_.alloc<float>(static_cast<size_t>(LL) * C_hidden);
        rf_linear(ctx_, d_rbf, w.emb_rbf_w, &w.emb_rbf_b, rbf_h, LL, C_hidden, cfg_.d_rbf, pm, scratch_, 1);
        rf_linear(ctx_, rbf_h, w.proj_rbf_w, &w.proj_rbf_b, rbf_proj, LL, C_pair, C_hidden, pm, scratch_);
    }
    run_biased_axial_attn_add_metal(ctx_, d_pair, rbf_proj, w.row_attn,
                                    L, C_pair, C_pair, n_head, C_hidden, true,
                                    /*sqrt_l_norm=*/true, /*transpose_out_ni=*/true, pm, scratch_);
    run_biased_axial_attn_add_metal(ctx_, d_pair, rbf_proj, w.col_attn,
                                    L, C_pair, C_pair, n_head, C_hidden, false,
                                    /*sqrt_l_norm=*/true, /*transpose_out_ni=*/true, pm, scratch_);
    run_ffn_add_metal(ctx_, d_pair, w.ff, LL, C_pair, 2 * C_pair, pm, scratch_);
}

void RFdiffAbEngine::run_str2str(const MetalSlice& d_msa,
                                 const MetalSlice& d_pair,
                                 const MetalSlice& d_R,
                                 const MetalSlice& d_T,
                                 const MetalSlice& d_xyz,
                                 const MetalSlice& d_state_inout,
                                 const MetalSlice* d_alpha_out,
                                 const MetalSlice& d_idx,
                                 const MetalSlice& d_motif_mask,
                                 const RFdiffStr2StrWeights& w, const SE3Config& se3_cfg,
                                 int L, int C_msa, int C_pair, int C_state, int top_k, bool compute_sc) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    int n_node = se3_cfg.l0_in;
    int n_edge = se3_cfg.edge_dim;
    PrecisionMode pm = precision();

    // 1. Node
    MetalSlice node_ln = scratch_.alloc<float>(static_cast<size_t>(L) * n_node);
    {
        MetalArenaScope sn_s(scratch_);
        MetalSlice msa_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
        MetalSlice st_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
        MetalSlice cat_n = scratch_.alloc<float>(static_cast<size_t>(L) * (C_msa + C_state));
        MetalSlice node_raw = scratch_.alloc<float>(static_cast<size_t>(L) * n_node);
        rf_layernorm(ctx_, d_msa, w.norm_msa_w, w.norm_msa_b, msa_n, L, C_msa);
        rf_layernorm(ctx_, d_state_inout, w.norm_state_w, w.norm_state_b, st_n, L, C_state);
        rf_concat_last_dim(ctx_, msa_n, st_n, cat_n, L, C_msa, C_state);
        rf_linear(ctx_, cat_n, w.embed_x_w, &w.embed_x_b, node_raw, L, n_node, C_msa + C_state, pm, scratch_);
        rf_layernorm(ctx_, node_raw, w.norm_node_w, w.norm_node_b, node_ln, L, n_node);
    }

    // 2. Edge
    MetalSlice edge_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);
    {
        MetalArenaScope se_s(scratch_);
        MetalSlice pair_n = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice e1 = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);
        MetalSlice e1_n = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);
        MetalSlice rbf_seq = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 1));
        MetalSlice cat_e = scratch_.alloc<float>(static_cast<size_t>(LL) * (n_edge + cfg_.d_rbf + 1));
        MetalSlice e2 = scratch_.alloc<float>(static_cast<size_t>(LL) * n_edge);

        rf_layernorm(ctx_, d_pair, w.norm_pair_w, w.norm_pair_b, pair_n, LL, C_pair);
        rf_linear(ctx_, pair_n, w.embed_e1_w, &w.embed_e1_b, e1, LL, n_edge, C_pair, pm, scratch_);
        rf_layernorm(ctx_, e1, w.norm_edge1_w, w.norm_edge1_b, e1_n, LL, n_edge);
        rf_pairwise_rbf_seqsep(ctx_, d_xyz, d_idx, rbf_seq, L, 3, 1, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);
        rf_concat_last_dim(ctx_, e1_n, rbf_seq, cat_e, LL, n_edge, cfg_.d_rbf + 1);
        rf_linear(ctx_, cat_e, w.embed_e2_w, &w.embed_e2_b, e2, LL, n_edge, n_edge + cfg_.d_rbf + 1, pm, scratch_);
        rf_layernorm(ctx_, e2, w.norm_edge2_w, w.norm_edge2_b, edge_ln, LL, n_edge);
    }

    // 3. Graph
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
        flush_batch();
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
    MetalSlice d_l1 = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_shift1 = scratch_.alloc<float>(static_cast<size_t>(L) * se3_cfg.l1_out * 3);
    uint32_t lu = static_cast<uint32_t>(L);
    ctx_.dispatch_1d("rfdiff_extract_l1_kernel", L, 256, {{d_xyz, 0}, {d_l1, 1}}, &lu, sizeof(lu), 2);

    SE3Graph graph{L, E, d_src, d_dst, d_rel_pos, d_dst_off, d_dst_eid};
    se3_transformer_forward_metal(ctx_, se3_cfg, w.se3, graph, node_ln, d_l1, d_edge_feats,
                                  d_state_inout, d_shift1, pm, scratch_);

    // 5. Update rigid frames: delTi = offset[:,0]/10, R = offset[:,1]/100
    rf_update_rigid_from_se3(ctx_, d_shift1, cfg_.freeze_track_motif ? &d_motif_mask : nullptr,
                             d_R, d_T, L, 0.1f, 0.01f);

    if (compute_sc && d_alpha_out) {
        run_sc_pred_metal(ctx_, d_msa, d_state_inout, w.sc_pred, *d_alpha_out, L, C_msa, C_state, 128,
                          pm, scratch_, /*inplace_relu=*/true);
    }
}

void RFdiffAbEngine::run_iter_block(const MetalSlice& d_msa,
                                    const MetalSlice& d_pair,
                                    const MetalSlice& d_R,
                                    const MetalSlice& d_T,
                                    const MetalSlice& d_xyz_in,
                                    const MetalSlice& d_state,
                                    const MetalSlice& d_idx,
                                    const MetalSlice& d_motif_mask,
                                    const RFdiffIterBlockWeights& w,
                                    int L, int C_msa, int n_head_msa, int C_hidden_msa, bool use_global_col) {
    MetalArenaScope scope(scratch_);
    int LL = L * L;
    int C_pair = cfg_.d_pair;
    int C_state = cfg_.se3_full.l0_out;
    PrecisionMode pm = precision();

    MetalSlice d_xyz = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_rbf = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
    rf_apply_rigid_bb(ctx_, d_R, d_T, d_xyz_in, d_xyz, L);
    rf_pairwise_rbf(ctx_, d_xyz, nullptr, nullptr, nullptr, d_rbf,
                    L, 3, 1, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);

    {
        MetalArenaScope m2m_s(scratch_);
        MetalSlice pair_proj = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        {
            MetalArenaScope p_s(scratch_);
            MetalSlice pair_n = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
            MetalSlice cat_p = scratch_.alloc<float>(static_cast<size_t>(LL) * (C_pair + cfg_.d_rbf));
            rf_layernorm(ctx_, d_pair, w.m2m_norm_pair_w, w.m2m_norm_pair_b, pair_n, LL, C_pair);
            rf_concat_last_dim(ctx_, pair_n, d_rbf, cat_p, LL, C_pair, cfg_.d_rbf);
            rf_linear(ctx_, cat_p, w.m2m_proj_pair_w, &w.m2m_proj_pair_b, pair_proj,
                      LL, C_pair, C_pair + cfg_.d_rbf, pm, scratch_);
        }

        MetalSlice st_n = scratch_.alloc<float>(static_cast<size_t>(L) * C_state);
        rf_layernorm(ctx_, d_state, w.m2m_norm_state_w, w.m2m_norm_state_b, st_n, L, C_state);
        rf_linear(ctx_, st_n, w.m2m_proj_state_w, &w.m2m_proj_state_b, d_msa, L, C_msa, C_state, pm, scratch_, 0, 1.0f);

        run_msa_row_attn_n1_add_metal(ctx_, d_msa, pair_proj, w.m2m_row_attn,
                                      L, C_msa, C_pair, n_head_msa, C_hidden_msa, pm, scratch_);
        run_msa_col_attn_n1_add_metal(ctx_, d_msa, w.m2m_col_attn,
                                      L, C_msa, n_head_msa, C_hidden_msa, use_global_col, pm, scratch_);
        run_ffn_add_metal(ctx_, d_msa, w.m2m_ff, L, C_msa, 4 * C_msa, pm, scratch_);
    }

    run_msa2pair_n1_add_metal(ctx_, d_msa, d_pair, w.m2p, L, C_msa, C_pair, cfg_.d_hidden / 2, pm, scratch_);
    run_pair_str_to_pair(d_pair, d_rbf, w.p2p, L, C_pair, cfg_.n_head_pair, cfg_.d_hidden);
    run_str2str(d_msa, d_pair, d_R, d_T, d_xyz, d_state, nullptr, d_idx, d_motif_mask,
                w.s2s, cfg_.se3_full, L, C_msa, C_pair, C_state, 0, false);
}

void RFdiffAbEngine::run_trunk_on_device(int L, const RFdiffDebugDump* debug) {
    MetalArenaScope trunk_scope(scratch_);
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_msa_full = cfg_.d_msa_full;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    int C_state_full = cfg_.se3_full.l0_out;
    PrecisionMode pm = precision();

    // 1. latent_emb + full_emb (one-hot matmul: seq_oh [L, 22] @ W [22, D])
    {
        MetalArenaScope emb_s(scratch_);
        MetalSlice tmp_q = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
        MetalSlice left = scratch_.alloc<float>(static_cast<size_t>(L) * C_pair);
        MetalSlice right = scratch_.alloc<float>(static_cast<size_t>(L) * C_pair);
        MetalSlice tmp_qf = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa_full);

        rf_linear(ctx_, d_msa_lat_in_, w_.lat_emb_w, &w_.lat_emb_b, d_msa_, L, C_msa, 48, pm, scratch_);
        ctx_.gemm_batched(1, false, false, L, C_msa, 22, d_seq_oh_, 0, w_.lat_emb_q_w, 0, tmp_q, 0, 1.0f, 0.0f, false);
        rf_add_inplace(ctx_, d_msa_, tmp_q, static_cast<size_t>(L) * C_msa);

        ctx_.gemm_batched(1, false, false, L, C_pair, 22, d_seq_oh_, 0, w_.lat_emb_left_w, 0, left, 0, 1.0f, 0.0f, false);
        ctx_.gemm_batched(1, false, false, L, C_pair, 22, d_seq_oh_, 0, w_.lat_emb_right_w, 0, right, 0, 1.0f, 0.0f, false);
        struct { uint32_t L, C; } pp{static_cast<uint32_t>(L), static_cast<uint32_t>(C_pair)};
        ctx_.dispatch_1d("rfdiff_init_pair_kernel", static_cast<size_t>(LL) * C_pair, 256,
                         {{left, 0}, {right, 1}, {d_idx_, 2}, {w_.lat_pos_emb_w, 3}, {d_pair_, 4}},
                         &pp, sizeof(pp), 5);

        ctx_.gemm_batched(1, false, false, L, C_state_top, 22, d_seq_oh_, 0, w_.lat_emb_state_w, 0, d_state_top_, 0, 1.0f, 0.0f, false);

        rf_linear(ctx_, d_msa_full_in_, w_.full_emb_w, &w_.full_emb_b, d_msa_full_, L, C_msa_full, 25, pm, scratch_);
        ctx_.gemm_batched(1, false, false, L, C_msa_full, 22, d_seq_oh_, 0, w_.full_emb_q_w, 0, tmp_qf, 0, 1.0f, 0.0f, false);
        rf_add_inplace(ctx_, d_msa_full_, tmp_qf, static_cast<size_t>(L) * C_msa_full);
    }

    // 2. Recycling
    {
        MetalArenaScope rec_s(scratch_);
        MetalSlice msa_r = scratch_.alloc<float>(static_cast<size_t>(L) * C_msa);
        MetalSlice zeros_st = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
        MetalSlice st_r = scratch_.alloc<float>(static_cast<size_t>(L) * C_state_top);
        MetalSlice zeros_p = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice pair_r = scratch_.alloc<float>(static_cast<size_t>(LL) * C_pair);
        MetalSlice cb = scratch_.alloc<float>(static_cast<size_t>(L) * 3);
        MetalSlice dist_cb = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        MetalSlice cat_d = scratch_.alloc<float>(static_cast<size_t>(LL) * (cfg_.d_rbf + 2 * C_state_top));

        ctx_.fill_zero(zeros_st, static_cast<size_t>(L) * C_state_top * sizeof(float));
        ctx_.fill_zero(zeros_p, static_cast<size_t>(LL) * C_pair * sizeof(float));

        rf_layernorm(ctx_, zeros_st, w_.rec_norm_state_w, w_.rec_norm_state_b, st_r, L, C_state_top);
        rf_layernorm(ctx_, d_msa_prev_, w_.rec_norm_msa_w, w_.rec_norm_msa_b, msa_r, L, C_msa);
        rf_layernorm(ctx_, zeros_p, w_.rec_norm_pair_w, w_.rec_norm_pair_b, pair_r, LL, C_pair);

        rf_get_cb(ctx_, d_xyz_in_bb_, cb, L, 3);
        rf_pairwise_rbf(ctx_, cb, nullptr, nullptr, nullptr, dist_cb,
                        L, 1, 0, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);
        rf_concat_pair_1d_1d(ctx_, dist_cb, st_r, cat_d, L, cfg_.d_rbf, C_state_top);
        rf_linear(ctx_, cat_d, w_.rec_proj_dist_w, &w_.rec_proj_dist_b, pair_r,
                  LL, C_pair, cfg_.d_rbf + 2 * C_state_top, pm, scratch_, 0, 1.0f);

        rf_add_inplace(ctx_, d_msa_, msa_r, static_cast<size_t>(L) * C_msa);
        rf_add_inplace(ctx_, d_pair_, pair_r, static_cast<size_t>(LL) * C_pair);
        rf_add_inplace(ctx_, d_state_top_, st_r, static_cast<size_t>(L) * C_state_top);
    }

    // 3. Templ_emb (T=1)
    {
        MetalArenaScope tmpl_s(scratch_);
        int d_t_in = cfg_.d_t2d + 2 * cfg_.d_t1d;
        MetalSlice templ = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        MetalSlice rbf_t = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_rbf);
        {
            MetalArenaScope s_in(scratch_);
            MetalSlice templ_in = scratch_.alloc<float>(static_cast<size_t>(LL) * d_t_in);
            rf_concat_pair_1d_1d(ctx_, d_t2d_, d_t1d_, templ_in, L, cfg_.d_t2d, cfg_.d_t1d);
            rf_linear(ctx_, templ_in, w_.tmpl_emb_w, &w_.tmpl_emb_b, templ, LL, cfg_.d_templ, d_t_in, pm, scratch_);
        }
        rf_pairwise_rbf(ctx_, d_xyz_t_ca_, nullptr, nullptr, nullptr, rbf_t,
                        L, 1, 0, cfg_.d_rbf, kRfDiffDMin, kRfDiffDMax, kRfDiffDSigma);

        for (int b = 0; b < 2; ++b) {
            run_pair_str_to_pair(templ, rbf_t, w_.tmpl_blocks[b],
                                 L, cfg_.d_templ, cfg_.n_head_templ, cfg_.d_hidden_templ);
        }
        MetalSlice templ_ln = scratch_.alloc<float>(static_cast<size_t>(LL) * cfg_.d_templ);
        rf_layernorm(ctx_, templ, w_.tmpl_stack_norm_w, w_.tmpl_stack_norm_b, templ_ln, LL, cfg_.d_templ);

        int hd_t = cfg_.n_head_templ * cfg_.d_hidden_templ;
        MetalSlice tv = scratch_.alloc<float>(static_cast<size_t>(LL) * hd_t);
        rf_linear(ctx_, templ_ln, w_.tmpl_attn_v_w, nullptr, tv, LL, hd_t, cfg_.d_templ, pm, scratch_);
        rf_linear(ctx_, tv, w_.tmpl_attn_out_w, &w_.tmpl_attn_out_b, d_pair_, LL, C_pair, hd_t, pm, scratch_, 0, 1.0f);

        MetalSlice t1d_a = scratch_.alloc<float>(static_cast<size_t>(L) * (cfg_.d_t1d + 30));
        MetalSlice t1d_h = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.d_templ);
        MetalSlice t1d_tor = scratch_.alloc<float>(static_cast<size_t>(L) * cfg_.d_templ);
        MetalSlice tor_v = scratch_.alloc<float>(static_cast<size_t>(L) * hd_t);
        rf_concat_last_dim(ctx_, d_t1d_, d_alpha_t_, t1d_a, L, cfg_.d_t1d, 30);
        rf_linear(ctx_, t1d_a, w_.tmpl_emb_t1d_w, &w_.tmpl_emb_t1d_b, t1d_h, L, cfg_.d_templ, cfg_.d_t1d + 30, pm, scratch_, 1);
        rf_linear(ctx_, t1d_h, w_.tmpl_proj_t1d_w, &w_.tmpl_proj_t1d_b, t1d_tor, L, cfg_.d_templ, cfg_.d_templ, pm, scratch_);
        rf_linear(ctx_, t1d_tor, w_.tmpl_attn_tor_v_w, nullptr, tor_v, L, hd_t, cfg_.d_templ, pm, scratch_);
        rf_linear(ctx_, tor_v, w_.tmpl_attn_tor_out_w, &w_.tmpl_attn_tor_out_b,
                  d_state_top_, L, C_state_top, hd_t, pm, scratch_, 0, 1.0f);
    }

    if (debug && debug->dump_stages) {
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_templ_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_templ_state.f32", d_state_top_, static_cast<size_t>(L) * C_state_top);
    }

    // 4. Simulator: 4 extra + 32 main blocks
    rf_init_rigid_from_bb(ctx_, d_xyz_in_bb_, d_R_, d_T_, d_xyz_centered_, L);
    rf_linear(ctx_, d_state_top_, w_.sim_proj_state_w, &w_.sim_proj_state_b,
              d_state_full_, L, C_state_full, C_state_top, pm, scratch_);

    for (int b = 0; b < cfg_.n_extra_block; ++b) {
        run_iter_block(d_msa_full_, d_pair_, d_R_, d_T_, d_xyz_centered_, d_state_full_, d_idx_, d_motif_mask_,
                       w_.extra_blocks[b], L, C_msa_full, cfg_.n_head_msa, 8, true);
        if (debug && debug->dump_stages && b == 0) {
            dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_extra0_msa.f32", d_msa_full_, static_cast<size_t>(L) * C_msa_full);
            dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_extra0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
            dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_extra0_state.f32", d_state_full_, static_cast<size_t>(L) * C_state_full);
        }
    }
    flush_batch();

    for (int b = 0; b < cfg_.n_main_block; ++b) {
        run_iter_block(d_msa_, d_pair_, d_R_, d_T_, d_xyz_centered_, d_state_full_, d_idx_, d_motif_mask_,
                       w_.main_blocks[b], L, C_msa, cfg_.n_head_msa, cfg_.d_hidden, false);
        if (debug && debug->dump_stages && b == 0) {
            dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_main0_msa.f32", d_msa_, static_cast<size_t>(L) * C_msa);
            dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_main0_pair.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
        }
        if ((b + 1) % 8 == 0) flush_batch();
    }

    rf_linear(ctx_, d_state_full_, w_.sim_proj_state2_w, &w_.sim_proj_state2_b,
              d_state_top_, L, C_state_top, C_state_full, pm, scratch_);
}

RFdiffStepOutput RFdiffAbEngine::forward_step(const RFdiffStepInputs& in,
                                              bool /*use_cuda_graph*/,
                                              const RFdiffDebugDump* debug) {
    int L = in.L;
    int LL = L * L;
    int C_msa = cfg_.d_msa;
    int C_pair = cfg_.d_pair;
    int C_state_top = cfg_.se3_topk.l0_out;
    PrecisionMode pm = precision();

    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);

    std::memcpy(d_msa_lat_in_.ptr<float>(), in.msa_latent, static_cast<size_t>(L) * 48 * sizeof(float));
    std::memcpy(d_msa_full_in_.ptr<float>(), in.msa_full, static_cast<size_t>(L) * 25 * sizeof(float));
    std::memcpy(d_seq_oh_.ptr<float>(), in.seq_onehot, static_cast<size_t>(L) * 22 * sizeof(float));
    std::memcpy(d_xyz_in_bb_.ptr<float>(), in.xyz_in_bb, static_cast<size_t>(L) * 9 * sizeof(float));
    std::memcpy(d_idx_.ptr<int32_t>(), in.idx, static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_t1d_.ptr<float>(), in.t1d, static_cast<size_t>(L) * cfg_.d_t1d * sizeof(float));
    std::memcpy(d_t2d_.ptr<float>(), in.t2d, static_cast<size_t>(LL) * cfg_.d_t2d * sizeof(float));
    std::memcpy(d_xyz_t_ca_.ptr<float>(), in.xyz_t_ca, static_cast<size_t>(L) * 3 * sizeof(float));
    std::memcpy(d_alpha_t_.ptr<float>(), in.alpha_t, static_cast<size_t>(L) * 30 * sizeof(float));
    if (in.msa_prev) std::memcpy(d_msa_prev_.ptr<float>(), in.msa_prev, static_cast<size_t>(L) * C_msa * sizeof(float));
    else std::memset(d_msa_prev_.ptr<float>(), 0, static_cast<size_t>(L) * C_msa * sizeof(float));
    if (in.motif_mask) std::memcpy(d_motif_mask_.ptr<uint8_t>(), in.motif_mask, L * sizeof(uint8_t));
    else std::memset(d_motif_mask_.ptr<uint8_t>(), 0, L * sizeof(uint8_t));

    ctx_.begin_batch();
    run_trunk_on_device(L, debug);

    for (int r = 0; r < cfg_.n_ref_block; ++r) {
        rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
        bool last_ref = (r == cfg_.n_ref_block - 1);
        run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_,
                    last_ref ? &d_alpha_ : nullptr,
                    d_idx_, d_motif_mask_, w_.str_refiner, cfg_.se3_topk,
                    L, C_msa, C_pair, C_state_top, 64, last_ref);
    }

    rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
    rf_linear(ctx_, d_msa_, w_.aa_proj_w, &w_.aa_proj_b, d_logits_aa_, L, 21, C_msa, pm, scratch_);
    {
        MetalArenaScope ld_s(scratch_);
        MetalSlice d_lddt_logits = scratch_.alloc<float>(static_cast<size_t>(L) * 50);
        rf_linear(ctx_, d_state_top_, w_.lddt_proj_w, &w_.lddt_proj_b, d_lddt_logits, L, 50, C_state_top, pm, scratch_);
        uint32_t lu = static_cast<uint32_t>(L);
        ctx_.dispatch_1d("rfdiff_plddt_kernel", L, 256, {{d_lddt_logits, 0}, {d_plddt_, 1}}, &lu, sizeof(lu), 2);
    }
    ctx_.commit_and_wait();

    if (debug) {
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_msa_out.f32", d_msa_, static_cast<size_t>(L) * C_msa);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_pair_out.f32", d_pair_, static_cast<size_t>(LL) * C_pair);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_state_out.f32", d_state_top_, static_cast<size_t>(L) * C_state_top);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_alpha.f32", d_alpha_, static_cast<size_t>(L) * 20);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_px0_bb.f32", d_xyz_cur_, static_cast<size_t>(L) * 9);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_logits_aa.f32", d_logits_aa_, static_cast<size_t>(L) * 21);
        dump_slice_f32(debug->out_dir + "/cu_" + debug->prefix + "_plddt.f32", d_plddt_, L);
    }

    RFdiffStepOutput out;
    out.px0_bb.assign(d_xyz_cur_.ptr<float>(), d_xyz_cur_.ptr<float>() + L * 9);
    out.msa_out.assign(d_msa_.ptr<float>(), d_msa_.ptr<float>() + L * C_msa);
    out.pair_out.assign(d_pair_.ptr<float>(), d_pair_.ptr<float>() + static_cast<size_t>(LL) * C_pair);
    out.state_out.assign(d_state_top_.ptr<float>(), d_state_top_.ptr<float>() + L * C_state_top);
    out.alpha.assign(d_alpha_.ptr<float>(), d_alpha_.ptr<float>() + L * 20);
    out.logits_aa.assign(d_logits_aa_.ptr<float>(), d_logits_aa_.ptr<float>() + L * 21);
    out.plddt.assign(d_plddt_.ptr<float>(), d_plddt_.ptr<float>() + L);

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
                                       bool /*use_cuda_graph*/,
                                       std::vector<float>& out_final_bb,
                                       float& out_mean_plddt) {
    ensure_workspace(L);
    scratch_.set_used(ws_base_offset_);
    MetalArenaScope traj_sc(scratch_);

    int LL = L * L;
    int T = diff_params.T;
    PrecisionMode pm = precision();

    MetalSlice d_xyz_true = scratch_.alloc<float>(static_cast<size_t>(L) * 9);
    MetalSlice d_t2d_true = scratch_.alloc<float>(static_cast<size_t>(LL) * 45);
    MetalSlice d_const_mask2d = scratch_.alloc<uint8_t>(LL);

    std::memcpy(d_xyz_true.ptr<float>(), xyz_true_bb, static_cast<size_t>(L) * 9 * sizeof(float));
    uint8_t* cm = d_const_mask2d.ptr<uint8_t>();
    for (int i = 0; i < L; ++i) {
        bool ti = target_mask[i] != 0;
        bool di = (!ti) && (loop_mask[i] == 0);
        for (int j = 0; j < L; ++j) {
            bool tj = target_mask[j] != 0;
            bool dj = (!tj) && (loop_mask[j] == 0);
            bool ic = interchain_mask[static_cast<size_t>(i) * L + j] != 0;
            cm[static_cast<size_t>(i) * L + j] = ((ti && tj) || (di && dj && !ic)) ? 1 : 0;
        }
    }

    ctx_.begin_batch();
    compute_xyz_to_t2d_metal(ctx_, d_xyz_true, d_t2d_true, L, scratch_);
    ctx_.commit_and_wait();

    // Initial masked t2d for step t = T
    std::memcpy(d_t2d_.ptr<float>(), d_t2d_true.ptr<float>(), static_cast<size_t>(LL) * 45 * sizeof(float));
    float* t2d_init_p = d_t2d_.ptr<float>();
    for (int p = 0; p < LL; ++p) {
        if (!cm[p]) {
            float* dst = t2d_init_p + static_cast<size_t>(p) * 45;
            for (int c = 0; c < 45; ++c) dst[c] = 0.0f;
        }
    }

    // Constant sequence/MSA features
    float* msa_lat = d_msa_lat_in_.ptr<float>();
    float* msa_full = d_msa_full_in_.ptr<float>();
    std::memset(msa_lat, 0, static_cast<size_t>(L) * 48 * sizeof(float));
    std::memset(msa_full, 0, static_cast<size_t>(L) * 25 * sizeof(float));
    for (int i = 0; i < L; ++i) {
        for (int c = 0; c < 22; ++c) {
            float v = seq_init_onehot[i * 22 + c];
            msa_lat[i * 48 + c] = v;
            msa_lat[i * 48 + 22 + c] = v;
            msa_full[i * 25 + c] = v;
        }
    }
    std::memcpy(d_seq_oh_.ptr<float>(), seq_init_onehot, static_cast<size_t>(L) * 22 * sizeof(float));
    std::memcpy(d_idx_.ptr<int32_t>(), idx, static_cast<size_t>(L) * sizeof(int32_t));
    std::memcpy(d_alpha_t_.ptr<float>(), alpha_t_init, static_cast<size_t>(L) * 30 * sizeof(float));
    std::memcpy(d_motif_mask_.ptr<uint8_t>(), diffusion_mask, L * sizeof(uint8_t));
    std::memset(d_msa_prev_.ptr<float>(), 0, static_cast<size_t>(L) * cfg_.d_msa * sizeof(float));

    std::vector<float> x_t(xyz_init_bb, xyz_init_bb + L * 9);
    std::vector<float> x_t_next(L * 9);
    std::vector<float> alpha_t_cur(alpha_t_init, alpha_t_init + L * 30);

    out_final_bb.resize(L * 9);
    out_mean_plddt = 0.0f;

    for (int t = T; t >= 1; --t) {
        float timestep = 1.0f - static_cast<float>(t) / static_cast<float>(T);
        float* t1d_p = d_t1d_.ptr<float>();
        float* xyz_t_ca_p = d_xyz_t_ca_.ptr<float>();
        for (int i = 0; i < L; ++i) {
            float* r = t1d_p + i * 23;
            for (int c = 0; c < 20; ++c) r[c] = seq_init_onehot[i * 22 + c];
            r[20] = loop_mask[i] ? 1.0f : 0.0f;
            r[21] = target_mask[i] ? 1.0f : timestep;
            r[22] = hotspots[i];
            if (t == T) {
                xyz_t_ca_p[i * 3 + 0] = x_t[i * 9 + 3];
                xyz_t_ca_p[i * 3 + 1] = x_t[i * 9 + 4];
                xyz_t_ca_p[i * 3 + 2] = x_t[i * 9 + 5];
            }
        }
        if (t < T) {
            compute_rfdiff_alpha_t_from_seq(x_t.data(), seq_init_onehot, L, alpha_t_cur);
            std::memcpy(d_alpha_t_.ptr<float>(), alpha_t_cur.data(), static_cast<size_t>(L) * 30 * sizeof(float));
        }
        std::memcpy(d_xyz_in_bb_.ptr<float>(), x_t.data(), static_cast<size_t>(L) * 9 * sizeof(float));

        ctx_.begin_batch();
        run_trunk_on_device(L, nullptr);
        for (int r = 0; r < cfg_.n_ref_block; ++r) {
            rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);
            run_str2str(d_msa_, d_pair_, d_R_, d_T_, d_xyz_cur_, d_state_top_, nullptr,
                        d_idx_, d_motif_mask_, w_.str_refiner, cfg_.se3_topk,
                        L, cfg_.d_msa, cfg_.d_pair, cfg_.se3_topk.l0_out, 64, false);
        }
        rf_apply_rigid_bb(ctx_, d_R_, d_T_, d_xyz_centered_, d_xyz_cur_, L);

        if (t > 1) {
            ctx_.copy(d_msa_prev_, d_msa_, static_cast<size_t>(L) * cfg_.d_msa * sizeof(float));
            compute_t2d_selfcond_metal(ctx_, d_xyz_cur_, d_t2d_true, d_const_mask2d, d_t2d_, L, scratch_);
            ctx_.commit_and_wait();

            const float* cur_bb = d_xyz_cur_.ptr<float>();
            std::memcpy(out_final_bb.data(), cur_bb, static_cast<size_t>(L) * 9 * sizeof(float));
            for (int i = 0; i < L; ++i) {
                xyz_t_ca_p[i * 3 + 0] = cur_bb[i * 9 + 3];
                xyz_t_ca_p[i * 3 + 1] = cur_bb[i * 9 + 4];
                xyz_t_ca_p[i * 3 + 2] = cur_bb[i * 9 + 5];
            }
            reverse_diffusion_step_host(x_t.data(), out_final_bb.data(), diffusion_mask, L, t, diff_params,
                                        seed ^ (static_cast<uint64_t>(t) * 0x9e3779b97f4a7c15ULL), x_t_next.data());
            x_t.swap(x_t_next);
        } else {
            MetalArenaScope ld_s(scratch_);
            MetalSlice d_lddt_logits = scratch_.alloc<float>(static_cast<size_t>(L) * 50);
            rf_linear(ctx_, d_state_top_, w_.lddt_proj_w, &w_.lddt_proj_b, d_lddt_logits, L, 50, cfg_.se3_topk.l0_out, pm, scratch_);
            uint32_t lu = static_cast<uint32_t>(L);
            ctx_.dispatch_1d("rfdiff_plddt_kernel", L, 256, {{d_lddt_logits, 0}, {d_plddt_, 1}}, &lu, sizeof(lu), 2);
            ctx_.commit_and_wait();

            std::memcpy(out_final_bb.data(), d_xyz_cur_.ptr<float>(), static_cast<size_t>(L) * 9 * sizeof(float));
            const float* pl = d_plddt_.ptr<float>();
            double ps = 0.0;
            for (int i = 0; i < L; ++i) ps += pl[i];
            out_mean_plddt = static_cast<float>(ps / L);
        }
    }
}

}  // namespace rfantibody
}  // namespace vprot
