#include "ab_pose.hpp"
#include "mpnn.cuh"
#include "pdb_quiver.hpp"
#include "rf2_engine.cuh"
#include "rfdiff_engine.cuh"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace vprot;
using namespace vprot::mpnn;
using namespace vprot::rfantibody;

namespace {

// Convert MPNN AA index (ACDEFGHIKLMNPQRSTVWYX) -> RF AA index (ARNDCQEGHILKMFPSTWYVX)
inline int mpnn_to_rf_aa(int mpnn_idx) {
    static const char* kMpnn = "ACDEFGHIKLMNPQRSTVWYX";
    static const char* kRf = "ARNDCQEGHILKMFPSTWYVX";
    if (mpnn_idx < 0 || mpnn_idx >= 21) return 20;
    char c = kMpnn[mpnn_idx];
    for (int i = 0; i < 21; ++i) {
        if (kRf[i] == c) return i;
    }
    return 20;
}

template <typename T>
std::vector<T> read_raw_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", p.c_str());
        std::exit(EXIT_FAILURE);
    }
    size_t n = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> out(n / sizeof(T));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    return out;
}

// Reconstruct idealized backbone carbonyl O from N, CA, C (skipping target 'T' when finite O exists)
void reconstruct_carbonyl_o(BackbonePose& pose, bool only_missing_or_antibody = true) {
    int L = pose.length();
    for (int i = 0; i < L; ++i) {
        if (only_missing_or_antibody && pose.chain[i] == 'T' &&
            std::isfinite(pose.xyz[i][3][0]) && std::isfinite(pose.xyz[i][3][1]) && std::isfinite(pose.xyz[i][3][2])) {
            continue;
        }
        auto& n = pose.xyz[i][0];
        auto& ca = pose.xyz[i][1];
        auto& c = pose.xyz[i][2];
        double vx, vy, vz;
        if (i + 1 < L && pose.chain[i + 1] == pose.chain[i]) {
            auto& n_next = pose.xyz[i + 1][0];
            double u1x = ca[0] - c[0], u1y = ca[1] - c[1], u1z = ca[2] - c[2];
            double u2x = n_next[0] - c[0], u2y = n_next[1] - c[1], u2z = n_next[2] - c[2];
            double n1 = std::sqrt(u1x * u1x + u1y * u1y + u1z * u1z) + 1e-8;
            double n2 = std::sqrt(u2x * u2x + u2y * u2y + u2z * u2z) + 1e-8;
            vx = -(u1x / n1 + u2x / n2);
            vy = -(u1y / n1 + u2y / n2);
            vz = -(u1z / n1 + u2z / n2);
        } else {
            // Terminal residue: place O in N-CA-C plane at ~120 deg from CA-C
            double e1x = c[0] - ca[0], e1y = c[1] - ca[1], e1z = c[2] - ca[2];
            double n1 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z) + 1e-8;
            e1x /= n1; e1y /= n1; e1z /= n1;
            double v2x = n[0] - ca[0], v2y = n[1] - ca[1], v2z = n[2] - ca[2];
            double d = e1x * v2x + e1y * v2y + e1z * v2z;
            double e2x = v2x - d * e1x, e2y = v2y - d * e1y, e2z = v2z - d * e1z;
            double n2 = std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z) + 1e-8;
            e2x /= n2; e2y /= n2; e2z /= n2;
            vx = 0.5 * e1x - 0.8660254 * e2x;
            vy = 0.5 * e1y - 0.8660254 * e2y;
            vz = 0.5 * e1z - 0.8660254 * e2z;
        }
        double nv = std::sqrt(vx * vx + vy * vy + vz * vz) + 1e-8;
        pose.xyz[i][3] = {
            static_cast<float>(c[0] + 1.231 * vx / nv),
            static_cast<float>(c[1] + 1.231 * vy / nv),
            static_cast<float>(c[2] + 1.231 * vz / nv),
        };
    }
}

// Compute dihedral angle on host
float host_dih(const float* a, const float* b, const float* c, const float* d) {
    double b0[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    double b1[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
    double b2[3] = {d[0] - c[0], d[1] - c[1], d[2] - c[2]};
    double n1 = std::sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]) + 1e-12;
    for (int k = 0; k < 3; ++k) b1[k] /= n1;
    double d01 = b0[0] * b1[0] + b0[1] * b1[1] + b0[2] * b1[2];
    double d21 = b2[0] * b1[0] + b2[1] * b1[1] + b2[2] * b1[2];
    double v[3] = {b0[0] - d01 * b1[0], b0[1] - d01 * b1[1], b0[2] - d01 * b1[2]};
    double w[3] = {b2[0] - d21 * b1[0], b2[1] - d21 * b1[1], b2[2] - d21 * b1[2]};
    double x = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    double cr[3] = {
        b1[1] * v[2] - b1[2] * v[1],
        b1[2] * v[0] - b1[0] * v[2],
        b1[0] * v[1] - b1[1] * v[0],
    };
    double y = cr[0] * w[0] + cr[1] * w[1] + cr[2] * w[2];
    return static_cast<float>(std::atan2(y, x));
}

// Build ProteinMPNN features from BackbonePose (HLT order: H, L, T)
void build_mpnn_features(const BackbonePose& pose,
                         const std::string& loops_csv,
                         std::vector<float>& X,
                         std::vector<float>& mask,
                         std::vector<int32_t>& res_idx,
                         std::vector<int32_t>& chain_lbl,
                         std::vector<int32_t>& S_true,
                         std::vector<float>& chain_mask_eff) {
    int L = pose.length();
    X.assign(L * 12, 0.0f);
    mask.assign(L, 0.0f);
    res_idx.assign(L, 0);
    chain_lbl.assign(L, 0);
    S_true.assign(L, 20);
    chain_mask_eff.assign(L, 0.0f);

    std::stringstream ss(loops_csv);
    std::string tok;
    std::vector<std::string> loops;
    while (std::getline(ss, tok, ',')) {
        size_t a = tok.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        size_t b = tok.find_last_not_of(" \t\r\n");
        tok = tok.substr(a, b - a + 1);
        for (char& ch : tok) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        if (!tok.empty()) loops.push_back(tok);
    }
    for (const auto& lp : loops) {
        auto it = pose.cdr_dict.find(lp);
        if (it == pose.cdr_dict.end()) continue;
        for (int resi1 : it->second) {
            if (resi1 >= 1 && resi1 <= L) chain_mask_eff[resi1 - 1] = 1.0f;
        }
    }

    int c = 1;
    char prev_ch = L > 0 ? pose.chain[0] : 'H';
    for (int i = 0; i < L; ++i) {
        if (i > 0 && pose.chain[i] != prev_ch) {
            ++c;
            prev_ch = pose.chain[i];
        }
        chain_lbl[i] = c;
        res_idx[i] = 100 * (c - 1) + i;
        S_true[i] = pose.seq_mpnn[i];
        bool valid = true;
        for (int a = 0; a < 4; ++a) {
            for (int d = 0; d < 3; ++d) {
                float v = pose.xyz[i][a][d];
                if (std::isfinite(v)) X[i * 12 + a * 3 + d] = v;
                else { X[i * 12 + a * 3 + d] = 0.0f; valid = false; }
            }
        }
        mask[i] = valid ? 1.0f : 0.0f;
        if (!valid || pose.chain[i] == 'T') chain_mask_eff[i] = 0.0f;
    }
}

// Resident in-memory Stage 2 -> Stage 3 bridge: build T-H-L RF2_Ab inputs directly from BackbonePose!
struct RF2HostBuffers {
    int L = 0;
    std::vector<int> thl_order; // maps RF2 index -> HLT pose index
    std::vector<float> msa_latent, msa_full, t1d, t2d, xyz_t_ca, alpha_t, mask_t, same_chain, xyz_prev_bb, mask_recycle;
    std::vector<int32_t> seq, idx;

    RF2Inputs as_inputs() const {
        RF2Inputs in;
        in.L = L;
        in.msa_latent = msa_latent.data();
        in.msa_full = msa_full.data();
        in.seq = seq.data();
        in.idx = idx.data();
        in.t1d = t1d.data();
        in.t2d = t2d.data();
        in.xyz_t_ca = xyz_t_ca.data();
        in.alpha_t = alpha_t.data();
        in.mask_t = mask_t.data();
        in.same_chain = same_chain.data();
        in.xyz_prev_bb = xyz_prev_bb.data();
        in.mask_recycle = mask_recycle.data();
        return in;
    }
};

RF2HostBuffers build_rf2_inputs_resident(const BackbonePose& pose_hlt,
                                         const std::vector<int32_t>& seq_mpnn_designed,
                                         uint64_t seed,
                                         cudaStream_t stream) {
    RF2HostBuffers b;
    int L = pose_hlt.length();
    b.L = L;

    // Reorder HLT -> THL (matching RF2 pose_util.py!)
    b.thl_order.reserve(L);
    for (char target_ch : {'T', 'H', 'L'}) {
        for (int i = 0; i < L; ++i) {
            if (pose_hlt.chain[i] == target_ch) b.thl_order.push_back(i);
        }
    }
    // Append any non-THL chains safely if present
    for (int i = 0; i < L; ++i) {
        char ch = pose_hlt.chain[i];
        if (ch != 'T' && ch != 'H' && ch != 'L') b.thl_order.push_back(i);
    }

    int LL = L * L;
    b.msa_latent.assign(L * 48, 0.0f);
    b.msa_full.assign(L * 25, 0.0f);
    b.seq.assign(L, 20);
    b.idx.assign(L, 0);
    b.t1d.assign(L * 23, 0.0f);
    b.t2d.assign(static_cast<size_t>(LL) * 44, 0.0f);
    b.xyz_t_ca.assign(L * 3, 0.0f);
    b.alpha_t.assign(L * 30, 0.0f);
    b.mask_t.assign(LL, 0.0f);
    b.same_chain.assign(LL, 0.0f);
    b.xyz_prev_bb.assign(L * 9, 0.0f);
    b.mask_recycle.assign(LL, 0.0f);

    // Build idx with +200 jumps for H and L (exact match to make_RF_idx!)
    int last_idx = -1;
    std::vector<uint8_t> is_target(L, 0);
    for (int p = 0; p < L; ++p) {
        int orig = b.thl_order[p];
        char ch = pose_hlt.chain[orig];
        is_target[p] = (ch == 'T') ? 1 : 0;
        if (p == 0) {
            b.idx[p] = (ch == 'T') ? 0 : 200;
        } else {
            char prev_ch = pose_hlt.chain[b.thl_order[p - 1]];
            if (ch != prev_ch) {
                b.idx[p] = (last_idx + 1) + 200;
            } else {
                b.idx[p] = last_idx + 1;
            }
        }
        last_idx = b.idx[p];
    }

    // Center target coordinates at target CA center-of-mass (matching rf2/network/util.py:get_init_xyz)
    double tgt_com[3] = {0.0, 0.0, 0.0};
    int tgt_cnt = 0;
    for (int p = 0; p < L; ++p) {
        if (!is_target[p]) continue;
        int orig = b.thl_order[p];
        if (std::isfinite(pose_hlt.xyz[orig][1][0])) {
            tgt_com[0] += pose_hlt.xyz[orig][1][0];
            tgt_com[1] += pose_hlt.xyz[orig][1][1];
            tgt_com[2] += pose_hlt.xyz[orig][1][2];
            ++tgt_cnt;
        }
    }
    if (tgt_cnt > 0) {
        tgt_com[0] /= tgt_cnt;
        tgt_com[1] /= tgt_cnt;
        tgt_com[2] /= tgt_cnt;
    }

    // Sequence, MSA, t1d, xyz_prev/xyz_t (target centered at CoM, antibody initialized near origin)
    // Match rf2/modules/util.py:get_init_xyz (uniform [0, 5) Å noise) and mask_hotspots (show_proportion=0.1)
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> unif5(0.0f, 5.0f);
    constexpr float kInitBB[3][3] = {
        {-0.5272f, 1.3593f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {1.5233f, 0.0f, 0.0f},
    };
    std::vector<uint8_t> tgt_valid(L, 0);
    for (int p = 0; p < L; ++p) {
        int orig = b.thl_order[p];
        int aa = mpnn_to_rf_aa(seq_mpnn_designed[orig]);
        b.seq[p] = aa;
        b.msa_latent[p * 48 + aa] = 1.0f;
        b.msa_latent[p * 48 + 22 + aa] = 1.0f;
        b.msa_full[p * 25 + aa] = 1.0f;
        if (is_target[p]) {
            b.t1d[p * 23 + aa] = 1.0f;
            b.t1d[p * 23 + 21] = 1.0f;
            bool ok_bb = true;
            for (int a = 0; a < 3; ++a) {
                for (int d = 0; d < 3; ++d) {
                    if (!std::isfinite(pose_hlt.xyz[orig][a][d])) ok_bb = false;
                }
            }
            tgt_valid[p] = ok_bb ? 1 : 0;
            for (int a = 0; a < 3; ++a) {
                for (int d = 0; d < 3; ++d) {
                    b.xyz_prev_bb[p * 9 + a * 3 + d] = ok_bb
                        ? static_cast<float>(pose_hlt.xyz[orig][a][d] - tgt_com[d])
                        : kInitBB[a][d];
                }
            }
        } else {
            float ox = unif5(rng), oy = unif5(rng), oz = unif5(rng);
            for (int a = 0; a < 3; ++a) {
                b.xyz_prev_bb[p * 9 + a * 3 + 0] = kInitBB[a][0] + ox;
                b.xyz_prev_bb[p * 9 + a * 3 + 1] = kInitBB[a][1] + oy;
                b.xyz_prev_bb[p * 9 + a * 3 + 2] = kInitBB[a][2] + oz;
            }
        }
        b.xyz_t_ca[p * 3 + 0] = b.xyz_prev_bb[p * 9 + 3];
        b.xyz_t_ca[p * 3 + 1] = b.xyz_prev_bb[p * 9 + 4];
        b.xyz_t_ca[p * 3 + 2] = b.xyz_prev_bb[p * 9 + 5];
    }

    // Populate RF2 t1d[:, 22] epitope hotspots matching rf2/modules/util.py:get_cdr_hotspots + mask_hotspots(0.1)
    {
        std::vector<uint8_t> is_cdr_orig(L, 0);
        for (const auto& kv : pose_hlt.cdr_dict) {
            for (int32_t res1 : kv.second) {
                int idx0 = res1 - 1;
                if (idx0 >= 0 && idx0 < L && pose_hlt.chain[idx0] != 'T') {
                    is_cdr_orig[idx0] = 1;
                }
            }
        }
        auto compute_cb = [&](int orig, double cb[3]) -> bool {
            for (int a = 0; a < 3; ++a) {
                for (int d = 0; d < 3; ++d) {
                    if (!std::isfinite(pose_hlt.xyz[orig][a][d])) return false;
                }
            }
            const auto& n = pose_hlt.xyz[orig][0];
            const auto& ca = pose_hlt.xyz[orig][1];
            const auto& c = pose_hlt.xyz[orig][2];
            double bv[3] = {ca[0] - n[0], ca[1] - n[1], ca[2] - n[2]};
            double cv[3] = {c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]};
            double av[3] = {
                bv[1] * cv[2] - bv[2] * cv[1],
                bv[2] * cv[0] - bv[0] * cv[2],
                bv[0] * cv[1] - bv[1] * cv[0],
            };
            cb[0] = -0.58273431 * av[0] + 0.56802827 * bv[0] - 0.54067466 * cv[0] + ca[0];
            cb[1] = -0.58273431 * av[1] + 0.56802827 * bv[1] - 0.54067466 * cv[1] + ca[1];
            cb[2] = -0.58273431 * av[2] + 0.56802827 * bv[2] - 0.54067466 * cv[2] + ca[2];
            return true;
        };
        std::vector<std::array<double, 3>> cdr_cbs;
        for (int orig = 0; orig < L; ++orig) {
            if (!is_cdr_orig[orig]) continue;
            double cb[3];
            if (compute_cb(orig, cb)) cdr_cbs.push_back({cb[0], cb[1], cb[2]});
        }
        if (!cdr_cbs.empty()) {
            std::vector<int> hs_thl;
            for (int p = 0; p < L; ++p) {
                if (!is_target[p] || !tgt_valid[p]) continue;
                double cb[3];
                if (!compute_cb(b.thl_order[p], cb)) continue;
                bool hit = false;
                for (const auto& ccb : cdr_cbs) {
                    double dx = cb[0] - ccb[0], dy = cb[1] - ccb[1], dz = cb[2] - ccb[2];
                    if (dx * dx + dy * dy + dz * dz < 64.0) { // < 8.0 Å
                        hit = true;
                        break;
                    }
                }
                if (hit) hs_thl.push_back(p);
            }
            if (!hs_thl.empty()) {
                constexpr double kShowProp = 0.1;
                double hide_raw = (1.0 - kShowProp) * static_cast<double>(hs_thl.size());
                int coin = std::uniform_int_distribution<int>(0, 1)(rng);
                int num_hide = std::min(static_cast<int>(std::floor(hide_raw)) + coin,
                                        static_cast<int>(hs_thl.size()));
                int num_keep = static_cast<int>(hs_thl.size()) - num_hide;
                if (num_keep > 0) {
                    std::shuffle(hs_thl.begin(), hs_thl.end(), rng);
                    for (int k = 0; k < num_keep; ++k) {
                        b.t1d[hs_thl[k] * 23 + 22] = 1.0f;
                    }
                }
            }
        }
    }

    // same_chain, mask_t, mask_recycle (requiring finite target backbone atoms)
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            bool same = (is_target[i] == is_target[j]);
            bool mt = (tgt_valid[i] && tgt_valid[j]);
            b.same_chain[static_cast<size_t>(i) * L + j] = same ? 1.0f : 0.0f;
            b.mask_t[static_cast<size_t>(i) * L + j] = mt ? 1.0f : 0.0f;
            b.mask_recycle[static_cast<size_t>(i) * L + j] = (same && mt) ? 1.0f : 0.0f;
        }
    }

    // Target backbone torsions (omega, phi, psi) in exact upstream (cos, sin, mask) order
    // Idealize N and C matching rf2/network/util_module.py:550-606; leave psi mask=0 when O missing
    std::vector<float> id_bb(L * 9, 0.0f);
    for (int p = 0; p < L; ++p) {
        const float* n_i = b.xyz_prev_bb.data() + p * 9 + 0;
        const float* ca_i = b.xyz_prev_bb.data() + p * 9 + 3;
        const float* c_i = b.xyz_prev_bb.data() + p * 9 + 6;
        double v1[3] = {c_i[0] - ca_i[0], c_i[1] - ca_i[1], c_i[2] - ca_i[2]};
        double v2[3] = {n_i[0] - ca_i[0], n_i[1] - ca_i[1], n_i[2] - ca_i[2]};
        double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
        double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
        double d12 = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
        double u2[3] = {v2[0] - d12 * e1[0], v2[1] - d12 * e1[1], v2[2] - d12 * e1[2]};
        double n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) + 1e-8;
        double e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};
        id_bb[p * 9 + 0] = static_cast<float>(e1[0] * (-0.5272) + e2[0] * 1.3593 + ca_i[0]);
        id_bb[p * 9 + 1] = static_cast<float>(e1[1] * (-0.5272) + e2[1] * 1.3593 + ca_i[1]);
        id_bb[p * 9 + 2] = static_cast<float>(e1[2] * (-0.5272) + e2[2] * 1.3593 + ca_i[2]);
        id_bb[p * 9 + 3] = ca_i[0]; id_bb[p * 9 + 4] = ca_i[1]; id_bb[p * 9 + 5] = ca_i[2];
        id_bb[p * 9 + 6] = static_cast<float>(e1[0] * 1.5233 + ca_i[0]);
        id_bb[p * 9 + 7] = static_cast<float>(e1[1] * 1.5233 + ca_i[1]);
        id_bb[p * 9 + 8] = static_cast<float>(e1[2] * 1.5233 + ca_i[2]);
    }
    for (int p = 0; p < L; ++p) {
        if (!tgt_valid[p]) continue;
        int orig = b.thl_order[p];
        const float* n_i = id_bb.data() + p * 9 + 0;
        const float* ca_i = id_bb.data() + p * 9 + 3;
        const float* c_i = id_bb.data() + p * 9 + 6;
        if (p + 1 < L && tgt_valid[p + 1]) {
            const float* n_next = id_bb.data() + (p + 1) * 9 + 0;
            const float* ca_next = id_bb.data() + (p + 1) * 9 + 3;
            float om = host_dih(ca_i, c_i, n_next, ca_next);
            b.alpha_t[p * 30 + 0] = std::cos(om);
            b.alpha_t[p * 30 + 1] = std::sin(om);
            b.alpha_t[p * 30 + 2] = 1.0f;
        }
        if (p > 0 && tgt_valid[p - 1]) {
            const float* c_prev = id_bb.data() + (p - 1) * 9 + 6;
            float ph = host_dih(c_prev, n_i, ca_i, c_i);
            b.alpha_t[p * 30 + 3] = std::cos(ph);
            b.alpha_t[p * 30 + 4] = std::sin(ph);
            b.alpha_t[p * 30 + 5] = 1.0f;
        }
        if (std::isfinite(pose_hlt.xyz[orig][3][0]) &&
            std::isfinite(pose_hlt.xyz[orig][3][1]) &&
            std::isfinite(pose_hlt.xyz[orig][3][2])) {
            float o_i[3] = {
                static_cast<float>(pose_hlt.xyz[orig][3][0] - tgt_com[0]),
                static_cast<float>(pose_hlt.xyz[orig][3][1] - tgt_com[1]),
                static_cast<float>(pose_hlt.xyz[orig][3][2] - tgt_com[2]),
            };
            float ps = -host_dih(n_i, ca_i, c_i, o_i);
            b.alpha_t[p * 30 + 6] = std::cos(ps);
            b.alpha_t[p * 30 + 7] = std::sin(ps);
            b.alpha_t[p * 30 + 8] = 1.0f;
        }
    }

    // Compute masked t2d [L, L, 44] on GPU using compute_xyz_to_t2d_gpu
    float *d_xyz = nullptr, *d_t2d45 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xyz, L * 9 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_t2d45, static_cast<size_t>(LL) * 45 * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_xyz, b.xyz_prev_bb.data(), L * 9 * sizeof(float), cudaMemcpyHostToDevice, stream));
    compute_xyz_to_t2d_gpu(d_xyz, d_t2d45, L, stream);
    std::vector<float> t2d45(static_cast<size_t>(LL) * 45);
    CUDA_CHECK(cudaMemcpyAsync(t2d45.data(), d_t2d45, t2d45.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_xyz));
    CUDA_CHECK(cudaFree(d_t2d45));

    for (int p = 0; p < LL; ++p) {
        float m = b.mask_t[p];
        float* dst = b.t2d.data() + static_cast<size_t>(p) * 44;
        if (m > 0.5f) {
            const float* src = t2d45.data() + static_cast<size_t>(p) * 45;
            for (int c = 0; c < 43; ++c) dst[c] = src[c];
            dst[43] = 1.0f;
        } else {
            // Exact match to rf2/network/kinematics.py:198-201: masked entries are all 0.0!
            for (int c = 0; c < 44; ++c) dst[c] = 0.0f;
        }
    }
    return b;
}

void write_scored_quiver(const std::string& path,
                         const std::vector<QuiverRecord>& recs,
                         const std::vector<std::string>& score_lines) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Failed to open output quiver: " + path);
    for (size_t i = 0; i < recs.size(); ++i) {
        f << "QV_TAG " << recs[i].tag << "\n";
        if (i < score_lines.size() && !score_lines[i].empty()) {
            f << "QV_SCORE " << recs[i].tag << " " << score_lines[i] << "\n";
        }
        for (const auto& l : recs[i].pdblines) {
            f << l;
            if (l.empty() || l.back() != '\n') f << "\n";
        }
    }
}

void check_out_quiver_writable(const std::string& out_qv) {
    auto parent = std::filesystem::path(out_qv).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream probe(out_qv, std::ios::app);
    if (!probe) {
        throw std::runtime_error("Cannot open --out-quiver for writing: " + out_qv);
    }
}

int run_mpnn_rf2(int argc, char** argv) {
    std::string mpnn_w, rf2_w, input_path, out_qv, loops = "H1,H2,H3,L1,L2,L3";
    int seqs_per_struct = 2, recycles = 10;
    float temp = 0.1f;
    bool fast_mode = true, use_graph = true;
    uint64_t seed = 42;
    auto print_usage = []() {
        fprintf(stderr, "Usage: vprot-rfab run-mpnn-rf2 --mpnn-weights <w> --rf2-weights <w> "
                        "--input <pdb|qv> --out-quiver <out.qv> [--loops H1,H2,H3,L1,L2,L3] "
                        "[--seqs-per-struct 2] [--recycles 10] [--temp 0.1] [--seed 42] [--fast|--exact] [--no-cuda-graph]\n");
    };
    auto need_val = [&](int& i, const std::string& flag) -> const char* {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for flag: " + flag);
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--mpnn-weights") mpnn_w = need_val(i, a);
        else if (a == "--rf2-weights") rf2_w = need_val(i, a);
        else if (a == "--input") input_path = need_val(i, a);
        else if (a == "--out-quiver") out_qv = need_val(i, a);
        else if (a == "--loops") loops = need_val(i, a);
        else if (a == "--seqs-per-struct") seqs_per_struct = std::stoi(need_val(i, a));
        else if (a == "--recycles") recycles = std::stoi(need_val(i, a));
        else if (a == "--temp") temp = std::stof(need_val(i, a));
        else if (a == "--seed") seed = std::stoull(need_val(i, a));
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else if (a == "--no-cuda-graph") use_graph = false;
        else throw std::runtime_error("Unknown flag for run-mpnn-rf2: " + a);
    }
    if (mpnn_w.empty() || rf2_w.empty() || input_path.empty() || out_qv.empty()) {
        print_usage();
        return 1;
    }
    if (seqs_per_struct < 1) throw std::runtime_error("--seqs-per-struct must be >= 1");
    if (recycles < 0) throw std::runtime_error("--recycles must be >= 0");
    if (temp < 0.0f) throw std::runtime_error("--temp must be >= 0");
    check_out_quiver_writable(out_qv);

    auto t_start = std::chrono::high_resolution_clock::now();
    ProteinMPNNEngine mpnn;
    mpnn.load_weights(mpnn_w);
    RF2AbEngine rf2;
    rf2.load_weights(rf2_w, RF2Config(), fast_mode);
    auto t_loaded = std::chrono::high_resolution_clock::now();

    std::vector<BackbonePose> poses;
    if (input_path.size() >= 3 && input_path.substr(input_path.size() - 3) == ".qv") {
        auto recs = read_quiver(input_path);
        for (const auto& r : recs) poses.push_back(parse_hlt_pdblines(r.pdblines, r.tag));
    } else {
        poses.push_back(parse_hlt_pdb(input_path));
    }

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = (temp <= 1e-5f);
    opts.omit_AAs[1] = 1.0f;  // C
    opts.omit_AAs[20] = 1.0f; // X

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    double mpnn_ms = 0.0, rf2_ms = 0.0;
    std::vector<QuiverRecord> out_recs;
    std::vector<std::string> score_lines;

    for (size_t pi = 0; pi < poses.size(); ++pi) {
        const auto& pose = poses[pi];
        int L = pose.length();
        int B = seqs_per_struct;
        std::vector<float> X, mask, cm1;
        std::vector<int32_t> res_idx, chain_lbl, S1;
        build_mpnn_features(pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);

        auto tm0 = std::chrono::high_resolution_clock::now();
        mpnn.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
        std::vector<int32_t> S_true(static_cast<size_t>(B) * L), order(static_cast<size_t>(B) * L);
        std::vector<float> cm(static_cast<size_t>(B) * L), uniforms(static_cast<size_t>(B) * L);
        for (int b = 0; b < B; ++b) {
            std::vector<std::pair<float, int32_t>> keys(L);
            for (int i = 0; i < L; ++i) {
                S_true[b * L + i] = S1[i];
                cm[b * L + i] = cm1[i];
                uniforms[b * L + i] = ud(rng);
                float r = std::fabs(nd(rng));
                keys[i] = {(cm1[i] + 0.0001f) * r, i};
            }
            std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int i = 0; i < L; ++i) order[b * L + i] = keys[i].second;
        }
        std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
        mpnn.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(), S_out.data(), nullptr);
        auto tm1 = std::chrono::high_resolution_clock::now();
        mpnn_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

        for (int b = 0; b < B; ++b) {
            std::vector<int32_t> seq_b(S_out.begin() + b * L, S_out.begin() + (b + 1) * L);
            auto tr0 = std::chrono::high_resolution_clock::now();
            auto rf2_buf = build_rf2_inputs_resident(pose, seq_b, seed + pi * 1000 + b, rf2.stream());
            int best_cyc = 0;
            auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr, use_graph);
            auto tr1 = std::chrono::high_resolution_clock::now();
            rf2_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

            const auto& best = cyc_res[best_cyc];
            BackbonePose out_pose = pose;
            out_pose.seq_mpnn = seq_b;
            for (int p = 0; p < L; ++p) {
                int orig = rf2_buf.thl_order[p];
                for (int a = 0; a < 3; ++a) {
                    out_pose.xyz[orig][a] = {
                        best.xyz_bb[p * 9 + a * 3 + 0],
                        best.xyz_bb[p * 9 + a * 3 + 1],
                        best.xyz_bb[p * 9 + a * 3 + 2],
                    };
                }
            }
            reconstruct_carbonyl_o(out_pose, /*only_missing_or_antibody=*/false);
            std::string tag = pose.tag + "_dldesign_" + std::to_string(b);
            out_recs.push_back(QuiverRecord{tag, "", pose_to_pdblines(out_pose)});
            char sbuf[128];
            std::snprintf(sbuf, sizeof(sbuf), "plddt=%.4f|i_pae=%.4f|best_cycle=%d",
                          best.mean_plddt, best.i_pae, best_cyc);
            score_lines.emplace_back(sbuf);
            printf("[vprot-rfab] %s: pLDDT=%.4f i_pAE=%.4f (best_cycle=%d)\n",
                   tag.c_str(), best.mean_plddt, best.i_pae, best_cyc);
        }
    }

    write_scored_quiver(out_qv, out_recs, score_lines);
    auto t_end = std::chrono::high_resolution_clock::now();
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t_loaded - t_start).count();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    printf("[vprot-rfab] Resident MPNN->RF2 complete: %zu designs -> %s | load=%.1fms mpnn=%.1fms rf2=%.1fms total=%.1fms gpu_used=%.1f MiB (0 intermediate PDBs)\n",
           out_recs.size(), out_qv.c_str(), load_ms, mpnn_ms, rf2_ms, total_ms, used_mib);
    return 0;
}

template <typename T>
void write_raw_file(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write %s\n", p.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

std::map<std::string, int> parse_forced_lengths_csv(const std::string& csv) {
    std::map<std::string, int> out;
    if (csv.empty()) return out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t pos = item.find(':');
        if (pos == std::string::npos) continue;
        std::string lp = item.substr(0, pos);
        for (char& c : lp) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        int val = std::stoi(item.substr(pos + 1));
        if (cdr_loop_index(lp) >= 0) out[lp] = val;
    }
    return out;
}

std::string derive_mpnn_loops_from_design_spec(const std::string& design_loops_csv) {
    auto spec = AbPose::parse_design_loops_spec(design_loops_csv);
    std::string out;
    for (const auto& kv : spec) {
        if (!out.empty()) out += ",";
        out += kv.first;
    }
    return out.empty() ? "H1,H2,H3,L1,L2,L3" : out;
}

int run_featurize_verify(int argc, char** argv) {
    std::string target_pdb, framework_pdb, design_loops, hotspots, forced_csv, xyz_override, out_dir;
    int T = 50;
    uint64_t seed = 0;
    auto print_usage = []() {
        fprintf(stderr,
                "Usage: vprot-rfab featurize-verify --target <target.pdb> --framework <framework.pdb> "
                "--design-loops <csv> --out-dir <dir> [--hotspots <csv>] [--forced-lengths <csv>] "
                "[--xyz-init-override <f32>] [--T 50] [--seed 0]\n");
    };
    auto need_val = [&](int& i, const std::string& flag) -> const char* {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for flag: " + flag);
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--target") target_pdb = need_val(i, a);
        else if (a == "--framework") framework_pdb = need_val(i, a);
        else if (a == "--design-loops") design_loops = need_val(i, a);
        else if (a == "--hotspots") hotspots = need_val(i, a);
        else if (a == "--forced-lengths") forced_csv = need_val(i, a);
        else if (a == "--xyz-init-override") xyz_override = need_val(i, a);
        else if (a == "--out-dir") out_dir = need_val(i, a);
        else if (a == "--T") T = std::stoi(need_val(i, a));
        else if (a == "--seed") seed = std::stoull(need_val(i, a));
        else throw std::runtime_error("Unknown flag for featurize-verify: " + a);
    }
    if (target_pdb.empty() || framework_pdb.empty() || design_loops.empty() || out_dir.empty()) {
        print_usage();
        return 1;
    }
    if (T < 15 || T > 200) throw std::runtime_error("--T must be in [15, 200] (beta_T*200/T < 1)");

    std::filesystem::create_directories(out_dir);
    AbPose ab_pose;
    ab_pose.load_framework_hlt(framework_pdb);
    ab_pose.load_target_hlt(target_pdb);

    ReverseDiffuserParams dparams;
    dparams.T = T;
    auto forced = parse_forced_lengths_csv(forced_csv);
    AbDiffusionInit init = ab_pose.build_diffusion_init(
        design_loops, hotspots, dparams, seed, forced.empty() ? nullptr : &forced);

    if (!xyz_override.empty()) {
        auto x_ov = read_raw_file<float>(xyz_override);
        if (static_cast<int>(x_ov.size()) != init.L * 9) {
            fprintf(stderr, "xyz-init-override size %zu != L*9 (%d)\n", x_ov.size(), init.L * 9);
            return 1;
        }
        init.xyz_init_bb = x_ov;
        compute_rfdiff_alpha_t_from_seq(init.xyz_init_bb.data(), init.seq_T_onehot.data(), init.L, init.alpha_t_init);
    }

    write_raw_file(out_dir + "/cu_xyz_true_bb.f32", init.xyz_true_bb);
    write_raw_file(out_dir + "/cu_xyz_init_bb.f32", init.xyz_init_bb);
    write_raw_file(out_dir + "/cu_seq_T_onehot.f32", init.seq_T_onehot);
    write_raw_file(out_dir + "/cu_idx.i32", init.idx);
    write_raw_file(out_dir + "/cu_loop_mask.u8", init.loop_mask);
    write_raw_file(out_dir + "/cu_target_mask.u8", init.target_mask);
    write_raw_file(out_dir + "/cu_diffusion_mask.u8", init.diffusion_mask);
    write_raw_file(out_dir + "/cu_interchain_mask.u8", init.interchain_mask);
    write_raw_file(out_dir + "/cu_hotspots.f32", init.hotspots);
    write_raw_file(out_dir + "/cu_t1d_init.f32", init.t1d_init);
    write_raw_file(out_dir + "/cu_alpha_t_init.f32", init.alpha_t_init);

    // Write template PDB and JSON metadata
    {
        std::ofstream pf(out_dir + "/cu_template.pdb");
        for (const auto& l : pose_to_pdblines(init.template_pose)) pf << l << "\n";
    }
    {
        std::ofstream jf(out_dir + "/cu_meta.json");
        jf << "{\n";
        jf << "  \"L\": " << init.L << ",\n";
        jf << "  \"binderlen\": " << init.binderlen << ",\n";
        jf << "  \"sampled_loop_lengths\": {";
        bool first = true;
        for (const auto& kv : init.sampled_loop_lengths) {
            if (!first) jf << ", ";
            jf << "\"" << kv.first << "\": " << kv.second;
            first = false;
        }
        jf << "},\n";
        jf << "  \"cdr_dict\": {";
        first = true;
        for (int c = 0; c < kNumCdrLoops; ++c) {
            std::string name = kCdrLoopNames[c];
            if (!first) jf << ", ";
            jf << "\"" << name << "\": [";
            auto it = init.template_pose.cdr_dict.find(name);
            if (it != init.template_pose.cdr_dict.end()) {
                for (size_t k = 0; k < it->second.size(); ++k) {
                    if (k) jf << ", ";
                    jf << it->second[k];
                }
            }
            jf << "]";
            first = false;
        }
        jf << "}\n";
        jf << "}\n";
    }
    printf("[vprot-rfab] featurize-verify complete: L=%d binderlen=%d -> %s\n",
           init.L, init.binderlen, out_dir.c_str());
    return 0;
}

int run_all(int argc, char** argv) {
    std::string rfdiff_w, mpnn_w, rf2_w, out_qv;
    // Standalone native AbPose mode inputs:
    std::string target_pdb, framework_pdb, design_loops, hotspots_csv, forced_csv;
    // Legacy pre-featurized mode inputs (optional fallback):
    std::string init_dir, template_pdb;
    std::string loops_override;
    int L_legacy = 0, num_designs = 1, T = 50, seqs_per_design = 2, recycles = 10;
    float temp = 0.1f;
    bool use_graph = true, fast_mode = true;
    uint64_t seed = 42;
    auto print_usage = []() {
        fprintf(stderr,
                "Usage (standalone zero-Python mode):\n"
                "  vprot-rfab run-all --rfdiff-weights <w> --mpnn-weights <w> --rf2-weights <w>\n"
                "    --target <target.pdb> --framework <framework.pdb> --design-loops \"H1:7,H2:6,H3:5-13\"\n"
                "    [--hotspots \"T305,T456\"] --out-quiver <out.qv>\n"
                "    [--num-designs 1] [--T 50] [--seqs-per-design 2] [--recycles 10] [--seed 42] [--fast|--exact] [--no-cuda-graph]\n"
                "\nUsage (legacy pre-featurized init-dir mode):\n"
                "  vprot-rfab run-all --rfdiff-weights <w> --mpnn-weights <w> --rf2-weights <w>\n"
                "    --init-dir <dir> --template-pdb <hlt.pdb> --L <L> --out-quiver <out.qv>\n");
    };
    auto need_val = [&](int& i, const std::string& flag) -> const char* {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for flag: " + flag);
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--rfdiff-weights") rfdiff_w = need_val(i, a);
        else if (a == "--mpnn-weights") mpnn_w = need_val(i, a);
        else if (a == "--rf2-weights") rf2_w = need_val(i, a);
        else if (a == "--target") target_pdb = need_val(i, a);
        else if (a == "--framework") framework_pdb = need_val(i, a);
        else if (a == "--design-loops") design_loops = need_val(i, a);
        else if (a == "--hotspots") hotspots_csv = need_val(i, a);
        else if (a == "--forced-lengths") forced_csv = need_val(i, a);
        else if (a == "--init-dir") init_dir = need_val(i, a);
        else if (a == "--template-pdb") template_pdb = need_val(i, a);
        else if (a == "--out-quiver") out_qv = need_val(i, a);
        else if (a == "--L") L_legacy = std::stoi(need_val(i, a));
        else if (a == "--num-designs") num_designs = std::stoi(need_val(i, a));
        else if (a == "--T") T = std::stoi(need_val(i, a));
        else if (a == "--seqs-per-design") seqs_per_design = std::stoi(need_val(i, a));
        else if (a == "--recycles") recycles = std::stoi(need_val(i, a));
        else if (a == "--temp") temp = std::stof(need_val(i, a));
        else if (a == "--loops") loops_override = need_val(i, a);
        else if (a == "--seed") seed = std::stoull(need_val(i, a));
        else if (a == "--no-cuda-graph") use_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else throw std::runtime_error("Unknown flag for run-all: " + a);
    }

    bool native_mode = !target_pdb.empty() && !framework_pdb.empty() && !design_loops.empty();
    bool legacy_mode = !init_dir.empty() && !template_pdb.empty() && L_legacy > 0;
    if (rfdiff_w.empty() || mpnn_w.empty() || rf2_w.empty() || out_qv.empty() || (!native_mode && !legacy_mode)) {
        print_usage();
        return 1;
    }
    if (T < 15 || T > 200) throw std::runtime_error("--T must be in [15, 200] (beta_T*200/T < 1)");
    if (num_designs < 1) throw std::runtime_error("--num-designs must be >= 1");
    if (seqs_per_design < 1) throw std::runtime_error("--seqs-per-design must be >= 1");
    if (recycles < 0) throw std::runtime_error("--recycles must be >= 0");
    if (temp < 0.0f) throw std::runtime_error("--temp must be >= 0");
    check_out_quiver_writable(out_qv);

    std::string mpnn_loops = !loops_override.empty()
        ? loops_override
        : (native_mode ? derive_mpnn_loops_from_design_spec(design_loops) : "H1,H2,H3,L1,L2,L3");
    auto forced_lengths = parse_forced_lengths_csv(forced_csv);

    auto t_start = std::chrono::high_resolution_clock::now();
    // All 3 engines loaded ONCE and resident on GPU in one process!
    RFdiffAbEngine rfdiff;
    rfdiff.load_weights(rfdiff_w, RFdiffConfig{}, fast_mode);
    ProteinMPNNEngine mpnn;
    mpnn.load_weights(mpnn_w);
    RF2AbEngine rf2;
    rf2.load_weights(rf2_w, RF2Config(), fast_mode);
    auto t_loaded = std::chrono::high_resolution_clock::now();

    AbPose ab_pose;
    AbDiffusionInit legacy_init;
    if (native_mode) {
        ab_pose.load_framework_hlt(framework_pdb);
        ab_pose.load_target_hlt(target_pdb);
    } else {
        legacy_init.L = L_legacy;
        auto expect_sz = [](const char* name, size_t got, size_t want) {
            if (got != want) {
                throw std::runtime_error(std::string("Legacy init file ") + name + " size mismatch: got " +
                                         std::to_string(got) + ", expected " + std::to_string(want));
            }
        };
        legacy_init.xyz_true_bb = read_raw_file<float>(init_dir + "/xyz_true_bb.f32");
        legacy_init.xyz_init_bb = read_raw_file<float>(init_dir + "/s50_xyz_in_bb.f32");
        legacy_init.seq_T_onehot = read_raw_file<float>(init_dir + "/s50_seq_onehot.f32");
        legacy_init.idx = read_raw_file<int32_t>(init_dir + "/s50_idx.i32");
        auto t1d50 = read_raw_file<float>(init_dir + "/s50_t1d.f32");
        legacy_init.alpha_t_init = read_raw_file<float>(init_dir + "/s50_alpha_t.f32");
        legacy_init.loop_mask = read_raw_file<uint8_t>(init_dir + "/loop_mask.u8");
        legacy_init.target_mask = read_raw_file<uint8_t>(init_dir + "/target_mask.u8");
        legacy_init.interchain_mask = read_raw_file<uint8_t>(init_dir + "/interchain_mask.u8");
        legacy_init.diffusion_mask = read_raw_file<uint8_t>(init_dir + "/diffusion_mask.u8");
        size_t Lu = static_cast<size_t>(L_legacy);
        expect_sz("xyz_true_bb.f32", legacy_init.xyz_true_bb.size(), Lu * 9);
        expect_sz("s50_xyz_in_bb.f32", legacy_init.xyz_init_bb.size(), Lu * 9);
        expect_sz("s50_seq_onehot.f32", legacy_init.seq_T_onehot.size(), Lu * 22);
        expect_sz("s50_idx.i32", legacy_init.idx.size(), Lu);
        expect_sz("s50_t1d.f32", t1d50.size(), Lu * 23);
        expect_sz("s50_alpha_t.f32", legacy_init.alpha_t_init.size(), Lu * 30);
        expect_sz("loop_mask.u8", legacy_init.loop_mask.size(), Lu);
        expect_sz("target_mask.u8", legacy_init.target_mask.size(), Lu);
        expect_sz("interchain_mask.u8", legacy_init.interchain_mask.size(), Lu * Lu);
        expect_sz("diffusion_mask.u8", legacy_init.diffusion_mask.size(), Lu);
        legacy_init.hotspots.assign(L_legacy, 0.0f);
        for (int i = 0; i < L_legacy; ++i) legacy_init.hotspots[i] = t1d50[i * 23 + 22];
        legacy_init.template_pose = parse_hlt_pdb(template_pdb);
        if (legacy_init.template_pose.length() != L_legacy) {
            throw std::runtime_error("Template PDB length " + std::to_string(legacy_init.template_pose.length()) +
                                     " != --L " + std::to_string(L_legacy));
        }
        // Center legacy template_pose (including target O) at target CA CoM to match centered gen_bb!
        double com[3] = {0.0, 0.0, 0.0};
        int cnt = 0;
        for (int i = 0; i < L_legacy; ++i) {
            if (legacy_init.diffusion_mask[i] && std::isfinite(legacy_init.template_pose.xyz[i][1][0])) {
                com[0] += legacy_init.template_pose.xyz[i][1][0];
                com[1] += legacy_init.template_pose.xyz[i][1][1];
                com[2] += legacy_init.template_pose.xyz[i][1][2];
                ++cnt;
            }
        }
        if (cnt > 0) {
            com[0] /= cnt; com[1] /= cnt; com[2] /= cnt;
            for (int i = 0; i < L_legacy; ++i) {
                for (int a = 0; a < 4; ++a) {
                    if (std::isfinite(legacy_init.template_pose.xyz[i][a][0])) {
                        legacy_init.template_pose.xyz[i][a][0] -= static_cast<float>(com[0]);
                        legacy_init.template_pose.xyz[i][a][1] -= static_cast<float>(com[1]);
                        legacy_init.template_pose.xyz[i][a][2] -= static_cast<float>(com[2]);
                    }
                }
            }
        }
    }

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = (temp <= 1e-5f);
    opts.omit_AAs[1] = 1.0f;
    opts.omit_AAs[20] = 1.0f;

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    ReverseDiffuserParams dparams;
    dparams.T = T;

    double feat_ms = 0.0, rfdiff_ms = 0.0, mpnn_ms = 0.0, rf2_ms = 0.0;
    std::vector<QuiverRecord> out_recs;
    std::vector<std::string> score_lines;

    for (int d = 0; d < num_designs; ++d) {
        AbDiffusionInit cur_init;
        if (native_mode) {
            auto tf0 = std::chrono::high_resolution_clock::now();
            cur_init = ab_pose.build_diffusion_init(
                design_loops, hotspots_csv, dparams, seed + static_cast<uint64_t>(d) * 1009ULL,
                forced_lengths.empty() ? nullptr : &forced_lengths);
            auto tf1 = std::chrono::high_resolution_clock::now();
            feat_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            std::string lstr;
            for (const auto& kv : cur_init.sampled_loop_lengths) {
                if (!lstr.empty()) lstr += ", ";
                lstr += kv.first + ":" + std::to_string(kv.second);
            }
            printf("[vprot-rfab] design %d: L=%d (binder=%d) loops=[%s]\n",
                   d, cur_init.L, cur_init.binderlen, lstr.c_str());
        } else {
            cur_init = legacy_init;
        }
        int L = cur_init.L;

        // Stage 1: RFdiffusion_Ab (resident GPU with whole-step CUDA Graph!)
        auto td0 = std::chrono::high_resolution_clock::now();
        std::vector<float> gen_bb;
        float rfdiff_plddt = 0.0f;
        rfdiff.sample_trajectory(
            cur_init.xyz_true_bb.data(), cur_init.xyz_init_bb.data(), cur_init.seq_T_onehot.data(),
            cur_init.idx.data(), cur_init.loop_mask.data(), cur_init.target_mask.data(),
            cur_init.interchain_mask.data(), cur_init.diffusion_mask.data(),
            cur_init.hotspots.data(), cur_init.alpha_t_init.data(), L, dparams,
            seed + static_cast<uint64_t>(d) * 1009ULL + 17ULL, use_graph,
            gen_bb, rfdiff_plddt);
        auto td1 = std::chrono::high_resolution_clock::now();
        rfdiff_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        // Populate in-memory BackbonePose directly (zero PDB write!)
        // Preserve native target carbonyl O coordinates from template_pose; reconstruct binder O
        BackbonePose des_pose = cur_init.template_pose;
        for (int i = 0; i < L; ++i) {
            for (int a = 0; a < 3; ++a) {
                des_pose.xyz[i][a] = {
                    gen_bb[i * 9 + a * 3 + 0],
                    gen_bb[i * 9 + a * 3 + 1],
                    gen_bb[i * 9 + a * 3 + 2],
                };
            }
        }
        reconstruct_carbonyl_o(des_pose);

        // Stage 2: ProteinMPNN (batched GPU)
        int B = seqs_per_design;
        std::vector<float> X, mask, cm1;
        std::vector<int32_t> res_idx, chain_lbl, S1;
        build_mpnn_features(des_pose, mpnn_loops, X, mask, res_idx, chain_lbl, S1, cm1);
        auto tm0 = std::chrono::high_resolution_clock::now();
        mpnn.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
        std::vector<int32_t> S_true(static_cast<size_t>(B) * L), order(static_cast<size_t>(B) * L);
        std::vector<float> cm(static_cast<size_t>(B) * L), uniforms(static_cast<size_t>(B) * L);
        for (int b = 0; b < B; ++b) {
            std::vector<std::pair<float, int32_t>> keys(L);
            for (int i = 0; i < L; ++i) {
                S_true[b * L + i] = S1[i];
                cm[b * L + i] = cm1[i];
                uniforms[b * L + i] = ud(rng);
                keys[i] = {(cm1[i] + 0.0001f) * std::fabs(nd(rng)), i};
            }
            std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int i = 0; i < L; ++i) order[b * L + i] = keys[i].second;
        }
        std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
        mpnn.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(), S_out.data(), nullptr);
        auto tm1 = std::chrono::high_resolution_clock::now();
        mpnn_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

        // Stage 3: RF2_Ab (resident GPU refolding & scoring)
        for (int b = 0; b < B; ++b) {
            std::vector<int32_t> seq_b(S_out.begin() + b * L, S_out.begin() + (b + 1) * L);
            auto tr0 = std::chrono::high_resolution_clock::now();
            auto rf2_buf = build_rf2_inputs_resident(des_pose, seq_b, seed + d * 10000 + b, rf2.stream());
            int best_cyc = 0;
            auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr, use_graph);
            auto tr1 = std::chrono::high_resolution_clock::now();
            rf2_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

            const auto& best = cyc_res[best_cyc];
            BackbonePose out_pose = des_pose;
            out_pose.seq_mpnn = seq_b;
            for (int p = 0; p < L; ++p) {
                int orig = rf2_buf.thl_order[p];
                for (int a = 0; a < 3; ++a) {
                    out_pose.xyz[orig][a] = {
                        best.xyz_bb[p * 9 + a * 3 + 0],
                        best.xyz_bb[p * 9 + a * 3 + 1],
                        best.xyz_bb[p * 9 + a * 3 + 2],
                    };
                }
            }
            reconstruct_carbonyl_o(out_pose, /*only_missing_or_antibody=*/false);
            std::string tag = "design_" + std::to_string(d) + "_seq_" + std::to_string(b);
            out_recs.push_back(QuiverRecord{tag, "", pose_to_pdblines(out_pose)});
            char sbuf[160];
            std::snprintf(sbuf, sizeof(sbuf), "rfdiff_plddt=%.4f|plddt=%.4f|i_pae=%.4f|best_cycle=%d",
                          rfdiff_plddt, best.mean_plddt, best.i_pae, best_cyc);
            score_lines.emplace_back(sbuf);
            printf("[vprot-rfab] %s: rfdiff_pLDDT=%.4f RF2_pLDDT=%.4f i_pAE=%.4f\n",
                   tag.c_str(), rfdiff_plddt, best.mean_plddt, best.i_pae);
        }
    }

    write_scored_quiver(out_qv, out_recs, score_lines);
    auto t_end = std::chrono::high_resolution_clock::now();
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t_loaded - t_start).count();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    printf("[vprot-rfab] Resident 3-Stage Pipeline (%s) complete: %zu scored designs -> %s\n"
           "  load=%.1fms | AbPose=%.2fms | RFdiffusion_Ab=%.1fms | ProteinMPNN=%.1fms | RF2_Ab=%.1fms | total=%.1fms | gpu_used=%.1f MiB (0 intermediate PDBs)\n",
           fast_mode ? "bf16-fast" : "fp32-exact", out_recs.size(), out_qv.c_str(),
           load_ms, feat_ms, rfdiff_ms, mpnn_ms, rf2_ms, total_ms, used_mib);
    return 0;
}

std::vector<std::string> split_pdb_text_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(pos));
            break;
        }
        std::string ln = text.substr(pos, nl - pos);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        lines.push_back(std::move(ln));
        pos = nl + 1;
    }
    return lines;
}

int run_serve(int argc, char** argv) {
    using namespace vprot::serve;
    std::string rfdiff_w, mpnn_w, rf2_w;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rfdiff-weights" && i + 1 < argc) rfdiff_w = argv[++i];
        else if (a == "--mpnn-weights" && i + 1 < argc) mpnn_w = argv[++i];
        else if (a == "--rf2-weights" && i + 1 < argc) rf2_w = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (rf2_w.empty()) {
        fprintf(stderr, "Usage: vprot-rfab serve --rf2-weights <rf2.cudw> [--rfdiff-weights <rfd.cudw> --mpnn-weights <mpnn.cudw>] [--fast|--exact]\n");
        return 1;
    }

    RF2AbEngine rf2;
    rf2.load_weights(rf2_w, RF2Config{}, fast_mode);
    RFdiffAbEngine rfdiff;
    bool has_rfdiff = !rfdiff_w.empty();
    if (has_rfdiff) rfdiff.load_weights(rfdiff_w, RFdiffConfig{}, fast_mode);
    ProteinMPNNEngine mpnn;
    bool has_mpnn = !mpnn_w.empty();
    if (has_mpnn) mpnn.load_weights(mpnn_w, MpnnConfig{});

    auto v2 = rf2.vmm_stats();
    emit_ready_banner("rfab", v2.vmm_active, v2.physical_mapped_bytes / (1024.0 * 1024.0),
                      std::string("\"has_rfdiff\":") + (has_rfdiff ? "true" : "false") +
                      ",\"has_mpnn\":" + (has_mpnn ? "true" : "false") +
                      ",\"mode\":" + json_escape(fast_mode ? "bf16-fast" : "fp32-exact"));

    uint64_t req_count = 0;
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            if (!emit_error_reply("", "Request line exceeds 64 MiB limit")) break;
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            JsonValue req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "design");

            if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            }
            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto s2 = rf2.vmm_stats();
                auto g2 = rf2.graph_stats();
                auto sd = has_rfdiff ? rfdiff.vmm_stats() : VmmStats{};
                auto gd = has_rfdiff ? rfdiff.graph_stats() : GraphPoolStats{};
                size_t mpnn_mapped = 0;
                if (has_mpnn) {
                    mpnn_mapped = mpnn.enc_vmm_stats().physical_mapped_bytes +
                                  mpnn.dec_vmm_stats().physical_mapped_bytes;
                }
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"rfab\",\"requests\":" << req_count
                    << ",\"vmm_active\":" << (s2.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":"
                    << fmt_double((s2.physical_mapped_bytes + sd.physical_mapped_bytes + mpnn_mapped) / (1024.0 * 1024.0), 2)
                    << ",\"rf2_graph_hits\":" << g2.hits
                    << ",\"rf2_graph_misses\":" << g2.misses
                    << ",\"rfdiff_graph_hits\":" << gd.hits
                    << ",\"rfdiff_graph_misses\":" << gd.misses
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "trim") {
                size_t reclaimed = rf2.trim_scratch();
                if (has_rfdiff) reclaimed += rfdiff.trim_scratch();
                if (has_mpnn) reclaimed += mpnn.trim_scratch();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "rf2" || op == "fold") {
                auto t0 = std::chrono::high_resolution_clock::now();
                std::string pdb_text = req.get_string("pdb", "");
                std::string pdb_path = req.get_string("pdb_path", "");
                std::string out_pdb = req.get_string("out_pdb", "");
                int recycles = req.get_int("recycles", 10);
                int seed = req.get_int("seed", 42);
                bool use_graph = req.get_bool("use_cuda_graph", true);
                bool return_pdb = req.get_bool("return_pdb", out_pdb.empty());
                if (recycles < 0 || recycles > 50) {
                    throw std::runtime_error("rf2 recycles must be in [0, 50]");
                }

                BackbonePose pose;
                if (!pdb_text.empty()) {
                    pose = parse_hlt_pdblines(split_pdb_text_lines(pdb_text), "inline");
                } else if (!pdb_path.empty()) {
                    pose = parse_hlt_pdb(pdb_path);
                } else {
                    throw std::runtime_error("rf2 op requires 'pdb' or 'pdb_path'");
                }
                int L = pose.length();
                if (L <= 0 || L > 2048) {
                    throw std::runtime_error("rf2 parsed PDB length L must be in [1, 2048] (got " + std::to_string(L) + ")");
                }
                auto rf2_buf = build_rf2_inputs_resident(pose, pose.seq_mpnn, seed, rf2.stream());
                int best_cyc = 0;
                auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr, use_graph);
                const auto& best = cyc_res[best_cyc];

                BackbonePose out_pose = pose;
                for (int p = 0; p < L; ++p) {
                    int orig = rf2_buf.thl_order[p];
                    for (int a = 0; a < 3; ++a) {
                        out_pose.xyz[orig][a] = {
                            best.xyz_bb[p * 9 + a * 3 + 0],
                            best.xyz_bb[p * 9 + a * 3 + 1],
                            best.xyz_bb[p * 9 + a * 3 + 2],
                        };
                    }
                }
                reconstruct_carbonyl_o(out_pose, false);
                auto lines = pose_to_pdblines(out_pose);
                std::ostringstream pdb_ss;
                for (const auto& l : lines) {
                    pdb_ss << l;
                    if (l.empty() || l.back() != '\n') pdb_ss << '\n';
                }
                std::string out_text = pdb_ss.str();
                if (!out_pdb.empty()) {
                    std::ofstream of(out_pdb);
                    if (!of || !(of << out_text)) throw std::runtime_error("Cannot write out_pdb: " + out_pdb);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                auto g2 = rf2.graph_stats();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"L\":" << L
                    << ",\"plddt\":" << fmt_double(best.mean_plddt, 5)
                    << ",\"i_pae\":" << fmt_double(best.i_pae, 5)
                    << ",\"best_cycle\":" << best_cyc
                    << ",\"elapsed_ms\":" << fmt_double(ms, 2)
                    << ",\"rf2_graph_hits\":" << g2.hits;
                if (!out_pdb.empty()) oss << ",\"out_pdb\":" << json_escape(out_pdb);
                if (return_pdb) oss << ",\"pdb\":" << json_escape(out_text);
                oss << "}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            if (op == "design") {
                if (!has_rfdiff || !has_mpnn) {
                    throw std::runtime_error("rfab serve was started without --rfdiff-weights / --mpnn-weights");
                }
                auto t0 = std::chrono::high_resolution_clock::now();
                std::string target_pdb = req.get_string("target", "");
                std::string framework_pdb = req.get_string("framework", "");
                std::string design_loops = req.get_string("design_loops", "");
                std::string hotspots_csv = req.get_string("hotspots", "");
                std::string forced_csv = req.get_string("forced_lengths", "");
                std::string out_qv = req.get_string("out_quiver", "");
                std::string omit_str = req.get_string("omit", "CX");
                int num_designs = req.get_int("num_designs", 1);
                int seqs_per_design = req.get_int("seqs_per_design", 1);
                int T = req.get_int("steps", 50);
                int recycles = req.get_int("recycles", 10);
                float temp = static_cast<float>(req.get_double("temp", 1e-6));
                int seed = req.get_int("seed", 42);
                bool use_graph = req.get_bool("use_cuda_graph", true);

                if (target_pdb.empty() || framework_pdb.empty() || design_loops.empty()) {
                    throw std::runtime_error("rfab design requires target, framework, and design_loops");
                }
                if (T < 15 || T > 200) throw std::runtime_error("rfab steps (T) must be in [15, 200]");
                if (recycles < 0 || recycles > 50) throw std::runtime_error("rfab recycles must be in [0, 50]");
                if (num_designs < 1 || num_designs > 256) throw std::runtime_error("rfab num_designs must be in [1, 256]");
                if (seqs_per_design < 1 || seqs_per_design > 64) throw std::runtime_error("rfab seqs_per_design must be in [1, 64]");
                if (!(temp >= 0.0f)) throw std::runtime_error("rfab temp must be >= 0");

                AbPose ab_pose;
                ab_pose.load_framework_hlt(framework_pdb);
                ab_pose.load_target_hlt(target_pdb);
                auto forced_lengths = parse_forced_lengths_csv(forced_csv);
                std::string mpnn_loops = derive_mpnn_loops_from_design_spec(design_loops);

                MpnnSampleOptions opts;
                opts.temperature = temp;
                opts.greedy = (temp <= 1e-5f);
                opts.omit_AAs[20] = 1.0f;
                for (char c : omit_str) {
                    int idx = aa1_to_mpnn(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                    if (idx >= 0 && idx < 21) opts.omit_AAs[idx] = 1.0f;
                }

                std::mt19937 rng(seed);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::uniform_real_distribution<float> ud(0.0f, 1.0f);
                ReverseDiffuserParams dparams;
                dparams.T = T;

                std::vector<QuiverRecord> out_recs;
                std::vector<std::string> score_lines;
                std::ostringstream cands_json;
                cands_json << "[";
                bool first_cand = true;
                double rfdiff_ms = 0.0, mpnn_ms = 0.0, rf2_ms = 0.0;

                for (int d = 0; d < num_designs; ++d) {
                    AbDiffusionInit init = ab_pose.build_diffusion_init(
                        design_loops, hotspots_csv, dparams,
                        static_cast<uint64_t>(seed) + static_cast<uint64_t>(d) * 7919ULL,
                        forced_lengths.empty() ? nullptr : &forced_lengths);
                    int L = init.L;
                    std::vector<float> gen_bb;
                    float rfdiff_plddt = 0.0f;
                    auto td0 = std::chrono::high_resolution_clock::now();
                    rfdiff.sample_trajectory(
                        init.xyz_true_bb.data(), init.xyz_init_bb.data(), init.seq_T_onehot.data(),
                        init.idx.data(), init.loop_mask.data(), init.target_mask.data(),
                        init.interchain_mask.data(), init.diffusion_mask.data(),
                        init.hotspots.data(), init.alpha_t_init.data(), L,
                        dparams, static_cast<uint64_t>(seed) + d * 1009ULL, use_graph,
                        gen_bb, rfdiff_plddt);
                    auto td1 = std::chrono::high_resolution_clock::now();
                    rfdiff_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

                    BackbonePose des_pose = init.template_pose;
                    for (int i = 0; i < L; ++i) {
                        for (int a = 0; a < 3; ++a) {
                            des_pose.xyz[i][a] = {
                                gen_bb[i * 9 + a * 3 + 0],
                                gen_bb[i * 9 + a * 3 + 1],
                                gen_bb[i * 9 + a * 3 + 2],
                            };
                        }
                    }
                    reconstruct_carbonyl_o(des_pose);

                    int B = seqs_per_design;
                    std::vector<float> X, mask, cm1;
                    std::vector<int32_t> res_idx, chain_lbl, S1;
                    build_mpnn_features(des_pose, mpnn_loops, X, mask, res_idx, chain_lbl, S1, cm1);
                    auto tm0 = std::chrono::high_resolution_clock::now();
                    mpnn.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
                    std::vector<int32_t> S_true(static_cast<size_t>(B) * L), order(static_cast<size_t>(B) * L);
                    std::vector<float> cm(static_cast<size_t>(B) * L), uniforms(static_cast<size_t>(B) * L);
                    for (int b = 0; b < B; ++b) {
                        std::vector<std::pair<float, int32_t>> keys(L);
                        for (int i = 0; i < L; ++i) {
                            S_true[b * L + i] = S1[i];
                            cm[b * L + i] = cm1[i];
                            uniforms[b * L + i] = ud(rng);
                            keys[i] = {(cm1[i] + 0.0001f) * std::fabs(nd(rng)), i};
                        }
                        std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                        for (int i = 0; i < L; ++i) order[b * L + i] = keys[i].second;
                    }
                    std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
                    mpnn.sample_batched(B, S_true.data(), cm.data(), order.data(), opts,
                                        opts.greedy ? nullptr : uniforms.data(), S_out.data(), nullptr);
                    auto tm1 = std::chrono::high_resolution_clock::now();
                    mpnn_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();

                    for (int b = 0; b < B; ++b) {
                        std::vector<int32_t> seq_b(S_out.begin() + b * L, S_out.begin() + (b + 1) * L);
                        auto tr0 = std::chrono::high_resolution_clock::now();
                        auto rf2_buf = build_rf2_inputs_resident(des_pose, seq_b, seed + d * 10000 + b, rf2.stream());
                        int best_cyc = 0;
                        auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr, use_graph);
                        auto tr1 = std::chrono::high_resolution_clock::now();
                        rf2_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();

                        const auto& best = cyc_res[best_cyc];
                        BackbonePose out_pose = des_pose;
                        out_pose.seq_mpnn = seq_b;
                        for (int p = 0; p < L; ++p) {
                            int orig = rf2_buf.thl_order[p];
                            for (int a = 0; a < 3; ++a) {
                                out_pose.xyz[orig][a] = {
                                    best.xyz_bb[p * 9 + a * 3 + 0],
                                    best.xyz_bb[p * 9 + a * 3 + 1],
                                    best.xyz_bb[p * 9 + a * 3 + 2],
                                };
                            }
                        }
                        reconstruct_carbonyl_o(out_pose, false);
                        std::string tag = "design_" + std::to_string(d) + "_seq_" + std::to_string(b);
                        out_recs.push_back(QuiverRecord{tag, "", pose_to_pdblines(out_pose)});
                        char sbuf[160];
                        std::snprintf(sbuf, sizeof(sbuf), "rfdiff_plddt=%.4f|plddt=%.4f|i_pae=%.4f|best_cycle=%d",
                                      rfdiff_plddt, best.mean_plddt, best.i_pae, best_cyc);
                        score_lines.emplace_back(sbuf);

                        std::string ab_seq;
                        for (int i = 0; i < L; ++i) {
                            if (out_pose.chain[i] != 'T') ab_seq.push_back(MPNN_ALPHABET[seq_b[i]]);
                        }
                        if (!first_cand) cands_json << ",";
                        first_cand = false;
                        cands_json << "{\"tag\":" << json_escape(tag)
                                   << ",\"L\":" << L
                                   << ",\"sequence\":" << json_escape(ab_seq)
                                   << ",\"rfdiff_plddt\":" << fmt_double(rfdiff_plddt, 4)
                                   << ",\"plddt\":" << fmt_double(best.mean_plddt, 4)
                                   << ",\"i_pae\":" << fmt_double(best.i_pae, 4)
                                   << ",\"best_cycle\":" << best_cyc << "}";
                    }
                }
                cands_json << "]";
                if (!out_qv.empty()) {
                    write_scored_quiver(out_qv, out_recs, score_lines);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                auto g2 = rf2.graph_stats();
                auto gd = rfdiff.graph_stats();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"num_candidates\":" << out_recs.size()
                    << ",\"out_quiver\":" << json_escape(out_qv)
                    << ",\"timing_ms\":{\"rfdiff\":" << fmt_double(rfdiff_ms, 2)
                    << ",\"mpnn\":" << fmt_double(mpnn_ms, 2)
                    << ",\"rf2\":" << fmt_double(rf2_ms, 2)
                    << ",\"total\":" << fmt_double(total_ms, 2) << "}"
                    << ",\"elapsed_ms\":" << fmt_double(total_ms, 2)
                    << ",\"rf2_graph_hits\":" << g2.hits
                    << ",\"rfdiff_graph_hits\":" << gd.hits
                    << ",\"candidates\":" << cands_json.str() << "}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for rfab daemon: " + op);
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = (argc >= 2) ? argv[1] : "";
        if (cmd == "run-mpnn-rf2") return run_mpnn_rf2(argc, argv);
        if (cmd == "run-all") return run_all(argc, argv);
        if (cmd == "featurize-verify") return run_featurize_verify(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        fprintf(stderr,
                "vprot-rfab: Resident single-process zero-DGL RFantibody pipeline\n"
                "Subcommands:\n"
                "  run-all           Full 3-stage AbPose -> RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab -> .qv\n"
                "  run-mpnn-rf2      Resident 2-stage ProteinMPNN -> RF2_Ab -> .qv\n"
                "  featurize-verify  CPU-only native AbPose featurizer verification dump\n"
                "  serve             Persistent resident JSON-over-stdio RFantibody / RF2 daemon\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
