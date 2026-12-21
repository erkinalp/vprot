#pragma once

#include "pdb_quiver.hpp"
#include "rfdiff_engine.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudesign {
namespace rfantibody {

inline int aa3_to_rf(const std::string& aa3) {
    static const std::unordered_map<std::string, int> kMap = {
        {"ALA", 0},  {"ARG", 1},  {"ASN", 2},  {"ASP", 3},  {"CYS", 4},
        {"GLN", 5},  {"GLU", 6},  {"GLY", 7},  {"HIS", 8},  {"ILE", 9},
        {"LEU", 10}, {"LYS", 11}, {"MET", 12}, {"MSE", 12}, {"PHE", 13}, {"PRO", 14},
        {"SER", 15}, {"THR", 16}, {"TRP", 17}, {"TYR", 18}, {"VAL", 19},
        {"UNK", 20}, {"GAP", 20}, {"MAS", 21},
    };
    auto it = kMap.find(aa3);
    return (it != kMap.end()) ? it->second : 20;
}

inline int rf_to_mpnn_aa(int rf_idx) {
    static const char* kRf = "ARNDCQEGHILKMFPSTWYVXX";
    if (rf_idx < 0 || rf_idx >= 22) return 20;
    return aa1_to_mpnn(kRf[rf_idx]);
}

constexpr int kNumCdrLoops = 6;
inline const char* kCdrLoopNames[kNumCdrLoops] = {"L1", "L2", "L3", "H1", "H2", "H3"};

inline int cdr_loop_index(const std::string& name) {
    std::string up = name;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    for (int i = 0; i < kNumCdrLoops; ++i) {
        if (up == kCdrLoopNames[i]) return i;
    }
    return -1;
}

struct AbChain {
    std::vector<std::array<std::array<float, 3>, 3>> xyz_bb; // [n, 3, 3] (N, CA, C)
    std::vector<std::array<float, 3>> xyz_o;                 // [n, 3] (O, may be NaN)
    std::vector<int32_t> seq_rf;                             // [n] (0..21)
    std::vector<char> pdb_chain;                             // [n] original PDB chain char
    std::vector<int> pdb_resnum;                             // [n] integer residue number
    std::array<std::vector<uint8_t>, kNumCdrLoops> loop_masks;

    int length() const { return static_cast<int>(seq_rf.size()); }
    bool empty() const { return seq_rf.empty(); }
};

struct AbDiffusionInit {
    int L = 0;
    int binderlen = 0;
    std::vector<float> xyz_true_bb;       // [L, 3, 3] centered at target CA CoM
    std::vector<float> xyz_init_bb;       // [L, 3, 3] forward-diffused x_T
    std::vector<int32_t> seq_true_rf;     // [L] (0..21)
    std::vector<float> seq_T_onehot;      // [L, 22] (CDR loops masked to 21)
    std::vector<int32_t> idx;             // [L] (0..binderlen-1, then +200 for target)
    std::vector<uint8_t> loop_mask;       // [L]
    std::vector<uint8_t> target_mask;     // [L]
    std::vector<uint8_t> diffusion_mask;  // [L] (1 = fixed target, 0 = diffused binder)
    std::vector<uint8_t> interchain_mask; // [L, L]
    std::vector<float> hotspots;          // [L]
    std::vector<float> t1d_init;          // [L, 23] (at t=T, timestep=0)
    std::vector<float> alpha_t_init;      // [L, 30] (exact match to rfdiffusion util.get_torsions)
    BackbonePose template_pose;           // HLT BackbonePose with updated CDR 1-indexed labels
    std::map<std::string, int> sampled_loop_lengths;
};

namespace detail {

struct ParsedHltRaw {
    std::vector<std::array<std::array<float, 3>, 3>> xyz_bb;
    std::vector<std::array<float, 3>> xyz_o;
    std::vector<int32_t> seq_rf;
    std::vector<char> pdb_chain;
    std::vector<int> pdb_resnum;
    std::array<std::vector<uint8_t>, kNumCdrLoops> loop_masks;
};

inline ParsedHltRaw parse_rfdiff_hlt_pdb(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("AbPose: failed to open PDB: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) lines.push_back(line);

    struct Key {
        char ch;
        int resno;
        char icode;
        bool operator<(const Key& o) const {
            if (ch != o.ch) return ch < o.ch;
            if (resno != o.resno) return resno < o.resno;
            return icode < o.icode;
        }
    };

    ParsedHltRaw raw;
    std::map<Key, int> lookup;
    float nanv = std::numeric_limits<float>::quiet_NaN();

    // Pass 1: collect residues by CA atoms (matching HLT_pdb_parser, handling altlocs & icodes)
    for (const auto& l : lines) {
        if (l.size() < 54 || l.compare(0, 4, "ATOM") != 0) continue;
        char alt = l[16];
        if (alt != ' ' && alt != 'A') continue;
        std::string aname = l.substr(12, 4);
        aname.erase(0, aname.find_first_not_of(' '));
        aname.erase(aname.find_last_not_of(' ') + 1);
        if (aname != "CA") continue;

        char ch = l[21];
        int resno = std::stoi(l.substr(22, 4));
        char icode = l[26];
        std::string aa3 = l.substr(17, 3);
        Key k{ch, resno, icode};
        if (lookup.count(k)) continue;
        int id = static_cast<int>(raw.seq_rf.size());
        lookup[k] = id;

        raw.seq_rf.push_back(aa3_to_rf(aa3));
        raw.pdb_chain.push_back(ch);
        raw.pdb_resnum.push_back(resno);
        raw.xyz_bb.push_back({{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}});
        raw.xyz_o.push_back({nanv, nanv, nanv});
    }

    int n = static_cast<int>(raw.seq_rf.size());
    for (int c = 0; c < kNumCdrLoops; ++c) raw.loop_masks[c].assign(n, 0);

    // Pass 2: fill N, CA, C, O coordinates and parse REMARK PDBinfo-LABEL
    for (const auto& l : lines) {
        // Parse REMARK PDBinfo-LABEL lines (handles both fixed columns and arbitrary spacing)
        if (l.rfind("REMARK PDBinfo-LABEL:", 0) == 0) {
            std::istringstream iss(l.substr(21));
            int resi1 = 0;
            std::string lp;
            if (iss >> resi1 >> lp) {
                int lidx = cdr_loop_index(lp);
                int resi0 = resi1 - 1;
                if (lidx >= 0 && resi0 >= 0 && resi0 < n) raw.loop_masks[lidx][resi0] = 1;
            }
            continue;
        }
        if (l.size() < 54 || l.compare(0, 4, "ATOM") != 0) continue;
        char alt = l[16];
        if (alt != ' ' && alt != 'A') continue;
        std::string aname = l.substr(12, 4);
        aname.erase(0, aname.find_first_not_of(' '));
        aname.erase(aname.find_last_not_of(' ') + 1);
        int aidx = -1;
        if (aname == "N") aidx = 0;
        else if (aname == "CA") aidx = 1;
        else if (aname == "C") aidx = 2;
        else if (aname == "O") aidx = 3;
        else continue;

        char ch = l[21];
        int resno = std::stoi(l.substr(22, 4));
        char icode = l[26];
        auto it = lookup.find(Key{ch, resno, icode});
        if (it == lookup.end()) continue;
        float x = std::stof(l.substr(30, 8));
        float y = std::stof(l.substr(38, 8));
        float z = std::stof(l.substr(46, 8));
        if (aidx < 3) raw.xyz_bb[it->second][aidx] = {x, y, z};
        else raw.xyz_o[it->second] = {x, y, z};
    }
    return raw;
}

inline AbChain filter_chain(const ParsedHltRaw& raw, char ch, bool take_all = false) {
    AbChain out;
    int n = static_cast<int>(raw.seq_rf.size());
    for (int i = 0; i < n; ++i) {
        if (!take_all && raw.pdb_chain[i] != ch) continue;
        out.xyz_bb.push_back(raw.xyz_bb[i]);
        out.xyz_o.push_back(raw.xyz_o[i]);
        out.seq_rf.push_back(raw.seq_rf[i]);
        out.pdb_chain.push_back(raw.pdb_chain[i]);
        out.pdb_resnum.push_back(raw.pdb_resnum[i]);
        for (int c = 0; c < kNumCdrLoops; ++c) {
            out.loop_masks[c].push_back(raw.loop_masks[c][i]);
        }
    }
    return out;
}

inline void append_chain_slice(AbChain& dst, const AbChain& src, int start, int end) {
    for (int i = start; i < end; ++i) {
        dst.xyz_bb.push_back(src.xyz_bb[i]);
        dst.xyz_o.push_back(src.xyz_o[i]);
        dst.seq_rf.push_back(src.seq_rf[i]);
        dst.pdb_chain.push_back(src.pdb_chain[i]);
        dst.pdb_resnum.push_back(src.pdb_resnum[i]);
        for (int c = 0; c < kNumCdrLoops; ++c) {
            dst.loop_masks[c].push_back(src.loop_masks[c][i]);
        }
    }
}

inline void append_expanded_loop(AbChain& dst, const AbChain& src, int loop_c,
                                 int orig_start, int orig_len, int extra_len,
                                 std::mt19937_64& rng) {
    // Matches AbPose.expand_loop (ab_pose.py:422-459) & chemical.py:INIT_CRDS[:3]
    constexpr float kInitCrds[3][3] = {
        {-0.5272f, 1.3593f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {1.5233f, 0.0f, 0.0f},
    };
    std::uniform_real_distribution<float> u05(0.0f, 5.0f);
    float nanv = std::numeric_limits<float>::quiet_NaN();
    for (int k = 0; k < extra_len; ++k) {
        float ox = u05(rng), oy = u05(rng), oz = u05(rng);
        std::array<std::array<float, 3>, 3> bb;
        for (int a = 0; a < 3; ++a) {
            bb[a] = {kInitCrds[a][0] + ox, kInitCrds[a][1] + oy, kInitCrds[a][2] + oz};
        }
        dst.xyz_bb.push_back(bb);
        dst.xyz_o.push_back({nanv, nanv, nanv});
        dst.seq_rf.push_back(21);
        dst.pdb_chain.push_back('Z');
        dst.pdb_resnum.push_back(0);
        for (int c = 0; c < kNumCdrLoops; ++c) {
            dst.loop_masks[c].push_back(c == loop_c ? 1 : 0);
        }
    }
    append_chain_slice(dst, src, orig_start, orig_start + orig_len);
}

inline AbChain adjust_chain_loops(const AbChain& src,
                                  const std::array<int, 3>& loop_indices,
                                  const std::map<std::string, int>& sampled_lengths,
                                  std::mt19937_64& rng) {
    AbChain out;
    int n = src.length();
    bool handled[3] = {false, false, false};
    int seg_start = 0;
    int idx = 0;
    while (idx < n) {
        int match_li = -1;
        for (int k = 0; k < 3; ++k) {
            if (!handled[k] && src.loop_masks[loop_indices[k]][idx]) {
                match_li = k;
                break;
            }
        }
        if (match_li >= 0) {
            int lc = loop_indices[match_li];
            std::string lname = kCdrLoopNames[lc];
            // Dump preceding framework segment
            append_chain_slice(out, src, seg_start, idx);

            // Count residues in this contiguous loop segment
            int og_len = 0;
            while (idx + og_len < n && src.loop_masks[lc][idx + og_len]) ++og_len;

            auto it = sampled_lengths.find(lname);
            if (it == sampled_lengths.end() || it->second == og_len) {
                append_chain_slice(out, src, idx, idx + og_len);
            } else if (it->second < og_len) {
                // Shrink from N-terminus (matches ab_pose.py:515)
                int diff = og_len - it->second;
                append_chain_slice(out, src, idx + diff, idx + og_len);
            } else {
                // Expand at N-terminus (matches ab_pose.py:528)
                int diff = it->second - og_len;
                append_expanded_loop(out, src, lc, idx, og_len, diff, rng);
            }
            idx += og_len;
            handled[match_li] = true;
            seg_start = idx;
        } else {
            ++idx;
        }
    }
    if (seg_start < n) append_chain_slice(out, src, seg_start, n);
    return out;
}

inline void compute_th_dih_cos_sin(const double a[3], const double b[3],
                                   const double c[3], const double d[3],
                                   float& out_cos, float& out_sin) {
    // Exact match to rfdiffusion/util.py:th_dih
    double x0[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    double x1[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
    double x2[3] = {d[0] - c[0], d[1] - c[1], d[2] - c[2]};

    auto norm3 = [](const double v[3]) {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-8);
    };
    auto dot3 = [](const double u[3], const double v[3]) {
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    };
    auto cross3 = [](const double u[3], const double v[3], double o[3]) {
        o[0] = u[1] * v[2] - u[2] * v[1];
        o[1] = u[2] * v[0] - u[0] * v[2];
        o[2] = u[0] * v[1] - u[1] * v[0];
    };

    double nx1 = norm3(x1);
    double u1[3] = {x1[0] / nx1, x1[1] / nx1, x1[2] / nx1};
    double d01 = dot3(x0, u1);
    double d21 = dot3(x2, u1);
    double v[3] = {x0[0] - d01 * u1[0], x0[1] - d01 * u1[1], x0[2] - d01 * u1[2]};
    double w[3] = {x2[0] - d21 * u1[0], x2[1] - d21 * u1[1], x2[2] - d21 * u1[2]};
    double nv = norm3(v), nw = norm3(w);
    double vn[3] = {v[0] / nv, v[1] / nv, v[2] / nv};
    double wn[3] = {w[0] / nw, w[1] / nw, w[2] / nw};
    double cs = dot3(vn, wn);
    double cr[3];
    cross3(u1, vn, cr);
    double sn = dot3(cr, wn);
    out_cos = static_cast<float>(cs);
    out_sin = static_cast<float>(sn);
}

// Compute exact RFdiffusion alpha_t [L, 30] matching ab_util.py:569-575 + util.py:get_torsions
// when sidechains & O are masked to NaN (motif_sidechain_input=False)
inline void compute_rfdiff_alpha_t_host(const float* xyz_bb,     // [L, 3, 3]
                                        const float* t1d_pre,    // [L, 23] (before apply_templating_scheme)
                                        int L,
                                        std::vector<float>& alpha_t) {
    alpha_t.assign(L * 30, 0.0f);

    // Idealize N and C matching util.py:155-159
    std::vector<double> id_xyz(L * 9, 0.0);
    for (int i = 0; i < L; ++i) {
        const float* x = xyz_bb + i * 9;
        double nx = x[0], ny = x[1], nz = x[2];
        double cax = x[3], cay = x[4], caz = x[5];
        double cx = x[6], cy = x[7], cz = x[8];

        double v1[3] = {cx - cax, cy - cay, cz - caz};
        double v2[3] = {nx - cax, ny - cay, nz - caz};
        double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]) + 1e-8;
        double e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
        double d12 = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
        double u2[3] = {v2[0] - d12 * e1[0], v2[1] - d12 * e1[1], v2[2] - d12 * e1[2]};
        double n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) + 1e-8;
        double e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};

        constexpr double Nx = -0.5272, Ny = 1.3593, Cx = 1.5233;
        id_xyz[i * 9 + 0] = e1[0] * Nx + e2[0] * Ny + cax;
        id_xyz[i * 9 + 1] = e1[1] * Nx + e2[1] * Ny + cay;
        id_xyz[i * 9 + 2] = e1[2] * Nx + e2[2] * Ny + caz;
        id_xyz[i * 9 + 3] = cax;
        id_xyz[i * 9 + 4] = cay;
        id_xyz[i * 9 + 5] = caz;
        id_xyz[i * 9 + 6] = e1[0] * Cx + cax;
        id_xyz[i * 9 + 7] = e1[1] * Cx + cay;
        id_xyz[i * 9 + 8] = e1[2] * Cx + caz;
    }

    // Exact chi count table for RF AA 0..21 (ARNDCQEGHILKMFPSTWYVXM)
    static constexpr int kNumChi[22] = {
        0, 4, 2, 2, 2, 3, 3, 0, 3, 2, 2, 4, 3, 2, 3, 2, 2, 2, 3, 1, 0, 0
    };

    for (int i = 0; i < L; ++i) {
        // seq_tmp = t1d[..., :-1].argmax(dim=-1) (ab_util.py:569)
        int aa = 0;
        float best = t1d_pre[i * 23 + 0];
        for (int c = 1; c < 22; ++c) {
            if (t1d_pre[i * 23 + c] > best) {
                best = t1d_pre[i * 23 + c];
                aa = c;
            }
        }
        float* row = alpha_t.data() + i * 30;

        // Torsion 0: omega[i] = th_dih(CA_i, C_i, N_{i+1}, CA_{i+1}) for i < L-1
        if (i + 1 < L) {
            float cs, sn;
            compute_th_dih_cos_sin(&id_xyz[i * 9 + 3], &id_xyz[i * 9 + 6],
                                   &id_xyz[(i + 1) * 9 + 0], &id_xyz[(i + 1) * 9 + 3], cs, sn);
            row[0] = cs; row[1] = sn; row[2] = 1.0f;
        } else {
            row[0] = 1.0f; row[1] = 0.0f; row[2] = 0.0f;
        }

        // Torsion 1: phi[i] = th_dih(C_{i-1}, N_i, CA_i, C_i) for i > 0
        if (i > 0) {
            float cs, sn;
            compute_th_dih_cos_sin(&id_xyz[(i - 1) * 9 + 6], &id_xyz[i * 9 + 0],
                                   &id_xyz[i * 9 + 3], &id_xyz[i * 9 + 6], cs, sn);
            row[3] = cs; row[4] = sn; row[5] = 1.0f;
        } else {
            row[3] = 1.0f; row[4] = 0.0f; row[5] = 0.0f;
        }

        // Torsion 2: psi (all O masked to NaN -> constant (1, 0, 1))
        row[6] = 1.0f; row[7] = 0.0f; row[8] = 1.0f;

        // Torsions 3..6: chi1..chi4 (sidechains masked to NaN -> (1, 0, 1) if present for AA)
        int nc = (aa >= 0 && aa < 22) ? kNumChi[aa] : 0;
        for (int k = 0; k < 4; ++k) {
            if (k < nc) {
                row[(3 + k) * 3 + 0] = 1.0f;
                row[(3 + k) * 3 + 1] = 0.0f;
                row[(3 + k) * 3 + 2] = 1.0f;
            }
        }
        // Torsions 7, 8: CB bend & twist ((1, 0, aa != GLY))
        float cb_mask = (aa == 7) ? 0.0f : 1.0f;
        row[7 * 3 + 0] = 1.0f; row[7 * 3 + 1] = 0.0f; row[7 * 3 + 2] = cb_mask;
        row[8 * 3 + 0] = 1.0f; row[8 * 3 + 1] = 0.0f; row[8 * 3 + 2] = cb_mask;
        // Torsion 9: CG ((1, 0, nc > 0))
        row[9 * 3 + 0] = 1.0f; row[9 * 3 + 1] = 0.0f; row[9 * 3 + 2] = (nc > 0) ? 1.0f : 0.0f;
    }
}

// Forward diffuse backbone coordinates for t=1..T matching EuclideanDiffuser + IGSO3 (uniform SO(3) at T)
inline void forward_diffuse_bb_host(const float* xyz_centered,    // [L, 3, 3]
                                    const uint8_t* diffusion_mask, // [L] (1=fixed, 0=diffused)
                                    int L,
                                    const ReverseDiffuserParams& params,
                                    std::mt19937_64& rng,
                                    std::vector<float>& xyz_T) {
    int T = params.T;
    double b0 = params.b_0 * (200.0 / T);
    double bT = params.b_T * (200.0 / T);
    std::vector<double> beta(T);
    for (int i = 0; i < T; ++i) {
        beta[i] = b0 + (bT - b0) * (T > 1 ? static_cast<double>(i) / (T - 1) : 0.0);
    }

    std::normal_distribution<double> norm01(0.0, 1.0);
    xyz_T.resize(L * 9);

    for (int i = 0; i < L; ++i) {
        const float* x0 = xyz_centered + i * 9;
        float* xo = xyz_T.data() + i * 9;
        if (diffusion_mask[i]) {
            for (int k = 0; k < 9; ++k) xo[k] = x0[k];
            continue;
        }

        // Recursive Euclidean forward kernel matching EuclideanDiffuser.apply_kernel_recursive
        double ca[3] = {x0[3] * params.crd_scale, x0[4] * params.crd_scale, x0[5] * params.crd_scale};
        for (int t = 0; t < T; ++t) {
            double s1 = std::sqrt(1.0 - beta[t]);
            double s2 = std::sqrt(beta[t]);
            for (int c = 0; c < 3; ++c) ca[c] = s1 * ca[c] + s2 * norm01(rng);
        }
        double ca_final[3] = {ca[0] / params.crd_scale, ca[1] / params.crd_scale, ca[2] / params.crd_scale};

        // Random Haar-uniform SO(3) rotation via normalized 4D Gaussian quaternion (at T=50, sigma_T ~ 2.0 -> near-uniform SO(3))
        double q[4] = {norm01(rng), norm01(rng), norm01(rng), norm01(rng)};
        double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + 1e-12;
        for (int k = 0; k < 4; ++k) q[k] /= qn;
        double w = q[0], x = q[1], y = q[2], z = q[3];
        double R[3][3] = {
            {1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)},
            {2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
            {2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)},
        };

        for (int a = 0; a < 3; ++a) {
            double lx = x0[a * 3 + 0] - x0[3];
            double ly = x0[a * 3 + 1] - x0[4];
            double lz = x0[a * 3 + 2] - x0[5];
            xo[a * 3 + 0] = static_cast<float>(R[0][0] * lx + R[0][1] * ly + R[0][2] * lz + ca_final[0]);
            xo[a * 3 + 1] = static_cast<float>(R[1][0] * lx + R[1][1] * ly + R[1][2] * lz + ca_final[1]);
            xo[a * 3 + 2] = static_cast<float>(R[2][0] * lx + R[2][1] * ly + R[2][2] * lz + ca_final[2]);
        }
    }
}

} // namespace detail

inline void compute_rfdiff_alpha_t_from_seq(const float* xyz_bb,       // [L, 3, 3]
                                            const float* seq_T_onehot, // [L, 22]
                                            int L,
                                            std::vector<float>& alpha_t) {
    std::vector<float> t1d_pre(L * 23, 0.0f);
    for (int i = 0; i < L; ++i) {
        for (int c = 0; c < 20; ++c) t1d_pre[i * 23 + c] = seq_T_onehot[i * 22 + c];
        t1d_pre[i * 23 + 20] = seq_T_onehot[i * 22 + 21];
    }
    detail::compute_rfdiff_alpha_t_host(xyz_bb, t1d_pre.data(), L, alpha_t);
}

class AbPose {
public:
    AbChain H, L, T;

    bool has_H() const { return !H.empty(); }
    bool has_L() const { return !L.empty(); }
    bool has_T() const { return !T.empty(); }
    int binder_len() const { return H.length() + L.length(); }
    int length() const { return H.length() + L.length() + T.length(); }

    void load_framework_hlt(const std::string& pdb_path) {
        auto raw = detail::parse_rfdiff_hlt_pdb(pdb_path);
        H = detail::filter_chain(raw, 'H');
        L = detail::filter_chain(raw, 'L');
        if (!has_H() && !has_L()) {
            throw std::runtime_error("AbPose: no H or L chain found in framework PDB: " + pdb_path);
        }
    }

    void load_target_hlt(const std::string& pdb_path) {
        auto raw = detail::parse_rfdiff_hlt_pdb(pdb_path);
        T = detail::filter_chain(raw, 'T', /*take_all=*/true);
        if (!has_T()) {
            throw std::runtime_error("AbPose: empty target PDB: " + pdb_path);
        }
        // Clear any accidental CDR remarks on target (matches upstream target_from_HLT assertion)
        for (int c = 0; c < kNumCdrLoops; ++c) {
            std::fill(T.loop_masks[c].begin(), T.loop_masks[c].end(), 0);
        }
    }

    void load_complex_hlt(const std::string& pdb_path) {
        auto raw = detail::parse_rfdiff_hlt_pdb(pdb_path);
        H = detail::filter_chain(raw, 'H');
        L = detail::filter_chain(raw, 'L');
        T = detail::filter_chain(raw, 'T');
    }

    static std::map<std::string, std::string> parse_design_loops_spec(const std::string& csv) {
        std::map<std::string, std::string> out;
        std::stringstream ss(csv);
        std::string item;
        auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string();
            size_t b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
        };
        while (std::getline(ss, item, ',')) {
            size_t pos = item.find(':');
            if (pos == std::string::npos) continue;
            std::string lp = trim(item.substr(0, pos));
            std::string spec = trim(item.substr(pos + 1));
            for (char& c : lp) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            if (cdr_loop_index(lp) >= 0) out[lp] = spec;
        }
        return out;
    }

    std::map<std::string, int> adjust_loop_lengths(
        const std::string& design_loops_csv,
        std::mt19937_64& rng,
        const std::map<std::string, int>* forced_lengths = nullptr) {
        auto spec_map = parse_design_loops_spec(design_loops_csv);
        std::map<std::string, int> sampled;

        auto trim_str = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string();
            size_t b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
        };

        for (const auto& kv : spec_map) {
            const std::string& lp = kv.first;
            const std::string& spec = kv.second;
            if (lp[0] == 'L' && !has_L()) continue;
            if (lp[0] == 'H' && !has_H()) continue;

            // Verify the requested loop is actually annotated on this chain
            int lc = cdr_loop_index(lp);
            const AbChain& ch = (lp[0] == 'H') ? H : L;
            int og_len = 0;
            if (lc >= 0) {
                for (uint8_t m : ch.loop_masks[lc]) og_len += m;
            }
            if (og_len == 0) {
                throw std::runtime_error("AbPose: requested design loop '" + lp +
                                         "' has 0 annotated REMARK PDBinfo-LABEL residues on chain " + lp.substr(0, 1));
            }

            if (forced_lengths && forced_lengths->count(lp)) {
                int flen = forced_lengths->at(lp);
                if (flen < 1) {
                    throw std::runtime_error("AbPose: forced loop length for " + lp + " must be >= 1");
                }
                sampled[lp] = flen;
                continue;
            }
            if (spec.empty()) continue;

            std::vector<int> choices;
            std::stringstream ss(spec);
            std::string tok;
            while (std::getline(ss, tok, '|')) {
                tok = trim_str(tok);
                if (tok.empty()) continue;
                size_t dash = tok.find('-');
                if (dash == 0) {
                    throw std::runtime_error("AbPose: invalid negative loop length in '" + lp + ":" + spec + "'");
                }
                if (dash != std::string::npos) {
                    int lo = std::stoi(trim_str(tok.substr(0, dash)));
                    int hi = std::stoi(trim_str(tok.substr(dash + 1)));
                    if (lo < 1 || hi < lo) {
                        throw std::runtime_error("AbPose: invalid loop length range in '" + lp + ":" + spec + "'");
                    }
                    for (int v = lo; v <= hi; ++v) choices.push_back(v);
                } else {
                    int v = std::stoi(tok);
                    if (v < 1) {
                        throw std::runtime_error("AbPose: loop length must be >= 1 in '" + lp + ":" + spec + "'");
                    }
                    choices.push_back(v);
                }
            }
            if (!choices.empty()) {
                std::uniform_int_distribution<size_t> dist(0, choices.size() - 1);
                sampled[lp] = choices[dist(rng)];
            }
        }

        bool has_h_samp = false, has_l_samp = false;
        for (const auto& kv : sampled) {
            if (kv.first[0] == 'H') has_h_samp = true;
            if (kv.first[0] == 'L') has_l_samp = true;
        }
        if (has_H() && has_h_samp) {
            H = detail::adjust_chain_loops(H, {3, 4, 5}, sampled, rng); // H1, H2, H3
        }
        if (has_L() && has_l_samp) {
            L = detail::adjust_chain_loops(L, {0, 1, 2}, sampled, rng); // L1, L2, L3
        }
        return sampled;
    }

    AbDiffusionInit build_diffusion_init(
        const std::string& design_loops_csv,
        const std::string& hotspots_csv,
        const ReverseDiffuserParams& diff_params,
        uint64_t seed,
        const std::map<std::string, int>* forced_lengths = nullptr) const {
        AbPose work = *this;
        std::mt19937_64 rng(seed);
        auto sampled_lens = work.adjust_loop_lengths(design_loops_csv, rng, forced_lengths);
        auto design_spec = parse_design_loops_spec(design_loops_csv);

        AbDiffusionInit out;
        out.sampled_loop_lengths = sampled_lens;
        out.L = work.length();
        out.binderlen = work.binder_len();
        int N = out.L;

        // Concatenate H -> L -> T
        std::vector<std::array<std::array<float, 3>, 3>> all_bb;
        std::vector<std::array<float, 3>> all_o;
        std::vector<char> all_hlt_chain;
        std::array<std::vector<uint8_t>, kNumCdrLoops> all_loops;
        all_bb.reserve(N);
        all_o.reserve(N);
        all_hlt_chain.reserve(N);
        out.seq_true_rf.reserve(N);
        for (int c = 0; c < kNumCdrLoops; ++c) all_loops[c].reserve(N);

        auto push_chain = [&](const AbChain& ch, char hlt_letter) {
            for (int i = 0; i < ch.length(); ++i) {
                all_bb.push_back(ch.xyz_bb[i]);
                all_o.push_back(ch.xyz_o[i]);
                all_hlt_chain.push_back(hlt_letter);
                out.seq_true_rf.push_back(ch.seq_rf[i]);
                for (int c = 0; c < kNumCdrLoops; ++c) {
                    all_loops[c].push_back(ch.loop_masks[c][i]);
                }
            }
        };
        if (work.has_H()) push_chain(work.H, 'H');
        if (work.has_L()) push_chain(work.L, 'L');
        if (work.has_T()) push_chain(work.T, 'T');

        // Masks
        out.loop_mask.assign(N, 0);
        int designed_cnt = 0;
        for (const auto& kv : design_spec) {
            int lc = cdr_loop_index(kv.first);
            if (lc < 0) continue;
            for (int i = 0; i < N; ++i) {
                if (all_loops[lc][i]) {
                    if (!out.loop_mask[i]) ++designed_cnt;
                    out.loop_mask[i] = 1;
                }
            }
        }
        if (designed_cnt == 0) {
            throw std::runtime_error("AbPose: design-loops '" + design_loops_csv +
                                     "' matched 0 CDR residues in framework PDB (check REMARK PDBinfo-LABEL)");
        }
        out.target_mask.assign(N, 0);
        out.diffusion_mask.assign(N, 1);
        for (int i = 0; i < out.binderlen; ++i) out.diffusion_mask[i] = 0;
        for (int i = out.binderlen; i < N; ++i) out.target_mask[i] = 1;

        // interchain_mask matching ab_pose.py:351-379
        out.interchain_mask.assign(static_cast<size_t>(N) * N, 0);
        if (work.has_H() && work.has_L()) {
            int Hlen = work.H.length();
            int Llen = work.L.length();
            for (int i = 0; i < Hlen; ++i)
                for (int j = 0; j < Hlen; ++j)
                    out.interchain_mask[static_cast<size_t>(i) * N + j] = 1;
            for (int i = Hlen; i < Hlen + Llen; ++i)
                for (int j = Hlen; j < Hlen + Llen; ++j)
                    out.interchain_mask[static_cast<size_t>(i) * N + j] = 1;
        }

        // idx: 0..N-1 with +200 jump on target_mask (model_runners.py:524-526)
        out.idx.resize(N);
        for (int i = 0; i < N; ++i) {
            out.idx[i] = i + (out.target_mask[i] ? 200 : 0);
        }

        // Hotspots: e.g. "T305,T456" matched against (T.pdb_chain, T.pdb_resnum) (ab_pose.py:90-112)
        out.hotspots.assign(N, 0.0f);
        if (!hotspots_csv.empty() && work.has_T()) {
            std::vector<std::pair<char, int>> hs;
            std::stringstream ss(hotspots_csv);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                tok.erase(0, tok.find_first_not_of(" \t"));
                if (tok.size() >= 2 && std::isalpha(static_cast<unsigned char>(tok[0]))) {
                    hs.emplace_back(tok[0], std::stoi(tok.substr(1)));
                }
            }
            int hs_matched = 0;
            for (int ti = 0; ti < work.T.length(); ++ti) {
                auto q = std::make_pair(work.T.pdb_chain[ti], work.T.pdb_resnum[ti]);
                for (const auto& h : hs) {
                    if (h == q) {
                        out.hotspots[out.binderlen + ti] = 1.0f;
                        ++hs_matched;
                        break;
                    }
                }
            }
            if (hs_matched == 0 && !hs.empty()) {
                fprintf(stderr, "Warning: --hotspots '%s' matched 0 target residues\n", hotspots_csv.c_str());
            }
        }

        // seq_T one-hot [N, 22] with CDR loops masked to token 21 (model_runners.py:480-482)
        out.seq_T_onehot.assign(N * 22, 0.0f);
        for (int i = 0; i < N; ++i) {
            int tok = out.loop_mask[i] ? 21 : std::min(std::max(out.seq_true_rf[i], 0), 21);
            out.seq_T_onehot[i * 22 + tok] = 1.0f;
        }

        // Center xyz_true on diffusion_mask (target) CA CoM (diffusion.py:961-963)
        double com[3] = {0.0, 0.0, 0.0};
        int cnt = 0;
        for (int i = 0; i < N; ++i) {
            if (out.diffusion_mask[i]) {
                com[0] += all_bb[i][1][0];
                com[1] += all_bb[i][1][1];
                com[2] += all_bb[i][1][2];
                ++cnt;
            }
        }
        if (cnt == 0) {
            for (int i = 0; i < N; ++i) {
                com[0] += all_bb[i][1][0];
                com[1] += all_bb[i][1][1];
                com[2] += all_bb[i][1][2];
            }
            cnt = std::max(N, 1);
        }
        com[0] /= cnt; com[1] /= cnt; com[2] /= cnt;

        out.xyz_true_bb.resize(N * 9);
        for (int i = 0; i < N; ++i) {
            for (int a = 0; a < 3; ++a) {
                out.xyz_true_bb[i * 9 + a * 3 + 0] = static_cast<float>(all_bb[i][a][0] - com[0]);
                out.xyz_true_bb[i * 9 + a * 3 + 1] = static_cast<float>(all_bb[i][a][1] - com[1]);
                out.xyz_true_bb[i * 9 + a * 3 + 2] = static_cast<float>(all_bb[i][a][2] - com[2]);
            }
        }

        // Forward diffuse initial x_T (binder diffused, target fixed at centered xyz_true)
        detail::forward_diffuse_bb_host(out.xyz_true_bb.data(), out.diffusion_mask.data(), N, diff_params, rng, out.xyz_init_bb);

        // Build t1d_pre (for alpha_t) and t1d_init (at t=T, timestep=0)
        std::vector<float> t1d_pre(N * 23, 0.0f);
        out.t1d_init.assign(N * 23, 0.0f);
        for (int i = 0; i < N; ++i) {
            for (int c = 0; c < 20; ++c) {
                float v = out.seq_T_onehot[i * 22 + c];
                t1d_pre[i * 23 + c] = v;
                out.t1d_init[i * 23 + c] = v;
            }
            t1d_pre[i * 23 + 20] = out.seq_T_onehot[i * 22 + 21];
            out.t1d_init[i * 23 + 20] = out.loop_mask[i] ? 1.0f : 0.0f;
            out.t1d_init[i * 23 + 21] = out.target_mask[i] ? 1.0f : 0.0f;
            out.t1d_init[i * 23 + 22] = out.hotspots[i];
        }

        // Exact alpha_t [N, 30]
        detail::compute_rfdiff_alpha_t_host(out.xyz_init_bb.data(), t1d_pre.data(), N, out.alpha_t_init);

        // Build HLT BackbonePose with updated 1-indexed CDR loop labels & centered target O atoms
        BackbonePose& tp = out.template_pose;
        tp.tag = "ab_design";
        for (int c = 0; c < kNumCdrLoops; ++c) tp.cdr_dict[kCdrLoopNames[c]] = {};
        tp.seq_mpnn.resize(N);
        tp.chain.resize(N);
        tp.resnum.resize(N);
        tp.xyz.resize(N);
        float nanv = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < N; ++i) {
            tp.seq_mpnn[i] = rf_to_mpnn_aa(out.seq_true_rf[i]);
            tp.chain[i] = all_hlt_chain[i];
            tp.resnum[i] = i + 1;
            for (int a = 0; a < 3; ++a) {
                tp.xyz[i][a] = {
                    out.xyz_true_bb[i * 9 + a * 3 + 0],
                    out.xyz_true_bb[i * 9 + a * 3 + 1],
                    out.xyz_true_bb[i * 9 + a * 3 + 2],
                };
            }
            if (std::isfinite(all_o[i][0])) {
                tp.xyz[i][3] = {
                    static_cast<float>(all_o[i][0] - com[0]),
                    static_cast<float>(all_o[i][1] - com[1]),
                    static_cast<float>(all_o[i][2] - com[2]),
                };
            } else {
                tp.xyz[i][3] = {nanv, nanv, nanv};
            }
            for (int c = 0; c < kNumCdrLoops; ++c) {
                if (all_loops[c][i]) tp.cdr_dict[kCdrLoopNames[c]].push_back(i + 1);
            }
        }

        return out;
    }
};

} // namespace rfantibody
} // namespace cudesign
