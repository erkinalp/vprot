#include "mpnn.cuh"
#include "pdb_quiver.hpp"
#include "rf2_engine.cuh"
#include "rfdiff_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace cudesign;
using namespace cudesign::mpnn;
using namespace cudesign::rfantibody;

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
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.0f, 5.0f);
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
            float ox = norm(rng), oy = norm(rng), oz = norm(rng);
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

    // Target backbone torsions (omega, phi, psi) in exact upstream (cos, sin, mask) order!
    // Matches rf2/network/util_module.py:550-595:
    //   omega[p] = dih(CA_p, C_p, N_{p+1}, CA_{p+1})
    //   phi[p]   = dih(C_{p-1}, N_p, CA_p, C_p)
    //   psi[p]   = -dih(N_p, CA_p, C_p, O_p)  (or dih(N_p, CA_p, C_p, N_{p+1}) when O missing)
    for (int p = 0; p < L; ++p) {
        if (!tgt_valid[p]) continue;
        int orig = b.thl_order[p];
        const float* n_i = b.xyz_prev_bb.data() + p * 9 + 0;
        const float* ca_i = b.xyz_prev_bb.data() + p * 9 + 3;
        const float* c_i = b.xyz_prev_bb.data() + p * 9 + 6;
        if (p + 1 < L && tgt_valid[p + 1]) {
            const float* n_next = b.xyz_prev_bb.data() + (p + 1) * 9 + 0;
            const float* ca_next = b.xyz_prev_bb.data() + (p + 1) * 9 + 3;
            float om = host_dih(ca_i, c_i, n_next, ca_next);
            b.alpha_t[p * 30 + 0] = std::cos(om);
            b.alpha_t[p * 30 + 1] = std::sin(om);
            b.alpha_t[p * 30 + 2] = 1.0f;
        }
        if (p > 0 && tgt_valid[p - 1]) {
            const float* c_prev = b.xyz_prev_bb.data() + (p - 1) * 9 + 6;
            float ph = host_dih(c_prev, n_i, ca_i, c_i);
            b.alpha_t[p * 30 + 3] = std::cos(ph);
            b.alpha_t[p * 30 + 4] = std::sin(ph);
            b.alpha_t[p * 30 + 5] = 1.0f;
        }
        if (std::isfinite(pose_hlt.xyz[orig][3][0])) {
            float o_i[3] = {
                static_cast<float>(pose_hlt.xyz[orig][3][0] - tgt_com[0]),
                static_cast<float>(pose_hlt.xyz[orig][3][1] - tgt_com[1]),
                static_cast<float>(pose_hlt.xyz[orig][3][2] - tgt_com[2]),
            };
            float ps = -host_dih(n_i, ca_i, c_i, o_i);
            b.alpha_t[p * 30 + 6] = std::cos(ps);
            b.alpha_t[p * 30 + 7] = std::sin(ps);
            b.alpha_t[p * 30 + 8] = 1.0f;
        } else if (p + 1 < L && tgt_valid[p + 1]) {
            const float* n_next = b.xyz_prev_bb.data() + (p + 1) * 9 + 0;
            float ps = host_dih(n_i, ca_i, c_i, n_next);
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

int run_mpnn_rf2(int argc, char** argv) {
    std::string mpnn_w, rf2_w, input_path, out_qv, loops = "H1,H2,H3,L1,L2,L3";
    int seqs_per_struct = 2, recycles = 10;
    float temp = 0.1f;
    uint64_t seed = 42;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mpnn-weights" && i + 1 < argc) mpnn_w = argv[++i];
        else if (a == "--rf2-weights" && i + 1 < argc) rf2_w = argv[++i];
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--out-quiver" && i + 1 < argc) out_qv = argv[++i];
        else if (a == "--loops" && i + 1 < argc) loops = argv[++i];
        else if (a == "--seqs-per-struct" && i + 1 < argc) seqs_per_struct = std::atoi(argv[++i]);
        else if (a == "--recycles" && i + 1 < argc) recycles = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    if (mpnn_w.empty() || rf2_w.empty() || input_path.empty() || out_qv.empty()) {
        fprintf(stderr, "Usage: cudesign-rfab run-mpnn-rf2 --mpnn-weights <w> --rf2-weights <w> --input <pdb|qv> --out-quiver <out.qv> [--seqs-per-struct 2] [--recycles 10]\n");
        return 1;
    }

    auto t_start = std::chrono::high_resolution_clock::now();
    ProteinMPNNEngine mpnn;
    mpnn.load_weights(mpnn_w);
    RF2AbEngine rf2;
    rf2.load_weights(rf2_w);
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
            auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr);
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
            reconstruct_carbonyl_o(out_pose);
            std::string tag = pose.tag + "_dldesign_" + std::to_string(b);
            out_recs.push_back(QuiverRecord{tag, "", pose_to_pdblines(out_pose)});
            char sbuf[128];
            std::snprintf(sbuf, sizeof(sbuf), "plddt=%.4f|i_pae=%.4f|best_cycle=%d",
                          best.mean_plddt, best.i_pae, best_cyc);
            score_lines.emplace_back(sbuf);
            printf("[cudesign-rfab] %s: pLDDT=%.4f i_pAE=%.4f (best_cycle=%d)\n",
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
    printf("[cudesign-rfab] Resident MPNN->RF2 complete: %zu designs -> %s | load=%.1fms mpnn=%.1fms rf2=%.1fms total=%.1fms gpu_used=%.1f MiB (0 intermediate PDBs)\n",
           out_recs.size(), out_qv.c_str(), load_ms, mpnn_ms, rf2_ms, total_ms, used_mib);
    return 0;
}

int run_all(int argc, char** argv) {
    std::string rfdiff_w, mpnn_w, rf2_w, init_dir, template_pdb, out_qv, loops = "H1,H2,H3,L1,L2,L3";
    int L = 0, num_designs = 1, T = 50, seqs_per_design = 2, recycles = 10;
    float temp = 0.1f;
    bool use_graph = true;
    uint64_t seed = 42;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rfdiff-weights" && i + 1 < argc) rfdiff_w = argv[++i];
        else if (a == "--mpnn-weights" && i + 1 < argc) mpnn_w = argv[++i];
        else if (a == "--rf2-weights" && i + 1 < argc) rf2_w = argv[++i];
        else if (a == "--init-dir" && i + 1 < argc) init_dir = argv[++i];
        else if (a == "--template-pdb" && i + 1 < argc) template_pdb = argv[++i];
        else if (a == "--out-quiver" && i + 1 < argc) out_qv = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--num-designs" && i + 1 < argc) num_designs = std::atoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (a == "--seqs-per-design" && i + 1 < argc) seqs_per_design = std::atoi(argv[++i]);
        else if (a == "--recycles" && i + 1 < argc) recycles = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--loops" && i + 1 < argc) loops = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--no-cuda-graph") use_graph = false;
    }
    if (rfdiff_w.empty() || mpnn_w.empty() || rf2_w.empty() || init_dir.empty() || template_pdb.empty() || out_qv.empty() || L <= 0) {
        fprintf(stderr,
                "Usage: cudesign-rfab run-all --rfdiff-weights <w> --mpnn-weights <w> --rf2-weights <w> "
                "--init-dir <dir> --template-pdb <hlt.pdb> --L <L> --out-quiver <out.qv> "
                "[--num-designs 1] [--T 50] [--seqs-per-design 2] [--recycles 10]\n");
        return 1;
    }

    auto t_start = std::chrono::high_resolution_clock::now();
    // All 3 engines loaded ONCE and resident on GPU in one process!
    RFdiffAbEngine rfdiff;
    rfdiff.load_weights(rfdiff_w);
    ProteinMPNNEngine mpnn;
    mpnn.load_weights(mpnn_w);
    RF2AbEngine rf2;
    rf2.load_weights(rf2_w);
    auto t_loaded = std::chrono::high_resolution_clock::now();

    auto xyz_true = read_raw_file<float>(init_dir + "/xyz_true_bb.f32");
    auto xyz_init = read_raw_file<float>(init_dir + "/s50_xyz_in_bb.f32");
    auto seq_init = read_raw_file<float>(init_dir + "/s50_seq_onehot.f32");
    auto idx = read_raw_file<int32_t>(init_dir + "/s50_idx.i32");
    auto t1d50 = read_raw_file<float>(init_dir + "/s50_t1d.f32");
    auto alpha_t = read_raw_file<float>(init_dir + "/s50_alpha_t.f32");
    auto loop_mask = read_raw_file<uint8_t>(init_dir + "/loop_mask.u8");
    auto target_mask = read_raw_file<uint8_t>(init_dir + "/target_mask.u8");
    auto interchain_mask = read_raw_file<uint8_t>(init_dir + "/interchain_mask.u8");
    auto diff_mask = read_raw_file<uint8_t>(init_dir + "/diffusion_mask.u8");

    std::vector<float> hotspots(L, 0.0f);
    for (int i = 0; i < L; ++i) hotspots[i] = t1d50[i * 23 + 22];

    BackbonePose tmpl_pose = parse_hlt_pdb(template_pdb);
    if (tmpl_pose.length() != L) {
        fprintf(stderr, "Template PDB length %d != --L %d\n", tmpl_pose.length(), L);
        return 1;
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

    double rfdiff_ms = 0.0, mpnn_ms = 0.0, rf2_ms = 0.0;
    std::vector<QuiverRecord> out_recs;
    std::vector<std::string> score_lines;

    for (int d = 0; d < num_designs; ++d) {
        // Stage 1: RFdiffusion_Ab (resident GPU with whole-step CUDA Graph!)
        auto td0 = std::chrono::high_resolution_clock::now();
        std::vector<float> gen_bb;
        float rfdiff_plddt = 0.0f;
        rfdiff.sample_trajectory(
            xyz_true.data(), xyz_init.data(), seq_init.data(), idx.data(),
            loop_mask.data(), target_mask.data(), interchain_mask.data(), diff_mask.data(),
            hotspots.data(), alpha_t.data(), L, dparams, seed + d * 1009ULL, use_graph,
            gen_bb, rfdiff_plddt);
        auto td1 = std::chrono::high_resolution_clock::now();
        rfdiff_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        // Populate in-memory BackbonePose directly (zero PDB write!)
        BackbonePose des_pose = tmpl_pose;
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
        build_mpnn_features(des_pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);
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
            auto cyc_res = rf2.predict(rf2_buf.as_inputs(), recycles, best_cyc, nullptr);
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
            reconstruct_carbonyl_o(out_pose);
            std::string tag = "design_" + std::to_string(d) + "_seq_" + std::to_string(b);
            out_recs.push_back(QuiverRecord{tag, "", pose_to_pdblines(out_pose)});
            char sbuf[160];
            std::snprintf(sbuf, sizeof(sbuf), "rfdiff_plddt=%.4f|plddt=%.4f|i_pae=%.4f|best_cycle=%d",
                          rfdiff_plddt, best.mean_plddt, best.i_pae, best_cyc);
            score_lines.emplace_back(sbuf);
            printf("[cudesign-rfab] %s: rfdiff_pLDDT=%.4f RF2_pLDDT=%.4f i_pAE=%.4f\n",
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
    printf("[cudesign-rfab] Resident 3-Stage Pipeline complete: %zu scored designs -> %s\n"
           "  load=%.1fms | RFdiffusion_Ab=%.1fms | ProteinMPNN=%.1fms | RF2_Ab=%.1fms | total=%.1fms | gpu_used=%.1f MiB (0 intermediate PDBs)\n",
           out_recs.size(), out_qv.c_str(), load_ms, rfdiff_ms, mpnn_ms, rf2_ms, total_ms, used_mib);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string cmd = (argc >= 2) ? argv[1] : "";
    if (cmd == "run-mpnn-rf2") return run_mpnn_rf2(argc, argv);
    if (cmd == "run-all") return run_all(argc, argv);
    fprintf(stderr,
            "cudesign-rfab: Resident single-process zero-DGL RFantibody pipeline\n"
            "Subcommands:\n"
            "  run-all       Full 3-stage RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab -> .qv\n"
            "  run-mpnn-rf2  Resident 2-stage ProteinMPNN -> RF2_Ab -> .qv\n");
    return 1;
}
