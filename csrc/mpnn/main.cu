#include "mpnn.cuh"
#include "pdb_quiver.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace cudesign;
using namespace cudesign::mpnn;

namespace {

template <typename T>
std::vector<T> read_raw_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    size_t nbytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<T> data(nbytes / sizeof(T));
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(nbytes));
    return data;
}

template <typename T>
void write_raw_file(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
}

void print_usage() {
    printf(
        "Usage:\n"
        "  cudesign-mpnn verify     --weights <file.cudw> --fixture-dir <dir> [--L <L>] [--B <B>]\n"
        "  cudesign-mpnn bench      --weights <file.cudw> --pdb <file.pdb> [--B 64] [--iters 20] [--loops H1,H2,H3,L1,L2,L3]\n"
        "  cudesign-mpnn design     --weights <file.cudw> (--pdb <in.pdb> | --quiver <in.qv>) "
        "(--out-quiver <out.qv> | --out-pdb <out.pdb>) [--seqs 1] [--temp 1e-6] [--omit CX] [--loops H1,H2,H3,L1,L2,L3]\n"
        "  cudesign-mpnn multistate --weights <abmpnn.cudw> --pdbs <s0.pdb,s1.pdb,...> --binder-chain <B> "
        "--design-positions <1-based ranges, e.g. 26-36,54-61> --out-json <out.json> "
        "[--state-weights 1.0,1.0] [--num-seqs 16] [--temp 0.1] [--omit CX] [--seed 42] [--greedy]\n"
        "  cudesign-mpnn multistate-verify --weights <file.cudw> --fixture-dir <dir> --num-states <S> --G <G> --B <B> [--temp 0.1] [--greedy]\n");
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int L = 0, B = 1, K = 48;
    float temp = 1e-6f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
    }
    if (weights_path.empty() || fix_dir.empty() || L <= 0) {
        fprintf(stderr, "verify requires --weights, --fixture-dir, --L\n");
        return 1;
    }

    auto X = read_raw_file<float>(fix_dir + "/X.f32");
    auto mask = read_raw_file<float>(fix_dir + "/mask.f32");
    auto res_idx = read_raw_file<int32_t>(fix_dir + "/residue_idx.i32");
    auto chain_lbl = read_raw_file<int32_t>(fix_dir + "/chain_labels.i32");
    auto S_true = read_raw_file<int32_t>(fix_dir + "/S_true.i32");
    auto cm = read_raw_file<float>(fix_dir + "/chain_mask_eff.f32");
    auto order = read_raw_file<int32_t>(fix_dir + "/decoding_order.i32");
    auto omit = read_raw_file<float>(fix_dir + "/omit_AAs.f32");

    MpnnConfig cfg;
    cfg.top_k = K;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());

    std::vector<float> h_V, h_E;
    std::vector<int32_t> E_idx;
    eng.copy_encoded_to_host(h_V, h_E, E_idx);
    write_raw_file(fix_dir + "/cu_h_V.f32", h_V);
    write_raw_file(fix_dir + "/cu_h_E.f32", h_E);
    write_raw_file(fix_dir + "/cu_E_idx.i32", E_idx);

    std::vector<float> log_probs(static_cast<size_t>(B) * L * 21);
    eng.forward_log_probs(B, S_true.data(), order.data(), log_probs.data());
    write_raw_file(fix_dir + "/cu_log_probs.f32", log_probs);

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = true;
    for (int v = 0; v < 21; ++v) opts.omit_AAs[v] = omit[v];

    std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
    std::vector<float> probs_out(static_cast<size_t>(B) * L * 21);
    std::vector<float> logits_out(static_cast<size_t>(B) * L * 21);
    eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, nullptr,
                       S_out.data(), probs_out.data(), logits_out.data());
    write_raw_file(fix_dir + "/cu_S_sample.i32", S_out);
    write_raw_file(fix_dir + "/cu_sample_probs.f32", probs_out);
    write_raw_file(fix_dir + "/cu_sample_logits.f32", logits_out);

    printf("Wrote native CUDA ProteinMPNN outputs to %s (L=%d, B=%d, K=%d)\n",
           fix_dir.c_str(), L, B, K);
    return 0;
}

void build_pose_features(const BackbonePose& pose,
                         const std::string& loop_string,
                         std::vector<float>& X,
                         std::vector<float>& mask,
                         std::vector<int32_t>& res_idx,
                         std::vector<int32_t>& chain_lbl,
                         std::vector<int32_t>& S_true,
                         std::vector<float>& chain_mask_eff) {
    int L = pose.length();
    X.assign(static_cast<size_t>(L) * 12, 0.0f);
    mask.assign(L, 1.0f);
    res_idx.assign(L, 0);
    chain_lbl.assign(L, 1);
    S_true = pose.seq_mpnn;
    chain_mask_eff.assign(L, 0.0f);

    // Parse loop_string (comma-separated, e.g. "H1,H2,H3,L1,L2,L3")
    std::vector<std::string> loops;
    size_t start = 0;
    while (start < loop_string.size()) {
        size_t comma = loop_string.find(',', start);
        if (comma == std::string::npos) comma = loop_string.size();
        std::string tok = loop_string.substr(start, comma - start);
        if (!tok.empty()) loops.push_back(tok);
        start = comma + 1;
    }

    for (const auto& lp : loops) {
        auto it = pose.cdr_dict.find(lp);
        if (it == pose.cdr_dict.end()) continue;
        for (int resi1 : it->second) {
            if (resi1 >= 1 && resi1 <= L) chain_mask_eff[resi1 - 1] = 1.0f;
        }
    }

    // Chain numbering matching tied_featurize: H=1, L=2 (if present), T=last
    int c = 1;
    char prev_ch = L > 0 ? pose.chain[0] : 'H';
    for (int i = 0; i < L; ++i) {
        if (i > 0 && pose.chain[i] != prev_ch) {
            ++c;
            prev_ch = pose.chain[i];
        }
        chain_lbl[i] = c;
        res_idx[i] = 100 * (c - 1) + i;
        bool valid = true;
        for (int a = 0; a < 4; ++a) {
            for (int d = 0; d < 3; ++d) {
                float v = pose.xyz[i][a][d];
                if (std::isfinite(v)) {
                    X[i * 12 + a * 3 + d] = v;
                } else {
                    X[i * 12 + a * 3 + d] = 0.0f;
                    valid = false;
                }
            }
        }
        mask[i] = valid ? 1.0f : 0.0f;
        if (!valid) chain_mask_eff[i] = 0.0f;
        if (pose.chain[i] == 'T') chain_mask_eff[i] = 0.0f;
    }
}

int run_bench(int argc, char** argv) {
    std::string weights_path, pdb_path;
    std::string loops = "H1,H2,H3,L1,L2,L3";
    int B = 64, iters = 20, K = 48;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--loops" && i + 1 < argc) loops = argv[++i];
    }
    auto pose = parse_hlt_pdb(pdb_path);
    int L = pose.length();
    std::vector<float> X, mask, cm1;
    std::vector<int32_t> res_idx, chain_lbl, S1;
    build_pose_features(pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);

    MpnnConfig cfg;
    cfg.top_k = K;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    std::vector<int32_t> S_true(static_cast<size_t>(B) * L);
    std::vector<float> cm(static_cast<size_t>(B) * L);
    std::vector<int32_t> order(static_cast<size_t>(B) * L);
    std::vector<float> uniforms(static_cast<size_t>(B) * L);
    for (int b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> keys(L);
        for (int i = 0; i < L; ++i) {
            S_true[b * L + i] = S1[i];
            cm[b * L + i] = cm1[i];
            keys[i] = {(cm1[i] + 0.0001f) * std::fabs(nd(rng)), i};
            uniforms[b * L + i] = ud(rng);
        }
        std::sort(keys.begin(), keys.end());
        for (int i = 0; i < L; ++i) order[b * L + i] = keys[i].second;
    }

    MpnnSampleOptions opts;
    opts.temperature = 0.1f;
    opts.omit_AAs[1] = 1.0f;  // C
    opts.omit_AAs[20] = 1.0f; // X
    opts.greedy = false;

    std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
    std::vector<float> probs_out(static_cast<size_t>(B) * L * 21);

    // Warmup
    eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
    eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(),
                       S_out.data(), probs_out.data());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
        eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(),
                           S_out.data(), probs_out.data());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    printf("ProteinMPNN native CUDA bench: L=%d, K=%d, B=%d -> %.3f ms/batch (%.4f ms/seq, %.1f seq/s)\n",
           L, K, B, ms, ms / B, (1000.0 * B) / ms);
    return 0;
}

int run_design(int argc, char** argv) {
    std::string weights_path, pdb_path, qv_in, qv_out, pdb_out;
    std::string loops = "H1,H2,H3,L1,L2,L3";
    std::string omit_str = "CX";
    int seqs_per_struct = 1, K = 48;
    float temp = 1e-6f;
    int seed = 42;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--quiver" && i + 1 < argc) qv_in = argv[++i];
        else if (a == "--out-quiver" && i + 1 < argc) qv_out = argv[++i];
        else if (a == "--out-pdb" && i + 1 < argc) pdb_out = argv[++i];
        else if (a == "--seqs" && i + 1 < argc) seqs_per_struct = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--omit" && i + 1 < argc) omit_str = argv[++i];
        else if (a == "--loops" && i + 1 < argc) loops = argv[++i];
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
    }

    MpnnConfig cfg;
    cfg.top_k = K;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    std::vector<BackbonePose> poses;
    if (!pdb_path.empty()) {
        poses.push_back(parse_hlt_pdb(pdb_path));
    } else if (!qv_in.empty()) {
        auto recs = read_quiver(qv_in);
        for (const auto& r : recs) poses.push_back(parse_hlt_pdblines(r.pdblines, r.tag));
    } else {
        fprintf(stderr, "design requires --pdb or --quiver\n");
        return 1;
    }

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = (temp <= 1e-5f);
    opts.omit_AAs[20] = 1.0f; // Always omit unknown 'X' matching upstream util_protein_mpnn.py
    for (char c : omit_str) {
        int idx = aa1_to_mpnn(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        if (idx >= 0 && idx < 21) opts.omit_AAs[idx] = 1.0f;
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    std::vector<QuiverRecord> out_recs;
    int B = seqs_per_struct;
    for (const auto& pose : poses) {
        int L = pose.length();
        std::vector<float> X, mask, cm1;
        std::vector<int32_t> res_idx, chain_lbl, S1;
        build_pose_features(pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);

        eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());

        std::vector<int32_t> S_true(static_cast<size_t>(B) * L);
        std::vector<float> cm(static_cast<size_t>(B) * L);
        std::vector<int32_t> order(static_cast<size_t>(B) * L);
        std::vector<float> uniforms(static_cast<size_t>(B) * L);
        for (int b = 0; b < B; ++b) {
            std::vector<std::pair<float, int32_t>> keys(L);
            for (int i = 0; i < L; ++i) {
                S_true[b * L + i] = S1[i];
                cm[b * L + i] = cm1[i];
                keys[i] = {(cm1[i] + 0.0001f) * std::fabs(nd(rng)), i};
                uniforms[b * L + i] = ud(rng);
            }
            std::sort(keys.begin(), keys.end());
            for (int i = 0; i < L; ++i) order[b * L + i] = keys[i].second;
        }

        std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
        std::vector<float> probs_out(static_cast<size_t>(B) * L * 21);
        eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts,
                           opts.greedy ? nullptr : uniforms.data(),
                           S_out.data(), probs_out.data());

        for (int b = 0; b < B; ++b) {
            BackbonePose designed = pose;
            for (int i = 0; i < L; ++i) designed.seq_mpnn[i] = S_out[b * L + i];
            QuiverRecord rec;
            rec.tag = pose.tag + "_dldesign_" + std::to_string(b);
            rec.pdblines = pose_to_pdblines(designed);
            out_recs.push_back(std::move(rec));
        }
    }

    if (!qv_out.empty()) {
        write_quiver(qv_out, out_recs);
        printf("Wrote %zu designs to %s\n", out_recs.size(), qv_out.c_str());
    } else if (!pdb_out.empty() && !out_recs.empty()) {
        std::ofstream f(pdb_out);
        for (const auto& l : out_recs[0].pdblines) f << l;
        printf("Wrote design to %s\n", pdb_out.c_str());
    }
    return 0;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t c = s.find(',', start);
        if (c == std::string::npos) c = s.size();
        std::string tok = s.substr(start, c - start);
        if (!tok.empty()) out.push_back(tok);
        start = c + 1;
    }
    return out;
}

// Parse 1-based binder residue positions & ranges like "26-36,54-61,100" -> sorted unique 0-based indices
std::vector<int> parse_design_positions_1based(const std::string& spec) {
    std::vector<int> out;
    for (const auto& tok : split_csv(spec)) {
        size_t dash = tok.find('-');
        if (dash != std::string::npos) {
            int lo = std::stoi(tok.substr(0, dash));
            int hi = std::stoi(tok.substr(dash + 1));
            for (int r = lo; r <= hi; ++r) out.push_back(r - 1);
        } else {
            out.push_back(std::stoi(tok) - 1);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

int run_multistate(int argc, char** argv) {
    std::string weights_path, pdbs_csv, weights_csv, design_pos_spec, out_json;
    std::string omit_str = "CX";
    char binder_chain = 'B';
    int num_seqs = 16, K = 48, seed = 42;
    float temp = 0.1f;
    bool greedy = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdbs" && i + 1 < argc) pdbs_csv = argv[++i];
        else if (a == "--binder-chain" && i + 1 < argc) binder_chain = argv[++i][0];
        else if (a == "--design-positions" && i + 1 < argc) design_pos_spec = argv[++i];
        else if (a == "--state-weights" && i + 1 < argc) weights_csv = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--num-seqs" && i + 1 < argc) num_seqs = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--omit" && i + 1 < argc) omit_str = argv[++i];
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--greedy") greedy = true;
        else { fprintf(stderr, "Unknown flag for multistate: %s\n", a.c_str()); return 1; }
    }
    auto pdb_paths = split_csv(pdbs_csv);
    if (weights_path.empty() || pdb_paths.empty() || design_pos_spec.empty() || out_json.empty()) {
        print_usage();
        return 1;
    }
    if (num_seqs <= 0 || temp <= 0.0f || K <= 0) {
        fprintf(stderr, "multistate requires --num-seqs > 0, --temp > 0, --K > 0\n");
        return 1;
    }
    auto design_pos0 = parse_design_positions_1based(design_pos_spec);
    int S_states = static_cast<int>(pdb_paths.size());
    std::vector<float> state_w(S_states, 1.0f);
    if (!weights_csv.empty()) {
        auto ws = split_csv(weights_csv);
        if (static_cast<int>(ws.size()) != S_states) {
            fprintf(stderr, "--state-weights count (%zu) != --pdbs count (%d)\n", ws.size(), S_states);
            return 1;
        }
        for (int s = 0; s < S_states; ++s) state_w[s] = std::stof(ws[s]);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    MpnnConfig cfg;
    cfg.top_k = K;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    struct StateData {
        BackbonePose pose;
        std::vector<float> X, mask;
        std::vector<int32_t> res_idx, chain_lbl, S_true;
        std::vector<int> binder_indices;
    };
    std::vector<StateData> sdata(S_states);
    std::vector<MultistateBackbone> backbones(S_states);
    int binder_len = -1;

    for (int s = 0; s < S_states; ++s) {
        auto& sd = sdata[s];
        sd.pose = parse_hlt_pdb(pdb_paths[s]);
        int L = sd.pose.length();
        sd.X.assign(static_cast<size_t>(L) * 12, 0.0f);
        sd.mask.assign(L, 1.0f);
        sd.res_idx.assign(L, 0);
        sd.chain_lbl.assign(L, 1);
        sd.S_true = sd.pose.seq_mpnn;

        std::map<char, int> chain_to_id;
        int next_cid = 1;
        for (int i = 0; i < L; ++i) {
            auto it = chain_to_id.find(sd.pose.chain[i]);
            int cid = 0;
            if (it == chain_to_id.end()) {
                cid = next_cid++;
                chain_to_id[sd.pose.chain[i]] = cid;
            } else {
                cid = it->second;
            }
            sd.chain_lbl[i] = cid;
            sd.res_idx[i] = 100 * (cid - 1) + i;
            if (sd.pose.chain[i] == binder_chain) sd.binder_indices.push_back(i);
            bool valid = true;
            for (int a = 0; a < 4; ++a) {
                for (int d = 0; d < 3; ++d) {
                    float v = sd.pose.xyz[i][a][d];
                    if (std::isfinite(v)) sd.X[i * 12 + a * 3 + d] = v;
                    else { sd.X[i * 12 + a * 3 + d] = 0.0f; valid = false; }
                }
            }
            sd.mask[i] = valid ? 1.0f : 0.0f;
        }
        if (sd.binder_indices.empty()) {
            fprintf(stderr, "No binder chain '%c' residues found in %s\n", binder_chain, pdb_paths[s].c_str());
            return 1;
        }
        if (binder_len < 0) binder_len = static_cast<int>(sd.binder_indices.size());
        else if (static_cast<int>(sd.binder_indices.size()) != binder_len) {
            fprintf(stderr, "Binder length mismatch across states (%zu vs %d)\n", sd.binder_indices.size(), binder_len);
            return 1;
        }
        backbones[s] = {L, sd.X.data(), sd.mask.data(), sd.res_idx.data(), sd.chain_lbl.data(), sd.S_true.data(), state_w[s]};
    }

    // Build tied groups for valid designable binder positions
    std::vector<std::vector<int32_t>> tied_groups;
    std::vector<int> kept_binder_pos0;
    for (int p0 : design_pos0) {
        if (p0 < 0 || p0 >= binder_len) {
            fprintf(stderr, "Design position %d out of binder length %d\n", p0 + 1, binder_len);
            return 1;
        }
        std::vector<int32_t> grp(S_states);
        for (int s = 0; s < S_states; ++s) grp[s] = sdata[s].binder_indices[p0];
        tied_groups.push_back(std::move(grp));
        kept_binder_pos0.push_back(p0);
    }
    int G = static_cast<int>(tied_groups.size());

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy || (temp <= 1e-5f);
    opts.omit_AAs[20] = 1.0f; // always omit X
    for (char c : omit_str) {
        int idx = aa1_to_mpnn(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        if (idx >= 0 && idx < 21) opts.omit_AAs[idx] = 1.0f;
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<int32_t> group_order(static_cast<size_t>(num_seqs) * G);
    std::vector<float> uniforms(static_cast<size_t>(num_seqs) * G);
    for (int b = 0; b < num_seqs; ++b) {
        std::vector<int32_t> perm(G);
        for (int g = 0; g < G; ++g) {
            perm[g] = g;
            uniforms[static_cast<size_t>(b) * G + g] = ud(rng);
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int g = 0; g < G; ++g) group_order[static_cast<size_t>(b) * G + g] = perm[g];
    }

    auto res = eng.sample_multistate(num_seqs, backbones, tied_groups, opts,
                                     group_order.data(), opts.greedy ? nullptr : uniforms.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Extract native binder sequence from state 0
    std::string native_seq(binder_len, 'X');
    for (int i = 0; i < binder_len; ++i) {
        native_seq[i] = MPNN_ALPHABET[sdata[0].S_true[sdata[0].binder_indices[i]]];
    }

    std::ofstream jf(out_json);
    if (!jf) { fprintf(stderr, "Failed to write %s\n", out_json.c_str()); return 1; }
    jf << "{\n";
    jf << "  \"num_states\": " << S_states << ",\n";
    jf << "  \"binder_len\": " << binder_len << ",\n";
    jf << "  \"num_designable\": " << G << ",\n";
    jf << "  \"num_seqs\": " << num_seqs << ",\n";
    jf << "  \"temperature\": " << temp << ",\n";
    jf << "  \"timing_ms\": " << ms << ",\n";
    jf << "  \"native_seq\": \"" << native_seq << "\",\n";
    jf << "  \"sequences\": [\n";
    for (int b = 0; b < num_seqs; ++b) {
        std::string bseq(binder_len, 'X');
        int same_cnt = 0;
        for (int i = 0; i < binder_len; ++i) {
            int pos0 = sdata[0].binder_indices[i];
            int aa = res.state_S[0][static_cast<size_t>(b) * sdata[0].pose.length() + pos0];
            bseq[i] = MPNN_ALPHABET[aa];
            if (bseq[i] == native_seq[i]) ++same_cnt;
        }
        double seqid = binder_len > 0 ? static_cast<double>(same_cnt) / binder_len : 0.0;
        auto fmt_num = [](float v) -> std::string {
            return std::isfinite(v) ? std::to_string(v) : std::string("null");
        };
        jf << "    {\"sample\": " << b << ", \"seq\": \"" << bseq << "\", \"score\": " << fmt_num(res.combined_scores[b])
           << ", \"seqid\": " << seqid << ", \"state_scores\": [";
        for (int s = 0; s < S_states; ++s) {
            if (s > 0) jf << ", ";
            jf << fmt_num(res.state_scores[s][b]);
        }
        jf << "]}" << (b + 1 < num_seqs ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("[cudesign-mpnn multistate] S=%d states, G=%d designable, B=%d seqs in %.2f ms -> %s\n",
           S_states, G, num_seqs, ms, out_json.c_str());
    return 0;
}

int run_multistate_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int S_states = 2, G = 0, B = 1, K = 48;
    float temp = 0.1f;
    bool greedy = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--num-states" && i + 1 < argc) S_states = std::atoi(argv[++i]);
        else if (a == "--G" && i + 1 < argc) G = std::atoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--greedy") greedy = true;
    }
    if (weights_path.empty() || fix_dir.empty() || S_states < 1 || G < 1 || B < 1) {
        print_usage();
        return 1;
    }
    MpnnConfig cfg;
    cfg.top_k = K;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    auto state_weights = read_raw_file<float>(fix_dir + "/state_weights.f32");
    auto tied_flat = read_raw_file<int32_t>(fix_dir + "/tied_groups.i32");
    auto group_order = read_raw_file<int32_t>(fix_dir + "/group_order.i32");
    auto omit = read_raw_file<float>(fix_dir + "/omit_AAs.f32");

    std::vector<std::vector<float>> Xs(S_states), masks(S_states);
    std::vector<std::vector<int32_t>> ridxs(S_states), clbls(S_states), Strues(S_states);
    std::vector<MultistateBackbone> bbs(S_states);
    for (int s = 0; s < S_states; ++s) {
        std::string p = fix_dir + "/s" + std::to_string(s) + "_";
        Xs[s] = read_raw_file<float>(p + "X.f32");
        masks[s] = read_raw_file<float>(p + "mask.f32");
        ridxs[s] = read_raw_file<int32_t>(p + "residue_idx.i32");
        clbls[s] = read_raw_file<int32_t>(p + "chain_labels.i32");
        Strues[s] = read_raw_file<int32_t>(p + "S_true.i32");
        int L = static_cast<int>(masks[s].size());
        bbs[s] = {L, Xs[s].data(), masks[s].data(), ridxs[s].data(), clbls[s].data(), Strues[s].data(), state_weights[s]};
    }
    std::vector<std::vector<int32_t>> tied_groups(G, std::vector<int32_t>(S_states));
    for (int g = 0; g < G; ++g) {
        for (int s = 0; s < S_states; ++s) tied_groups[g][s] = tied_flat[g * S_states + s];
    }

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy;
    for (int v = 0; v < 21; ++v) opts.omit_AAs[v] = omit[v];

    std::vector<float> uniforms;
    if (!greedy) uniforms = read_raw_file<float>(fix_dir + "/uniforms.f32");

    auto res = eng.sample_multistate(B, bbs, tied_groups, opts, group_order.data(),
                                     greedy ? nullptr : uniforms.data());
    write_raw_file(fix_dir + "/cu_group_tokens.i32", res.group_tokens);
    write_raw_file(fix_dir + "/cu_group_probs.f32", res.group_probs);
    write_raw_file(fix_dir + "/cu_combined_scores.f32", res.combined_scores);
    for (int s = 0; s < S_states; ++s) {
        write_raw_file(fix_dir + "/cu_s" + std::to_string(s) + "_scores.f32", res.state_scores[s]);
    }
    printf("[cudesign-mpnn multistate-verify] S=%d G=%d B=%d complete\n", S_states, G, B);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "verify") return run_verify(argc, argv);
    if (cmd == "bench") return run_bench(argc, argv);
    if (cmd == "design") return run_design(argc, argv);
    if (cmd == "multistate") return run_multistate(argc, argv);
    if (cmd == "multistate-verify") return run_multistate_verify(argc, argv);
    print_usage();
    return 1;
}
