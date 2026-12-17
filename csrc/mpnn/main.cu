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
        "  cudesign-mpnn verify --weights <file.cudw> --fixture-dir <dir> [--L <L>] [--B <B>]\n"
        "  cudesign-mpnn bench  --weights <file.cudw> --pdb <file.pdb> [--B 64] [--iters 20] [--loops H1,H2,H3,L1,L2,L3]\n"
        "  cudesign-mpnn design --weights <file.cudw> (--pdb <in.pdb> | --quiver <in.qv>) "
        "(--out-quiver <out.qv> | --out-pdb <out.pdb>) [--seqs 1] [--temp 1e-6] [--omit CX] [--loops H1,H2,H3,L1,L2,L3]\n");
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
    print_usage();
    return 1;
}
