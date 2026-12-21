#include "mpnn_metal.hpp"
#include "pdb_quiver.hpp"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace cudesign;
using namespace cudesign::mpnn;
using cudesign::metal::PrecisionMode;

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
        "Usage (Apple Silicon Metal backend):\n"
        "  cudesign-mpnn verify     --weights <file.cudw> --fixture-dir <dir> --L <L> [--B <B>] [--exact | --fast]\n"
        "  cudesign-mpnn bench      --weights <file.cudw> --pdb <file.pdb> [--B 64] [--iters 20] [--loops H1,H2,H3,L1,L2,L3] [--fast | --exact]\n"
        "  cudesign-mpnn design     --weights <file.cudw> (--pdb <in.pdb> | --quiver <in.qv>) "
        "(--out-quiver <out.qv> | --out-pdb <out.pdb>) [--seqs 1] [--temp 1e-6] [--omit CX] [--loops H1,H2,H3,L1,L2,L3] [--fast | --exact]\n"
        "  cudesign-mpnn multistate --weights <abmpnn.cudw> --pdbs <s0.pdb,s1.pdb,...> --binder-chain <B> "
        "--design-positions <1-based ranges> --out-json <out.json> [--state-weights 1.0,1.0] [--num-seqs 16] [--temp 0.1] [--omit CX] [--seed 42] [--greedy] [--fast | --exact]\n"
        "  cudesign-mpnn multistate-verify --weights <file.cudw> --fixture-dir <dir> --num-states <S> --G <G> --B <B> [--temp 0.1] [--greedy] [--exact | --fast]\n"
        "  cudesign-mpnn serve      --weights <file.cudw> [--K 48] [--model-name mpnn] [--fast | --exact]\n");
}

int run_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int L = 0, B = 1, K = 48;
    float temp = 1e-6f;
    PrecisionMode prec = PrecisionMode::Exact;  // verify defaults to strict FP32 oracle mode
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--fixture-dir" && i + 1 < argc) fix_dir = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::atoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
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
    cfg.precision = prec;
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

    printf("Wrote native Metal ProteinMPNN outputs to %s (L=%d, B=%d, K=%d, mode=%s, dev=%s)\n",
           fix_dir.c_str(), L, B, K,
           prec == PrecisionMode::Exact ? "exact" : "fast",
           eng.device_name().c_str());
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
    PrecisionMode prec = PrecisionMode::Fast;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--pdb" && i + 1 < argc) pdb_path = argv[++i];
        else if (a == "--B" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--loops" && i + 1 < argc) loops = argv[++i];
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    auto pose = parse_hlt_pdb(pdb_path);
    int L = pose.length();
    std::vector<float> X, mask, cm1;
    std::vector<int32_t> res_idx, chain_lbl, S1;
    build_pose_features(pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);

    MpnnConfig cfg;
    cfg.top_k = K;
    cfg.precision = prec;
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
    opts.omit_AAs[1] = 1.0f;
    opts.omit_AAs[20] = 1.0f;
    opts.greedy = false;

    std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
    std::vector<float> probs_out(static_cast<size_t>(B) * L * 21);

    // Warmup
    eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
    eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(),
                       S_out.data(), probs_out.data());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());
        eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts, uniforms.data(),
                           S_out.data(), probs_out.data());
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    printf("ProteinMPNN native Metal (%s, %s) bench: L=%d, K=%d, B=%d -> %.3f ms/batch (%.4f ms/seq, %.1f seq/s)\n",
           prec == PrecisionMode::Exact ? "exact" : "fast",
           eng.device_name().c_str(),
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
    PrecisionMode prec = PrecisionMode::Fast;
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
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }

    MpnnConfig cfg;
    cfg.top_k = K;
    cfg.precision = prec;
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
    opts.omit_AAs[20] = 1.0f;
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

std::vector<int> parse_design_positions_1based(const std::string& spec) {
    constexpr int kMaxResIdx = 100000;
    constexpr size_t kMaxExpanded = 16384;
    std::vector<int> out;
    for (const auto& tok : split_csv(spec)) {
        size_t dash = tok.find('-');
        if (dash != std::string::npos) {
            int64_t lo = std::stoll(tok.substr(0, dash));
            int64_t hi = std::stoll(tok.substr(dash + 1));
            if (lo < 1 || hi < lo || hi > kMaxResIdx) {
                throw std::runtime_error("Invalid design_positions range: " + tok);
            }
            if (out.size() + static_cast<size_t>(hi - lo + 1) > kMaxExpanded) {
                throw std::runtime_error("design_positions exceeds maximum 16384 residues");
            }
            for (int64_t r = lo; r <= hi; ++r) out.push_back(static_cast<int>(r - 1));
        } else {
            int64_t v = std::stoll(tok);
            if (v < 1 || v > kMaxResIdx) {
                throw std::runtime_error("Invalid design_positions index: " + tok);
            }
            if (out.size() >= kMaxExpanded) {
                throw std::runtime_error("design_positions exceeds maximum 16384 residues");
            }
            out.push_back(static_cast<int>(v - 1));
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
    PrecisionMode prec = PrecisionMode::Fast;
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
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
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
    cfg.precision = prec;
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

    std::vector<std::vector<int32_t>> tied_groups;
    for (int p0 : design_pos0) {
        if (p0 < 0 || p0 >= binder_len) {
            fprintf(stderr, "Design position %d out of binder length %d\n", p0 + 1, binder_len);
            return 1;
        }
        std::vector<int32_t> grp(S_states);
        for (int s = 0; s < S_states; ++s) grp[s] = sdata[s].binder_indices[p0];
        tied_groups.push_back(std::move(grp));
    }
    int G = static_cast<int>(tied_groups.size());

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy || (temp <= 1e-5f);
    opts.omit_AAs[20] = 1.0f;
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
    printf("[cudesign-mpnn multistate metal] S=%d states, G=%d designable, B=%d seqs in %.2f ms -> %s\n",
           S_states, G, num_seqs, ms, out_json.c_str());
    return 0;
}

int run_multistate_verify(int argc, char** argv) {
    std::string weights_path, fix_dir;
    int S_states = 2, G = 0, B = 1, K = 48;
    float temp = 0.1f;
    bool greedy = false;
    PrecisionMode prec = PrecisionMode::Exact;  // verify defaults to strict FP32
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
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    if (weights_path.empty() || fix_dir.empty() || S_states < 1 || G < 1 || B < 1) {
        print_usage();
        return 1;
    }
    MpnnConfig cfg;
    cfg.top_k = K;
    cfg.precision = prec;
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
    printf("[cudesign-mpnn multistate-verify metal] S=%d G=%d B=%d complete\n", S_states, G, B);
    return 0;
}

std::vector<std::string> split_lines_keep_nl(const std::string& text) {
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(pos) + "\n");
            break;
        }
        lines.push_back(text.substr(pos, nl - pos + 1));
        pos = nl + 1;
    }
    return lines;
}

std::string run_single_mpnn_design_json(ProteinMPNNEngine& eng,
                                        const cudesign::serve::JsonValue& req,
                                        const std::string& req_id) {
    using namespace cudesign::serve;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::string pdb_text = req.get_string("pdb", "");
    std::string pdb_path = req.get_string("pdb_path", "");
    BackbonePose pose;
    if (!pdb_text.empty()) {
        pose = parse_hlt_pdblines(split_lines_keep_nl(pdb_text), "inline");
    } else if (!pdb_path.empty()) {
        pose = parse_hlt_pdb(pdb_path);
    } else {
        throw std::runtime_error("mpnn design requires 'pdb' or 'pdb_path'");
    }

    int L = pose.length();
    if (L <= 0) throw std::runtime_error("Parsed PDB has zero CA residues");

    std::string loops = req.get_string("loops", "H1,H2,H3,L1,L2,L3");
    std::string chains_spec = req.get_string("chains_to_design", "");
    std::string design_pos_spec = req.get_string("design_positions", "");
    std::string binder_chain_str = req.get_string("binder_chain", "");
    std::string omit_str = req.get_string("omit", "CX");
    int num_seqs = req.get_int("num_seqs", 1);
    float temp = static_cast<float>(req.get_double("temp", 0.1));
    int seed = req.get_int("seed", 42);
    bool greedy = req.get_bool("greedy", temp <= 1e-5f);
    if (num_seqs < 1 || num_seqs > 512) throw std::runtime_error("num_seqs must be in [1, 512]");
    if (!greedy && !(temp > 0.0f)) throw std::runtime_error("temp must be > 0 when greedy=false");
    if (L > 4096) throw std::runtime_error("PDB length L exceeds maximum 4096");

    std::vector<float> X, mask, cm1;
    std::vector<int32_t> res_idx, chain_lbl, S1;
    build_pose_features(pose, loops, X, mask, res_idx, chain_lbl, S1, cm1);

    if (!design_pos_spec.empty()) {
        cm1.assign(L, 0.0f);
        char bch = binder_chain_str.empty() ? (pose.chain.empty() ? 'A' : pose.chain.back()) : binder_chain_str[0];
        std::vector<int> b_indices;
        for (int i = 0; i < L; ++i) {
            if (pose.chain[i] == bch) b_indices.push_back(i);
        }
        auto pos0 = parse_design_positions_1based(design_pos_spec);
        for (int p : pos0) {
            if (p >= 0 && p < static_cast<int>(b_indices.size())) {
                cm1[b_indices[p]] = 1.0f;
            }
        }
    } else if (!chains_spec.empty()) {
        cm1.assign(L, 0.0f);
        auto chs = split_csv(chains_spec);
        for (int i = 0; i < L; ++i) {
            for (const auto& c : chs) {
                if (!c.empty() && pose.chain[i] == c[0]) {
                    cm1[i] = 1.0f;
                    break;
                }
            }
        }
    }

    int num_designable = 0;
    for (int i = 0; i < L; ++i) {
        if (cm1[i] > 0.5f) ++num_designable;
    }
    if (num_designable == 0) {
        cm1.assign(L, 1.0f);
        num_designable = L;
    }

    MpnnSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy;
    opts.omit_AAs[20] = 1.0f;
    for (char c : omit_str) {
        int idx = aa1_to_mpnn(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        if (idx >= 0 && idx < 21) opts.omit_AAs[idx] = 1.0f;
    }

    eng.encode_backbone(L, X.data(), mask.data(), res_idx.data(), chain_lbl.data());

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    int B = num_seqs;
    std::vector<int32_t> S_true(static_cast<size_t>(B) * L);
    std::vector<float> cm(static_cast<size_t>(B) * L);
    std::vector<int32_t> order(static_cast<size_t>(B) * L);
    std::vector<float> uniforms(static_cast<size_t>(B) * L);
    for (int b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> keys(L);
        for (int i = 0; i < L; ++i) {
            S_true[static_cast<size_t>(b) * L + i] = S1[i];
            cm[static_cast<size_t>(b) * L + i] = cm1[i];
            keys[i] = {(cm1[i] + 0.0001f) * std::fabs(nd(rng)), i};
            uniforms[static_cast<size_t>(b) * L + i] = ud(rng);
        }
        std::sort(keys.begin(), keys.end());
        for (int i = 0; i < L; ++i) order[static_cast<size_t>(b) * L + i] = keys[i].second;
    }

    std::vector<int32_t> S_out(static_cast<size_t>(B) * L);
    std::vector<float> probs_out(static_cast<size_t>(B) * L * 21);
    eng.sample_batched(B, S_true.data(), cm.data(), order.data(), opts,
                       opts.greedy ? nullptr : uniforms.data(),
                       S_out.data(), probs_out.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string native_full(L, 'X');
    for (int i = 0; i < L; ++i) native_full[i] = MPNN_ALPHABET[S1[i]];

    std::ostringstream oss;
    oss << "{\"id\":" << json_escape(req_id)
        << ",\"ok\":true,\"L\":" << L
        << ",\"num_designable\":" << num_designable
        << ",\"num_seqs\":" << B
        << ",\"temperature\":" << fmt_double(temp, 6)
        << ",\"elapsed_ms\":" << fmt_double(ms, 3)
        << ",\"native_seq\":" << json_escape(native_full)
        << ",\"sequences\":[";
    for (int b = 0; b < B; ++b) {
        std::string full_seq(L, 'X');
        double nll_sum = 0.0;
        int match_cnt = 0;
        for (int i = 0; i < L; ++i) {
            int aa = S_out[static_cast<size_t>(b) * L + i];
            full_seq[i] = MPNN_ALPHABET[aa];
            if (cm1[i] > 0.5f) {
                if (aa == S1[i]) ++match_cnt;
                float p = probs_out[(static_cast<size_t>(b) * L + i) * 21 + aa];
                nll_sum += -std::log(std::max(p, 1e-8f));
            }
        }
        double score = num_designable > 0 ? (nll_sum / num_designable) : 0.0;
        double seqid = num_designable > 0 ? (static_cast<double>(match_cnt) / num_designable) : 1.0;
        if (b > 0) oss << ",";
        oss << "{\"sample\":" << b
            << ",\"seq\":" << json_escape(full_seq)
            << ",\"score\":" << fmt_double(score, 5)
            << ",\"seqid\":" << fmt_double(seqid, 5) << "}";
    }
    oss << "]}";
    return oss.str();
}

int run_serve(int argc, char** argv) {
    using namespace cudesign::serve;
    std::string weights_path;
    std::string model_name = "mpnn";
    int K = 48;
    PrecisionMode prec = PrecisionMode::Fast;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    if (weights_path.empty()) {
        fprintf(stderr, "serve requires --weights <file.cudw>\n");
        return 1;
    }

    MpnnConfig cfg;
    cfg.top_k = K;
    cfg.precision = prec;
    ProteinMPNNEngine eng;
    eng.load_weights(weights_path, cfg);

    auto ev = eng.enc_vmm_stats();
    auto dv = eng.dec_vmm_stats();
    emit_ready_banner(model_name, ev.vmm_active || dv.vmm_active,
                      (ev.physical_mapped_bytes + dv.physical_mapped_bytes) / (1024.0 * 1024.0),
                      std::string("\"backend\":\"metal\",\"device\":") + json_escape(eng.device_name()));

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
                auto es = eng.enc_vmm_stats();
                auto ds = eng.dec_vmm_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":" << json_escape(model_name)
                    << ",\"backend\":\"metal\",\"requests\":" << req_count
                    << ",\"vmm_active\":" << ((es.vmm_active || ds.vmm_active) ? "true" : "false")
                    << ",\"vmm_mapped_mb\":"
                    << fmt_double((es.physical_mapped_bytes + ds.physical_mapped_bytes) / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "trim") {
                size_t reclaimed = eng.trim_scratch();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "design") {
                std::string reply = run_single_mpnn_design_json(eng, req, req_id);
                ++req_count;
                emit_json_line(reply);
                continue;
            }
            if (op == "design_batch") {
                const auto& items = req.at("items");
                if (!items.is_array()) throw std::runtime_error("design_batch 'items' must be an array");
                if (items.arr.size() > 128) throw std::runtime_error("design_batch exceeds maximum 128 items");
                auto tb0 = std::chrono::high_resolution_clock::now();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"batch_size\":"
                    << items.arr.size() << ",\"results\":[";
                for (size_t idx = 0; idx < items.arr.size(); ++idx) {
                    if (idx > 0) oss << ",";
                    std::string item_id = items.arr[idx].get_id_string("id");
                    if (item_id.empty()) item_id = req_id + "_" + std::to_string(idx);
                    try {
                        oss << run_single_mpnn_design_json(eng, items.arr[idx], item_id);
                    } catch (const std::exception& ie) {
                        oss << "{\"id\":" << json_escape(item_id) << ",\"ok\":false,\"error\":"
                            << json_escape(ie.what()) << "}";
                    }
                    ++req_count;
                }
                auto tb1 = std::chrono::high_resolution_clock::now();
                double batch_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                oss << "],\"elapsed_ms\":" << fmt_double(batch_ms, 3) << "}";
                if (!emit_json_line(oss.str())) break;
                continue;
            }
            if (op == "multistate") {
                auto t0 = std::chrono::high_resolution_clock::now();
                const auto& pdbs_val = req.at("pdbs");
                if (!pdbs_val.is_array() || pdbs_val.arr.empty() || pdbs_val.arr.size() > 32) {
                    throw std::runtime_error("multistate requires 'pdbs' array with 1..32 states");
                }
                std::string design_pos_spec = req.get_string("design_positions", "");
                if (design_pos_spec.empty()) throw std::runtime_error("multistate requires 'design_positions'");
                std::string bch_str = req.get_string("binder_chain", "B");
                char binder_chain = bch_str.empty() ? 'B' : bch_str[0];
                int num_seqs = req.get_int("num_seqs", 16);
                float temp = static_cast<float>(req.get_double("temp", 0.1));
                std::string omit_str = req.get_string("omit", "CX");
                int seed = req.get_int("seed", 42);
                bool greedy = req.get_bool("greedy", false);
                if (num_seqs < 1 || num_seqs > 512) throw std::runtime_error("num_seqs must be in [1, 512]");
                if (!greedy && !(temp > 0.0f)) throw std::runtime_error("temp must be > 0 when greedy=false");

                auto design_pos0 = parse_design_positions_1based(design_pos_spec);
                int S_states = static_cast<int>(pdbs_val.arr.size());
                std::vector<float> state_w(S_states, 1.0f);
                if (req.has("state_weights") && req.at("state_weights").is_array()) {
                    const auto& sw = req.at("state_weights").arr;
                    if (static_cast<int>(sw.size()) != S_states) {
                        throw std::runtime_error("state_weights length mismatch");
                    }
                    for (int s = 0; s < S_states; ++s) {
                        if (!sw[s].is_number() || !std::isfinite(sw[s].num)) {
                            throw std::runtime_error("state_weights entries must be finite numbers");
                        }
                        state_w[s] = static_cast<float>(sw[s].num);
                    }
                }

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
                    if (!pdbs_val.arr[s].is_string()) {
                        throw std::runtime_error("multistate 'pdbs' entries must be strings");
                    }
                    const std::string& pentry = pdbs_val.arr[s].str;
                    if (pentry.find('\n') != std::string::npos) {
                        sdata[s].pose = parse_hlt_pdblines(split_lines_keep_nl(pentry), "state_" + std::to_string(s));
                    } else {
                        sdata[s].pose = parse_hlt_pdb(pentry);
                    }
                    int Ls = sdata[s].pose.length();
                    std::vector<float> cm_unused;
                    build_pose_features(sdata[s].pose, "", sdata[s].X, sdata[s].mask,
                                        sdata[s].res_idx, sdata[s].chain_lbl, sdata[s].S_true, cm_unused);
                    for (int i = 0; i < Ls; ++i) {
                        if (sdata[s].pose.chain[i] == binder_chain) sdata[s].binder_indices.push_back(i);
                    }
                    if (sdata[s].binder_indices.empty()) {
                        throw std::runtime_error("Binder chain not found in state " + std::to_string(s));
                    }
                    if (binder_len < 0) binder_len = static_cast<int>(sdata[s].binder_indices.size());
                    else if (static_cast<int>(sdata[s].binder_indices.size()) != binder_len) {
                        throw std::runtime_error("Binder chain length mismatch across states");
                    }
                    backbones[s] = {Ls, sdata[s].X.data(), sdata[s].mask.data(),
                                    sdata[s].res_idx.data(), sdata[s].chain_lbl.data(),
                                    sdata[s].S_true.data(), state_w[s]};
                }
                std::vector<std::vector<int32_t>> tied_groups;
                for (int bp : design_pos0) {
                    if (bp < 0 || bp >= binder_len) throw std::runtime_error("design_position out of binder range");
                    std::vector<int32_t> grp(S_states);
                    for (int s = 0; s < S_states; ++s) grp[s] = sdata[s].binder_indices[bp];
                    tied_groups.push_back(std::move(grp));
                }
                int G = static_cast<int>(tied_groups.size());
                MpnnSampleOptions opts;
                opts.temperature = temp;
                opts.greedy = greedy || (temp <= 1e-5f);
                opts.omit_AAs[20] = 1.0f;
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

                std::string native_seq(binder_len, 'X');
                for (int i = 0; i < binder_len; ++i) {
                    native_seq[i] = MPNN_ALPHABET[sdata[0].S_true[sdata[0].binder_indices[i]]];
                }
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"num_states\":" << S_states
                    << ",\"binder_len\":" << binder_len
                    << ",\"num_designable\":" << G
                    << ",\"num_seqs\":" << num_seqs
                    << ",\"temperature\":" << fmt_double(temp, 6)
                    << ",\"elapsed_ms\":" << fmt_double(ms, 3)
                    << ",\"native_seq\":" << json_escape(native_seq)
                    << ",\"sequences\":[";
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
                    if (b > 0) oss << ",";
                    oss << "{\"sample\":" << b << ",\"seq\":" << json_escape(bseq)
                        << ",\"score\":" << fmt_double(res.combined_scores[b], 5)
                        << ",\"seqid\":" << fmt_double(seqid, 5) << ",\"state_scores\":[";
                    for (int s = 0; s < S_states; ++s) {
                        if (s > 0) oss << ",";
                        oss << fmt_double(res.state_scores[s][b], 5);
                    }
                    oss << "]}";
                }
                oss << "]}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for mpnn daemon: " + op);
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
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
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
