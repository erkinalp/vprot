#include "boltzif_metal.hpp"
#include "serve_ipc.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cudesign::boltzgen;
using cudesign::metal::PrecisionMode;

namespace {

template <typename T>
std::vector<T> read_raw(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open " + p);
    std::streamoff pos = f.tellg();
    if (pos < 0) throw std::runtime_error("Failed to determine file size: " + p);
    size_t n = static_cast<size_t>(pos);
    if (n > (1ULL << 30)) throw std::runtime_error("Input file exceeds 1 GiB limit: " + p);
    if (n % sizeof(T) != 0) {
        throw std::runtime_error("File size not divisible by element size: " + p);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> out(n / sizeof(T));
    if (n > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
        if (!f) throw std::runtime_error("Short read on " + p);
    }
    return out;
}

template <typename T>
void write_raw(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to write " + p);
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

BoltzIFHostInputs load_fixture_inputs(const std::string& dir, int M, int N) {
    BoltzIFHostInputs in;
    in.M = M;
    in.N = N;
    in.atom_feats = read_raw<float>(dir + "/atom_feats.f32");
    in.ref_pos = read_raw<float>(dir + "/ref_pos.f32");
    in.atom_pad_mask = read_raw<float>(dir + "/atom_pad_mask.f32");
    in.ref_space_uid = read_raw<int32_t>(dir + "/ref_space_uid.i32");
    in.atom_to_tok_idx = read_raw<int32_t>(dir + "/atom_to_tok_idx.i32");
    in.res_type = read_raw<float>(dir + "/res_type.f32");
    in.profile_del = read_raw<float>(dir + "/profile_del.f32");
    in.method_feature = read_raw<int32_t>(dir + "/method_feature.i32");
    in.modified = read_raw<int32_t>(dir + "/modified.i32");
    in.cyclic = read_raw<float>(dir + "/cyclic.f32");
    in.mol_type = read_raw<int32_t>(dir + "/mol_type.i32");
    in.valid_mask = read_raw<uint8_t>(dir + "/valid_mask.u8");
    in.center_coords = read_raw<float>(dir + "/center_coords.f32");
    in.bb4_coords = read_raw<float>(dir + "/bb4_coords.f32");
    in.asym_id = read_raw<int32_t>(dir + "/asym_id.i32");
    in.res_index = read_raw<int32_t>(dir + "/res_index.i32");
    in.token_bonds = read_raw<float>(dir + "/token_bonds.f32");
    in.type_bonds = read_raw<int32_t>(dir + "/type_bonds.i32");
    in.design_mask = read_raw<uint8_t>(dir + "/design_mask.u8");
    in.res_type_clone = read_raw<int32_t>(dir + "/res_type_clone.i32");
    std::string cm_path = dir + "/constraint_mask.f32";
    if (std::filesystem::exists(cm_path)) {
        in.constraint_mask = read_raw<float>(cm_path);
    }
    return in;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int M = 0, N = 0, B = 1;
    float temp = 0.1f;
    bool greedy = true;
    PrecisionMode prec = PrecisionMode::Exact;  // verify defaults to strict FP32
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) { temp = std::stof(argv[++i]); greedy = false; }
        else if (a == "--greedy") greedy = true;
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty() || M <= 0 || N <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzif verify --weights <cudw> --fixture <dir> --out-dir <dir> --M <M> --N <N> [--B 1] [--greedy | --temp 0.1] [--exact | --fast]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzIFConfig cfg;
    cfg.precision = prec;
    BoltzIFEngine engine;
    engine.load_weights(weights, cfg);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture_inputs(fixture_dir, M, N);
    BoltzIFEncodedState dbg;
    engine.encode(in, &dbg);
    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<int32_t> forced_orders;
    std::string ord_path = fixture_dir + "/forced_orders.i32";
    if (std::filesystem::exists(ord_path)) forced_orders = read_raw<int32_t>(ord_path);

    std::vector<float> forced_u;
    std::string u_path = fixture_dir + "/forced_uniforms.f32";
    if (std::filesystem::exists(u_path)) forced_u = read_raw<float>(u_path);

    BoltzIFSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = greedy;

    std::vector<int32_t> out_toks;
    std::vector<float> out_logits;
    engine.sample_batched(B, in, opts, out_toks, &out_logits,
                          forced_orders.empty() ? nullptr : forced_orders.data(),
                          forced_u.empty() ? nullptr : forced_u.data());
    auto t3 = std::chrono::high_resolution_clock::now();

    write_raw(out_dir + "/cu_s_inputs.f32", dbg.h_s_inputs);
    write_raw(out_dir + "/cu_s_enc.f32", dbg.h_s_enc);
    write_raw(out_dir + "/cu_z_enc.f32", dbg.h_z_enc);
    write_raw(out_dir + "/cu_src_knn.i32", dbg.src_knn);
    write_raw(out_dir + "/cu_tokens.i32", out_toks);
    write_raw(out_dir + "/cu_logits.f32", out_logits);

    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double enc_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[cudesign-boltzif metal/%s] verify complete: M=%d N=%d Nv=%d K=%d B=%d | load=%.2fms encode=%.2fms decode=%.2fms -> %s (%s)\n",
           prec == PrecisionMode::Exact ? "exact" : "fast",
           M, N, dbg.N_valid, dbg.K, B, load_ms, enc_ms, dec_ms, out_dir.c_str(),
           engine.device_name().c_str());
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, fixture_dir;
    int M = 0, N = 0, B = 64, iters = 10;
    float temp = 0.1f;
    PrecisionMode prec = PrecisionMode::Fast;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--fixture" && i + 1 < argc) fixture_dir = argv[++i];
        else if (a == "--M" && i + 1 < argc) M = std::stoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = std::stoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) B = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    if (weights.empty() || fixture_dir.empty() || M <= 0 || N <= 0 || B <= 0 || iters <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzif bench --weights <cudw> --fixture <dir> --M <M> --N <N> [--B 64] [--iters 10] [--fast | --exact]\n");
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzIFConfig cfg;
    cfg.precision = prec;
    BoltzIFEngine engine;
    engine.load_weights(weights, cfg);
    auto t1 = std::chrono::high_resolution_clock::now();
    auto in = load_fixture_inputs(fixture_dir, M, N);

    BoltzIFSampleOptions opts;
    opts.temperature = temp;
    opts.greedy = false;
    std::vector<int32_t> out_toks;

    // Warmup
    engine.encode(in);
    engine.sample_batched(B, in, opts, out_toks);

    auto tb0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        opts.seed = 100 + it;
        engine.encode(in);
        engine.sample_batched(B, in, opts, out_toks);
    }
    auto tb1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / iters;
    double seq_per_s = (B * 1000.0) / avg_ms;

    double used_mib = 0.0, free_mib = 0.0, total_mib = 0.0;
    cudesign::serve::query_vram_mb(used_mib, free_mib, total_mib);
    printf("[cudesign-boltzif metal/%s] bench (%s): M=%d N=%d B=%d | load=%.2fms | avg=%.2fms (%.1f seq/s) | gpu_used=%.1f MiB\n",
           prec == PrecisionMode::Exact ? "exact" : "fast",
           engine.device_name().c_str(),
           M, N, B, load_ms, avg_ms, seq_per_s, used_mib);
    return 0;
}

char boltz_tok_to_aa(int32_t tok, int32_t mol_type) {
    if (mol_type == 1) {
        static const char kRna[5] = {'A', 'G', 'C', 'U', 'N'};
        if (tok >= 23 && tok <= 27) return kRna[tok - 23];
        return 'N';
    }
    if (mol_type == 2) {
        static const char kDna[5] = {'A', 'G', 'C', 'T', 'N'};
        if (tok >= 28 && tok <= 32) return kDna[tok - 28];
        return 'N';
    }
    static const char kProt[21] = {
        'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
        'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V', 'X'
    };
    if (tok >= 2 && tok <= 22) return kProt[tok - 2];
    return 'X';
}

int run_serve(int argc, char** argv) {
    using namespace cudesign::serve;
    std::string weights;
    PrecisionMode prec = PrecisionMode::Fast;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--exact") prec = PrecisionMode::Exact;
        else if (a == "--fast") prec = PrecisionMode::Fast;
    }
    if (weights.empty()) {
        fprintf(stderr, "Usage: cudesign-boltzif serve --weights <cudw> [--fast | --exact]\n");
        return 1;
    }

    BoltzIFConfig cfg;
    cfg.precision = prec;
    BoltzIFEngine engine;
    engine.load_weights(weights, cfg);
    auto vs = engine.vmm_stats();
    emit_ready_banner("boltzif", vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0),
                      std::string("\"backend\":\"metal\",\"device\":") + json_escape(engine.device_name()));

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
            std::string op = req.get_string("op", "ifold");
            if (op == "quit") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"bye\"}";
                emit_json_line(oss.str());
                break;
            }
            if (op == "ping") {
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                auto s = engine.vmm_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"boltzif\",\"backend\":\"metal\",\"requests\":" << req_count
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "trim") {
                size_t reclaimed = engine.trim_scratch();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "ifold" || op == "design") {
                std::string fixture_dir = req.get_string("fixture_dir", "");
                int M = req.get_int("M", 0);
                int N = req.get_int("N", 0);
                int B = req.get_int("num_seqs", req.get_int("B", 1));
                float temp = static_cast<float>(req.get_double("temp", 0.1));
                bool greedy = req.get_bool("greedy", temp <= 1e-5f);
                uint64_t seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                if (fixture_dir.empty() || M <= 0 || M % 32 != 0 || N <= 0 || N > 4096) {
                    throw std::runtime_error("boltzif requires fixture_dir, M > 0 (multiple of 32), 0 < N <= 4096");
                }
                if (B < 1 || B > 512) throw std::runtime_error("boltzif num_seqs must be in [1, 512]");
                if (!greedy && !(temp > 0.0f)) throw std::runtime_error("boltzif temp must be > 0 when greedy=false");
                auto t0 = std::chrono::high_resolution_clock::now();
                auto in = load_fixture_inputs(fixture_dir, M, N);
                engine.encode(in);
                BoltzIFSampleOptions opts;
                opts.temperature = temp;
                opts.greedy = greedy;
                opts.seed = seed;
                std::vector<int32_t> out_toks;
                engine.sample_batched(B, in, opts, out_toks);
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"M\":" << M << ",\"N\":" << N << ",\"num_seqs\":" << B
                    << ",\"elapsed_ms\":" << fmt_double(ms, 3) << ",\"sequences\":[";
                for (int b = 0; b < B; ++b) {
                    std::string seq;
                    seq.reserve(N);
                    for (int t = 0; t < N; ++t) {
                        if (in.mol_type[t] >= 0 && in.mol_type[t] <= 2) {
                            seq.push_back(boltz_tok_to_aa(out_toks[static_cast<size_t>(b) * N + t], in.mol_type[t]));
                        }
                    }
                    if (b > 0) oss << ",";
                    oss << "{\"sample\":" << b << ",\"seq\":" << json_escape(seq) << "}";
                }
                oss << "]}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for boltzif daemon: " + op);
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = (argc >= 2) ? argv[1] : "";
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        fprintf(stderr,
                "cudesign-boltzif (Apple Silicon Metal): Native BoltzIF all-atom inverse folding engine\n"
                "Subcommands:\n"
                "  verify   Verify exact FP32 parity against upstream boltzgen1_ifold.ckpt fixture\n"
                "  bench    Benchmark batched all-atom inverse folding throughput (seq/s)\n"
                "  serve    Persistent resident JSON-over-stdio inverse folding daemon\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
