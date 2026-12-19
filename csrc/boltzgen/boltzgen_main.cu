#include "boltzgen_engine.cuh"
#include "boltzif_engine.cuh"
#include "serve_ipc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cudesign::boltzgen;

namespace {

constexpr const char* kCanonAA = "ARNDCQEGHILKMFPSTWYV";
constexpr const char* kRnaBases = "AGCUN";
constexpr const char* kDnaBases = "AGCTN";

char token_id_to_symbol(int32_t tok, int32_t mol_type) {
    if (mol_type == 0) {
        if (tok >= 2 && tok < 22) return kCanonAA[tok - 2];
        return 'X';
    }
    if (mol_type == 1) { // RNA: 23..27 -> A,G,C,U,N
        if (tok >= 23 && tok < 28) return kRnaBases[tok - 23];
        return 'N';
    }
    if (mol_type == 2) { // DNA: 28..32 -> DA,DG,DC,DT,DN
        if (tok >= 28 && tok < 33) return kDnaBases[tok - 28];
        return 'N';
    }
    return 'X';
}

const char* mol_type_to_kind(int32_t mol_type) {
    if (mol_type == 0) return "protein";
    if (mol_type == 1) return "rna";
    if (mol_type == 2) return "dna";
    return "ligand";
}

int unk_token_for_mol_type(int32_t mol_type) {
    if (mol_type == 1) return 27; // RNA N
    if (mol_type == 2) return 32; // DNA DN
    return 22;                    // Protein UNK
}

std::string require_arg(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for flag: " + flag);
    }
    return argv[++i];
}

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
    if (!f) throw std::runtime_error("Write failed for " + p);
}

BoltzGenHostInputs load_fixture(const std::string& dir, int M, int N, int S_msa) {
    BoltzGenHostInputs in;
    in.M = M;
    in.N = N;
    in.S_msa = S_msa;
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
    in.design_mask = read_raw<int32_t>(dir + "/design_mask.i32");
    in.binding_type = read_raw<int32_t>(dir + "/binding_type.i32");
    in.ss_type = read_raw<int32_t>(dir + "/ss_type.i32");
    in.token_pad_mask = read_raw<float>(dir + "/token_pad_mask.f32");
    in.feature_asym_id = read_raw<int32_t>(dir + "/feature_asym_id.i32");
    in.feature_res_index = read_raw<int32_t>(dir + "/feature_res_index.i32");
    in.entity_id = read_raw<int32_t>(dir + "/entity_id.i32");
    in.token_index = read_raw<int32_t>(dir + "/token_index.i32");
    in.sym_id = read_raw<int32_t>(dir + "/sym_id.i32");
    in.token_bonds = read_raw<float>(dir + "/token_bonds.f32");
    in.type_bonds = read_raw<int32_t>(dir + "/type_bonds.i32");
    in.contact_conditioning = read_raw<float>(dir + "/contact_conditioning.f32");
    in.contact_threshold = read_raw<float>(dir + "/contact_threshold.f32");
    in.token_distance_mask = read_raw<float>(dir + "/token_distance_mask.f32");
    in.center_coords = read_raw<float>(dir + "/center_coords.f32");
    in.bb4_coords = read_raw<float>(dir + "/bb4_coords.f32");
    in.msa_feat = read_raw<float>(dir + "/msa_feat.f32");
    in.msa_mask = read_raw<float>(dir + "/msa_mask.f32");
    return in;
}

// Build resident BoltzIFHostInputs from a BoltzGenHostInputs fixture + sampled [M, 3] atom coords.
// Compacts out non-backbone fake sidechain atoms on designed polymer tokens (matching BoltzIF's
// `backbone_only=True, atom14=False` training representation) and re-pads M to a multiple of 32.
BoltzIFHostInputs build_boltzif_inputs(const BoltzGenHostInputs& bg,
                                       const float* sampled_coords,
                                       const std::vector<int32_t>& tok_to_center,
                                       const std::vector<int32_t>& tok_to_bb4,
                                       const std::vector<uint8_t>& tok_resolved_mask,
                                       const std::vector<uint8_t>& backbone_mask) {
    int M = bg.M;
    int N = bg.N;
    BoltzIFHostInputs bif;
    bif.N = N;
    bif.res_type = bg.res_type;
    bif.profile_del = bg.profile_del;
    bif.method_feature = bg.method_feature;
    bif.modified = bg.modified;
    bif.cyclic = bg.cyclic;
    bif.mol_type = bg.mol_type;
    bif.asym_id = bg.feature_asym_id;
    bif.res_index = bg.feature_res_index;
    bif.token_bonds = bg.token_bonds;
    bif.type_bonds = bg.type_bonds;

    bif.valid_mask.resize(static_cast<size_t>(N));
    bif.design_mask.resize(static_cast<size_t>(N));
    bif.res_type_clone.resize(static_cast<size_t>(N));
    bool has_resolved = (static_cast<int>(tok_resolved_mask.size()) == N);
    for (int t = 0; t < N; ++t) {
        bool pad_ok = (bg.token_pad_mask[t] > 0.5f);
        bool res_ok = has_resolved ? (tok_resolved_mask[t] != 0) : true;
        bif.valid_mask[t] = (pad_ok && res_ok) ? 1 : 0;
        bif.design_mask[t] = (bg.design_mask[t] != 0) ? 1 : 0;
        int best_tok = unk_token_for_mol_type(bg.mol_type[t]);
        float best_val = -1e30f;
        for (int k = 0; k < 33; ++k) {
            float v = bg.res_type[static_cast<size_t>(t) * 33 + k];
            if (v > best_val) { best_val = v; best_tok = k; }
        }
        bif.res_type_clone[t] = best_tok;
        if (bif.design_mask[t]) {
            int unk = unk_token_for_mol_type(bg.mol_type[t]);
            for (int k = 0; k < 33; ++k) bif.res_type[static_cast<size_t>(t) * 33 + k] = (k == unk) ? 1.0f : 0.0f;
            for (int k = 0; k < 34; ++k) bif.profile_del[static_cast<size_t>(t) * 34 + k] = 0.0f;
        }
    }

    // Build token->atom lists on the uncompacted atom14 grid (needed for fallback extraction & compaction)
    std::vector<std::vector<int>> tok_atoms(static_cast<size_t>(N));
    for (int m = 0; m < M; ++m) {
        if (bg.atom_pad_mask[m] <= 0.5f) continue;
        int t = bg.atom_to_tok_idx[m];
        if (t >= 0 && t < N) tok_atoms[t].push_back(m);
    }

    // 1. Extract center_coords [N, 3] and bb4_coords [N, 4, 3] directly from sampled [M, 3] coordinates
    bif.center_coords.assign(static_cast<size_t>(N) * 3, 0.0f);
    bif.bb4_coords.assign(static_cast<size_t>(N) * 12, 0.0f);
    for (int t = 0; t < N; ++t) {
        int c_atom = -1;
        if (static_cast<int>(tok_to_center.size()) == N) {
            c_atom = tok_to_center[t];
        } else if (!tok_atoms[t].empty()) {
            // Protein CA is atom 1 (N, CA, C, O); DNA/RNA rep atom is C1' (index 0 in bb4)
            c_atom = (bg.mol_type[t] == 0 && tok_atoms[t].size() >= 2) ? tok_atoms[t][1] : tok_atoms[t][0];
        }
        if (c_atom >= 0 && c_atom < M) {
            for (int c = 0; c < 3; ++c) bif.center_coords[t * 3 + c] = sampled_coords[c_atom * 3 + c];
        }
        for (int b4 = 0; b4 < 4; ++b4) {
            int a_idx = -1;
            if (static_cast<int>(tok_to_bb4.size()) == N * 4) {
                a_idx = tok_to_bb4[t * 4 + b4];
            } else if (!tok_atoms[t].empty()) {
                size_t k = std::min<size_t>(static_cast<size_t>(b4), tok_atoms[t].size() - 1);
                a_idx = tok_atoms[t][k];
            }
            if (a_idx >= 0 && a_idx < M) {
                for (int c = 0; c < 3; ++c) {
                    bif.bb4_coords[(t * 4 + b4) * 3 + c] = sampled_coords[a_idx * 3 + c];
                }
            }
        }
    }

    // 2. Compact atom14 -> backbone_only for designed polymer tokens (BoltzIF expects backbone_only=True!)
    bool has_bb_mask = (static_cast<int>(backbone_mask.size()) == M);
    std::vector<int> tok_seen(static_cast<size_t>(N), 0);
    std::vector<int> kept_atoms;
    kept_atoms.reserve(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        if (bg.atom_pad_mask[m] <= 0.5f) continue;
        int t = bg.atom_to_tok_idx[m];
        if (t < 0 || t >= N) continue;
        int local_k = tok_seen[t]++;
        bool keep = true;
        if (bif.design_mask[t] && bg.mol_type[t] <= 2) {
            if (has_bb_mask) {
                keep = (backbone_mask[m] != 0);
            } else if (bg.mol_type[t] == 0) {
                keep = (local_k < 4); // N, CA, C, O backbone atoms
            }
        }
        if (keep) kept_atoms.push_back(m);
    }

    int M_valid = static_cast<int>(kept_atoms.size());
    int M_if = ((std::max(M_valid, 1) + 31) / 32) * 32;
    bif.M = M_if;
    bif.atom_feats.assign(static_cast<size_t>(M_if) * 388, 0.0f);
    bif.ref_pos.assign(static_cast<size_t>(M_if) * 3, 0.0f);
    bif.atom_pad_mask.assign(static_cast<size_t>(M_if), 0.0f);
    bif.ref_space_uid.assign(static_cast<size_t>(M_if), 0);
    bif.atom_to_tok_idx.assign(static_cast<size_t>(M_if), -1);

    for (int dst = 0; dst < M_valid; ++dst) {
        int src = kept_atoms[dst];
        int t = bg.atom_to_tok_idx[src];
        const float* af_src = bg.atom_feats.data() + static_cast<size_t>(src) * 388;
        float* af_dst = bif.atom_feats.data() + static_cast<size_t>(dst) * 388;
        std::copy(af_src, af_src + 388, af_dst);
        for (int c = 0; c < 3; ++c) {
            float rp = bif.design_mask[t] ? 0.0f : bg.ref_pos[src * 3 + c];
            bif.ref_pos[dst * 3 + c] = rp;
            af_dst[c] = rp; // first 3 cols of atom_feats are ref_pos
        }
        bif.atom_pad_mask[dst] = 1.0f;
        bif.ref_space_uid[dst] = bg.ref_space_uid[src];
        bif.atom_to_tok_idx[dst] = t;
    }
    return bif;
}

int run_verify(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3, batch_verify = 0;
    float sigma = 16.0f;
    bool test_graph = true;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--M") M = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--N") N = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--S") S_msa = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--recycles") recycles = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--sigma") sigma = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--batch-verify") batch_verify = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--no-cuda-graph") test_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for verify: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty() || M <= 0 || N <= 0 || recycles < 0) {
        fprintf(stderr, "Usage: cudesign-boltzgen verify --weights <cudw> --fixture <dir> --out-dir <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--sigma 16.0] [--batch-verify 4] [--fast|--exact]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine engine;
    engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    BoltzGenDebugDump dbg;
    engine.prepare_design(in, recycles, &dbg);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto r_noisy = read_raw<float>(fixture_dir + "/r_noisy.f32");
    if (r_noisy.size() != static_cast<size_t>(M) * 3) {
        throw std::runtime_error("r_noisy.f32 size mismatch (got " + std::to_string(r_noisy.size()) +
                                 ", expected " + std::to_string(static_cast<size_t>(M) * 3) + ")");
    }
    std::vector<float> x_den_eager, r_upd_eager;
    engine.denoise_step(r_noisy.data(), sigma, /*use_cuda_graph=*/false, x_den_eager, &r_upd_eager);
    auto t3 = std::chrono::high_resolution_clock::now();

    float graph_max_diff = 0.0f;
    if (test_graph) {
        std::vector<float> x_den_graph;
        engine.denoise_step(r_noisy.data(), sigma, /*use_cuda_graph=*/true, x_den_graph);
        for (size_t i = 0; i < x_den_eager.size(); ++i) {
            graph_max_diff = std::max(graph_max_diff, std::fabs(x_den_eager[i] - x_den_graph[i]));
        }
    }

    float batch_max_diff = 0.0f;
    float batch_graph_diff = 0.0f;
    if (batch_verify > 1) {
        size_t stride = static_cast<size_t>(M) * 3;
        std::vector<float> r_batch(static_cast<size_t>(batch_verify) * stride);
        std::vector<std::vector<float>> ref_singles(static_cast<size_t>(batch_verify));
        for (int b = 0; b < batch_verify; ++b) {
            for (size_t i = 0; i < stride; ++i) {
                r_batch[static_cast<size_t>(b) * stride + i] =
                    r_noisy[i] + 0.1f * static_cast<float>(b) * std::sin(0.013f * static_cast<float>(i + b));
            }
            engine.denoise_step(r_batch.data() + static_cast<size_t>(b) * stride, sigma, false, ref_singles[b]);
        }
        std::vector<float> x_batch_eager, x_batch_graph;
        engine.denoise_step_batched(batch_verify, r_batch.data(), sigma, false, x_batch_eager);
        for (int b = 0; b < batch_verify; ++b) {
            for (size_t i = 0; i < stride; ++i) {
                float d = std::fabs(x_batch_eager[static_cast<size_t>(b) * stride + i] - ref_singles[b][i]);
                batch_max_diff = std::max(batch_max_diff, d);
            }
        }
        if (test_graph) {
            engine.denoise_step_batched(batch_verify, r_batch.data(), sigma, true, x_batch_graph);
            for (size_t i = 0; i < x_batch_eager.size(); ++i) {
                batch_graph_diff = std::max(batch_graph_diff, std::fabs(x_batch_eager[i] - x_batch_graph[i]));
            }
        }
        printf("[cudesign-boltzgen] batch-verify (B=%d, %s): batch_vs_single_max_diff=%.3e | batch_graph_vs_eager=%.3e\n",
               batch_verify, fast_mode ? "bf16-fast" : "fp32-exact", batch_max_diff, batch_graph_diff);
    }

    write_raw(out_dir + "/cu_s_inputs.f32", dbg.s_inputs);
    write_raw(out_dir + "/cu_rel_pos.f32", dbg.rel_pos);
    write_raw(out_dir + "/cu_z_init.f32", dbg.z_init);
    write_raw(out_dir + "/cu_td_a_ij.f32", dbg.td_a_ij);
    write_raw(out_dir + "/cu_s_trunk.f32", dbg.s_trunk);
    write_raw(out_dir + "/cu_z_trunk.f32", dbg.z_trunk);
    write_raw(out_dir + "/cu_dc_q.f32", dbg.dc_q);
    write_raw(out_dir + "/cu_dc_c.f32", dbg.dc_c);
    write_raw(out_dir + "/cu_dc_tok_bias.f32", dbg.dc_tok_bias);
    write_raw(out_dir + "/cu_r_update.f32", r_upd_eager);
    write_raw(out_dir + "/cu_x_denoised.f32", x_den_eager);
    BoltzGenSamplerParams sp500;
    sp500.num_sampling_steps = 500;
    write_raw(out_dir + "/cu_sigmas_500.f32", BoltzGenEngine::build_sigma_schedule(sp500));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double step_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[cudesign-boltzgen] verify complete: M=%d N=%d S=%d rec=%d | load=%.1fms trunk+cond=%.1fms step=%.2fms | graph_vs_eager=%.3e | gpu_used=%.1f MiB\n",
           M, N, S_msa, recycles, load_ms, trunk_ms, step_ms, graph_max_diff, used_mib);
    return 0;
}

int run_bench(int argc, char** argv) {
    std::string weights, fixture_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3, steps = 50, batch_size = 1;
    bool use_graph = true;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--M") M = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--N") N = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--S") S_msa = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--recycles") recycles = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") batch_size = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--no-cuda-graph") use_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for bench: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || fixture_dir.empty() || M <= 0 || N <= 0 || steps <= 0 || recycles < 0 || batch_size <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzgen bench --weights <cudw> --fixture <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--steps 50] [--batch-size 1] [--fast|--exact]\n");
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine engine;
    engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    // Warmup trunk once before timing steady-state trunk+cond
    engine.prepare_design(in, recycles);
    auto t1b = std::chrono::high_resolution_clock::now();
    engine.prepare_design(in, recycles);
    auto t2 = std::chrono::high_resolution_clock::now();

    BoltzGenSamplerParams sp;
    sp.num_sampling_steps = steps;
    std::vector<float> coords;
    // Warmup graph capture on 1 batched step
    std::vector<float> dummy_r(static_cast<size_t>(batch_size) * M * 3, 0.0f), dummy_out;
    engine.denoise_step_batched(batch_size, dummy_r.data(), 16.0f, use_graph, dummy_out);

    auto t3 = std::chrono::high_resolution_clock::now();
    engine.sample_trajectories_batched(batch_size, sp, 42, use_graph, coords);
    auto t4 = std::chrono::high_resolution_clock::now();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1b).count();
    double diff_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    double ms_per_step = diff_ms / steps;
    double ms_per_design = diff_ms / batch_size;
    double designs_per_min = 60000.0 / ms_per_design;
    printf("[cudesign-boltzgen] bench (%s): M=%d N=%d rec=%d steps=%d B=%d graph=%d | load=%.1fms trunk+cond=%.1fms diff=%.1fms (%.2fms/step, %.1fms/design, %.1f designs/min) | gpu_used=%.1f MiB\n",
           fast_mode ? "bf16-fast" : "fp32-exact", M, N, recycles, steps, batch_size, use_graph ? 1 : 0,
           load_ms, trunk_ms, diff_ms, ms_per_step, ms_per_design, designs_per_min, used_mib);
    return 0;
}

int run_sample(int argc, char** argv) {
    std::string weights, fixture_dir, out_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3, steps = 500, num_designs = 4, batch_size = 4;
    uint64_t seed = 42;
    bool use_graph = true;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--M") M = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--N") N = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--S") S_msa = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--recycles") recycles = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--num-designs") num_designs = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") batch_size = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--seed") seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--no-cuda-graph") use_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for sample: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || fixture_dir.empty() || out_dir.empty() || M <= 0 || N <= 0 || steps <= 0 ||
        recycles < 0 || num_designs <= 0 || batch_size <= 0) {
        fprintf(stderr, "Usage: cudesign-boltzgen sample --weights <cudw> --fixture <dir> --out-dir <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--steps 500] [--num-designs 4] [--batch-size 4] [--seed 42] [--fast|--exact]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);
    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine engine;
    engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    engine.prepare_design(in, recycles);
    auto t2 = std::chrono::high_resolution_clock::now();

    BoltzGenSamplerParams sp;
    sp.num_sampling_steps = steps;
    size_t stride = static_cast<size_t>(M) * 3;
    int done = 0;
    while (done < num_designs) {
        int cur_b = std::min(batch_size, num_designs - done);
        std::vector<float> coords;
        uint64_t batch_seed = seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;
        engine.sample_trajectories_batched(cur_b, sp, batch_seed, use_graph, coords);
        for (int b = 0; b < cur_b; ++b) {
            char fname[64];
            snprintf(fname, sizeof(fname), "/design_%04d_coords.f32", done + b);
            std::vector<float> single(coords.begin() + static_cast<ptrdiff_t>(b * stride),
                                      coords.begin() + static_cast<ptrdiff_t>((b + 1) * stride));
            write_raw(out_dir + fname, single);
        }
        done += cur_b;
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double edm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    printf("[cudesign-boltzgen] sample (%s): num_designs=%d B=%d steps=%d | load=%.1fms trunk+cond=%.1fms edm=%.1fms (%.1fms/design) | gpu_used=%.1f MiB\n",
           fast_mode ? "bf16-fast" : "fp32-exact", num_designs, batch_size, steps,
           load_ms, trunk_ms, edm_ms, edm_ms / num_designs, used_mib);
    return 0;
}

int run_all(int argc, char** argv) {
    std::string weights, if_weights, fixture_dir, out_dir;
    int M = 0, N = 0, S_msa = 1, recycles = 3, steps = 500;
    int num_designs = 4, batch_size = 4, seqs_per_design = 4;
    float temp = 0.1f;
    bool greedy = false;
    uint64_t seed = 42;
    bool use_graph = true;
    bool fast_mode = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights") weights = require_arg(i, argc, argv, a);
        else if (a == "--if-weights") if_weights = require_arg(i, argc, argv, a);
        else if (a == "--fixture") fixture_dir = require_arg(i, argc, argv, a);
        else if (a == "--out-dir") out_dir = require_arg(i, argc, argv, a);
        else if (a == "--M") M = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--N") N = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--S") S_msa = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--recycles") recycles = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--steps") steps = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--num-designs") num_designs = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--batch-size") batch_size = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--seqs-per-design") seqs_per_design = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--temp") temp = std::stof(require_arg(i, argc, argv, a));
        else if (a == "--greedy") greedy = true;
        else if (a == "--seed") seed = std::stoull(require_arg(i, argc, argv, a));
        else if (a == "--no-cuda-graph") use_graph = false;
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
        else { fprintf(stderr, "Unknown flag for run-all: %s\n", a.c_str()); return 1; }
    }
    if (weights.empty() || if_weights.empty() || fixture_dir.empty() || out_dir.empty() ||
        M <= 0 || N <= 0 || steps <= 0 || recycles < 0 || num_designs <= 0 || batch_size <= 0 ||
        seqs_per_design <= 0 || temp <= 0.0f) {
        fprintf(stderr,
                "Usage: cudesign-boltzgen run-all --weights <boltzgen.cudw> --if-weights <boltzif.cudw> "
                "--fixture <dir> --out-dir <dir> --M <M> --N <N> [--S 1] [--recycles 3] [--steps 500] "
                "[--num-designs 4] [--batch-size 4] [--seqs-per-design 4] [--temp 0.1] [--greedy] [--seed 42] [--fast|--exact]\n");
        return 1;
    }

    std::filesystem::create_directories(out_dir);

    auto t0 = std::chrono::high_resolution_clock::now();
    BoltzGenEngine bg_engine;
    bg_engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    BoltzIFEngine bif_engine;
    bif_engine.load_weights(if_weights);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto in = load_fixture(fixture_dir, M, N, S_msa);
    std::vector<int32_t> tok_to_center, tok_to_bb4;
    std::vector<uint8_t> tok_resolved_mask, backbone_mask;

    if (std::filesystem::exists(fixture_dir + "/token_to_rep_atom.i32")) {
        tok_to_center = read_raw<int32_t>(fixture_dir + "/token_to_rep_atom.i32");
    } else if (std::filesystem::exists(fixture_dir + "/token_to_center_atom.i32")) {
        tok_to_center = read_raw<int32_t>(fixture_dir + "/token_to_center_atom.i32");
    }
    if (!tok_to_center.empty() && static_cast<int>(tok_to_center.size()) != N) {
        throw std::runtime_error("token_to_rep_atom/token_to_center_atom length mismatch");
    }

    if (std::filesystem::exists(fixture_dir + "/token_to_bb4_atoms.i32")) {
        tok_to_bb4 = read_raw<int32_t>(fixture_dir + "/token_to_bb4_atoms.i32");
        if (static_cast<int>(tok_to_bb4.size()) != N * 4) {
            throw std::runtime_error("token_to_bb4_atoms.i32 length mismatch");
        }
    }
    if (std::filesystem::exists(fixture_dir + "/token_resolved_mask.u8")) {
        tok_resolved_mask = read_raw<uint8_t>(fixture_dir + "/token_resolved_mask.u8");
        if (static_cast<int>(tok_resolved_mask.size()) != N) {
            throw std::runtime_error("token_resolved_mask.u8 length mismatch");
        }
    }
    if (std::filesystem::exists(fixture_dir + "/backbone_mask.u8")) {
        backbone_mask = read_raw<uint8_t>(fixture_dir + "/backbone_mask.u8");
        if (static_cast<int>(backbone_mask.size()) != M) {
            throw std::runtime_error("backbone_mask.u8 length mismatch");
        }
    }

    bg_engine.prepare_design(in, recycles);
    auto t2 = std::chrono::high_resolution_clock::now();

    // Stage 1: Batched CUDA-Graphed EDM Backbone Generation
    BoltzGenSamplerParams sp;
    sp.num_sampling_steps = steps;
    size_t stride = static_cast<size_t>(M) * 3;
    std::vector<float> all_coords(static_cast<size_t>(num_designs) * stride);
    int done = 0;
    while (done < num_designs) {
        int cur_b = std::min(batch_size, num_designs - done);
        std::vector<float> batch_coords;
        uint64_t batch_seed = seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;
        bg_engine.sample_trajectories_batched(cur_b, sp, batch_seed, use_graph, batch_coords);
        std::copy(batch_coords.begin(), batch_coords.end(),
                  all_coords.begin() + static_cast<ptrdiff_t>(done * stride));
        done += cur_b;
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    // Stage 2: Resident GPU BoltzIF Inverse Folding (zero reload, zero intermediate PDB!)
    struct ChainEntry {
        std::string kind;
        std::string seq;
    };
    struct DesignRecord {
        int design_idx;
        std::string coords_file;
        std::vector<std::map<int, ChainEntry>> seq_chains;
    };
    std::vector<DesignRecord> records;
    records.reserve(static_cast<size_t>(num_designs));

    for (int d = 0; d < num_designs; ++d) {
        const float* coords_d = all_coords.data() + static_cast<size_t>(d) * stride;
        char fname[64];
        snprintf(fname, sizeof(fname), "design_%04d_coords.f32", d);
        std::vector<float> single(coords_d, coords_d + stride);
        write_raw(out_dir + "/" + fname, single);

        auto bif_in = build_boltzif_inputs(in, coords_d, tok_to_center, tok_to_bb4, tok_resolved_mask, backbone_mask);
        bif_engine.encode(bif_in);

        BoltzIFSampleOptions sopts;
        sopts.temperature = temp;
        sopts.greedy = greedy;
        sopts.seed = seed + static_cast<uint64_t>(d) * 1000003ULL;
        std::vector<int32_t> tokens;
        bif_engine.sample_batched(seqs_per_design, bif_in, sopts, tokens);

        DesignRecord rec;
        rec.design_idx = d;
        rec.coords_file = fname;
        rec.seq_chains.resize(static_cast<size_t>(seqs_per_design));
        for (int s = 0; s < seqs_per_design; ++s) {
            for (int t = 0; t < N; ++t) {
                if (in.token_pad_mask[t] <= 0.5f) continue;
                int32_t mt = in.mol_type[t];
                if (mt > 2) continue; // polymer chains (protein=0, rna=1, dna=2)
                int asym = in.feature_asym_id[t];
                auto& entry = rec.seq_chains[s][asym];
                if (entry.kind.empty()) entry.kind = mol_type_to_kind(mt);
                entry.seq.push_back(token_id_to_symbol(tokens[static_cast<size_t>(s) * N + t], mt));
            }
        }
        records.push_back(std::move(rec));
    }
    auto t4 = std::chrono::high_resolution_clock::now();

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double trunk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double edm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double bif_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    double total_ms = std::chrono::duration<double, std::milli>(t4 - t0).count();

    // Emit clean JSON manifest for downstream Boltz-2 refolding / ranking
    std::ofstream jf(out_dir + "/designs.json");
    if (!jf) throw std::runtime_error("Failed to open designs.json for writing");
    jf << "{\n";
    jf << "  \"mode\": \"" << (fast_mode ? "bf16-fast" : "fp32-exact") << "\",\n";
    jf << "  \"M\": " << M << ", \"N\": " << N << ", \"recycles\": " << recycles
       << ", \"steps\": " << steps << ", \"num_designs\": " << num_designs
       << ", \"batch_size\": " << batch_size << ", \"seqs_per_design\": " << seqs_per_design << ",\n";
    jf << "  \"timing_ms\": {\"load\": " << load_ms << ", \"trunk_cond\": " << trunk_ms
       << ", \"edm\": " << edm_ms << ", \"boltzif\": " << bif_ms << ", \"total\": " << total_ms << "},\n";
    jf << "  \"gpu_used_mib\": " << used_mib << ",\n";
    jf << "  \"designs\": [\n";
    for (size_t d = 0; d < records.size(); ++d) {
        const auto& rec = records[d];
        jf << "    {\"design_idx\": " << rec.design_idx << ", \"coords_file\": \"" << rec.coords_file << "\", \"sequences\": [\n";
        for (size_t s = 0; s < rec.seq_chains.size(); ++s) {
            jf << "      {\"seq_idx\": " << s << ", \"chains\": {";
            size_t ci = 0;
            for (const auto& kv : rec.seq_chains[s]) {
                if (ci++ > 0) jf << ", ";
                jf << "\"" << kv.first << "\": \"" << kv.second.seq << "\"";
            }
            jf << "}, \"chain_kinds\": {";
            ci = 0;
            for (const auto& kv : rec.seq_chains[s]) {
                if (ci++ > 0) jf << ", ";
                jf << "\"" << kv.first << "\": \"" << kv.second.kind << "\"";
            }
            jf << "}}" << (s + 1 < rec.seq_chains.size() ? "," : "") << "\n";
        }
        jf << "    ]}" << (d + 1 < records.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    if (!jf) throw std::runtime_error("Failed to flush designs.json");

    printf("[cudesign-boltzgen] run-all (%s): designs=%d (B=%d, steps=%d) x %d seqs = %d candidates | "
           "load=%.1fms trunk+cond=%.1fms edm=%.1fms boltzif=%.1fms total=%.1fms | gpu_used=%.1f MiB\n",
           fast_mode ? "bf16-fast" : "fp32-exact", num_designs, batch_size, steps, seqs_per_design,
           num_designs * seqs_per_design, load_ms, trunk_ms, edm_ms, bif_ms, total_ms, used_mib);
    return 0;
}

int run_serve(int argc, char** argv) {
    using namespace cudesign::serve;
    std::string weights, if_weights;
    bool fast_mode = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights = argv[++i];
        else if (a == "--if-weights" && i + 1 < argc) if_weights = argv[++i];
        else if (a == "--fast") fast_mode = true;
        else if (a == "--exact") fast_mode = false;
    }
    if (weights.empty()) {
        fprintf(stderr, "Usage: cudesign-boltzgen serve --weights <bg.cudw> [--if-weights <if.cudw>] [--fast|--exact]\n");
        return 1;
    }

    BoltzGenEngine bg_engine;
    bg_engine.load_weights(weights, BoltzGenConfig{}, fast_mode);
    BoltzIFEngine bif_engine;
    bool has_if = !if_weights.empty();
    if (has_if) {
        bif_engine.load_weights(if_weights);
    }

    auto vs = bg_engine.vmm_stats();
    emit_ready_banner("boltzgen", vs.vmm_active, vs.physical_mapped_bytes / (1024.0 * 1024.0),
                      std::string("\"has_boltzif\":") + (has_if ? "true" : "false") +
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
                auto s = bg_engine.vmm_stats();
                auto dgs = bg_engine.diff_graph_stats();
                auto pgs = bg_engine.pf_graph_stats();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model\":\"boltzgen\",\"requests\":" << req_count
                    << ",\"has_boltzif\":" << (has_if ? "true" : "false")
                    << ",\"vmm_active\":" << (s.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(s.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"diff_graph_hits\":" << dgs.hits
                    << ",\"diff_graph_misses\":" << dgs.misses
                    << ",\"pf_graph_hits\":" << pgs.hits
                    << ",\"pf_graph_misses\":" << pgs.misses
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"vram_total_mb\":" << fmt_double(total_mb, 2) << "}";
                emit_json_line(oss.str());
                continue;
            }
            if (op == "trim") {
                size_t reclaimed = bg_engine.trim_scratch();
                if (has_if) reclaimed += bif_engine.trim_scratch();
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
                std::string fixture_dir = req.get_string("fixture_dir", "");
                std::string out_dir = req.get_string("out_dir", "");
                int M = req.get_int("M", 0);
                int N = req.get_int("N", 0);
                int S_msa = req.get_int("S", 1);
                int recycles = req.get_int("recycles", 3);
                int steps = req.get_int("steps", 50);
                int num_designs = req.get_int("num_designs", 1);
                int batch_size = req.get_int("batch_size", std::min(std::max(1, num_designs), 4));
                int seqs_per_design = req.get_int("seqs_per_design", has_if ? 2 : 0);
                float temp = static_cast<float>(req.get_double("temp", 0.1));
                bool greedy = req.get_bool("greedy", false);
                bool use_graph = req.get_bool("use_cuda_graph", true);
                uint64_t seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                if (fixture_dir.empty() || M <= 0 || M % 32 != 0 || N <= 0 || N > 4096 || S_msa < 1) {
                    throw std::runtime_error("boltzgen design requires fixture_dir, M > 0 (multiple of 32), 0 < N <= 4096, S >= 1");
                }
                if (recycles < 0 || recycles > 20) throw std::runtime_error("recycles must be in [0, 20]");
                if (steps < 1 || steps > 1000) throw std::runtime_error("steps must be in [1, 1000]");
                if (num_designs < 1 || num_designs > 256) throw std::runtime_error("num_designs must be in [1, 256]");
                if (batch_size < 1 || batch_size > 64) throw std::runtime_error("batch_size must be in [1, 64]");
                if (seqs_per_design < 0 || seqs_per_design > 64) throw std::runtime_error("seqs_per_design must be in [0, 64]");
                if (has_if && seqs_per_design > 0 && !greedy && !(temp > 0.0f)) {
                    throw std::runtime_error("temp must be > 0 when greedy=false");
                }
                if (!out_dir.empty()) std::filesystem::create_directories(out_dir);

                auto t0 = std::chrono::high_resolution_clock::now();
                auto in = load_fixture(fixture_dir, M, N, S_msa);
                bg_engine.prepare_design(in, recycles);
                auto t1 = std::chrono::high_resolution_clock::now();

                BoltzGenSamplerParams sp;
                sp.num_sampling_steps = steps;
                size_t stride = static_cast<size_t>(M) * 3;
                std::vector<float> all_coords(static_cast<size_t>(num_designs) * stride);
                int done = 0;
                while (done < num_designs) {
                    int cur_b = std::min(batch_size, num_designs - done);
                    std::vector<float> batch_coords;
                    uint64_t batch_seed = seed + static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ULL;
                    bg_engine.sample_trajectories_batched(cur_b, sp, batch_seed, use_graph, batch_coords);
                    std::copy(batch_coords.begin(), batch_coords.end(),
                              all_coords.begin() + static_cast<ptrdiff_t>(done * stride));
                    done += cur_b;
                }
                auto t2 = std::chrono::high_resolution_clock::now();

                std::vector<int32_t> tok_to_center, tok_to_bb4;
                std::vector<uint8_t> tok_resolved_mask, backbone_mask;
                bool do_if = has_if && seqs_per_design > 0;
                if (do_if) {
                    if (std::filesystem::exists(fixture_dir + "/token_to_rep_atom.i32"))
                        tok_to_center = read_raw<int32_t>(fixture_dir + "/token_to_rep_atom.i32");
                    else if (std::filesystem::exists(fixture_dir + "/token_to_center_atom.i32"))
                        tok_to_center = read_raw<int32_t>(fixture_dir + "/token_to_center_atom.i32");
                    if (!tok_to_center.empty() && static_cast<int>(tok_to_center.size()) != N)
                        throw std::runtime_error("token_to_rep_atom/token_to_center_atom length mismatch");
                    if (std::filesystem::exists(fixture_dir + "/token_to_bb4_atoms.i32")) {
                        tok_to_bb4 = read_raw<int32_t>(fixture_dir + "/token_to_bb4_atoms.i32");
                        if (static_cast<int>(tok_to_bb4.size()) != N * 4)
                            throw std::runtime_error("token_to_bb4_atoms.i32 length mismatch");
                    }
                    if (std::filesystem::exists(fixture_dir + "/token_resolved_mask.u8")) {
                        tok_resolved_mask = read_raw<uint8_t>(fixture_dir + "/token_resolved_mask.u8");
                        if (static_cast<int>(tok_resolved_mask.size()) != N)
                            throw std::runtime_error("token_resolved_mask.u8 length mismatch");
                    }
                    if (std::filesystem::exists(fixture_dir + "/backbone_mask.u8")) {
                        backbone_mask = read_raw<uint8_t>(fixture_dir + "/backbone_mask.u8");
                        if (static_cast<int>(backbone_mask.size()) != M)
                            throw std::runtime_error("backbone_mask.u8 length mismatch");
                    }
                }

                std::ostringstream designs_json;
                designs_json << "[";
                for (int d = 0; d < num_designs; ++d) {
                    if (d > 0) designs_json << ",";
                    const float* coords_d = all_coords.data() + static_cast<size_t>(d) * stride;
                    std::string coords_path;
                    if (!out_dir.empty()) {
                        char fname[64];
                        std::snprintf(fname, sizeof(fname), "design_%04d_coords.f32", d);
                        coords_path = out_dir + "/" + fname;
                        std::vector<float> single(coords_d, coords_d + stride);
                        write_raw(coords_path, single);
                    }
                    designs_json << "{\"design_idx\":" << d
                                 << ",\"coords_file\":" << json_escape(coords_path)
                                 << ",\"sequences\":[";
                    if (do_if) {
                        auto bif_in = build_boltzif_inputs(in, coords_d, tok_to_center, tok_to_bb4,
                                                           tok_resolved_mask, backbone_mask);
                        bif_engine.encode(bif_in);
                        BoltzIFSampleOptions sopts;
                        sopts.temperature = temp;
                        sopts.greedy = greedy;
                        sopts.seed = seed + static_cast<uint64_t>(d) * 1000003ULL;
                        std::vector<int32_t> tokens;
                        bif_engine.sample_batched(seqs_per_design, bif_in, sopts, tokens);
                        for (int s = 0; s < seqs_per_design; ++s) {
                            if (s > 0) designs_json << ",";
                            std::map<int, std::string> chains;
                            for (int t = 0; t < N; ++t) {
                                if (in.token_pad_mask[t] <= 0.5f) continue;
                                int32_t mt = in.mol_type[t];
                                if (mt > 2) continue;
                                chains[in.feature_asym_id[t]].push_back(
                                    token_id_to_symbol(tokens[static_cast<size_t>(s) * N + t], mt));
                            }
                            designs_json << "{\"seq_idx\":" << s << ",\"chains\":{";
                            size_t ci = 0;
                            for (const auto& kv : chains) {
                                if (ci++ > 0) designs_json << ",";
                                designs_json << "\"" << kv.first << "\":" << json_escape(kv.second);
                            }
                            designs_json << "}}";
                        }
                    }
                    designs_json << "]}";
                }
                designs_json << "]";
                auto t3 = std::chrono::high_resolution_clock::now();

                double trunk_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double edm_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                double bif_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                double total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
                auto dgs = bg_engine.diff_graph_stats();
                auto pgs = bg_engine.pf_graph_stats();

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"M\":" << M << ",\"N\":" << N
                    << ",\"num_designs\":" << num_designs
                    << ",\"batch_size\":" << batch_size
                    << ",\"steps\":" << steps
                    << ",\"timing_ms\":{\"trunk_cond\":" << fmt_double(trunk_ms, 2)
                    << ",\"edm\":" << fmt_double(edm_ms, 2)
                    << ",\"boltzif\":" << fmt_double(bif_ms, 2)
                    << ",\"total\":" << fmt_double(total_ms, 2) << "}"
                    << ",\"elapsed_ms\":" << fmt_double(total_ms, 2)
                    << ",\"diff_graph_hits\":" << dgs.hits
                    << ",\"pf_graph_hits\":" << pgs.hits
                    << ",\"designs\":" << designs_json.str() << "}";
                ++req_count;
                emit_json_line(oss.str());
                continue;
            }
            emit_error_reply(req_id, "Unknown op for boltzgen daemon: " + op);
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
        if (cmd == "verify") return run_verify(argc, argv);
        if (cmd == "bench") return run_bench(argc, argv);
        if (cmd == "sample") return run_sample(argc, argv);
        if (cmd == "run-all") return run_all(argc, argv);
        if (cmd == "serve" || cmd == "--serve") return run_serve(argc, argv);
        fprintf(stderr,
                "cudesign-boltzgen: Native C++/CUDA BoltzGen-1 all-atom Pairformer + EDM + BoltzIF engine\n"
                "Subcommands:\n"
                "  verify   Verify stage-by-stage parity (default: --fast; pass --exact for strict FP32)\n"
                "  bench    Benchmark trunk + batched CUDA-Graphed EDM sampling latency & VRAM\n"
                "  sample   Generate batched all-atom coordinate trajectories on resident trunk\n"
                "  run-all  Resident 2-stage BoltzGen-1 (batched EDM) -> BoltzIF inverse folding pipeline\n"
                "  serve    Persistent resident JSON-over-stdio BoltzGen-1 (+ optional BoltzIF) daemon\n");
        return (cmd == "-h" || cmd == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
