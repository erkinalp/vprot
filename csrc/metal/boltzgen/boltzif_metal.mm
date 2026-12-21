#include "boltzif_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace cudesign {
namespace metal {
extern const char* BOLTZIF_METAL_MSL;
}  // namespace metal
}  // namespace cudesign

namespace cudesign {
namespace boltzgen {

using namespace cudesign::metal;

namespace {

constexpr float kBoltzBnEps = 1e-5f;

inline MetalSlice as_slice(const MetalBuffer& b) {
    return MetalSlice{b.mtl_buf, b.cpu_ptr, 0, b.bytes};
}

struct BnParams {
    uint64_t rows;
    uint32_t C;
    float eps;
};

struct SeqTableParams {
    int32_t num_tokens;
    int32_t D;
};

struct GatherValidParams {
    int32_t Nv;
    int32_t D;
};

struct GraphShapeParams {
    int32_t G;
    int32_t Nv;
    int32_t K;
    int32_t H;
    int32_t D;
};

struct DecSampleParams {
    int32_t B;
    int32_t Nv;
    int32_t num_tokens;
    int32_t can_off;
    int32_t n_can;
    float temperature;
    int32_t greedy;
    int32_t has_cm;
    int32_t has_logits_out;
};

}  // namespace

BoltzIFEngine::BoltzIFEngine() {
    register_boltz_embedder_shaders(ctx_, true);
    ctx_.register_source("boltzif_metal", BOLTZIF_METAL_MSL, true);
}

BoltzIFEngine::~BoltzIFEngine() = default;

void BoltzIFEngine::ensure_encoded_buffers(int N_valid, int K) {
    size_t nv = static_cast<size_t>(N_valid);
    size_t e = nv * K;
    if (nv > enc_cap_nv_) {
        s_enc_buf_.allocate(nv * cfg_.node_dim * sizeof(float));
        enc_cap_nv_ = nv;
    }
    if (e > enc_cap_e_) {
        z_enc_buf_.allocate(e * cfg_.pair_dim * sizeof(float));
        src_knn_buf_.allocate(e * sizeof(int32_t));
        enc_cap_e_ = e;
    }
}

void BoltzIFEngine::run_bn_resadd(const MetalSlice& X, const BatchNormW& bn,
                                  const MetalSlice& dst, int rows, int C) {
    if (rows <= 0 || C <= 0) return;
    BnParams p{static_cast<uint64_t>(rows), static_cast<uint32_t>(C), kBoltzBnEps};
    ctx_.dispatch_1d("batchnorm1d_eval_resadd_kernel",
                     static_cast<size_t>(rows) * static_cast<size_t>(C), 256,
                     {{X, 0}, {bn.w, 1}, {bn.b, 2}, {bn.mean, 3}, {bn.var, 4}, {dst, 5}},
                     &p, sizeof(p), 6);
}

void BoltzIFEngine::load_weights(const std::string& cudw_path, const BoltzIFConfig& cfg) {
    if (cfg.topk <= 0 || cfg.topk > 64) {
        throw std::runtime_error("BoltzIFEngine::load_weights: topk must be in [1, 64]");
    }
    cfg_ = cfg;
    slab_.load(cudw_path);
    bool use_f16 = (cfg_.precision == PrecisionMode::Fast);
    if (use_f16) slab_.build_f16_shadow();

    auto f16 = [&](const std::string& n) -> MetalSlice {
        return use_f16 ? slab_.f16(n) : MetalSlice{};
    };
    auto bind_bn = [&](const std::string& pfx) -> BatchNormW {
        BatchNormW bn;
        bn.w = slab_.f32(pfx + "weight");
        bn.b = slab_.f32(pfx + "bias");
        bn.mean = slab_.f32(pfx + "running_mean");
        bn.var = slab_.f32(pfx + "running_var");
        return bn;
    };

    w_.embedder = bind_input_embedder_metal(slab_, cfg_.embedder, use_f16, "input_embedder.");
    w_.lin_tok_to_node_w = slab_.f32("inverse_folding_encoder.linear_token_to_node.weight");
    w_.lin_tok_to_node_w16 = f16("inverse_folding_encoder.linear_token_to_node.weight");
    w_.lin_tok_to_node_b = slab_.f32("inverse_folding_encoder.linear_token_to_node.bias");
    w_.lin_tok_to_pair_w = slab_.f32("inverse_folding_encoder.linear_token_to_pair.weight");
    w_.lin_tok_to_pair_w16 = f16("inverse_folding_encoder.linear_token_to_pair.weight");
    w_.lin_tok_to_pair_b = slab_.f32("inverse_folding_encoder.linear_token_to_pair.bias");
    w_.gauss_offset = slab_.f32("inverse_folding_encoder.distance_gaussian_smearing.offset");

    w_.enc_layers.resize(cfg_.num_encoder_layers);
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        std::string pfx = "inverse_folding_encoder.encoder_layers." + std::to_string(l) + ".";
        auto& w = w_.enc_layers[l];
        w.edge_w0 = slab_.f32(pfx + "edge_FFN.0.weight");
        w.edge_w0_16 = f16(pfx + "edge_FFN.0.weight");
        w.edge_b0 = slab_.f32(pfx + "edge_FFN.0.bias");
        w.edge_w2 = slab_.f32(pfx + "edge_FFN.2.weight");
        w.edge_w2_16 = f16(pfx + "edge_FFN.2.weight");
        w.edge_b2 = slab_.f32(pfx + "edge_FFN.2.bias");
        w.edge_bn = bind_bn(pfx + "edge_FFN.4.");

        w.aw_w0 = slab_.f32(pfx + "attn_weight_mlp.0.weight");
        w.aw_w0_16 = f16(pfx + "attn_weight_mlp.0.weight");
        w.aw_b0 = slab_.f32(pfx + "attn_weight_mlp.0.bias");
        w.aw_w2 = slab_.f32(pfx + "attn_weight_mlp.2.weight");
        w.aw_w2_16 = f16(pfx + "attn_weight_mlp.2.weight");
        w.aw_b2 = slab_.f32(pfx + "attn_weight_mlp.2.bias");
        w.aw_w4 = slab_.f32(pfx + "attn_weight_mlp.4.weight");
        w.aw_w4_16 = f16(pfx + "attn_weight_mlp.4.weight");
        w.aw_b4 = slab_.f32(pfx + "attn_weight_mlp.4.bias");

        w.av_w0 = slab_.f32(pfx + "attn_value_mlp.0.weight");
        w.av_w0_16 = f16(pfx + "attn_value_mlp.0.weight");
        w.av_b0 = slab_.f32(pfx + "attn_value_mlp.0.bias");
        w.av_w2 = slab_.f32(pfx + "attn_value_mlp.2.weight");
        w.av_w2_16 = f16(pfx + "attn_value_mlp.2.weight");
        w.av_b2 = slab_.f32(pfx + "attn_value_mlp.2.bias");
        w.av_w4 = slab_.f32(pfx + "attn_value_mlp.4.weight");
        w.av_w4_16 = f16(pfx + "attn_value_mlp.4.weight");
        w.av_b4 = slab_.f32(pfx + "attn_value_mlp.4.bias");

        w.ao_w0 = slab_.f32(pfx + "attn_output_linear.0.weight");
        w.ao_w0_16 = f16(pfx + "attn_output_linear.0.weight");
        w.ao_b0 = slab_.f32(pfx + "attn_output_linear.0.bias");
        w.ao_bn = bind_bn(pfx + "attn_output_linear.2.");

        w.ff_w0 = slab_.f32(pfx + "attn_FFN.0.weight");
        w.ff_w0_16 = f16(pfx + "attn_FFN.0.weight");
        w.ff_b0 = slab_.f32(pfx + "attn_FFN.0.bias");
        w.ff_w2 = slab_.f32(pfx + "attn_FFN.2.weight");
        w.ff_w2_16 = f16(pfx + "attn_FFN.2.weight");
        w.ff_b2 = slab_.f32(pfx + "attn_FFN.2.bias");
        w.ff_bn = bind_bn(pfx + "attn_FFN.4.");
    }

    w_.dec_layers.resize(cfg_.num_decoder_layers);
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        std::string pfx = "structure_module.decoder_layers." + std::to_string(l) + ".";
        auto& w = w_.dec_layers[l];
        w.aw_w0 = slab_.f32(pfx + "attn_weight_mlp.0.weight");
        w.aw_w0_16 = f16(pfx + "attn_weight_mlp.0.weight");
        w.aw_b0 = slab_.f32(pfx + "attn_weight_mlp.0.bias");
        w.aw_w2 = slab_.f32(pfx + "attn_weight_mlp.2.weight");
        w.aw_w2_16 = f16(pfx + "attn_weight_mlp.2.weight");
        w.aw_b2 = slab_.f32(pfx + "attn_weight_mlp.2.bias");
        w.aw_w4 = slab_.f32(pfx + "attn_weight_mlp.4.weight");
        w.aw_w4_16 = f16(pfx + "attn_weight_mlp.4.weight");
        w.aw_b4 = slab_.f32(pfx + "attn_weight_mlp.4.bias");

        w.av_w0 = slab_.f32(pfx + "attn_value_mlp.0.weight");
        w.av_w0_16 = f16(pfx + "attn_value_mlp.0.weight");
        w.av_b0 = slab_.f32(pfx + "attn_value_mlp.0.bias");
        w.av_w2 = slab_.f32(pfx + "attn_value_mlp.2.weight");
        w.av_w2_16 = f16(pfx + "attn_value_mlp.2.weight");
        w.av_b2 = slab_.f32(pfx + "attn_value_mlp.2.bias");
        w.av_w4 = slab_.f32(pfx + "attn_value_mlp.4.weight");
        w.av_w4_16 = f16(pfx + "attn_value_mlp.4.weight");
        w.av_b4 = slab_.f32(pfx + "attn_value_mlp.4.bias");

        w.ao_w0 = slab_.f32(pfx + "attn_output_linear.0.weight");
        w.ao_w0_16 = f16(pfx + "attn_output_linear.0.weight");
        w.ao_b0 = slab_.f32(pfx + "attn_output_linear.0.bias");
        w.ao_bn = bind_bn(pfx + "attn_output_linear.2.");

        w.ff_w0 = slab_.f32(pfx + "attn_FFN.0.weight");
        w.ff_w0_16 = f16(pfx + "attn_FFN.0.weight");
        w.ff_b0 = slab_.f32(pfx + "attn_FFN.0.bias");
        w.ff_w2 = slab_.f32(pfx + "attn_FFN.2.weight");
        w.ff_w2_16 = f16(pfx + "attn_FFN.2.weight");
        w.ff_b2 = slab_.f32(pfx + "attn_FFN.2.bias");
        w.ff_bn = bind_bn(pfx + "attn_FFN.4.");
    }

    w_.seq_to_s_w = slab_.f32("structure_module.seq_to_s.weight");
    w_.seq_to_s_b = slab_.f32("structure_module.seq_to_s.bias");
    w_.predictor_w = slab_.f32("structure_module.predictor.weight");

    // Precompute [34, 128] seq_to_s lookup table
    seq_table_buf_.allocate(static_cast<size_t>(cfg_.num_tokens + 1) * cfg_.node_dim * sizeof(float));
    SeqTableParams stp{cfg_.num_tokens, cfg_.node_dim};
    ctx_.dispatch_1d("boltzif_build_seq_table_kernel",
                     static_cast<size_t>(cfg_.num_tokens + 1) * cfg_.node_dim, 256,
                     {{w_.seq_to_s_w, 0}, {w_.seq_to_s_b, 1}, {as_slice(seq_table_buf_), 2}},
                     &stp, sizeof(stp), 3);
}

void BoltzIFEngine::encode(const BoltzIFHostInputs& in, BoltzIFEncodedState* debug_out) {
    int M = in.M;
    int N = in.N;
    if (M <= 0 || M % 32 != 0 || N <= 0 || N > 4096 || M > 131072) {
        throw std::runtime_error("BoltzIFEngine::encode: invalid M=" + std::to_string(M) + " N=" + std::to_string(N));
    }
    auto chk = [](size_t got, size_t need, const char* name) {
        if (got != need) {
            throw std::runtime_error(std::string("BoltzIFEngine::encode: size mismatch for ") + name +
                                     " (got " + std::to_string(got) + ", expected " + std::to_string(need) + ")");
        }
    };
    const size_t Mz = static_cast<size_t>(M);
    const size_t Nz = static_cast<size_t>(N);
    chk(in.atom_feats.size(), Mz * 388, "atom_feats");
    chk(in.ref_pos.size(), Mz * 3, "ref_pos");
    chk(in.atom_pad_mask.size(), Mz, "atom_pad_mask");
    chk(in.ref_space_uid.size(), Mz, "ref_space_uid");
    chk(in.atom_to_tok_idx.size(), Mz, "atom_to_tok_idx");
    chk(in.res_type.size(), Nz * 33, "res_type");
    chk(in.profile_del.size(), Nz * 34, "profile_del");
    chk(in.method_feature.size(), Nz, "method_feature");
    chk(in.modified.size(), Nz, "modified");
    chk(in.cyclic.size(), Nz, "cyclic");
    chk(in.mol_type.size(), Nz, "mol_type");
    chk(in.valid_mask.size(), Nz, "valid_mask");
    chk(in.center_coords.size(), Nz * 3, "center_coords");
    chk(in.bb4_coords.size(), Nz * 12, "bb4_coords");
    chk(in.asym_id.size(), Nz, "asym_id");
    chk(in.res_index.size(), Nz, "res_index");
    chk(in.token_bonds.size(), Nz * Nz, "token_bonds");
    chk(in.type_bonds.size(), Nz * Nz, "type_bonds");
    chk(in.design_mask.size(), Nz, "design_mask");
    chk(in.res_type_clone.size(), Nz, "res_type_clone");

    // 1. Compact valid_mask & build exact top-k Euclidean k-NN graph on host
    valid_to_orig_.clear();
    orig_to_valid_.assign(N, -1);
    for (int i = 0; i < N; ++i) {
        if (in.valid_mask[i]) {
            orig_to_valid_[i] = static_cast<int32_t>(valid_to_orig_.size());
            valid_to_orig_.push_back(i);
        }
    }
    int Nv = static_cast<int>(valid_to_orig_.size());
    if (Nv <= 0) throw std::runtime_error("BoltzIFEngine::encode: 0 valid tokens");
    int K = std::min(cfg_.topk, Nv);
    int E = Nv * K;

    std::vector<int32_t> h_src_knn(E);
    std::vector<std::pair<float, int32_t>> dists(Nv);
    for (int dst = 0; dst < Nv; ++dst) {
        int od = valid_to_orig_[dst];
        float dx0 = in.center_coords[od * 3 + 0];
        float dy0 = in.center_coords[od * 3 + 1];
        float dz0 = in.center_coords[od * 3 + 2];
        for (int src = 0; src < Nv; ++src) {
            int os = valid_to_orig_[src];
            float dx = in.center_coords[os * 3 + 0] - dx0;
            float dy = in.center_coords[os * 3 + 1] - dy0;
            float dz = in.center_coords[os * 3 + 2] - dz0;
            dists[src] = {std::sqrt(dx * dx + dy * dy + dz * dz), src};
        }
        std::partial_sort(dists.begin(), dists.begin() + K, dists.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                          });
        for (int k = 0; k < K; ++k) {
            h_src_knn[dst * K + k] = dists[k].second;
        }
    }

    // 2. Build exact 332-d edge features on host
    constexpr int kEdgeDim = 332;
    std::vector<float> h_edge_feats(static_cast<size_t>(E) * kEdgeDim, 0.0f);
    float step = 20.0f / 15.0f;
    float coeff = -0.5f / (step * step);
    float offsets[16];
    for (int g = 0; g < 16; ++g) offsets[g] = g * step;

    for (int dst = 0; dst < Nv; ++dst) {
        int od = valid_to_orig_[dst];
        int asym_d = in.asym_id[od];
        int res_d = in.res_index[od];
        const float* bb_d = in.bb4_coords.data() + od * 12;

        for (int k = 0; k < K; ++k) {
            int e = dst * K + k;
            int src = h_src_knn[e];
            int os = valid_to_orig_[src];
            const float* bb_s = in.bb4_coords.data() + os * 12;
            float* ef = h_edge_feats.data() + static_cast<size_t>(e) * kEdgeDim;

            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    float dx = bb_s[j * 3 + 0] - bb_d[i * 3 + 0];
                    float dy = bb_s[j * 3 + 1] - bb_d[i * 3 + 1];
                    float dz = bb_s[j * 3 + 2] - bb_d[i * 3 + 2];
                    float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    int base = (i * 4 + j) * 16;
                    for (int g = 0; g < 16; ++g) {
                        float diff = dist - offsets[g];
                        ef[base + g] = std::exp(coeff * diff * diff);
                    }
                }
            }

            bool same_chain = (in.asym_id[os] == asym_d);
            bool same_res = (in.res_index[os] == res_d);
            int d_res = 2 * cfg_.r_max + 1;
            if (same_chain) {
                int diff = (res_d - in.res_index[os]) + cfg_.r_max;
                d_res = std::min(std::max(diff, 0), 2 * cfg_.r_max);
            }
            ef[256 + d_res] = 1.0f;
            ef[256 + 66] = same_chain ? 1.0f : 0.0f;
            ef[256 + 67] = same_res ? 1.0f : 0.0f;

            size_t pair_orig = static_cast<size_t>(od) * N + os;
            ef[324] = in.token_bonds[pair_orig];
            int tb = in.type_bonds[pair_orig];
            if (tb >= 0 && tb < 7) ef[325 + tb] = 1.0f;
        }
    }

    // 3. Reserve scratch arena & resident buffers
    size_t scratch_bytes = std::max<size_t>({
        128ULL * 1024 * 1024,
        static_cast<size_t>(M) * 7200 * sizeof(float) + static_cast<size_t>(N) * 1024 * sizeof(float) + 32ULL * 1024 * 1024,
        static_cast<size_t>(E) * 2048 * sizeof(float) + static_cast<size_t>(N) * 1024 * sizeof(float) + 32ULL * 1024 * 1024,
    });
    scratch_.reserve(scratch_bytes);
    scratch_.reset();
    f16_scratch_.reserve(std::max<size_t>(static_cast<size_t>(M) * 128 * 16, static_cast<size_t>(E) * 384) * sizeof(uint16_t) + 131072);
    f16_scratch_.reset();

    ensure_encoded_buffers(Nv, K);
    enc_N_ = N;
    enc_Nv_ = Nv;
    enc_K_ = K;

    std::memcpy(src_knn_buf_.cpu_ptr, h_src_knn.data(), E * sizeof(int32_t));

    auto d_s_enc = as_slice(s_enc_buf_);
    auto d_z_enc = as_slice(z_enc_buf_);
    auto d_src_knn = as_slice(src_knn_buf_);

    MetalArenaScope enc_scope(scratch_);
    auto d_s_inputs = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.embedder.token_s);

    // Pre-allocate host-filled input slices before begin_batch() so CPU writes finish before GPU starts!
    auto d_af = scratch_.alloc<float>(static_cast<size_t>(M) * 388);
    auto d_rp = scratch_.alloc<float>(static_cast<size_t>(M) * 3);
    auto d_am = scratch_.alloc<float>(M);
    auto d_uid = scratch_.alloc<int32_t>(M);
    auto d_a2t = scratch_.alloc<int32_t>(M);
    auto d_rt = scratch_.alloc<float>(static_cast<size_t>(N) * 33);
    auto d_pd = scratch_.alloc<float>(static_cast<size_t>(N) * 34);
    auto d_mf = scratch_.alloc<int32_t>(N);
    auto d_mod = scratch_.alloc<int32_t>(N);
    auto d_cyc = scratch_.alloc<float>(N);
    auto d_mt = scratch_.alloc<int32_t>(N);
    auto d_v2o = scratch_.alloc<int32_t>(Nv);
    auto d_ef = scratch_.alloc<float>(static_cast<size_t>(E) * kEdgeDim);

    std::memcpy(d_af.cpu_ptr, in.atom_feats.data(), static_cast<size_t>(M) * 388 * sizeof(float));
    std::memcpy(d_rp.cpu_ptr, in.ref_pos.data(), static_cast<size_t>(M) * 3 * sizeof(float));
    std::memcpy(d_am.cpu_ptr, in.atom_pad_mask.data(), M * sizeof(float));
    std::memcpy(d_uid.cpu_ptr, in.ref_space_uid.data(), M * sizeof(int32_t));
    std::memcpy(d_a2t.cpu_ptr, in.atom_to_tok_idx.data(), M * sizeof(int32_t));
    std::memcpy(d_rt.cpu_ptr, in.res_type.data(), static_cast<size_t>(N) * 33 * sizeof(float));
    std::memcpy(d_pd.cpu_ptr, in.profile_del.data(), static_cast<size_t>(N) * 34 * sizeof(float));
    std::memcpy(d_mf.cpu_ptr, in.method_feature.data(), N * sizeof(int32_t));
    std::memcpy(d_mod.cpu_ptr, in.modified.data(), N * sizeof(int32_t));
    std::memcpy(d_cyc.cpu_ptr, in.cyclic.data(), N * sizeof(float));
    std::memcpy(d_mt.cpu_ptr, in.mol_type.data(), N * sizeof(int32_t));
    std::memcpy(d_v2o.cpu_ptr, valid_to_orig_.data(), Nv * sizeof(int32_t));
    std::memcpy(d_ef.cpu_ptr, h_edge_feats.data(), static_cast<size_t>(E) * kEdgeDim * sizeof(float));

    InputEmbedderMetalInputs ein{};
    ein.M = M;
    ein.N = N;
    ein.d_atom_feats = d_af;
    ein.d_ref_pos = d_rp;
    ein.d_atom_pad_mask = d_am;
    ein.d_ref_space_uid = d_uid;
    ein.d_atom_to_tok_idx = d_a2t;
    ein.d_res_type = d_rt;
    ein.d_profile_del = d_pd;
    ein.d_method_feature = d_mf;
    ein.d_modified = d_mod;
    ein.d_cyclic = d_cyc;
    ein.d_mol_type = d_mt;

    MetalArena* f16_ptr = (cfg_.precision == PrecisionMode::Fast) ? &f16_scratch_ : nullptr;

    ctx_.begin_batch();

    // 4. InputEmbedder -> d_s_inputs [N, 384]
    run_input_embedder_metal(ctx_, ein, w_.embedder, cfg_.embedder, d_s_inputs, cfg_.precision, scratch_, f16_ptr);

    // 5. Project valid s_inputs -> d_s_enc [Nv, 128] and edge_feats -> d_z_enc [E, 128]
    int D = cfg_.node_dim;
    int H = cfg_.num_heads;
    {
        MetalArenaScope ps(scratch_);
        auto d_s_val = scratch_.alloc<float>(static_cast<size_t>(Nv) * cfg_.embedder.token_s);
        GatherValidParams gvp{Nv, cfg_.embedder.token_s};
        ctx_.dispatch_1d("boltzif_gather_valid_rows_kernel",
                         static_cast<size_t>(Nv) * cfg_.embedder.token_s, 256,
                         {{d_s_inputs, 0}, {d_v2o, 1}, {d_s_val, 2}},
                         &gvp, sizeof(gvp), 3);
        ctx_.linear(Nv, D, cfg_.embedder.token_s, d_s_val,
                    w_.lin_tok_to_node_w, &w_.lin_tok_to_node_w16, &w_.lin_tok_to_node_b,
                    d_s_enc, cfg_.precision, f16_ptr);
        ctx_.linear(E, D, kEdgeDim, d_ef,
                    w_.lin_tok_to_pair_w, &w_.lin_tok_to_pair_w16, &w_.lin_tok_to_pair_b,
                    d_z_enc, cfg_.precision, f16_ptr);
    }

    // 6. Run 6 layers of MLPAttnGNN encoder
    auto d_cat3 = scratch_.alloc<float>(static_cast<size_t>(E) * (3 * D));
    auto d_cat2 = scratch_.alloc<float>(static_cast<size_t>(E) * (2 * D));
    auto d_e_h1 = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    auto d_e_h2 = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    auto d_aw = scratch_.alloc<float>(static_cast<size_t>(E) * H);
    auto d_av = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    auto d_ao_cat = scratch_.alloc<float>(static_cast<size_t>(Nv) * (H * D));
    auto d_s_h1 = scratch_.alloc<float>(static_cast<size_t>(Nv) * D);
    auto d_s_h2 = scratch_.alloc<float>(static_cast<size_t>(Nv) * D);

    GraphShapeParams gsp{Nv, Nv, K, H, D};
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        const auto& lw = w_.enc_layers[l];

        // Edge FFN
        ctx_.dispatch_1d("boltzif_cat_edge_ffn_in_kernel",
                         static_cast<size_t>(E) * (3 * D), 256,
                         {{d_s_enc, 0}, {d_z_enc, 1}, {d_src_knn, 2}, {d_cat3, 3}},
                         &gsp, sizeof(gsp), 4);
        ctx_.linear(E, D, 3 * D, d_cat3, lw.edge_w0, &lw.edge_w0_16, &lw.edge_b0, d_e_h1, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(E, D, D, d_e_h1, lw.edge_w2, &lw.edge_w2_16, &lw.edge_b2, d_e_h2, cfg_.precision, f16_ptr);
        run_bn_resadd(d_e_h2, lw.edge_bn, d_z_enc, E, D);

        // Attention weights & values
        ctx_.dispatch_1d("boltzif_cat_enc_attn_in_kernel",
                         static_cast<size_t>(E) * D, 256,
                         {{d_s_enc, 0}, {d_z_enc, 1}, {d_src_knn, 2}, {d_cat3, 3}, {d_cat2, 4}},
                         &gsp, sizeof(gsp), 5);
        ctx_.linear(E, D, 3 * D, d_cat3, lw.aw_w0, &lw.aw_w0_16, &lw.aw_b0, d_e_h1, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(E, D, D, d_e_h1, lw.aw_w2, &lw.aw_w2_16, &lw.aw_b2, d_e_h2, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(E, H, D, d_e_h2, lw.aw_w4, &lw.aw_w4_16, &lw.aw_b4, d_aw, cfg_.precision, f16_ptr);

        ctx_.linear(E, D, 2 * D, d_cat2, lw.av_w0, &lw.av_w0_16, &lw.av_b0, d_e_h1, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(E, D, D, d_e_h1, lw.av_w2, &lw.av_w2_16, &lw.av_b2, d_e_h2, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(E, D, D, d_e_h2, lw.av_w4, &lw.av_w4_16, &lw.av_b4, d_av, cfg_.precision, f16_ptr);

        ctx_.dispatch_grid("boltzif_grouped_edge_softmax_agg_kernel",
                           static_cast<uint32_t>(Nv), static_cast<uint32_t>(H), 1,
                           128, 1, 1,
                           {{d_aw, 0}, {d_av, 1}, {d_ao_cat, 2}},
                           &gsp, sizeof(gsp), 3);

        ctx_.linear(Nv, D, H * D, d_ao_cat, lw.ao_w0, &lw.ao_w0_16, &lw.ao_b0, d_s_h1, cfg_.precision, f16_ptr);
        run_bn_resadd(d_s_h1, lw.ao_bn, d_s_enc, Nv, D);

        ctx_.linear(Nv, D, D, d_s_enc, lw.ff_w0, &lw.ff_w0_16, &lw.ff_b0, d_s_h1, cfg_.precision, f16_ptr, /*act=*/2);
        ctx_.linear(Nv, D, D, d_s_h1, lw.ff_w2, &lw.ff_w2_16, &lw.ff_b2, d_s_h2, cfg_.precision, f16_ptr);
        run_bn_resadd(d_s_h2, lw.ff_bn, d_s_enc, Nv, D);
    }

    ctx_.commit_and_wait();

    if (debug_out) {
        debug_out->N = N;
        debug_out->N_valid = Nv;
        debug_out->K = K;
        debug_out->valid_to_orig = valid_to_orig_;
        debug_out->src_knn = h_src_knn;
        debug_out->h_s_inputs.resize(static_cast<size_t>(N) * cfg_.embedder.token_s);
        debug_out->h_s_enc.resize(static_cast<size_t>(Nv) * D);
        debug_out->h_z_enc.resize(static_cast<size_t>(E) * D);
        std::memcpy(debug_out->h_s_inputs.data(), d_s_inputs.cpu_ptr, debug_out->h_s_inputs.size() * sizeof(float));
        std::memcpy(debug_out->h_s_enc.data(), s_enc_buf_.cpu_ptr, debug_out->h_s_enc.size() * sizeof(float));
        std::memcpy(debug_out->h_z_enc.data(), z_enc_buf_.cpu_ptr, debug_out->h_z_enc.size() * sizeof(float));
    }
}

void BoltzIFEngine::sample_batched(int B,
                                   const BoltzIFHostInputs& in,
                                   const BoltzIFSampleOptions& opts,
                                   std::vector<int32_t>& out_tokens,
                                   std::vector<float>* out_logits,
                                   const int32_t* forced_orders,
                                   const float* forced_uniforms) {
    if (B < 1) throw std::runtime_error("BoltzIFEngine::sample_batched: B must be >= 1");
    if (enc_Nv_ <= 0) throw std::runtime_error("BoltzIFEngine::sample_batched: call encode() first");
    if (!opts.greedy && (!std::isfinite(opts.temperature) || opts.temperature <= 0.0f)) {
        throw std::runtime_error("BoltzIFEngine::sample_batched: temperature must be finite and > 0 when greedy=false");
    }
    if (in.N != enc_N_ || static_cast<int>(in.design_mask.size()) != enc_N_ ||
        static_cast<int>(in.res_type_clone.size()) != enc_N_) {
        throw std::runtime_error("BoltzIFEngine::sample_batched: input N or design_mask/res_type_clone mismatch with encode()");
    }

    int N = enc_N_;
    int Nv = enc_Nv_;
    int K = enc_K_;
    int D = cfg_.node_dim;
    int H = cfg_.num_heads;
    int T_tok = cfg_.num_tokens;
    int n_can = cfg_.num_canonical;

    std::vector<int32_t> design_nodes;
    std::vector<int32_t> init_dec_tok(Nv, T_tok);
    for (int v = 0; v < Nv; ++v) {
        int o = valid_to_orig_[v];
        if (in.design_mask[o]) {
            design_nodes.push_back(v);
        } else {
            int tok = in.res_type_clone[o];
            init_dec_tok[v] = (tok >= 0 && tok < T_tok) ? tok : T_tok;
        }
    }
    int num_design = static_cast<int>(design_nodes.size());

    std::mt19937_64 rng(opts.seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> h_orders(static_cast<size_t>(B) * num_design);
    std::vector<float> h_uniforms(static_cast<size_t>(B) * num_design);
    for (int b = 0; b < B; ++b) {
        if (forced_orders) {
            for (int s = 0; s < num_design; ++s) {
                h_orders[static_cast<size_t>(b) * num_design + s] =
                    forced_orders[static_cast<size_t>(b) * num_design + s];
            }
        } else {
            std::vector<int32_t> perm = design_nodes;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < num_design; ++s) {
                h_orders[static_cast<size_t>(b) * num_design + s] = perm[s];
            }
        }
        for (int s = 0; s < num_design; ++s) {
            h_uniforms[static_cast<size_t>(b) * num_design + s] =
                forced_uniforms ? forced_uniforms[static_cast<size_t>(b) * num_design + s] : u01(rng);
        }
    }

    bool has_cm = (!in.constraint_mask.empty() && static_cast<int>(in.constraint_mask.size()) == N * n_can);
    std::vector<float> h_cm;
    if (has_cm) {
        h_cm.resize(static_cast<size_t>(Nv) * n_can);
        for (int v = 0; v < Nv; ++v) {
            int o = valid_to_orig_[v];
            for (int a = 0; a < n_can; ++a) h_cm[v * n_can + a] = in.constraint_mask[o * n_can + a];
        }
    }

    std::vector<int32_t> h_dec_tok(static_cast<size_t>(B) * Nv);
    for (int b = 0; b < B; ++b) {
        std::copy(init_dec_tok.begin(), init_dec_tok.end(), h_dec_tok.begin() + static_cast<size_t>(b) * Nv);
    }

    std::vector<int32_t> h_step_pos(static_cast<size_t>(num_design) * B);
    std::vector<float> h_step_u(static_cast<size_t>(num_design) * B);
    for (int s = 0; s < num_design; ++s) {
        for (int b = 0; b < B; ++b) {
            h_step_pos[static_cast<size_t>(s) * B + b] = h_orders[static_cast<size_t>(b) * num_design + s];
            h_step_u[static_cast<size_t>(s) * B + b] = h_uniforms[static_cast<size_t>(b) * num_design + s];
        }
    }

    size_t BK = static_cast<size_t>(B) * K;
    size_t need_bytes =
        static_cast<size_t>(B) * Nv * (sizeof(int32_t) + (out_logits ? T_tok * sizeof(float) : 0)) +
        BK * (3 * D + 2 * D + 4 * D + H) * sizeof(float) +
        static_cast<size_t>(B) * (3 * D + H * D + T_tok) * sizeof(float) +
        static_cast<size_t>(Nv) * n_can * sizeof(float) +
        static_cast<size_t>(num_design) * B * (sizeof(int32_t) + sizeof(float)) +
        32ULL * 1024 * 1024;
    scratch_.reserve(need_bytes);
    scratch_.reset();
    f16_scratch_.reserve(BK * (3 * D) * sizeof(uint16_t) + 131072);
    f16_scratch_.reset();
    MetalArenaScope dec_scope(scratch_);

    auto d_dec_tok = scratch_.alloc<int32_t>(static_cast<size_t>(B) * Nv);
    auto d_all_pos = scratch_.alloc<int32_t>(std::max<size_t>(1, static_cast<size_t>(num_design) * B));
    auto d_all_u = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(num_design) * B));
    MetalSlice d_cm = has_cm ? scratch_.alloc<float>(static_cast<size_t>(Nv) * n_can) : MetalSlice{};
    MetalSlice d_logits_out = out_logits ? scratch_.alloc<float>(static_cast<size_t>(B) * Nv * T_tok) : MetalSlice{};

    std::memcpy(d_dec_tok.cpu_ptr, h_dec_tok.data(), h_dec_tok.size() * sizeof(int32_t));
    if (num_design > 0) {
        std::memcpy(d_all_pos.cpu_ptr, h_step_pos.data(), h_step_pos.size() * sizeof(int32_t));
        std::memcpy(d_all_u.cpu_ptr, h_step_u.data(), h_step_u.size() * sizeof(float));
    }
    if (has_cm) {
        std::memcpy(d_cm.cpu_ptr, h_cm.data(), h_cm.size() * sizeof(float));
    }
    if (d_logits_out.valid()) {
        std::memset(d_logits_out.cpu_ptr, 0, static_cast<size_t>(B) * Nv * T_tok * sizeof(float));
    }

    auto d_s_temp = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    auto d_nb_rep = scratch_.alloc<float>(BK * (2 * D));
    auto d_aw_in = scratch_.alloc<float>(BK * (3 * D));
    auto d_e_h1 = scratch_.alloc<float>(BK * D);
    auto d_e_h2 = scratch_.alloc<float>(BK * D);
    auto d_aw = scratch_.alloc<float>(BK * H);
    auto d_av = scratch_.alloc<float>(BK * D);
    auto d_ao_cat = scratch_.alloc<float>(static_cast<size_t>(B) * (H * D));
    auto d_b_h1 = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    auto d_b_h2 = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    auto d_step_logits = scratch_.alloc<float>(static_cast<size_t>(B) * T_tok);

    auto d_s_enc = as_slice(s_enc_buf_);
    auto d_z_enc = as_slice(z_enc_buf_);
    auto d_src_knn = as_slice(src_knn_buf_);
    auto d_seq_table = as_slice(seq_table_buf_);
    MetalArena* f16_ptr = (cfg_.precision == PrecisionMode::Fast) ? &f16_scratch_ : nullptr;

    int BK_i = static_cast<int>(BK);
    GraphShapeParams gsp{B, Nv, K, H, D};
    DecSampleParams dsp{
        B, Nv, T_tok, cfg_.canonicals_offset, n_can,
        opts.temperature, opts.greedy ? 1 : 0,
        has_cm ? 1 : 0, d_logits_out.valid() ? 1 : 0,
    };

    ctx_.begin_batch();

    for (int step = 0; step < num_design; ++step) {
        MetalSlice d_cur_pos = d_all_pos.subslice(static_cast<size_t>(step) * B * sizeof(int32_t),
                                                  static_cast<size_t>(B) * sizeof(int32_t));
        MetalSlice d_cur_u = d_all_u.subslice(static_cast<size_t>(step) * B * sizeof(float),
                                              static_cast<size_t>(B) * sizeof(float));

        ctx_.dispatch_grid("boltzif_dec_step_prep_kernel",
                           static_cast<uint32_t>(B), static_cast<uint32_t>(K), 1,
                           128, 1, 1,
                           {{d_s_enc, 0}, {d_z_enc, 1}, {d_src_knn, 2}, {d_seq_table, 3},
                            {d_dec_tok, 4}, {d_cur_pos, 5}, {d_s_temp, 6}, {d_nb_rep, 7}},
                           &gsp, sizeof(gsp), 8);

        for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
            const auto& lw = w_.dec_layers[l];
            ctx_.dispatch_1d("boltzif_dec_cat_aw_in_kernel", BK * (3 * D), 256,
                             {{d_s_temp, 0}, {d_nb_rep, 1}, {d_aw_in, 2}},
                             &gsp, sizeof(gsp), 3);

            ctx_.linear(BK_i, D, 3 * D, d_aw_in, lw.aw_w0, &lw.aw_w0_16, &lw.aw_b0, d_e_h1, cfg_.precision, f16_ptr, /*act=*/2);
            ctx_.linear(BK_i, D, D, d_e_h1, lw.aw_w2, &lw.aw_w2_16, &lw.aw_b2, d_e_h2, cfg_.precision, f16_ptr, /*act=*/2);
            ctx_.linear(BK_i, H, D, d_e_h2, lw.aw_w4, &lw.aw_w4_16, &lw.aw_b4, d_aw, cfg_.precision, f16_ptr);

            ctx_.linear(BK_i, D, 2 * D, d_nb_rep, lw.av_w0, &lw.av_w0_16, &lw.av_b0, d_e_h1, cfg_.precision, f16_ptr, /*act=*/2);
            ctx_.linear(BK_i, D, D, d_e_h1, lw.av_w2, &lw.av_w2_16, &lw.av_b2, d_e_h2, cfg_.precision, f16_ptr, /*act=*/2);
            ctx_.linear(BK_i, D, D, d_e_h2, lw.av_w4, &lw.av_w4_16, &lw.av_b4, d_av, cfg_.precision, f16_ptr);

            ctx_.dispatch_grid("boltzif_grouped_edge_softmax_agg_kernel",
                               static_cast<uint32_t>(B), static_cast<uint32_t>(H), 1,
                               128, 1, 1,
                               {{d_aw, 0}, {d_av, 1}, {d_ao_cat, 2}},
                               &gsp, sizeof(gsp), 3);

            ctx_.linear(B, D, H * D, d_ao_cat, lw.ao_w0, &lw.ao_w0_16, &lw.ao_b0, d_b_h1, cfg_.precision, f16_ptr);
            run_bn_resadd(d_b_h1, lw.ao_bn, d_s_temp, B, D);

            ctx_.linear(B, D, D, d_s_temp, lw.ff_w0, &lw.ff_w0_16, &lw.ff_b0, d_b_h1, cfg_.precision, f16_ptr, /*act=*/2);
            ctx_.linear(B, D, D, d_b_h1, lw.ff_w2, &lw.ff_w2_16, &lw.ff_b2, d_b_h2, cfg_.precision, f16_ptr);
            run_bn_resadd(d_b_h2, lw.ff_bn, d_s_temp, B, D);
        }

        ctx_.linear(B, T_tok, D, d_s_temp, w_.predictor_w, nullptr, nullptr, d_step_logits, PrecisionMode::Exact, nullptr);

        ctx_.dispatch_1d("boltzif_dec_sample_step_kernel", static_cast<size_t>(B), 64,
                         {{d_step_logits, 0}, {d_cm, 1}, {d_cur_pos, 2}, {d_cur_u, 3},
                          {d_dec_tok, 4}, {d_logits_out, 5}},
                         &dsp, sizeof(dsp), 6);
    }

    ctx_.commit_and_wait();

    std::memcpy(h_dec_tok.data(), d_dec_tok.cpu_ptr, h_dec_tok.size() * sizeof(int32_t));
    std::vector<float> h_logits_v;
    if (out_logits) {
        h_logits_v.resize(static_cast<size_t>(B) * Nv * T_tok);
        std::memcpy(h_logits_v.data(), d_logits_out.cpu_ptr, h_logits_v.size() * sizeof(float));
    }

    constexpr int kUnkTok = 22;
    out_tokens.assign(static_cast<size_t>(B) * N, kUnkTok);
    if (out_logits) out_logits->assign(static_cast<size_t>(B) * N * T_tok, 0.0f);

    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < N; ++i) {
            int v = orig_to_valid_[i];
            if (v >= 0) {
                int tok = h_dec_tok[static_cast<size_t>(b) * Nv + v];
                out_tokens[static_cast<size_t>(b) * N + i] = (tok < T_tok) ? tok : kUnkTok;
                if (out_logits) {
                    float* dst = out_logits->data() + (static_cast<size_t>(b) * N + i) * T_tok;
                    if (in.design_mask[i]) {
                        const float* src = h_logits_v.data() + (static_cast<size_t>(b) * Nv + v) * T_tok;
                        std::copy(src, src + T_tok, dst);
                    } else {
                        int ft = in.res_type_clone[i];
                        if (ft >= 0 && ft < T_tok) dst[ft] = 1.0f;
                    }
                }
            } else if (out_logits) {
                int ft = in.res_type_clone[i];
                if (ft >= 0 && ft < T_tok) {
                    (*out_logits)[(static_cast<size_t>(b) * N + i) * T_tok + ft] = 1.0f;
                }
            }
        }
    }
}

}  // namespace boltzgen
}  // namespace cudesign
