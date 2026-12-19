#include "boltzif_engine.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace cudesign {
namespace boltzgen {

namespace {

BatchNormEvalWeights bind_bn(const WeightSlab& slab, const std::string& pfx) {
    BatchNormEvalWeights bn;
    bn.w = slab.f32(pfx + "weight");
    bn.b = slab.f32(pfx + "bias");
    bn.mean = slab.f32(pfx + "running_mean");
    bn.var = slab.f32(pfx + "running_var");
    return bn;
}

MLPAttnGNNWeights bind_enc_layer(const WeightSlab& slab, const std::string& pfx) {
    MLPAttnGNNWeights w{};
    w.edge_w0 = slab.f32(pfx + "edge_FFN.0.weight");
    w.edge_b0 = slab.f32(pfx + "edge_FFN.0.bias");
    w.edge_w2 = slab.f32(pfx + "edge_FFN.2.weight");
    w.edge_b2 = slab.f32(pfx + "edge_FFN.2.bias");
    w.edge_bn = bind_bn(slab, pfx + "edge_FFN.4.");

    w.aw_w0 = slab.f32(pfx + "attn_weight_mlp.0.weight");
    w.aw_b0 = slab.f32(pfx + "attn_weight_mlp.0.bias");
    w.aw_w2 = slab.f32(pfx + "attn_weight_mlp.2.weight");
    w.aw_b2 = slab.f32(pfx + "attn_weight_mlp.2.bias");
    w.aw_w4 = slab.f32(pfx + "attn_weight_mlp.4.weight");
    w.aw_b4 = slab.f32(pfx + "attn_weight_mlp.4.bias");

    w.av_w0 = slab.f32(pfx + "attn_value_mlp.0.weight");
    w.av_b0 = slab.f32(pfx + "attn_value_mlp.0.bias");
    w.av_w2 = slab.f32(pfx + "attn_value_mlp.2.weight");
    w.av_b2 = slab.f32(pfx + "attn_value_mlp.2.bias");
    w.av_w4 = slab.f32(pfx + "attn_value_mlp.4.weight");
    w.av_b4 = slab.f32(pfx + "attn_value_mlp.4.bias");

    w.ao_w0 = slab.f32(pfx + "attn_output_linear.0.weight");
    w.ao_b0 = slab.f32(pfx + "attn_output_linear.0.bias");
    w.ao_bn = bind_bn(slab, pfx + "attn_output_linear.2.");

    w.ff_w0 = slab.f32(pfx + "attn_FFN.0.weight");
    w.ff_b0 = slab.f32(pfx + "attn_FFN.0.bias");
    w.ff_w2 = slab.f32(pfx + "attn_FFN.2.weight");
    w.ff_b2 = slab.f32(pfx + "attn_FFN.2.bias");
    w.ff_bn = bind_bn(slab, pfx + "attn_FFN.4.");
    return w;
}

MLPAttnGNNDecoderWeights bind_dec_layer(const WeightSlab& slab, const std::string& pfx) {
    MLPAttnGNNDecoderWeights w{};
    w.aw_w0 = slab.f32(pfx + "attn_weight_mlp.0.weight");
    w.aw_b0 = slab.f32(pfx + "attn_weight_mlp.0.bias");
    w.aw_w2 = slab.f32(pfx + "attn_weight_mlp.2.weight");
    w.aw_b2 = slab.f32(pfx + "attn_weight_mlp.2.bias");
    w.aw_w4 = slab.f32(pfx + "attn_weight_mlp.4.weight");
    w.aw_b4 = slab.f32(pfx + "attn_weight_mlp.4.bias");

    w.av_w0 = slab.f32(pfx + "attn_value_mlp.0.weight");
    w.av_b0 = slab.f32(pfx + "attn_value_mlp.0.bias");
    w.av_w2 = slab.f32(pfx + "attn_value_mlp.2.weight");
    w.av_b2 = slab.f32(pfx + "attn_value_mlp.2.bias");
    w.av_w4 = slab.f32(pfx + "attn_value_mlp.4.weight");
    w.av_b4 = slab.f32(pfx + "attn_value_mlp.4.bias");

    w.ao_w0 = slab.f32(pfx + "attn_output_linear.0.weight");
    w.ao_b0 = slab.f32(pfx + "attn_output_linear.0.bias");
    w.ao_bn = bind_bn(slab, pfx + "attn_output_linear.2.");

    w.ff_w0 = slab.f32(pfx + "attn_FFN.0.weight");
    w.ff_b0 = slab.f32(pfx + "attn_FFN.0.bias");
    w.ff_w2 = slab.f32(pfx + "attn_FFN.2.weight");
    w.ff_b2 = slab.f32(pfx + "attn_FFN.2.bias");
    w.ff_bn = bind_bn(slab, pfx + "attn_FFN.4.");
    return w;
}

// Build [34, 128] lookup table from seq_to_s.weight [128, 33] + seq_to_s.bias [128]
// Entries 0..32 = W[:, tok] + bias; Entry 33 = bias (exact seq_to_s(zeros(33))!)
__global__ void build_seq_table_kernel(const float* __restrict__ W,
                                       const float* __restrict__ b,
                                       float* __restrict__ table,
                                       int num_tokens, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (num_tokens + 1) * D;
    if (idx >= total) return;
    int d = idx % D;
    int t = idx / D;
    if (t < num_tokens) {
        table[idx] = W[d * num_tokens + t] + b[d];
    } else {
        table[idx] = b[d];
    }
}

// Gather compact valid rows: dst[v, d] = src[valid_to_orig[v], d]
__global__ void gather_valid_rows_kernel(const float* __restrict__ src,
                                         const int32_t* __restrict__ valid_to_orig,
                                         float* __restrict__ dst,
                                         int Nv, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Nv) * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    int v = static_cast<int>(idx / D);
    dst[idx] = src[static_cast<size_t>(valid_to_orig[v]) * D + d];
}

// Build edge_FFN input [E, 384] = cat(s[src], s[dst], z[e])
__global__ void cat_edge_ffn_in_kernel(const float* __restrict__ s,
                                       const float* __restrict__ z,
                                       const int32_t* __restrict__ src_knn,
                                       float* __restrict__ out,
                                       int Nv, int K, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Nv) * K * (3 * D);
    if (idx >= total) return;
    int c = static_cast<int>(idx % (3 * D));
    size_t e = idx / (3 * D);
    int dst = static_cast<int>(e / K);
    int src = src_knn[e];
    if (c < D) out[idx] = s[static_cast<size_t>(src) * D + c];
    else if (c < 2 * D) out[idx] = s[static_cast<size_t>(dst) * D + (c - D)];
    else out[idx] = z[e * D + (c - 2 * D)];
}

// Build attn_weight_mlp input [E, 384] = cat(s[dst], s[src], z[e]) and attn_value_mlp input [E, 256] = cat(s[src], z[e])
__global__ void cat_enc_attn_in_kernel(const float* __restrict__ s,
                                       const float* __restrict__ z,
                                       const int32_t* __restrict__ src_knn,
                                       float* __restrict__ aw_in,
                                       float* __restrict__ av_in,
                                       int Nv, int K, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Nv) * K * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t e = idx / D;
    int dst = static_cast<int>(e / K);
    int src = src_knn[e];
    float sv = s[static_cast<size_t>(src) * D + d];
    float dv = s[static_cast<size_t>(dst) * D + d];
    float zv = z[e * D + d];
    aw_in[e * (3 * D) + d] = dv;
    aw_in[e * (3 * D) + D + d] = sv;
    aw_in[e * (3 * D) + 2 * D + d] = zv;
    av_in[e * (2 * D) + d] = sv;
    av_in[e * (2 * D) + D + d] = zv;
}

// Fused exact softmax over K incoming edges + weighted sum per (group, head, d) -> [G, H * D]
// Used by BOTH encoder (G = Nv) and batched decoder (G = B)!
__global__ void grouped_edge_softmax_agg_kernel(
    const float* __restrict__ attn_logits, // [G, K, H]
    const float* __restrict__ attn_val,    // [G, K, D]
    float* __restrict__ attn_out,          // [G, H * D]
    int G, int K, int H, int D) {
    int g = blockIdx.x;
    int h = blockIdx.y;
    if (g >= G || h >= H) return;

    __shared__ float s_w[64]; // K <= 30 (safe up to K=64)
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int k = 0; k < K; ++k) {
            float v = attn_logits[(static_cast<size_t>(g) * K + k) * H + h];
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float e = expf(attn_logits[(static_cast<size_t>(g) * K + k) * H + h] - mx);
            s_w[k] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int k = 0; k < K; ++k) s_w[k] *= inv;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += s_w[k] * attn_val[(static_cast<size_t>(g) * K + k) * D + d];
        }
        attn_out[(static_cast<size_t>(g) * H + h) * D + d] = acc;
    }
}

// Decoder step init: gather s_temp[B, 128] = s_enc[pos_b] and
// neighbors_rep[B, K, 256] = cat(z_enc[pos_b, k], s_enc[src] + seq_table[decoded_tok[b, src]])
__global__ void dec_step_prep_kernel(
    const float* __restrict__ s_enc,       // [Nv, 128]
    const float* __restrict__ z_enc,       // [Nv * K, 128]
    const int32_t* __restrict__ src_knn,   // [Nv * K]
    const float* __restrict__ seq_table,   // [34, 128]
    const int32_t* __restrict__ dec_tok,   // [B, Nv] (0..32 or 33 for undecoded)
    const int32_t* __restrict__ cur_pos,   // [B]
    float* __restrict__ s_temp,            // [B, 128]
    float* __restrict__ neighbors_rep,     // [B, K, 256]
    int B, int Nv, int K, int D) {
    int b = blockIdx.x;
    int k = blockIdx.y;
    if (b >= B || k >= K) return;
    int pos = cur_pos[b];
    if (pos < 0 || pos >= Nv) return;

    int e = pos * K + k;
    int src = src_knn[e];
    int tok = dec_tok[static_cast<size_t>(b) * Nv + src];
    float* nb = neighbors_rep + (static_cast<size_t>(b) * K + k) * (2 * D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        if (k == 0) s_temp[static_cast<size_t>(b) * D + d] = s_enc[static_cast<size_t>(pos) * D + d];
        nb[d] = z_enc[static_cast<size_t>(e) * D + d];
        nb[D + d] = s_enc[static_cast<size_t>(src) * D + d] + seq_table[static_cast<size_t>(tok) * D + d];
    }
}

// Decoder layer attn_weight_mlp input: aw_in[b, k, 384] = cat(s_temp[b, 128], neighbors_rep[b, k, 256])
__global__ void dec_cat_aw_in_kernel(
    const float* __restrict__ s_temp,        // [B, 128]
    const float* __restrict__ neighbors_rep, // [B, K, 256]
    float* __restrict__ aw_in,               // [B, K, 384]
    int B, int K, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * K * (3 * D);
    if (idx >= total) return;
    int c = static_cast<int>(idx % (3 * D));
    size_t bk = idx / (3 * D);
    int b = static_cast<int>(bk / K);
    if (c < D) aw_in[idx] = s_temp[static_cast<size_t>(b) * D + c];
    else aw_in[idx] = neighbors_rep[bk * (2 * D) + (c - D)];
}

// Sample canonical AA token (2..21) from logits[B, 33] + constraint_mask[pos_b, 20], update dec_tok & logits_out
__global__ void dec_sample_step_kernel(
    const float* __restrict__ step_logits,     // [B, 33]
    const float* __restrict__ constraint_mask, // [Nv, 20] (optional)
    const int32_t* __restrict__ cur_pos,       // [B]
    const float* __restrict__ step_u,          // [B] uniform in [0, 1)
    int32_t* __restrict__ dec_tok,             // [B, Nv]
    float* __restrict__ logits_out,            // [B, Nv, 33] (optional)
    int B, int Nv, int num_tokens, int can_off, int n_can,
    float temperature, bool greedy) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int pos = cur_pos[b];
    if (pos < 0 || pos >= Nv) return;

    const float* lg = step_logits + static_cast<size_t>(b) * num_tokens;
    const float* cm = constraint_mask ? (constraint_mask + static_cast<size_t>(pos) * n_can) : nullptr;

    float vals[20];
    float mx = -1e30f;
    int best_aa = 0;
    for (int a = 0; a < n_can; ++a) {
        float v = lg[can_off + a] + (cm ? cm[a] : 0.0f);
        vals[a] = v;
        if (v > mx) {
            mx = v;
            best_aa = a;
        }
    }

    int chosen = best_aa;
    if (!greedy) {
        float inv_t = 1.0f / temperature;
        float sum = 0.0f;
        for (int a = 0; a < n_can; ++a) {
            vals[a] = expf((vals[a] - mx) * inv_t);
            sum += vals[a];
        }
        if (sum > 0.0f && isfinite(sum)) {
            float u = step_u[b] * sum;
            float cdf = 0.0f;
            chosen = best_aa;
            for (int a = 0; a < n_can; ++a) {
                cdf += vals[a];
                if (u < cdf) {
                    chosen = a;
                    break;
                }
            }
        }
    }

    dec_tok[static_cast<size_t>(b) * Nv + pos] = chosen + can_off;
    if (logits_out) {
        float* dst = logits_out + (static_cast<size_t>(b) * Nv + pos) * num_tokens;
        for (int t = 0; t < num_tokens; ++t) dst[t] = lg[t];
    }
}

} // namespace

BoltzIFEngine::BoltzIFEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

BoltzIFEngine::~BoltzIFEngine() {
    free_encoded_buffers();
    if (d_seq_table_) cudaFree(d_seq_table_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void BoltzIFEngine::free_encoded_buffers() {
    if (d_s_enc_) { cudaFree(d_s_enc_); d_s_enc_ = nullptr; }
    if (d_z_enc_) { cudaFree(d_z_enc_); d_z_enc_ = nullptr; }
    if (d_src_knn_) { cudaFree(d_src_knn_); d_src_knn_ = nullptr; }
    enc_cap_nv_ = 0;
    enc_cap_e_ = 0;
}

void BoltzIFEngine::ensure_encoded_buffers(int N_valid, int K) {
    size_t nv = static_cast<size_t>(N_valid);
    size_t e = nv * K;
    if (nv > enc_cap_nv_) {
        if (d_s_enc_) { cudaFree(d_s_enc_); d_s_enc_ = nullptr; enc_cap_nv_ = 0; }
        CUDA_CHECK(cudaMalloc(&d_s_enc_, nv * cfg_.node_dim * sizeof(float)));
        enc_cap_nv_ = nv;
    }
    if (e > enc_cap_e_) {
        if (d_z_enc_) { cudaFree(d_z_enc_); d_z_enc_ = nullptr; }
        if (d_src_knn_) { cudaFree(d_src_knn_); d_src_knn_ = nullptr; }
        enc_cap_e_ = 0;
        CUDA_CHECK(cudaMalloc(&d_z_enc_, e * cfg_.pair_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_src_knn_, e * sizeof(int32_t)));
        enc_cap_e_ = e;
    }
}

void BoltzIFEngine::load_weights(const std::string& cudw_path, const BoltzIFConfig& cfg) {
    if (cfg.topk <= 0 || cfg.topk > 64) {
        throw std::runtime_error("BoltzIFEngine::load_weights: topk must be in [1, 64]");
    }
    cfg_ = cfg;
    slab_.load(cudw_path, stream_);

    w_.embedder = bind_input_embedder(slab_, cfg_.embedder, "input_embedder.");
    w_.lin_tok_to_node_w = slab_.f32("inverse_folding_encoder.linear_token_to_node.weight");
    w_.lin_tok_to_node_b = slab_.f32("inverse_folding_encoder.linear_token_to_node.bias");
    w_.lin_tok_to_pair_w = slab_.f32("inverse_folding_encoder.linear_token_to_pair.weight");
    w_.lin_tok_to_pair_b = slab_.f32("inverse_folding_encoder.linear_token_to_pair.bias");
    w_.gauss_offset = slab_.f32("inverse_folding_encoder.distance_gaussian_smearing.offset");

    w_.enc_layers.resize(cfg_.num_encoder_layers);
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        w_.enc_layers[l] = bind_enc_layer(
            slab_, "inverse_folding_encoder.encoder_layers." + std::to_string(l) + ".");
    }
    w_.dec_layers.resize(cfg_.num_decoder_layers);
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        w_.dec_layers[l] = bind_dec_layer(
            slab_, "structure_module.decoder_layers." + std::to_string(l) + ".");
    }
    w_.seq_to_s_w = slab_.f32("structure_module.seq_to_s.weight");
    w_.seq_to_s_b = slab_.f32("structure_module.seq_to_s.bias");
    w_.predictor_w = slab_.f32("structure_module.predictor.weight");

    // Precompute [34, 128] seq_to_s lookup table on GPU
    if (!d_seq_table_) {
        CUDA_CHECK(cudaMalloc(&d_seq_table_, static_cast<size_t>(cfg_.num_tokens + 1) * cfg_.node_dim * sizeof(float)));
    }
    int tot = (cfg_.num_tokens + 1) * cfg_.node_dim;
    build_seq_table_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
        w_.seq_to_s_w, w_.seq_to_s_b, d_seq_table_, cfg_.num_tokens, cfg_.node_dim);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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

    // 1. Compact valid_mask & build exact top-k Euclidean k-NN graph on host (<0.2 ms for N~500)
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

    // 2. Build exact 332-d edge features on host (geo_feat 256 + edge_attr 68 + bond 8)
    // Exact match to inverse_fold.py:397-462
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

            // geo_feat [256]: dst_atom outer (i=0..3), src_atom inner (j=0..3), gaussian g=0..15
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

            // edge_attr [68]: rel_pos one-hot [66] + same_chain [1] + same_residue [1]
            bool same_chain = (in.asym_id[os] == asym_d);
            bool same_res = (in.res_index[os] == res_d);
            int d_res = 2 * cfg_.r_max + 1; // 65 for cross-chain
            if (same_chain) {
                int diff = (res_d - in.res_index[os]) + cfg_.r_max;
                d_res = std::min(std::max(diff, 0), 2 * cfg_.r_max);
            }
            ef[256 + d_res] = 1.0f;
            ef[256 + 66] = same_chain ? 1.0f : 0.0f;
            ef[256 + 67] = same_res ? 1.0f : 0.0f;

            // bond [8]: token_bonds[od, os] (1) + one_hot(type_bonds[od, os], 7)
            size_t pair_orig = static_cast<size_t>(od) * N + os;
            ef[324] = in.token_bonds[pair_orig];
            int tb = in.type_bonds[pair_orig];
            if (tb >= 0 && tb < 7) ef[325 + tb] = 1.0f;
        }
    }

    // 3. Reserve GPU scratch arena and resident encoded buffers (accounts for InputEmbedder ~7200*M floats)
    size_t scratch_bytes = std::max<size_t>({
        256ULL * 1024 * 1024,
        static_cast<size_t>(M) * 7200 * sizeof(float) + static_cast<size_t>(N) * 1024 * sizeof(float) + 32ULL * 1024 * 1024,
        static_cast<size_t>(E) * 2048 * sizeof(float) + static_cast<size_t>(N) * 1024 * sizeof(float) + 32ULL * 1024 * 1024,
    });
    scratch_.reserve(scratch_bytes);
    scratch_.reset();
    ensure_encoded_buffers(Nv, K);
    enc_N_ = N;
    enc_Nv_ = Nv;
    enc_K_ = K;

    CUDA_CHECK(cudaMemcpyAsync(d_src_knn_, h_src_knn.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // 4. Upload InputEmbedder inputs & run InputEmbedder -> d_s_inputs [N, 384]
    ArenaScope enc_scope(scratch_);
    float* d_s_inputs = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.embedder.token_s);
    {
        ArenaScope emb_s(scratch_);
        InputEmbedderDeviceInputs ein{};
        ein.M = M;
        ein.N = N;
        float* d_af = scratch_.alloc<float>(static_cast<size_t>(M) * 388);
        float* d_rp = scratch_.alloc<float>(static_cast<size_t>(M) * 3);
        float* d_am = scratch_.alloc<float>(M);
        int32_t* d_uid = scratch_.alloc<int32_t>(M);
        int32_t* d_a2t = scratch_.alloc<int32_t>(M);
        float* d_rt = scratch_.alloc<float>(static_cast<size_t>(N) * 33);
        float* d_pd = scratch_.alloc<float>(static_cast<size_t>(N) * 34);
        int32_t* d_mf = scratch_.alloc<int32_t>(N);
        int32_t* d_mod = scratch_.alloc<int32_t>(N);
        float* d_cyc = scratch_.alloc<float>(N);
        int32_t* d_mt = scratch_.alloc<int32_t>(N);

        CUDA_CHECK(cudaMemcpyAsync(d_af, in.atom_feats.data(), static_cast<size_t>(M) * 388 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_rp, in.ref_pos.data(), static_cast<size_t>(M) * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_am, in.atom_pad_mask.data(), M * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_uid, in.ref_space_uid.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_a2t, in.atom_to_tok_idx.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_rt, in.res_type.data(), static_cast<size_t>(N) * 33 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_pd, in.profile_del.data(), static_cast<size_t>(N) * 34 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mf, in.method_feature.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mod, in.modified.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_cyc, in.cyclic.data(), N * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mt, in.mol_type.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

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

        run_input_embedder_f32(cublas_, stream_, ein, w_.embedder, cfg_.embedder, d_s_inputs, scratch_);
    }

    if (debug_out) {
        debug_out->N = N;
        debug_out->N_valid = Nv;
        debug_out->K = K;
        debug_out->valid_to_orig = valid_to_orig_;
        debug_out->src_knn = h_src_knn;
        debug_out->h_s_inputs.resize(static_cast<size_t>(N) * cfg_.embedder.token_s);
        CUDA_CHECK(cudaMemcpyAsync(debug_out->h_s_inputs.data(), d_s_inputs,
                                   debug_out->h_s_inputs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    // 5. Project valid s_inputs -> d_s_enc_ [Nv, 128] and edge_feats -> d_z_enc_ [E, 128]
    int D = cfg_.node_dim;
    int H = cfg_.num_heads;
    {
        ArenaScope ps(scratch_);
        int32_t* d_v2o = scratch_.alloc<int32_t>(Nv);
        float* d_s_val = scratch_.alloc<float>(static_cast<size_t>(Nv) * cfg_.embedder.token_s);
        float* d_ef = scratch_.alloc<float>(static_cast<size_t>(E) * kEdgeDim);
        CUDA_CHECK(cudaMemcpyAsync(d_v2o, valid_to_orig_.data(), Nv * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ef, h_edge_feats.data(), static_cast<size_t>(E) * kEdgeDim * sizeof(float), cudaMemcpyHostToDevice, stream_));

        size_t tot_sv = static_cast<size_t>(Nv) * cfg_.embedder.token_s;
        gather_valid_rows_kernel<<<(tot_sv + 255) / 256, 256, 0, stream_>>>(
            d_s_inputs, d_v2o, d_s_val, Nv, cfg_.embedder.token_s);

        linear_f32(cublas_, stream_, d_s_val, w_.lin_tok_to_node_w, w_.lin_tok_to_node_b,
                   d_s_enc_, Nv, D, cfg_.embedder.token_s);
        linear_f32(cublas_, stream_, d_ef, w_.lin_tok_to_pair_w, w_.lin_tok_to_pair_b,
                   d_z_enc_, E, D, kEdgeDim);
    }

    // 6. Run 6 layers of MLPAttnGNN encoder
    float* d_cat3 = scratch_.alloc<float>(static_cast<size_t>(E) * (3 * D));
    float* d_cat2 = scratch_.alloc<float>(static_cast<size_t>(E) * (2 * D));
    float* d_e_h1 = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    float* d_e_h2 = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    float* d_aw = scratch_.alloc<float>(static_cast<size_t>(E) * H);
    float* d_av = scratch_.alloc<float>(static_cast<size_t>(E) * D);
    float* d_ao_cat = scratch_.alloc<float>(static_cast<size_t>(Nv) * (H * D));
    float* d_s_h1 = scratch_.alloc<float>(static_cast<size_t>(Nv) * D);
    float* d_s_h2 = scratch_.alloc<float>(static_cast<size_t>(Nv) * D);

    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        const auto& lw = w_.enc_layers[l];

        // Edge FFN: z += BN(MLP(cat[s_src, s_dst, z]))
        size_t tot_c3 = static_cast<size_t>(E) * (3 * D);
        cat_edge_ffn_in_kernel<<<(tot_c3 + 255) / 256, 256, 0, stream_>>>(
            d_s_enc_, d_z_enc_, d_src_knn_, d_cat3, Nv, K, D);
        linear_gelu_f32(cublas_, stream_, d_cat3, lw.edge_w0, lw.edge_b0, d_e_h1, E, D, 3 * D);
        linear_f32(cublas_, stream_, d_e_h1, lw.edge_w2, lw.edge_b2, d_e_h2, E, D, D);
        launch_batchnorm1d_eval_resadd(d_e_h2, lw.edge_bn.w, lw.edge_bn.b, lw.edge_bn.mean, lw.edge_bn.var,
                                       d_z_enc_, E, D, stream_);

        // Attention weights & values: aw = MLP(cat[s_dst, s_src, z]), av = MLP(cat[s_src, z])
        size_t tot_ed = static_cast<size_t>(E) * D;
        cat_enc_attn_in_kernel<<<(tot_ed + 255) / 256, 256, 0, stream_>>>(
            d_s_enc_, d_z_enc_, d_src_knn_, d_cat3, d_cat2, Nv, K, D);
        linear_gelu_f32(cublas_, stream_, d_cat3, lw.aw_w0, lw.aw_b0, d_e_h1, E, D, 3 * D);
        linear_gelu_f32(cublas_, stream_, d_e_h1, lw.aw_w2, lw.aw_b2, d_e_h2, E, D, D);
        linear_f32(cublas_, stream_, d_e_h2, lw.aw_w4, lw.aw_b4, d_aw, E, H, D);

        linear_gelu_f32(cublas_, stream_, d_cat2, lw.av_w0, lw.av_b0, d_e_h1, E, D, 2 * D);
        linear_gelu_f32(cublas_, stream_, d_e_h1, lw.av_w2, lw.av_b2, d_e_h2, E, D, D);
        linear_f32(cublas_, stream_, d_e_h2, lw.av_w4, lw.av_b4, d_av, E, D, D);

        // Grouped scatter_softmax + weighted sum -> [Nv, 512]
        grouped_edge_softmax_agg_kernel<<<dim3(Nv, H), 128, 0, stream_>>>(d_aw, d_av, d_ao_cat, Nv, K, H, D);

        // Node attention output + BN + residual
        linear_f32(cublas_, stream_, d_ao_cat, lw.ao_w0, lw.ao_b0, d_s_h1, Nv, D, H * D);
        launch_batchnorm1d_eval_resadd(d_s_h1, lw.ao_bn.w, lw.ao_bn.b, lw.ao_bn.mean, lw.ao_bn.var,
                                       d_s_enc_, Nv, D, stream_);

        // Node FFN + BN + residual
        linear_gelu_f32(cublas_, stream_, d_s_enc_, lw.ff_w0, lw.ff_b0, d_s_h1, Nv, D, D);
        linear_f32(cublas_, stream_, d_s_h1, lw.ff_w2, lw.ff_b2, d_s_h2, Nv, D, D);
        launch_batchnorm1d_eval_resadd(d_s_h2, lw.ff_bn.w, lw.ff_bn.b, lw.ff_bn.mean, lw.ff_bn.var,
                                       d_s_enc_, Nv, D, stream_);
    }

    if (debug_out) {
        debug_out->h_s_enc.resize(static_cast<size_t>(Nv) * D);
        debug_out->h_z_enc.resize(static_cast<size_t>(E) * D);
        CUDA_CHECK(cudaMemcpyAsync(debug_out->h_s_enc.data(), d_s_enc_,
                                   debug_out->h_s_enc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(debug_out->h_z_enc.data(), d_z_enc_,
                                   debug_out->h_z_enc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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

    // Identify designed vs fixed compact valid nodes
    std::vector<int32_t> design_nodes;
    std::vector<int32_t> init_dec_tok(Nv, T_tok); // T_tok (=33) means undecoded zero-vector!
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

    // Build decoding orders [B, num_design] and uniform draws [B, num_design]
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

    // Prepare compact constraint mask [Nv, 20] if provided
    bool has_cm = (!in.constraint_mask.empty() && static_cast<int>(in.constraint_mask.size()) == N * n_can);
    std::vector<float> h_cm;
    if (has_cm) {
        h_cm.resize(static_cast<size_t>(Nv) * n_can);
        for (int v = 0; v < Nv; ++v) {
            int o = valid_to_orig_[v];
            for (int a = 0; a < n_can; ++a) h_cm[v * n_can + a] = in.constraint_mask[o * n_can + a];
        }
    }

    // Initialize batched dec_tok [B, Nv] on host -> GPU
    std::vector<int32_t> h_dec_tok(static_cast<size_t>(B) * Nv);
    for (int b = 0; b < B; ++b) {
        std::copy(init_dec_tok.begin(), init_dec_tok.end(), h_dec_tok.begin() + static_cast<size_t>(b) * Nv);
    }

    // Transpose orders & uniforms to [num_design, B] so each step uploads a contiguous [B] slice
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
    ArenaScope dec_scope(scratch_);

    int32_t* d_dec_tok = scratch_.alloc<int32_t>(static_cast<size_t>(B) * Nv);
    int32_t* d_all_pos = scratch_.alloc<int32_t>(std::max<size_t>(1, static_cast<size_t>(num_design) * B));
    float* d_all_u = scratch_.alloc<float>(std::max<size_t>(1, static_cast<size_t>(num_design) * B));
    float* d_cm = has_cm ? scratch_.alloc<float>(static_cast<size_t>(Nv) * n_can) : nullptr;
    float* d_logits_out = out_logits ? scratch_.alloc<float>(static_cast<size_t>(B) * Nv * T_tok) : nullptr;

    CUDA_CHECK(cudaMemcpyAsync(d_dec_tok, h_dec_tok.data(), h_dec_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (num_design > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_all_pos, h_step_pos.data(), h_step_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_all_u, h_step_u.data(), h_step_u.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    if (has_cm) {
        CUDA_CHECK(cudaMemcpyAsync(d_cm, h_cm.data(), h_cm.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    if (d_logits_out) {
        CUDA_CHECK(cudaMemsetAsync(d_logits_out, 0, static_cast<size_t>(B) * Nv * T_tok * sizeof(float), stream_));
    }

    // Per-step working buffers (all resident on GPU for the entire autoregressive loop!)
    float* d_s_temp = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_nb_rep = scratch_.alloc<float>(BK * (2 * D));
    float* d_aw_in = scratch_.alloc<float>(BK * (3 * D));
    float* d_e_h1 = scratch_.alloc<float>(BK * D);
    float* d_e_h2 = scratch_.alloc<float>(BK * D);
    float* d_aw = scratch_.alloc<float>(BK * H);
    float* d_av = scratch_.alloc<float>(BK * D);
    float* d_ao_cat = scratch_.alloc<float>(static_cast<size_t>(B) * (H * D));
    float* d_b_h1 = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_b_h2 = scratch_.alloc<float>(static_cast<size_t>(B) * D);
    float* d_step_logits = scratch_.alloc<float>(static_cast<size_t>(B) * T_tok);

    int BK_i = static_cast<int>(BK);
    for (int step = 0; step < num_design; ++step) {
        const int32_t* d_cur_pos = d_all_pos + static_cast<size_t>(step) * B;
        const float* d_cur_u = d_all_u + static_cast<size_t>(step) * B;

        dec_step_prep_kernel<<<dim3(B, K), 128, 0, stream_>>>(
            d_s_enc_, d_z_enc_, d_src_knn_, d_seq_table_, d_dec_tok, d_cur_pos,
            d_s_temp, d_nb_rep, B, Nv, K, D);

        for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
            const auto& lw = w_.dec_layers[l];
            size_t tot_c3 = BK * (3 * D);
            dec_cat_aw_in_kernel<<<(tot_c3 + 255) / 256, 256, 0, stream_>>>(
                d_s_temp, d_nb_rep, d_aw_in, B, K, D);

            linear_gelu_f32(cublas_, stream_, d_aw_in, lw.aw_w0, lw.aw_b0, d_e_h1, BK_i, D, 3 * D);
            linear_gelu_f32(cublas_, stream_, d_e_h1, lw.aw_w2, lw.aw_b2, d_e_h2, BK_i, D, D);
            linear_f32(cublas_, stream_, d_e_h2, lw.aw_w4, lw.aw_b4, d_aw, BK_i, H, D);

            linear_gelu_f32(cublas_, stream_, d_nb_rep, lw.av_w0, lw.av_b0, d_e_h1, BK_i, D, 2 * D);
            linear_gelu_f32(cublas_, stream_, d_e_h1, lw.av_w2, lw.av_b2, d_e_h2, BK_i, D, D);
            linear_f32(cublas_, stream_, d_e_h2, lw.av_w4, lw.av_b4, d_av, BK_i, D, D);

            grouped_edge_softmax_agg_kernel<<<dim3(B, H), 128, 0, stream_>>>(d_aw, d_av, d_ao_cat, B, K, H, D);

            linear_f32(cublas_, stream_, d_ao_cat, lw.ao_w0, lw.ao_b0, d_b_h1, B, D, H * D);
            launch_batchnorm1d_eval_resadd(d_b_h1, lw.ao_bn.w, lw.ao_bn.b, lw.ao_bn.mean, lw.ao_bn.var,
                                           d_s_temp, B, D, stream_);

            linear_gelu_f32(cublas_, stream_, d_s_temp, lw.ff_w0, lw.ff_b0, d_b_h1, B, D, D);
            linear_f32(cublas_, stream_, d_b_h1, lw.ff_w2, lw.ff_b2, d_b_h2, B, D, D);
            launch_batchnorm1d_eval_resadd(d_b_h2, lw.ff_bn.w, lw.ff_bn.b, lw.ff_bn.mean, lw.ff_bn.var,
                                           d_s_temp, B, D, stream_);
        }

        // predictor: LinearNoBias(128 -> 33)
        linear_f32(cublas_, stream_, d_s_temp, w_.predictor_w, nullptr, d_step_logits, B, T_tok, D);

        dec_sample_step_kernel<<<(B + 255) / 256, 256, 0, stream_>>>(
            d_step_logits, d_cm, d_cur_pos, d_cur_u, d_dec_tok, d_logits_out,
            B, Nv, T_tok, cfg_.canonicals_offset, n_can, opts.temperature, opts.greedy);
    }

    // Copy decoded tokens & logits back to host and scatter to full [B, N] layout
    CUDA_CHECK(cudaMemcpyAsync(h_dec_tok.data(), d_dec_tok, h_dec_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    std::vector<float> h_logits_v;
    if (out_logits) {
        h_logits_v.resize(static_cast<size_t>(B) * Nv * T_tok);
        CUDA_CHECK(cudaMemcpyAsync(h_logits_v.data(), d_logits_out, h_logits_v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Unk token index in BoltzGen const.tokens is 22 ("UNK")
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

} // namespace boltzgen
} // namespace cudesign
