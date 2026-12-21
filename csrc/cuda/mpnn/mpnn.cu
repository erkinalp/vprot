#include "mpnn.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace cudesign {
namespace mpnn {

namespace {

constexpr float kLnEps = 1e-5f;

// Compute virtual Cb atom for every residue [L]
__global__ void compute_cb_kernel(const float* __restrict__ X, // [L, 4, 3]
                                  float* __restrict__ Cb,      // [L, 3]
                                  int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* xi = X + i * 12;
    float nx = xi[0], ny = xi[1], nz = xi[2];
    float cax = xi[3], cay = xi[4], caz = xi[5];
    float cx = xi[6], cy = xi[7], cz = xi[8];

    float bx = cax - nx, by = cay - ny, bz = caz - nz;
    float cxv = cx - cax, cyv = cy - cay, czv = cz - caz;
    float ax = by * czv - bz * cyv;
    float ay = bz * cxv - bx * czv;
    float az = bx * cyv - by * cxv;

    Cb[i * 3 + 0] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cxv + cax;
    Cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cyv + cay;
    Cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * czv + caz;
}

// Compute Ca-Ca distance matrix row i, adjust for missing residues, and extract exact top-K neighbors.
// One block per residue i (256 threads).
__global__ void knn_ca_kernel(const float* __restrict__ X,         // [L, 4, 3]
                              const float* __restrict__ mask,      // [L]
                              float* __restrict__ D_work,          // [L, L] scratch
                              float* __restrict__ D_neighbors,     // [L, K]
                              int32_t* __restrict__ E_idx,         // [L, K]
                              float* __restrict__ mask_attend,     // [L, K]
                              int L, int K) {
    int i = blockIdx.x;
    if (i >= L) return;
    int tid = threadIdx.x;

    float mi = mask[i];
    float cax = X[i * 12 + 3];
    float cay = X[i * 12 + 4];
    float caz = X[i * 12 + 5];

    float* row = D_work + static_cast<size_t>(i) * L;

    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    float local_max = -FLT_MAX;
    for (int j = tid; j < L; j += blockDim.x) {
        float m2 = mi * mask[j];
        float dx = cax - X[j * 12 + 3];
        float dy = cay - X[j * 12 + 4];
        float dz = caz - X[j * 12 + 5];
        float d = m2 * sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
        row[j] = d;
        if (d > local_max) local_max = d;
    }
    s_val[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
        __syncthreads();
    }
    float d_max = s_val[0];
    __syncthreads();

    for (int j = tid; j < L; j += blockDim.x) {
        float m2 = mi * mask[j];
        row[j] = row[j] + (1.0f - m2) * d_max;
    }
    __syncthreads();

    // Extract K smallest elements in ascending order with deterministic tie-breaking (smaller j first).
    for (int k = 0; k < K; ++k) {
        float best_v = FLT_MAX;
        int best_j = L;
        for (int j = tid; j < L; j += blockDim.x) {
            float v = row[j];
            if (v < best_v || (v == best_v && j < best_j)) {
                best_v = v;
                best_j = j;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_j;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int oj = s_idx[tid + s];
                if (ov < s_val[tid] || (ov == s_val[tid] && oj < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oj;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int chosen = s_idx[0];
            D_neighbors[i * K + k] = s_val[0];
            E_idx[i * K + k] = chosen;
            mask_attend[i * K + k] = mi * mask[chosen];
            row[chosen] = FLT_MAX;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float atom_dist(const float* a, const float* b) {
    float dx = a[0] - b[0];
    float dy = a[1] - b[1];
    float dz = a[2] - b[2];
    return sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
}

__device__ __forceinline__ void write_rbf16(float d, float* out) {
    // D_min = 2.0, D_max = 22.0, D_count = 16
    // D_mu[m] = 2.0 + (20.0 / 15.0) * m; D_sigma = 20.0 / 16.0 = 1.25
    constexpr float inv_sigma = 16.0f / 20.0f;
    constexpr float step = 20.0f / 15.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        float mu = 2.0f + step * static_cast<float>(m);
        float z = (d - mu) * inv_sigma;
        out[m] = expf(-z * z);
    }
}

// Build [L*K, 416] raw edge features = [E_positional (16), 25 * RBF16 (400)].
__global__ void build_edge_features_kernel(
    const float* __restrict__ X,           // [L, 4, 3]
    const float* __restrict__ Cb,          // [L, 3]
    const float* __restrict__ D_neighbors, // [L, K]
    const int32_t* __restrict__ E_idx,     // [L, K]
    const int32_t* __restrict__ res_idx,   // [L]
    const int32_t* __restrict__ chain_lbl, // [L]
    const float* __restrict__ pos_w,       // [16, 66]
    const float* __restrict__ pos_b,       // [16]
    float* __restrict__ E_raw,             // [L*K, 416]
    int L, int K) {
    int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= L * K) return;
    int i = edge / K;
    int j = E_idx[edge];

    float* out = E_raw + static_cast<size_t>(edge) * 416;

    // 1. Positional encoding (16 dims)
    int offset = res_idx[i] - res_idx[j];
    int same_chain = (chain_lbl[i] == chain_lbl[j]) ? 1 : 0;
    int d_bin = same_chain ? min(max(offset + 32, 0), 64) : 65;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        out[c] = pos_w[c * 66 + d_bin] + pos_b[c];
    }

    // Atom pointers: N=0, Ca=1, C=2, O=3, Cb=4
    const float* Ni = X + i * 12 + 0;
    const float* Cai = X + i * 12 + 3;
    const float* Ci = X + i * 12 + 6;
    const float* Oi = X + i * 12 + 9;
    const float* Cbi = Cb + i * 3;

    const float* Nj = X + j * 12 + 0;
    const float* Caj = X + j * 12 + 3;
    const float* Cj = X + j * 12 + 6;
    const float* Oj = X + j * 12 + 9;
    const float* Cbj = Cb + j * 3;

    float* rbf_out = out + 16;
    // Exact order from ProteinFeatures.forward (lines 984-1008)
    write_rbf16(D_neighbors[edge], rbf_out + 0 * 16);        // 0: Ca-Ca (adjusted)
    write_rbf16(atom_dist(Ni, Nj), rbf_out + 1 * 16);        // 1: N-N
    write_rbf16(atom_dist(Ci, Cj), rbf_out + 2 * 16);        // 2: C-C
    write_rbf16(atom_dist(Oi, Oj), rbf_out + 3 * 16);        // 3: O-O
    write_rbf16(atom_dist(Cbi, Cbj), rbf_out + 4 * 16);      // 4: Cb-Cb
    write_rbf16(atom_dist(Cai, Nj), rbf_out + 5 * 16);       // 5: Ca-N
    write_rbf16(atom_dist(Cai, Cj), rbf_out + 6 * 16);       // 6: Ca-C
    write_rbf16(atom_dist(Cai, Oj), rbf_out + 7 * 16);       // 7: Ca-O
    write_rbf16(atom_dist(Cai, Cbj), rbf_out + 8 * 16);      // 8: Ca-Cb
    write_rbf16(atom_dist(Ni, Cj), rbf_out + 9 * 16);        // 9: N-C
    write_rbf16(atom_dist(Ni, Oj), rbf_out + 10 * 16);       // 10: N-O
    write_rbf16(atom_dist(Ni, Cbj), rbf_out + 11 * 16);      // 11: N-Cb
    write_rbf16(atom_dist(Cbi, Cj), rbf_out + 12 * 16);      // 12: Cb-C
    write_rbf16(atom_dist(Cbi, Oj), rbf_out + 13 * 16);      // 13: Cb-O
    write_rbf16(atom_dist(Oi, Cj), rbf_out + 14 * 16);       // 14: O-C
    write_rbf16(atom_dist(Ni, Caj), rbf_out + 15 * 16);      // 15: N-Ca
    write_rbf16(atom_dist(Ci, Caj), rbf_out + 16 * 16);      // 16: C-Ca
    write_rbf16(atom_dist(Oi, Caj), rbf_out + 17 * 16);      // 17: O-Ca
    write_rbf16(atom_dist(Cbi, Caj), rbf_out + 18 * 16);     // 18: Cb-Ca
    write_rbf16(atom_dist(Ci, Nj), rbf_out + 19 * 16);       // 19: C-N
    write_rbf16(atom_dist(Oi, Nj), rbf_out + 20 * 16);       // 20: O-N
    write_rbf16(atom_dist(Cbi, Nj), rbf_out + 21 * 16);      // 21: Cb-N
    write_rbf16(atom_dist(Ci, Cbj), rbf_out + 22 * 16);      // 22: C-Cb
    write_rbf16(atom_dist(Oi, Cbj), rbf_out + 23 * 16);      // 23: O-Cb
    write_rbf16(atom_dist(Ci, Oj), rbf_out + 24 * 16);       // 24: C-O
}

// Gather encoder h_EV [L*K, 3*H]: [h_V[i], h_E[i,k], h_V[E_idx[i,k]]]
__global__ void gather_enc_hEV_kernel(const float* __restrict__ h_V,     // [L, H]
                                      const float* __restrict__ h_E,     // [L*K, H]
                                      const int32_t* __restrict__ E_idx, // [L*K]
                                      float* __restrict__ h_EV,          // [L*K, 3*H]
                                      int L, int K, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * K * H;
    if (idx >= total) return;
    int c = idx % H;
    int edge = idx / H;
    int i = edge / K;
    int j = E_idx[edge];
    float* dst = h_EV + static_cast<size_t>(edge) * (3 * H);
    dst[c] = h_V[i * H + c];
    dst[H + c] = h_E[edge * H + c];
    dst[2 * H + c] = h_V[j * H + c];
}

// Sum edge messages over K neighbors with optional mask_attend and scale:
// dh[row, c] = (sum_{k=0..K-1} (mask_attend ? mask_attend[row*K+k] : 1) * msg[(row*K+k)*H + c]) / scale
__global__ void sum_messages_kernel(const float* __restrict__ msg,         // [rows*K, H]
                                    const float* __restrict__ mask_attend, // [rows*K] or nullptr
                                    float* __restrict__ dh,                // [rows, H]
                                    int rows, int K, int H, float inv_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;
    int row = idx / H;
    int c = idx % H;
    float acc = 0.0f;
    int base = row * K;
    for (int k = 0; k < K; ++k) {
        float w = mask_attend ? mask_attend[base + k] : 1.0f;
        acc += w * msg[(base + k) * H + c];
    }
    dh[idx] = acc * inv_scale;
}

// Compute rank[b, pos] = t_ where decoding_order[b, t_] == pos
__global__ void compute_rank_kernel(const int32_t* __restrict__ decoding_order, // [B, L]
                                    int32_t* __restrict__ rank,                 // [B, L]
                                    int B, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * L) return;
    int b = idx / L;
    int t = idx % L;
    int pos = decoding_order[idx];
    rank[b * L + pos] = t;
}

// Embed sequence S[B, L] -> h_S[B, L, H] using W_s[21, H]
__global__ void embed_seq_kernel(const int32_t* __restrict__ S,
                                 const float* __restrict__ W_s,
                                 float* __restrict__ h_S,
                                 int B, int L, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * H;
    if (idx >= total) return;
    int c = static_cast<int>(idx % H);
    size_t bi = idx / H;
    int aa = S[bi];
    if (aa < 0 || aa >= 21) aa = 20;
    h_S[idx] = W_s[static_cast<size_t>(aa) * H + c];
}

// Broadcast encoder h_V_enc [L, H] to [B, L, H]
__global__ void broadcast_hV_kernel(const float* __restrict__ h_V_enc,
                                    float* __restrict__ h_V_batched,
                                    int B, int L, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * H;
    if (idx >= total) return;
    size_t rem = idx % (static_cast<size_t>(L) * H);
    h_V_batched[idx] = h_V_enc[rem];
}

// Broadcast mask [L] to [B, L]
__global__ void broadcast_mask_kernel(const float* __restrict__ mask,
                                      float* __restrict__ mask_batched,
                                      int B, int L) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(B) * L) return;
    mask_batched[idx] = mask[idx % L];
}

// Gather decoder h_EV [B*L*K, 4*H] for parallel forward():
// [0:H]     = h_V[b, i]
// [H:2H]    = mask[i] * h_E[i, k]
// [2H:3H]   = mask_bw[b, i, k] * h_S[b, j]
// [3H:4H]   = mask_bw[b, i, k] * h_V[b, j] + mask_fw[b, i, k] * h_V_enc[j]
__global__ void gather_dec_parallel_hEV_kernel(
    const float* __restrict__ h_V,       // [B, L, H]
    const float* __restrict__ h_V_enc,   // [L, H]
    const float* __restrict__ h_E,       // [L, K, H]
    const float* __restrict__ h_S,       // [B, L, H]
    const int32_t* __restrict__ E_idx,   // [L, K]
    const float* __restrict__ mask,      // [L]
    const int32_t* __restrict__ rank,    // [B, L]
    float* __restrict__ h_EV,            // [B*L*K, 4*H]
    int B, int L, int K, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * K * H;
    if (idx >= total) return;
    int c = static_cast<int>(idx % H);
    size_t blk = idx / H;
    int k = static_cast<int>(blk % K);
    size_t bi = blk / K;
    int i = static_cast<int>(bi % L);
    size_t b = bi / L;

    size_t edge = static_cast<size_t>(i) * K + k;
    int j = E_idx[edge];
    float mi = mask[i];
    float mbw = (rank[b * L + j] < rank[b * L + i]) ? mi : 0.0f;
    float mfw = mi - mbw;

    float* dst = h_EV + blk * (4 * H);
    dst[c] = h_V[(b * L + i) * H + c];
    dst[H + c] = mi * h_E[edge * H + c];
    dst[2 * H + c] = mbw * h_S[(b * L + j) * H + c];
    dst[3 * H + c] = mbw * h_V[(b * L + j) * H + c] + mfw * h_V_enc[static_cast<size_t>(j) * H + c];
}

// Log-softmax over last dim V=21
__global__ void log_softmax_21_kernel(const float* __restrict__ logits, // [rows, 21]
                                      float* __restrict__ log_probs,    // [rows, 21]
                                      int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* lr = logits + r * 21;
    float* out = log_probs + r * 21;
    float m = lr[0];
    #pragma unroll
    for (int v = 1; v < 21; ++v) m = fmaxf(m, lr[v]);
    float s = 0.0f;
    #pragma unroll
    for (int v = 0; v < 21; ++v) s += expf(lr[v] - m);
    float lse = m + logf(s);
    #pragma unroll
    for (int v = 0; v < 21; ++v) out[v] = lr[v] - lse;
}

// Gather decoder h_EV_t [B*K, 4*H] for single autoregressive step t_ across B sequences.
__global__ void gather_dec_step_hEV_kernel(
    const float* __restrict__ h_V_layer,      // [B, L, H]
    const float* __restrict__ h_V_enc,        // [L, H]
    const float* __restrict__ h_E,            // [L, K, H]
    const float* __restrict__ h_S,            // [B, L, H]
    const int32_t* __restrict__ E_idx,        // [L, K]
    const float* __restrict__ mask,           // [L]
    const int32_t* __restrict__ decoding_order, // [B, L]
    const int32_t* __restrict__ rank,         // [B, L]
    float* __restrict__ h_EV_t,               // [B*K, 4*H]
    float* __restrict__ h_V_t_out,            // [B, H]
    float* __restrict__ mask_t_out,           // [B]
    int t_, int B, int L, int K, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * K * H) return;
    int c = idx % H;
    int bk = idx / H;
    int k = bk % K;
    int b = bk / K;

    int pos = decoding_order[b * L + t_];
    int edge = pos * K + k;
    int j = E_idx[edge];
    float mi = mask[pos];
    float mbw = (rank[b * L + j] < t_) ? mi : 0.0f;
    float mfw = mi - mbw;

    float hv_pos = h_V_layer[(b * L + pos) * H + c];
    if (k == 0) {
        h_V_t_out[b * H + c] = hv_pos;
        if (c == 0) mask_t_out[b] = mi;
    }

    float* dst = h_EV_t + static_cast<size_t>(bk) * (4 * H);
    dst[c] = hv_pos;
    dst[H + c] = mi * h_E[edge * H + c];
    dst[2 * H + c] = mbw * h_S[(b * L + j) * H + c];
    dst[3 * H + c] = mbw * h_V_layer[(b * L + j) * H + c] + mfw * h_V_enc[j * H + c];
}

// Scatter h_V_new [B, H] into h_V_next[b, decoding_order[b, t_], :]
__global__ void scatter_hV_step_kernel(const float* __restrict__ h_V_new,
                                       const int32_t* __restrict__ decoding_order,
                                       float* __restrict__ h_V_next,
                                       int t_, int B, int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int c = idx % H;
    int pos = decoding_order[b * L + t_];
    h_V_next[(b * L + pos) * H + c] = h_V_new[idx];
}

// Sample token at step t_ for all B sequences, update S, h_S, all_probs, optional all_logits.
__global__ void sample_step_kernel(
    const float* __restrict__ logits_t,         // [B, 21]
    const int32_t* __restrict__ S_true,         // [B, L]
    const float* __restrict__ chain_mask_eff,   // [B, L]
    const float* __restrict__ mask,             // [L]
    const int32_t* __restrict__ decoding_order, // [B, L]
    const float* __restrict__ omit_AAs,         // [21]
    const float* __restrict__ bias_AAs,         // [21]
    const float* __restrict__ uniforms,         // [B, L] or nullptr (greedy)
    const float* __restrict__ W_s,              // [21, H]
    int32_t* __restrict__ S_out,                // [B, L]
    float* __restrict__ h_S,                    // [B, L, H]
    float* __restrict__ all_probs,              // [B, L, 21]
    float* __restrict__ all_logits,             // [B, L, 21] or nullptr
    float inv_temp, bool greedy, int t_, int B, int L, int H) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int pos = decoding_order[b * L + t_];
    float cm = chain_mask_eff[b * L + pos];
    float m = mask[pos];
    const float* lg = logits_t + b * 21;

    if (all_logits) {
        float* lg_dst = all_logits + (b * L + pos) * 21;
        #pragma unroll
        for (int v = 0; v < 21; ++v) lg_dst[v] = lg[v];
    }

    int chosen = S_true[b * L + pos];
    if (m != 0.0f) {
        float scaled[21];
        float max_v = -FLT_MAX;
        int argmax_v = 0;
        #pragma unroll
        for (int v = 0; v < 21; ++v) {
            float val = lg[v] * inv_temp - omit_AAs[v] * 1e8f + bias_AAs[v] * inv_temp;
            scaled[v] = val;
            if (val > max_v) {
                max_v = val;
                argmax_v = v;
            }
        }
        float probs[21];
        float sum_p = 0.0f;
        #pragma unroll
        for (int v = 0; v < 21; ++v) {
            probs[v] = expf(scaled[v] - max_v);
            sum_p += probs[v];
        }
        float inv_s = 1.0f / sum_p;
        #pragma unroll
        for (int v = 0; v < 21; ++v) probs[v] *= inv_s;

        int sampled = argmax_v;
        if (!greedy && uniforms != nullptr) {
            float u = uniforms[b * L + t_];
            float cdf = 0.0f;
            sampled = 20;
            for (int v = 0; v < 21; ++v) {
                cdf += probs[v];
                if (u < cdf) {
                    sampled = v;
                    break;
                }
            }
        }

        float* p_dst = all_probs + (b * L + pos) * 21;
        #pragma unroll
        for (int v = 0; v < 21; ++v) p_dst[v] = cm * probs[v];

        if (cm > 0.5f) chosen = sampled;
    }

    S_out[b * L + pos] = chosen;
    float* hs_dst = h_S + (b * L + pos) * H;
    const float* ws_row = W_s + chosen * H;
    for (int c = 0; c < H; ++c) {
        hs_dst[c] = ws_row[c];
    }
}

// Initialize fixed positions across all B batch elements: S_out[b, i] = S_true[i], h_S[b, i, :] = W_s[S_true[i], :].
__global__ void init_fixed_state_kernel(const int32_t* __restrict__ S_true_1d,
                                        const uint8_t* __restrict__ is_fixed,
                                        const float* __restrict__ W_s,
                                        int32_t* __restrict__ S_out,
                                        float* __restrict__ h_S,
                                        int B, int L, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * L * H;
    if (idx >= total) return;
    int c = static_cast<int>(idx % H);
    size_t bl = idx / H;
    int pos = static_cast<int>(bl % L);
    if (!is_fixed[pos]) return;
    int aa = S_true_1d[pos];
    if (aa < 0 || aa >= 21) aa = 20;
    if (c == 0) S_out[bl] = aa;
    h_S[idx] = W_s[static_cast<size_t>(aa) * H + c];
}

// Accumulate state s weighted logits: logits_accum[b, v] += scale * logits_s[b, v]
__global__ void accum_weighted_logits_kernel(const float* __restrict__ logits_s,
                                             float* __restrict__ logits_accum,
                                             float scale, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 21) return;
    logits_accum[idx] += scale * logits_s[idx];
}

// Sample shared token for tied group g across B sequences from combined temperature-scaled logits_accum.
__global__ void multistate_choose_token_kernel(const float* __restrict__ logits_accum, // [B, 21]
                                               const float* __restrict__ omit_AAs,     // [21]
                                               const float* __restrict__ bias_AAs,     // [21]
                                               const float* __restrict__ uniforms,     // [B, G] or nullptr
                                               int32_t* __restrict__ out_chosen,       // [B]
                                               int32_t* __restrict__ out_group_tokens, // [B, G]
                                               float* __restrict__ out_group_probs,    // [B, G, 21]
                                               float inv_temp, bool greedy, int g, int B, int G) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* lg = logits_accum + b * 21;
    float scaled[21];
    float max_v = -FLT_MAX;
    int argmax_v = 0;
    #pragma unroll
    for (int v = 0; v < 21; ++v) {
        float val = lg[v] - omit_AAs[v] * 1e8f + bias_AAs[v] * inv_temp;
        scaled[v] = val;
        if (val > max_v) {
            max_v = val;
            argmax_v = v;
        }
    }
    float probs[21];
    float sum_p = 0.0f;
    #pragma unroll
    for (int v = 0; v < 21; ++v) {
        probs[v] = expf(scaled[v] - max_v);
        sum_p += probs[v];
    }
    float inv_s = 1.0f / sum_p;
    #pragma unroll
    for (int v = 0; v < 21; ++v) probs[v] *= inv_s;

    int chosen = argmax_v;
    if (!greedy && uniforms != nullptr) {
        float u = uniforms[b * G + g];
        float cdf = 0.0f;
        chosen = 20;
        for (int v = 0; v < 21; ++v) {
            cdf += probs[v];
            if (u < cdf) {
                chosen = v;
                break;
            }
        }
    }
    out_chosen[b] = chosen;
    out_group_tokens[b * G + g] = chosen;
    float* p_dst = out_group_probs + (b * G + g) * 21;
    #pragma unroll
    for (int v = 0; v < 21; ++v) p_dst[v] = probs[v];
}

// Scatter shared chosen token & W_s embedding into state s at decoding_order[b, t_].
__global__ void scatter_chosen_token_kernel(const int32_t* __restrict__ chosen,
                                            const int32_t* __restrict__ decoding_order,
                                            const float* __restrict__ W_s,
                                            int32_t* __restrict__ S_out,
                                            float* __restrict__ h_S,
                                            int t_, int B, int L, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int c = idx % H;
    int pos = decoding_order[b * L + t_];
    int aa = chosen[b];
    if (c == 0) S_out[b * L + pos] = aa;
    h_S[(b * L + pos) * H + c] = W_s[aa * H + c];
}

void run_linear_f32(cublasHandle_t cublas, cudaStream_t stream,
                    const float* x, const float* w, const float* b,
                    float* y, int M, int N, int K, bool with_gelu) {
    gemm_nn_t_f32(cublas, M, N, K, x, K, w, K, y, N);
    int total = M * N;
    int blocks = (total + 255) / 256;
    if (with_gelu) {
        add_bias_gelu_kernel<<<blocks, 256, 0, stream>>>(y, b, M, N);
    } else if (b != nullptr) {
        add_bias_kernel<<<blocks, 256, 0, stream>>>(y, b, M, N);
    }
}

void run_ffn_residual_ln_f32(cublasHandle_t cublas, cudaStream_t stream,
                             const float* h_in,
                             const float* w_in, const float* b_in,
                             const float* w_out, const float* b_out,
                             const float* ln_w, const float* ln_b,
                             const float* row_mask,
                             float* scratch_ff, // [rows, 4*H]
                             float* scratch_dh, // [rows, H]
                             float* h_out,      // [rows, H]
                             int rows, int H) {
    run_linear_f32(cublas, stream, h_in, w_in, b_in, scratch_ff, rows, 4 * H, H, true);
    run_linear_f32(cublas, stream, scratch_ff, w_out, b_out, scratch_dh, rows, H, 4 * H, false);
    launch_residual_layernorm_f32(h_in, scratch_dh, ln_w, ln_b, row_mask, h_out, rows, H, kLnEps, stream);
}

} // namespace

ProteinMPNNEngine::ProteinMPNNEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    // Strict IEEE FP32 math (no TF32 truncation) for lossless oracle parity!
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

ProteinMPNNEngine::~ProteinMPNNEngine() {
    if (d_enc_h_V_) cudaFree(d_enc_h_V_);
    if (d_enc_h_E_) cudaFree(d_enc_h_E_);
    if (d_enc_E_idx_) cudaFree(d_enc_E_idx_);
    if (d_enc_mask_) cudaFree(d_enc_mask_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void ProteinMPNNEngine::load_weights(const std::string& cudw_path, const MpnnConfig& cfg) {
    cfg_ = cfg;
    slab_.load(cudw_path, stream_);

    w_.pos_w = slab_.f32("features.embeddings.linear.weight");
    w_.pos_b = slab_.f32("features.embeddings.linear.bias");
    w_.edge_emb_w = slab_.f32("features.edge_embedding.weight");
    w_.norm_edges_w = slab_.f32("features.norm_edges.weight");
    w_.norm_edges_b = slab_.f32("features.norm_edges.bias");
    w_.W_e_w = slab_.f32("W_e.weight");
    w_.W_e_b = slab_.f32("W_e.bias");
    w_.W_s_w = slab_.f32("W_s.weight");
    w_.W_out_w = slab_.f32("W_out.weight");
    w_.W_out_b = slab_.f32("W_out.bias");

    w_.enc.resize(cfg_.num_encoder_layers);
    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        auto& e = w_.enc[l];
        e.W1_w = slab_.f32(p + "W1.weight");
        e.W1_b = slab_.f32(p + "W1.bias");
        e.W2_w = slab_.f32(p + "W2.weight");
        e.W2_b = slab_.f32(p + "W2.bias");
        e.W3_w = slab_.f32(p + "W3.weight");
        e.W3_b = slab_.f32(p + "W3.bias");
        e.W11_w = slab_.f32(p + "W11.weight");
        e.W11_b = slab_.f32(p + "W11.bias");
        e.W12_w = slab_.f32(p + "W12.weight");
        e.W12_b = slab_.f32(p + "W12.bias");
        e.W13_w = slab_.f32(p + "W13.weight");
        e.W13_b = slab_.f32(p + "W13.bias");
        e.norm1_w = slab_.f32(p + "norm1.weight");
        e.norm1_b = slab_.f32(p + "norm1.bias");
        e.norm2_w = slab_.f32(p + "norm2.weight");
        e.norm2_b = slab_.f32(p + "norm2.bias");
        e.norm3_w = slab_.f32(p + "norm3.weight");
        e.norm3_b = slab_.f32(p + "norm3.bias");
        e.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        e.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        e.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        e.dense_out_b = slab_.f32(p + "dense.W_out.bias");
    }

    w_.dec.resize(cfg_.num_decoder_layers);
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        auto& d = w_.dec[l];
        d.W1_w = slab_.f32(p + "W1.weight");
        d.W1_b = slab_.f32(p + "W1.bias");
        d.W2_w = slab_.f32(p + "W2.weight");
        d.W2_b = slab_.f32(p + "W2.bias");
        d.W3_w = slab_.f32(p + "W3.weight");
        d.W3_b = slab_.f32(p + "W3.bias");
        d.norm1_w = slab_.f32(p + "norm1.weight");
        d.norm1_b = slab_.f32(p + "norm1.bias");
        d.norm2_w = slab_.f32(p + "norm2.weight");
        d.norm2_b = slab_.f32(p + "norm2.bias");
        d.dense_in_w = slab_.f32(p + "dense.W_in.weight");
        d.dense_in_b = slab_.f32(p + "dense.W_in.bias");
        d.dense_out_w = slab_.f32(p + "dense.W_out.weight");
        d.dense_out_b = slab_.f32(p + "dense.W_out.bias");
    }
}

void ProteinMPNNEngine::ensure_enc_capacity(int L, int K) {
    if (L <= enc_cap_L_ && K <= enc_cap_K_) return;
    if (d_enc_h_V_) cudaFree(d_enc_h_V_);
    if (d_enc_h_E_) cudaFree(d_enc_h_E_);
    if (d_enc_E_idx_) cudaFree(d_enc_E_idx_);
    if (d_enc_mask_) cudaFree(d_enc_mask_);

    int H = cfg_.hidden_dim;
    CUDA_CHECK(cudaMalloc(&d_enc_h_V_, static_cast<size_t>(L) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_enc_h_E_, static_cast<size_t>(L) * K * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_enc_E_idx_, static_cast<size_t>(L) * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_enc_mask_, static_cast<size_t>(L) * sizeof(float)));

    size_t scratch_floats =
        static_cast<size_t>(L) * 12 +               // X
        static_cast<size_t>(L) * 3 +                // Cb
        static_cast<size_t>(L) * L +                // D_work
        static_cast<size_t>(L) * K * 2 +            // D_neighbors, mask_attend
        static_cast<size_t>(L) * 2 +                // res_idx, chain_lbl
        static_cast<size_t>(L) * K * 416 +          // E_raw / h_EV (max 416)
        static_cast<size_t>(L) * K * H * 3 +        // E_emb, msg_tmp1, msg_tmp2
        static_cast<size_t>(L) * H * 8 +            // dh, h_V_tmp, ff
        4096;
    enc_arena_.reserve(scratch_floats * sizeof(float) + 65536);
    enc_cap_L_ = L;
    enc_cap_K_ = K;
}

void ProteinMPNNEngine::ensure_dec_capacity(int B, int L, int K) {
    if (B <= dec_cap_B_ && L <= dec_cap_L_ && K <= dec_cap_K_) return;
    int H = cfg_.hidden_dim;
    size_t BL = static_cast<size_t>(B) * L;
    size_t BLK = BL * K;
    size_t scratch_floats =
        BL * 6 +                     // S, S_true, decoding_order, rank, chain_mask_eff, mask_b
        BL * 21 * 3 +                // probs, logits, uniforms
        BL * H * (cfg_.num_decoder_layers + 3) + // h_V_stack, h_S, h_V_tmp
        BLK * (4 * H) +              // h_EV (parallel)
        BLK * H * 2 +                // msg1, msg2 (parallel)
        BL * (4 * H) +               // ff scratch
        static_cast<size_t>(B) * H * 16 +
        65536;
    dec_arena_.reserve(scratch_floats * sizeof(float) + 131072);
    dec_cap_B_ = B;
    dec_cap_L_ = L;
    dec_cap_K_ = K;
}

void ProteinMPNNEngine::encode_backbone(int L,
                                        const float* X_host,
                                        const float* mask_host,
                                        const int32_t* residue_idx_host,
                                        const int32_t* chain_labels_host) {
    int K = std::min(cfg_.top_k, L);
    int H = cfg_.hidden_dim;
    ensure_enc_capacity(L, K);
    enc_arena_.reset();

    float* d_X = enc_arena_.alloc<float>(static_cast<size_t>(L) * 12);
    float* d_Cb = enc_arena_.alloc<float>(static_cast<size_t>(L) * 3);
    int32_t* d_res_idx = enc_arena_.alloc<int32_t>(L);
    int32_t* d_chain_lbl = enc_arena_.alloc<int32_t>(L);
    float* d_D_work = enc_arena_.alloc<float>(static_cast<size_t>(L) * L);
    float* d_D_nb = enc_arena_.alloc<float>(static_cast<size_t>(L) * K);
    float* d_mask_attend = enc_arena_.alloc<float>(static_cast<size_t>(L) * K);
    float* d_E_raw = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * 416);
    float* d_E_tmp = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    float* d_E_norm = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    float* d_msg1 = enc_arena_.alloc<float>(static_cast<size_t>(L) * K * H);
    float* d_dh = enc_arena_.alloc<float>(static_cast<size_t>(L) * H);
    float* d_hV_tmp = enc_arena_.alloc<float>(static_cast<size_t>(L) * H);
    float* d_ff = enc_arena_.alloc<float>(static_cast<size_t>(L) * 4 * H);

    CUDA_CHECK(cudaMemcpyAsync(d_X, X_host, static_cast<size_t>(L) * 12 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_enc_mask_, mask_host, static_cast<size_t>(L) * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_res_idx, residue_idx_host, static_cast<size_t>(L) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_chain_lbl, chain_labels_host, static_cast<size_t>(L) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // 1. ProteinFeatures
    compute_cb_kernel<<<(L + 255) / 256, 256, 0, stream_>>>(d_X, d_Cb, L);
    knn_ca_kernel<<<L, 256, 0, stream_>>>(d_X, d_enc_mask_, d_D_work, d_D_nb, d_enc_E_idx_, d_mask_attend, L, K);
    build_edge_features_kernel<<<(L * K + 255) / 256, 256, 0, stream_>>>(
        d_X, d_Cb, d_D_nb, d_enc_E_idx_, d_res_idx, d_chain_lbl, w_.pos_w, w_.pos_b, d_E_raw, L, K);

    // E = norm_edges(edge_embedding(E_raw))  [L*K, 416] -> [L*K, 128]
    run_linear_f32(cublas_, stream_, d_E_raw, w_.edge_emb_w, nullptr, d_E_tmp, L * K, H, 416, false);
    launch_layernorm_f32(d_E_tmp, w_.norm_edges_w, w_.norm_edges_b, d_E_norm, L * K, H, kLnEps, stream_);

    // h_V = 0, h_E = W_e(E)
    CUDA_CHECK(cudaMemsetAsync(d_enc_h_V_, 0, static_cast<size_t>(L) * H * sizeof(float), stream_));
    run_linear_f32(cublas_, stream_, d_E_norm, w_.W_e_w, w_.W_e_b, d_enc_h_E_, L * K, H, H, false);

    // 2. Encoder layers (reuse d_E_raw as h_EV [L*K, 384], since 384 <= 416!)
    float* d_hEV = d_E_raw;
    float inv_scale = 1.0f / cfg_.scale;
    int LK = L * K;

    for (int l = 0; l < cfg_.num_encoder_layers; ++l) {
        const auto& e = w_.enc[l];
        // Node update
        gather_enc_hEV_kernel<<<(LK * H + 255) / 256, 256, 0, stream_>>>(
            d_enc_h_V_, d_enc_h_E_, d_enc_E_idx_, d_hEV, L, K, H);
        run_linear_f32(cublas_, stream_, d_hEV, e.W1_w, e.W1_b, d_msg1, LK, H, 3 * H, true);
        run_linear_f32(cublas_, stream_, d_msg1, e.W2_w, e.W2_b, d_E_tmp, LK, H, H, true);
        run_linear_f32(cublas_, stream_, d_E_tmp, e.W3_w, e.W3_b, d_msg1, LK, H, H, false);

        sum_messages_kernel<<<(L * H + 255) / 256, 256, 0, stream_>>>(
            d_msg1, d_mask_attend, d_dh, L, K, H, inv_scale);
        launch_residual_layernorm_f32(d_enc_h_V_, d_dh, e.norm1_w, e.norm1_b, nullptr, d_hV_tmp, L, H, kLnEps, stream_);

        run_ffn_residual_ln_f32(cublas_, stream_, d_hV_tmp,
                                e.dense_in_w, e.dense_in_b, e.dense_out_w, e.dense_out_b,
                                e.norm2_w, e.norm2_b, d_enc_mask_,
                                d_ff, d_dh, d_enc_h_V_, L, H);

        // Edge update
        gather_enc_hEV_kernel<<<(LK * H + 255) / 256, 256, 0, stream_>>>(
            d_enc_h_V_, d_enc_h_E_, d_enc_E_idx_, d_hEV, L, K, H);
        run_linear_f32(cublas_, stream_, d_hEV, e.W11_w, e.W11_b, d_msg1, LK, H, 3 * H, true);
        run_linear_f32(cublas_, stream_, d_msg1, e.W12_w, e.W12_b, d_E_tmp, LK, H, H, true);
        run_linear_f32(cublas_, stream_, d_E_tmp, e.W13_w, e.W13_b, d_msg1, LK, H, H, false);

        launch_residual_layernorm_f32(d_enc_h_E_, d_msg1, e.norm3_w, e.norm3_b, nullptr, d_E_norm, LK, H, kLnEps, stream_);
        CUDA_CHECK(cudaMemcpyAsync(d_enc_h_E_, d_E_norm, static_cast<size_t>(LK) * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }

    enc_state_.L = L;
    enc_state_.K = K;
    enc_state_.d_h_V = d_enc_h_V_;
    enc_state_.d_h_E = d_enc_h_E_;
    enc_state_.d_E_idx = d_enc_E_idx_;
    enc_state_.d_mask = d_enc_mask_;
}

void ProteinMPNNEngine::copy_encoded_to_host(std::vector<float>& h_V,
                                             std::vector<float>& h_E,
                                             std::vector<int32_t>& E_idx) const {
    int L = enc_state_.L;
    int K = enc_state_.K;
    int H = cfg_.hidden_dim;
    h_V.resize(static_cast<size_t>(L) * H);
    h_E.resize(static_cast<size_t>(L) * K * H);
    E_idx.resize(static_cast<size_t>(L) * K);
    CUDA_CHECK(cudaMemcpyAsync(h_V.data(), d_enc_h_V_, h_V.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_E.data(), d_enc_h_E_, h_E.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(E_idx.data(), d_enc_E_idx_, E_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ProteinMPNNEngine::forward_log_probs(int B,
                                          const int32_t* S_host,
                                          const int32_t* decoding_order_host,
                                          float* out_log_probs_host) {
    int L = enc_state_.L;
    int K = enc_state_.K;
    int H = cfg_.hidden_dim;
    ensure_dec_capacity(B, L, K);
    dec_arena_.reset();

    size_t BL = static_cast<size_t>(B) * L;
    size_t BLK = BL * K;

    int32_t* d_S = dec_arena_.alloc<int32_t>(BL);
    int32_t* d_order = dec_arena_.alloc<int32_t>(BL);
    int32_t* d_rank = dec_arena_.alloc<int32_t>(BL);
    float* d_mask_b = dec_arena_.alloc<float>(BL);
    float* d_hS = dec_arena_.alloc<float>(BL * H);
    float* d_hV = dec_arena_.alloc<float>(BL * H);
    float* d_hV_tmp = dec_arena_.alloc<float>(BL * H);
    float* d_dh = dec_arena_.alloc<float>(BL * H);
    float* d_ff = dec_arena_.alloc<float>(BL * 4 * H);
    float* d_hEV = dec_arena_.alloc<float>(BLK * 4 * H);
    float* d_msg1 = dec_arena_.alloc<float>(BLK * H);
    float* d_msg2 = dec_arena_.alloc<float>(BLK * H);
    float* d_logits = dec_arena_.alloc<float>(BL * 21);
    float* d_log_probs = dec_arena_.alloc<float>(BL * 21);

    CUDA_CHECK(cudaMemcpyAsync(d_S, S_host, BL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_order, decoding_order_host, BL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    compute_rank_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(d_order, d_rank, B, L);
    embed_seq_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(d_S, w_.W_s_w, d_hS, B, L, H);
    broadcast_hV_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(d_enc_h_V_, d_hV, B, L, H);
    broadcast_mask_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(d_enc_mask_, d_mask_b, B, L);

    float inv_scale = 1.0f / cfg_.scale;
    for (int l = 0; l < cfg_.num_decoder_layers; ++l) {
        const auto& d = w_.dec[l];
        gather_dec_parallel_hEV_kernel<<<(BLK * H + 255) / 256, 256, 0, stream_>>>(
            d_hV, d_enc_h_V_, d_enc_h_E_, d_hS, d_enc_E_idx_, d_enc_mask_, d_rank, d_hEV, B, L, K, H);
        run_linear_f32(cublas_, stream_, d_hEV, d.W1_w, d.W1_b, d_msg1, static_cast<int>(BLK), H, 4 * H, true);
        run_linear_f32(cublas_, stream_, d_msg1, d.W2_w, d.W2_b, d_msg2, static_cast<int>(BLK), H, H, true);
        run_linear_f32(cublas_, stream_, d_msg2, d.W3_w, d.W3_b, d_msg1, static_cast<int>(BLK), H, H, false);

        sum_messages_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(
            d_msg1, nullptr, d_dh, static_cast<int>(BL), K, H, inv_scale);
        launch_residual_layernorm_f32(d_hV, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, static_cast<int>(BL), H, kLnEps, stream_);

        run_ffn_residual_ln_f32(cublas_, stream_, d_hV_tmp,
                                d.dense_in_w, d.dense_in_b, d.dense_out_w, d.dense_out_b,
                                d.norm2_w, d.norm2_b, d_mask_b,
                                d_ff, d_dh, d_hV, static_cast<int>(BL), H);
    }

    run_linear_f32(cublas_, stream_, d_hV, w_.W_out_w, w_.W_out_b, d_logits, static_cast<int>(BL), 21, H, false);
    log_softmax_21_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(d_logits, d_log_probs, static_cast<int>(BL));

    CUDA_CHECK(cudaMemcpyAsync(out_log_probs_host, d_log_probs, BL * 21 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ProteinMPNNEngine::sample_batched(int B,
                                       const int32_t* S_true_host,
                                       const float* chain_mask_eff_host,
                                       const int32_t* decoding_order_host,
                                       const MpnnSampleOptions& opts,
                                       const float* uniforms_host,
                                       int32_t* out_S_host,
                                       float* out_probs_host,
                                       float* out_logits_host) {
    int L = enc_state_.L;
    int K = enc_state_.K;
    int H = cfg_.hidden_dim;
    ensure_dec_capacity(B, L, K);
    dec_arena_.reset();

    size_t BL = static_cast<size_t>(B) * L;
    int n_dec = cfg_.num_decoder_layers;

    int32_t* d_S_true = dec_arena_.alloc<int32_t>(BL);
    int32_t* d_S_out = dec_arena_.alloc<int32_t>(BL);
    int32_t* d_order = dec_arena_.alloc<int32_t>(BL);
    int32_t* d_rank = dec_arena_.alloc<int32_t>(BL);
    float* d_cm = dec_arena_.alloc<float>(BL);
    float* d_omit = dec_arena_.alloc<float>(21);
    float* d_bias = dec_arena_.alloc<float>(21);
    float* d_uniforms = uniforms_host ? dec_arena_.alloc<float>(BL) : nullptr;
    float* d_hS = dec_arena_.alloc<float>(BL * H);
    float* d_all_probs = dec_arena_.alloc<float>(BL * 21);
    float* d_all_logits = out_logits_host ? dec_arena_.alloc<float>(BL * 21) : nullptr;

    std::vector<float*> d_hV_stack(n_dec + 1);
    for (int l = 0; l <= n_dec; ++l) {
        d_hV_stack[l] = dec_arena_.alloc<float>(BL * H);
    }

    int BK = B * K;
    float* d_hEV_t = dec_arena_.alloc<float>(static_cast<size_t>(BK) * 4 * H);
    float* d_msg1 = dec_arena_.alloc<float>(static_cast<size_t>(BK) * H);
    float* d_msg2 = dec_arena_.alloc<float>(static_cast<size_t>(BK) * H);
    float* d_hV_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_hV_tmp = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_hV_new = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_dh = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_ff = dec_arena_.alloc<float>(static_cast<size_t>(B) * 4 * H);
    float* d_mask_t = dec_arena_.alloc<float>(B);
    float* d_logits_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);

    CUDA_CHECK(cudaMemcpyAsync(d_S_true, S_true_host, BL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_cm, chain_mask_eff_host, BL * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_order, decoding_order_host, BL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_omit, opts.omit_AAs, 21 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_bias, opts.bias_AAs, 21 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (d_uniforms) {
        CUDA_CHECK(cudaMemcpyAsync(d_uniforms, uniforms_host, BL * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    CUDA_CHECK(cudaMemsetAsync(d_S_out, 0, BL * sizeof(int32_t), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_hS, 0, BL * H * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_all_probs, 0, BL * 21 * sizeof(float), stream_));
    broadcast_hV_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(d_enc_h_V_, d_hV_stack[0], B, L, H);
    for (int l = 1; l <= n_dec; ++l) {
        CUDA_CHECK(cudaMemsetAsync(d_hV_stack[l], 0, BL * H * sizeof(float), stream_));
    }

    compute_rank_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(d_order, d_rank, B, L);

    float inv_scale = 1.0f / cfg_.scale;
    float inv_temp = 1.0f / std::max(opts.temperature, 1e-8f);
    bool use_greedy = opts.greedy || (uniforms_host == nullptr);

    for (int t_ = 0; t_ < L; ++t_) {
        for (int l = 0; l < n_dec; ++l) {
            const auto& d = w_.dec[l];
            gather_dec_step_hEV_kernel<<<(BK * H + 255) / 256, 256, 0, stream_>>>(
                d_hV_stack[l], d_enc_h_V_, d_enc_h_E_, d_hS, d_enc_E_idx_, d_enc_mask_,
                d_order, d_rank, d_hEV_t, d_hV_t, d_mask_t, t_, B, L, K, H);

            run_linear_f32(cublas_, stream_, d_hEV_t, d.W1_w, d.W1_b, d_msg1, BK, H, 4 * H, true);
            run_linear_f32(cublas_, stream_, d_msg1, d.W2_w, d.W2_b, d_msg2, BK, H, H, true);
            run_linear_f32(cublas_, stream_, d_msg2, d.W3_w, d.W3_b, d_msg1, BK, H, H, false);

            sum_messages_kernel<<<(B * H + 255) / 256, 256, 0, stream_>>>(
                d_msg1, nullptr, d_dh, B, K, H, inv_scale);
            launch_residual_layernorm_f32(d_hV_t, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, B, H, kLnEps, stream_);

            run_ffn_residual_ln_f32(cublas_, stream_, d_hV_tmp,
                                    d.dense_in_w, d.dense_in_b, d.dense_out_w, d.dense_out_b,
                                    d.norm2_w, d.norm2_b, d_mask_t,
                                    d_ff, d_dh, d_hV_new, B, H);

            scatter_hV_step_kernel<<<(B * H + 255) / 256, 256, 0, stream_>>>(
                d_hV_new, d_order, d_hV_stack[l + 1], t_, B, L, H);
        }

        // d_hV_new already holds h_V_stack[n_dec][b, pos] for step t_!
        run_linear_f32(cublas_, stream_, d_hV_new, w_.W_out_w, w_.W_out_b, d_logits_t, B, 21, H, false);
        sample_step_kernel<<<(B + 255) / 256, 256, 0, stream_>>>(
            d_logits_t, d_S_true, d_cm, d_enc_mask_, d_order, d_omit, d_bias,
            d_uniforms, w_.W_s_w, d_S_out, d_hS, d_all_probs, d_all_logits,
            inv_temp, use_greedy, t_, B, L, H);
    }

    CUDA_CHECK(cudaMemcpyAsync(out_S_host, d_S_out, BL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (out_probs_host) {
        CUDA_CHECK(cudaMemcpyAsync(out_probs_host, d_all_probs, BL * 21 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    if (out_logits_host) {
        CUDA_CHECK(cudaMemcpyAsync(out_logits_host, d_all_logits, BL * 21 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

MultistateResult ProteinMPNNEngine::sample_multistate(
    int B,
    const std::vector<MultistateBackbone>& states,
    const std::vector<std::vector<int32_t>>& tied_groups,
    const MpnnSampleOptions& opts,
    const int32_t* group_order_host,
    const float* uniforms_host) {
    int num_states = static_cast<int>(states.size());
    int G = static_cast<int>(tied_groups.size());
    int H = cfg_.hidden_dim;
    int n_dec = cfg_.num_decoder_layers;
    if (B <= 0 || num_states <= 0) {
        throw std::invalid_argument("sample_multistate requires B > 0 and num_states > 0");
    }
    for (int g = 0; g < G; ++g) {
        if (static_cast<int>(tied_groups[g].size()) != num_states) {
            throw std::invalid_argument("Each tied_group must have length == states.size()");
        }
        for (int s = 0; s < num_states; ++s) {
            int pos = tied_groups[g][s];
            if (pos < 0 || pos >= states[s].L) {
                throw std::out_of_range("tied_groups position out of bounds for state " + std::to_string(s));
            }
        }
    }
    for (int s = 0; s < num_states; ++s) {
        if (states[s].L <= 0) throw std::invalid_argument("State length L must be > 0");
        for (int i = 0; i < states[s].L; ++i) {
            if (states[s].S_true[i] < 0 || states[s].S_true[i] >= 21) {
                throw std::out_of_range("S_true value out of [0, 20] in state " + std::to_string(s));
            }
        }
    }
    if (group_order_host && G > 0) {
        std::vector<uint8_t> seen(G);
        for (int b = 0; b < B; ++b) {
            std::fill(seen.begin(), seen.end(), 0);
            for (int g = 0; g < G; ++g) {
                int gid = group_order_host[static_cast<size_t>(b) * G + g];
                if (gid < 0 || gid >= G || seen[gid]) {
                    throw std::invalid_argument("group_order_host must be a valid permutation of [0, G-1]");
                }
                seen[gid] = 1;
            }
        }
    }

    // Filter out any tied group where any state has missing backbone coordinates (mask == 0),
    // treating those positions as fixed (S_true) matching upstream tied_sample chain_mask *= mask!
    std::vector<int> active_orig_gids;
    std::vector<std::vector<int32_t>> active_groups;
    std::vector<uint8_t> is_active_gid(G, 0);
    active_orig_gids.reserve(G);
    active_groups.reserve(G);
    for (int g = 0; g < G; ++g) {
        bool all_valid = true;
        for (int s = 0; s < num_states; ++s) {
            if (states[s].mask[tied_groups[g][s]] <= 0.5f) {
                all_valid = false;
                break;
            }
        }
        if (all_valid) {
            is_active_gid[g] = 1;
            active_orig_gids.push_back(g);
            active_groups.push_back(tied_groups[g]);
        }
    }
    int G_act = static_cast<int>(active_groups.size());
    // Map original group_order -> compacted active group order [B * G_act]
    std::vector<int32_t> orig_to_act(G, -1);
    for (int ag = 0; ag < G_act; ++ag) orig_to_act[active_orig_gids[ag]] = ag;
    std::vector<int32_t> act_order(static_cast<size_t>(B) * std::max(G_act, 1), 0);
    std::vector<float> act_uniforms;
    if (uniforms_host && G_act > 0) act_uniforms.resize(static_cast<size_t>(B) * G_act);
    for (int b = 0; b < B; ++b) {
        int dst_i = 0;
        for (int g = 0; g < G; ++g) {
            int gid = group_order_host ? group_order_host[static_cast<size_t>(b) * G + g] : g;
            if (!is_active_gid[gid]) continue;
            act_order[static_cast<size_t>(b) * G_act + dst_i] = orig_to_act[gid];
            if (uniforms_host) act_uniforms[static_cast<size_t>(b) * G_act + dst_i] = uniforms_host[static_cast<size_t>(b) * G + g];
            ++dst_i;
        }
    }

    struct OwnedState {
        int L = 0, K = 0, n_fixed = 0;
        float weight = 1.0f;
        float* d_hV_enc = nullptr;
        float* d_hE_enc = nullptr;
        int32_t* d_E_idx = nullptr;
        float* d_mask = nullptr;
        int32_t* d_S_true = nullptr;
        uint8_t* d_is_fixed = nullptr;
        int32_t* d_S_out = nullptr;
        int32_t* d_order = nullptr;
        int32_t* d_rank = nullptr;
        float* d_hS = nullptr;
        std::vector<float*> d_hV_stack;
        std::vector<int32_t> h_order; // [B * L]
        ~OwnedState() {
            if (d_hV_enc) cudaFree(d_hV_enc);
            if (d_hE_enc) cudaFree(d_hE_enc);
            if (d_E_idx) cudaFree(d_E_idx);
            if (d_mask) cudaFree(d_mask);
            if (d_S_true) cudaFree(d_S_true);
            if (d_is_fixed) cudaFree(d_is_fixed);
            if (d_S_out) cudaFree(d_S_out);
            if (d_order) cudaFree(d_order);
            if (d_rank) cudaFree(d_rank);
            if (d_hS) cudaFree(d_hS);
            for (float* p : d_hV_stack) if (p) cudaFree(p);
        }
    };

    std::vector<OwnedState> owned(num_states);
    int max_K = 0;
    for (int s = 0; s < num_states; ++s) {
        const auto& st = states[s];
        if (st.L <= 0) throw std::invalid_argument("State length L must be > 0");
        encode_backbone(st.L, st.X, st.mask, st.residue_idx, st.chain_labels);

        auto& os = owned[s];
        os.L = st.L;
        os.K = enc_state_.K;
        os.weight = st.weight;
        max_K = std::max(max_K, os.K);
        size_t L = static_cast<size_t>(os.L);
        size_t BL = static_cast<size_t>(B) * L;

        CUDA_CHECK(cudaMalloc(&os.d_hV_enc, L * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&os.d_hE_enc, L * os.K * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&os.d_E_idx, L * os.K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&os.d_mask, L * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(os.d_hV_enc, d_enc_h_V_, L * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(os.d_hE_enc, d_enc_h_E_, L * os.K * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(os.d_E_idx, d_enc_E_idx_, L * os.K * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(os.d_mask, d_enc_mask_, L * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

        std::vector<uint8_t> h_is_fixed(os.L, 1);
        for (int ag = 0; ag < G_act; ++ag) {
            int pos = active_groups[ag][s];
            if (h_is_fixed[pos] == 0) {
                throw std::invalid_argument("Duplicate residue in tied_groups for state " + std::to_string(s));
            }
            h_is_fixed[pos] = 0;
        }
        std::vector<int32_t> fixed_positions;
        fixed_positions.reserve(os.L);
        for (int i = 0; i < os.L; ++i) {
            if (h_is_fixed[i]) fixed_positions.push_back(i);
        }
        os.n_fixed = static_cast<int>(fixed_positions.size());

        // Build per-batch decoding order: [fixed_positions..., active_groups[act_order[b, 0..G_act-1]][s]]
        os.h_order.resize(BL);
        for (int b = 0; b < B; ++b) {
            int32_t* dst = os.h_order.data() + static_cast<size_t>(b) * os.L;
            for (int i = 0; i < os.n_fixed; ++i) dst[i] = fixed_positions[i];
            for (int ag = 0; ag < G_act; ++ag) {
                int aid = act_order[static_cast<size_t>(b) * G_act + ag];
                dst[os.n_fixed + ag] = active_groups[aid][s];
            }
        }

        CUDA_CHECK(cudaMalloc(&os.d_S_true, L * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&os.d_is_fixed, L * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&os.d_S_out, BL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&os.d_order, BL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&os.d_rank, BL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&os.d_hS, BL * H * sizeof(float)));
        os.d_hV_stack.resize(n_dec + 1, nullptr);
        for (int l = 0; l <= n_dec; ++l) {
            CUDA_CHECK(cudaMalloc(&os.d_hV_stack[l], BL * H * sizeof(float)));
        }

        CUDA_CHECK(cudaMemcpyAsync(os.d_S_true, st.S_true, L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(os.d_is_fixed, h_is_fixed.data(), L * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(os.d_order, os.h_order.data(), BL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(os.d_S_out, 0, BL * sizeof(int32_t), stream_));
        CUDA_CHECK(cudaMemsetAsync(os.d_hS, 0, BL * H * sizeof(float), stream_));

        compute_rank_kernel<<<(BL + 255) / 256, 256, 0, stream_>>>(os.d_order, os.d_rank, B, os.L);
        broadcast_hV_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(os.d_hV_enc, os.d_hV_stack[0], B, os.L, H);
        for (int l = 1; l <= n_dec; ++l) {
            CUDA_CHECK(cudaMemsetAsync(os.d_hV_stack[l], 0, BL * H * sizeof(float), stream_));
        }
        init_fixed_state_kernel<<<(BL * H + 255) / 256, 256, 0, stream_>>>(
            os.d_S_true, os.d_is_fixed, w_.W_s_w, os.d_S_out, os.d_hS, B, os.L, H);
    }

    // Shared step scratch in dec_arena_
    int max_L = 1;
    for (int s = 0; s < num_states; ++s) max_L = std::max(max_L, owned[s].L);
    ensure_dec_capacity(B, max_L, std::max(max_K, 1));
    dec_arena_.reset();

    int max_BK = B * std::max(max_K, 1);
    float* d_hEV_t = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * 4 * H);
    float* d_msg1 = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * H);
    float* d_msg2 = dec_arena_.alloc<float>(static_cast<size_t>(max_BK) * H);
    float* d_hV_t = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_hV_tmp = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_hV_new = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_dh = dec_arena_.alloc<float>(static_cast<size_t>(B) * H);
    float* d_ff = dec_arena_.alloc<float>(static_cast<size_t>(B) * 4 * H);
    float* d_mask_t = dec_arena_.alloc<float>(B);
    float* d_logits_s = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);
    float* d_logits_acc = dec_arena_.alloc<float>(static_cast<size_t>(B) * 21);
    float* d_omit = dec_arena_.alloc<float>(21);
    float* d_bias = dec_arena_.alloc<float>(21);
    int32_t* d_chosen = dec_arena_.alloc<int32_t>(B);
    size_t BG_act = static_cast<size_t>(B) * std::max(G_act, 1);
    int32_t* d_group_tokens = dec_arena_.alloc<int32_t>(BG_act);
    float* d_group_probs = dec_arena_.alloc<float>(BG_act * 21);
    float* d_uniforms = (!act_uniforms.empty()) ? dec_arena_.alloc<float>(BG_act) : nullptr;

    CUDA_CHECK(cudaMemcpyAsync(d_omit, opts.omit_AAs, 21 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_bias, opts.bias_AAs, 21 * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (d_uniforms) {
        CUDA_CHECK(cudaMemcpyAsync(d_uniforms, act_uniforms.data(), static_cast<size_t>(B) * G_act * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    float inv_scale = 1.0f / cfg_.scale;
    float inv_temp = 1.0f / std::max(opts.temperature, 1e-8f);
    bool use_greedy = opts.greedy || (uniforms_host == nullptr);

    for (int ag = 0; ag < G_act; ++ag) {
        CUDA_CHECK(cudaMemsetAsync(d_logits_acc, 0, static_cast<size_t>(B) * 21 * sizeof(float), stream_));
        for (int s = 0; s < num_states; ++s) {
            auto& os = owned[s];
            int t_ = os.n_fixed + ag;
            int BK = B * os.K;
            for (int l = 0; l < n_dec; ++l) {
                const auto& d = w_.dec[l];
                gather_dec_step_hEV_kernel<<<(BK * H + 255) / 256, 256, 0, stream_>>>(
                    os.d_hV_stack[l], os.d_hV_enc, os.d_hE_enc, os.d_hS, os.d_E_idx, os.d_mask,
                    os.d_order, os.d_rank, d_hEV_t, d_hV_t, d_mask_t, t_, B, os.L, os.K, H);

                run_linear_f32(cublas_, stream_, d_hEV_t, d.W1_w, d.W1_b, d_msg1, BK, H, 4 * H, true);
                run_linear_f32(cublas_, stream_, d_msg1, d.W2_w, d.W2_b, d_msg2, BK, H, H, true);
                run_linear_f32(cublas_, stream_, d_msg2, d.W3_w, d.W3_b, d_msg1, BK, H, H, false);

                sum_messages_kernel<<<(B * H + 255) / 256, 256, 0, stream_>>>(
                    d_msg1, nullptr, d_dh, B, os.K, H, inv_scale);
                launch_residual_layernorm_f32(d_hV_t, d_dh, d.norm1_w, d.norm1_b, nullptr, d_hV_tmp, B, H, kLnEps, stream_);

                run_ffn_residual_ln_f32(cublas_, stream_, d_hV_tmp,
                                        d.dense_in_w, d.dense_in_b, d.dense_out_w, d.dense_out_b,
                                        d.norm2_w, d.norm2_b, d_mask_t,
                                        d_ff, d_dh, d_hV_new, B, H);

                scatter_hV_step_kernel<<<(B * H + 255) / 256, 256, 0, stream_>>>(
                    d_hV_new, os.d_order, os.d_hV_stack[l + 1], t_, B, os.L, H);
            }

            run_linear_f32(cublas_, stream_, d_hV_new, w_.W_out_w, w_.W_out_b, d_logits_s, B, 21, H, false);
            float state_scale = (os.weight * inv_temp) / static_cast<float>(num_states);
            accum_weighted_logits_kernel<<<(B * 21 + 255) / 256, 256, 0, stream_>>>(
                d_logits_s, d_logits_acc, state_scale, B);
        }

        multistate_choose_token_kernel<<<(B + 255) / 256, 256, 0, stream_>>>(
            d_logits_acc, d_omit, d_bias, d_uniforms,
            d_chosen, d_group_tokens, d_group_probs,
            inv_temp, use_greedy, ag, B, G_act);

        for (int s = 0; s < num_states; ++s) {
            auto& os = owned[s];
            int t_ = os.n_fixed + ag;
            scatter_chosen_token_kernel<<<(B * H + 255) / 256, 256, 0, stream_>>>(
                d_chosen, os.d_order, w_.W_s_w, os.d_S_out, os.d_hS, t_, B, os.L, H);
        }
    }

    MultistateResult res;
    res.B = B;
    res.G = G;
    res.num_states = num_states;
    res.group_tokens.assign(static_cast<size_t>(B) * G, 0);
    res.group_probs.assign(static_cast<size_t>(B) * G * 21, 0.0f);
    res.state_S.resize(num_states);
    res.state_scores.assign(num_states, std::vector<float>(B, 0.0f));
    res.combined_scores.assign(B, 0.0f);

    std::vector<int32_t> h_act_tokens(static_cast<size_t>(B) * G_act);
    std::vector<float> h_act_probs(static_cast<size_t>(B) * G_act * 21);
    if (G_act > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_act_tokens.data(), d_group_tokens, h_act_tokens.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_act_probs.data(), d_group_probs, h_act_probs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    for (int s = 0; s < num_states; ++s) {
        size_t BL = static_cast<size_t>(B) * owned[s].L;
        res.state_S[s].resize(BL);
        CUDA_CHECK(cudaMemcpyAsync(res.state_S[s].data(), owned[s].d_S_out, BL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Unpack active-group outputs back to original G order (fixed/masked groups retain S_true)
    for (int b = 0; b < B; ++b) {
        int act_step = 0;
        for (int g = 0; g < G; ++g) {
            int gid = group_order_host ? group_order_host[static_cast<size_t>(b) * G + g] : g;
            if (!is_active_gid[gid]) {
                res.group_tokens[static_cast<size_t>(b) * G + g] = states[0].S_true[tied_groups[gid][0]];
            } else {
                res.group_tokens[static_cast<size_t>(b) * G + g] = h_act_tokens[static_cast<size_t>(b) * G_act + act_step];
                const float* psrc = h_act_probs.data() + (static_cast<size_t>(b) * G_act + act_step) * 21;
                float* pdst = res.group_probs.data() + (static_cast<size_t>(b) * G + g) * 21;
                for (int v = 0; v < 21; ++v) pdst[v] = psrc[v];
                ++act_step;
            }
        }
    }

    // Score each sampled sequence on every state using parallel forward_log_probs (exact Kuhlman-Lab NLL)
    float sum_w = 0.0f;
    for (int s = 0; s < num_states; ++s) sum_w += owned[s].weight;
    if (sum_w <= 0.0f) sum_w = static_cast<float>(num_states);

    for (int s = 0; s < num_states; ++s) {
        const auto& st = states[s];
        auto& os = owned[s];
        // Re-populate engine's active encoded buffers from owned[s] (zero re-encode!)
        ensure_enc_capacity(os.L, os.K);
        size_t L = static_cast<size_t>(os.L);
        CUDA_CHECK(cudaMemcpyAsync(d_enc_h_V_, os.d_hV_enc, L * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_enc_h_E_, os.d_hE_enc, L * os.K * H * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_enc_E_idx_, os.d_E_idx, L * os.K * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_enc_mask_, os.d_mask, L * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        enc_state_.L = os.L;
        enc_state_.K = os.K;
        enc_state_.d_h_V = d_enc_h_V_;
        enc_state_.d_h_E = d_enc_h_E_;
        enc_state_.d_E_idx = d_enc_E_idx_;
        enc_state_.d_mask = d_enc_mask_;

        std::vector<float> lp(static_cast<size_t>(B) * os.L * 21);
        forward_log_probs(B, res.state_S[s].data(), os.h_order.data(), lp.data());

        for (int b = 0; b < B; ++b) {
            double nll_sum = 0.0;
            int cnt = 0;
            for (int g = 0; g < G; ++g) {
                int pos = tied_groups[g][s];
                if (st.mask[pos] > 0.5f) {
                    int aa = res.state_S[s][static_cast<size_t>(b) * os.L + pos];
                    nll_sum -= static_cast<double>(lp[(static_cast<size_t>(b) * os.L + pos) * 21 + aa]);
                    ++cnt;
                }
            }
            float sc = cnt > 0 ? static_cast<float>(nll_sum / cnt) : 0.0f;
            res.state_scores[s][b] = sc;
            res.combined_scores[b] += (os.weight / sum_w) * sc;
        }
    }
    return res;
}

} // namespace mpnn
} // namespace cudesign
