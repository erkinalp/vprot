#include <metal_stdlib>
using namespace metal;

struct MpnnCbParams {
    int32_t L;
};

kernel void mpnn_compute_cb_kernel(
    device const float* X [[buffer(0)]],
    device float* Cb [[buffer(1)]],
    constant MpnnCbParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (int32_t(i) >= p.L) return;
    device const float* xi = X + i * 12;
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

struct MpnnKnnParams {
    int32_t L;
    int32_t K;
};

kernel void mpnn_knn_ca_kernel(
    device const float* X [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* D_work [[buffer(2)]],
    device float* D_neighbors [[buffer(3)]],
    device int32_t* E_idx [[buffer(4)]],
    device float* mask_attend [[buffer(5)]],
    constant MpnnKnnParams& p [[buffer(6)]],
    uint i_u [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int32_t i = int32_t(i_u);
    if (i >= p.L) return;

    float mi = mask[i];
    float cax = X[i * 12 + 3];
    float cay = X[i * 12 + 4];
    float caz = X[i * 12 + 5];

    device float* row = D_work + size_t(i) * size_t(p.L);

    threadgroup float s_val[256];
    threadgroup int32_t s_idx[256];

    float local_max = -FLT_MAX;
    for (int32_t j = int32_t(tid); j < p.L; j += int32_t(tg_size)) {
        float m2 = mi * mask[j];
        float dx = cax - X[j * 12 + 3];
        float dy = cay - X[j * 12 + 4];
        float dz = caz - X[j * 12 + 5];
        float d = m2 * sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
        row[j] = d;
        if (d > local_max) local_max = d;
    }
    s_val[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float d_max = s_val[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t j = int32_t(tid); j < p.L; j += int32_t(tg_size)) {
        float m2 = mi * mask[j];
        row[j] = row[j] + (1.0f - m2) * d_max;
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (int32_t k = 0; k < p.K; ++k) {
        float best_v = FLT_MAX;
        int32_t best_j = p.L;
        for (int32_t j = int32_t(tid); j < p.L; j += int32_t(tg_size)) {
            float v = row[j];
            if (v < best_v || (v == best_v && j < best_j)) {
                best_v = v;
                best_j = j;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int32_t oj = s_idx[tid + s];
                if (ov < s_val[tid] || (ov == s_val[tid] && oj < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oj;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int32_t chosen = s_idx[0];
            D_neighbors[i * p.K + k] = s_val[0];
            E_idx[i * p.K + k] = chosen;
            mask_attend[i * p.K + k] = mi * mask[chosen];
            row[chosen] = FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

inline float mpnn_atom_dist(device const float* a, device const float* b) {
    float dx = a[0] - b[0];
    float dy = a[1] - b[1];
    float dz = a[2] - b[2];
    return sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
}

inline void mpnn_write_rbf16(float d, device float* out) {
    constexpr float inv_sigma = 16.0f / 20.0f;
    constexpr float step = 20.0f / 15.0f;
    for (int m = 0; m < 16; ++m) {
        float mu = 2.0f + step * float(m);
        float z = (d - mu) * inv_sigma;
        out[m] = exp(-z * z);
    }
}

kernel void mpnn_build_edge_features_kernel(
    device const float* X [[buffer(0)]],
    device const float* Cb [[buffer(1)]],
    device const float* D_neighbors [[buffer(2)]],
    device const int32_t* E_idx [[buffer(3)]],
    device const int32_t* res_idx [[buffer(4)]],
    device const int32_t* chain_lbl [[buffer(5)]],
    device const float* pos_w [[buffer(6)]],
    device const float* pos_b [[buffer(7)]],
    device float* E_raw [[buffer(8)]],
    constant MpnnKnnParams& p [[buffer(9)]],
    uint edge_u [[thread_position_in_grid]]) {
    int32_t edge = int32_t(edge_u);
    if (edge >= p.L * p.K) return;
    int32_t i = edge / p.K;
    int32_t j = E_idx[edge];

    device float* out = E_raw + size_t(edge) * 416;

    int32_t offset = res_idx[i] - res_idx[j];
    int32_t same_chain = (chain_lbl[i] == chain_lbl[j]) ? 1 : 0;
    int32_t d_bin = same_chain ? min(max(offset + 32, 0), 64) : 65;
    for (int c = 0; c < 16; ++c) {
        out[c] = pos_w[c * 66 + d_bin] + pos_b[c];
    }

    device const float* Ni = X + i * 12 + 0;
    device const float* Cai = X + i * 12 + 3;
    device const float* Ci = X + i * 12 + 6;
    device const float* Oi = X + i * 12 + 9;
    device const float* Cbi = Cb + i * 3;

    device const float* Nj = X + j * 12 + 0;
    device const float* Caj = X + j * 12 + 3;
    device const float* Cj = X + j * 12 + 6;
    device const float* Oj = X + j * 12 + 9;
    device const float* Cbj = Cb + j * 3;

    device float* rbf_out = out + 16;
    mpnn_write_rbf16(D_neighbors[edge], rbf_out + 0 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ni, Nj), rbf_out + 1 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ci, Cj), rbf_out + 2 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Oi, Oj), rbf_out + 3 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cbi, Cbj), rbf_out + 4 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cai, Nj), rbf_out + 5 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cai, Cj), rbf_out + 6 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cai, Oj), rbf_out + 7 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cai, Cbj), rbf_out + 8 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ni, Cj), rbf_out + 9 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ni, Oj), rbf_out + 10 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ni, Cbj), rbf_out + 11 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cbi, Cj), rbf_out + 12 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cbi, Oj), rbf_out + 13 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Oi, Cj), rbf_out + 14 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ni, Caj), rbf_out + 15 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ci, Caj), rbf_out + 16 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Oi, Caj), rbf_out + 17 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cbi, Caj), rbf_out + 18 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ci, Nj), rbf_out + 19 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Oi, Nj), rbf_out + 20 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Cbi, Nj), rbf_out + 21 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ci, Cbj), rbf_out + 22 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Oi, Cbj), rbf_out + 23 * 16);
    mpnn_write_rbf16(mpnn_atom_dist(Ci, Oj), rbf_out + 24 * 16);
}

struct MpnnShapeParams {
    int32_t B;
    int32_t L;
    int32_t K;
    int32_t H;
    int32_t t_;
    int32_t has_mask;
    float inv_scale;
    float inv_temp;
};

kernel void mpnn_gather_enc_hEV_kernel(
    device const float* h_V [[buffer(0)]],
    device const float* h_E [[buffer(1)]],
    device const int32_t* E_idx [[buffer(2)]],
    device float* h_EV [[buffer(3)]],
    constant MpnnShapeParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = uint(p.L) * uint(p.K) * uint(p.H);
    if (idx >= total) return;
    int32_t c = int32_t(idx % uint(p.H));
    int32_t edge = int32_t(idx / uint(p.H));
    int32_t i = edge / p.K;
    int32_t j = E_idx[edge];
    device float* dst = h_EV + size_t(edge) * size_t(3 * p.H);
    dst[c] = h_V[i * p.H + c];
    dst[p.H + c] = h_E[edge * p.H + c];
    dst[2 * p.H + c] = h_V[j * p.H + c];
}

kernel void mpnn_sum_messages_kernel(
    device const float* msg [[buffer(0)]],
    device const float* mask_attend [[buffer(1)]],
    device float* dh [[buffer(2)]],
    constant MpnnShapeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    int32_t rows = p.L;
    if (idx >= uint(rows) * uint(p.H)) return;
    int32_t row = int32_t(idx / uint(p.H));
    int32_t c = int32_t(idx % uint(p.H));
    float acc = 0.0f;
    int32_t base = row * p.K;
    for (int32_t k = 0; k < p.K; ++k) {
        float w = p.has_mask ? mask_attend[base + k] : 1.0f;
        acc += w * msg[size_t(base + k) * size_t(p.H) + c];
    }
    dh[idx] = acc * p.inv_scale;
}

kernel void mpnn_compute_rank_kernel(
    device const int32_t* decoding_order [[buffer(0)]],
    device int32_t* rank [[buffer(1)]],
    constant MpnnShapeParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(p.B) * uint(p.L)) return;
    int32_t b = int32_t(idx / uint(p.L));
    int32_t t = int32_t(idx % uint(p.L));
    int32_t pos = decoding_order[idx];
    rank[b * p.L + pos] = t;
}

kernel void mpnn_embed_seq_kernel(
    device const int32_t* S [[buffer(0)]],
    device const float* W_s [[buffer(1)]],
    device float* h_S [[buffer(2)]],
    constant MpnnShapeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    size_t total = size_t(p.B) * size_t(p.L) * size_t(p.H);
    if (size_t(idx) >= total) return;
    int32_t c = int32_t(size_t(idx) % size_t(p.H));
    size_t bi = size_t(idx) / size_t(p.H);
    int32_t aa = S[bi];
    if (aa < 0 || aa >= 21) aa = 20;
    h_S[idx] = W_s[size_t(aa) * size_t(p.H) + c];
}

kernel void mpnn_broadcast_hV_kernel(
    device const float* h_V_enc [[buffer(0)]],
    device float* h_V_batched [[buffer(1)]],
    constant MpnnShapeParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    size_t total = size_t(p.B) * size_t(p.L) * size_t(p.H);
    if (size_t(idx) >= total) return;
    size_t rem = size_t(idx) % (size_t(p.L) * size_t(p.H));
    h_V_batched[idx] = h_V_enc[rem];
}

kernel void mpnn_broadcast_mask_kernel(
    device const float* mask [[buffer(0)]],
    device float* mask_batched [[buffer(1)]],
    constant MpnnShapeParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    if (size_t(idx) >= size_t(p.B) * size_t(p.L)) return;
    mask_batched[idx] = mask[size_t(idx) % size_t(p.L)];
}

kernel void mpnn_gather_dec_parallel_hEV_kernel(
    device const float* h_V [[buffer(0)]],
    device const float* h_V_enc [[buffer(1)]],
    device const float* h_E [[buffer(2)]],
    device const float* h_S [[buffer(3)]],
    device const int32_t* E_idx [[buffer(4)]],
    device const float* mask [[buffer(5)]],
    device const int32_t* rank [[buffer(6)]],
    device float* h_EV [[buffer(7)]],
    constant MpnnShapeParams& p [[buffer(8)]],
    uint idx [[thread_position_in_grid]]) {
    size_t total = size_t(p.B) * size_t(p.L) * size_t(p.K) * size_t(p.H);
    if (size_t(idx) >= total) return;
    int32_t c = int32_t(size_t(idx) % size_t(p.H));
    size_t blk = size_t(idx) / size_t(p.H);
    int32_t k = int32_t(blk % size_t(p.K));
    size_t bi = blk / size_t(p.K);
    int32_t i = int32_t(bi % size_t(p.L));
    size_t b = bi / size_t(p.L);

    size_t edge = size_t(i) * size_t(p.K) + size_t(k);
    int32_t j = E_idx[edge];
    float mi = mask[i];
    float mbw = (rank[b * size_t(p.L) + size_t(j)] < rank[b * size_t(p.L) + size_t(i)]) ? mi : 0.0f;
    float mfw = mi - mbw;

    device float* dst = h_EV + blk * size_t(4 * p.H);
    dst[c] = h_V[(b * size_t(p.L) + size_t(i)) * size_t(p.H) + c];
    dst[p.H + c] = mi * h_E[edge * size_t(p.H) + c];
    dst[2 * p.H + c] = mbw * h_S[(b * size_t(p.L) + size_t(j)) * size_t(p.H) + c];
    dst[3 * p.H + c] = mbw * h_V[(b * size_t(p.L) + size_t(j)) * size_t(p.H) + c] +
                       mfw * h_V_enc[size_t(j) * size_t(p.H) + c];
}

kernel void mpnn_log_softmax_21_kernel(
    device const float* logits [[buffer(0)]],
    device float* log_probs [[buffer(1)]],
    constant MpnnShapeParams& p [[buffer(2)]],
    uint r [[thread_position_in_grid]]) {
    int32_t rows = p.L;
    if (int32_t(r) >= rows) return;
    device const float* lr = logits + size_t(r) * 21;
    device float* out = log_probs + size_t(r) * 21;
    float m = lr[0];
    for (int v = 1; v < 21; ++v) m = max(m, lr[v]);
    float s = 0.0f;
    for (int v = 0; v < 21; ++v) s += exp(lr[v] - m);
    float lse = m + log(s);
    for (int v = 0; v < 21; ++v) out[v] = lr[v] - lse;
}

kernel void mpnn_gather_dec_step_hEV_kernel(
    device const float* h_V_layer [[buffer(0)]],
    device const float* h_V_enc [[buffer(1)]],
    device const float* h_E [[buffer(2)]],
    device const float* h_S [[buffer(3)]],
    device const int32_t* E_idx [[buffer(4)]],
    device const float* mask [[buffer(5)]],
    device const int32_t* decoding_order [[buffer(6)]],
    device const int32_t* rank [[buffer(7)]],
    device float* h_EV_t [[buffer(8)]],
    device float* h_V_t_out [[buffer(9)]],
    device float* mask_t_out [[buffer(10)]],
    constant MpnnShapeParams& p [[buffer(11)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = uint(p.B) * uint(p.K) * uint(p.H);
    if (idx >= total) return;
    int32_t c = int32_t(idx % uint(p.H));
    int32_t bk = int32_t(idx / uint(p.H));
    int32_t k = bk % p.K;
    int32_t b = bk / p.K;

    int32_t pos = decoding_order[b * p.L + p.t_];
    int32_t edge = pos * p.K + k;
    int32_t j = E_idx[edge];
    float mi = mask[pos];
    float mbw = (rank[b * p.L + j] < p.t_) ? mi : 0.0f;
    float mfw = mi - mbw;

    float hv_pos = h_V_layer[(size_t(b) * size_t(p.L) + size_t(pos)) * size_t(p.H) + c];
    if (k == 0) {
        h_V_t_out[b * p.H + c] = hv_pos;
        if (c == 0) mask_t_out[b] = mi;
    }

    device float* dst = h_EV_t + size_t(bk) * size_t(4 * p.H);
    dst[c] = hv_pos;
    dst[p.H + c] = mi * h_E[size_t(edge) * size_t(p.H) + c];
    dst[2 * p.H + c] = mbw * h_S[(size_t(b) * size_t(p.L) + size_t(j)) * size_t(p.H) + c];
    dst[3 * p.H + c] = mbw * h_V_layer[(size_t(b) * size_t(p.L) + size_t(j)) * size_t(p.H) + c] +
                       mfw * h_V_enc[size_t(j) * size_t(p.H) + c];
}

kernel void mpnn_scatter_hV_step_kernel(
    device const float* h_V_new [[buffer(0)]],
    device const int32_t* decoding_order [[buffer(1)]],
    device float* h_V_next [[buffer(2)]],
    constant MpnnShapeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(p.B) * uint(p.H)) return;
    int32_t b = int32_t(idx / uint(p.H));
    int32_t c = int32_t(idx % uint(p.H));
    int32_t pos = decoding_order[b * p.L + p.t_];
    h_V_next[(size_t(b) * size_t(p.L) + size_t(pos)) * size_t(p.H) + c] = h_V_new[idx];
}

struct MpnnSampleStepParams {
    float inv_temp;
    int32_t greedy;
    int32_t has_uniforms;
    int32_t has_all_logits;
    int32_t t_;
    int32_t B;
    int32_t L;
    int32_t H;
};

kernel void mpnn_sample_step_kernel(
    device const float* logits_t [[buffer(0)]],
    device const int32_t* S_true [[buffer(1)]],
    device const float* chain_mask_eff [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const int32_t* decoding_order [[buffer(4)]],
    device const float* omit_AAs [[buffer(5)]],
    device const float* bias_AAs [[buffer(6)]],
    device const float* uniforms [[buffer(7)]],
    device const float* W_s [[buffer(8)]],
    device int32_t* S_out [[buffer(9)]],
    device float* h_S [[buffer(10)]],
    device float* all_probs [[buffer(11)]],
    device float* all_logits [[buffer(12)]],
    constant MpnnSampleStepParams& p [[buffer(13)]],
    uint b_u [[thread_position_in_grid]]) {
    int32_t b = int32_t(b_u);
    if (b >= p.B) return;

    int32_t pos = decoding_order[b * p.L + p.t_];
    float cm = chain_mask_eff[b * p.L + pos];
    float m = mask[pos];
    device const float* lg = logits_t + b * 21;

    if (p.has_all_logits) {
        device float* lg_dst = all_logits + (size_t(b) * size_t(p.L) + size_t(pos)) * 21;
        for (int v = 0; v < 21; ++v) lg_dst[v] = lg[v];
    }

    int32_t chosen = S_true[b * p.L + pos];
    if (m != 0.0f) {
        float scaled[21];
        float max_v = -FLT_MAX;
        int32_t argmax_v = 0;
        for (int v = 0; v < 21; ++v) {
            float val = lg[v] * p.inv_temp - omit_AAs[v] * 1e8f + bias_AAs[v] * p.inv_temp;
            scaled[v] = val;
            if (val > max_v) {
                max_v = val;
                argmax_v = v;
            }
        }
        float probs[21];
        float sum_p = 0.0f;
        for (int v = 0; v < 21; ++v) {
            probs[v] = exp(scaled[v] - max_v);
            sum_p += probs[v];
        }
        float inv_s = 1.0f / sum_p;
        for (int v = 0; v < 21; ++v) probs[v] *= inv_s;

        int32_t sampled = argmax_v;
        if (!p.greedy && p.has_uniforms) {
            float u = uniforms[b * p.L + p.t_];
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

        device float* p_dst = all_probs + (size_t(b) * size_t(p.L) + size_t(pos)) * 21;
        for (int v = 0; v < 21; ++v) p_dst[v] = cm * probs[v];

        if (cm > 0.5f) chosen = sampled;
    }

    S_out[b * p.L + pos] = chosen;
    device float* hs_dst = h_S + (size_t(b) * size_t(p.L) + size_t(pos)) * size_t(p.H);
    device const float* ws_row = W_s + size_t(chosen) * size_t(p.H);
    for (int32_t c = 0; c < p.H; ++c) {
        hs_dst[c] = ws_row[c];
    }
}

kernel void mpnn_init_fixed_state_kernel(
    device const int32_t* S_true_1d [[buffer(0)]],
    device const uint8_t* is_fixed [[buffer(1)]],
    device const float* W_s [[buffer(2)]],
    device int32_t* S_out [[buffer(3)]],
    device float* h_S [[buffer(4)]],
    constant MpnnShapeParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
    size_t total = size_t(p.B) * size_t(p.L) * size_t(p.H);
    if (size_t(idx) >= total) return;
    int32_t c = int32_t(size_t(idx) % size_t(p.H));
    size_t bl = size_t(idx) / size_t(p.H);
    int32_t pos = int32_t(bl % size_t(p.L));
    if (!is_fixed[pos]) return;
    int32_t aa = S_true_1d[pos];
    if (aa < 0 || aa >= 21) aa = 20;
    if (c == 0) S_out[bl] = aa;
    h_S[idx] = W_s[size_t(aa) * size_t(p.H) + c];
}

struct MpnnAccumParams {
    float scale;
    int32_t B;
};

kernel void mpnn_accum_weighted_logits_kernel(
    device const float* logits_s [[buffer(0)]],
    device float* logits_accum [[buffer(1)]],
    constant MpnnAccumParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    if (int32_t(idx) >= p.B * 21) return;
    logits_accum[idx] += p.scale * logits_s[idx];
}

struct MpnnMultistateChooseParams {
    float inv_temp;
    int32_t greedy;
    int32_t has_uniforms;
    int32_t g;
    int32_t B;
    int32_t G;
};

kernel void mpnn_multistate_choose_token_kernel(
    device const float* logits_accum [[buffer(0)]],
    device const float* omit_AAs [[buffer(1)]],
    device const float* bias_AAs [[buffer(2)]],
    device const float* uniforms [[buffer(3)]],
    device int32_t* out_chosen [[buffer(4)]],
    device int32_t* out_group_tokens [[buffer(5)]],
    device float* out_group_probs [[buffer(6)]],
    constant MpnnMultistateChooseParams& p [[buffer(7)]],
    uint b_u [[thread_position_in_grid]]) {
    int32_t b = int32_t(b_u);
    if (b >= p.B) return;
    device const float* lg = logits_accum + b * 21;
    float scaled[21];
    float max_v = -FLT_MAX;
    int32_t argmax_v = 0;
    for (int v = 0; v < 21; ++v) {
        float val = lg[v] - omit_AAs[v] * 1e8f + bias_AAs[v] * p.inv_temp;
        scaled[v] = val;
        if (val > max_v) {
            max_v = val;
            argmax_v = v;
        }
    }
    float probs[21];
    float sum_p = 0.0f;
    for (int v = 0; v < 21; ++v) {
        probs[v] = exp(scaled[v] - max_v);
        sum_p += probs[v];
    }
    float inv_s = 1.0f / sum_p;
    for (int v = 0; v < 21; ++v) probs[v] *= inv_s;

    int32_t chosen = argmax_v;
    if (!p.greedy && p.has_uniforms) {
        float u = uniforms[b * p.G + p.g];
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
    out_group_tokens[b * p.G + p.g] = chosen;
    device float* p_dst = out_group_probs + (size_t(b) * size_t(p.G) + size_t(p.g)) * 21;
    for (int v = 0; v < 21; ++v) p_dst[v] = probs[v];
}

kernel void mpnn_scatter_chosen_token_kernel(
    device const int32_t* chosen [[buffer(0)]],
    device const int32_t* decoding_order [[buffer(1)]],
    device const float* W_s [[buffer(2)]],
    device int32_t* S_out [[buffer(3)]],
    device float* h_S [[buffer(4)]],
    constant MpnnShapeParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(p.B) * uint(p.H)) return;
    int32_t b = int32_t(idx / uint(p.H));
    int32_t c = int32_t(idx % uint(p.H));
    int32_t pos = decoding_order[b * p.L + p.t_];
    int32_t aa = chosen[b];
    if (c == 0) S_out[b * p.L + pos] = aa;
    h_S[(size_t(b) * size_t(p.L) + size_t(pos)) * size_t(p.H) + c] = W_s[size_t(aa) * size_t(p.H) + c];
}
