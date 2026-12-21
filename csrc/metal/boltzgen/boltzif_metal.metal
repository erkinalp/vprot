#include <metal_stdlib>
using namespace metal;

struct SeqTableParams {
    int32_t num_tokens;
    int32_t D;
};

kernel void boltzif_build_seq_table_kernel(
    device const float* W [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* table [[buffer(2)]],
    constant SeqTableParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    int32_t total = (p.num_tokens + 1) * p.D;
    if (int32_t(idx) >= total) return;
    int32_t d = int32_t(idx) % p.D;
    int32_t t = int32_t(idx) / p.D;
    if (t < p.num_tokens) {
        table[idx] = W[d * p.num_tokens + t] + b[d];
    } else {
        table[idx] = b[d];
    }
}

struct GatherValidParams {
    int32_t Nv;
    int32_t D;
};

kernel void boltzif_gather_valid_rows_kernel(
    device const float* src [[buffer(0)]],
    device const int32_t* valid_to_orig [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GatherValidParams& p [[buffer(3)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.Nv) * size_t(p.D);
    if (idx >= total) return;
    int32_t d = int32_t(idx % size_t(p.D));
    int32_t v = int32_t(idx / size_t(p.D));
    dst[idx] = src[size_t(valid_to_orig[v]) * size_t(p.D) + d];
}

struct GraphShapeParams {
    int32_t G;   // Nv or B
    int32_t Nv;
    int32_t K;
    int32_t H;
    int32_t D;
};

kernel void boltzif_cat_edge_ffn_in_kernel(
    device const float* s [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const int32_t* src_knn [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GraphShapeParams& p [[buffer(4)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.Nv) * size_t(p.K) * size_t(3 * p.D);
    if (idx >= total) return;
    int32_t c = int32_t(idx % size_t(3 * p.D));
    size_t e = idx / size_t(3 * p.D);
    int32_t dst = int32_t(e / size_t(p.K));
    int32_t src = src_knn[e];
    if (c < p.D) out[idx] = s[size_t(src) * size_t(p.D) + c];
    else if (c < 2 * p.D) out[idx] = s[size_t(dst) * size_t(p.D) + (c - p.D)];
    else out[idx] = z[e * size_t(p.D) + (c - 2 * p.D)];
}

kernel void boltzif_cat_enc_attn_in_kernel(
    device const float* s [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const int32_t* src_knn [[buffer(2)]],
    device float* aw_in [[buffer(3)]],
    device float* av_in [[buffer(4)]],
    constant GraphShapeParams& p [[buffer(5)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.Nv) * size_t(p.K) * size_t(p.D);
    if (idx >= total) return;
    int32_t d = int32_t(idx % size_t(p.D));
    size_t e = idx / size_t(p.D);
    int32_t dst = int32_t(e / size_t(p.K));
    int32_t src = src_knn[e];
    float sv = s[size_t(src) * size_t(p.D) + d];
    float dv = s[size_t(dst) * size_t(p.D) + d];
    float zv = z[e * size_t(p.D) + d];
    aw_in[e * size_t(3 * p.D) + d] = dv;
    aw_in[e * size_t(3 * p.D) + p.D + d] = sv;
    aw_in[e * size_t(3 * p.D) + 2 * p.D + d] = zv;
    av_in[e * size_t(2 * p.D) + d] = sv;
    av_in[e * size_t(2 * p.D) + p.D + d] = zv;
}

kernel void boltzif_grouped_edge_softmax_agg_kernel(
    device const float* attn_logits [[buffer(0)]],
    device const float* attn_val [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant GraphShapeParams& p [[buffer(3)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    int32_t g = int32_t(gid_tg.x);
    int32_t h = int32_t(gid_tg.y);
    if (g >= p.G || h >= p.H) return;

    threadgroup float s_w[64];
    if (tid == 0) {
        float mx = -1e30f;
        for (int32_t k = 0; k < p.K; ++k) {
            float v = attn_logits[(size_t(g) * size_t(p.K) + size_t(k)) * size_t(p.H) + h];
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int32_t k = 0; k < p.K; ++k) {
            float e = exp(attn_logits[(size_t(g) * size_t(p.K) + size_t(k)) * size_t(p.H) + h] - mx);
            s_w[k] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int32_t k = 0; k < p.K; ++k) s_w[k] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t d = int32_t(tid); d < p.D; d += int32_t(tg_size)) {
        float acc = 0.0f;
        for (int32_t k = 0; k < p.K; ++k) {
            acc += s_w[k] * attn_val[(size_t(g) * size_t(p.K) + size_t(k)) * size_t(p.D) + d];
        }
        attn_out[(size_t(g) * size_t(p.H) + size_t(h)) * size_t(p.D) + d] = acc;
    }
}

kernel void boltzif_dec_step_prep_kernel(
    device const float* s_enc [[buffer(0)]],
    device const float* z_enc [[buffer(1)]],
    device const int32_t* src_knn [[buffer(2)]],
    device const float* seq_table [[buffer(3)]],
    device const int32_t* dec_tok [[buffer(4)]],
    device const int32_t* cur_pos [[buffer(5)]],
    device float* s_temp [[buffer(6)]],
    device float* neighbors_rep [[buffer(7)]],
    constant GraphShapeParams& p [[buffer(8)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    int32_t b = int32_t(gid_tg.x);
    int32_t k = int32_t(gid_tg.y);
    if (b >= p.G || k >= p.K) return;
    int32_t pos = cur_pos[b];
    if (pos < 0 || pos >= p.Nv) return;

    int32_t e = pos * p.K + k;
    int32_t src = src_knn[e];
    int32_t tok = dec_tok[size_t(b) * size_t(p.Nv) + size_t(src)];
    device float* nb = neighbors_rep + (size_t(b) * size_t(p.K) + size_t(k)) * size_t(2 * p.D);
    for (int32_t d = int32_t(tid); d < p.D; d += int32_t(tg_size)) {
        if (k == 0) s_temp[size_t(b) * size_t(p.D) + d] = s_enc[size_t(pos) * size_t(p.D) + d];
        nb[d] = z_enc[size_t(e) * size_t(p.D) + d];
        nb[p.D + d] = s_enc[size_t(src) * size_t(p.D) + d] + seq_table[size_t(tok) * size_t(p.D) + d];
    }
}

kernel void boltzif_dec_cat_aw_in_kernel(
    device const float* s_temp [[buffer(0)]],
    device const float* neighbors_rep [[buffer(1)]],
    device float* aw_in [[buffer(2)]],
    constant GraphShapeParams& p [[buffer(3)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.G) * size_t(p.K) * size_t(3 * p.D);
    if (idx >= total) return;
    int32_t c = int32_t(idx % size_t(3 * p.D));
    size_t bk = idx / size_t(3 * p.D);
    int32_t b = int32_t(bk / size_t(p.K));
    if (c < p.D) aw_in[idx] = s_temp[size_t(b) * size_t(p.D) + c];
    else aw_in[idx] = neighbors_rep[bk * size_t(2 * p.D) + (c - p.D)];
}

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

kernel void boltzif_dec_sample_step_kernel(
    device const float* step_logits [[buffer(0)]],
    device const float* constraint_mask [[buffer(1)]],
    device const int32_t* cur_pos [[buffer(2)]],
    device const float* step_u [[buffer(3)]],
    device int32_t* dec_tok [[buffer(4)]],
    device float* logits_out [[buffer(5)]],
    constant DecSampleParams& p [[buffer(6)]],
    uint b_u [[thread_position_in_grid]]) {
    int32_t b = int32_t(b_u);
    if (b >= p.B) return;
    int32_t pos = cur_pos[b];
    if (pos < 0 || pos >= p.Nv) return;

    device const float* lg = step_logits + size_t(b) * size_t(p.num_tokens);
    device const float* cm = p.has_cm ? (constraint_mask + size_t(pos) * size_t(p.n_can)) : nullptr;

    float vals[20];
    float mx = -1e30f;
    int32_t best_aa = 0;
    for (int32_t a = 0; a < p.n_can; ++a) {
        float v = lg[p.can_off + a] + (cm ? cm[a] : 0.0f);
        vals[a] = v;
        if (v > mx) {
            mx = v;
            best_aa = a;
        }
    }

    int32_t chosen = best_aa;
    if (!p.greedy) {
        float inv_t = 1.0f / p.temperature;
        float sum = 0.0f;
        for (int32_t a = 0; a < p.n_can; ++a) {
            vals[a] = exp((vals[a] - mx) * inv_t);
            sum += vals[a];
        }
        if (sum > 0.0f && isfinite(sum)) {
            float u = step_u[b] * sum;
            float cdf = 0.0f;
            chosen = best_aa;
            for (int32_t a = 0; a < p.n_can; ++a) {
                cdf += vals[a];
                if (u < cdf) {
                    chosen = a;
                    break;
                }
            }
        }
    }

    dec_tok[size_t(b) * size_t(p.Nv) + size_t(pos)] = chosen + p.can_off;
    if (p.has_logits_out) {
        device float* dst = logits_out + (size_t(b) * size_t(p.Nv) + size_t(pos)) * size_t(p.num_tokens);
        for (int32_t t = 0; t < p.num_tokens; ++t) dst[t] = lg[t];
    }
}
