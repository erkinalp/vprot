#include <metal_stdlib>
using namespace metal;

constant float kBgTwoPi = 6.28318530717958647692f;

struct BgElemParams {
    uint64_t total;
    uint64_t stride;
};

struct BgNMParams {
    int32_t N;
    int32_t C;
};

struct BgTriQkvParams {
    int32_t i0;
    int32_t ci;
    int32_t N;
    int32_t H;
    int32_t hd;
};

struct BgTriSmParams {
    int32_t i0;
    int32_t ci;
    int32_t N;
    int32_t H;
    int32_t has_mask;
};

struct BgPwaSmParams {
    int32_t N;
    int32_t H;
    int32_t has_mask;
};

struct BgPwaSumParams {
    int32_t S;
    int32_t N;
    int32_t H;
    int32_t hd;
};

struct BgOpmParams {
    int32_t S;
    int32_t N;
    int32_t C_h;
};

struct BgContactInParams {
    int32_t N;
    float cmin;
    float cmax;
};

struct BgDistEncParams {
    int32_t N;
    float g_coeff;
};

struct BgConcatParams {
    int32_t rows;
    int32_t Da;
    int32_t Db;
};

struct BgBcastTokAtomParams {
    int32_t B_samp;
    int32_t M;
    int32_t N;
    int32_t D;
};

struct BgDcAtomPairParams {
    int32_t K_win;
    int32_t M;
    int32_t N;
    int32_t atom_z;
};

struct BgStridedColsParams {
    uint64_t rows;
    int32_t sub_cols;
    int32_t total_cols;
    int32_t col_off;
};

struct BgFourierParams {
    int32_t D;
};

struct BgEdmInitParams {
    int32_t B_samp;
    int32_t M;
    float sigma0;
    uint64_t base_seed;
};

struct BgEdmPreParams {
    int32_t M;
    uint32_t step;
    uint64_t base_seed;
    float noise_std;
    float c_in;
    float c_noise;
    int32_t coord_aug;
};

struct BgEdmPostParams {
    int32_t M;
    float c_skip;
    float c_out;
    float coeff;
    int32_t do_kabsch;
};

kernel void bg_add_inplace_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant BgElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        dst[idx] += src[idx];
    }
}

kernel void bg_silu_mul_kernel(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BgElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) {
        float x = a[idx];
        float sx = x / (1.0f + exp(-x));
        a[idx] = sx * b[idx];
    }
}

kernel void bg_trimul_gate_split_kernel(
    device const float* p_in [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device float* A_cnn [[buffer(3)]],
    device float* B_cnn [[buffer(4)]],
    constant BgTriSmParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t C = uint64_t(p.H);
    uint64_t total = NN * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    float m = (p.has_mask != 0) ? mask[ij] : 1.0f;
    uint64_t base = ij * (2 * C);
    float pa = p_in[base + c];
    float ga = g_in[base + c];
    float pb = p_in[base + C + c];
    float gb = g_in[base + C + c];
    A_cnn[c * NN + ij] = pa * (1.0f / (1.0f + exp(-ga))) * m;
    B_cnn[c * NN + ij] = pb * (1.0f / (1.0f + exp(-gb))) * m;
}

kernel void bg_trimul_gate_split_f16_kernel(
    device const float* p_in [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device half* A_cnn [[buffer(3)]],
    device half* B_cnn [[buffer(4)]],
    constant BgTriSmParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t C = uint64_t(p.H);
    uint64_t total = NN * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    float m = (p.has_mask != 0) ? mask[ij] : 1.0f;
    uint64_t base = ij * (2 * C);
    float pa = p_in[base + c];
    float ga = g_in[base + c];
    float pb = p_in[base + C + c];
    float gb = g_in[base + C + c];
    A_cnn[c * NN + ij] = half(pa * (1.0f / (1.0f + exp(-ga))) * m);
    B_cnn[c * NN + ij] = half(pb * (1.0f / (1.0f + exp(-gb))) * m);
}

kernel void bg_transpose_cnn_to_nnc_kernel(
    device const float* src_cnn [[buffer(0)]],
    device float* dst_nnc [[buffer(1)]],
    constant BgNMParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = NN * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    dst_nnc[idx] = src_cnn[c * NN + ij];
}

kernel void bg_transpose_pair_ij_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant BgNMParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    uint64_t j = ij % N;
    uint64_t i = ij / N;
    dst[(j * N + i) * C + c] = src[idx];
}

kernel void bg_tri_qkv_pack_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* Q_ch [[buffer(3)]],
    device float* K_ch [[buffer(4)]],
    device float* V_ch [[buffer(5)]],
    constant BgTriQkvParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.ci) * uint64_t(p.H) * uint64_t(p.N) * uint64_t(p.hd);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int d = int(idx % uint64_t(p.hd));
    uint64_t tmp = idx / uint64_t(p.hd);
    int j = int(tmp % uint64_t(p.N));
    tmp /= uint64_t(p.N);
    int h = int(tmp % uint64_t(p.H));
    int di = int(tmp / uint64_t(p.H));
    int D = p.H * p.hd;
    uint64_t src = (uint64_t(p.i0 + di) * uint64_t(p.N) + uint64_t(j)) * uint64_t(D) + uint64_t(h * p.hd + d);
    Q_ch[idx] = Q[src];
    K_ch[idx] = K[src];
    V_ch[idx] = V[src];
}

kernel void bg_tri_qkv_pack_f16_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device half* Q_ch [[buffer(3)]],
    device half* K_ch [[buffer(4)]],
    device half* V_ch [[buffer(5)]],
    constant BgTriQkvParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.ci) * uint64_t(p.H) * uint64_t(p.N) * uint64_t(p.hd);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int d = int(idx % uint64_t(p.hd));
    uint64_t tmp = idx / uint64_t(p.hd);
    int j = int(tmp % uint64_t(p.N));
    tmp /= uint64_t(p.N);
    int h = int(tmp % uint64_t(p.H));
    int di = int(tmp / uint64_t(p.H));
    int D = p.H * p.hd;
    uint64_t src = (uint64_t(p.i0 + di) * uint64_t(p.N) + uint64_t(j)) * uint64_t(D) + uint64_t(h * p.hd + d);
    Q_ch[idx] = half(Q[src]);
    K_ch[idx] = half(K[src]);
    V_ch[idx] = half(V[src]);
}

kernel void bg_tri_bias_mask_softmax_kernel(
    device float* S_ch [[buffer(0)]],
    device const float* tri_bias [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant BgTriSmParams& p [[buffer(3)]],
    threadgroup float* s_red [[threadgroup(0)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    int j = int(blk) % p.N;
    int bh = int(blk) / p.N;
    int h = bh % p.H;
    int di = bh / p.H;
    if (di >= p.ci) return;
    int i = p.i0 + di;

    device float* s_row = S_ch + uint64_t(blk) * uint64_t(p.N);
    device const float* b_row = tri_bias + uint64_t(j) * uint64_t(p.N) * uint64_t(p.H) + uint64_t(h);
    device const float* m_row = (p.has_mask != 0) ? (mask + uint64_t(i) * uint64_t(p.N)) : nullptr;

    float local_max = -1e30f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        float v = s_row[k] + b_row[uint64_t(k) * uint64_t(p.H)];
        if (p.has_mask != 0) v += (m_row[k] - 1.0f) * 1e9f;
        s_row[k] = v;
        if (v > local_max) local_max = v;
    }
    s_red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float o = s_red[tid + stride];
            if (o > s_red[tid]) s_red[tid] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        float e = exp(s_row[k] - mx);
        s_row[k] = e;
        local_sum += e;
    }
    s_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        s_row[k] *= inv_sum;
    }
}

kernel void bg_tri_bias_mask_softmax_to_f16_kernel(
    device float* S_ch [[buffer(0)]],
    device half* S_f16 [[buffer(1)]],
    device const float* tri_bias [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    constant BgTriSmParams& p [[buffer(4)]],
    threadgroup float* s_red [[threadgroup(0)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    int j = int(blk) % p.N;
    int bh = int(blk) / p.N;
    int h = bh % p.H;
    int di = bh / p.H;
    if (di >= p.ci) return;
    int i = p.i0 + di;

    device float* s_row = S_ch + uint64_t(blk) * uint64_t(p.N);
    device half* s_out = S_f16 + uint64_t(blk) * uint64_t(p.N);
    device const float* b_row = tri_bias + uint64_t(j) * uint64_t(p.N) * uint64_t(p.H) + uint64_t(h);
    device const float* m_row = (p.has_mask != 0) ? (mask + uint64_t(i) * uint64_t(p.N)) : nullptr;

    float local_max = -1e30f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        float v = s_row[k] + b_row[uint64_t(k) * uint64_t(p.H)];
        if (p.has_mask != 0) v += (m_row[k] - 1.0f) * 1e9f;
        s_row[k] = v;
        if (v > local_max) local_max = v;
    }
    s_red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float o = s_red[tid + stride];
            if (o > s_red[tid]) s_red[tid] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        float e = exp(s_row[k] - mx);
        s_row[k] = e;
        local_sum += e;
    }
    s_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (int k = int(tid); k < p.N; k += int(tpg)) {
        s_out[k] = half(s_row[k] * inv_sum);
    }
}

kernel void bg_tri_out_unpack_gate_kernel(
    device const float* O_ch [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device float* O [[buffer(2)]],
    constant BgTriQkvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.ci) * uint64_t(p.H) * uint64_t(p.N) * uint64_t(p.hd);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int d = int(idx % uint64_t(p.hd));
    uint64_t tmp = idx / uint64_t(p.hd);
    int j = int(tmp % uint64_t(p.N));
    tmp /= uint64_t(p.N);
    int h = int(tmp % uint64_t(p.H));
    int di = int(tmp / uint64_t(p.H));
    int D = p.H * p.hd;
    uint64_t dst = (uint64_t(p.i0 + di) * uint64_t(p.N) + uint64_t(j)) * uint64_t(D) + uint64_t(h * p.hd + d);
    float gv = 1.0f / (1.0f + exp(-G[dst]));
    O[dst] = O_ch[idx] * gv;
}

kernel void bg_pwa_softmax_kernel(
    device const float* b_nnh [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* w_hnn [[buffer(2)]],
    constant BgPwaSmParams& p [[buffer(3)]],
    threadgroup float* s_red [[threadgroup(0)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    int i = int(bid.x);
    int h = int(bid.y);
    if (i >= p.N || h >= p.H) return;
    uint t = tid.x;
    uint nt = tpg.x;

    float mx = -1e30f;
    for (int j = int(t); j < p.N; j += int(nt)) {
        uint64_t ij = uint64_t(i) * uint64_t(p.N) + uint64_t(j);
        float m = (p.has_mask != 0) ? mask[ij] : 1.0f;
        float v = b_nnh[ij * uint64_t(p.H) + uint64_t(h)] + (1.0f - m) * (-1e6f);
        if (v > mx) mx = v;
    }
    s_red[t] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt >> 1; s > 0; s >>= 1) {
        if (t < s && s_red[t + s] > s_red[t]) s_red[t] = s_red[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = w_hnn + (uint64_t(h) * uint64_t(p.N) + uint64_t(i)) * uint64_t(p.N);
    float sum = 0.0f;
    for (int j = int(t); j < p.N; j += int(nt)) {
        uint64_t ij = uint64_t(i) * uint64_t(p.N) + uint64_t(j);
        float m = (p.has_mask != 0) ? mask[ij] : 1.0f;
        float v = b_nnh[ij * uint64_t(p.H) + uint64_t(h)] + (1.0f - m) * (-1e6f);
        float e = exp(v - mx);
        dst[j] = e;
        sum += e;
    }
    s_red[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt >> 1; s > 0; s >>= 1) {
        if (t < s) s_red[t] += s_red[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (int j = int(t); j < p.N; j += int(nt)) {
        dst[j] *= inv;
    }
}

kernel void bg_pwa_weighted_sum_gate_kernel(
    device const float* w_hnn [[buffer(0)]],
    device const float* v_snhd [[buffer(1)]],
    device const float* g_snhd [[buffer(2)]],
    device float* out_snhd [[buffer(3)]],
    constant BgPwaSumParams& p [[buffer(4)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    int si = int(bid.x);
    int h = int(bid.y);
    int s = si / p.N;
    int i = si % p.N;
    if (s >= p.S || h >= p.H) return;
    int D = p.H * p.hd;
    device const float* w_row = w_hnn + (uint64_t(h) * uint64_t(p.N) + uint64_t(i)) * uint64_t(p.N);
    device const float* v_s = v_snhd + uint64_t(s) * uint64_t(p.N) * uint64_t(D) + uint64_t(h * p.hd);
    device const float* g_si = g_snhd + uint64_t(si) * uint64_t(D) + uint64_t(h * p.hd);
    device float* o_si = out_snhd + uint64_t(si) * uint64_t(D) + uint64_t(h * p.hd);

    for (int d = int(tid.x); d < p.hd; d += int(tpg.x)) {
        float acc = 0.0f;
        for (int j = 0; j < p.N; ++j) {
            acc += w_row[j] * v_s[uint64_t(j) * uint64_t(D) + uint64_t(d)];
        }
        float gv = 1.0f / (1.0f + exp(-g_si[d]));
        o_si[d] = acc * gv;
    }
}

kernel void bg_opm_mask_mul_kernel(
    device float* a [[buffer(0)]],
    device float* b [[buffer(1)]],
    device const float* msa_mask [[buffer(2)]],
    constant BgOpmParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.S) * uint64_t(p.N) * uint64_t(p.C_h);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int sn = int(idx / uint64_t(p.C_h));
    float m = msa_mask[sn];
    a[idx] *= m;
    b[idx] *= m;
}

kernel void bg_opm_compute_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* msa_mask [[buffer(2)]],
    device float* z_opm [[buffer(3)]],
    constant BgOpmParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    int ij = int(bid);
    int i = ij / p.N;
    int j = ij % p.N;
    if (i >= p.N) return;

    float msum = 0.0f;
    for (int s = 0; s < p.S; ++s) {
        msum += msa_mask[s * p.N + i] * msa_mask[s * p.N + j];
    }
    float inv_m = 1.0f / max(msum, 1.0f);

    int HH = p.C_h * p.C_h;
    device float* dst = z_opm + uint64_t(ij) * uint64_t(HH);
    for (int cd = int(tid); cd < HH; cd += int(tpg)) {
        int c = cd / p.C_h;
        int d = cd % p.C_h;
        float acc = 0.0f;
        for (int s = 0; s < p.S; ++s) {
            acc += a[(uint64_t(s) * uint64_t(p.N) + uint64_t(i)) * uint64_t(p.C_h) + uint64_t(c)] *
                   b[(uint64_t(s) * uint64_t(p.N) + uint64_t(j)) * uint64_t(p.C_h) + uint64_t(d)];
        }
        dst[cd] = acc * inv_m;
    }
}

kernel void bg_z_init_outer_sum_kernel(
    device const float* z1 [[buffer(0)]],
    device const float* z2 [[buffer(1)]],
    device float* z_out [[buffer(2)]],
    constant BgNMParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    uint64_t j = ij % N;
    uint64_t i = ij / N;
    z_out[idx] = z1[i * C + c] + z2[j * C + c];
}

kernel void bg_add_token_bonds_type_kernel(
    device float* z [[buffer(0)]],
    device const float* tb [[buffer(1)]],
    device const float* tb_w [[buffer(2)]],
    device const int32_t* tbt [[buffer(3)]],
    device const float* tbt_w [[buffer(4)]],
    constant BgNMParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    float acc = z[idx] + tb[ij] * tb_w[c];
    int32_t bt = tbt[ij];
    if (bt >= 0 && bt < 7) acc += tbt_w[uint64_t(bt) * C + c];
    z[idx] = acc;
}

kernel void bg_build_contact_cond_in_kernel(
    device const float* cc [[buffer(0)]],
    device const float* cthresh [[buffer(1)]],
    device const float* fw [[buffer(2)]],
    device const float* fb [[buffer(3)]],
    device float* enc_in [[buffer(4)]],
    constant BgContactInParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t ij = uint64_t(gid);
    if (ij >= NN) return;
    float tn = (cthresh[ij] - p.cmin) / (p.cmax - p.cmin);
    device float* dst = enc_in + ij * 132;
    dst[0] = cc[ij * 5 + 2];
    dst[1] = cc[ij * 5 + 3];
    dst[2] = cc[ij * 5 + 4];
    dst[3] = tn;
    for (int d = 0; d < 128; ++d) {
        dst[4 + d] = cos(kBgTwoPi * (fb[d] + tn * fw[d]));
    }
}

kernel void bg_apply_contact_cond_out_kernel(
    device float* z [[buffer(0)]],
    device const float* enc_out [[buffer(1)]],
    device const float* cc [[buffer(2)]],
    device const float* unspec [[buffer(3)]],
    device const float* unsel [[buffer(4)]],
    constant BgNMParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t N = uint64_t(p.N);
    uint64_t C = uint64_t(p.C);
    uint64_t total = N * N * C;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % C;
    uint64_t ij = idx / C;
    float c0 = cc[ij * 5 + 0];
    float c1 = cc[ij * 5 + 1];
    z[idx] += enc_out[idx] * (1.0f - (c0 + c1)) + unspec[c] * c0 + unsel[c] * c1;
}

kernel void bg_build_dist_tok_enc_in_kernel(
    device const float* bb4 [[buffer(0)]],
    device const float* rel_pos [[buffer(1)]],
    device const float* g_offset [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BgDistEncParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t total = 4 * NN;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int a = int(idx / NN);
    uint64_t ij = idx % NN;
    int i = int(ij / uint64_t(p.N));
    int j = int(ij % uint64_t(p.N));

    device const float* pi = bb4 + (i * 4 + a) * 3;
    device const float* pj = bb4 + (j * 4 + a) * 3;
    float dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
    float dist = sqrt(dx * dx + dy * dy + dz * dz);

    device float* dst = out + idx * 161;
    for (int g = 0; g < 32; ++g) {
        float diff = dist - g_offset[g];
        dst[g] = exp(p.g_coeff * diff * diff);
    }
    dst[32] = dist;
    device const float* rp = rel_pos + ij * 128;
    for (int c = 0; c < 128; ++c) dst[33 + c] = rp[c];
}

kernel void bg_assemble_td_a_in_kernel(
    device const float* center_coords [[buffer(0)]],
    device const float* dist_trans [[buffer(1)]],
    device const float* td_mask [[buffer(2)]],
    device float* out_550 [[buffer(3)]],
    constant BgNMParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NN = uint64_t(p.N) * uint64_t(p.N);
    uint64_t ij = uint64_t(gid);
    if (ij >= NN) return;
    int i = int(ij / uint64_t(p.N));
    int j = int(ij % uint64_t(p.N));
    float m = td_mask[ij];
    device float* dst = out_550 + ij * 550;

    if (m == 0.0f) {
        for (int k = 0; k < 550; ++k) dst[k] = 0.0f;
        return;
    }

    float dx = center_coords[i * 3 + 0] - center_coords[j * 3 + 0];
    float dy = center_coords[i * 3 + 1] - center_coords[j * 3 + 1];
    float dz = center_coords[i * 3 + 2] - center_coords[j * 3 + 2];
    float dist = sqrt(dx * dx + dy * dy + dz * dz);

    int bin = 0;
    float bstep = (50.75f - 3.25f) / 36.0f;
    for (int b = 0; b < 37; ++b) {
        if (dist > 3.25f + float(b) * bstep) ++bin;
    }
    for (int b = 0; b < 38; ++b) dst[b] = (b == bin) ? m : 0.0f;

    for (int c = 0; c < 128; ++c) {
        for (int a = 0; a < 4; ++a) {
            dst[38 + c * 4 + a] = dist_trans[(uint64_t(a) * NN + ij) * 128 + uint64_t(c)] * m;
        }
    }
}

kernel void bg_broadcast_add_s_to_msa_kernel(
    device float* m [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant BgOpmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t NC = uint64_t(p.N) * uint64_t(p.C_h);
    uint64_t total = uint64_t(p.S) * NC;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    m[idx] += s[idx % NC];
}

kernel void bg_concat_last_dim_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant BgConcatParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t D = uint64_t(p.Da + p.Db);
    uint64_t total = uint64_t(p.rows) * D;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t c = idx % D;
    uint64_t r = idx / D;
    if (c < uint64_t(p.Da)) Out[idx] = A[r * uint64_t(p.Da) + c];
    else Out[idx] = B[r * uint64_t(p.Db) + (c - uint64_t(p.Da))];
}

kernel void bg_broadcast_tok_to_atom_add_kernel(
    device float* atom_arr [[buffer(0)]],
    device const float* tok_arr [[buffer(1)]],
    device const int32_t* atom_to_tok [[buffer(2)]],
    constant BgBcastTokAtomParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B_samp) * uint64_t(p.M) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int d = int(idx % uint64_t(p.D));
    uint64_t tmp = idx / uint64_t(p.D);
    int m = int(tmp % uint64_t(p.M));
    int bs = int(tmp / uint64_t(p.M));
    int t = atom_to_tok[m];
    if (t >= 0 && t < p.N) {
        atom_arr[idx] += tok_arr[(uint64_t(bs) * uint64_t(p.N) + uint64_t(t)) * uint64_t(p.D) + uint64_t(d)];
    }
}

kernel void bg_tile_f32_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant BgElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) dst[idx] = src[idx % p.stride];
}

kernel void bg_add_bcast_f32_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant BgElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(gid);
    if (idx < p.total) dst[idx] += src[idx % p.stride];
}

kernel void bg_dc_atom_pair_init_kernel(
    device const float* ref_pos [[buffer(0)]],
    device const float* atom_mask [[buffer(1)]],
    device const int32_t* ref_uid [[buffer(2)]],
    device const int32_t* atom_to_tok [[buffer(3)]],
    device const float* w_pos [[buffer(4)]],
    device const float* w_dist [[buffer(5)]],
    device const float* w_mask [[buffer(6)]],
    device const float* z2p [[buffer(7)]],
    device const float* cq_proj [[buffer(8)]],
    device const float* ck_proj [[buffer(9)]],
    device float* p_out [[buffer(10)]],
    constant BgDcAtomPairParams& p [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total_pairs = uint64_t(p.K_win) * 32 * 128;
    uint64_t pair_idx = uint64_t(gid);
    if (pair_idx >= total_pairs) return;

    int h = int(pair_idx % 128);
    uint64_t tmp = pair_idx / 128;
    int w = int(tmp % 32);
    int k = int(tmp / 32);

    int q_idx = k * 32 + w;
    int src_idx = k * 32 - 48 + h;
    bool in_bounds = (src_idx >= 0 && src_idx < p.M);

    bool valid = false;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f, dn = 0.0f;
    if (in_bounds && atom_mask[q_idx] > 0.5f && atom_mask[src_idx] > 0.5f &&
        ref_uid[q_idx] == ref_uid[src_idx]) {
        valid = true;
        dx = ref_pos[src_idx * 3 + 0] - ref_pos[q_idx * 3 + 0];
        dy = ref_pos[src_idx * 3 + 1] - ref_pos[q_idx * 3 + 1];
        dz = ref_pos[src_idx * 3 + 2] - ref_pos[q_idx * 3 + 2];
        dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
    }

    int tq = atom_to_tok[q_idx];
    int tk = in_bounds ? atom_to_tok[src_idx] : -1;
    bool tok_ok = (tq >= 0 && tq < p.N && tk >= 0 && tk < p.N);
    device const float* zrow = tok_ok ? (z2p + (uint64_t(tq) * uint64_t(p.N) + uint64_t(tk)) * uint64_t(p.atom_z)) : nullptr;

    device float* pout = p_out + pair_idx * uint64_t(p.atom_z);
    device const float* cq = cq_proj + uint64_t(q_idx) * uint64_t(p.atom_z);
    device const float* ck = in_bounds ? (ck_proj + uint64_t(src_idx) * uint64_t(p.atom_z)) : nullptr;
    for (int c = 0; c < p.atom_z; ++c) {
        float val = cq[c] + (in_bounds ? ck[c] : 0.0f) + (tok_ok ? zrow[c] : 0.0f);
        if (valid) {
            val += w_pos[c * 3 + 0] * dx + w_pos[c * 3 + 1] * dy + w_pos[c * 3 + 2] * dz
                 + w_dist[c] * dn + w_mask[c];
        }
        pout[c] = val;
    }
}

kernel void bg_write_strided_cols_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant BgStridedColsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t tot = p.rows * uint64_t(p.sub_cols);
    uint64_t idx = uint64_t(gid);
    if (idx >= tot) return;
    int c = int(idx % uint64_t(p.sub_cols));
    uint64_t r = idx / uint64_t(p.sub_cols);
    dst[r * uint64_t(p.total_cols) + uint64_t(p.col_off + c)] = src[idx];
}

kernel void bg_fourier_embed_1_kernel(
    device const float* d_c_noise [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BgFourierParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int d = int(gid);
    if (d < p.D) {
        float t = d_c_noise[0];
        out[d] = cos(kBgTwoPi * (b[d] + t * w[d]));
    }
}

kernel void bg_broadcast_add_vec_to_rows_kernel(
    device const float* base [[buffer(0)]],
    device const float* vec [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BgNMParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.N) * uint64_t(p.C);
    uint64_t idx = uint64_t(gid);
    if (idx < total) out[idx] = base[idx] + vec[idx % uint64_t(p.C)];
}

kernel void bg_dm_atom_to_tok_pool_csr_kernel(
    device const float* q_to_a [[buffer(0)]],
    device const int32_t* tok_off [[buffer(1)]],
    device const int32_t* tok_idx [[buffer(2)]],
    device float* a_out [[buffer(3)]],
    constant BgBcastTokAtomParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B_samp) * uint64_t(p.N) * uint64_t(p.D);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int d = int(idx % uint64_t(p.D));
    uint64_t tmp = idx / uint64_t(p.D);
    int t = int(tmp % uint64_t(p.N));
    int bs = int(tmp / uint64_t(p.N));
    int beg = tok_off[t];
    int end = tok_off[t + 1];
    int cnt = end - beg;
    if (cnt <= 0) {
        a_out[idx] = 0.0f;
        return;
    }
    float inv = 1.0f / (float(cnt) + 1e-6f);
    float sum = 0.0f;
    uint64_t base_b = uint64_t(bs) * uint64_t(p.M);
    for (int k = beg; k < end; ++k) {
        int m = tok_idx[k];
        sum += q_to_a[(base_b + uint64_t(m)) * uint64_t(p.D) + uint64_t(d)];
    }
    a_out[idx] = sum * inv;
}

// ============================================================================
// GPU-Resident Counter-Based Philox4x32-10 RNG & FP32 3x3 Jacobi Kabsch
// ============================================================================

inline void philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1,
    thread uint32_t& o0, thread uint32_t& o1, thread uint32_t& o2, thread uint32_t& o3) {
    const uint32_t kPhiloxM0 = 0xD2511F53u;
    const uint32_t kPhiloxM1 = 0xCD9E8D57u;
    const uint32_t kPhiloxW0 = 0x9E3779B9u;
    const uint32_t kPhiloxW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = mulhi(kPhiloxM0, c0);
        uint32_t lo0 = kPhiloxM0 * c0;
        uint32_t hi1 = mulhi(kPhiloxM1, c2);
        uint32_t lo1 = kPhiloxM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    o0 = c0; o1 = c1; o2 = c2; o3 = c3;
}

inline void philox_normal2_f32(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint64_t sample_seed, thread float& n0, thread float& n1) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(c0, c1, c2, c3,
                  uint32_t(sample_seed & 0xFFFFFFFFULL),
                  uint32_t(sample_seed >> 32),
                  r0, r1, r2, r3);
    const float kInv2p32 = 2.3283064365386963e-10f;
    float u1 = max((float(r0) + 0.5f) * kInv2p32, 1e-12f);
    float u2 = (float(r1) + 0.5f) * kInv2p32;
    float mag = sqrt(-2.0f * log(u1));
    float ang = kBgTwoPi * u2;
    n0 = mag * cos(ang);
    n1 = mag * sin(ang);
}

kernel void bg_edm_init_noise_kernel(
    device float* x [[buffer(0)]],
    constant BgEdmInitParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = uint64_t(p.B_samp) * uint64_t(p.M);
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    int bs = int(idx / uint64_t(p.M));
    int i = int(idx % uint64_t(p.M));
    uint64_t sseed = p.base_seed + uint64_t(bs) * 0x9E3779B97F4A7C15ULL;
    float z0, z1, z2, z3;
    philox_normal2_f32(0u, 0u, uint32_t(i), 0u, sseed, z0, z1);
    philox_normal2_f32(0u, 0u, uint32_t(i), 1u, sseed, z2, z3);
    device float* out = x + idx * 3;
    out[0] = p.sigma0 * z0;
    out[1] = p.sigma0 * z1;
    out[2] = p.sigma0 * z2;
}

kernel void bg_edm_pre_step_kernel(
    device float* x [[buffer(0)]],
    device float* r_in [[buffer(1)]],
    device float* d_c_noise [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    constant BgEdmPreParams& p [[buffer(4)]],
    uint bs [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    if (bs == 0 && tid == 0) d_c_noise[0] = p.c_noise;

    device float* xb = x + uint64_t(bs) * uint64_t(p.M) * 3;
    device float* rb = r_in + uint64_t(bs) * uint64_t(p.M) * 3;

    threadgroup float s_red[256];
    threadgroup float s_mean[3];
    threadgroup float s_R[9];
    threadgroup float s_tr[3];

    float lx = 0.0f, ly = 0.0f, lz = 0.0f, lw = 0.0f;
    for (int i = int(tid); i < p.M; i += int(tpg)) {
        if (mask[i] > 0.5f) {
            lw += 1.0f;
            lx += xb[i * 3 + 0];
            ly += xb[i * 3 + 1];
            lz += xb[i * 3 + 2];
        }
    }

    s_red[tid] = lw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float wsum = s_red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);

    s_red[tid] = lx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float mx = s_red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);

    s_red[tid] = ly;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float my = s_red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);

    s_red[tid] = lz;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float mz = s_red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t sseed = p.base_seed + uint64_t(bs) * 0x9E3779B97F4A7C15ULL;
    if (tid == 0) {
        if (wsum > 0.0f) {
            s_mean[0] = mx / wsum;
            s_mean[1] = my / wsum;
            s_mean[2] = mz / wsum;
        } else {
            s_mean[0] = 0.0f; s_mean[1] = 0.0f; s_mean[2] = 0.0f;
        }
        if (p.coord_aug != 0) {
            float q0, q1, q2, q3, t0, t1, t2, t3;
            philox_normal2_f32(p.step, 1u, 0u, 0u, sseed, q0, q1);
            philox_normal2_f32(p.step, 1u, 0u, 1u, sseed, q2, q3);
            philox_normal2_f32(p.step, 1u, 1u, 0u, sseed, t0, t1);
            philox_normal2_f32(p.step, 1u, 1u, 1u, sseed, t2, t3);
            float qn = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-12f;
            float r = q0 / qn, a = q1 / qn, b = q2 / qn, c = q3 / qn;
            s_R[0] = 1.0f - 2.0f * (b * b + c * c); s_R[1] = 2.0f * (a * b - c * r);        s_R[2] = 2.0f * (a * c + b * r);
            s_R[3] = 2.0f * (a * b + c * r);        s_R[4] = 1.0f - 2.0f * (a * a + c * c); s_R[5] = 2.0f * (b * c - a * r);
            s_R[6] = 2.0f * (a * c - b * r);        s_R[7] = 2.0f * (b * c + a * r);        s_R[8] = 1.0f - 2.0f * (a * a + b * b);
            s_tr[0] = t0; s_tr[1] = t1; s_tr[2] = t2;
        } else {
            s_R[0] = 1.0f; s_R[1] = 0.0f; s_R[2] = 0.0f;
            s_R[3] = 0.0f; s_R[4] = 1.0f; s_R[5] = 0.0f;
            s_R[6] = 0.0f; s_R[7] = 0.0f; s_R[8] = 1.0f;
            s_tr[0] = 0.0f; s_tr[1] = 0.0f; s_tr[2] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cm0 = s_mean[0], cm1 = s_mean[1], cm2 = s_mean[2];
    for (int i = int(tid); i < p.M; i += int(tpg)) {
        float px = xb[i * 3 + 0] - cm0;
        float py = xb[i * 3 + 1] - cm1;
        float pz = xb[i * 3 + 2] - cm2;
        if (p.coord_aug != 0) {
            float rx = s_R[0] * px + s_R[1] * py + s_R[2] * pz + s_tr[0];
            float ry = s_R[3] * px + s_R[4] * py + s_R[5] * pz + s_tr[1];
            float rz = s_R[6] * px + s_R[7] * py + s_R[8] * pz + s_tr[2];
            px = rx; py = ry; pz = rz;
        }
        if (p.noise_std > 0.0f) {
            float z0, z1, z2, z3;
            philox_normal2_f32(p.step, 2u, uint32_t(i), 0u, sseed, z0, z1);
            philox_normal2_f32(p.step, 2u, uint32_t(i), 1u, sseed, z2, z3);
            px += p.noise_std * z0;
            py += p.noise_std * z1;
            pz += p.noise_std * z2;
        }
        xb[i * 3 + 0] = px;
        xb[i * 3 + 1] = py;
        xb[i * 3 + 2] = pz;
        rb[i * 3 + 0] = px * p.c_in;
        rb[i * 3 + 1] = py * p.c_in;
        rb[i * 3 + 2] = pz * p.c_in;
    }
}

inline void jacobi_sym3_f32(thread float A[3][3], thread float V[3][3], thread float d[3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            V[i][j] = (i == j) ? 1.0f : 0.0f;
    for (int sweep = 0; sweep < 32; ++sweep) {
        int p = 0, q = 1;
        float max_off = fabs(A[0][1]);
        if (fabs(A[0][2]) > max_off) { max_off = fabs(A[0][2]); p = 0; q = 2; }
        if (fabs(A[1][2]) > max_off) { max_off = fabs(A[1][2]); p = 1; q = 2; }
        if (max_off < 1e-7f) break;
        float diff = A[q][q] - A[p][p];
        float apq = A[p][q];
        float t;
        if (fabs(apq) < 1e-18f) {
            t = 0.0f;
        } else {
            float tau = diff / (2.0f * apq);
            t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))
                              : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
        }
        float c = 1.0f / sqrt(1.0f + t * t);
        float s = t * c;
        float app = A[p][p], aqq = A[q][q];
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0f; A[q][p] = 0.0f;
        int r = 3 - p - q;
        float arp = A[r][p], arq = A[r][q];
        A[r][p] = c * arp - s * arq; A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq; A[q][r] = A[r][q];
        for (int k = 0; k < 3; ++k) {
            float vp = V[k][p], vq = V[k][q];
            V[k][p] = c * vp - s * vq;
            V[k][q] = s * vp + c * vq;
        }
    }
    for (int i = 0; i < 3; ++i) d[i] = A[i][i];
}

kernel void bg_edm_post_step_kabsch_euler_kernel(
    device float* x [[buffer(0)]],
    device const float* r_out [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    constant BgEdmPostParams& p [[buffer(3)]],
    uint bs [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    device float* xb = x + uint64_t(bs) * uint64_t(p.M) * 3;
    device const float* rob = r_out + uint64_t(bs) * uint64_t(p.M) * 3;

    if (p.do_kabsch == 0) {
        for (int i = int(tid); i < p.M * 3; i += int(tpg)) {
            float xv = xb[i];
            float xden = p.c_skip * xv + p.c_out * rob[i];
            xb[i] = xv + p.coeff * (xv - xden);
        }
        return;
    }

    threadgroup float s_red[256];
    threadgroup float s_cm[3];
    threadgroup float s_ct[3];
    threadgroup float s_R[9];
    threadgroup int s_valid;

    float lw = 0.0f, lm0 = 0.0f, lm1 = 0.0f, lm2 = 0.0f, lt0 = 0.0f, lt1 = 0.0f, lt2 = 0.0f;
    for (int i = int(tid); i < p.M; i += int(tpg)) {
        float w = mask[i];
        if (w <= 0.0f) continue;
        float x0 = xb[i * 3 + 0], x1 = xb[i * 3 + 1], x2 = xb[i * 3 + 2];
        float d0 = p.c_skip * x0 + p.c_out * rob[i * 3 + 0];
        float d1 = p.c_skip * x1 + p.c_out * rob[i * 3 + 1];
        float d2 = p.c_skip * x2 + p.c_out * rob[i * 3 + 2];
        lw += w;
        lm0 += w * x0; lm1 += w * x1; lm2 += w * x2;
        lt0 += w * d0; lt1 += w * d1; lt2 += w * d2;
    }

    #define BG_TG_SUM(in_val, out_var) \
        s_red[tid] = (in_val); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); } \
        float out_var = s_red[0]; \
        threadgroup_barrier(mem_flags::mem_threadgroup);

    BG_TG_SUM(lw, wsum);
    BG_TG_SUM(lm0, cm0);
    BG_TG_SUM(lm1, cm1);
    BG_TG_SUM(lm2, cm2);
    BG_TG_SUM(lt0, ct0);
    BG_TG_SUM(lt1, ct1);
    BG_TG_SUM(lt2, ct2);

    if (tid == 0) {
        s_valid = (wsum >= 3.0f) ? 1 : 0;
        if (s_valid != 0) {
            s_cm[0] = cm0 / wsum; s_cm[1] = cm1 / wsum; s_cm[2] = cm2 / wsum;
            s_ct[0] = ct0 / wsum; s_ct[1] = ct1 / wsum; s_ct[2] = ct2 / wsum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_valid == 0) {
        for (int i = int(tid); i < p.M * 3; i += int(tpg)) {
            float xv = xb[i];
            float xden = p.c_skip * xv + p.c_out * rob[i];
            xb[i] = xv + p.coeff * (xv - xden);
        }
        return;
    }

    float m0 = s_cm[0], m1 = s_cm[1], m2 = s_cm[2];
    float t0 = s_ct[0], t1 = s_ct[1], t2 = s_ct[2];
    float inv_w = 1.0f / wsum;
    float lC[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = int(tid); i < p.M; i += int(tpg)) {
        float w = mask[i] * inv_w;
        if (w <= 0.0f) continue;
        float x0 = xb[i * 3 + 0], x1 = xb[i * 3 + 1], x2 = xb[i * 3 + 2];
        float d0 = p.c_skip * x0 + p.c_out * rob[i * 3 + 0];
        float d1 = p.c_skip * x1 + p.c_out * rob[i * 3 + 1];
        float d2 = p.c_skip * x2 + p.c_out * rob[i * 3 + 2];
        float p0 = x0 - m0, p1 = x1 - m1, p2 = x2 - m2;
        float q0 = d0 - t0, q1 = d1 - t1, q2 = d2 - t2;
        lC[0] += w * q0 * p0; lC[1] += w * q0 * p1; lC[2] += w * q0 * p2;
        lC[3] += w * q1 * p0; lC[4] += w * q1 * p1; lC[5] += w * q1 * p2;
        lC[6] += w * q2 * p0; lC[7] += w * q2 * p1; lC[8] += w * q2 * p2;
    }
    float C[3][3];
    for (int rc = 0; rc < 9; ++rc) {
        s_red[tid] = lC[rc];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
        C[rc / 3][rc % 3] = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float CtC[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    CtC[i][j] += C[k][i] * C[k][j];
        float V[3][3], evals[3];
        jacobi_sym3_f32(CtC, V, evals);
        int ord[3] = {0, 1, 2};
        for (int a = 0; a < 3; ++a)
            for (int b = a + 1; b < 3; ++b)
                if (evals[ord[b]] > evals[ord[a]]) { int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; }
        float Vs[3][3], sig[3];
        for (int col = 0; col < 3; ++col) {
            sig[col] = sqrt(evals[ord[col]] > 0.0f ? evals[ord[col]] : 0.0f);
            for (int row = 0; row < 3; ++row) Vs[row][col] = V[row][ord[col]];
        }
        float detV = Vs[0][0] * (Vs[1][1] * Vs[2][2] - Vs[1][2] * Vs[2][1])
                   - Vs[0][1] * (Vs[1][0] * Vs[2][2] - Vs[1][2] * Vs[2][0])
                   + Vs[0][2] * (Vs[1][0] * Vs[2][1] - Vs[1][1] * Vs[2][0]);
        if (detV < 0.0f) {
            for (int row = 0; row < 3; ++row) Vs[row][2] = -Vs[row][2];
        }
        float R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (sig[0] > 1e-5f && sig[1] > 1e-5f) {
            float Us[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int col = 0; col < 2; ++col) {
                for (int row = 0; row < 3; ++row) {
                    float s = 0.0f;
                    for (int k = 0; k < 3; ++k) s += C[row][k] * Vs[k][col];
                    Us[row][col] = s / sig[col];
                }
            }
            Us[0][2] = Us[1][0] * Us[2][1] - Us[2][0] * Us[1][1];
            Us[1][2] = Us[2][0] * Us[0][1] - Us[0][0] * Us[2][1];
            Us[2][2] = Us[0][0] * Us[1][1] - Us[1][0] * Us[0][1];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    float s = 0.0f;
                    for (int k = 0; k < 3; ++k) s += Us[i][k] * Vs[j][k];
                    R[i][j] = s;
                }
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                s_R[i * 3 + j] = R[i][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < p.M; i += int(tpg)) {
        float x0 = xb[i * 3 + 0], x1 = xb[i * 3 + 1], x2 = xb[i * 3 + 2];
        float d0 = p.c_skip * x0 + p.c_out * rob[i * 3 + 0];
        float d1 = p.c_skip * x1 + p.c_out * rob[i * 3 + 1];
        float d2 = p.c_skip * x2 + p.c_out * rob[i * 3 + 2];
        float px = x0 - m0, py = x1 - m1, pz = x2 - m2;
        float a0 = s_R[0] * px + s_R[1] * py + s_R[2] * pz + t0;
        float a1 = s_R[3] * px + s_R[4] * py + s_R[5] * pz + t1;
        float a2 = s_R[6] * px + s_R[7] * py + s_R[8] * pz + t2;
        xb[i * 3 + 0] = a0 + p.coeff * (a0 - d0);
        xb[i * 3 + 1] = a1 + p.coeff * (a1 - d1);
        xb[i * 3 + 2] = a2 + p.coeff * (a2 - d2);
    }
    #undef BG_TG_SUM
}
