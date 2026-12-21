#include <metal_stdlib>
using namespace metal;

struct AtomPairInitParams {
    int32_t K_win;
    int32_t M;
    int32_t atom_z;
};

kernel void boltz_atom_pair_init_kernel(
    device const float* ref_pos [[buffer(0)]],
    device const float* atom_mask [[buffer(1)]],
    device const int32_t* ref_uid [[buffer(2)]],
    device const float* w_pos [[buffer(3)]],
    device const float* w_dist [[buffer(4)]],
    device const float* w_mask [[buffer(5)]],
    device const float* cq_proj [[buffer(6)]],
    device const float* ck_proj [[buffer(7)]],
    device float* p_out [[buffer(8)]],
    constant AtomPairInitParams& p [[buffer(9)]],
    uint pair_idx_u [[thread_position_in_grid]]) {
    size_t pair_idx = size_t(pair_idx_u);
    size_t total_pairs = size_t(p.K_win) * 32 * 128;
    if (pair_idx >= total_pairs) return;

    int32_t h = int32_t(pair_idx % 128);
    size_t tmp = pair_idx / 128;
    int32_t w = int32_t(tmp % 32);
    int32_t k = int32_t(tmp / 32);

    int32_t q_idx = k * 32 + w;
    int32_t src_idx = k * 32 - 48 + h;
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

    device float* pout = p_out + pair_idx * size_t(p.atom_z);
    device const float* cq = cq_proj + size_t(q_idx) * size_t(p.atom_z);
    device const float* ck = in_bounds ? (ck_proj + size_t(src_idx) * size_t(p.atom_z)) : nullptr;
    for (int32_t c = 0; c < p.atom_z; ++c) {
        float val = cq[c] + (ck ? ck[c] : 0.0f);
        if (valid) {
            val += w_pos[c * 3 + 0] * dx + w_pos[c * 3 + 1] * dy + w_pos[c * 3 + 2] * dz
                 + w_dist[c] * dn + w_mask[c];
        }
        pout[c] = val;
    }
}

struct GatherAtomKeysParams {
    int32_t B_samp;
    int32_t K_win;
    int32_t M;
    int32_t D;
};

kernel void boltz_gather_atom_keys_kernel(
    device const float* src_arr [[buffer(0)]],
    device float* dst_arr [[buffer(1)]],
    constant GatherAtomKeysParams& p [[buffer(2)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.B_samp) * size_t(p.K_win) * 128 * size_t(p.D);
    if (idx >= total) return;
    int32_t d = int32_t(idx % size_t(p.D));
    size_t tmp = idx / size_t(p.D);
    int32_t j = int32_t(tmp % 128);
    tmp /= 128;
    int32_t k = int32_t(tmp % size_t(p.K_win));
    int32_t bs = int32_t(tmp / size_t(p.K_win));
    int32_t src = k * 32 - 48 + j;
    dst_arr[idx] = (src >= 0 && src < p.M)
        ? src_arr[(size_t(bs) * size_t(p.M) + size_t(src)) * size_t(p.D) + d]
        : 0.0f;
}

struct AttnPairBiasParams {
    int32_t B;
    int32_t Q_len;
    int32_t K_len;
    int32_t H;
    int32_t hd;
    int32_t bias_stride_h;
    int32_t bias_head_off;
    int32_t has_bias;
    int32_t has_mask;
    float inf_val;
    int32_t bias_batch_mod;
};

kernel void boltz_attn_pair_bias_f32_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* mask [[buffer(4)]],
    device float* O [[buffer(5)]],
    constant AttnPairBiasParams& p [[buffer(6)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint2 gid_tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    int32_t q_global = int32_t(gid_tg.x);
    int32_t h = int32_t(gid_tg.y);
    int32_t b = q_global / p.Q_len;
    if (b >= p.B || h >= p.H) return;
    int32_t q_local = q_global - b * p.Q_len;
    int32_t b_bias = (p.bias_batch_mod > 0) ? (b % p.bias_batch_mod) : b;
    size_t q_bias = size_t(b_bias) * size_t(p.Q_len) + size_t(q_local);

    int32_t D = p.H * p.hd;
    device const float* q_vec = Q + size_t(q_global) * size_t(D) + h * p.hd;
    device const float* k_base = K + size_t(b) * size_t(p.K_len) * size_t(D) + h * p.hd;
    device const float* v_base = V + size_t(b) * size_t(p.K_len) * size_t(D) + h * p.hd;
    device const float* m_base = p.has_mask ? (mask + size_t(b_bias) * size_t(p.K_len)) : nullptr;
    device const float* bias_row = p.has_bias
        ? (bias + (q_bias * size_t(p.K_len)) * size_t(p.bias_stride_h) + p.bias_head_off + h)
        : nullptr;

    float scale = rsqrt(float(p.hd));

    threadgroup float* s_q = smem;
    threadgroup float* s_acc = smem + p.hd;
    threadgroup float* s_red = smem + 2 * p.hd;

    for (int32_t d = int32_t(tid); d < p.hd; d += int32_t(tg_size)) {
        s_q[d] = q_vec[d];
        s_acc[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int32_t kj = 0; kj < p.K_len; ++kj) {
        device const float* k_vec = k_base + size_t(kj) * size_t(D);
        float dot = 0.0f;
        for (int32_t d = int32_t(tid); d < p.hd; d += int32_t(tg_size)) {
            dot += s_q[d] * k_vec[d];
        }
        s_red[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = s_red[0] * scale;
        if (bias_row) score += bias_row[size_t(kj) * size_t(p.bias_stride_h)];
        if (m_base) score += (1.0f - m_base[kj]) * (-p.inf_val);

        float m_new = max(m_max, score);
        float alpha = (kj == 0) ? 0.0f : exp(m_max - m_new);
        float pv = exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        m_max = m_new;

        device const float* v_vec = v_base + size_t(kj) * size_t(D);
        for (int32_t d = int32_t(tid); d < p.hd; d += int32_t(tg_size)) {
            s_acc[d] = s_acc[d] * alpha + pv * v_vec[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* o_vec = O + size_t(q_global) * size_t(D) + h * p.hd;
    for (int32_t d = int32_t(tid); d < p.hd; d += int32_t(tg_size)) {
        o_vec[d] = s_acc[d] * inv_l;
    }
}

struct PoolDetParams {
    int32_t M;
    int32_t N;
    int32_t D;
};

kernel void boltz_atom_to_token_pool_det_kernel(
    device const float* q_to_a [[buffer(0)]],
    device const int32_t* atom_to_tok [[buffer(1)]],
    device float* a_out [[buffer(2)]],
    constant PoolDetParams& p [[buffer(3)]],
    threadgroup float* s_acc [[threadgroup(0)]],
    uint t_u [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    int32_t t = int32_t(t_u);
    if (t >= p.N) return;

    threadgroup int32_t s_tok[256];
    threadgroup int32_t s_atoms[256];
    threadgroup int32_t s_n_hit;
    threadgroup int32_t s_total_cnt;

    for (int32_t d = int32_t(tid); d < p.D; d += int32_t(tg_size)) s_acc[d] = 0.0f;
    if (tid == 0) s_total_cnt = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t m0 = 0; m0 < p.M; m0 += 256) {
        int32_t m = m0 + int32_t(tid);
        s_tok[tid] = (m < p.M) ? atom_to_tok[m] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            int32_t n_hit = 0;
            int32_t lim = (m0 + 256 <= p.M) ? 256 : (p.M - m0);
            for (int32_t i = 0; i < lim; ++i) {
                if (s_tok[i] == t) s_atoms[n_hit++] = m0 + i;
            }
            s_n_hit = n_hit;
            s_total_cnt += n_hit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t n_hit = s_n_hit;
        for (int32_t k = 0; k < n_hit; ++k) {
            device const float* row = q_to_a + size_t(s_atoms[k]) * size_t(p.D);
            for (int32_t d = int32_t(tid); d < p.D; d += int32_t(tg_size)) {
                s_acc[d] += row[d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv = (s_total_cnt > 0) ? (1.0f / (float(s_total_cnt) + 1e-6f)) : 0.0f;
    device float* out_row = a_out + size_t(t) * size_t(p.D);
    for (int32_t d = int32_t(tid); d < p.D; d += int32_t(tg_size)) {
        out_row[d] = s_acc[d] * inv;
    }
}

struct TokenCondParams {
    int32_t N;
    int32_t D;
    uint32_t flags;  // bit0:method, bit1:modified, bit2:cyclic, bit3:mol_type, bit4:design, bit5:binding, bit6:ss
};

kernel void boltz_add_token_conditionings_kernel(
    device float* s [[buffer(0)]],
    device const int32_t* method_feat [[buffer(1)]],
    device const float* method_w [[buffer(2)]],
    device const int32_t* modified [[buffer(3)]],
    device const float* modified_w [[buffer(4)]],
    device const float* cyclic [[buffer(5)]],
    device const float* cyclic_w [[buffer(6)]],
    device const int32_t* mol_type [[buffer(7)]],
    device const float* mol_type_w [[buffer(8)]],
    device const int32_t* design_mask [[buffer(9)]],
    device const float* design_w [[buffer(10)]],
    device const int32_t* binding_type [[buffer(11)]],
    device const float* binding_w [[buffer(12)]],
    device const int32_t* ss_type [[buffer(13)]],
    device const float* ss_w [[buffer(14)]],
    constant TokenCondParams& p [[buffer(15)]],
    uint idx_u [[thread_position_in_grid]]) {
    size_t idx = size_t(idx_u);
    size_t total = size_t(p.N) * size_t(p.D);
    if (idx >= total) return;
    int32_t d = int32_t(idx % size_t(p.D));
    int32_t n = int32_t(idx / size_t(p.D));

    float acc = s[idx];
    if (p.flags & 1u) {
        int32_t v = method_feat[n];
        if (v >= 0 && v < 12) acc += method_w[size_t(v) * size_t(p.D) + d];
    }
    if (p.flags & 2u) {
        int32_t v = modified[n];
        if (v >= 0 && v < 2) acc += modified_w[size_t(v) * size_t(p.D) + d];
    }
    if (p.flags & 4u) {
        float cyc = min(cyclic[n], 1.0f);
        acc += cyclic_w[d] * cyc;
    }
    if (p.flags & 8u) {
        int32_t v = mol_type[n];
        if (v >= 0 && v < 4) acc += mol_type_w[size_t(v) * size_t(p.D) + d];
    }
    if (p.flags & 16u) {
        int32_t v = design_mask[n];
        if (v >= 0 && v < 2) acc += design_w[size_t(v) * size_t(p.D) + d];
    }
    if (p.flags & 32u) {
        int32_t v = binding_type[n];
        if (v >= 0 && v < 3) acc += binding_w[size_t(v) * size_t(p.D) + d];
    }
    if (p.flags & 64u) {
        int32_t v = ss_type[n];
        if (v >= 0 && v < 4) acc += ss_w[size_t(v) * size_t(p.D) + d];
    }
    s[idx] = acc;
}
