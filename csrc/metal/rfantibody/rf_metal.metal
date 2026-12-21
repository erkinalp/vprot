#include <metal_stdlib>
using namespace metal;

// ============================================================================
// RFantibody Metal Shaders: Zero-DGL SE(3)-Transformer + RoseTTAFold2 + RFdiffusion
// ============================================================================

constant float kRfLnEps = 1e-5f;

// ----------------------------------------------------------------------------
// 1. Generic Elementwise, Activations, LayerNorm & Softmax
// ----------------------------------------------------------------------------

struct BiasActParams {
    uint rows;
    uint cols;
    uint has_bias;
    uint act; // 0=none, 1=relu, 2=sigmoid
};

kernel void rf_add_bias_act_kernel(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.cols;
    if (gid >= total) return;
    float v = x[gid] + (p.has_bias ? bias[gid % p.cols] : 0.0f);
    if (p.act == 1u) v = (v > 0.0f) ? v : 0.0f;
    else if (p.act == 2u) v = 1.0f / (1.0f + exp(-v));
    x[gid] = v;
}

kernel void rf_mul_inplace_kernel(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) a[gid] *= b[gid];
}

kernel void rf_add_inplace_kernel(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) a[gid] += b[gid];
}

kernel void rf_add_gated_inplace_kernel(
    device float* dst [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* val [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] += gate[gid] * val[gid];
}

kernel void rf_relu_inplace_kernel(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n && x[gid] < 0.0f) x[gid] = 0.0f;
}

kernel void rf_add_arrays_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) out[gid] = a[gid] + b[gid];
}

struct LnParams {
    uint rows;
    uint cols;
    float eps;
    uint relu_out;
};

kernel void rf_layernorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (tg_id >= p.rows) return;
    uint cols = p.cols;
    device const float* xr = x + size_t(tg_id) * cols;
    device float* yr = y + size_t(tg_id) * cols;

    threadgroup float smem[32];
    threadgroup float s_mean;
    threadgroup float s_inv_std;
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nwarps = (tg_size + 31u) >> 5u;

    float sum = 0.0f;
    for (uint c = tid; c < cols; c += tg_size) sum += xr[c];
    sum = simd_sum(sum);
    if (lane == 0u) smem[wid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_mean = v / float(cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean;

    float vsum = 0.0f;
    for (uint c = tid; c < cols; c += tg_size) {
        float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0u) smem[wid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_inv_std = rsqrt(v / float(cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_inv_std;

    for (uint c = tid; c < cols; c += tg_size) {
        float val = (xr[c] - mean) * inv_std * w[c] + b[c];
        if (p.relu_out && val < 0.0f) val = 0.0f;
        yr[c] = val;
    }
}

struct SoftmaxParams {
    uint rows;
    uint cols;
};

kernel void rf_softmax_rows_f32_kernel(
    device float* x [[buffer(0)]],
    constant SoftmaxParams& p [[buffer(1)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (tg_id >= p.rows) return;
    uint N = p.cols;
    device float* xr = x + size_t(tg_id) * N;

    threadgroup float smem[32];
    threadgroup float s_gmax;
    threadgroup float s_inv_sum;
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nwarps = (tg_size + 31u) >> 5u;

    float lmax = -FLT_MAX;
    for (uint i = tid; i < N; i += tg_size) lmax = max(lmax, xr[i]);
    lmax = simd_max(lmax);
    if (lane == 0u) smem[wid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : -FLT_MAX;
        v = simd_max(v);
        if (lane == 0u) s_gmax = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_gmax;

    float lsum = 0.0f;
    for (uint i = tid; i < N; i += tg_size) {
        float e = exp(xr[i] - gmax);
        xr[i] = e;
        lsum += e;
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) smem[wid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_inv_sum = 1.0f / v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = s_inv_sum;
    for (uint i = tid; i < N; i += tg_size) xr[i] *= inv_sum;
}

// ----------------------------------------------------------------------------
// 2. Zero-DGL SE(3)-Transformer Kernels
// ----------------------------------------------------------------------------

inline void se3_sh_scalars_f32(
    float x, float y, float z,
    thread float& b00, thread float b01[3], thread float& d0,
    thread float& q1x, thread float& q1y, thread float& q1z,
    thread float& k00, thread float& k11, thread float& k22,
    thread float& k01, thread float& k02, thread float& k12) {
    float r2 = x * x + y * y + z * z;
    float inv_r = (r2 > 0.0f) ? rsqrt(r2) : 0.0f;
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;

    const float kY0 = 0.28209479177387814f;
    const float kY1 = 0.4886025119029199f;
    const float kY2_off = 1.0925484305920792f;
    const float kY2_2 = 0.31539156525252005f;
    const float kY2_4 = 0.5462742152960396f;
    const float kInvSqrt3 = 0.57735026918962576f;
    const float kInvSqrt6 = 0.40824829046386302f;
    const float kC2a = 0.18257418583505541f;
    const float kC2b = 0.31622776601683794f;
    const float kC2c = 0.36514837167011088f;

    float y1x = kY1 * nx, y1y = kY1 * ny, y1z = kY1 * nz;
    float y2_0 = kY2_off * nx * nz;
    float y2_1 = kY2_off * nx * ny;
    float y2_2 = kY2_2 * (2.0f * ny * ny - nx * nx - nz * nz);
    float y2_3 = kY2_off * ny * nz;
    float y2_4 = kY2_4 * (nz * nz - nx * nx);

    b00 = kY0;
    b01[0] = y1x * kInvSqrt3;
    b01[1] = y1y * kInvSqrt3;
    b01[2] = y1z * kInvSqrt3;
    d0 = kY0 * kInvSqrt3;
    q1x = kInvSqrt6 * y1x;
    q1y = kInvSqrt6 * y1y;
    q1z = kInvSqrt6 * y1z;
    k00 = -kC2a * y2_2 - kC2b * y2_4;
    k11 =  kC2c * y2_2;
    k22 = -kC2a * y2_2 + kC2b * y2_4;
    k01 =  kC2b * y2_1;
    k02 =  kC2b * y2_0;
    k12 =  kC2b * y2_3;
}

struct Se3BasisParams {
    uint E;
    uint write_mask; // bit0=in0, bit1=in1, bit2=out0, bit3=out1
};

kernel void se3_compute_basis_deg1_kernel(
    device const float* rel_pos [[buffer(0)]],
    device float* basis_in0 [[buffer(1)]],
    device float* basis_in1 [[buffer(2)]],
    device float* basis_out0 [[buffer(3)]],
    device float* basis_out1 [[buffer(4)]],
    constant Se3BasisParams& p [[buffer(5)]],
    uint e [[thread_position_in_grid]]) {
    if (e >= p.E) return;
    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                       b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    float b11[3][3][3];
    b11[0][0][0] = d0;   b11[0][0][1] = 0.0f; b11[0][0][2] = 0.0f;
    b11[1][0][0] = 0.0f; b11[1][0][1] = d0;   b11[1][0][2] = 0.0f;
    b11[2][0][0] = 0.0f; b11[2][0][1] = 0.0f; b11[2][0][2] = d0;

    b11[0][1][0] = 0.0f; b11[0][1][1] =  q1z; b11[0][1][2] = -q1y;
    b11[1][1][0] = -q1z; b11[1][1][1] = 0.0f; b11[1][1][2] =  q1x;
    b11[2][1][0] =  q1y; b11[2][1][1] = -q1x; b11[2][1][2] = 0.0f;

    b11[0][2][0] = k00; b11[0][2][1] = k01; b11[0][2][2] = k02;
    b11[1][2][0] = k01; b11[1][2][1] = k11; b11[1][2][2] = k12;
    b11[2][2][0] = k02; b11[2][2][1] = k12; b11[2][2][2] = k22;

    if (p.write_mask & 1u) {
        device float* dst = basis_in0 + size_t(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;   dst[2] = 0.0f;   dst[3] = 0.0f;
        dst[4] = 0.0f; dst[5] = b01[0]; dst[6] = b01[1]; dst[7] = b01[2];
    }
    if (p.write_mask & 2u) {
        device float* dst = basis_in1 + size_t(e) * 48;
        for (int l = 0; l < 3; ++l) {
            device float* dl = dst + l * 16;
            dl[0] = b01[l]; dl[1] = 0.0f; dl[2] = 0.0f; dl[3] = 0.0f;
            for (int f = 0; f < 3; ++f) {
                device float* df = dl + (f + 1) * 4;
                df[0] = 0.0f;
                df[1] = b11[l][f][0];
                df[2] = b11[l][f][1];
                df[3] = b11[l][f][2];
            }
        }
    }
    if (p.write_mask & 4u) {
        device float* dst = basis_out0 + size_t(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;
        dst[2] = 0.0f; dst[3] = b01[0];
        dst[4] = 0.0f; dst[5] = b01[1];
        dst[6] = 0.0f; dst[7] = b01[2];
    }
    if (p.write_mask & 8u) {
        device float* dst = basis_out1 + size_t(e) * 48;
        dst[0] = b01[0]; dst[1] = b01[1]; dst[2] = b01[2];
        for (int idx = 3; idx < 12; ++idx) dst[idx] = 0.0f;
        for (int l = 0; l < 3; ++l) {
            device float* dl = dst + (l + 1) * 12;
            dl[0] = 0.0f; dl[1] = 0.0f; dl[2] = 0.0f;
            for (int f = 0; f < 3; ++f) {
                dl[(f + 1) * 3 + 0] = b11[l][f][0];
                dl[(f + 1) * 3 + 1] = b11[l][f][1];
                dl[(f + 1) * 3 + 2] = b11[l][f][2];
            }
        }
    }
}

struct PopulateEdgeParams {
    uint E;
    uint E_dim;
    uint mode; // 0=LIN, 1=ARCSIN, 2=LOG, 3=ZERO
};

kernel void se3_populate_edge_features_kernel(
    device const float* e0 [[buffer(0)]],
    device const float* rel_pos [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PopulateEdgeParams& p [[buffer(3)]],
    uint e [[thread_position_in_grid]]) {
    if (e >= p.E) return;
    device const float* src = e0 + size_t(e) * p.E_dim;
    device float* dst = out + size_t(e) * (p.E_dim + 1);
    for (uint c = 0; c < p.E_dim; ++c) dst[c] = src[c];
    float rx = rel_pos[e * 3 + 0];
    float ry = rel_pos[e * 3 + 1];
    float rz = rel_pos[e * 3 + 2];
    float r = sqrt(rx * rx + ry * ry + rz * rz);
    float rf = 0.0f;
    if (p.mode == 0u) {
        rf = r;
    } else if (p.mode == 1u) {
        float m = max(r, 4.0f) - 4.0f;
        rf = asinh(m) / 3.0f;
    } else if (p.mode == 2u) {
        rf = log(1.0f + r);
    }
    dst[p.E_dim] = rf;
}

struct VersatileConvParams {
    uint E_chunk;
    uint c_in;
    uint c_out;
    uint in_dim;
    uint freq;
    uint out_dim;
    uint accumulate;
};

kernel void se3_versatile_conv_single_deg_kernel(
    device const float* node_feats [[buffer(0)]],
    device const int* src_idx [[buffer(1)]],
    device const float* radial_w [[buffer(2)]],
    device const float* basis [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant VersatileConvParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.E_chunk * p.c_out * p.out_dim;
    if (idx >= total) return;
    uint k = idx % p.out_dim;
    uint eo = idx / p.out_dim;
    uint o = eo % p.c_out;
    uint e = eo / p.c_out;

    int s = src_idx[e];
    device const float* nf = node_feats + size_t(s) * p.c_in * p.in_dim;
    device const float* rw = radial_w + (size_t(e) * p.c_out + o) * (p.c_in * p.freq);
    device const float* bs = basis + size_t(e) * (p.in_dim * p.freq * p.out_dim);

    float b_reg[12];
    for (uint f = 0; f < p.freq; ++f) {
        for (uint l = 0; l < p.in_dim; ++l) {
            b_reg[f * p.in_dim + l] = bs[(l * p.freq + f) * p.out_dim + k];
        }
    }
    float acc = 0.0f;
    for (uint i = 0; i < p.c_in; ++i) {
        device const float* nfi = nf + i * p.in_dim;
        device const float* rwi = rw + i * p.freq;
        for (uint f = 0; f < p.freq; ++f) {
            float bdot = 0.0f;
            for (uint l = 0; l < p.in_dim; ++l) bdot += nfi[l] * b_reg[f * p.in_dim + l];
            acc += rwi[f] * bdot;
        }
    }
    if (p.accumulate) out[idx] += acc;
    else out[idx] = acc;
}

kernel void se3_versatile_conv_fused_in_kernel(
    device const float* h0 [[buffer(0)]],
    device const float* h1 [[buffer(1)]],
    device const int* src_idx [[buffer(2)]],
    device const float* radial_w [[buffer(3)]],
    device const float* basis [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant VersatileConvParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.E_chunk * p.c_out * p.out_dim;
    if (idx >= total) return;
    uint k = idx % p.out_dim;
    uint eo = idx / p.out_dim;
    uint o = eo % p.c_out;
    uint e = eo / p.c_out;

    int s = src_idx[e];
    device const float* h0s = h0 + size_t(s) * p.c_in;
    device const float* h1s = h1 + size_t(s) * p.c_in * 3;
    device const float* rw = radial_w + (size_t(e) * p.c_out + o) * (p.c_in * p.freq);
    device const float* bs = basis + size_t(e) * (4 * p.freq * p.out_dim);

    float b_reg[16];
    for (uint f = 0; f < p.freq; ++f) {
        b_reg[f * 4 + 0] = bs[(0 * p.freq + f) * p.out_dim + k];
        b_reg[f * 4 + 1] = bs[(1 * p.freq + f) * p.out_dim + k];
        b_reg[f * 4 + 2] = bs[(2 * p.freq + f) * p.out_dim + k];
        b_reg[f * 4 + 3] = bs[(3 * p.freq + f) * p.out_dim + k];
    }
    float acc = 0.0f;
    for (uint i = 0; i < p.c_in; ++i) {
        float x0 = h0s[i];
        float x1 = h1s[i * 3 + 0];
        float x2 = h1s[i * 3 + 1];
        float x3 = h1s[i * 3 + 2];
        device const float* rwi = rw + i * p.freq;
        for (uint f = 0; f < p.freq; ++f) {
            float bdot = x0 * b_reg[f * 4 + 0] + x1 * b_reg[f * 4 + 1]
                       + x2 * b_reg[f * 4 + 2] + x3 * b_reg[f * 4 + 3];
            acc += rwi[f] * bdot;
        }
    }
    out[idx] = acc;
}

struct Se3LinearParams {
    uint N;
    uint c_in;
    uint c_out;
    uint dim;
};

kernel void se3_linear_kernel(
    device const float* x [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Se3LinearParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.N * p.c_out * p.dim;
    if (idx >= total) return;
    uint m = idx % p.dim;
    uint no = idx / p.dim;
    uint o = no % p.c_out;
    uint n = no / p.c_out;
    device const float* xn = x + size_t(n) * p.c_in * p.dim;
    device const float* wo = W + size_t(o) * p.c_in;
    float acc = 0.0f;
    for (uint i = 0; i < p.c_in; ++i) acc += wo[i] * xn[i * p.dim + m];
    out[idx] = acc;
}

struct FuseQParams {
    uint N;
    uint C_val;
};

kernel void se3_fuse_q01_kernel(
    device const float* q0 [[buffer(0)]],
    device const float* q1 [[buffer(1)]],
    device float* Q [[buffer(2)]],
    constant FuseQParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.N * p.C_val) return;
    device float* dst = Q + size_t(idx) * 4;
    dst[0] = q0[idx];
    dst[1] = q1[idx * 3 + 0];
    dst[2] = q1[idx * 3 + 1];
    dst[3] = q1[idx * 3 + 2];
}

struct Se3AttnParams {
    uint N;
    uint C_val;
    uint num_heads;
};

kernel void se3_fused_attention_f32_kernel(
    device const float* kv [[buffer(0)]],
    device const float* Q [[buffer(1)]],
    device const int* dst_offsets [[buffer(2)]],
    device const int* dst_edge_ids [[buffer(3)]],
    device float* z0_out [[buffer(4)]],
    device float* z1_out [[buffer(5)]],
    constant Se3AttnParams& p [[buffer(6)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (vh >= p.N * p.num_heads) return;
    uint v = vh / p.num_heads;
    uint h = vh % p.num_heads;
    uint c_per_h = p.C_val / p.num_heads;
    uint d_head = c_per_h * 4;
    float inv_sqrt = rsqrt(float(p.C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;

    device const float* q_ptr = Q + (size_t(v) * p.C_val + h * c_per_h) * 4;
    threadgroup float s_reduce[32];
    threadgroup float s_q[64];
    threadgroup float s_warp[4 * 32];

    if (tid < d_head && d_head <= 64u) s_q[tid] = q_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nwarps = (tg_size + 31u) >> 5u;

    // Pass 1: max
    float lmax = -FLT_MAX;
    for (int idx = start + int(tid); idx < end; idx += int(tg_size)) {
        int e = dst_edge_ids[idx];
        device const float* k_ptr = kv + (size_t(e) * (2 * p.C_val) + p.C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        if (d_head <= 64u) {
            for (uint d = 0; d < d_head; ++d) dot += k_ptr[d] * s_q[d];
        } else {
            for (uint d = 0; d < d_head; ++d) dot += k_ptr[d] * q_ptr[d];
        }
        lmax = max(lmax, dot * inv_sqrt);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_reduce[wid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float val = (lane < nwarps) ? s_reduce[lane] : -FLT_MAX;
        val = simd_max(val);
        if (lane == 0u) s_reduce[0] = (deg > 0) ? val : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_reduce[0];

    if (d_head <= 32u) {
        float lsum = 0.0f;
        float lacc[32];
        for (uint d = 0; d < d_head; ++d) lacc[d] = 0.0f;

        for (int idx = start + int(tid); idx < end; idx += int(tg_size)) {
            int e = dst_edge_ids[idx];
            device const float* kv_e = kv + size_t(e) * (2 * p.C_val) * 4;
            device const float* v_ptr = kv_e + (h * c_per_h) * 4;
            device const float* k_ptr = kv_e + (p.C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (uint d = 0; d < d_head; ++d) dot += k_ptr[d] * s_q[d];
            float w = exp(dot * inv_sqrt - gmax);
            lsum += w;
            for (uint d = 0; d < d_head; ++d) lacc[d] += w * v_ptr[d];
        }
        lsum = simd_sum(lsum);
        if (lane == 0u) s_reduce[wid] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            float val = (lane < nwarps) ? s_reduce[lane] : 0.0f;
            val = simd_sum(val);
            if (lane == 0u) s_reduce[0] = (deg > 0 && val > 0.0f) ? (1.0f / val) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_denom = s_reduce[0];

        for (uint d = 0; d < d_head; ++d) {
            float val = simd_sum(lacc[d]);
            if (lane == 0u) s_warp[wid * 32u + d] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < d_head) {
            float acc = 0.0f;
            for (uint w_i = 0; w_i < nwarps; ++w_i) acc += s_warp[w_i * 32u + tid];
            acc *= inv_denom;
            uint c_local = tid / 4u;
            uint m = tid % 4u;
            uint c_global = h * c_per_h + c_local;
            if (m == 0u) z0_out[v * p.C_val + c_global] = acc;
            else z1_out[(v * p.C_val + c_global) * 3 + (m - 1u)] = acc;
        }
        return;
    }

    // Fallback for d_head > 32
    float lsum = 0.0f;
    for (int idx = start + int(tid); idx < end; idx += int(tg_size)) {
        int e = dst_edge_ids[idx];
        device const float* k_ptr = kv + (size_t(e) * (2 * p.C_val) + p.C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (uint d = 0; d < d_head; ++d) dot += k_ptr[d] * q_ptr[d];
        lsum += exp(dot * inv_sqrt - gmax);
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) s_reduce[wid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float val = (lane < nwarps) ? s_reduce[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) s_reduce[0] = (deg > 0 && val > 0.0f) ? (1.0f / val) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_denom = s_reduce[0];

    for (uint d_out = tid; d_out < d_head; d_out += tg_size) {
        uint c_local = d_out / 4u;
        uint m = d_out % 4u;
        uint c_global = h * c_per_h + c_local;
        float acc = 0.0f;
        for (int idx = start; idx < end; ++idx) {
            int e = dst_edge_ids[idx];
            device const float* kv_e = kv + size_t(e) * (2 * p.C_val) * 4;
            device const float* k_ptr = kv_e + (p.C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (uint d = 0; d < d_head; ++d) dot += k_ptr[d] * q_ptr[d];
            float w = exp(dot * inv_sqrt - gmax) * inv_denom;
            acc += w * kv_e[(h * c_per_h + c_local) * 4 + m];
        }
        if (m == 0u) z0_out[v * p.C_val + c_global] = acc;
        else z1_out[(v * p.C_val + c_global) * 3 + (m - 1u)] = acc;
    }
}

// Fast 1-pass online softmax attention over FP16 kv (d_head <= 32)
kernel void se3_fused_attention_online_f16_kernel(
    device const half* kv [[buffer(0)]],
    device const float* Q [[buffer(1)]],
    device const int* dst_offsets [[buffer(2)]],
    device const int* dst_edge_ids [[buffer(3)]],
    device float* z0_out [[buffer(4)]],
    device float* z1_out [[buffer(5)]],
    constant Se3AttnParams& p [[buffer(6)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (vh >= p.N * p.num_heads) return;
    uint v = vh / p.num_heads;
    uint h = vh % p.num_heads;
    uint c_per_h = p.C_val / p.num_heads;
    uint d_head = c_per_h * 4;
    float inv_sqrt = rsqrt(float(p.C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;

    device const float* q_ptr = Q + (size_t(v) * p.C_val + h * c_per_h) * 4;
    threadgroup float s_reduce[32];
    threadgroup float s_q[32];
    threadgroup float s_warp[4 * 32];

    if (tid < d_head) s_q[tid] = q_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    bool has_val = false;
    float lacc[32];
    for (uint d = 0; d < d_head; ++d) lacc[d] = 0.0f;

    for (int idx = start + int(tid); idx < end; idx += int(tg_size)) {
        int e = dst_edge_ids[idx];
        device const half* kv_e = kv + size_t(e) * (2 * p.C_val) * 4;
        device const half* v_ptr = kv_e + (h * c_per_h) * 4;
        device const half* k_ptr = kv_e + (p.C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (uint d = 0; d < d_head; ++d) dot += float(k_ptr[d]) * s_q[d];
        float score = dot * inv_sqrt;
        if (!has_val) {
            lmax = score;
            lsum = 1.0f;
            for (uint d = 0; d < d_head; ++d) lacc[d] = float(v_ptr[d]);
            has_val = true;
        } else if (score > lmax) {
            float sc = exp(lmax - score);
            lsum = lsum * sc + 1.0f;
            for (uint d = 0; d < d_head; ++d) lacc[d] = lacc[d] * sc + float(v_ptr[d]);
            lmax = score;
        } else {
            float w = exp(score - lmax);
            lsum += w;
            for (uint d = 0; d < d_head; ++d) lacc[d] += w * float(v_ptr[d]);
        }
    }

    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nwarps = (tg_size + 31u) >> 5u;

    float wm = simd_max(has_val ? lmax : -FLT_MAX);
    if (lane == 0u) s_reduce[wid] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float val = (lane < nwarps) ? s_reduce[lane] : -FLT_MAX;
        val = simd_max(val);
        if (lane == 0u) s_reduce[0] = (deg > 0) ? val : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_reduce[0];

    float alpha = has_val ? exp(lmax - gmax) : 0.0f;
    lsum *= alpha;
    for (uint d = 0; d < d_head; ++d) lacc[d] *= alpha;

    float ws = simd_sum(lsum);
    if (lane == 0u) s_reduce[wid] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float val = (lane < nwarps) ? s_reduce[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) s_reduce[0] = (deg > 0 && val > 0.0f) ? (1.0f / val) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_denom = s_reduce[0];

    for (uint d = 0; d < d_head; ++d) {
        float val = simd_sum(lacc[d]);
        if (lane == 0u) s_warp[wid * 32u + d] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < d_head) {
        float acc = 0.0f;
        for (uint w_i = 0; w_i < nwarps; ++w_i) acc += s_warp[w_i * 32u + tid];
        acc *= inv_denom;
        uint c_local = tid / 4u;
        uint m = tid % 4u;
        uint c_global = h * c_per_h + c_local;
        if (m == 0u) z0_out[v * p.C_val + c_global] = acc;
        else z1_out[(v * p.C_val + c_global) * 3 + (m - 1u)] = acc;
    }
}

struct ConcatChParams {
    uint N;
    uint ca;
    uint cb;
    uint dim;
};

kernel void se3_concat_channels_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ConcatChParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    uint ctot = p.ca + p.cb;
    if (idx >= p.N * ctot * p.dim) return;
    uint m = idx % p.dim;
    uint nc = idx / p.dim;
    uint c = nc % ctot;
    uint n = nc / ctot;
    if (c < p.ca) out[idx] = a[(n * p.ca + c) * p.dim + m];
    else out[idx] = b[(n * p.cb + (c - p.ca)) * p.dim + m];
}

struct NormSe3Params {
    uint N;
    uint C_hid;
};

kernel void se3_norm_deg1_kernel(
    device float* h0 [[buffer(0)]],
    device float* h1 [[buffer(1)]],
    device const float* gn_w [[buffer(2)]],
    device const float* gn_b [[buffer(3)]],
    constant NormSe3Params& p [[buffer(4)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (n >= p.N) return;
    uint C_hid = p.C_hid;
    const float kNormClamp = 5.9604644775390625e-8f;
    const float kGnEps = 1e-5f;

    threadgroup float norms0[256];
    threadgroup float norms1[256];
    threadgroup float smem[32];
    threadgroup float s_mean0;
    threadgroup float s_inv0;
    threadgroup float s_mean1;
    threadgroup float s_inv1;

    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nwarps = (tg_size + 31u) >> 5u;

    device float* h0n = h0 + size_t(n) * C_hid;
    device float* h1n = h1 + size_t(n) * C_hid * 3;

    // Group 0
    float sum0 = 0.0f;
    for (uint c = tid; c < C_hid; c += tg_size) {
        float nm = max(fabs(h0n[c]), kNormClamp);
        norms0[c] = nm;
        sum0 += nm;
    }
    sum0 = simd_sum(sum0);
    if (lane == 0u) smem[wid] = sum0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_mean0 = v / float(C_hid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean0 = s_mean0;

    float var0 = 0.0f;
    for (uint c = tid; c < C_hid; c += tg_size) {
        float d = norms0[c] - mean0;
        var0 += d * d;
    }
    var0 = simd_sum(var0);
    if (lane == 0u) smem[wid] = var0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_inv0 = rsqrt(v / float(C_hid) + kGnEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std0 = s_inv0;

    for (uint c = tid; c < C_hid; c += tg_size) {
        float nm = norms0[c];
        float nnm = (nm - mean0) * inv_std0 * gn_w[c] + gn_b[c];
        nnm = (nnm > 0.0f) ? nnm : 0.0f;
        h0n[c] = (h0n[c] / nm) * nnm;
    }

    // Group 1
    float sum1 = 0.0f;
    for (uint c = tid; c < C_hid; c += tg_size) {
        float vx = h1n[c * 3 + 0], vy = h1n[c * 3 + 1], vz = h1n[c * 3 + 2];
        float nm = max(sqrt(vx * vx + vy * vy + vz * vz), kNormClamp);
        norms1[c] = nm;
        sum1 += nm;
    }
    sum1 = simd_sum(sum1);
    if (lane == 0u) smem[wid] = sum1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_mean1 = v / float(C_hid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean1 = s_mean1;

    float var1 = 0.0f;
    for (uint c = tid; c < C_hid; c += tg_size) {
        float d = norms1[c] - mean1;
        var1 += d * d;
    }
    var1 = simd_sum(var1);
    if (lane == 0u) smem[wid] = var1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) s_inv1 = rsqrt(v / float(C_hid) + kGnEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std1 = s_inv1;

    for (uint c = tid; c < C_hid; c += tg_size) {
        float nm = norms1[c];
        float nnm = (nm - mean1) * inv_std1 * gn_w[C_hid + c] + gn_b[C_hid + c];
        nnm = (nnm > 0.0f) ? nnm : 0.0f;
        float sc = nnm / nm;
        h1n[c * 3 + 0] *= sc;
        h1n[c * 3 + 1] *= sc;
        h1n[c * 3 + 2] *= sc;
    }
}

struct PoolSelfParams {
    uint N;
    uint c_out;
    uint dim;
};

kernel void se3_conv_pool_self_kernel(
    device const float* edge_out [[buffer(0)]],
    device const float* self_node_out [[buffer(1)]],
    device const int* dst_offsets [[buffer(2)]],
    device const int* dst_edge_ids [[buffer(3)]],
    device float* node_out [[buffer(4)]],
    constant PoolSelfParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.N * p.c_out * p.dim;
    if (idx >= total) return;
    uint m = idx % p.dim;
    uint vo = idx / p.dim;
    uint o = vo % p.c_out;
    uint v = vo / p.c_out;
    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    float acc = float(end - start) * self_node_out[idx];
    for (int pos = start; pos < end; ++pos) {
        int e = dst_edge_ids[pos];
        acc += edge_out[(size_t(e) * p.c_out + o) * p.dim + m];
    }
    node_out[idx] = acc;
}

kernel void se3_build_full_graph_dst_csr_kernel(
    device int* dst_offsets [[buffer(0)]],
    device int* dst_edge_ids [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint idx_u [[thread_position_in_grid]]) {
    int idx = int(idx_u);
    int deg = (N > 0) ? (N - 1) : 0;
    int E = N * deg;
    if (idx <= N) dst_offsets[idx] = idx * deg;
    if (idx < E) {
        int v = idx / deg;
        int p = idx % deg;
        int i = (p < v) ? p : (p + 1);
        int r = (v < i) ? v : (v - 1);
        dst_edge_ids[idx] = i * deg + r;
    }
}

kernel void se3_count_dst_kernel(
    device const int* dst [[buffer(0)]],
    device atomic_int* counts [[buffer(1)]],
    constant uint& E [[buffer(2)]],
    uint e [[thread_position_in_grid]]) {
    if (e < E) atomic_fetch_add_explicit(&counts[dst[e]], 1, memory_order_relaxed);
}

kernel void se3_exclusive_scan_small_kernel(
    device const int* counts [[buffer(0)]],
    device int* offsets [[buffer(1)]],
    device int* cursors [[buffer(2)]],
    constant int& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) {
        int acc = 0;
        for (int i = 0; i < N; ++i) {
            offsets[i] = acc;
            cursors[i] = acc;
            acc += counts[i];
        }
        offsets[N] = acc;
    }
}

kernel void se3_scatter_dst_edges_kernel(
    device const int* dst [[buffer(0)]],
    device atomic_int* cursors [[buffer(1)]],
    device int* edge_ids [[buffer(2)]],
    constant uint& E [[buffer(3)]],
    uint e [[thread_position_in_grid]]) {
    if (e < E) {
        int v = dst[e];
        int pos = atomic_fetch_add_explicit(&cursors[v], 1, memory_order_relaxed);
        edge_ids[pos] = int(e);
    }
}

// Factorized fast-path kernels (mid == 32)
struct FactorizeParams {
    uint N;
    uint c_in;
    uint c_out;
    uint mid;
};

kernel void se3_factorize_in0_kernel(
    device const float* x0 [[buffer(0)]],
    device const float* w2_in0 [[buffer(1)]],
    device float* T0 [[buffer(2)]],
    constant FactorizeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.N * p.c_out * 2u * p.mid;
    if (idx >= total) return;
    uint m = idx % p.mid;
    uint t = idx / p.mid;
    uint f = t % 2u;
    t /= 2u;
    uint o = t % p.c_out;
    uint s = t / p.c_out;
    device const float* xs = x0 + size_t(s) * p.c_in;
    device const float* wbase = w2_in0 + (size_t(o) * p.c_in * 2u + f) * p.mid + m;
    float acc = 0.0f;
    for (uint i = 0; i < p.c_in; ++i) acc += xs[i] * wbase[size_t(i) * (2u * p.mid)];
    T0[idx] = acc;
}

kernel void se3_factorize_fin0_kernel(
    device const float* h0 [[buffer(0)]],
    device const float* h1 [[buffer(1)]],
    device const float* w2_f0 [[buffer(2)]],
    device float* Tf0 [[buffer(3)]],
    constant FactorizeParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.N * p.c_out * 4u * p.mid;
    if (idx >= total) return;
    uint m = idx % p.mid;
    uint t = idx / p.mid;
    uint pv = t % 4u;
    t /= 4u;
    uint o = t % p.c_out;
    uint s = t / p.c_out;
    uint f = (pv == 0u) ? 0u : 1u;
    device const float* wbase = w2_f0 + (size_t(o) * p.c_in * 2u + f) * p.mid + m;
    float acc = 0.0f;
    if (pv == 0u) {
        device const float* h0s = h0 + size_t(s) * p.c_in;
        for (uint i = 0; i < p.c_in; ++i) acc += h0s[i] * wbase[size_t(i) * (2u * p.mid)];
    } else {
        uint a = pv - 1u;
        device const float* h1s = h1 + size_t(s) * p.c_in * 3u + a;
        for (uint i = 0; i < p.c_in; ++i) acc += h1s[i * 3u] * wbase[size_t(i) * (2u * p.mid)];
    }
    Tf0[idx] = acc;
}

kernel void se3_factorize_fin1_kernel(
    device const float* h0 [[buffer(0)]],
    device const float* h1 [[buffer(1)]],
    device const float* w2_f1 [[buffer(2)]],
    device float* Tf1 [[buffer(3)]],
    constant FactorizeParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.N * p.c_out * 10u * p.mid;
    if (idx >= total) return;
    uint m = idx % p.mid;
    uint t = idx / p.mid;
    uint pv = t % 10u;
    t /= 10u;
    uint o = t % p.c_out;
    uint s = t / p.c_out;
    float acc = 0.0f;
    if (pv == 0u) {
        device const float* h0s = h0 + size_t(s) * p.c_in;
        device const float* wbase = w2_f1 + (size_t(o) * p.c_in * 4u) * p.mid + m;
        for (uint i = 0; i < p.c_in; ++i) acc += h0s[i] * wbase[size_t(i) * (4u * p.mid)];
    } else {
        uint pm = pv - 1u;
        uint l = pm / 3u;
        uint f = (pm % 3u) + 1u;
        device const float* h1s = h1 + size_t(s) * p.c_in * 3u + l;
        device const float* wbase = w2_f1 + (size_t(o) * p.c_in * 4u + f) * p.mid + m;
        for (uint i = 0; i < p.c_in; ++i) acc += h1s[i * 3u] * wbase[size_t(i) * (4u * p.mid)];
    }
    Tf1[idx] = acc;
}

struct FusedKvParams {
    uint E;
    uint c_out;
    uint c_in1;
};

kernel void se3_fused_kv01_simd_kernel(
    device const float* T0 [[buffer(0)]],
    device const float* x1 [[buffer(1)]],
    device const float* w2_in1 [[buffer(2)]],
    device const float* hid0 [[buffer(3)]],
    device const float* hid1 [[buffer(4)]],
    device const int* src_idx [[buffer(5)]],
    device const float* rel_pos [[buffer(6)]],
    device half* kv_out [[buffer(7)]],
    constant FusedKvParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    uint e = tg_id * (tg_size >> 5u) + (tid >> 5u);
    if (e >= p.E) return;
    uint m = tid & 31u;
    int s = src_idx[e];

    float h0_m = hid0[size_t(e) * 32u + m];
    float h1_m = hid1[size_t(e) * 32u + m];

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                       b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    float xb0[4], xb1[4][3], xb2[4][3], xb3[4][3];
    device const float* x1s = x1 + size_t(s) * p.c_in1 * 3u;
    for (uint i = 0; i < p.c_in1; ++i) {
        float vx = x1s[i * 3u + 0], vy = x1s[i * 3u + 1], vz = x1s[i * 3u + 2];
        xb0[i] = vx * b01[0] + vy * b01[1] + vz * b01[2];
        xb1[i][0] = d0 * vx;
        xb1[i][1] = d0 * vy;
        xb1[i][2] = d0 * vz;
        xb2[i][0] = -q1z * vy + q1y * vz;
        xb2[i][1] =  q1z * vx - q1x * vz;
        xb2[i][2] = -q1y * vx + q1x * vy;
        xb3[i][0] = k00 * vx + k01 * vy + k02 * vz;
        xb3[i][1] = k01 * vx + k11 * vy + k12 * vz;
        xb3[i][2] = k02 * vx + k12 * vy + k22 * vz;
    }

    device const float* T0s = T0 + size_t(s) * p.c_out * 64u;
    device half* kve = kv_out + size_t(e) * p.c_out * 4u;

    for (uint o = 0; o < p.c_out; ++o) {
        device const float* t0o = T0s + size_t(o) * 64u;
        float t0_0 = h0_m * t0o[m];
        float t0_1 = h0_m * t0o[32u + m];
        float p0 = t0_0 * b00;
        float p1 = t0_1 * b01[0];
        float p2 = t0_1 * b01[1];
        float p3 = t0_1 * b01[2];

        for (uint i = 0; i < p.c_in1; ++i) {
            device const float* woi = w2_in1 + size_t(o * p.c_in1 + i) * 128u;
            float r0 = h1_m * woi[0u * 32u + m];
            float r1 = h1_m * woi[1u * 32u + m];
            float r2 = h1_m * woi[2u * 32u + m];
            float r3 = h1_m * woi[3u * 32u + m];
            p0 += r0 * xb0[i];
            p1 += r1 * xb1[i][0] + r2 * xb2[i][0] + r3 * xb3[i][0];
            p2 += r1 * xb1[i][1] + r2 * xb2[i][1] + r3 * xb3[i][1];
            p3 += r1 * xb1[i][2] + r2 * xb2[i][2] + r3 * xb3[i][2];
        }
        p0 = simd_sum(p0);
        p1 = simd_sum(p1);
        p2 = simd_sum(p2);
        p3 = simd_sum(p3);
        if (m == 0u) {
            kve[o * 4u + 0u] = half(p0);
            kve[o * 4u + 1u] = half(p1);
            kve[o * 4u + 2u] = half(p2);
            kve[o * 4u + 3u] = half(p3);
        }
    }
}

struct FusedFinConvParams {
    uint E;
    uint l0_out;
    uint l1_out;
};

kernel void se3_fused_fin_conv_simd_kernel(
    device const float* Tf0 [[buffer(0)]],
    device const float* Tf1 [[buffer(1)]],
    device const float* hid0 [[buffer(2)]],
    device const float* hid1 [[buffer(3)]],
    device const int* src_idx [[buffer(4)]],
    device const float* rel_pos [[buffer(5)]],
    device float* eout0 [[buffer(6)]],
    device float* eout1 [[buffer(7)]],
    constant FusedFinConvParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    uint e = tg_id * (tg_size >> 5u) + (tid >> 5u);
    if (e >= p.E) return;
    uint m = tid & 31u;
    int s = src_idx[e];

    float h0_m = hid0[size_t(e) * 32u + m];
    float h1_m = hid1[size_t(e) * 32u + m];

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                       b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    device const float* Tf0s = Tf0 + size_t(s) * p.l0_out * 128u;
    device float* dst0 = eout0 + size_t(e) * p.l0_out;
    for (uint o = 0; o < p.l0_out; ++o) {
        device const float* tf = Tf0s + size_t(o) * 128u;
        float pv = h0_m * (tf[0u * 32u + m] * b00
                         + tf[1u * 32u + m] * b01[0]
                         + tf[2u * 32u + m] * b01[1]
                         + tf[3u * 32u + m] * b01[2]);
        pv = simd_sum(pv);
        if (m == 0u) dst0[o] = pv;
    }

    device const float* Tf1s = Tf1 + size_t(s) * p.l1_out * 320u;
    device float* dst1 = eout1 + size_t(e) * p.l1_out * 3u;
    for (uint o = 0; o < p.l1_out; ++o) {
        device const float* tf = Tf1s + size_t(o) * 320u;
        float t0  = tf[0u * 32u + m];
        float t10 = tf[1u * 32u + m], t11 = tf[2u * 32u + m], t12 = tf[3u * 32u + m];
        float t20 = tf[4u * 32u + m], t21 = tf[5u * 32u + m], t22 = tf[6u * 32u + m];
        float t30 = tf[7u * 32u + m], t31 = tf[8u * 32u + m], t32 = tf[9u * 32u + m];
        float p0 = h1_m * (t0 * b01[0] + t10 * d0 - t21 * q1z + t31 * q1y + t12 * k00 + t22 * k01 + t32 * k02);
        float p1 = h1_m * (t0 * b01[1] + t20 * d0 + t11 * q1z - t31 * q1x + t12 * k01 + t22 * k11 + t32 * k12);
        float p2 = h1_m * (t0 * b01[2] + t30 * d0 - t11 * q1y + t21 * q1x + t12 * k02 + t22 * k12 + t32 * k22);
        p0 = simd_sum(p0);
        p1 = simd_sum(p1);
        p2 = simd_sum(p2);
        if (m == 0u) {
            dst1[o * 3u + 0u] = p0;
            dst1[o * 3u + 1u] = p1;
            dst1[o * 3u + 2u] = p2;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Shared RF2 / RFdiffusion Geometry, RBF, Rigids, Permutes & Graph Builders
// ----------------------------------------------------------------------------

struct GetCbParams {
    uint L;
    uint stride_atoms;
};

kernel void rf_get_cb_kernel(
    device const float* xyz [[buffer(0)]],
    device float* cb [[buffer(1)]],
    constant GetCbParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.L) return;
    device const float* base = xyz + size_t(i) * p.stride_atoms * 3u;
    float nx = base[0], ny = base[1], nz = base[2];
    float cax = base[3], cay = base[4], caz = base[5];
    float cx = base[6], cy = base[7], cz = base[8];
    float bx = cax - nx, by = cay - ny, bz = caz - nz;
    float cxv = cx - cax, cyv = cy - cay, czv = cz - caz;
    float ax = by * czv - bz * cyv;
    float ay = bz * cxv - bx * czv;
    float az = bx * cyv - by * cxv;
    cb[i * 3u + 0u] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cxv + cax;
    cb[i * 3u + 1u] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cyv + cay;
    cb[i * 3u + 2u] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * czv + caz;
}

struct RbfParams {
    uint L;
    uint atom_stride;
    uint atom_offset;
    uint D_count;
    float D_min;
    float D_max;
    float D_sigma;
    uint has_mask;
    uint has_pos;
};

kernel void rf_pairwise_rbf_kernel(
    device const float* xyz [[buffer(0)]],
    device const float* mask_2d [[buffer(1)]],
    device const int* idx [[buffer(2)]],
    device const float* pos_emb [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant RbfParams& p [[buffer(5)]],
    uint pair_idx [[thread_position_in_grid]]) {
    uint LL = p.L * p.L;
    if (pair_idx >= LL) return;
    uint i = pair_idx / p.L;
    uint j = pair_idx % p.L;

    device const float* pi = xyz + (size_t(i) * p.atom_stride + p.atom_offset) * 3u;
    device const float* pj = xyz + (size_t(j) * p.atom_stride + p.atom_offset) * 3u;
    float dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrt(dx * dx + dy * dy + dz * dz);

    float m = p.has_mask ? mask_2d[pair_idx] : 1.0f;
    float step = (p.D_count > 1u) ? (p.D_max - p.D_min) / float(p.D_count - 1u) : 0.0f;
    float inv_sigma = 1.0f / p.D_sigma;

    int bin = 0;
    if (p.has_pos) {
        int sep = idx[j] - idx[i];
        bin = clamp(sep + 32, 0, 64);
    }
    device float* dst = out + size_t(pair_idx) * p.D_count;
    for (uint k = 0; k < p.D_count; ++k) {
        float mu = p.D_min + step * float(k);
        float z = (d - mu) * inv_sigma;
        float val = m * exp(-z * z);
        if (p.has_pos) val += pos_emb[uint(bin) * p.D_count + k];
        dst[k] = val;
    }
}

kernel void rf_pairwise_rbf_seqsep_kernel(
    device const float* xyz [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RbfParams& p [[buffer(3)]],
    uint pair_idx [[thread_position_in_grid]]) {
    uint LL = p.L * p.L;
    if (pair_idx >= LL) return;
    uint i = pair_idx / p.L;
    uint j = pair_idx % p.L;

    device const float* pi = xyz + (size_t(i) * p.atom_stride + p.atom_offset) * 3u;
    device const float* pj = xyz + (size_t(j) * p.atom_stride + p.atom_offset) * 3u;
    float dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
    float d = (i == j) ? 0.0f : sqrt(dx * dx + dy * dy + dz * dz);

    float step = (p.D_count > 1u) ? (p.D_max - p.D_min) / float(p.D_count - 1u) : 0.0f;
    float inv_sigma = 1.0f / p.D_sigma;
    device float* dst = out + size_t(pair_idx) * (p.D_count + 1u);
    for (uint k = 0; k < p.D_count; ++k) {
        float mu = p.D_min + step * float(k);
        float z = (d - mu) * inv_sigma;
        dst[k] = exp(-z * z);
    }
    int sep = idx[j] - idx[i];
    dst[p.D_count] = (sep == 1) ? 1.0f : ((sep == -1) ? -1.0f : 0.0f);
}

kernel void rf_apply_rigid_bb_kernel(
    device const float* R [[buffer(0)]],
    device const float* T [[buffer(1)]],
    device const float* xyz_in [[buffer(2)]],
    device float* xyz_out [[buffer(3)]],
    constant uint& L [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device const float* Ri = R + i * 9u;
    device const float* Ti = T + i * 3u;
    device const float* xi = xyz_in + i * 9u;
    device float* xo = xyz_out + i * 9u;
    for (uint a = 0; a < 3u; ++a) {
        float x = xi[a * 3u + 0u], y = xi[a * 3u + 1u], z = xi[a * 3u + 2u];
        xo[a * 3u + 0u] = Ri[0] * x + Ri[1] * y + Ri[2] * z + Ti[0];
        xo[a * 3u + 1u] = Ri[3] * x + Ri[4] * y + Ri[5] * z + Ti[1];
        xo[a * 3u + 2u] = Ri[6] * x + Ri[7] * y + Ri[8] * z + Ti[2];
    }
}

struct UpdateRigidParams {
    uint L;
    float trans_scale;
    float rot_scale;
    uint has_motif_mask;
};

kernel void rf_update_rigid_from_se3_kernel(
    device const float* shift_l1 [[buffer(0)]],
    device const uchar* motif_mask [[buffer(1)]],
    device float* R_inout [[buffer(2)]],
    device float* T_inout [[buffer(3)]],
    constant UpdateRigidParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.L) return;
    if (p.has_motif_mask && motif_mask[i]) return;
    device const float* s = shift_l1 + i * 6u;
    float tx = s[0] * p.trans_scale, ty = s[1] * p.trans_scale, tz = s[2] * p.trans_scale;
    float rx = s[3] * p.rot_scale,   ry = s[4] * p.rot_scale,   rz = s[5] * p.rot_scale;

    float inv_norm = rsqrt(1.0f + rx * rx + ry * ry + rz * rz);
    float qa = inv_norm, qb = rx * inv_norm, qc = ry * inv_norm, qd = rz * inv_norm;

    float dR[9];
    dR[0] = qa * qa + qb * qb - qc * qc - qd * qd;
    dR[1] = 2.0f * (qb * qc - qa * qd);
    dR[2] = 2.0f * (qb * qd + qa * qc);
    dR[3] = 2.0f * (qb * qc + qa * qd);
    dR[4] = qa * qa - qb * qb + qc * qc - qd * qd;
    dR[5] = 2.0f * (qc * qd - qa * qb);
    dR[6] = 2.0f * (qb * qd - qa * qc);
    dR[7] = 2.0f * (qc * qd + qa * qb);
    dR[8] = qa * qa - qb * qb - qc * qc + qd * qd;

    device float* Ri = R_inout + i * 9u;
    float oldR[9];
    for (int k = 0; k < 9; ++k) oldR[k] = Ri[k];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Ri[r * 3 + c] = dR[r * 3 + 0] * oldR[0 * 3 + c]
                          + dR[r * 3 + 1] * oldR[1 * 3 + c]
                          + dR[r * 3 + 2] * oldR[2 * 3 + c];
        }
    }
    device float* Ti = T_inout + i * 3u;
    Ti[0] += tx; Ti[1] += ty; Ti[2] += tz;
}

struct PairDimParams {
    uint L;
    uint C;
};

kernel void rf_transpose_pair_ij_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    uint total = p.L * p.L * p.C;
    if (idx >= total) return;
    uint c = idx % p.C;
    uint pr = idx / p.C;
    uint i = pr / p.L;
    uint j = pr % p.L;
    dst[(size_t(j) * p.L + i) * p.C + c] = src[idx];
}

kernel void rf_add_bias_to_hll_kernel(
    device float* attn_hll [[buffer(0)]],
    device const float* bias_llh [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]], // L, C=H
    uint idx [[thread_position_in_grid]]) {
    uint total = p.C * p.L * p.L;
    if (idx >= total) return;
    uint j = idx % p.L;
    uint hi = idx / p.L;
    uint i = hi % p.L;
    uint h = hi / p.L;
    attn_hll[idx] += bias_llh[(size_t(i) * p.L + j) * p.C + h];
}

struct Perm3Params {
    uint A; // L or N
    uint B; // H or L
    uint C; // D or H
    uint D; // unused or D
};

kernel void rf_permute_lhd_to_hld_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Perm3Params& p [[buffer(2)]], // A=L, B=H, C=D
    uint idx [[thread_position_in_grid]]) {
    uint total = p.A * p.B * p.C;
    if (idx >= total) return;
    uint d = idx % p.C;
    uint lh = idx / p.C;
    uint h = lh % p.B;
    uint l = lh / p.B;
    dst[(h * p.A + l) * p.C + d] = src[idx];
}

kernel void rf_permute_hld_to_lhd_gated_kernel(
    device const float* src_hld [[buffer(0)]],
    device const float* gate_lhd [[buffer(1)]],
    device float* dst_lhd [[buffer(2)]],
    constant Perm3Params& p [[buffer(3)]], // A=L, B=H, C=D
    uint idx [[thread_position_in_grid]]) {
    uint total = p.A * p.B * p.C;
    if (idx >= total) return;
    uint d = idx % p.C;
    uint lh = idx / p.C;
    uint h = lh % p.B;
    uint l = lh / p.B;
    dst_lhd[idx] = src_hld[(h * p.A + l) * p.C + d] * gate_lhd[idx];
}

kernel void rf_permute_nlhd_to_hlnd_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Perm3Params& p [[buffer(2)]], // A=N, B=L, C=H, D=D
    uint idx [[thread_position_in_grid]]) {
    uint total = p.A * p.B * p.C * p.D;
    if (idx >= total) return;
    uint d = idx % p.D;
    uint rem = idx / p.D;
    uint h = rem % p.C;
    rem /= p.C;
    uint l = rem % p.B;
    uint n = rem / p.B;
    dst[(((size_t(h) * p.B + l) * p.A + n) * p.D) + d] = src[idx];
}

// Convert out_hlnd [H, L_i, N, D] -> dst [N, L_i, H, D] * gate [N, L_i, H*D] (RF2, transpose_out_ni=false)
kernel void rf_permute_hlnd_to_nlhd_gated_kernel(
    device const float* src_hlnd [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant Perm3Params& p [[buffer(3)]], // A=N, B=L, C=H, D=D
    uint idx [[thread_position_in_grid]]) {
    uint total = p.A * p.B * p.C * p.D;
    if (idx >= total) return;
    uint d = idx % p.D;
    uint rem = idx / p.D;
    uint h = rem % p.C;
    rem /= p.C;
    uint l = rem % p.B;
    uint n = rem / p.B;
    dst[idx] = src_hlnd[(((size_t(h) * p.B + l) * p.A + n) * p.D) + d] * gate[idx];
}

// Convert out_hlnd [H, L_i, N, D] -> dst [L_i, N, H, D] * gate [L_i, N, H*D] (RFdiff, transpose_out_ni=true)
kernel void rf_permute_hlnd_to_lnhd_gated_kernel(
    device const float* src_hlnd [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant Perm3Params& p [[buffer(3)]], // A=N, B=L, C=H, D=D
    uint idx [[thread_position_in_grid]]) {
    uint total = p.B * p.A * p.C * p.D;
    if (idx >= total) return;
    uint d = idx % p.D;
    uint rem = idx / p.D;
    uint h = rem % p.C;
    rem /= p.C;
    uint n = rem % p.A;
    uint l = rem / p.A;
    dst[idx] = src_hlnd[(((size_t(h) * p.B + l) * p.A + n) * p.D) + d] * gate[idx];
}

kernel void rf_permute_lld_to_dll_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    uint LL = p.L * p.L;
    uint total = LL * p.C;
    if (idx >= total) return;
    uint d = idx % p.C;
    uint pr = idx / p.C;
    dst[size_t(d) * LL + pr] = src[idx];
}

kernel void rf_permute_dll_to_lld_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PairDimParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    uint LL = p.L * p.L;
    uint total = LL * p.C;
    if (idx >= total) return;
    uint d = idx % p.C;
    uint pr = idx / p.C;
    dst[idx] = src[size_t(d) * LL + pr];
}

kernel void rf_outer_product_ll_kernel(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]], // L, C=Dh
    uint idx [[thread_position_in_grid]]) {
    uint Dh2 = p.C * p.C;
    uint total = p.L * p.L * Dh2;
    if (idx >= total) return;
    uint ab = idx % Dh2;
    uint a = ab / p.C;
    uint b = ab % p.C;
    uint pr = idx / Dh2;
    uint i = pr / p.L;
    uint j = pr % p.L;
    out[idx] = left[i * p.C + a] * right[j * p.C + b];
}

kernel void rf_broadcast_v_gated_kernel(
    device const float* V [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Perm3Params& p [[buffer(3)]], // A=L, B=H, C=D
    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.A * p.B * p.C) return;
    uint d = idx % p.C;
    uint l = idx / (p.B * p.C);
    out[idx] = V[l * p.C + d] * gate[idx];
}

struct FullGraphParams {
    uint L;
    uint atom_stride;
    uint atom_offset;
    uint E_dim;
};

kernel void rf_build_full_graph_edges_kernel(
    device const float* xyz [[buffer(0)]],
    device const float* pair_e [[buffer(1)]],
    device int* src_out [[buffer(2)]],
    device int* dst_out [[buffer(3)]],
    device float* rel_pos_out [[buffer(4)]],
    device float* edge_feat_out [[buffer(5)]],
    constant FullGraphParams& p [[buffer(6)]],
    uint e [[thread_position_in_grid]]) {
    uint E = p.L * (p.L - 1u);
    if (e >= E) return;
    uint i = e / (p.L - 1u);
    uint r = e % (p.L - 1u);
    uint j = (r < i) ? r : (r + 1u);
    src_out[e] = int(i);
    dst_out[e] = int(j);
    device const float* pi = xyz + (size_t(i) * p.atom_stride + p.atom_offset) * 3u;
    device const float* pj = xyz + (size_t(j) * p.atom_stride + p.atom_offset) * 3u;
    rel_pos_out[e * 3u + 0u] = pj[0] - pi[0];
    rel_pos_out[e * 3u + 1u] = pj[1] - pi[1];
    rel_pos_out[e * 3u + 2u] = pj[2] - pi[2];
    device const float* ef_src = pair_e + (size_t(i) * p.L + j) * p.E_dim;
    device float* ef_dst = edge_feat_out + size_t(e) * p.E_dim;
    for (uint c = 0; c < p.E_dim; ++c) ef_dst[c] = ef_src[c];
}

struct TopKAdjParams {
    uint L;
    uint atom_stride;
    uint atom_offset;
    int top_k;
    int kmin;
};

kernel void rf_compute_topk_adj_kernel(
    device const float* xyz [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device float* D_work [[buffer(2)]],
    device uchar* adj [[buffer(3)]],
    constant TopKAdjParams& p [[buffer(4)]],
    uint i [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (i >= p.L) return;
    int L = int(p.L);
    int eff_k = (p.top_k <= 0 || p.top_k >= L - 1) ? (L - 1) : p.top_k;

    device const float* pi = xyz + (size_t(i) * p.atom_stride + p.atom_offset) * 3u;
    float xi = pi[0], yi = pi[1], zi = pi[2];
    int idxi = idx[i];
    device float* row = D_work + size_t(i) * p.L;
    device uchar* arow = adj + size_t(i) * p.L;

    for (uint j = tid; j < p.L; j += tg_size) {
        if (i == j) {
            row[j] = 1e9f;
            arow[j] = 0;
        } else {
            device const float* pj = xyz + (size_t(j) * p.atom_stride + p.atom_offset) * 3u;
            float dx = xi - pj[0], dy = yi - pj[1], dz = zi - pj[2];
            int sep = abs(idx[j] - idxi);
            row[j] = sqrt(dx * dx + dy * dy + dz * dz) + float(sep) * 1e-6f;
            arow[j] = (sep < p.kmin) ? 1 : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (eff_k == L - 1) {
        for (uint j = tid; j < p.L; j += tg_size) {
            if (i != j) arow[j] = 1;
        }
        return;
    }

    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    for (int k = 0; k < eff_k; ++k) {
        float bv = FLT_MAX;
        int bj = L;
        for (uint j = tid; j < p.L; j += tg_size) {
            float v = row[j];
            if (v < bv || (v == bv && int(j) < bj)) {
                bv = v;
                bj = int(j);
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bj;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                if (s_val[tid + s] < s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            int chosen = s_idx[0];
            if (chosen < L) {
                arow[chosen] = 1;
                row[chosen] = FLT_MAX;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void rf_count_adj_rows_kernel(
    device const uchar* adj [[buffer(0)]],
    device int* row_counts [[buffer(1)]],
    constant uint& L [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device const uchar* arow = adj + size_t(i) * L;
    int cnt = 0;
    for (uint j = 0; j < L; ++j) cnt += int(arow[j]);
    row_counts[i] = cnt;
}

kernel void rf_fill_topk_edges_kernel(
    device const uchar* adj [[buffer(0)]],
    device const int* row_offsets [[buffer(1)]],
    device const float* xyz [[buffer(2)]],
    device const float* pair_e [[buffer(3)]],
    device int* src_out [[buffer(4)]],
    device int* dst_out [[buffer(5)]],
    device float* rel_pos_out [[buffer(6)]],
    device float* edge_feat_out [[buffer(7)]],
    constant PairDimParams& p [[buffer(8)]], // L, C=E_dim
    uint i [[thread_position_in_grid]]) {
    if (i >= p.L) return;
    int pos = row_offsets[i];
    device const uchar* arow = adj + size_t(i) * p.L;
    device const float* pi = xyz + i * 9u + 3u;
    for (uint j = 0; j < p.L; ++j) {
        if (!arow[j]) continue;
        src_out[pos] = int(i);
        dst_out[pos] = int(j);
        device const float* pj = xyz + j * 9u + 3u;
        rel_pos_out[pos * 3 + 0] = pj[0] - pi[0];
        rel_pos_out[pos * 3 + 1] = pj[1] - pi[1];
        rel_pos_out[pos * 3 + 2] = pj[2] - pi[2];
        device const float* ef_src = pair_e + (size_t(i) * p.L + j) * p.C;
        device float* ef_dst = edge_feat_out + size_t(pos) * p.C;
        for (uint c = 0; c < p.C; ++c) ef_dst[c] = ef_src[c];
        ++pos;
    }
}

// ----------------------------------------------------------------------------
// 4. RF2-specific Kernels
// ----------------------------------------------------------------------------

kernel void rf2_add_seq_emb_kernel(
    device float* msa [[buffer(0)]],
    device const int* seq [[buffer(1)]],
    device const float* emb_q [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]], // L, C=D
    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.L * p.C) return;
    uint i = idx / p.C;
    uint c = idx % p.C;
    msa[idx] += emb_q[uint(seq[i]) * p.C + c];
}

kernel void rf2_init_pair_emb_kernel(
    device const int* seq [[buffer(0)]],
    device const int* res_idx [[buffer(1)]],
    device const float* emb_left [[buffer(2)]],
    device const float* emb_right [[buffer(3)]],
    device const float* pos_emb [[buffer(4)]],
    device float* pair_out [[buffer(5)]],
    constant PairDimParams& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.L * p.L * p.C) return;
    uint c = idx % p.C;
    uint pr = idx / p.C;
    uint i = pr / p.L;
    uint j = pr % p.L;
    int bin = clamp(res_idx[j] - res_idx[i] + 32, 0, 64);
    pair_out[idx] = emb_left[uint(seq[j]) * p.C + c]
                  + emb_right[uint(seq[i]) * p.C + c]
                  + pos_emb[uint(bin) * p.C + c];
}

kernel void rf2_lookup_emb_kernel(
    device const int* seq [[buffer(0)]],
    device const float* emb [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant PairDimParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.L * p.C) return;
    uint i = idx / p.C;
    uint c = idx % p.C;
    out[idx] = emb[uint(seq[i]) * p.C + c];
}

struct ConcatPair2DParams {
    uint L;
    uint d_pair;
    uint d_1d;
};

kernel void rf_concat_pair_1d_1d_kernel(
    device const float* pair_in [[buffer(0)]],
    device const float* feat_1d [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ConcatPair2DParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    uint out_dim = p.d_pair + 2u * p.d_1d;
    if (idx >= p.L * p.L * out_dim) return;
    uint c = idx % out_dim;
    uint pr = idx / out_dim;
    uint i = pr / p.L;
    uint j = pr % p.L;
    if (c < p.d_pair) out[idx] = pair_in[size_t(pr) * p.d_pair + c];
    else if (c < p.d_pair + p.d_1d) out[idx] = feat_1d[i * p.d_1d + (c - p.d_pair)];
    else out[idx] = feat_1d[j * p.d_1d + (c - p.d_pair - p.d_1d)];
}

struct ConcatLastDimParams {
    uint rows;
    uint da;
    uint db;
};

kernel void rf_concat_last_dim_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ConcatLastDimParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    uint D = p.da + p.db;
    if (idx >= p.rows * D) return;
    uint r = idx / D;
    uint c = idx % D;
    out[idx] = (c < p.da) ? a[size_t(r) * p.da + c] : b[size_t(r) * p.db + (c - p.da)];
}

kernel void rf_init_rigid_from_bb_kernel(
    device const float* xyz_prev [[buffer(0)]],
    device float* R_out [[buffer(1)]],
    device float* T_out [[buffer(2)]],
    device float* xyz_centered [[buffer(3)]],
    constant uint& L [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device float* R = R_out + i * 9u;
    R[0] = 1; R[1] = 0; R[2] = 0;
    R[3] = 0; R[4] = 1; R[5] = 0;
    R[6] = 0; R[7] = 0; R[8] = 1;
    device const float* xp = xyz_prev + i * 9u;
    float cax = xp[3], cay = xp[4], caz = xp[5];
    T_out[i * 3u + 0u] = cax;
    T_out[i * 3u + 1u] = cay;
    T_out[i * 3u + 2u] = caz;
    device float* xc = xyz_centered + i * 9u;
    for (uint a = 0; a < 3u; ++a) {
        xc[a * 3u + 0u] = xp[a * 3u + 0u] - cax;
        xc[a * 3u + 1u] = xp[a * 3u + 1u] - cay;
        xc[a * 3u + 2u] = xp[a * 3u + 2u] - caz;
    }
}

kernel void rf2_extract_l1_kernel(
    device const float* xyz [[buffer(0)]],
    device float* l1_out [[buffer(1)]],
    constant uint& L [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device const float* x = xyz + i * 9u;
    float cax = x[3], cay = x[4], caz = x[5];
    device float* o = l1_out + i * 6u;
    o[0] = x[0] - cax; o[1] = x[1] - cay; o[2] = x[2] - caz;
    o[3] = x[6] - cax; o[4] = x[7] - cay; o[5] = x[8] - caz;
}

kernel void rf2_idealize_bb_kernel(
    device const int* seq [[buffer(0)]],
    device const float* xyz_in [[buffer(1)]],
    device float* xyz_out [[buffer(2)]],
    constant uint& L [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    const float eps = 1e-8f;
    const float costgt = -0.3615972101688385f;
    device const float* xi = xyz_in + i * 9u;
    float nx = xi[0], ny = xi[1], nz = xi[2];
    float cax = xi[3], cay = xi[4], caz = xi[5];
    float cx = xi[6], cy = xi[7], cz = xi[8];

    float v1x = cx - cax, v1y = cy - cay, v1z = cz - caz;
    float v2x = nx - cax, v2y = ny - cay, v2z = nz - caz;

    float n1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z) + eps;
    float e1x = v1x / n1, e1y = v1y / n1, e1z = v1z / n1;
    float dot12 = e1x * v2x + e1y * v2y + e1z * v2z;
    float u2x = v2x - dot12 * e1x, u2y = v2y - dot12 * e1y, u2z = v2z - dot12 * e1z;
    float n2 = sqrt(u2x * u2x + u2y * u2y + u2z * u2z) + eps;
    float e2x = u2x / n2, e2y = u2y / n2, e2z = u2z / n2;

    float nv2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z) + eps;
    float v2nx = v2x / nv2, v2ny = v2y / nv2, v2nz = v2z / nv2;
    float cosref = clamp(e1x * v2nx + e1y * v2ny + e1z * v2nz, -1.0f, 1.0f);
    float cos2del = clamp(cosref * costgt + sqrt((1.0f - cosref * cosref) * (1.0f - costgt * costgt) + eps), -1.0f, 1.0f);
    float cosdel = sqrt(0.5f * (1.0f + cos2del) + eps);
    float sgn = (costgt - cosref > 0.0f) ? 1.0f : ((costgt - cosref < 0.0f) ? -1.0f : 0.0f);
    float sindel = sgn * sqrt(1.0f - 0.5f * (1.0f + cos2del) + eps);

    float r00 = e1x * cosdel + e2x * sindel, r01 = -e1x * sindel + e2x * cosdel;
    float r10 = e1y * cosdel + e2y * sindel, r11 = -e1y * sindel + e2y * cosdel;
    float r20 = e1z * cosdel + e2z * sindel, r21 = -e1z * sindel + e2z * cosdel;

    const float Nx = -0.5272f, Ny = 1.3593f;
    float Cx = (seq[i] == 10) ? 1.525f : 1.5233f;

    device float* xo = xyz_out + i * 9u;
    xo[0] = r00 * Nx + r01 * Ny + cax;
    xo[1] = r10 * Nx + r11 * Ny + cay;
    xo[2] = r20 * Nx + r21 * Ny + caz;
    xo[3] = cax; xo[4] = cay; xo[5] = caz;
    xo[6] = r00 * Cx + cax;
    xo[7] = r10 * Cx + cay;
    xo[8] = r20 * Cx + caz;
}

// ----------------------------------------------------------------------------
// 5. RFdiffusion-specific Kernels
// ----------------------------------------------------------------------------

kernel void rfdiff_init_pair_kernel(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device const int* idx [[buffer(2)]],
    device const float* pos_emb [[buffer(3)]],
    device float* pair_out [[buffer(4)]],
    constant PairDimParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.L * p.L * p.C) return;
    uint c = tid % p.C;
    uint pr = tid / p.C;
    uint i = pr / p.L;
    uint j = pr % p.L;
    int bin = clamp(idx[j] - idx[i] + 32, 0, 64);
    pair_out[tid] = left[j * p.C + c] + right[i * p.C + c] + pos_emb[uint(bin) * p.C + c];
}

kernel void rfdiff_extract_l1_kernel(
    device const float* xyz [[buffer(0)]],
    device float* l1_out [[buffer(1)]],
    constant uint& L [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device const float* x = xyz + i * 9u;
    float cax = x[3], cay = x[4], caz = x[5];
    device float* o = l1_out + i * 9u;
    o[0] = x[0] - cax; o[1] = x[1] - cay; o[2] = x[2] - caz;
    o[3] = 0.0f;       o[4] = 0.0f;       o[5] = 0.0f;
    o[6] = x[6] - cax; o[7] = x[7] - cay; o[8] = x[8] - caz;
}

kernel void rfdiff_plddt_kernel(
    device const float* logits [[buffer(0)]],
    device float* plddt_out [[buffer(1)]],
    constant uint& L [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= L) return;
    device const float* r = logits + i * 50u;
    float mx = r[0];
    for (int b = 1; b < 50; ++b) mx = max(mx, r[b]);
    float s = 0.0f, acc = 0.0f;
    for (int b = 0; b < 50; ++b) {
        float e = exp(r[b] - mx);
        s += e;
        float bin = 0.02f + 0.98f * (float(b) / 49.0f);
        acc += e * bin;
    }
    plddt_out[i] = acc / s;
}

inline float dev_dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

inline float dev_dih(float ax, float ay, float az,
                     float bx, float by, float bz,
                     float cx, float cy, float cz,
                     float dx, float dy, float dz) {
    float b0x = ax - bx, b0y = ay - by, b0z = az - bz;
    float b1x = cx - bx, b1y = cy - by, b1z = cz - bz;
    float b2x = dx - cx, b2y = dy - cy, b2z = dz - cz;
    float n1 = sqrt(b1x * b1x + b1y * b1y + b1z * b1z) + 1e-8f;
    b1x /= n1; b1y /= n1; b1z /= n1;
    float d01 = dev_dot3(b0x, b0y, b0z, b1x, b1y, b1z);
    float d21 = dev_dot3(b2x, b2y, b2z, b1x, b1y, b1z);
    float vx = b0x - d01 * b1x, vy = b0y - d01 * b1y, vz = b0z - d01 * b1z;
    float wx = b2x - d21 * b1x, wy = b2y - d21 * b1y, wz = b2z - d21 * b1z;
    float x = dev_dot3(vx, vy, vz, wx, wy, wz);
    float crx = b1y * vz - b1z * vy;
    float cry = b1z * vx - b1x * vz;
    float crz = b1x * vy - b1y * vx;
    float y = dev_dot3(crx, cry, crz, wx, wy, wz);
    return atan2(y, x);
}

inline float dev_ang(float ax, float ay, float az,
                     float bx, float by, float bz,
                     float cx, float cy, float cz) {
    float vx = ax - bx, vy = ay - by, vz = az - bz;
    float wx = cx - bx, wy = cy - by, wz = cz - bz;
    float nv = sqrt(vx * vx + vy * vy + vz * vz) + 1e-8f;
    float nw = sqrt(wx * wx + wy * wy + wz * wz) + 1e-8f;
    float cs = clamp(dev_dot3(vx / nv, vy / nv, vz / nv, wx / nw, wy / nw, wz / nw), -1.0f, 1.0f);
    return acos(cs);
}

kernel void rfdiff_xyz_to_t2d_45_kernel(
    device const float* xyz [[buffer(0)]],
    device const float* cb [[buffer(1)]],
    device float* t2d [[buffer(2)]],
    constant uint& L [[buffer(3)]],
    uint p [[thread_position_in_grid]]) {
    if (p >= L * L) return;
    uint i = p / L;
    uint j = p % L;
    device float* out = t2d + size_t(p) * 45u;
    for (int c = 0; c < 45; ++c) out[c] = 0.0f;

    float cbi_x = cb[i * 3u + 0u], cbi_y = cb[i * 3u + 1u], cbi_z = cb[i * 3u + 2u];
    float cbj_x = cb[j * 3u + 0u], cbj_y = cb[j * 3u + 1u], cbj_z = cb[j * 3u + 2u];
    float dx = cbi_x - cbj_x, dy = cbi_y - cbj_y, dz = cbi_z - cbj_z;
    float d = (i == j) ? 999.9f : sqrt(dx * dx + dy * dy + dz * dz);
    if (isnan(d) || d >= 20.0f) d = 999.9f;

    int bin = 36;
    if (d < 20.0f) {
        for (int k = 0; k < 36; ++k) {
            if (d <= 2.5f + 0.5f * float(k)) { bin = k; break; }
        }
    }
    out[bin] = 1.0f;

    if (d < 20.0f) {
        device const float* xi = xyz + i * 9u;
        device const float* xj = xyz + j * 9u;
        float omega = dev_dih(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z, xj[3], xj[4], xj[5]);
        float theta = dev_dih(xi[0], xi[1], xi[2], xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        float phi = dev_ang(xi[3], xi[4], xi[5], cbi_x, cbi_y, cbi_z, cbj_x, cbj_y, cbj_z);
        out[37] = isnan(omega) ? 0.0f : sin(omega);
        out[38] = isnan(theta) ? 0.0f : sin(theta);
        out[39] = isnan(phi)   ? 0.0f : sin(phi);
        out[40] = isnan(omega) ? 0.0f : cos(omega);
        out[41] = isnan(theta) ? 0.0f : cos(theta);
        out[42] = isnan(phi)   ? 0.0f : cos(phi);
    }
    out[43] = 1.0f;
    out[44] = 0.0f;
}

kernel void rfdiff_apply_correct_selfcond_kernel(
    device float* t2d [[buffer(0)]],
    device const float* t2d_true [[buffer(1)]],
    device const uchar* cmask2d [[buffer(2)]],
    constant uint& L [[buffer(3)]],
    uint p [[thread_position_in_grid]]) {
    if (p >= L * L) return;
    device float* dst = t2d + size_t(p) * 45u;
    if (cmask2d[p]) {
        device const float* src = t2d_true + size_t(p) * 45u;
        for (int c = 0; c < 45; ++c) dst[c] = src[c];
    } else {
        dst[43] = 0.0f;
        dst[44] = 1.0f;
    }
}
