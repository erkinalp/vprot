#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Native Metal AlphaFold 2 Forward + Frozen-Weight Backward Kernels
// - 100% FP32 arithmetic on Apple Silicon unified memory (zero atomic floats!)
// - Dedicated threadgroup broadcast scalars (zero smem[0] WAR race hazards)
// - Exact mix64 counter-hash dropout matching colabfold-cuda/grad/af2.cuh
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Elementwise & Masking Utilities
// ----------------------------------------------------------------------------

struct NParams {
    uint64_t n;
    float a;
    int32_t flag;
    int32_t pad;
};

kernel void af2_add_inplace(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    dst[tid] += src[tid];
}

kernel void af2_add3(
    device float* out [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant NParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    out[tid] = a[tid] + b[tid];
}

kernel void af2_scale_inplace(
    device float* x [[buffer(0)]],
    constant NParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    x[tid] *= p.a;
}

kernel void af2_fill_const(
    device float* x [[buffer(0)]],
    constant NParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    x[tid] = p.a;
}

kernel void af2_sigmoid_inplace(
    device float* x [[buffer(0)]],
    constant NParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    x[tid] = 1.0f / (1.0f + exp(-x[tid]));
}

kernel void af2_mul_out(
    device float* y [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant NParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    y[tid] = a[tid] * b[tid];
}

kernel void af2_relu_out(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    y[tid] = fmax(x[tid], 0.0f);
}

kernel void af2_relu_out_f16(
    device half* y16 [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    float v = fmax(x[tid], 0.0f);
    y16[tid] = half(clamp(v, -65504.0f, 65504.0f));
}

kernel void af2_cast_f32_to_f16(
    device const float* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    y[tid] = half(clamp(x[tid], -65504.0f, 65504.0f));
}

kernel void af2_relu_bwd_inplace(
    device float* d [[buffer(0)]],
    device const float* pre [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    if (pre[tid] <= 0.0f) d[tid] = 0.0f;
}

kernel void af2_gate_bwd(
    device const float* dy [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* sig [[buffer(2)]],
    device float* da [[buffer(3)]],
    device float* dpre [[buffer(4)]],
    constant NParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    float s = sig[tid];
    float g = dy[tid];
    if (p.flag != 0) da[tid] = g * s;
    dpre[tid] = g * a[tid] * s * (1.0f - s);
}

struct RowColParams {
    uint64_t rows;
    int32_t C;
    int32_t ld;
    int32_t flag;
    int32_t pad;
};

kernel void af2_bias_add(
    device float* y [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    y[tid] += b[(uint64_t)tid % (uint64_t)p.C];
}

kernel void af2_row_mask_inplace(
    device float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    x[tid] *= mask[(uint64_t)tid / (uint64_t)p.C];
}

kernel void af2_div_rows(
    device float* x [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device float* into [[buffer(2)]],
    constant RowColParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    float v = x[tid] / norm[(uint64_t)tid / (uint64_t)p.C];
    if (p.flag != 0) into[tid] += v;
    else x[tid] = v;
}

kernel void af2_pair_mask(
    device const float* seqMask [[buffer(0)]],
    device float* pairMask [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    int L = p.C;
    uint64_t total = (uint64_t)L * (uint64_t)L;
    if ((uint64_t)tid >= total) return;
    int i = (int)((uint64_t)tid / (uint64_t)L);
    int j = (int)((uint64_t)tid % (uint64_t)L);
    pairMask[tid] = seqMask[i] * seqMask[j];
}

kernel void af2_atom37_mask(
    device const int32_t* aatype [[buffer(0)]],
    device const float* seqMask [[buffer(1)]],
    device const float* table37 [[buffer(2)]],
    device float* outMask [[buffer(3)]],
    constant RowColParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    int L = p.C;
    uint64_t total = (uint64_t)L * 37ull;
    if ((uint64_t)tid >= total) return;
    int i = (int)((uint64_t)tid / 37ull);
    int a = (int)((uint64_t)tid % 37ull);
    int aa = clamp(aatype[i], 0, 20);
    outMask[tid] = table37[aa * 37 + a] * seqMask[i];
}

kernel void af2_sym_out(
    device const float* h [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant RowColParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    int L = p.ld;
    int C = p.C;
    uint64_t total = (uint64_t)L * (uint64_t)L * (uint64_t)C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)C);
    uint64_t ij = (uint64_t)tid / (uint64_t)C;
    int i = (int)(ij / (uint64_t)L);
    int j = (int)(ij % (uint64_t)L);
    out[tid] = h[tid] + h[((uint64_t)j * (uint64_t)L + (uint64_t)i) * (uint64_t)C + (uint64_t)c];
}

struct MaskBiasParams {
    uint64_t LL;
    int32_t H;
    int32_t batch;
};

kernel void af2_add_mask_bias(
    device float* nb [[buffer(0)]],
    device const float* pairMask [[buffer(1)]],
    constant MaskBiasParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t perH = (uint64_t)p.H * p.LL;
    uint64_t total = (uint64_t)p.batch * perH;
    if ((uint64_t)tid >= total) return;
    uint64_t bat = (uint64_t)tid / perH;
    nb[tid] += 1e9f * (pairMask[bat * p.LL + ((uint64_t)tid % p.LL)] - 1.0f);
}

// ----------------------------------------------------------------------------
// 2. LayerNorm Forward & Frozen-Weight Backward (Zero WAR race, Zero atomics)
// ----------------------------------------------------------------------------

struct LnParams {
    uint64_t rows;
    int32_t C;
    float eps;
    int32_t has_g;
    int32_t has_b;
    int32_t accumulate;
    int32_t pad;
};

kernel void af2_ln_fwd(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean [[buffer(4)]],
    device float* rstd [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device float* yr = y + r * (uint64_t)C;

    threadgroup float sg_sum[4];
    threadgroup float s_mu;
    threadgroup float s_rs;

    float s = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) s += xr[c];
    s = simd_sum(s);
    if (lane == 0) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_mu = tot / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = s_mu;

    float v = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float d = xr[c] - mu;
        v += d * d;
    }
    v = simd_sum(v);
    if (lane == 0) sg_sum[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        float rs = rsqrt(tot / (float)C + p.eps);
        s_rs = rs;
        mean[r] = mu;
        rstd[r] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = s_rs;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float gv = p.has_g ? g[c] : 1.0f;
        float bv = p.has_b ? b[c] : 0.0f;
        yr[c] = (xr[c] - mu) * rs * gv + bv;
    }
}

// Single-output FP16 LayerNorm for nosave forward passes (50% write bandwidth, zero dual writes!)
kernel void af2_ln_fwd_f16(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* y16 [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device half* yr16 = y16 + r * (uint64_t)C;

    threadgroup float sg_sum[4];
    threadgroup float s_mu;
    threadgroup float s_rs;

    float s = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) s += xr[c];
    s = simd_sum(s);
    if (lane == 0) sg_sum[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_mu = tot / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = s_mu;

    float v = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float d = xr[c] - mu;
        v += d * d;
    }
    v = simd_sum(v);
    if (lane == 0) sg_sum[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += sg_sum[k];
        s_rs = rsqrt(tot / (float)C + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = s_rs;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float gv = p.has_g ? g[c] : 1.0f;
        float bv = p.has_b ? b[c] : 0.0f;
        float outv = (xr[c] - mu) * rs * gv + bv;
        yr16[c] = half(clamp(outv, -65504.0f, 65504.0f));
    }
}

kernel void af2_ln_bwd_dx(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant LnParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t r = (uint64_t)gid;
    if (r >= p.rows) return;
    int C = p.C;
    device const float* xr = x + r * (uint64_t)C;
    device const float* dr = dy + r * (uint64_t)C;
    device float* ox = dx + r * (uint64_t)C;

    float mu = mean[r];
    float rs = rstd[r];

    threadgroup float sg1[4];
    threadgroup float sg2[4];
    threadgroup float s_s1;
    threadgroup float s_s2;

    float s1 = 0.0f;
    float s2 = 0.0f;
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (p.has_g ? g[c] : 1.0f);
        s1 += dh;
        s2 += dh * xh;
    }
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0) { sg1[sg_id] = s1; sg2[sg_id] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float t1 = 0.0f, t2 = 0.0f;
        for (uint k = 0; k < n_sg; ++k) { t1 += sg1[k]; t2 += sg2[k]; }
        s_s1 = t1 / (float)C;
        s_s2 = t2 / (float)C;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = s_s1;
    float m2 = s_s2;

    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float xh = (xr[c] - mu) * rs;
        float dh = dr[c] * (p.has_g ? g[c] : 1.0f);
        float v = rs * (dh - m1 - xh * m2);
        ox[c] = p.accumulate ? (ox[c] + v) : v;
    }
}

// ----------------------------------------------------------------------------
// 3. Permutes, Swaps, Head Packing, Triangle & OPM Layouts
// ----------------------------------------------------------------------------

struct SwapParams {
    int32_t batch;
    int32_t A;
    int32_t B;
    int32_t C;
    int32_t accumulate;
    int32_t has_base;
};

kernel void af2_swap01_batch(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* base [[buffer(2)]],
    constant SwapParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t per = (uint64_t)p.A * (uint64_t)p.B;
    uint64_t total = (uint64_t)p.batch * per * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t row = (uint64_t)tid / (uint64_t)p.C;
    uint64_t bat = row / per;
    uint64_t rem = row % per;
    int b = (int)(rem % (uint64_t)p.B);
    int a = (int)(rem / (uint64_t)p.B);
    uint64_t o = (bat * per + (uint64_t)b * (uint64_t)p.A + (uint64_t)a) * (uint64_t)p.C + (uint64_t)c;
    float v = in[tid];
    if (p.has_base) out[o] = base[o] + v;
    else if (p.accumulate) out[o] += v;
    else out[o] = v;
}

struct TransposeParams {
    int32_t batch;
    int32_t R;
    int32_t C;
    int32_t pad;
};

kernel void af2_transpose_batch(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t per = (uint64_t)p.R * (uint64_t)p.C;
    uint64_t total = (uint64_t)p.batch * per;
    if ((uint64_t)tid >= total) return;
    uint64_t bat = (uint64_t)tid / per;
    uint64_t rem = (uint64_t)tid % per;
    int c = (int)(rem % (uint64_t)p.C);
    int r = (int)(rem / (uint64_t)p.C);
    out[bat * per + (uint64_t)c * (uint64_t)p.R + (uint64_t)r] = in[tid];
}

struct HeadsParams {
    int32_t B;
    int32_t Q;
    int32_t H;
    int32_t D;
    int32_t ld;
    int32_t accumulate;
    float scale;
    int32_t pad;
};

kernel void af2_to_heads(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.B * (uint64_t)p.Q * (uint64_t)p.H * (uint64_t)p.D;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)p.D);
    uint64_t r = (uint64_t)tid / (uint64_t)p.D;
    int h = (int)(r % (uint64_t)p.H); r /= (uint64_t)p.H;
    int q = (int)(r % (uint64_t)p.Q);
    int b = (int)(r / (uint64_t)p.Q);
    out[(((uint64_t)b * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.D + (uint64_t)d] =
        in[((uint64_t)b * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.ld + (uint64_t)h * (uint64_t)p.D + (uint64_t)d];
}

kernel void af2_to_heads_f16(
    device const float* in [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant HeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.B * (uint64_t)p.Q * (uint64_t)p.H * (uint64_t)p.D;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)p.D);
    uint64_t r = (uint64_t)tid / (uint64_t)p.D;
    int h = (int)(r % (uint64_t)p.H); r /= (uint64_t)p.H;
    int q = (int)(r % (uint64_t)p.Q);
    int b = (int)(r / (uint64_t)p.Q);
    float v = in[((uint64_t)b * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.ld + (uint64_t)h * (uint64_t)p.D + (uint64_t)d];
    out[(((uint64_t)b * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.D + (uint64_t)d] =
        half(clamp(v, -65504.0f, 65504.0f));
}

kernel void af2_from_heads(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant HeadsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.B * (uint64_t)p.Q * (uint64_t)p.H * (uint64_t)p.D;
    if ((uint64_t)tid >= total) return;
    int d = (int)((uint64_t)tid % (uint64_t)p.D);
    uint64_t r = (uint64_t)tid / (uint64_t)p.D;
    int h = (int)(r % (uint64_t)p.H); r /= (uint64_t)p.H;
    int q = (int)(r % (uint64_t)p.Q);
    int b = (int)(r / (uint64_t)p.Q);
    float v = in[(((uint64_t)b * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.D + (uint64_t)d] * p.scale;
    uint64_t idx = ((uint64_t)b * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)p.ld + (uint64_t)h * (uint64_t)p.D + (uint64_t)d;
    out[idx] = p.accumulate ? (out[idx] + v) : v;
}

// TriMul channel split/merge for arbitrary batch >= 1:
// A_out[bat, ci, r] = proj[bat*pr1 + r, ci] * gate[bat*pr1 + r, ci]
// B_out[bat, ci, r] = proj[bat*pr1 + r, I + ci] * gate[bat*pr1 + r, I + ci]
struct TriChanParams {
    uint64_t pr1;
    int32_t batch;
    int32_t I;
    int32_t has_mask;
    int32_t pad;
};

// 32x32 coalesced tiled transposes for TriMul (zero uncoalesced stride-L^2 transactions)
kernel void af2_tri_split_ab_tiled(
    device const float* proj [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* A_out [[buffer(2)]],
    device float* B_out [[buffer(3)]],
    constant TriChanParams& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    threadgroup float tile[32][33];
    int I = p.I;
    int I2 = 2 * I;
    uint64_t pr1 = p.pr1;
    uint64_t bat = (uint64_t)gid.z;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        float v = 0.0f;
        if (r < pr1 && c < I2) {
            uint64_t idx = (bat * pr1 + r) * (uint64_t)I2 + (uint64_t)c;
            v = proj[idx] * gate[idx];
        }
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        if (c < I2 && r < pr1) {
            float v = tile[lid.x][lid.y + k];
            if (c < I) A_out[(bat * (uint64_t)I + (uint64_t)c) * pr1 + r] = v;
            else B_out[(bat * (uint64_t)I + (uint64_t)(c - I)) * pr1 + r] = v;
        }
    }
}

// Single-output FP16 fused sigmoid(gate) * mask * proj -> tiled A16/B16 (50% memory traffic, fuses mask+sigmoid+mul+transpose!)
kernel void af2_tri_split_ab_tiled_f16(
    device const float* proj [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device half* A16_out [[buffer(3)]],
    device half* B16_out [[buffer(4)]],
    constant TriChanParams& p [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    threadgroup half tile[32][33];
    int I = p.I;
    int I2 = 2 * I;
    uint64_t pr1 = p.pr1;
    uint64_t bat = (uint64_t)gid.z;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        half hv = half(0.0f);
        if (r < pr1 && c < I2) {
            uint64_t gr = bat * pr1 + r;
            uint64_t idx = gr * (uint64_t)I2 + (uint64_t)c;
            float m = p.has_mask ? mask[gr] : 1.0f;
            float g = 1.0f / (1.0f + exp(-gate[idx]));
            float v = proj[idx] * m * g;
            hv = half(clamp(v, -65504.0f, 65504.0f));
        }
        tile[lid.y + k][lid.x] = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        if (c < I2 && r < pr1) {
            half hv = tile[lid.x][lid.y + k];
            if (c < I) A16_out[(bat * (uint64_t)I + (uint64_t)c) * pr1 + r] = hv;
            else B16_out[(bat * (uint64_t)I + (uint64_t)(c - I)) * pr1 + r] = hv;
        }
    }
}

kernel void af2_tri_merge_center_tiled(
    device const float* ccm [[buffer(0)]],
    device float* center [[buffer(1)]],
    constant TriChanParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    threadgroup float tile[32][33];
    int I = p.I;
    uint64_t pr1 = p.pr1;
    uint64_t bat = (uint64_t)gid.z;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        float v = 0.0f;
        if (c < I && r < pr1) v = ccm[(bat * (uint64_t)I + (uint64_t)c) * pr1 + r];
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        if (r < pr1 && c < I) {
            center[(bat * pr1 + r) * (uint64_t)I + (uint64_t)c] = tile[lid.x][lid.y + k];
        }
    }
}

kernel void af2_tri_split_dcenter_tiled(
    device const float* dcenter [[buffer(0)]],
    device float* dccm [[buffer(1)]],
    constant TriChanParams& p [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    threadgroup float tile[32][33];
    int I = p.I;
    uint64_t pr1 = p.pr1;
    uint64_t bat = (uint64_t)gid.z;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        float v = 0.0f;
        if (r < pr1 && c < I) v = dcenter[(bat * pr1 + r) * (uint64_t)I + (uint64_t)c];
        tile[lid.y + k][lid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        if (c < I && r < pr1) {
            dccm[(bat * (uint64_t)I + (uint64_t)c) * pr1 + r] = tile[lid.x][lid.y + k];
        }
    }
}

kernel void af2_tri_merge_gate_bwd_tiled(
    device const float* dA [[buffer(0)]],
    device const float* dB [[buffer(1)]],
    device const float* proj [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* mask [[buffer(4)]],
    device float* dproj [[buffer(5)]],
    device float* dgp [[buffer(6)]],
    constant TriChanParams& p [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    threadgroup float tile[32][33];
    int I = p.I;
    int I2 = 2 * I;
    uint64_t pr1 = p.pr1;
    uint64_t bat = (uint64_t)gid.z;
    int c0 = (int)gid.x * 32;
    uint64_t r0 = (uint64_t)gid.y * 32ull;

    for (int k = 0; k < 32; k += 8) {
        int c = c0 + (int)(lid.y + k);
        uint64_t r = r0 + (uint64_t)lid.x;
        float d = 0.0f;
        if (c < I2 && r < pr1) {
            if (c < I) d = dA[(bat * (uint64_t)I + (uint64_t)c) * pr1 + r];
            else d = dB[(bat * (uint64_t)I + (uint64_t)(c - I)) * pr1 + r];
        }
        tile[lid.y + k][lid.x] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < 32; k += 8) {
        uint64_t r = r0 + (uint64_t)(lid.y + k);
        int c = c0 + (int)lid.x;
        if (r < pr1 && c < I2) {
            uint64_t gr = bat * pr1 + r;
            uint64_t idx = gr * (uint64_t)I2 + (uint64_t)c;
            float d = tile[lid.x][lid.y + k];
            float sg = gate[idx];
            float m = p.has_mask ? mask[gr] : 1.0f;
            dproj[idx] = d * sg * m;
            dgp[idx] = d * proj[idx] * sg * (1.0f - sg);
        }
    }
}

// OPM helpers
struct OpmParams {
    int32_t batch;
    int32_t S;
    int32_t L;
    int32_t O;
    int32_t Cz;
    int32_t back;
};

kernel void af2_opm_transpose_wo(
    device const float* wo [[buffer(0)]],
    device float* wt [[buffer(1)]],
    constant OpmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.O * (uint64_t)p.O * (uint64_t)p.Cz;
    if ((uint64_t)tid >= total) return;
    int z = (int)((uint64_t)tid % (uint64_t)p.Cz);
    uint64_t r = (uint64_t)tid / (uint64_t)p.Cz;
    int e = (int)(r % (uint64_t)p.O);
    int c = (int)(r / (uint64_t)p.O);
    wt[((uint64_t)e * (uint64_t)p.O + (uint64_t)c) * (uint64_t)p.Cz + (uint64_t)z] = wo[tid];
}

// U [batch, S, L, O, Cz] <-> T [batch, S, O, L, Cz]
kernel void af2_opm_permute_u(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant OpmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t per = (uint64_t)p.S * (uint64_t)p.L * (uint64_t)p.O * (uint64_t)p.Cz;
    uint64_t total = (uint64_t)p.batch * per;
    if ((uint64_t)tid >= total) return;
    uint64_t bat = (uint64_t)tid / per;
    uint64_t loc = (uint64_t)tid % per;
    int z = (int)(loc % (uint64_t)p.Cz);
    uint64_t r = loc / (uint64_t)p.Cz;
    int c = (int)(r % (uint64_t)p.O); r /= (uint64_t)p.O;
    int j = (int)(r % (uint64_t)p.L);
    int s = (int)(r / (uint64_t)p.L);
    uint64_t q = bat * per + (((uint64_t)s * (uint64_t)p.O + (uint64_t)c) * (uint64_t)p.L + (uint64_t)j) * (uint64_t)p.Cz + (uint64_t)z;
    if (p.back) dst[tid] = src[q];
    else dst[q] = src[tid];
}

kernel void af2_opm_norm_batch(
    device const float* mask [[buffer(0)]],
    device float* norm [[buffer(1)]],
    constant OpmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t pr1 = (uint64_t)p.L * (uint64_t)p.L;
    uint64_t total = (uint64_t)p.batch * pr1;
    if ((uint64_t)tid >= total) return;
    uint64_t bat = (uint64_t)tid / pr1;
    uint64_t rem = (uint64_t)tid % pr1;
    int i = (int)(rem / (uint64_t)p.L);
    int j = (int)(rem % (uint64_t)p.L);
    device const float* mb = mask + bat * (uint64_t)p.S * (uint64_t)p.L;
    float s = 0.0f;
    for (int a = 0; a < p.S; ++a) s += mb[(uint64_t)a * (uint64_t)p.L + (uint64_t)i] * mb[(uint64_t)a * (uint64_t)p.L + (uint64_t)j];
    norm[tid] = p.back ? fmax(s, 1.0f) : (1e-3f + s);
}

kernel void af2_outer_to_pair(
    device const float* o2 [[buffer(0)]],
    device float* op [[buffer(1)]],
    constant OpmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.L * (uint64_t)p.O * (uint64_t)p.O;
    if ((uint64_t)tid >= total) return;
    int e = (int)((uint64_t)tid % (uint64_t)p.O);
    uint64_t r = (uint64_t)tid / (uint64_t)p.O;
    int c = (int)(r % (uint64_t)p.O); r /= (uint64_t)p.O;
    int j = (int)(r % (uint64_t)p.L);
    int i = (int)(r / (uint64_t)p.L);
    uint64_t q = (((uint64_t)i * (uint64_t)p.O + (uint64_t)c) * (uint64_t)p.L + (uint64_t)j) * (uint64_t)p.O + (uint64_t)e;
    if (p.back) op[q] = o2[tid];
    else op[tid] = o2[q];
}

// ----------------------------------------------------------------------------
// 4. Attention Gating & SDPA Softmax Forward/Backward (Zero atomics!)
// ----------------------------------------------------------------------------

struct GateLdParams {
    uint64_t rows;
    int32_t HD;
    int32_t ld;
    int32_t off;
    int32_t pad;
};

kernel void af2_gate_fwd_ld(
    device float* qkvg [[buffer(0)]],
    device const float* bg [[buffer(1)]],
    constant GateLdParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.HD;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.HD;
    int c = (int)((uint64_t)tid % (uint64_t)p.HD);
    uint64_t idx = r * (uint64_t)p.ld + (uint64_t)p.off + (uint64_t)c;
    float v = qkvg[idx] + bg[c];
    qkvg[idx] = 1.0f / (1.0f + exp(-v));
}

kernel void af2_gate_mul_ld(
    device float* og [[buffer(0)]],
    device const float* o [[buffer(1)]],
    device const float* qkvg [[buffer(2)]],
    constant GateLdParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.HD;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.HD;
    int c = (int)((uint64_t)tid % (uint64_t)p.HD);
    og[tid] = o[tid] * qkvg[r * (uint64_t)p.ld + (uint64_t)p.off + (uint64_t)c];
}

// Fuses sigmoid(gate + bg) * o -> half og16 in 1 pass for nosave forward!
kernel void af2_gate_mul_ld_f16(
    device half* og16 [[buffer(0)]],
    device const float* o [[buffer(1)]],
    device const float* qkvg [[buffer(2)]],
    device const float* bg [[buffer(3)]],
    constant GateLdParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.HD;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.HD;
    int c = (int)((uint64_t)tid % (uint64_t)p.HD);
    float g = 1.0f / (1.0f + exp(-(qkvg[r * (uint64_t)p.ld + (uint64_t)p.off + (uint64_t)c] + bg[c])));
    float v = o[tid] * g;
    og16[tid] = half(clamp(v, -65504.0f, 65504.0f));
}

kernel void af2_gate_bwd_ld(
    device const float* dog [[buffer(0)]],
    device const float* o [[buffer(1)]],
    device const float* qkvg [[buffer(2)]],
    device float* dO [[buffer(3)]],
    device float* dqkvg [[buffer(4)]],
    constant GateLdParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.HD;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / (uint64_t)p.HD;
    int c = (int)((uint64_t)tid % (uint64_t)p.HD);
    uint64_t gi = r * (uint64_t)p.ld + (uint64_t)p.off + (uint64_t)c;
    float s = qkvg[gi];
    float g = dog[tid];
    dO[tid] = g * s;
    dqkvg[gi] = g * o[tid] * s * (1.0f - s);
}

struct PackRolesParams {
    int32_t C;
    int32_t HD;
    int32_t roles;
    int32_t pad;
};

kernel void af2_pack_roles(
    device float* W [[buffer(0)]],
    device const float* w0 [[buffer(1)]],
    device const float* w1 [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* w3 [[buffer(4)]],
    constant PackRolesParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.C * (uint64_t)p.roles * (uint64_t)p.HD;
    if ((uint64_t)tid >= total) return;
    int j = (int)((uint64_t)tid % (uint64_t)p.HD);
    uint64_t r = (uint64_t)tid / (uint64_t)p.HD;
    int role = (int)(r % (uint64_t)p.roles);
    int c = (int)(r / (uint64_t)p.roles);
    uint64_t src_idx = (uint64_t)c * (uint64_t)p.HD + (uint64_t)j;
    float v = 0.0f;
    if (role == 0) v = w0[src_idx];
    else if (role == 1) v = w1[src_idx];
    else if (role == 2) v = w2[src_idx];
    else v = w3[src_idx];
    W[tid] = v;
}

struct SdpaParams {
    int32_t nb;
    int32_t b0;
    int32_t H;
    int32_t Q;
    int32_t K;
    int32_t has_mask;
    int32_t has_bias;
    int32_t bdiv;    // group = b / bdiv (>= 1)
    int32_t num_groups;
    int32_t clip;
};

kernel void af2_sdpa_softmax_bias(
    device float* S [[buffer(0)]],
    device const float* keyMask [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    constant SdpaParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t row = (uint64_t)gid;
    uint64_t total_rows = (uint64_t)p.nb * (uint64_t)p.H * (uint64_t)p.Q;
    if (row >= total_rows) return;
    int q = (int)(row % (uint64_t)p.Q);
    int h = (int)((row / (uint64_t)p.Q) % (uint64_t)p.H);
    int b = p.b0 + (int)(row / ((uint64_t)p.Q * (uint64_t)p.H));
    int K = p.K;

    device float* s = S + row * (uint64_t)K;
    device const float* m = p.has_mask ? (keyMask + (uint64_t)b * (uint64_t)K) : nullptr;
    int grp = (p.bdiv > 0) ? (b / p.bdiv) : 0;
    uint64_t boff = (((uint64_t)grp * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)K;
    device const float* nb = p.has_bias ? (bias + boff) : nullptr;

    threadgroup float sg_buf[4];
    threadgroup float s_mx;
    threadgroup float s_inv;

    float mx = -INFINITY;
    for (int k = (int)lid; k < K; k += (int)tg_size) {
        float v = s[k];
        if (m) v += 1e9f * (m[k] - 1.0f);
        if (nb) v += nb[k];
        if (p.clip) v = clamp(v, -1e8f, 1e8f);
        s[k] = v;
        mx = fmax(mx, v);
    }
    mx = simd_max(mx);
    if (lane == 0) sg_buf[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float gm = sg_buf[0];
        for (uint j = 1; j < n_sg; ++j) gm = fmax(gm, sg_buf[j]);
        s_mx = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = s_mx;

    float sum = 0.0f;
    for (int k = (int)lid; k < K; k += (int)tg_size) {
        float e = exp(s[k] - gmx);
        s[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) sg_buf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint j = 0; j < n_sg; ++j) tot += sg_buf[j];
        s_inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;

    for (int k = (int)lid; k < K; k += (int)tg_size) s[k] *= inv;
}

kernel void af2_sdpa_softmax_bias_f16(
    device float* S [[buffer(0)]],
    device half* S16 [[buffer(1)]],
    device const float* keyMask [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t row = (uint64_t)gid;
    uint64_t total_rows = (uint64_t)p.nb * (uint64_t)p.H * (uint64_t)p.Q;
    if (row >= total_rows) return;
    int q = (int)(row % (uint64_t)p.Q);
    int h = (int)((row / (uint64_t)p.Q) % (uint64_t)p.H);
    int b = p.b0 + (int)(row / ((uint64_t)p.Q * (uint64_t)p.H));
    int K = p.K;

    device float* s = S + row * (uint64_t)K;
    device half* s16 = S16 + row * (uint64_t)K;
    device const float* m = p.has_mask ? (keyMask + (uint64_t)b * (uint64_t)K) : nullptr;
    int grp = (p.bdiv > 0) ? (b / p.bdiv) : 0;
    uint64_t boff = (((uint64_t)grp * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Q + (uint64_t)q) * (uint64_t)K;
    device const float* nb = p.has_bias ? (bias + boff) : nullptr;

    threadgroup float sg_buf[4];
    threadgroup float s_mx;
    threadgroup float s_inv;

    float mx = -INFINITY;
    for (int k = (int)lid; k < K; k += (int)tg_size) {
        float v = s[k];
        if (m) v += 1e9f * (m[k] - 1.0f);
        if (nb) v += nb[k];
        if (p.clip) v = clamp(v, -1e8f, 1e8f);
        s[k] = v;
        mx = fmax(mx, v);
    }
    mx = simd_max(mx);
    if (lane == 0) sg_buf[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float gm = sg_buf[0];
        for (uint j = 1; j < n_sg; ++j) gm = fmax(gm, sg_buf[j]);
        s_mx = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = s_mx;

    float sum = 0.0f;
    for (int k = (int)lid; k < K; k += (int)tg_size) {
        float e = exp(s[k] - gmx);
        s[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) sg_buf[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint j = 0; j < n_sg; ++j) tot += sg_buf[j];
        s_inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;

    for (int k = (int)lid; k < K; k += (int)tg_size) {
        s16[k] = half(s[k] * inv);
    }
}

kernel void af2_sdpa_softmax_bwd(
    device float* dP [[buffer(0)]],
    device const float* P [[buffer(1)]],
    constant SdpaParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint64_t row = (uint64_t)gid;
    uint64_t total_rows = (uint64_t)p.nb * (uint64_t)p.H * (uint64_t)p.Q;
    if (row >= total_rows) return;
    int K = p.K;
    device float* d = dP + row * (uint64_t)K;
    device const float* pr = P + row * (uint64_t)K;

    threadgroup float sg_buf[4];
    threadgroup float s_dot;

    float acc = 0.0f;
    for (int k = (int)lid; k < K; k += (int)tg_size) acc += d[k] * pr[k];
    acc = simd_sum(acc);
    if (lane == 0) sg_buf[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint n_sg = (tg_size + 31u) >> 5;
        float tot = 0.0f;
        for (uint j = 0; j < n_sg; ++j) tot += sg_buf[j];
        s_dot = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = s_dot;

    for (int k = (int)lid; k < K; k += (int)tg_size) {
        d[k] = pr[k] * (d[k] - dot);
    }
}

// Deterministic bias gradient accumulation (zero atomics!)
kernel void af2_sdpa_bias_grad_reduce(
    device const float* dS [[buffer(0)]],
    device float* dnb [[buffer(1)]],
    constant SdpaParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t per_grp = (uint64_t)p.H * (uint64_t)p.Q * (uint64_t)p.K;
    uint64_t total = (uint64_t)p.num_groups * per_grp;
    if ((uint64_t)tid >= total) return;
    int grp = (int)((uint64_t)tid / per_grp);
    uint64_t loc = (uint64_t)tid % per_grp;

    int b_start = max(p.b0, grp * p.bdiv);
    int b_end = min(p.b0 + p.nb, (grp + 1) * p.bdiv);
    if (b_start >= b_end) return;

    float sum = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        int bl = b - p.b0;
        sum += dS[(uint64_t)bl * per_grp + loc];
    }
    dnb[tid] += sum;
}

// ----------------------------------------------------------------------------
// 5. Global Column Attention (Extra-MSA)
// ----------------------------------------------------------------------------

struct GaParams {
    int32_t B;
    int32_t S;
    int32_t C;
    int32_t H;
    int32_t D;
    int32_t pad;
};

kernel void af2_ga_fwd(
    device const float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device const float* wq [[buffer(2)]],
    device const float* k [[buffer(3)]],
    device const float* v [[buffer(4)]],
    device float* q [[buffer(5)]],
    device float* w [[buffer(6)]],
    device float* wa [[buffer(7)]],
    constant GaParams& p [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    int b = (int)gid;
    if (b >= p.B) return;
    int S = p.S, C = p.C, H = p.H, D = p.D;
    int HD = H * D;
    device const float* xb = x + (uint64_t)b * (uint64_t)S * (uint64_t)C;
    device const float* mb = mask + (uint64_t)b * (uint64_t)S;

    threadgroup float qa[256];
    threadgroup float qs[256];

    float msum = 0.0f;
    for (int s = 0; s < S; ++s) msum += mb[s];
    for (int c = (int)lid; c < C; c += (int)tg_size) {
        float a = 0.0f;
        for (int s = 0; s < S; ++s) a += mb[s] * xb[(uint64_t)s * (uint64_t)C + (uint64_t)c];
        qa[c] = a / (msum + 1e-10f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = rsqrt((float)D);
    for (int t = (int)lid; t < HD; t += (int)tg_size) {
        float a = 0.0f;
        for (int c = 0; c < C; ++c) a += qa[c] * wq[(uint64_t)c * (uint64_t)HD + (uint64_t)t];
        float sv = a * scale;
        qs[t] = sv;
        q[(uint64_t)b * (uint64_t)HD + (uint64_t)t] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One thread per head handles softmax & weighted sum over S (for extra-MSA, S is small, H=8)
    for (int h = (int)lid; h < H; h += (int)tg_size) {
        device float* wr = w + ((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)S;
        float mx = -INFINITY;
        for (int s = 0; s < S; ++s) {
            float a = 0.0f;
            for (int d = 0; d < D; ++d) a += qs[h * D + d] * k[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d];
            a += 1e9f * (mb[s] - 1.0f);
            wr[s] = a;
            mx = fmax(mx, a);
        }
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) { float e = exp(wr[s] - mx); wr[s] = e; sum += e; }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int s = 0; s < S; ++s) wr[s] *= inv;
        for (int d = 0; d < D; ++d) {
            float a = 0.0f;
            for (int s = 0; s < S; ++s) a += wr[s] * v[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d];
            wa[((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)D + (uint64_t)d] = a;
        }
    }
}

kernel void af2_ga_mix(
    device const float* wa [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GaParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int HD = p.H * p.D;
    uint64_t total = (uint64_t)p.B * (uint64_t)p.S * (uint64_t)HD;
    if ((uint64_t)tid >= total) return;
    int hd = (int)((uint64_t)tid % (uint64_t)HD);
    uint64_t bs = (uint64_t)tid / (uint64_t)HD;
    int b = (int)(bs / (uint64_t)p.S);
    y[tid] = wa[(uint64_t)b * (uint64_t)HD + (uint64_t)hd] * g[tid];
}

kernel void af2_ga_mix_bwd(
    device const float* dy [[buffer(0)]],
    device const float* wa [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device float* dwa [[buffer(3)]],
    device float* dgp [[buffer(4)]],
    constant GaParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    int HD = p.H * p.D;
    uint64_t total = (uint64_t)p.B * (uint64_t)HD;
    if ((uint64_t)tid >= total) return;
    int b = (int)((uint64_t)tid / (uint64_t)HD);
    int hd = (int)((uint64_t)tid % (uint64_t)HD);
    float a = 0.0f;
    float wv = wa[tid];
    for (int s = 0; s < p.S; ++s) {
        uint64_t idx = ((uint64_t)b * (uint64_t)p.S + (uint64_t)s) * (uint64_t)HD + (uint64_t)hd;
        float gv = g[idx];
        float dv = dy[idx];
        a += dv * gv;
        dgp[idx] = dv * wv * gv * (1.0f - gv);
    }
    dwa[tid] = a;
}

kernel void af2_ga_bwd(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* w [[buffer(3)]],
    device const float* dwa [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    device float* dsAll [[buffer(8)]],
    constant GaParams& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    int b = (int)gid;
    if (b >= p.B) return;
    int S = p.S, H = p.H, D = p.D;
    device float* ds = dsAll + (uint64_t)b * (uint64_t)H * (uint64_t)S;

    for (int t = (int)lid; t < H * S; t += (int)tg_size) {
        int h = t / S, s = t % S;
        float dp = 0.0f;
        for (int d = 0; d < D; ++d) {
            dp += dwa[((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)D + (uint64_t)d] *
                  v[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d];
        }
        ds[t] = dp;
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (int h = (int)lid; h < H; h += (int)tg_size) {
        device const float* wr = w + ((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)S;
        float a = 0.0f;
        for (int s = 0; s < S; ++s) a += ds[h * S + s] * wr[s];
        for (int s = 0; s < S; ++s) ds[h * S + s] = wr[s] * (ds[h * S + s] - a);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (int t = (int)lid; t < H * D; t += (int)tg_size) {
        int h = t / D, d = t % D;
        float a = 0.0f;
        for (int s = 0; s < S; ++s) a += ds[h * S + s] * k[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d];
        dq[(uint64_t)b * (uint64_t)(H * D) + (uint64_t)t] = a;
    }
    for (int t = (int)lid; t < S * D; t += (int)tg_size) {
        int s = t / D, d = t % D;
        float ak = 0.0f, av = 0.0f;
        for (int h = 0; h < H; ++h) {
            ak += ds[h * S + s] * q[((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)D + (uint64_t)d];
            av += w[((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)S + (uint64_t)s] *
                  dwa[((uint64_t)b * (uint64_t)H + (uint64_t)h) * (uint64_t)D + (uint64_t)d];
        }
        dk[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d] = ak;
        dv[((uint64_t)b * (uint64_t)S + (uint64_t)s) * (uint64_t)D + (uint64_t)d] = av;
    }
}

kernel void af2_mask_sum(
    device const float* mask [[buffer(0)]],
    device float* msum [[buffer(1)]],
    constant GaParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((int)tid >= p.B) return;
    float s = 0.0f;
    for (int a = 0; a < p.S; ++a) s += mask[(uint64_t)tid * (uint64_t)p.S + (uint64_t)a];
    msum[tid] = s;
}

kernel void af2_ga_mean_bwd(
    device const float* mask [[buffer(0)]],
    device const float* msum [[buffer(1)]],
    device const float* dqa [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant GaParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.B * (uint64_t)p.S * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t bs = (uint64_t)tid / (uint64_t)p.C;
    int b = (int)(bs / (uint64_t)p.S);
    dx[tid] += mask[bs] / (msum[b] + 1e-10f) * dqa[(uint64_t)b * (uint64_t)p.C + (uint64_t)c];
}

// ----------------------------------------------------------------------------
// 6. Counter-Hash Dropout (Exact mix64 match to af2.cuh & af2sm.cuh)
// ----------------------------------------------------------------------------

inline uint64_t af2_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct EvoDropParams {
    uint64_t seed;
    int32_t batch;
    int32_t A;
    int32_t B;
    int32_t C;
    int32_t perRow;
    int32_t trans;
    float rate;
    int32_t pad;
};

kernel void af2_evo_dropout(
    device float* x [[buffer(0)]],
    constant EvoDropParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t per = (uint64_t)p.A * (uint64_t)p.B;
    uint64_t total = (uint64_t)p.batch * per * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    uint64_t r = (uint64_t)tid / (uint64_t)p.C;
    uint64_t bat = r / per;
    uint64_t rem = r % per;
    int a, b;
    if (p.trans) { a = (int)(rem % (uint64_t)p.A); b = (int)(rem / (uint64_t)p.A); }
    else { a = (int)(rem / (uint64_t)p.B); b = (int)(rem % (uint64_t)p.B); }
    uint64_t key = p.perRow
        ? ((uint64_t)b * (uint64_t)p.C + (uint64_t)c)
        : (((uint64_t)a * (uint64_t)p.C + (uint64_t)c) | (1ull << 62));
    uint64_t seedB = bat ? af2_mix64(p.seed ^ bat * 0x517cc1b727220a95ull) : p.seed;
    float u = (float)(af2_mix64(seedB ^ af2_mix64(key)) >> 40) * (1.0f / 16777216.0f);
    x[tid] = (u < p.rate) ? 0.0f : (x[tid] / (1.0f - p.rate));
}

struct SmDropParams {
    uint64_t n;
    uint64_t seed;
    float rate;
    int32_t pad;
};

kernel void af2_sm_dropout(
    device float* x [[buffer(0)]],
    constant SmDropParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    float u = (float)(af2_mix64(p.seed ^ af2_mix64((uint64_t)tid)) >> 40) * (1.0f / 16777216.0f);
    x[tid] = (u < p.rate) ? 0.0f : (x[tid] / (1.0f - p.rate));
}

// ----------------------------------------------------------------------------
// 7. Embedder & Input Backward Kernels (af2io.cuh)
// ----------------------------------------------------------------------------

struct EmbedPairParams {
    int32_t L;
    int32_t Cz;
    int32_t multimer;
    int32_t has_target_feat;
    int32_t has_offset;
    int32_t pad;
};

kernel void af2_embed_pair(
    device const int32_t* aatype [[buffer(0)]],
    device const int32_t* ri [[buffer(1)]],
    device const int32_t* offset [[buffer(2)]],
    device const int32_t* asym [[buffer(3)]],
    device const int32_t* entity [[buffer(4)]],
    device const int32_t* sym [[buffer(5)]],
    device const float* prevPos [[buffer(6)]],
    device const float* left [[buffer(7)]],
    device const float* leftB [[buffer(8)]],
    device const float* right [[buffer(9)]],
    device const float* rightB [[buffer(10)]],
    device const float* dg [[buffer(11)]],
    device const float* dgB [[buffer(12)]],
    device const float* relW [[buffer(13)]],
    device const float* relB [[buffer(14)]],
    device const float* prevLn [[buffer(15)]],
    device float* pair [[buffer(16)]],
    constant EmbedPairParams& p [[buffer(17)]],
    uint tid [[thread_position_in_grid]])
{
    int L = p.L, Cz = p.Cz;
    uint64_t total = (uint64_t)L * (uint64_t)L * (uint64_t)Cz;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)Cz);
    uint64_t ij = (uint64_t)tid / (uint64_t)Cz;
    int i = (int)(ij / (uint64_t)L);
    int j = (int)(ij % (uint64_t)L);

    int ai_pb = (aatype[i] == 7) ? 1 : 3;
    int aj_pb = (aatype[j] == 7) ? 1 : 3;
    float d2 = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float d = prevPos[((uint64_t)i * 37ull + (uint64_t)ai_pb) * 3ull + (uint64_t)k] -
                  prevPos[((uint64_t)j * 37ull + (uint64_t)aj_pb) * 3ull + (uint64_t)k];
        d2 += d * d;
    }
    int bin = -1;
    for (int b = 0; b < 15; ++b) {
        float lo = 3.25f + (20.75f - 3.25f) * (float)b / 14.0f;
        float hi = (b + 1 < 15) ? (3.25f + (20.75f - 3.25f) * (float)(b + 1) / 14.0f) : 0.0f;
        float lower = lo * lo;
        float upper = (b + 1 < 15) ? (hi * hi) : 1e8f;
        if (d2 > lower && d2 < upper) bin = b;
    }
    int off = p.has_offset ? offset[(uint64_t)i * (uint64_t)L + (uint64_t)j] : (ri[i] - ri[j]);
    int clipped = clamp(off + 32, 0, 64);
    int r0 = (asym[i] == asym[j])
        ? clipped
        : (p.multimer ? 65 : (p.has_offset ? clipped : ((asym[i] > asym[j]) ? 64 : 0)));
    int r1 = -1, r2 = -1;
    if (p.multimer) {
        bool same = (entity[i] == entity[j]);
        if (same) r1 = 66;
        r2 = 67 + (same ? clamp(sym[i] - sym[j] + 2, 0, 4) : 5);
    }

    float v = 0.0f;
    if (p.has_target_feat) {
        v = left[(uint64_t)i * (uint64_t)Cz + (uint64_t)c] + right[(uint64_t)j * (uint64_t)Cz + (uint64_t)c];
    } else {
        int ai = clamp(aatype[i], 0, 20);
        int aj = clamp(aatype[j], 0, 20);
        v = left[(uint64_t)ai * (uint64_t)Cz + (uint64_t)c] + leftB[c] +
            right[(uint64_t)aj * (uint64_t)Cz + (uint64_t)c] + rightB[c];
    }
    v += ((bin >= 0) ? dg[(uint64_t)bin * (uint64_t)Cz + (uint64_t)c] : 0.0f) + dgB[c];
    v += prevLn[tid];
    v += relW[(uint64_t)r0 * (uint64_t)Cz + (uint64_t)c] +
         ((r1 >= 0) ? relW[(uint64_t)r1 * (uint64_t)Cz + (uint64_t)c] : 0.0f) +
         ((r2 >= 0) ? relW[(uint64_t)r2 * (uint64_t)Cz + (uint64_t)c] : 0.0f) +
         relB[c];
    pair[tid] = v;
}

struct MsaAddParams {
    uint64_t rows;
    int32_t L;
    int32_t C;
    int32_t N;
    int32_t pad;
};

kernel void af2_msa_add_cont(
    device float* msa [[buffer(0)]],
    device const float* oneDAct [[buffer(1)]],
    device const float* prevLn [[buffer(2)]],
    constant MsaAddParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    int i = (int)(((uint64_t)tid / (uint64_t)p.C) % (uint64_t)p.L);
    float v = oneDAct[(uint64_t)i * (uint64_t)p.C + (uint64_t)c];
    if ((uint64_t)tid < (uint64_t)p.L * (uint64_t)p.C) v += prevLn[tid];
    msa[tid] += v;
}

kernel void af2_extra_feat(
    device const int32_t* codes [[buffer(0)]],
    device const float* hasDel [[buffer(1)]],
    device const float* delVal [[buffer(2)]],
    device float* f [[buffer(3)]],
    constant MsaAddParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = p.rows * 25ull;
    if ((uint64_t)tid >= total) return;
    uint64_t r = (uint64_t)tid / 25ull;
    int k = (int)((uint64_t)tid % 25ull);
    if (k < 23) f[tid] = (codes[r] == k) ? 1.0f : 0.0f;
    else if (k == 23) f[tid] = hasDel[r];
    else f[tid] = delVal[r];
}

kernel void af2_sum_msa_rows(
    device const float* dmsa [[buffer(0)]],
    device float* dOneD [[buffer(1)]],
    constant MsaAddParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int i = (int)((uint64_t)tid / (uint64_t)p.C);
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    float s = 0.0f;
    for (int r = 0; r < p.N; ++r) {
        s += dmsa[((uint64_t)r * (uint64_t)p.L + (uint64_t)i) * (uint64_t)p.C + (uint64_t)c];
    }
    dOneD[tid] = s;
}

kernel void af2_sum_pair_lr(
    device const float* dpair [[buffer(0)]],
    device float* dLeft [[buffer(1)]],
    device float* dRight [[buffer(2)]],
    constant MsaAddParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.C;
    if ((uint64_t)tid >= total) return;
    int idx = (int)((uint64_t)tid / (uint64_t)p.C);
    int c = (int)((uint64_t)tid % (uint64_t)p.C);
    float sL = 0.0f, sR = 0.0f;
    for (int k = 0; k < p.L; ++k) {
        sL += dpair[((uint64_t)idx * (uint64_t)p.L + (uint64_t)k) * (uint64_t)p.C + (uint64_t)c];
        sR += dpair[((uint64_t)k * (uint64_t)p.L + (uint64_t)idx) * (uint64_t)p.C + (uint64_t)c];
    }
    dLeft[tid] = sL;
    dRight[tid] = sR;
}

// ----------------------------------------------------------------------------
// 8. Templates Kernels (af2tmpl.cuh)
// ----------------------------------------------------------------------------

inline void tmpl_frame_m(device const float* p, thread float* R, thread float* t) {
    float e0[3], e1[3];
    for (int k = 0; k < 3; ++k) {
        e0[k] = p[6 + k] - p[3 + k];
        e1[k] = p[k] - p[3 + k];
        t[k] = p[3 + k];
    }
    float n0 = rsqrt(fmax(e0[0]*e0[0] + e0[1]*e0[1] + e0[2]*e0[2], 1e-12f));
    for (int k = 0; k < 3; ++k) e0[k] *= n0;
    float c = e1[0]*e0[0] + e1[1]*e0[1] + e1[2]*e0[2];
    for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
    float n1 = rsqrt(fmax(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2], 1e-12f));
    for (int k = 0; k < 3; ++k) e1[k] *= n1;
    float e2[3] = {
        e0[1]*e1[2] - e0[2]*e1[1],
        e0[2]*e1[0] - e0[0]*e1[2],
        e0[0]*e1[1] - e0[1]*e1[0]
    };
    for (int k = 0; k < 3; ++k) {
        R[k * 3] = e0[k]; R[k * 3 + 1] = e1[k]; R[k * 3 + 2] = e2[k];
    }
}

struct TmplFeatParams {
    int32_t L;
    int32_t multimer;
    int32_t mask_interchain;
    int32_t has_asym;
};

kernel void af2_tmpl_pair_feat(
    device const int32_t* tAatype [[buffer(0)]],
    device const float* tPos [[buffer(1)]],
    device const float* tMask [[buffer(2)]],
    device const int32_t* asymId [[buffer(3)]],
    device float* F [[buffer(4)]],
    constant TmplFeatParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    int L = p.L;
    uint64_t total = (uint64_t)L * (uint64_t)L;
    if ((uint64_t)tid >= total) return;
    int i = (int)((uint64_t)tid / (uint64_t)L);
    int j = (int)((uint64_t)tid % (uint64_t)L);
    bool sameChain = (!p.mask_interchain || !p.has_asym || asymId[i] == asymId[j]);
    int rawAi = tAatype[i], rawAj = tAatype[j];
    int pi = (rawAi == 7) ? 1 : 3;
    int pj = (rawAj == 7) ? 1 : 3;
    float pb = sameChain ? (tMask[(uint64_t)i * 37ull + (uint64_t)pi] * tMask[(uint64_t)j * 37ull + (uint64_t)pj]) : 0.0f;
    float d2 = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float d = tPos[((uint64_t)i * 37ull + (uint64_t)pi) * 3ull + (uint64_t)k] -
                  tPos[((uint64_t)j * 37ull + (uint64_t)pj) * 3ull + (uint64_t)k];
        d2 += d * d;
    }
    int dbin = -1;
    if ((!p.multimer || pb != 0.0f) && sameChain) {
        for (int b = 0; b < 39; ++b) {
            float lo = 3.25f + (50.75f - 3.25f) * (float)b / 38.0f;
            float hi = 3.25f + (50.75f - 3.25f) * (float)(b + 1) / 38.0f;
            if (d2 > lo * lo && d2 < ((b + 1 < 39) ? (hi * hi) : 1e8f)) { dbin = b; break; }
        }
    }
    float bbm_i = tMask[(uint64_t)i * 37ull] * tMask[(uint64_t)i * 37ull + 1ull] * tMask[(uint64_t)i * 37ull + 2ull];
    float bbm_j = tMask[(uint64_t)j * 37ull] * tMask[(uint64_t)j * 37ull + 1ull] * tMask[(uint64_t)j * 37ull + 2ull];
    int ai = clamp(rawAi, 0, 21), aj = clamp(rawAj, 0, 21);
    device float* f = F + (uint64_t)tid * 88ull;
    for (int k = 0; k < 88; ++k) f[k] = 0.0f;
    if (p.multimer) {
        float R[9], ti[3], tj[3], Rj[9];
        tmpl_frame_m(tPos + (uint64_t)i * 111ull, R, ti);
        tmpl_frame_m(tPos + (uint64_t)j * 111ull, Rj, tj);
        float d[3] = {tj[0] - ti[0], tj[1] - ti[1], tj[2] - ti[2]};
        float v[3];
        for (int a = 0; a < 3; ++a) v[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
        float nv = rsqrt(fmax(v[0]*v[0] + v[1]*v[1] + v[2]*v[2], 1e-12f));
        float bb = sameChain ? sqrt(bbm_i * bbm_j) : 0.0f;
        if (dbin >= 0) f[dbin] = pb;
        f[39] = pb; f[40 + aj] = 1.0f; f[62 + ai] = 1.0f;
        f[84] = v[0] * nv * bb; f[85] = v[1] * nv * bb; f[86] = v[2] * nv * bb; f[87] = bb;
    } else {
        float bb = sameChain ? (bbm_i * bbm_j) : 0.0f;
        if (dbin >= 0) f[dbin] = pb * bb;
        f[39] = pb * bb; f[40 + aj] = bb; f[62 + ai] = bb; f[87] = bb;
    }
}

kernel void af2_relu_mean_fwd(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    y[tid] = fmax(0.0f, x[tid] * p.a);
}

kernel void af2_relu_mean_bwd(
    device const float* x [[buffer(0)]],
    device float* d [[buffer(1)]],
    constant NParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.n) return;
    d[tid] = (x[tid] * p.a > 0.0f) ? (d[tid] * p.a) : 0.0f;
}

struct TmplAttnParams {
    uint64_t pairs;
    int32_t T;
    int32_t H;
    int32_t D;
    int32_t pad;
};

kernel void af2_tmpl_point_attn_fwd(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* w [[buffer(3)]],
    device float* o [[buffer(4)]],
    constant TmplAttnParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.pairs * (uint64_t)p.H) return;
    uint64_t pr = (uint64_t)tid / (uint64_t)p.H;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    uint64_t W = (uint64_t)p.H * (uint64_t)p.D;
    device float* wr = w + (uint64_t)tid * (uint64_t)p.T;
    float mx = -1e30f;
    for (int s = 0; s < p.T; ++s) {
        float a = 0.0f;
        for (int d = 0; d < p.D; ++d) {
            a += q[pr * W + (uint64_t)(h * p.D + d)] * k[((uint64_t)s * p.pairs + pr) * W + (uint64_t)(h * p.D + d)];
        }
        wr[s] = a; mx = fmax(mx, a);
    }
    float sum = 0.0f;
    for (int s = 0; s < p.T; ++s) { wr[s] = exp(wr[s] - mx); sum += wr[s]; }
    for (int s = 0; s < p.T; ++s) wr[s] /= sum;
    for (int d = 0; d < p.D; ++d) {
        float a = 0.0f;
        for (int s = 0; s < p.T; ++s) a += wr[s] * v[((uint64_t)s * p.pairs + pr) * W + (uint64_t)(h * p.D + d)];
        o[pr * W + (uint64_t)(h * p.D + d)] = a;
    }
}

kernel void af2_tmpl_point_attn_bwd(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* w [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant TmplAttnParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    if ((uint64_t)tid >= p.pairs * (uint64_t)p.H) return;
    uint64_t pr = (uint64_t)tid / (uint64_t)p.H;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    uint64_t W = (uint64_t)p.H * (uint64_t)p.D;
    device const float* wr = w + (uint64_t)tid * (uint64_t)p.T;
    float dl[16];
    float sw = 0.0f;
    for (int s = 0; s < p.T; ++s) {
        float a = 0.0f;
        for (int d = 0; d < p.D; ++d) {
            uint64_t at = ((uint64_t)s * p.pairs + pr) * W + (uint64_t)(h * p.D + d);
            float dov = dout[pr * W + (uint64_t)(h * p.D + d)];
            a += dov * v[at];
            dv[at] = wr[s] * dov;
        }
        dl[s] = a;
        sw += wr[s] * a;
    }
    for (int d = 0; d < p.D; ++d) dq[pr * W + (uint64_t)(h * p.D + d)] = 0.0f;
    for (int s = 0; s < p.T; ++s) {
        float g = wr[s] * (dl[s] - sw);
        for (int d = 0; d < p.D; ++d) {
            uint64_t at = ((uint64_t)s * p.pairs + pr) * W + (uint64_t)(h * p.D + d);
            dq[pr * W + (uint64_t)(h * p.D + d)] += g * k[at];
            dk[at] = g * q[pr * W + (uint64_t)(h * p.D + d)];
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Structure Module Kernels (af2sm.cuh) — Zero Atomics!
// ----------------------------------------------------------------------------

inline void r_apply_t(const thread float* r, const thread float* pt, thread float* o) {
    for (int a = 0; a < 3; ++a)
        o[a] = r[a * 3] * pt[0] + r[a * 3 + 1] * pt[1] + r[a * 3 + 2] * pt[2] + r[9 + a];
}

inline void r_compose_t(const thread float* A, const thread float* B, thread float* C) {
    float R[9], t[3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
    r_apply_t(A, B + 9, t);
    for (int k = 0; k < 9; ++k) C[k] = R[k];
    for (int k = 0; k < 3; ++k) C[9 + k] = t[k];
}

inline void r_compose_bwd_t(const thread float* A, const thread float* B, const thread float* dC,
                            thread float* dA, thread float* dB) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f, u = 0.0f;
            for (int k = 0; k < 3; ++k) {
                s += dC[i * 3 + k] * B[j * 3 + k];
                u += A[k * 3 + i] * dC[k * 3 + j];
            }
            dA[i * 3 + j] += s + dC[9 + i] * B[9 + j];
            dB[i * 3 + j] += u;
        }
    }
    for (int i = 0; i < 3; ++i) {
        dA[9 + i] += dC[9 + i];
        float u = 0.0f;
        for (int k = 0; k < 3; ++k) u += A[k * 3 + i] * dC[9 + k];
        dB[9 + i] += u;
    }
}

struct SmParams {
    int32_t L;
    int32_t H;
    int32_t Cs;
    int32_t P;
    int32_t C2;
    int32_t flag;
    float scale;
    int32_t pad;
};

kernel void af2_identity_rigid(
    device float* r [[buffer(0)]],
    constant SmParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    for (int k = 0; k < 12; ++k) r[i * 12 + k] = (k == 0 || k == 4 || k == 8) ? 1.0f : 0.0f;
}

kernel void af2_to_global(
    device const float* loc [[buffer(0)]],
    device const float* rig [[buffer(1)]],
    device float* g [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)p.P;
    if ((uint64_t)tid >= total) return;
    int pt = (int)((uint64_t)tid % (uint64_t)p.P);
    uint64_t r = (uint64_t)tid / (uint64_t)p.P;
    int h = (int)(r % (uint64_t)p.H);
    int i = (int)(r / (uint64_t)p.H);
    device const float* s = loc + ((uint64_t)i * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P);
    float l[3] = {s[pt], s[p.P + pt], s[2 * p.P + pt]};
    float R[12];
    for (int k = 0; k < 12; ++k) R[k] = rig[i * 12 + k];
    float o[3];
    r_apply_t(R, l, o);
    for (int a = 0; a < 3; ++a) g[(uint64_t)tid * 3ull + (uint64_t)a] = o[a];
}

// Split toGlobalBwd into dloc (parallel over L*H*P) + drig (parallel over L, zero atomics!)
kernel void af2_to_global_bwd_dloc(
    device const float* rig [[buffer(0)]],
    device const float* dg [[buffer(1)]],
    device float* dloc [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)p.P;
    if ((uint64_t)tid >= total) return;
    int pt = (int)((uint64_t)tid % (uint64_t)p.P);
    uint64_t r = (uint64_t)tid / (uint64_t)p.P;
    int h = (int)(r % (uint64_t)p.H);
    int i = (int)(r / (uint64_t)p.H);
    device float* ds = dloc + ((uint64_t)i * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P);
    device const float* R = rig + i * 12;
    float d[3] = {dg[(uint64_t)tid * 3ull], dg[(uint64_t)tid * 3ull + 1ull], dg[(uint64_t)tid * 3ull + 2ull]};
    for (int a = 0; a < 3; ++a) ds[a * p.P + pt] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
}

kernel void af2_to_global_bwd_drig(
    device const float* loc [[buffer(0)]],
    device const float* dg [[buffer(1)]],
    device float* drig [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    float acc[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    for (int h = 0; h < p.H; ++h) {
        device const float* s = loc + ((uint64_t)i * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P);
        for (int pt = 0; pt < p.P; ++pt) {
            uint64_t idx = ((uint64_t)i * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.P + (uint64_t)pt;
            float l[3] = {s[pt], s[p.P + pt], s[2 * p.P + pt]};
            float d[3] = {dg[idx * 3ull], dg[idx * 3ull + 1ull], dg[idx * 3ull + 2ull]};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) acc[a * 3 + b] += d[a] * l[b];
                acc[9 + a] += d[a];
            }
        }
    }
    for (int k = 0; k < 12; ++k) drig[i * 12 + k] += acc[k];
}

kernel void af2_ipa_logits(
    device const float* qs [[buffer(0)]],
    device const float* ks [[buffer(1)]],
    device const float* qp [[buffer(2)]],
    device const float* kp [[buffer(3)]],
    device const float* b2d [[buffer(4)]],
    device const float* w [[buffer(5)]],
    device const float* mask [[buffer(6)]],
    device float* lg [[buffer(7)]],
    constant SmParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)p.L;
    if ((uint64_t)tid >= total) return;
    int k = (int)((uint64_t)tid % (uint64_t)p.L);
    uint64_t r = (uint64_t)tid / (uint64_t)p.L;
    int h = (int)(r % (uint64_t)p.H);
    int q = (int)(r / (uint64_t)p.H);
    float sc = 0.0f, d2 = 0.0f;
    for (int c = 0; c < p.Cs; ++c)
        sc += qs[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Cs + (uint64_t)c] *
              ks[((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Cs + (uint64_t)c];
    for (int j = 0; j < 3 * p.P; ++j) {
        float d = qp[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P) + (uint64_t)j] -
                  kp[((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P) + (uint64_t)j];
        d2 += d * d;
    }
    float s = sc - 0.5f * w[h] * d2 + b2d[((uint64_t)q * (uint64_t)p.L + (uint64_t)k) * (uint64_t)p.H + (uint64_t)h] -
              1e5f * (1.0f - mask[q] * mask[k]);
    lg[tid] = s * sqrt(1.0f / 3.0f);
}

kernel void af2_ipa_row_softmax(
    device float* x [[buffer(0)]],
    constant SmParams& p [[buffer(1)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint64_t total_rows = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)gid >= total_rows) return;
    int n = p.L;
    device float* r = x + (uint64_t)gid * (uint64_t)n;
    threadgroup float smem[128];
    threadgroup float s_mx;
    threadgroup float s_inv;

    float mx = -INFINITY;
    for (int j = (int)lid; j < n; j += (int)tg_size) mx = fmax(mx, r[j]);
    smem[lid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) smem[lid] = fmax(smem[lid], smem[lid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) s_mx = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = s_mx;

    float s = 0.0f;
    for (int j = (int)lid; j < n; j += (int)tg_size) { float e = exp(r[j] - gmx); r[j] = e; s += e; }
    smem[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) smem[lid] += smem[lid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) s_inv = 1.0f / smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;

    for (int j = (int)lid; j < n; j += (int)tg_size) r[j] *= inv;
}

kernel void af2_ipa_row_softmax_bwd(
    device const float* a [[buffer(0)]],
    device float* d [[buffer(1)]],
    constant SmParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint64_t total_rows = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)gid >= total_rows) return;
    int n = p.L;
    device const float* ar = a + (uint64_t)gid * (uint64_t)n;
    device float* dr = d + (uint64_t)gid * (uint64_t)n;
    threadgroup float smem[128];
    threadgroup float s_dot;

    float s = 0.0f;
    for (int j = (int)lid; j < n; j += (int)tg_size) s += ar[j] * dr[j];
    smem[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) smem[lid] += smem[lid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) s_dot = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = s_dot;

    for (int j = (int)lid; j < n; j += (int)tg_size) dr[j] = ar[j] * (dr[j] - dot);
}

// Frozen weights -> dw not needed; zero atomics!
kernel void af2_ipa_logits_bwd_q(
    device const float* dl [[buffer(0)]],
    device const float* ks [[buffer(1)]],
    device const float* qp [[buffer(2)]],
    device const float* kp [[buffer(3)]],
    device const float* w [[buffer(4)]],
    device float* dqs [[buffer(5)]],
    device float* dqp [[buffer(6)]],
    device float* db2d [[buffer(7)]],
    constant SmParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)tid >= total) return;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    int q = (int)((uint64_t)tid / (uint64_t)p.H);
    float c3 = sqrt(1.0f / 3.0f);
    device float* gq = dqs + (uint64_t)tid * (uint64_t)p.Cs;
    device float* gp = dqp + (uint64_t)tid * (uint64_t)(3 * p.P);
    for (int c = 0; c < p.Cs; ++c) gq[c] = 0.0f;
    for (int j = 0; j < 3 * p.P; ++j) gp[j] = 0.0f;
    float wh = w[h];
    for (int k = 0; k < p.L; ++k) {
        float s = dl[(uint64_t)tid * (uint64_t)p.L + (uint64_t)k] * c3;
        db2d[((uint64_t)q * (uint64_t)p.L + (uint64_t)k) * (uint64_t)p.H + (uint64_t)h] += s;
        device const float* kk = ks + ((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Cs;
        for (int c = 0; c < p.Cs; ++c) gq[c] += s * kk[c];
        device const float* a = qp + (uint64_t)tid * (uint64_t)(3 * p.P);
        device const float* b = kp + ((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P);
        for (int j = 0; j < 3 * p.P; ++j) gp[j] -= s * wh * (a[j] - b[j]);
    }
}

kernel void af2_ipa_logits_bwd_k(
    device const float* dl [[buffer(0)]],
    device const float* qs [[buffer(1)]],
    device const float* qp [[buffer(2)]],
    device const float* kp [[buffer(3)]],
    device const float* w [[buffer(4)]],
    device float* dks [[buffer(5)]],
    device float* dkp [[buffer(6)]],
    constant SmParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)tid >= total) return;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    int k = (int)((uint64_t)tid / (uint64_t)p.H);
    float c3 = sqrt(1.0f / 3.0f);
    device float* gk = dks + (uint64_t)tid * (uint64_t)p.Cs;
    device float* gp = dkp + (uint64_t)tid * (uint64_t)(3 * p.P);
    for (int c = 0; c < p.Cs; ++c) gk[c] = 0.0f;
    for (int j = 0; j < 3 * p.P; ++j) gp[j] = 0.0f;
    float wh = w[h];
    for (int q = 0; q < p.L; ++q) {
        float s = dl[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.L + (uint64_t)k] * c3;
        device const float* qq = qs + ((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.Cs;
        for (int c = 0; c < p.Cs; ++c) gk[c] += s * qq[c];
        device const float* a = qp + ((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)(3 * p.P);
        device const float* b = kp + (uint64_t)tid * (uint64_t)(3 * p.P);
        for (int j = 0; j < 3 * p.P; ++j) gp[j] += s * wh * (a[j] - b[j]);
    }
}

kernel void af2_pack_v(
    device const float* vs [[buffer(0)]],
    device const float* vg [[buffer(1)]],
    device float* V [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int J = p.Cs + 3 * p.P;
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)J;
    if ((uint64_t)tid >= total) return;
    int j = (int)((uint64_t)tid % (uint64_t)J);
    uint64_t r = (uint64_t)tid / (uint64_t)J;
    V[tid] = (j < p.Cs) ? vs[r * (uint64_t)p.Cs + (uint64_t)j] : vg[r * (uint64_t)(3 * p.P) + (uint64_t)(j - p.Cs)];
}

kernel void af2_unpack_v(
    device const float* dV [[buffer(0)]],
    device float* dvs [[buffer(1)]],
    device float* dvg [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int J = p.Cs + 3 * p.P;
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)J;
    if ((uint64_t)tid >= total) return;
    int j = (int)((uint64_t)tid % (uint64_t)J);
    uint64_t r = (uint64_t)tid / (uint64_t)J;
    if (j < p.Cs) dvs[r * (uint64_t)p.Cs + (uint64_t)j] = dV[tid];
    else dvg[r * (uint64_t)(3 * p.P) + (uint64_t)(j - p.Cs)] = dV[tid];
}

kernel void af2_attn_apply(
    device const float* a [[buffer(0)]],
    device const float* V [[buffer(1)]],
    device float* o [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int J = p.C2;
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)J;
    if ((uint64_t)tid >= total) return;
    int j = (int)((uint64_t)tid % (uint64_t)J);
    uint64_t r = (uint64_t)tid / (uint64_t)J;
    int h = (int)(r % (uint64_t)p.H);
    device const float* ar = a + r * (uint64_t)p.L;
    float s = 0.0f;
    for (int k = 0; k < p.L; ++k) s += ar[k] * V[((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)J + (uint64_t)j];
    o[tid] = s;
}

kernel void af2_attn_apply_bwd_v(
    device const float* a [[buffer(0)]],
    device const float* dO [[buffer(1)]],
    device float* dV [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int J = p.C2;
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)J;
    if ((uint64_t)tid >= total) return;
    int j = (int)((uint64_t)tid % (uint64_t)J);
    uint64_t r = (uint64_t)tid / (uint64_t)J;
    int h = (int)(r % (uint64_t)p.H);
    int k = (int)(r / (uint64_t)p.H);
    float s = 0.0f;
    for (int q = 0; q < p.L; ++q)
        s += a[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.L + (uint64_t)k] *
             dO[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)J + (uint64_t)j];
    dV[tid] = s;
}

kernel void af2_attn_apply_bwd_a(
    device const float* dO [[buffer(0)]],
    device const float* V [[buffer(1)]],
    device float* da [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int J = p.C2;
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H * (uint64_t)p.L;
    if ((uint64_t)tid >= total) return;
    int k = (int)((uint64_t)tid % (uint64_t)p.L);
    uint64_t r = (uint64_t)tid / (uint64_t)p.L;
    int h = (int)(r % (uint64_t)p.H);
    float s = 0.0f;
    for (int j = 0; j < J; ++j)
        s += dO[r * (uint64_t)J + (uint64_t)j] * V[((uint64_t)k * (uint64_t)p.H + (uint64_t)h) * (uint64_t)J + (uint64_t)j];
    da[tid] += s;
}

kernel void af2_ipa_final(
    device const float* O [[buffer(0)]],
    device const float* o2d [[buffer(1)]],
    device const float* rig [[buffer(2)]],
    device float* fin [[buffer(3)]],
    constant SmParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)tid >= total) return;
    int J = p.Cs + 3 * p.P;
    int Fw = p.H * p.Cs + 4 * p.H * p.P + p.H * p.C2;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    int q = (int)((uint64_t)tid / (uint64_t)p.H);
    device float* f = fin + (uint64_t)q * (uint64_t)Fw;
    device const float* o = O + (uint64_t)tid * (uint64_t)J;
    for (int c = 0; c < p.Cs; ++c) f[h * p.Cs + c] = o[c];
    device const float* R = rig + q * 12;
    int base = p.H * p.Cs;
    for (int pt = 0; pt < p.P; ++pt) {
        float d[3] = {o[p.Cs + pt * 3] - R[9], o[p.Cs + pt * 3 + 1] - R[10], o[p.Cs + pt * 3 + 2] - R[11]};
        float l[3];
        for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
        int idx = h * p.P + pt;
        f[base + idx] = l[0];
        f[base + p.H * p.P + idx] = l[1];
        f[base + 2 * p.H * p.P + idx] = l[2];
        f[base + 3 * p.H * p.P + idx] = sqrt(fmax(l[0]*l[0] + l[1]*l[1] + l[2]*l[2], 1e-16f));
    }
    for (int c = 0; c < p.C2; ++c)
        f[p.H * p.Cs + 4 * p.H * p.P + h * p.C2 + c] = o2d[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.C2 + (uint64_t)c];
}

// Split ipaFinalBwd into dO/do2d (parallel over L*H) + drig (parallel over L, zero atomics!)
kernel void af2_ipa_final_bwd_do(
    device const float* O [[buffer(0)]],
    device const float* rig [[buffer(1)]],
    device const float* dfin [[buffer(2)]],
    device float* dO [[buffer(3)]],
    device float* do2d [[buffer(4)]],
    constant SmParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    uint64_t total = (uint64_t)p.L * (uint64_t)p.H;
    if ((uint64_t)tid >= total) return;
    int J = p.Cs + 3 * p.P;
    int Fw = p.H * p.Cs + 4 * p.H * p.P + p.H * p.C2;
    int h = (int)((uint64_t)tid % (uint64_t)p.H);
    int q = (int)((uint64_t)tid / (uint64_t)p.H);
    device const float* f = dfin + (uint64_t)q * (uint64_t)Fw;
    device const float* o = O + (uint64_t)tid * (uint64_t)J;
    device float* go = dO + (uint64_t)tid * (uint64_t)J;
    for (int c = 0; c < p.Cs; ++c) go[c] = f[h * p.Cs + c];
    device const float* R = rig + q * 12;
    int base = p.H * p.Cs;
    for (int pt = 0; pt < p.P; ++pt) {
        float d[3] = {o[p.Cs + pt * 3] - R[9], o[p.Cs + pt * 3 + 1] - R[10], o[p.Cs + pt * 3 + 2] - R[11]};
        float l[3];
        for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
        int idx = h * p.P + pt;
        float dl[3] = {f[base + idx], f[base + p.H * p.P + idx], f[base + 2 * p.H * p.P + idx]};
        float n2 = l[0]*l[0] + l[1]*l[1] + l[2]*l[2];
        if (n2 > 1e-16f) {
            float dn = f[base + 3 * p.H * p.P + idx] / sqrt(n2);
            for (int a = 0; a < 3; ++a) dl[a] += dn * l[a];
        }
        for (int b = 0; b < 3; ++b) {
            go[p.Cs + pt * 3 + b] = R[b * 3] * dl[0] + R[b * 3 + 1] * dl[1] + R[b * 3 + 2] * dl[2];
        }
    }
    for (int c = 0; c < p.C2; ++c)
        do2d[((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)p.C2 + (uint64_t)c] =
            f[p.H * p.Cs + 4 * p.H * p.P + h * p.C2 + c];
}

kernel void af2_ipa_final_bwd_drig(
    device const float* O [[buffer(0)]],
    device const float* rig [[buffer(1)]],
    device const float* dfin [[buffer(2)]],
    device float* drig [[buffer(3)]],
    constant SmParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    int q = (int)tid;
    if (q >= p.L) return;
    int J = p.Cs + 3 * p.P;
    int Fw = p.H * p.Cs + 4 * p.H * p.P + p.H * p.C2;
    device const float* f = dfin + (uint64_t)q * (uint64_t)Fw;
    device const float* R = rig + q * 12;
    int base = p.H * p.Cs;
    float acc[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    for (int h = 0; h < p.H; ++h) {
        device const float* o = O + ((uint64_t)q * (uint64_t)p.H + (uint64_t)h) * (uint64_t)J;
        for (int pt = 0; pt < p.P; ++pt) {
            float d[3] = {o[p.Cs + pt * 3] - R[9], o[p.Cs + pt * 3 + 1] - R[10], o[p.Cs + pt * 3 + 2] - R[11]};
            float l[3];
            for (int a = 0; a < 3; ++a) l[a] = R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2];
            int idx = h * p.P + pt;
            float dl[3] = {f[base + idx], f[base + p.H * p.P + idx], f[base + 2 * p.H * p.P + idx]};
            float n2 = l[0]*l[0] + l[1]*l[1] + l[2]*l[2];
            if (n2 > 1e-16f) {
                float dn = f[base + 3 * p.H * p.P + idx] / sqrt(n2);
                for (int a = 0; a < 3; ++a) dl[a] += dn * l[a];
            }
            for (int b = 0; b < 3; ++b) {
                float g = R[b * 3] * dl[0] + R[b * 3 + 1] * dl[1] + R[b * 3 + 2] * dl[2];
                acc[9 + b] -= g;
                for (int a = 0; a < 3; ++a) acc[b * 3 + a] += dl[a] * d[b];
            }
        }
    }
    for (int k = 0; k < 12; ++k) drig[q * 12 + k] += acc[k];
}

kernel void af2_softplus_scale(
    device const float* raw [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    int h = (int)tid;
    if (h < p.H) {
        float x = raw[h];
        float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
        out[h] = p.scale * sp;
    }
}

inline void quat_rigid_t(device const float* u, thread float* U, thread float* qn) {
    float w = 1.0f, x = u[0], y = u[1], z = u[2];
    float inv = rsqrt(fmax(1e-6f, w*w + x*x + y*y + z*z));
    w *= inv; x *= inv; y *= inv; z *= inv;
    qn[0] = w; qn[1] = x; qn[2] = y; qn[3] = z;
    U[0] = 1.0f - 2.0f * (y*y + z*z); U[1] = 2.0f * (x*y - w*z);       U[2] = 2.0f * (x*z + w*y);
    U[3] = 2.0f * (x*y + w*z);       U[4] = 1.0f - 2.0f * (x*x + z*z); U[5] = 2.0f * (y*z - w*x);
    U[6] = 2.0f * (x*z - w*y);       U[7] = 2.0f * (y*z + w*x);       U[8] = 1.0f - 2.0f * (x*x + y*y);
    U[9] = u[3]; U[10] = u[4]; U[11] = u[5];
}

kernel void af2_rigid_update(
    device const float* rig [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SmParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    float R[12], U[12], qn[4], C[12];
    for (int k = 0; k < 12; ++k) R[k] = rig[i * 12 + k];
    quat_rigid_t(u + i * 6, U, qn);
    r_compose_t(R, U, C);
    for (int k = 0; k < 12; ++k) out[i * 12 + k] = C[k];
}

kernel void af2_rigid_update_bwd(
    device const float* rig [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* dout [[buffer(2)]],
    device float* drig [[buffer(3)]],
    device float* du [[buffer(4)]],
    constant SmParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    float R[12], U[12], qn[4], dOut[12];
    float dR[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    float dU[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    for (int k = 0; k < 12; ++k) { R[k] = rig[i * 12 + k]; dOut[k] = dout[i * 12 + k]; }
    quat_rigid_t(u + i * 6, U, qn);
    r_compose_bwd_t(R, U, dOut, dR, dU);
    for (int k = 0; k < 12; ++k) drig[i * 12 + k] += dR[k];
    float w = qn[0], x = qn[1], y = qn[2], z = qn[3];
    float dq[4];
    dq[0] = 2.0f * (-z*dU[1] + y*dU[2] + z*dU[3] - x*dU[5] - y*dU[6] + x*dU[7]);
    dq[1] = 2.0f * (y*dU[1] + z*dU[2] + y*dU[3] - 2.0f*x*dU[4] - w*dU[5] + z*dU[6] + w*dU[7] - 2.0f*x*dU[8]);
    dq[2] = 2.0f * (-2.0f*y*dU[0] + x*dU[1] + w*dU[2] + x*dU[3] + z*dU[5] - w*dU[6] + z*dU[7] - 2.0f*y*dU[8]);
    dq[3] = 2.0f * (-2.0f*z*dU[0] - w*dU[1] + x*dU[2] + w*dU[3] - 2.0f*z*dU[4] + y*dU[5] + x*dU[6] + y*dU[7]);
    device const float* r = u + i * 6;
    float n2 = 1.0f + r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
    float inv = rsqrt(fmax(1e-6f, n2));
    float dot = qn[0]*dq[0] + qn[1]*dq[1] + qn[2]*dq[2] + qn[3]*dq[3];
    for (int a = 0; a < 3; ++a)
        du[i * 6 + a] = (n2 > 1e-6f) ? (inv * (dq[a + 1] - qn[a + 1] * dot)) : (inv * dq[a + 1]);
    for (int a = 0; a < 3; ++a) du[i * 6 + 3 + a] = dU[9 + a];
}

kernel void af2_scale_rigid(
    device const float* rig [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    int t = (int)tid;
    if (t >= p.L * 12) return;
    float v = rig[t] * ((t % 12 >= 9) ? p.scale : 1.0f);
    out[t] = p.flag ? (out[t] + v) : v;
}

kernel void af2_zero_rotation(
    device float* r [[buffer(0)]],
    constant SmParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    int t = (int)tid;
    if (t < p.L * 12 && (t % 12) < 9) r[t] = 0.0f;
}

inline void norm_angles_t(device const float* un, thread float* sinA, thread float* cosA, device float* angles) {
    sinA[0] = 0.0f; cosA[0] = 1.0f;
    for (int a = 0; a < 7; ++a) {
        float s = un[a * 2], c = un[a * 2 + 1];
        float inv = rsqrt(fmax(s*s + c*c, 1e-12f));
        s *= inv; c *= inv;
        if (angles) { angles[a * 2] = s; angles[a * 2 + 1] = c; }
        sinA[a + 1] = s; cosA[a + 1] = c;
    }
}

inline void group_frames_t(device const float* defaultFrames, int aa,
                           const thread float* sinA, const thread float* cosA,
                           thread float cur[8][12]) {
    for (int g = 0; g < 8; ++g) {
        device const float* m = defaultFrames + ((uint64_t)aa * 8ull + (uint64_t)g) * 16ull;
        float D[12] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11]};
        float Rx[12] = {1, 0, 0, 0, cosA[g], -sinA[g], 0, sinA[g], cosA[g], 0, 0, 0};
        float R[12];
        r_compose_t(D, Rx, R);
        for (int k = 9; k < 12; ++k) R[k] = D[k];
        if (g >= 5) r_compose_t(cur[g - 1], R, cur[g]);
        else for (int k = 0; k < 12; ++k) cur[g][k] = R[k];
    }
}

kernel void af2_sidechain_fwd(
    device const float* un [[buffer(0)]],
    device const float* rig [[buffer(1)]],
    device const float* defaultFrames [[buffer(2)]],
    device const float* litPos [[buffer(3)]],
    device const float* atom14Mask [[buffer(4)]],
    device const float* atom37Mask [[buffer(5)]],
    device const int32_t* atom14Group [[buffer(6)]],
    device const int32_t* atom37To14 [[buffer(7)]],
    device const int32_t* aatype [[buffer(8)]],
    device const float* seqMask [[buffer(9)]],
    device float* angles [[buffer(10)]],
    device float* pos14 [[buffer(11)]],
    device float* pos37 [[buffer(12)]],
    device float* frames [[buffer(13)]],
    constant SmParams& p [[buffer(14)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    int aa = clamp(aatype[i], 0, 20);
    float bb[12];
    for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * ((k >= 9) ? p.scale : 1.0f);
    float sinA[8], cosA[8], cur[8][12];
    norm_angles_t(un + i * 14, sinA, cosA, angles + i * 14);
    group_frames_t(defaultFrames, aa, sinA, cosA, cur);
    for (int g = 0; g < 8; ++g) {
        float glob[12];
        r_compose_t(bb, cur[g], glob);
        for (int k = 0; k < 12; ++k) frames[((uint64_t)i * 8ull + (uint64_t)g) * 12ull + (uint64_t)k] = glob[k];
        for (int a = 0; a < 14; ++a) {
            if (atom14Group[aa * 14 + a] != g) continue;
            float lp[3] = {
                litPos[((uint64_t)aa * 14ull + (uint64_t)a) * 3ull],
                litPos[((uint64_t)aa * 14ull + (uint64_t)a) * 3ull + 1ull],
                litPos[((uint64_t)aa * 14ull + (uint64_t)a) * 3ull + 2ull]
            };
            float pt[3];
            r_apply_t(glob, lp, pt);
            float mk = atom14Mask[aa * 14 + a];
            for (int x = 0; x < 3; ++x) pos14[((uint64_t)i * 14ull + (uint64_t)a) * 3ull + (uint64_t)x] = pt[x] * mk;
        }
    }
    for (int a = 0; a < 37; ++a) {
        int s = atom37To14[aa * 37 + a];
        float m = atom37Mask[aa * 37 + a] * seqMask[i];
        for (int x = 0; x < 3; ++x)
            pos37[((uint64_t)i * 37ull + (uint64_t)a) * 3ull + (uint64_t)x] =
                pos14[((uint64_t)i * 14ull + (uint64_t)s) * 3ull + (uint64_t)x] * m;
    }
}

// Backward from dpos37 -> dun (written), drig (added)
kernel void af2_sidechain_bwd(
    device const float* un [[buffer(0)]],
    device const float* rig [[buffer(1)]],
    device const float* defaultFrames [[buffer(2)]],
    device const float* litPos [[buffer(3)]],
    device const float* atom14Mask [[buffer(4)]],
    device const float* atom37Mask [[buffer(5)]],
    device const int32_t* atom14Group [[buffer(6)]],
    device const int32_t* atom37To14 [[buffer(7)]],
    device const int32_t* aatype [[buffer(8)]],
    device const float* seqMask [[buffer(9)]],
    device const float* dpos37 [[buffer(10)]],
    device float* dun [[buffer(11)]],
    device float* drig [[buffer(12)]],
    constant SmParams& p [[buffer(13)]],
    uint tid [[thread_position_in_grid]])
{
    int i = (int)tid;
    if (i >= p.L) return;
    int aa = clamp(aatype[i], 0, 20);
    float bb[12];
    for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * ((k >= 9) ? p.scale : 1.0f);
    float sinA[8], cosA[8], cur[8][12];
    norm_angles_t(un + i * 14, sinA, cosA, nullptr);
    group_frames_t(defaultFrames, aa, sinA, cosA, cur);

    float d14[14][3];
    for (int a = 0; a < 14; ++a) for (int x = 0; x < 3; ++x) d14[a][x] = 0.0f;
    if (p.flag != 0) {
        for (int a = 0; a < 37; ++a) {
            int s = atom37To14[aa * 37 + a];
            float m = atom37Mask[aa * 37 + a] * seqMask[i];
            for (int x = 0; x < 3; ++x)
                d14[s][x] += dpos37[((uint64_t)i * 37ull + (uint64_t)a) * 3ull + (uint64_t)x] * m;
        }
    }
    float dbb[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
    float dcur[8][12];
    for (int g = 0; g < 8; ++g) for (int k = 0; k < 12; ++k) dcur[g][k] = 0.0f;
    for (int g = 0; g < 8; ++g) {
        float dglob[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
        for (int a = 0; a < 14; ++a) {
            if (atom14Group[aa * 14 + a] != g) continue;
            device const float* lp = litPos + ((uint64_t)aa * 14ull + (uint64_t)a) * 3ull;
            float mk = atom14Mask[aa * 14 + a];
            for (int x = 0; x < 3; ++x) {
                float dp = d14[a][x] * mk;
                for (int y = 0; y < 3; ++y) dglob[x * 3 + y] += dp * lp[y];
                dglob[9 + x] += dp;
            }
        }
        r_compose_bwd_t(bb, cur[g], dglob, dbb, dcur[g]);
    }
    float dsin[8] = {0,0,0,0,0,0,0,0};
    float dcos[8] = {0,0,0,0,0,0,0,0};
    for (int g = 7; g >= 0; --g) {
        device const float* m = defaultFrames + ((uint64_t)aa * 8ull + (uint64_t)g) * 16ull;
        float D[12] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11]};
        float Rx[12] = {1, 0, 0, 0, cosA[g], -sinA[g], 0, sinA[g], cosA[g], 0, 0, 0};
        float R[12];
        r_compose_t(D, Rx, R);
        for (int k = 9; k < 12; ++k) R[k] = D[k];
        float dR[12] = {0,0,0,0,0,0,0,0,0,0,0,0};
        if (g >= 5) r_compose_bwd_t(cur[g - 1], R, dcur[g], dcur[g - 1], dR);
        else for (int k = 0; k < 12; ++k) dR[k] = dcur[g][k];
        float dRx[9];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                float s = 0.0f;
                for (int k = 0; k < 3; ++k) s += D[k * 3 + a] * dR[k * 3 + b];
                dRx[a * 3 + b] = s;
            }
        dcos[g] += dRx[4] + dRx[8];
        dsin[g] += -dRx[5] + dRx[7];
    }
    for (int a = 0; a < 7; ++a) {
        float s = un[i * 14 + a * 2], c = un[i * 14 + a * 2 + 1];
        float n2 = s*s + c*c;
        float r = sqrt(fmax(n2, 1e-12f));
        float sn = s / r, cn = c / r;
        float ds = dsin[a + 1], dc = dcos[a + 1];
        if (n2 > 1e-12f) {
            float dot = sn * ds + cn * dc;
            dun[i * 14 + a * 2] = (ds - sn * dot) / r;
            dun[i * 14 + a * 2 + 1] = (dc - cn * dot) / r;
        } else {
            dun[i * 14 + a * 2] = ds / r;
            dun[i * 14 + a * 2 + 1] = dc / r;
        }
    }
    for (int k = 0; k < 12; ++k) drig[i * 12 + k] += dbb[k] * ((k >= 9) ? p.scale : 1.0f);
}

kernel void af2_norm_angles(
    device const float* un [[buffer(0)]],
    device float* angles [[buffer(1)]],
    constant SmParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    int t = (int)tid;
    if (t >= p.L) return;
    float s = un[t * 2], c = un[t * 2 + 1];
    float inv = rsqrt(fmax(s*s + c*c, 1e-12f));
    angles[t * 2] = s * inv;
    angles[t * 2 + 1] = c * inv;
}
