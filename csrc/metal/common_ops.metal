#include <metal_stdlib>
using namespace metal;

// High-precision FP32 erf(x) (Abramowitz & Stegun 7.1.26, max abs err <= 1.5e-7)
inline float erf_exact(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float gelu_exact(float x) {
    // Matches torch.nn.GELU(approximate='none')
    return 0.5f * x * (1.0f + erf_exact(x * 0.70710678118654752440f));
}

struct CastParams {
    uint64_t n;
};

kernel void f32_to_f16_kernel(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) {
        dst[gid] = half(src[gid]);
    }
}

struct BiasActParams {
    uint32_t rows;
    uint32_t cols;
    int32_t act;       // 0=none, 1=relu, 2=gelu
    int32_t has_bias;
};

kernel void add_bias_act_kernel(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.cols;
    if (gid >= total) return;
    uint c = gid % p.cols;
    float v = x[gid] + (p.has_bias ? bias[c] : 0.0f);
    if (p.act == 1) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if (p.act == 2) {
        v = gelu_exact(v);
    }
    x[gid] = v;
}

struct LayerNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    int32_t has_gamma;
    int32_t has_beta;
    int32_t has_mask;
};

kernel void layernorm_f32_kernel(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    device const float* xr = x + size_t(row) * p.D;
    device float* yr = y + size_t(row) * p.D;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sum += xr[i];
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(smem[0] / float(p.D) + p.eps);

    for (uint i = tid; i < p.D; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (p.has_gamma) v *= gamma[i];
        if (p.has_beta) v += beta[i];
        yr[i] = v;
    }
}

kernel void residual_layernorm_f32_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* row_mask [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    device const float* ar = a + size_t(row) * p.D;
    device const float* br = b + size_t(row) * p.D;
    device float* yr = y + size_t(row) * p.D;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        sum += ar[i] + br[i];
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float d = (ar[i] + br[i]) - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(smem[0] / float(p.D) + p.eps);
    float m = p.has_mask ? row_mask[row] : 1.0f;

    for (uint i = tid; i < p.D; i += tg_size) {
        float v = ((ar[i] + br[i]) - mean) * inv_std;
        if (p.has_gamma) v *= gamma[i];
        if (p.has_beta) v += beta[i];
        yr[i] = m * v;
    }
}

struct ElemParams {
    uint64_t total;
    uint64_t cond_stride;
};

kernel void relu_inplace_kernel(
    device float* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) {
        float v = x[gid];
        x[gid] = (v > 0.0f) ? v : 0.0f;
    }
}

struct BnParams {
    uint64_t rows;
    uint32_t C;
    float eps;
};

kernel void batchnorm1d_eval_resadd_kernel(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device const float* running_mean [[buffer(3)]],
    device const float* running_var [[buffer(4)]],
    device float* dst [[buffer(5)]],
    constant BnParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = p.rows * uint64_t(p.C);
    if (gid >= total) return;
    uint c = gid % p.C;
    float inv_std = rsqrt(running_var[c] + p.eps);
    float y = (X[gid] - running_mean[c]) * inv_std * W[c] + B[c];
    dst[gid] += y;
}

kernel void adaln_combine_kernel(
    device const float* a_norm [[buffer(0)]],
    device const float* scale_lin [[buffer(1)]],
    device const float* bias_lin [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    uint64_t ci = (p.cond_stride > 0) ? (gid % p.cond_stride) : gid;
    float sig = 1.0f / (1.0f + exp(-scale_lin[ci]));
    out[gid] = sig * a_norm[gid] + bias_lin[ci];
}

struct SwiGluParams {
    uint64_t M;
    uint32_t H;
};

kernel void swiglu_mul_kernel(
    device const float* sw_in [[buffer(0)]],
    device const float* ab_in [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint64_t total = p.M * uint64_t(p.H);
    if (gid >= total) return;
    uint64_t r = gid / p.H;
    uint c = gid % p.H;
    float x = sw_in[r * uint64_t(2 * p.H) + c];
    float g = sw_in[r * uint64_t(2 * p.H) + p.H + c];
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = (silu_g * x) * ab_in[gid];
}

kernel void sigmoid_gate_resadd_kernel(
    device float* a [[buffer(0)]],
    device const float* proj_s [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    uint64_t ci = (p.cond_stride > 0) ? (gid % p.cond_stride) : gid;
    float g = 1.0f / (1.0f + exp(-proj_s[ci]));
    a[gid] += g * delta[gid];
}

kernel void sigmoid_mul_inplace_kernel(
    device float* o [[buffer(0)]],
    device const float* g_lin [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    float g = 1.0f / (1.0f + exp(-g_lin[gid]));
    o[gid] *= g;
}

kernel void add_inplace_kernel(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) {
        dst[gid] += src[gid];
    }
}
