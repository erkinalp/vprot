#include "se3.cuh"
#include "rf2_ops.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cudesign {
namespace rfantibody {

namespace {

// ============================================================================
// Exact e3nn spherical harmonics (l=0,1,2, normalize=True) & Wigner-3j basis
// Verified directly against e3nn==0.5.9 + NVIDIA SE3Transformer basis.py
// ============================================================================
// Y_0 = 1/sqrt(4*pi) = 0.28209479177387814
// Y_1 = sqrt(3/(4*pi)) * (nx, ny, nz)
// Y_2 = [ sqrt(15/(4*pi)) * nx*nz,
//         sqrt(15/(4*pi)) * nx*ny,
//         sqrt(5/(16*pi)) * (2*ny^2 - nx^2 - nz^2),
//         sqrt(15/(4*pi)) * ny*nz,
//         sqrt(15/(16*pi)) * (nz^2 - nx^2) ]
//
// Basis matrices K^{d_in, d_out}_J [l, k] = sum_f Y_J[f] * Q_J[k, l, f]
// Notice:
//   basis['0,0'] (1x1x1): J=0, K_0[0,0] = Y_0 * 1.0 = 0.28209479177387814
//   basis['0,1'] (1x1x3): J=1, K_1[0,k] = Y_1[k] * (1/sqrt(3)) = 0.28209479177387814 * n[k]
//   basis['1,0'] (3x1x1): J=1, K_1[l,0] = Y_1[l] * (1/sqrt(3)) = 0.28209479177387814 * n[l]
//   basis['1,1'] (3x3x3):
//     freq=0 (J=0): K_0[l,k] = Y_0 * (1/sqrt(3)) * delta_{l,k}
//     freq=1 (J=1): K_1[l,k] = sum_f Y_1[f] * Q_1[k,l,f], where Q_1 has +-1/sqrt(6):
//       l=0,k=1: +c1*Y1[2]; l=0,k=2: -c1*Y1[1]
//       l=1,k=0: -c1*Y1[2]; l=1,k=2: +c1*Y1[0]
//       l=2,k=0: +c1*Y1[1]; l=2,k=1: -c1*Y1[0]
//       (verify: Q[k=0,l=1,f=2] = -1/sqrt(6) -> K[l=1,k=0] = -c1*Y1[2], exact!)
//     freq=2 (J=2): K_2[l,k] = sum_f Y_2[f] * Q_2[k,l,f] (symmetric 3x3!)
//       c2a = 0.18257418583505541 (1/sqrt(30)), c2b = 0.31622776601683794 (1/sqrt(10)), c2c = 0.36514837167011088 (2/sqrt(30))
//       K_2[0,0] = -c2a*Y2[2] - c2b*Y2[4]
//       K_2[1,1] = +c2c*Y2[2]
//       K_2[2,2] = -c2a*Y2[2] + c2b*Y2[4]
//       K_2[0,1] = K_2[1,0] = +c2b*Y2[1]
//       K_2[0,2] = K_2[2,0] = +c2b*Y2[0]
//       K_2[1,2] = K_2[2,1] = +c2b*Y2[3]

__global__ void compute_se3_basis_deg1_kernel(
    const float* __restrict__ rel_pos, // [E, 3]
    int E,
    float* __restrict__ basis_in0,     // [E, 1, 2, 4] or nullptr
    float* __restrict__ basis_in1,     // [E, 3, 4, 4] or nullptr
    float* __restrict__ basis_out0,    // [E, 4, 2, 1] or nullptr
    float* __restrict__ basis_out1) {  // [E, 4, 4, 3] or nullptr
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    double x = static_cast<double>(rel_pos[e * 3 + 0]);
    double y = static_cast<double>(rel_pos[e * 3 + 1]);
    double z = static_cast<double>(rel_pos[e * 3 + 2]);
    double r = sqrt(x * x + y * y + z * z);
    double inv_r = (r > 0.0) ? (1.0 / r) : 0.0;
    double nx = x * inv_r;
    double ny = y * inv_r;
    double nz = z * inv_r;

    constexpr double kY0 = 0.28209479177387814;
    constexpr double kY1 = 0.4886025119029199;
    constexpr double kY2_off = 1.0925484305920792;  // sqrt(15/(4*pi))
    constexpr double kY2_2 = 0.31539156525252005;   // sqrt(5/(16*pi))
    constexpr double kY2_4 = 0.5462742152960396;    // sqrt(15/(16*pi))

    constexpr double kInvSqrt3 = 0.57735026918962576;
    constexpr double kInvSqrt6 = 0.40824829046386302;
    constexpr double kC2a = 0.18257418583505541;
    constexpr double kC2b = 0.31622776601683794;
    constexpr double kC2c = 0.36514837167011088;

    double y1[3] = {kY1 * nx, kY1 * ny, kY1 * nz};
    double y2[5] = {
        kY2_off * nx * nz,
        kY2_off * nx * ny,
        kY2_2 * (2.0 * ny * ny - nx * nx - nz * nz),
        kY2_off * ny * nz,
        kY2_4 * (nz * nz - nx * nx),
    };

    // b00: [1, 1, 1]
    float b00 = static_cast<float>(kY0);
    // b01: [1, 1, 3] and b10: [3, 1, 1]
    float b01[3] = {
        static_cast<float>(y1[0] * kInvSqrt3),
        static_cast<float>(y1[1] * kInvSqrt3),
        static_cast<float>(y1[2] * kInvSqrt3),
    };

    // b11[l][f][k] for l=0..2, f=0..2, k=0..2
    float b11[3][3][3];
    // f = 0 (J=0)
    float d0 = static_cast<float>(kY0 * kInvSqrt3);
    b11[0][0][0] = d0; b11[0][0][1] = 0.0f; b11[0][0][2] = 0.0f;
    b11[1][0][0] = 0.0f; b11[1][0][1] = d0; b11[1][0][2] = 0.0f;
    b11[2][0][0] = 0.0f; b11[2][0][1] = 0.0f; b11[2][0][2] = d0;

    // f = 1 (J=1)
    float q1x = static_cast<float>(kInvSqrt6 * y1[0]);
    float q1y = static_cast<float>(kInvSqrt6 * y1[1]);
    float q1z = static_cast<float>(kInvSqrt6 * y1[2]);
    b11[0][1][0] = 0.0f;  b11[0][1][1] =  q1z; b11[0][1][2] = -q1y;
    b11[1][1][0] = -q1z;  b11[1][1][1] = 0.0f; b11[1][1][2] =  q1x;
    b11[2][1][0] =  q1y;  b11[2][1][1] = -q1x; b11[2][1][2] = 0.0f;

    // f = 2 (J=2)
    float k00 = static_cast<float>(-kC2a * y2[2] - kC2b * y2[4]);
    float k11 = static_cast<float>(kC2c * y2[2]);
    float k22 = static_cast<float>(-kC2a * y2[2] + kC2b * y2[4]);
    float k01 = static_cast<float>(kC2b * y2[1]);
    float k02 = static_cast<float>(kC2b * y2[0]);
    float k12 = static_cast<float>(kC2b * y2[3]);
    b11[0][2][0] = k00; b11[0][2][1] = k01; b11[0][2][2] = k02;
    b11[1][2][0] = k01; b11[1][2][1] = k11; b11[1][2][2] = k12;
    b11[2][2][0] = k02; b11[2][2][1] = k12; b11[2][2][2] = k22;

    if (basis_in0) {
        // shape [E, 1, 2, 4]: f=0 -> k=0 (b00); f=1 -> k=1..3 (b01)
        float* dst = basis_in0 + static_cast<size_t>(e) * 8;
        dst[0] = b00; dst[1] = 0.0f;   dst[2] = 0.0f;   dst[3] = 0.0f;
        dst[4] = 0.0f; dst[5] = b01[0]; dst[6] = b01[1]; dst[7] = b01[2];
    }

    if (basis_in1) {
        // shape [E, 3, 4, 4]: for each l=0..2: f=0 -> k=0 (b10[l]); f=1..3 -> k=1..3 (b11[l][f-1][0..2])
        float* dst = basis_in1 + static_cast<size_t>(e) * 48;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + l * 16;
            dl[0] = b01[l]; dl[1] = 0.0f; dl[2] = 0.0f; dl[3] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                float* df = dl + (f + 1) * 4;
                df[0] = 0.0f;
                df[1] = b11[l][f][0];
                df[2] = b11[l][f][1];
                df[3] = b11[l][f][2];
            }
        }
    }

    if (basis_out0) {
        // shape [E, 4, 2, 1]: l=0 -> f=0 (b00); l=1..3 -> f=1 (b10[l-1])
        float* dst = basis_out0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;    dst[1] = 0.0f;
        dst[2] = 0.0f;   dst[3] = b01[0];
        dst[4] = 0.0f;   dst[5] = b01[1];
        dst[6] = 0.0f;   dst[7] = b01[2];
    }

    if (basis_out1) {
        // shape [E, 4, 4, 3]: l=0 -> f=0 (b01[0..2]); l=1..3 -> f=1..3 (b11[l-1][f-1][0..2])
        float* dst = basis_out1 + static_cast<size_t>(e) * 48;
        // l = 0
        dst[0] = b01[0]; dst[1] = b01[1]; dst[2] = b01[2];
        for (int idx = 3; idx < 12; ++idx) dst[idx] = 0.0f;
        // l = 1..3
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + (l + 1) * 12;
            dl[0] = 0.0f; dl[1] = 0.0f; dl[2] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                dl[(f + 1) * 3 + 0] = b11[l][f][0];
                dl[(f + 1) * 3 + 1] = b11[l][f][1];
                dl[(f + 1) * 3 + 2] = b11[l][f][2];
            }
        }
    }
}

// Fast pure-FP32 spherical harmonics + Wigner-3j basis (avoids 1/64th-rate FP64 on L40S/Blackwell!)
__global__ void compute_se3_basis_deg1_f32_kernel(
    const float* __restrict__ rel_pos, // [E, 3]
    int E,
    float* __restrict__ basis_in0,     // [E, 1, 2, 4] or nullptr
    float* __restrict__ basis_in1,     // [E, 3, 4, 4] or nullptr
    float* __restrict__ basis_out0,    // [E, 4, 2, 1] or nullptr
    float* __restrict__ basis_out1) {  // [E, 4, 4, 3] or nullptr
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    float x = rel_pos[e * 3 + 0];
    float y = rel_pos[e * 3 + 1];
    float z = rel_pos[e * 3 + 2];
    float r2 = x * x + y * y + z * z;
    float inv_r = (r2 > 0.0f) ? rsqrtf(r2) : 0.0f;
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;

    constexpr float kY0 = 0.28209479177387814f;
    constexpr float kY1 = 0.4886025119029199f;
    constexpr float kY2_off = 1.0925484305920792f;
    constexpr float kY2_2 = 0.31539156525252005f;
    constexpr float kY2_4 = 0.5462742152960396f;

    constexpr float kInvSqrt3 = 0.57735026918962576f;
    constexpr float kInvSqrt6 = 0.40824829046386302f;
    constexpr float kC2a = 0.18257418583505541f;
    constexpr float kC2b = 0.31622776601683794f;
    constexpr float kC2c = 0.36514837167011088f;

    float y1[3] = {kY1 * nx, kY1 * ny, kY1 * nz};
    float y2_0 = kY2_off * nx * nz;
    float y2_1 = kY2_off * nx * ny;
    float y2_2 = kY2_2 * (2.0f * ny * ny - nx * nx - nz * nz);
    float y2_3 = kY2_off * ny * nz;
    float y2_4 = kY2_4 * (nz * nz - nx * nx);

    float b00 = kY0;
    float b01[3] = {y1[0] * kInvSqrt3, y1[1] * kInvSqrt3, y1[2] * kInvSqrt3};

    float b11[3][3][3];
    float d0 = kY0 * kInvSqrt3;
    b11[0][0][0] = d0;   b11[0][0][1] = 0.0f; b11[0][0][2] = 0.0f;
    b11[1][0][0] = 0.0f; b11[1][0][1] = d0;   b11[1][0][2] = 0.0f;
    b11[2][0][0] = 0.0f; b11[2][0][1] = 0.0f; b11[2][0][2] = d0;

    float q1x = kInvSqrt6 * y1[0];
    float q1y = kInvSqrt6 * y1[1];
    float q1z = kInvSqrt6 * y1[2];
    b11[0][1][0] = 0.0f; b11[0][1][1] =  q1z; b11[0][1][2] = -q1y;
    b11[1][1][0] = -q1z; b11[1][1][1] = 0.0f; b11[1][1][2] =  q1x;
    b11[2][1][0] =  q1y; b11[2][1][1] = -q1x; b11[2][1][2] = 0.0f;

    float k00 = -kC2a * y2_2 - kC2b * y2_4;
    float k11 =  kC2c * y2_2;
    float k22 = -kC2a * y2_2 + kC2b * y2_4;
    float k01 =  kC2b * y2_1;
    float k02 =  kC2b * y2_0;
    float k12 =  kC2b * y2_3;
    b11[0][2][0] = k00; b11[0][2][1] = k01; b11[0][2][2] = k02;
    b11[1][2][0] = k01; b11[1][2][1] = k11; b11[1][2][2] = k12;
    b11[2][2][0] = k02; b11[2][2][1] = k12; b11[2][2][2] = k22;

    if (basis_in0) {
        float* dst = basis_in0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;   dst[2] = 0.0f;   dst[3] = 0.0f;
        dst[4] = 0.0f; dst[5] = b01[0]; dst[6] = b01[1]; dst[7] = b01[2];
    }

    if (basis_in1) {
        float* dst = basis_in1 + static_cast<size_t>(e) * 48;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + l * 16;
            dl[0] = b01[l]; dl[1] = 0.0f; dl[2] = 0.0f; dl[3] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                float* df = dl + (f + 1) * 4;
                df[0] = 0.0f;
                df[1] = b11[l][f][0];
                df[2] = b11[l][f][1];
                df[3] = b11[l][f][2];
            }
        }
    }

    if (basis_out0) {
        float* dst = basis_out0 + static_cast<size_t>(e) * 8;
        dst[0] = b00;  dst[1] = 0.0f;
        dst[2] = 0.0f; dst[3] = b01[0];
        dst[4] = 0.0f; dst[5] = b01[1];
        dst[6] = 0.0f; dst[7] = b01[2];
    }

    if (basis_out1) {
        float* dst = basis_out1 + static_cast<size_t>(e) * 48;
        dst[0] = b01[0]; dst[1] = b01[1]; dst[2] = b01[2];
        #pragma unroll
        for (int idx = 3; idx < 12; ++idx) dst[idx] = 0.0f;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            float* dl = dst + (l + 1) * 12;
            dl[0] = 0.0f; dl[1] = 0.0f; dl[2] = 0.0f;
            #pragma unroll
            for (int f = 0; f < 3; ++f) {
                dl[(f + 1) * 3 + 0] = b11[l][f][0];
                dl[(f + 1) * 3 + 1] = b11[l][f][1];
                dl[(f + 1) * 3 + 2] = b11[l][f][2];
            }
        }
    }
}

// ============================================================================
// Edge feature population: [E, E_dim] -> [E, E_dim + 1]
// ============================================================================
__global__ void populate_edge_features_kernel(
    const float* __restrict__ e0,      // [E, E_dim]
    const float* __restrict__ rel_pos, // [E, 3]
    float* __restrict__ out,           // [E, E_dim + 1]
    int E, int E_dim, int mode) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float* src = e0 + static_cast<size_t>(e) * E_dim;
    float* dst = out + static_cast<size_t>(e) * (E_dim + 1);
    for (int c = 0; c < E_dim; ++c) dst[c] = src[c];

    float rx = rel_pos[e * 3 + 0];
    float ry = rel_pos[e * 3 + 1];
    float rz = rel_pos[e * 3 + 2];
    float r = sqrtf(rx * rx + ry * ry + rz * rz);
    float rf = 0.0f;
    if (mode == static_cast<int>(PopulateEdgeMode::LIN)) {
        rf = r;
    } else if (mode == static_cast<int>(PopulateEdgeMode::ARCSIN)) {
        float m = fmaxf(r, 4.0f) - 4.0f;
        rf = asinhf(m) / 3.0f;
    } else if (mode == static_cast<int>(PopulateEdgeMode::LOG)) {
        rf = logf(1.0f + r);
    }
    dst[E_dim] = rf;
}

// ============================================================================
// VersatileConvSE3 contraction kernel (chunked along edges)
// Performs: einsum('e i l, e o i f, e l f k -> e o k')
// where features are gathered from node_feats[src[e]]!
// ============================================================================

// Mode A: gather single degree d_in (in_dim=1 or 3) from node_feats[src[e]]
//   node_feats: [N, c_in, in_dim]
//   radial_w:   [E_chunk, c_out, c_in, freq]
//   basis:      [E_chunk, in_dim, freq, out_dim]
//   out:        [E_chunk, c_out, out_dim] (accumulate if accumulate=true, else overwrite)
__global__ void versatile_conv_single_deg_kernel(
    const float* __restrict__ node_feats, // [N, c_in, in_dim]
    const int32_t* __restrict__ src_idx,  // [E_chunk]
    const float* __restrict__ radial_w,   // [E_chunk, c_out, c_in, freq]
    const float* __restrict__ basis,      // [E_chunk, in_dim, freq, out_dim]
    float* __restrict__ out,              // [E_chunk, c_out, out_dim]
    int E_chunk, int c_in, int c_out, int in_dim, int freq, int out_dim, bool accumulate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = E_chunk * c_out * out_dim;
    if (idx >= total) return;
    int k = idx % out_dim;
    int eo = idx / out_dim;
    int o = eo % c_out;
    int e = eo / c_out;

    int s = src_idx[e];
    const float* nf = node_feats + static_cast<size_t>(s) * c_in * in_dim;
    const float* rw = radial_w + (static_cast<size_t>(e) * c_out + o) * (c_in * freq);
    const float* bs = basis + static_cast<size_t>(e) * (in_dim * freq * out_dim);

    // Cache basis[e, l, f, k] in registers outside the c_in loop (in_dim <= 3, freq <= 4)
    float b_reg[12];
    for (int f = 0; f < freq; ++f) {
        for (int l = 0; l < in_dim; ++l) {
            b_reg[f * in_dim + l] = bs[(l * freq + f) * out_dim + k];
        }
    }

    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        const float* nfi = nf + i * in_dim;
        const float* rwi = rw + i * freq;
        for (int f = 0; f < freq; ++f) {
            float bdot = 0.0f;
            for (int l = 0; l < in_dim; ++l) {
                bdot += nfi[l] * b_reg[f * in_dim + l];
            }
            acc += rwi[f] * bdot;
        }
    }
    if (accumulate) out[idx] += acc;
    else out[idx] = acc;
}

// Mode B: gather fused degrees {0, 1} (in_dim = 4, equal channels c_in) from h0[src] & h1[src]
//   h0: [N, c_in, 1], h1: [N, c_in, 3]
//   radial_w: [E_chunk, c_out, c_in, freq]
//   basis:    [E_chunk, 4, freq, out_dim]
//   out:      [E_chunk, c_out, out_dim]
__global__ void versatile_conv_fused_in_kernel(
    const float* __restrict__ h0,        // [N, c_in]
    const float* __restrict__ h1,        // [N, c_in, 3]
    const int32_t* __restrict__ src_idx, // [E_chunk]
    const float* __restrict__ radial_w,  // [E_chunk, c_out, c_in, freq]
    const float* __restrict__ basis,     // [E_chunk, 4, freq, out_dim]
    float* __restrict__ out,             // [E_chunk, c_out, out_dim]
    int E_chunk, int c_in, int c_out, int freq, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = E_chunk * c_out * out_dim;
    if (idx >= total) return;
    int k = idx % out_dim;
    int eo = idx / out_dim;
    int o = eo % c_out;
    int e = eo / c_out;

    int s = src_idx[e];
    const float* h0s = h0 + static_cast<size_t>(s) * c_in;
    const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3;
    const float* rw = radial_w + (static_cast<size_t>(e) * c_out + o) * (c_in * freq);
    const float* bs = basis + static_cast<size_t>(e) * (4 * freq * out_dim);

    // Cache basis[e, 0..3, f, k] in registers outside the c_in loop (freq <= 4)
    float b_reg[16];
    for (int f = 0; f < freq; ++f) {
        b_reg[f * 4 + 0] = bs[(0 * freq + f) * out_dim + k];
        b_reg[f * 4 + 1] = bs[(1 * freq + f) * out_dim + k];
        b_reg[f * 4 + 2] = bs[(2 * freq + f) * out_dim + k];
        b_reg[f * 4 + 3] = bs[(3 * freq + f) * out_dim + k];
    }

    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        float x0 = h0s[i];
        float x1 = h1s[i * 3 + 0];
        float x2 = h1s[i * 3 + 1];
        float x3 = h1s[i * 3 + 2];
        const float* rwi = rw + i * freq;
        for (int f = 0; f < freq; ++f) {
            float bdot = x0 * b_reg[f * 4 + 0]
                       + x1 * b_reg[f * 4 + 1]
                       + x2 * b_reg[f * 4 + 2]
                       + x3 * b_reg[f * 4 + 3];
            acc += rwi[f] * bdot;
        }
    }
    out[idx] = acc;
}

// ============================================================================
// LinearSE3 (channel mixing per degree: out[n, o, m] = sum_i W[o, i] * x[n, i, m])
// ============================================================================
__global__ void linear_se3_kernel(const float* __restrict__ x, // [N, c_in, dim]
                                  const float* __restrict__ W, // [c_out, c_in]
                                  float* __restrict__ out,     // [N, c_out, dim]
                                  int N, int c_in, int c_out, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * c_out * dim;
    if (idx >= total) return;
    int m = idx % dim;
    int no = idx / dim;
    int o = no % c_out;
    int n = no / c_out;

    const float* xn = x + static_cast<size_t>(n) * c_in * dim;
    const float* wo = W + static_cast<size_t>(o) * c_in;
    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        acc += wo[i] * xn[i * dim + m];
    }
    out[idx] = acc;
}

// Fuse Q0 [N, C_val, 1] and Q1 [N, C_val, 3] -> Q [N, C_val, 4]
__global__ void fuse_q01_kernel(const float* __restrict__ q0, // [N, C_val]
                                const float* __restrict__ q1, // [N, C_val, 3]
                                float* __restrict__ Q,        // [N, C_val, 4]
                                int N, int C_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_val) return;
    float* dst = Q + idx * 4;
    dst[0] = q0[idx];
    dst[1] = q1[idx * 3 + 0];
    dst[2] = q1[idx * 3 + 1];
    dst[3] = q1[idx * 3 + 2];
}

// ============================================================================
// Zero-DGL Fused AttentionSE3 Kernel!
// Replaces dgl.ops.e_dot_v + dgl.ops.edge_softmax + dgl.ops.copy_e_sum in ONE kernel.
// Grid: (N * num_heads), Block: 128 threads.
// Each block handles one (dst_node v, head h) over all incoming edges dst_offsets[v]..dst_offsets[v+1].
// ============================================================================
__global__ void fused_attention_se3_kernel(
    const float* __restrict__ kv,             // [E, 2 * C_val, 4] (first C_val = V, second C_val = K)
    const float* __restrict__ Q,              // [N, C_val, 4]
    const int32_t* __restrict__ dst_offsets,  // [N + 1]
    const int32_t* __restrict__ dst_edge_ids, // [E]
    float* __restrict__ z0_out,               // [N, C_val]
    float* __restrict__ z1_out,               // [N, C_val, 3]
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[64];
    __shared__ float s_warp[4 * 32];

    if (tid < d_head && d_head <= 64) {
        s_q[tid] = q_ptr[tid];
    }
    __syncthreads();

    const float* q_use = (d_head <= 64) ? s_q : q_ptr;

    // Pass 1: find max attention score over incoming edges of v
    float lmax = -FLT_MAX;
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* k_ptr = kv + (static_cast<size_t>(e) * (2 * C_val) + C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
        lmax = fmaxf(lmax, dot * inv_sqrt);
    }
    s_reduce[tid] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    if (d_head <= 32) {
        // Fast fused Pass 2: all 128 threads accumulate unnormalized weighted V + softmax denom in parallel!
        float lsum = 0.0f;
        float lacc[32];
        for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

        for (int idx = start + tid; idx < end; idx += blockDim.x) {
            int e = dst_edge_ids[idx];
            const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
            const float* v_ptr = kv_e + (h * c_per_h) * 4;
            const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
            float w = expf(dot * inv_sqrt - gmax);
            lsum += w;
            for (int d = 0; d < d_head; ++d) lacc[d] += w * v_ptr[d];
        }

        s_reduce[tid] = lsum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) s_reduce[tid] += s_reduce[tid + s];
            __syncthreads();
        }
        float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

        int lane = tid & 31;
        int warp = tid >> 5;
        for (int d = 0; d < d_head; ++d) {
            float val = lacc[d];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, off);
            }
            if (lane == 0) s_warp[warp * 32 + d] = val;
        }
        __syncthreads();

        if (tid < d_head) {
            float acc = (s_warp[0 * 32 + tid] + s_warp[1 * 32 + tid]
                       + s_warp[2 * 32 + tid] + s_warp[3 * 32 + tid]) * inv_denom;
            int c_local = tid / 4;
            int m = tid % 4;
            int c_global = h * c_per_h + c_local;
            if (m == 0) {
                z0_out[v * C_val + c_global] = acc;
            } else {
                z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
            }
        }
        return;
    }

    // Fallback for d_head > 32
    float lsum = 0.0f;
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* k_ptr = kv + (static_cast<size_t>(e) * (2 * C_val) + C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
        lsum += expf(dot * inv_sqrt - gmax);
    }
    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;
    __syncthreads();

    for (int d_out = tid; d_out < d_head; d_out += blockDim.x) {
        int c_local = d_out / 4;
        int m = d_out % 4;
        int c_global = h * c_per_h + c_local;
        float acc = 0.0f;
        for (int idx = start; idx < end; ++idx) {
            int e = dst_edge_ids[idx];
            const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
            const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * q_use[d];
            float w = expf(dot * inv_sqrt - gmax) * inv_denom;
            float v_val = kv_e[(h * c_per_h + c_local) * 4 + m];
            acc += w * v_val;
        }
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

// Residual concat: aggregate_residual(x, z, 'cat') -> [z, x] along channel dim!
__global__ void concat_channels_kernel(const float* __restrict__ a, // [N, ca, dim]
                                       const float* __restrict__ b, // [N, cb, dim]
                                       float* __restrict__ out,     // [N, ca + cb, dim]
                                       int N, int ca, int cb, int dim) {
    int ctot = ca + cb;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * ctot * dim) return;
    int m = idx % dim;
    int nc = idx / dim;
    int c = nc % ctot;
    int n = nc / ctot;
    if (c < ca) out[idx] = a[(n * ca + c) * dim + m];
    else out[idx] = b[(n * cb + (c - ca)) * dim + m];
}

// NormSE3 for degrees {0, 1} with GroupNorm(2, 2*C_hid) + ReLU
// One block per node n (threads >= C_hid, up to 256).
__global__ void norm_se3_deg1_kernel(float* __restrict__ h0,       // [N, C_hid]
                                     float* __restrict__ h1,       // [N, C_hid, 3]
                                     const float* __restrict__ gn_w, // [2 * C_hid]
                                     const float* __restrict__ gn_b, // [2 * C_hid]
                                     int N, int C_hid) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    constexpr float kNormClamp = 5.9604644775390625e-8f; // 2^-24
    constexpr float kGnEps = 1e-5f;

    extern __shared__ float smem[];
    float* norms0 = smem;               // [C_hid]
    float* norms1 = smem + C_hid;       // [C_hid]
    float* red = smem + 2 * C_hid;      // [blockDim.x]

    float* h0n = h0 + static_cast<size_t>(n) * C_hid;
    float* h1n = h1 + static_cast<size_t>(n) * C_hid * 3;

    // Group 0: degree 0 norms
    float sum0 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = fmaxf(fabsf(h0n[c]), kNormClamp);
        norms0[c] = nm;
        sum0 += nm;
    }
    red[tid] = sum0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float mean0 = red[0] / static_cast<float>(C_hid);
    __syncthreads();

    float var0 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float d = norms0[c] - mean0;
        var0 += d * d;
    }
    red[tid] = var0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float inv_std0 = rsqrtf(red[0] / static_cast<float>(C_hid) + kGnEps);
    __syncthreads();

    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = norms0[c];
        float nnm = (nm - mean0) * inv_std0 * gn_w[c] + gn_b[c];
        nnm = nnm > 0.0f ? nnm : 0.0f;
        h0n[c] = (h0n[c] / nm) * nnm;
    }

    // Group 1: degree 1 norms
    float sum1 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float vx = h1n[c * 3 + 0];
        float vy = h1n[c * 3 + 1];
        float vz = h1n[c * 3 + 2];
        float nm = fmaxf(sqrtf(vx * vx + vy * vy + vz * vz), kNormClamp);
        norms1[c] = nm;
        sum1 += nm;
    }
    red[tid] = sum1;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float mean1 = red[0] / static_cast<float>(C_hid);
    __syncthreads();

    float var1 = 0.0f;
    for (int c = tid; c < C_hid; c += blockDim.x) {
        float d = norms1[c] - mean1;
        var1 += d * d;
    }
    red[tid] = var1;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float inv_std1 = rsqrtf(red[0] / static_cast<float>(C_hid) + kGnEps);
    __syncthreads();

    for (int c = tid; c < C_hid; c += blockDim.x) {
        float nm = norms1[c];
        float nnm = (nm - mean1) * inv_std1 * gn_w[C_hid + c] + gn_b[C_hid + c];
        nnm = nnm > 0.0f ? nnm : 0.0f;
        float scale = nnm / nm;
        h1n[c * 3 + 0] *= scale;
        h1n[c * 3 + 1] *= scale;
        h1n[c * 3 + 2] *= scale;
    }
}

// Final ConvSE3 self-interaction + deterministic CSR sum_over_edge pooling:
//   out[v, o, m] = sum_{e : dst(e) = v} (edge_out[e, o, m] + (self_w @ h_dst[v])[o, m])
// Note: in ConvSE3.forward(), self_interaction is added PER EDGE before copy_e_sum, so it multiplies by in_degree[v]!
__global__ void conv_se3_pool_self_kernel(
    const float* __restrict__ edge_out,       // [E, c_out, dim]
    const float* __restrict__ self_node_out,  // [N, c_out, dim] = to_kernel_self @ h[v]
    const int32_t* __restrict__ dst_offsets,  // [N + 1]
    const int32_t* __restrict__ dst_edge_ids, // [E]
    float* __restrict__ node_out,             // [N, c_out, dim]
    int N, int c_out, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * c_out * dim;
    if (idx >= total) return;
    int m = idx % dim;
    int vo = idx / dim;
    int o = vo % c_out;
    int v = vo / c_out;

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    float deg = static_cast<float>(end - start);
    float acc = deg * self_node_out[idx];
    for (int p = start; p < end; ++p) {
        int e = dst_edge_ids[p];
        acc += edge_out[(static_cast<size_t>(e) * c_out + o) * dim + m];
    }
    node_out[idx] = acc;
}

// ============================================================================
// Factorized Exact Contraction & Online Softmax Kernels (--fast mode)
// Algebraically identical to RadialMLP.w2 + VersatileConvSE3, eliminating
// ~30x FLOPs and the entire [E, c_out*c_in*freq] HBM radial_w buffer!
// ============================================================================

__global__ void build_full_graph_dst_csr_kernel(int32_t* __restrict__ dst_offsets,
                                                int32_t* __restrict__ dst_edge_ids,
                                                int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int deg = (N > 0) ? (N - 1) : 0;
    int E = N * deg;
    if (idx <= N) {
        dst_offsets[idx] = idx * deg;
    }
    if (idx < E) {
        int v = idx / deg;
        int p = idx % deg;
        int i = (p < v) ? p : (p + 1);
        int r = (v < i) ? v : (v - 1);
        dst_edge_ids[idx] = i * deg + r;
    }
}

// Compute T0[s, o, f, m] = sum_{i=0}^{c_in-1} x0[s, i] * W2[((o*c_in + i)*2 + f)*mid + m]
__global__ void factorize_se3_in0_kernel(
    const float* __restrict__ x0,      // [N, c_in]
    const float* __restrict__ w2_in0,  // [c_out * c_in * 2, mid]
    float* __restrict__ T0,            // [N, c_out, 2, mid]
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 2 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int f = static_cast<int>(t % 2);
    t /= 2;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    const float* xs = x0 + static_cast<size_t>(s) * c_in;
    const float* wbase = w2_in0 + (static_cast<size_t>(o) * c_in * 2 + f) * mid + m;
    float acc = 0.0f;
    for (int i = 0; i < c_in; ++i) {
        acc += xs[i] * wbase[static_cast<size_t>(i) * (2 * mid)];
    }
    T0[idx] = acc;
}

// Compute Tf0[s, o, p, m] for RFdiffusion final ConvSE3 out0 (p=0: h0*f0; p=1..3: h1[p-1]*f1)
__global__ void factorize_se3_fin0_kernel(
    const float* __restrict__ h0,     // [N, c_in]
    const float* __restrict__ h1,     // [N, c_in, 3]
    const float* __restrict__ w2_f0,  // [c_out * c_in * 2, mid]
    float* __restrict__ Tf0,          // [N, c_out, 4, mid]
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 4 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int p = static_cast<int>(t % 4);
    t /= 4;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    int f = (p == 0) ? 0 : 1;
    const float* wbase = w2_f0 + (static_cast<size_t>(o) * c_in * 2 + f) * mid + m;
    float acc = 0.0f;
    if (p == 0) {
        const float* h0s = h0 + static_cast<size_t>(s) * c_in;
        for (int i = 0; i < c_in; ++i) {
            acc += h0s[i] * wbase[static_cast<size_t>(i) * (2 * mid)];
        }
    } else {
        int a = p - 1;
        const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3 + a;
        for (int i = 0; i < c_in; ++i) {
            acc += h1s[i * 3] * wbase[static_cast<size_t>(i) * (2 * mid)];
        }
    }
    Tf0[idx] = acc;
}

// Compute Tf1[s, o, p, m] for RFdiffusion final ConvSE3 out1 (p=0: h0*f0; p=1+l*3+(f-1): h1[l]*f)
__global__ void factorize_se3_fin1_kernel(
    const float* __restrict__ h0,     // [N, c_in]
    const float* __restrict__ h1,     // [N, c_in, 3]
    const float* __restrict__ w2_f1,  // [c_out * c_in * 4, mid]
    float* __restrict__ Tf1,          // [N, c_out, 10, mid]
    int N, int c_in, int c_out, int mid) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * c_out * 10 * mid;
    if (idx >= total) return;
    int m = static_cast<int>(idx % mid);
    size_t t = idx / mid;
    int p = static_cast<int>(t % 10);
    t /= 10;
    int o = static_cast<int>(t % c_out);
    int s = static_cast<int>(t / c_out);
    float acc = 0.0f;
    if (p == 0) {
        const float* h0s = h0 + static_cast<size_t>(s) * c_in;
        const float* wbase = w2_f1 + (static_cast<size_t>(o) * c_in * 4 + 0) * mid + m;
        for (int i = 0; i < c_in; ++i) {
            acc += h0s[i] * wbase[static_cast<size_t>(i) * (4 * mid)];
        }
    } else {
        int pm = p - 1;
        int l = pm / 3;
        int f = (pm % 3) + 1;
        const float* h1s = h1 + static_cast<size_t>(s) * c_in * 3 + l;
        const float* wbase = w2_f1 + (static_cast<size_t>(o) * c_in * 4 + f) * mid + m;
        for (int i = 0; i < c_in; ++i) {
            acc += h1s[i * 3] * wbase[static_cast<size_t>(i) * (4 * mid)];
        }
    }
    Tf1[idx] = acc;
}

__device__ __forceinline__ void compute_se3_sh_scalars_f32(
    float x, float y, float z,
    float& b00, float b01[3], float& d0,
    float& q1x, float& q1y, float& q1z,
    float& k00, float& k11, float& k22, float& k01, float& k02, float& k12) {
    float r2 = x * x + y * y + z * z;
    float inv_r = (r2 > 0.0f) ? rsqrtf(r2) : 0.0f;
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;

    constexpr float kY0 = 0.28209479177387814f;
    constexpr float kY1 = 0.4886025119029199f;
    constexpr float kY2_off = 1.0925484305920792f;
    constexpr float kY2_2 = 0.31539156525252005f;
    constexpr float kY2_4 = 0.5462742152960396f;
    constexpr float kInvSqrt3 = 0.57735026918962576f;
    constexpr float kInvSqrt6 = 0.40824829046386302f;
    constexpr float kC2a = 0.18257418583505541f;
    constexpr float kC2b = 0.31622776601683794f;
    constexpr float kC2c = 0.36514837167011088f;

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

// Single fused warp-per-edge kernel computing kv[e, 2*C_val, 4] from factorized T0, hid0, hid1, x1, w2_in1, rel_pos!
// Requires mid == 32 and c_in1 <= 4. Zero radial_w HBM, zero basis HBM!
__global__ void fused_se3_kv01_warp_kernel(
    const float* __restrict__ T0,              // [N, c_out, 2, 32]
    const float* __restrict__ x1,              // [N, c_in1, 3]
    const float* __restrict__ w2_in1,          // [c_out * c_in1 * 4, 32] FP32 (fits in 24KB L1!)
    const __nv_bfloat16* __restrict__ hid0,    // [E, 32]
    const __nv_bfloat16* __restrict__ hid1,    // [E, 32]
    const int32_t* __restrict__ src_idx,       // [E]
    const float* __restrict__ rel_pos,         // [E, 3]
    __half* __restrict__ kv_out,               // [E, c_out, 4] FP16 (25MB -> L2-cache resident!)
    int E, int c_out, int c_in1) {
    int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (e >= E) return;
    int m = threadIdx.x & 31;
    int s = src_idx[e];

    float h0_m = __bfloat162float(hid0[static_cast<size_t>(e) * 32 + m]);
    float h1_m = __bfloat162float(hid1[static_cast<size_t>(e) * 32 + m]);

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    compute_se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                               b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    // Precompute x1[s, i, l] * basis_in1[e, l, f, k] in warp-uniform registers (c_in1 <= 4)
    float xb0[4], xb1[4][3], xb2[4][3], xb3[4][3];
    const float* x1s = x1 + static_cast<size_t>(s) * c_in1 * 3;
    for (int i = 0; i < c_in1; ++i) {
        float vx = x1s[i * 3 + 0], vy = x1s[i * 3 + 1], vz = x1s[i * 3 + 2];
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

    const float* T0s = T0 + static_cast<size_t>(s) * c_out * 64;
    __half* kve = kv_out + static_cast<size_t>(e) * c_out * 4;

    for (int o = 0; o < c_out; ++o) {
        const float* t0o = T0s + static_cast<size_t>(o) * 64;
        float t0_0 = h0_m * t0o[m];
        float t0_1 = h0_m * t0o[32 + m];
        float p0 = t0_0 * b00;
        float p1 = t0_1 * b01[0];
        float p2 = t0_1 * b01[1];
        float p3 = t0_1 * b01[2];

        for (int i = 0; i < c_in1; ++i) {
            const float* woi = w2_in1 + static_cast<size_t>(o * c_in1 + i) * 128;
            float r0 = h1_m * woi[0 * 32 + m];
            float r1 = h1_m * woi[1 * 32 + m];
            float r2 = h1_m * woi[2 * 32 + m];
            float r3 = h1_m * woi[3 * 32 + m];
            p0 += r0 * xb0[i];
            p1 += r1 * xb1[i][0] + r2 * xb2[i][0] + r3 * xb3[i][0];
            p2 += r1 * xb1[i][1] + r2 * xb2[i][1] + r3 * xb3[i][1];
            p3 += r1 * xb1[i][2] + r2 * xb2[i][2] + r3 * xb3[i][2];
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_down_sync(0xffffffffu, p0, off);
            p1 += __shfl_down_sync(0xffffffffu, p1, off);
            p2 += __shfl_down_sync(0xffffffffu, p2, off);
            p3 += __shfl_down_sync(0xffffffffu, p3, off);
        }
        if (m == 0) {
            __half2 h01 = __floats2half2_rn(p0, p1);
            __half2 h23 = __floats2half2_rn(p2, p3);
            uint2 u;
            u.x = *reinterpret_cast<uint32_t*>(&h01);
            u.y = *reinterpret_cast<uint32_t*>(&h23);
            *reinterpret_cast<uint2*>(kve + o * 4) = u;
        }
    }
}

// Single fused warp-per-edge kernel for RFdiffusion final ConvSE3 (out0 + out1 simultaneously, zero radial_w/basis HBM!)
__global__ void fused_se3_fin_conv_warp_kernel(
    const float* __restrict__ Tf0,          // [N, l0_out, 4, 32]
    const float* __restrict__ Tf1,          // [N, l1_out, 10, 32]
    const __nv_bfloat16* __restrict__ hid0, // [E, 32]
    const __nv_bfloat16* __restrict__ hid1, // [E, 32]
    const int32_t* __restrict__ src_idx,    // [E]
    const float* __restrict__ rel_pos,      // [E, 3]
    float* __restrict__ eout0,              // [E, l0_out]
    float* __restrict__ eout1,              // [E, l1_out, 3]
    int E, int l0_out, int l1_out) {
    int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (e >= E) return;
    int m = threadIdx.x & 31;
    int s = src_idx[e];

    float h0_m = __bfloat162float(hid0[static_cast<size_t>(e) * 32 + m]);
    float h1_m = __bfloat162float(hid1[static_cast<size_t>(e) * 32 + m]);

    float b00, b01[3], d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12;
    compute_se3_sh_scalars_f32(rel_pos[e * 3 + 0], rel_pos[e * 3 + 1], rel_pos[e * 3 + 2],
                               b00, b01, d0, q1x, q1y, q1z, k00, k11, k22, k01, k02, k12);

    const float* Tf0s = Tf0 + static_cast<size_t>(s) * l0_out * 128;
    float* dst0 = eout0 + static_cast<size_t>(e) * l0_out;
    for (int o = 0; o < l0_out; ++o) {
        const float* tf = Tf0s + static_cast<size_t>(o) * 128;
        float p = h0_m * (tf[0 * 32 + m] * b00
                        + tf[1 * 32 + m] * b01[0]
                        + tf[2 * 32 + m] * b01[1]
                        + tf[3 * 32 + m] * b01[2]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        if (m == 0) dst0[o] = p;
    }

    const float* Tf1s = Tf1 + static_cast<size_t>(s) * l1_out * 320;
    float* dst1 = eout1 + static_cast<size_t>(e) * l1_out * 3;
    for (int o = 0; o < l1_out; ++o) {
        const float* tf = Tf1s + static_cast<size_t>(o) * 320;
        float t0  = tf[0 * 32 + m];
        float t10 = tf[1 * 32 + m], t11 = tf[2 * 32 + m], t12 = tf[3 * 32 + m];
        float t20 = tf[4 * 32 + m], t21 = tf[5 * 32 + m], t22 = tf[6 * 32 + m];
        float t30 = tf[7 * 32 + m], t31 = tf[8 * 32 + m], t32 = tf[9 * 32 + m];
        float p0 = h1_m * (t0 * b01[0] + t10 * d0 - t21 * q1z + t31 * q1y + t12 * k00 + t22 * k01 + t32 * k02);
        float p1 = h1_m * (t0 * b01[1] + t20 * d0 + t11 * q1z - t31 * q1x + t12 * k01 + t22 * k11 + t32 * k12);
        float p2 = h1_m * (t0 * b01[2] + t30 * d0 - t11 * q1y + t21 * q1x + t12 * k02 + t22 * k12 + t32 * k22);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_down_sync(0xffffffffu, p0, off);
            p1 += __shfl_down_sync(0xffffffffu, p1, off);
            p2 += __shfl_down_sync(0xffffffffu, p2, off);
        }
        if (m == 0) {
            dst1[o * 3 + 0] = p0;
            dst1[o * 3 + 1] = p1;
            dst1[o * 3 + 2] = p2;
        }
    }
}

// 1-Pass Online-Softmax Fused AttentionSE3 Kernel reading FP16 d_kv (L2-resident on L40S/Blackwell! d_head <= 32)
__global__ void fused_attention_se3_online_f16_kernel(
    const __half* __restrict__ kv,            // [E, 2 * C_val, 4] FP16
    const float* __restrict__ Q,              // [N, C_val, 4]
    const int32_t* __restrict__ dst_offsets,  // [N + 1]
    const int32_t* __restrict__ dst_edge_ids, // [E]
    float* __restrict__ z0_out,               // [N, C_val]
    float* __restrict__ z1_out,               // [N, C_val, 3]
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[32];
    __shared__ float s_warp[4 * 32];

    if (tid < d_head) s_q[tid] = q_ptr[tid];
    __syncthreads();

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    bool has_val = false;
    float lacc[32];
    for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const __half* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
        const __half* v_ptr = kv_e + (h * c_per_h) * 4;
        const __half* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; d += 2) {
            float2 kf = __half22float2(*reinterpret_cast<const __half2*>(k_ptr + d));
            dot += kf.x * s_q[d] + kf.y * s_q[d + 1];
        }
        float score = dot * inv_sqrt;
        if (!has_val) {
            lmax = score;
            lsum = 1.0f;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] = vf.x;
                lacc[d + 1] = vf.y;
            }
            has_val = true;
        } else if (score > lmax) {
            float sc = expf(lmax - score);
            lsum = lsum * sc + 1.0f;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] = lacc[d] * sc + vf.x;
                lacc[d + 1] = lacc[d + 1] * sc + vf.y;
            }
            lmax = score;
        } else {
            float w = expf(score - lmax);
            lsum += w;
            for (int d = 0; d < d_head; d += 2) {
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_ptr + d));
                lacc[d] += w * vf.x;
                lacc[d + 1] += w * vf.y;
            }
        }
    }

    s_reduce[tid] = has_val ? lmax : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    float alpha = has_val ? expf(lmax - gmax) : 0.0f;
    lsum *= alpha;
    for (int d = 0; d < d_head; ++d) lacc[d] *= alpha;

    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    int lane = tid & 31;
    int warp = tid >> 5;
    for (int d = 0; d < d_head; ++d) {
        float val = lacc[d];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) s_warp[warp * 32 + d] = val;
    }
    __syncthreads();

    if (tid < d_head) {
        float acc = (s_warp[0 * 32 + tid] + s_warp[1 * 32 + tid]
                   + s_warp[2 * 32 + tid] + s_warp[3 * 32 + tid]) * inv_denom;
        int c_local = tid / 4;
        int m = tid % 4;
        int c_global = h * c_per_h + c_local;
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

// 1-Pass Online-Softmax Fused AttentionSE3 Kernel (reads d_kv ONCE instead of twice! d_head <= 32)
__global__ void fused_attention_se3_online_kernel(
    const float* __restrict__ kv,             // [E, 2 * C_val, 4]
    const float* __restrict__ Q,              // [N, C_val, 4]
    const int32_t* __restrict__ dst_offsets,  // [N + 1]
    const int32_t* __restrict__ dst_edge_ids, // [E]
    float* __restrict__ z0_out,               // [N, C_val]
    float* __restrict__ z1_out,               // [N, C_val, 3]
    int N, int C_val, int num_heads) {
    int vh = blockIdx.x;
    if (vh >= N * num_heads) return;
    int v = vh / num_heads;
    int h = vh % num_heads;
    int c_per_h = C_val / num_heads;
    int d_head = c_per_h * 4;
    float inv_sqrt = rsqrtf(static_cast<float>(C_val * 4));

    int start = dst_offsets[v];
    int end = dst_offsets[v + 1];
    int deg = end - start;
    int tid = threadIdx.x;

    const float* q_ptr = Q + (static_cast<size_t>(v) * C_val + h * c_per_h) * 4;

    __shared__ float s_reduce[128];
    __shared__ float s_q[32];
    __shared__ float s_warp[4 * 32];

    if (tid < d_head) s_q[tid] = q_ptr[tid];
    __syncthreads();

    float lmax = -FLT_MAX;
    float lsum = 0.0f;
    bool has_val = false;
    float lacc[32];
    for (int d = 0; d < d_head; ++d) lacc[d] = 0.0f;

    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        int e = dst_edge_ids[idx];
        const float* kv_e = kv + static_cast<size_t>(e) * (2 * C_val) * 4;
        const float* v_ptr = kv_e + (h * c_per_h) * 4;
        const float* k_ptr = kv_e + (C_val + h * c_per_h) * 4;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += k_ptr[d] * s_q[d];
        float score = dot * inv_sqrt;
        if (!has_val) {
            lmax = score;
            lsum = 1.0f;
            for (int d = 0; d < d_head; ++d) lacc[d] = v_ptr[d];
            has_val = true;
        } else if (score > lmax) {
            float sc = expf(lmax - score);
            lsum = lsum * sc + 1.0f;
            for (int d = 0; d < d_head; ++d) lacc[d] = lacc[d] * sc + v_ptr[d];
            lmax = score;
        } else {
            float w = expf(score - lmax);
            lsum += w;
            for (int d = 0; d < d_head; ++d) lacc[d] += w * v_ptr[d];
        }
    }

    s_reduce[tid] = has_val ? lmax : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    float gmax = (deg > 0) ? s_reduce[0] : 0.0f;
    __syncthreads();

    float alpha = has_val ? expf(lmax - gmax) : 0.0f;
    lsum *= alpha;
    for (int d = 0; d < d_head; ++d) lacc[d] *= alpha;

    s_reduce[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    float inv_denom = (deg > 0 && s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    int lane = tid & 31;
    int warp = tid >> 5;
    for (int d = 0; d < d_head; ++d) {
        float val = lacc[d];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) s_warp[warp * 32 + d] = val;
    }
    __syncthreads();

    if (tid < d_head) {
        float acc = (s_warp[0 * 32 + tid] + s_warp[1 * 32 + tid]
                   + s_warp[2 * 32 + tid] + s_warp[3 * 32 + tid]) * inv_denom;
        int c_local = tid / 4;
        int m = tid % 4;
        int c_global = h * c_per_h + c_local;
        if (m == 0) {
            z0_out[v * C_val + c_global] = acc;
        } else {
            z1_out[(v * C_val + c_global) * 3 + (m - 1)] = acc;
        }
    }
}

void run_radial_mlp_hid_bf16(cublasHandle_t cublas, cudaStream_t stream,
                             const __nv_bfloat16* inv_edge_bf16, // [E, in_dim]
                             const RadialMLPWeights& w,
                             const BF16Shadow& bf16,
                             __nv_bfloat16* hid_out_bf16,        // [E, mid_dim]
                             int E, int in_dim, int mid_dim,
                             float* tmp1_f32, __nv_bfloat16* tmp2_bf16) {
    linear_bf16_f32out(cublas, stream, inv_edge_bf16, bf16.map(w.w0), w.b0, tmp1_f32, E, mid_dim, in_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln0_w, w.ln0_b, tmp2_bf16, E, mid_dim, kRfLnEps, stream);
    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w1), w.b1, tmp1_f32, E, mid_dim, mid_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln1_w, w.ln1_b, hid_out_bf16, E, mid_dim, kRfLnEps, stream);
}

// ============================================================================
// RadialProfile MLP helper (chunked along edges)
// ============================================================================
void run_radial_mlp_f32(cublasHandle_t cublas, cudaStream_t stream,
                        const float* inv_edge_feats, // [E_chunk, edge_dim+1]
                        const RadialMLPWeights& w,
                        float* out,                  // [E_chunk, out_dim]
                        int E_chunk, int in_dim, int mid_dim, int out_dim,
                        float* tmp1, float* tmp2) {
    // Layer 0: Linear -> LN -> ReLU
    linear_f32(cublas, stream, inv_edge_feats, w.w0, w.b0, tmp1, E_chunk, mid_dim, in_dim);
    launch_layernorm_f32(tmp1, w.ln0_w, w.ln0_b, tmp2, E_chunk, mid_dim, kRfLnEps, stream);
    relu_inplace_kernel<<<(E_chunk * mid_dim + 255) / 256, 256, 0, stream>>>(tmp2, E_chunk * mid_dim);

    // Layer 1: Linear -> LN -> ReLU
    linear_f32(cublas, stream, tmp2, w.w1, w.b1, tmp1, E_chunk, mid_dim, mid_dim);
    launch_layernorm_f32(tmp1, w.ln1_w, w.ln1_b, tmp2, E_chunk, mid_dim, kRfLnEps, stream);
    relu_inplace_kernel<<<(E_chunk * mid_dim + 255) / 256, 256, 0, stream>>>(tmp2, E_chunk * mid_dim);

    // Layer 2: Linear(bias=False)
    linear_f32(cublas, stream, tmp2, w.w2, nullptr, out, E_chunk, out_dim, mid_dim);
}

void run_radial_mlp_bf16(cublasHandle_t cublas, cudaStream_t stream,
                         const __nv_bfloat16* inv_edge_bf16, // [E_chunk, in_dim]
                         const RadialMLPWeights& w,
                         const BF16Shadow& bf16,
                         float* out,                         // [E_chunk, out_dim]
                         int E_chunk, int in_dim, int mid_dim, int out_dim,
                         float* tmp1_f32, __nv_bfloat16* tmp2_bf16) {
    // Layer 0: BF16 TC Linear -> fused FP32 LN + ReLU -> BF16
    linear_bf16_f32out(cublas, stream, inv_edge_bf16, bf16.map(w.w0), w.b0, tmp1_f32, E_chunk, mid_dim, in_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln0_w, w.ln0_b, tmp2_bf16, E_chunk, mid_dim, kRfLnEps, stream);

    // Layer 1: BF16 TC Linear -> fused FP32 LN + ReLU -> BF16
    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w1), w.b1, tmp1_f32, E_chunk, mid_dim, mid_dim);
    launch_layernorm_relu_to_bf16(tmp1_f32, w.ln1_w, w.ln1_b, tmp2_bf16, E_chunk, mid_dim, kRfLnEps, stream);

    // Layer 2: BF16 TC Linear(bias=False) -> FP32
    linear_bf16_f32out(cublas, stream, tmp2_bf16, bf16.map(w.w2), nullptr, out, E_chunk, out_dim, mid_dim);
}

// GPU CSR builder by destination node
__global__ void count_dst_kernel(const int32_t* __restrict__ dst, int32_t* __restrict__ counts, int E) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) atomicAdd(&counts[dst[e]], 1);
}

__global__ void exclusive_scan_small_kernel(const int32_t* __restrict__ counts,
                                            int32_t* __restrict__ offsets,
                                            int32_t* __restrict__ cursors,
                                            int N) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < N; ++i) {
            offsets[i] = acc;
            cursors[i] = acc;
            acc += counts[i];
        }
        offsets[N] = acc;
    }
}

__global__ void scatter_dst_edges_kernel(const int32_t* __restrict__ dst,
                                         int32_t* __restrict__ cursors,
                                         int32_t* __restrict__ edge_ids,
                                         int E) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) {
        int v = dst[e];
        int pos = atomicAdd(&cursors[v], 1);
        edge_ids[pos] = e;
    }
}

RadialMLPWeights bind_radial(const WeightSlab& slab, const std::string& p) {
    RadialMLPWeights r{};
    r.w0 = slab.f32(p + "radial_func.net.0.weight");
    r.b0 = slab.f32(p + "radial_func.net.0.bias");
    r.ln0_w = slab.f32(p + "radial_func.net.1.weight");
    r.ln0_b = slab.f32(p + "radial_func.net.1.bias");
    r.w1 = slab.f32(p + "radial_func.net.3.weight");
    r.b1 = slab.f32(p + "radial_func.net.3.bias");
    r.ln1_w = slab.f32(p + "radial_func.net.4.weight");
    r.ln1_b = slab.f32(p + "radial_func.net.4.bias");
    r.w2 = slab.f32(p + "radial_func.net.6.weight");
    return r;
}

} // namespace

SE3Weights bind_se3_weights(const WeightSlab& slab, const std::string& prefix, const SE3Config& cfg) {
    SE3Weights w{};
    std::string g0 = prefix + "graph_modules.0.";
    w.kv_in0 = bind_radial(slab, g0 + "to_key_value.conv_in.0.");
    w.kv_in1 = bind_radial(slab, g0 + "to_key_value.conv_in.1.");
    w.q_w0 = slab.f32(g0 + "to_query.weights.0");
    w.q_w1 = slab.f32(g0 + "to_query.weights.1");
    w.proj_w0 = slab.f32(g0 + "project.weights.0");
    w.proj_w1 = slab.f32(g0 + "project.weights.1");

    std::string g1 = prefix + "graph_modules.1.";
    w.gn_w = slab.f32(g1 + "group_norm.weight");
    w.gn_b = slab.f32(g1 + "group_norm.bias");

    std::string g2 = prefix + "graph_modules.2.";
    if (cfg.final_layer == FinalLayerMode::LIN) {
        w.fin_lin_w0 = slab.f32(g2 + "weights.0");
        w.fin_lin_w1 = slab.f32(g2 + "weights.1");
    } else {
        w.fin_conv_out0 = bind_radial(slab, g2 + "conv_out.0.");
        w.fin_conv_out1 = bind_radial(slab, g2 + "conv_out.1.");
        w.fin_self_w0 = slab.f32(g2 + "to_kernel_self.0");
        w.fin_self_w1 = slab.f32(g2 + "to_kernel_self.1");
    }
    return w;
}

void build_dst_csr(const int32_t* d_dst, int N, int E,
                   int32_t* d_dst_offsets, int32_t* d_dst_edge_ids,
                   DeviceArena& scratch, cudaStream_t stream) {
    int32_t* counts = scratch.alloc<int32_t>(N);
    int32_t* cursors = scratch.alloc<int32_t>(N);
    CUDA_CHECK(cudaMemsetAsync(counts, 0, N * sizeof(int32_t), stream));
    if (E > 0) {
        count_dst_kernel<<<(E + 255) / 256, 256, 0, stream>>>(d_dst, counts, E);
    }
    exclusive_scan_small_kernel<<<1, 1, 0, stream>>>(counts, d_dst_offsets, cursors, N);
    if (E > 0) {
        scatter_dst_edges_kernel<<<(E + 255) / 256, 256, 0, stream>>>(d_dst, cursors, d_dst_edge_ids, E);
    }
}

void build_full_graph_dst_csr(int N, int32_t* d_dst_offsets, int32_t* d_dst_edge_ids, cudaStream_t stream) {
    int total = std::max(N + 1, N * std::max(N - 1, 0));
    if (total > 0) {
        build_full_graph_dst_csr_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_dst_offsets, d_dst_edge_ids, N);
    }
}

void compute_se3_basis_deg1(const float* d_rel_pos, int E,
                            float* d_basis_in0,
                            float* d_basis_in1,
                            float* d_basis_out0,
                            float* d_basis_out1,
                            cudaStream_t stream,
                            bool fast_fp32_basis) {
    if (E <= 0) return;
    if (fast_fp32_basis) {
        compute_se3_basis_deg1_f32_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_rel_pos, E, d_basis_in0, d_basis_in1, d_basis_out0, d_basis_out1);
    } else {
        compute_se3_basis_deg1_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_rel_pos, E, d_basis_in0, d_basis_in1, d_basis_out0, d_basis_out1);
    }
}

void se3_transformer_forward_f32(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const SE3Config& cfg,
    const SE3Weights& w,
    const SE3Graph& graph,
    const float* d_x0,
    const float* d_x1,
    const float* d_e0,
    float* d_out0,
    float* d_out1,
    DeviceArena& scratch,
    const BF16Shadow* bf16) {
    int N = graph.N;
    int E = graph.E;
    int C_hid = cfg.num_channels;
    int C_val = C_hid / cfg.channels_div;
    int E_in = cfg.edge_dim + 1;
    int mid = cfg.mid_dim;
    int d_head = (C_val / cfg.num_heads) * 4;
    bool use_fast = (bf16 != nullptr && bf16->active());
    bool use_factorized = use_fast && (mid == 32) && (cfg.l1_in <= 4) && (d_head <= 32);

    // 1. Populated invariant edge features [E, edge_dim + 1]
    float* d_inv_edge = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * E_in);
    if (E > 0) {
        populate_edge_features_kernel<<<(E + 255) / 256, 256, 0, stream>>>(
            d_e0, graph.d_rel_pos, d_inv_edge, E, cfg.edge_dim, static_cast<int>(cfg.populate_edge));
    }

    // 2. ConvSE3 (to_key_value) -> d_kv (FP16 L2-resident in factorized fast mode, FP32 in exact mode)
    __half* d_kv_f16 = use_factorized ? scratch.alloc<__half>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4) : nullptr;
    float* d_kv = use_factorized ? nullptr : scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * (2 * C_val) * 4);
    __nv_bfloat16* d_inv_edge_all_bf16 = nullptr;

    if (use_factorized) {
        d_inv_edge_all_bf16 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(std::max(E, 1)) * E_in);
        if (E > 0) {
            launch_cast_f32_to_bf16(d_inv_edge, d_inv_edge_all_bf16, static_cast<size_t>(E) * E_in, stream);
            ArenaScope s_kv(scratch);
            float* d_T0 = scratch.alloc<float>(static_cast<size_t>(N) * (2 * C_val) * 2 * mid);
            size_t tot_t0 = static_cast<size_t>(N) * (2 * C_val) * 2 * mid;
            factorize_se3_in0_kernel<<<(tot_t0 + 255) / 256, 256, 0, stream>>>(
                d_x0, w.kv_in0.w2, d_T0, N, cfg.l0_in, 2 * C_val, mid);

            float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
            __nv_bfloat16* d_mlp2 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);
            __nv_bfloat16* d_hid0 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);
            __nv_bfloat16* d_hid1 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);

            run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.kv_in0, *bf16, d_hid0, E, E_in, mid, d_mlp1, d_mlp2);
            run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.kv_in1, *bf16, d_hid1, E, E_in, mid, d_mlp1, d_mlp2);

            // 128 threads = 4 warps = 4 edges per CTA
            int blocks_kv = (E + 3) / 4;
            fused_se3_kv01_warp_kernel<<<blocks_kv, 128, 0, stream>>>(
                d_T0, d_x1, w.kv_in1.w2, d_hid0, d_hid1,
                graph.d_src, graph.d_rel_pos, d_kv_f16, E, 2 * C_val, cfg.l1_in);
        }
    } else {
        ArenaScope s_kv(scratch);
        constexpr int kEdgeChunk = 32768;
        int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
        int rw0_dim = (2 * C_val) * cfg.l0_in * 2;
        int rw1_dim = (2 * C_val) * cfg.l1_in * 4;
        int rw_max = std::max(rw0_dim, rw1_dim);

        float* d_b_in0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
        float* d_b_in1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
        float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
        float* d_mlp2 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
        float* d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);
        __nv_bfloat16* d_inv_edge_c_bf16 = use_fast ? scratch.alloc<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * E_in) : nullptr;
        __nv_bfloat16* d_mlp2_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mlp2);

        for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
            int ec = std::min(kEdgeChunk, E - e0_idx);
            compute_se3_basis_deg1(graph.d_rel_pos + static_cast<size_t>(e0_idx) * 3, ec,
                                   d_b_in0, d_b_in1, nullptr, nullptr, stream, use_fast);

            const float* inv_e_c = d_inv_edge + static_cast<size_t>(e0_idx) * E_in;
            if (use_fast) {
                launch_cast_f32_to_bf16(inv_e_c, d_inv_edge_c_bf16, static_cast<size_t>(ec) * E_in, stream);
            }
            const int32_t* src_c = graph.d_src + e0_idx;
            float* kv_c = d_kv + static_cast<size_t>(e0_idx) * (2 * C_val) * 4;

            // conv_in['0'] -> overwrite kv_c
            if (use_fast) {
                run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.kv_in0, *bf16, d_rw, ec, E_in, mid, rw0_dim, d_mlp1, d_mlp2_bf16);
            } else {
                run_radial_mlp_f32(cublas, stream, inv_e_c, w.kv_in0, d_rw, ec, E_in, mid, rw0_dim, d_mlp1, d_mlp2);
            }
            int tot_kv = ec * (2 * C_val) * 4;
            versatile_conv_single_deg_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                d_x0, src_c, d_rw, d_b_in0, kv_c, ec, cfg.l0_in, 2 * C_val, 1, 2, 4, false);

            // conv_in['1'] -> accumulate into kv_c
            if (use_fast) {
                run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.kv_in1, *bf16, d_rw, ec, E_in, mid, rw1_dim, d_mlp1, d_mlp2_bf16);
            } else {
                run_radial_mlp_f32(cublas, stream, inv_e_c, w.kv_in1, d_rw, ec, E_in, mid, rw1_dim, d_mlp1, d_mlp2);
            }
            versatile_conv_single_deg_kernel<<<(tot_kv + 255) / 256, 256, 0, stream>>>(
                d_x1, src_c, d_rw, d_b_in1, kv_c, ec, cfg.l1_in, 2 * C_val, 3, 4, 4, true);
        }
    }

    // 3. Query projection (LinearSE3) + fuse Q [N, C_val, 4]
    float* d_q0 = scratch.alloc<float>(N * C_val);
    float* d_q1 = scratch.alloc<float>(N * C_val * 3);
    float* d_Q = scratch.alloc<float>(N * C_val * 4);
    linear_se3_kernel<<<(N * C_val + 255) / 256, 256, 0, stream>>>(d_x0, w.q_w0, d_q0, N, cfg.l0_in, C_val, 1);
    linear_se3_kernel<<<(N * C_val * 3 + 255) / 256, 256, 0, stream>>>(d_x1, w.q_w1, d_q1, N, cfg.l1_in, C_val, 3);
    fuse_q01_kernel<<<(N * C_val + 255) / 256, 256, 0, stream>>>(d_q0, d_q1, d_Q, N, C_val);

    // 4. Zero-DGL Fused AttentionSE3 (1-pass online softmax over L2-resident FP16 d_kv in factorized fast mode!)
    float* d_z0 = scratch.alloc<float>(N * C_val);
    float* d_z1 = scratch.alloc<float>(N * C_val * 3);
    if (use_factorized) {
        fused_attention_se3_online_f16_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv_f16, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    } else if (use_fast && d_head <= 32) {
        fused_attention_se3_online_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    } else {
        fused_attention_se3_kernel<<<N * cfg.num_heads, 128, 0, stream>>>(
            d_kv, d_Q, graph.d_dst_offsets, graph.d_dst_edge_ids, d_z0, d_z1, N, C_val, cfg.num_heads);
    }

    // 5. Residual concat [z, x] + project LinearSE3 -> h0 [N, C_hid], h1 [N, C_hid, 3]
    int cat0 = C_val + cfg.l0_in;
    int cat1 = C_val + cfg.l1_in;
    float* d_cat0 = scratch.alloc<float>(N * cat0);
    float* d_cat1 = scratch.alloc<float>(N * cat1 * 3);
    float* d_h0 = scratch.alloc<float>(N * C_hid);
    float* d_h1 = scratch.alloc<float>(N * C_hid * 3);

    concat_channels_kernel<<<(N * cat0 + 255) / 256, 256, 0, stream>>>(d_z0, d_x0, d_cat0, N, C_val, cfg.l0_in, 1);
    concat_channels_kernel<<<(N * cat1 * 3 + 255) / 256, 256, 0, stream>>>(d_z1, d_x1, d_cat1, N, C_val, cfg.l1_in, 3);

    linear_se3_kernel<<<(N * C_hid + 255) / 256, 256, 0, stream>>>(d_cat0, w.proj_w0, d_h0, N, cat0, C_hid, 1);
    linear_se3_kernel<<<(N * C_hid * 3 + 255) / 256, 256, 0, stream>>>(d_cat1, w.proj_w1, d_h1, N, cat1, C_hid, 3);

    // 6. NormSE3 (in-place on d_h0, d_h1)
    int threads = 64;
    while (threads < C_hid && threads < 256) threads <<= 1;
    size_t smem_bytes = (2 * C_hid + threads) * sizeof(float);
    norm_se3_deg1_kernel<<<N, threads, smem_bytes, stream>>>(d_h0, d_h1, w.gn_w, w.gn_b, N, C_hid);

    // 7. Final layer: LinearSE3 (RF2_Ab) or ConvSE3 (RFdiffusion_Ab)
    if (cfg.final_layer == FinalLayerMode::LIN) {
        linear_se3_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_h0, w.fin_lin_w0, d_out0, N, C_hid, cfg.l0_out, 1);
        linear_se3_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_h1, w.fin_lin_w1, d_out1, N, C_hid, cfg.l1_out, 3);
    } else {
        float* d_eout0 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l0_out);
        float* d_eout1 = scratch.alloc<float>(static_cast<size_t>(std::max(E, 1)) * cfg.l1_out * 3);

        if (use_factorized) {
            if (E > 0) {
                ArenaScope s_fin(scratch);
                float* d_Tf0 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l0_out * 4 * mid);
                float* d_Tf1 = scratch.alloc<float>(static_cast<size_t>(N) * cfg.l1_out * 10 * mid);
                size_t tot_tf0 = static_cast<size_t>(N) * cfg.l0_out * 4 * mid;
                size_t tot_tf1 = static_cast<size_t>(N) * cfg.l1_out * 10 * mid;
                factorize_se3_fin0_kernel<<<(tot_tf0 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, w.fin_conv_out0.w2, d_Tf0, N, C_hid, cfg.l0_out, mid);
                factorize_se3_fin1_kernel<<<(tot_tf1 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, w.fin_conv_out1.w2, d_Tf1, N, C_hid, cfg.l1_out, mid);

                float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(E) * mid);
                __nv_bfloat16* d_mlp2 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);
                __nv_bfloat16* d_hid0 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);
                __nv_bfloat16* d_hid1 = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(E) * mid);

                run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.fin_conv_out0, *bf16, d_hid0, E, E_in, mid, d_mlp1, d_mlp2);
                run_radial_mlp_hid_bf16(cublas, stream, d_inv_edge_all_bf16, w.fin_conv_out1, *bf16, d_hid1, E, E_in, mid, d_mlp1, d_mlp2);

                int blocks_fin = (E + 3) / 4;
                fused_se3_fin_conv_warp_kernel<<<blocks_fin, 128, 0, stream>>>(
                    d_Tf0, d_Tf1, d_hid0, d_hid1, graph.d_src, graph.d_rel_pos,
                    d_eout0, d_eout1, E, cfg.l0_out, cfg.l1_out);
            }
        } else {
            ArenaScope s_fin(scratch);
            constexpr int kEdgeChunk = 32768;
            int chunk_cap = std::min(std::max(E, 1), kEdgeChunk);
            int rw_f0 = cfg.l0_out * C_hid * 2;
            int rw_f1 = cfg.l1_out * C_hid * 4;
            int rw_max = std::max(rw_f0, rw_f1);

            float* d_b_out0 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 8);
            float* d_b_out1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * 48);
            float* d_mlp1 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
            float* d_mlp2 = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * mid);
            float* d_rw = scratch.alloc<float>(static_cast<size_t>(chunk_cap) * rw_max);
            __nv_bfloat16* d_inv_edge_c_bf16 = use_fast ? scratch.alloc<__nv_bfloat16>(static_cast<size_t>(chunk_cap) * E_in) : nullptr;
            __nv_bfloat16* d_mlp2_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mlp2);

            for (int e0_idx = 0; e0_idx < E; e0_idx += kEdgeChunk) {
                int ec = std::min(kEdgeChunk, E - e0_idx);
                compute_se3_basis_deg1(graph.d_rel_pos + static_cast<size_t>(e0_idx) * 3, ec,
                                       nullptr, nullptr, d_b_out0, d_b_out1, stream, use_fast);

                const float* inv_e_c = d_inv_edge + static_cast<size_t>(e0_idx) * E_in;
                if (use_fast) {
                    launch_cast_f32_to_bf16(inv_e_c, d_inv_edge_c_bf16, static_cast<size_t>(ec) * E_in, stream);
                }
                const int32_t* src_c = graph.d_src + e0_idx;

                if (use_fast) {
                    run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.fin_conv_out0, *bf16, d_rw, ec, E_in, mid, rw_f0, d_mlp1, d_mlp2_bf16);
                } else {
                    run_radial_mlp_f32(cublas, stream, inv_e_c, w.fin_conv_out0, d_rw, ec, E_in, mid, rw_f0, d_mlp1, d_mlp2);
                }
                int tot0 = ec * cfg.l0_out;
                versatile_conv_fused_in_kernel<<<(tot0 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, src_c, d_rw, d_b_out0,
                    d_eout0 + static_cast<size_t>(e0_idx) * cfg.l0_out,
                    ec, C_hid, cfg.l0_out, 2, 1);

                if (use_fast) {
                    run_radial_mlp_bf16(cublas, stream, d_inv_edge_c_bf16, w.fin_conv_out1, *bf16, d_rw, ec, E_in, mid, rw_f1, d_mlp1, d_mlp2_bf16);
                } else {
                    run_radial_mlp_f32(cublas, stream, inv_e_c, w.fin_conv_out1, d_rw, ec, E_in, mid, rw_f1, d_mlp1, d_mlp2);
                }
                int tot1 = ec * cfg.l1_out * 3;
                versatile_conv_fused_in_kernel<<<(tot1 + 255) / 256, 256, 0, stream>>>(
                    d_h0, d_h1, src_c, d_rw, d_b_out1,
                    d_eout1 + static_cast<size_t>(e0_idx) * cfg.l1_out * 3,
                    ec, C_hid, cfg.l1_out, 4, 3);
            }
        }

        // Self-interaction + CSR sum pooling
        float* d_self0 = scratch.alloc<float>(N * cfg.l0_out);
        float* d_self1 = scratch.alloc<float>(N * cfg.l1_out * 3);
        linear_se3_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_h0, w.fin_self_w0, d_self0, N, C_hid, cfg.l0_out, 1);
        linear_se3_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_h1, w.fin_self_w1, d_self1, N, C_hid, cfg.l1_out, 3);

        conv_se3_pool_self_kernel<<<(N * cfg.l0_out + 255) / 256, 256, 0, stream>>>(
            d_eout0, d_self0, graph.d_dst_offsets, graph.d_dst_edge_ids, d_out0, N, cfg.l0_out, 1);
        conv_se3_pool_self_kernel<<<(N * cfg.l1_out * 3 + 255) / 256, 256, 0, stream>>>(
            d_eout1, d_self1, graph.d_dst_offsets, graph.d_dst_edge_ids, d_out1, N, cfg.l1_out, 3);
    }
}

} // namespace rfantibody
} // namespace cudesign
