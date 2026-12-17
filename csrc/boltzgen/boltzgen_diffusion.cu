#include "boltzgen_engine.cuh"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace cudesign {
namespace boltzgen {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

__global__ void concat_last_dim_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ Out,
                                       int rows, int Da, int Db) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int D = Da + Db;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int r = static_cast<int>(idx / D);
    if (c < Da) Out[idx] = A[static_cast<size_t>(r) * Da + c];
    else Out[idx] = B[static_cast<size_t>(r) * Db + (c - Da)];
}

__global__ void broadcast_tok_to_atom_add_batched_kernel(float* __restrict__ atom_arr,          // [B_samp, M, D]
                                                         const float* __restrict__ tok_arr,     // [B_samp, N, D]
                                                         const int32_t* __restrict__ atom_to_tok,// [M]
                                                         int B_samp, int M, int N, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * M * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int m = static_cast<int>(tmp % M);
    int bs = static_cast<int>(tmp / M);
    int t = atom_to_tok[m];
    if (t >= 0 && t < N) {
        atom_arr[idx] += tok_arr[(static_cast<size_t>(bs) * N + t) * D + d];
    }
}

__global__ void tile_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                int B_samp, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * stride;
    if (idx < total) dst[idx] = src[idx % stride];
}

__global__ void add_bcast_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                     size_t total, size_t stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] += src[idx % stride];
}

__global__ void relu_inplace_d_kernel(float* x, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) x[idx] = x[idx] > 0.0f ? x[idx] : 0.0f;
}

// Fused AtomEncoder(structure_prediction=True) pair init:
// p[k, w, h, 16] = (pos(d) + dist(dn) + mask(v))*v + z2p[tok_q, tok_k] * (valid_q & valid_k) + cq[q] + ck[src]
__global__ void dc_atom_pair_init_kernel(
    const float* __restrict__ ref_pos,
    const float* __restrict__ atom_mask,
    const int32_t* __restrict__ ref_uid,
    const int32_t* __restrict__ atom_to_tok,
    const float* __restrict__ w_pos,
    const float* __restrict__ w_dist,
    const float* __restrict__ w_mask,
    const float* __restrict__ z2p,     // [N, N, 16]
    const float* __restrict__ cq_proj, // [M, 16]
    const float* __restrict__ ck_proj, // [M, 16]
    float* __restrict__ p_out,         // [K_win, 32, 128, 16]
    int K_win, int M, int N, int atom_z) {
    size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_pairs = static_cast<size_t>(K_win) * 32 * 128;
    if (pair_idx >= total_pairs) return;

    int h = static_cast<int>(pair_idx % 128);
    size_t tmp = pair_idx / 128;
    int w = static_cast<int>(tmp % 32);
    int k = static_cast<int>(tmp / 32);

    int q_idx = k * 32 + w;
    int src_idx = k * 32 - 48 + h;
    bool in_bounds = (src_idx >= 0 && src_idx < M);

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
    bool tok_ok = (tq >= 0 && tq < N && tk >= 0 && tk < N);
    const float* zrow = tok_ok ? (z2p + (static_cast<size_t>(tq) * N + tk) * atom_z) : nullptr;

    float* pout = p_out + pair_idx * atom_z;
    const float* cq = cq_proj + static_cast<size_t>(q_idx) * atom_z;
    const float* ck = in_bounds ? (ck_proj + static_cast<size_t>(src_idx) * atom_z) : nullptr;
    for (int c = 0; c < atom_z; ++c) {
        float val = cq[c] + (ck ? ck[c] : 0.0f) + (zrow ? zrow[c] : 0.0f);
        if (valid) {
            val += w_pos[c * 3 + 0] * dx + w_pos[c * 3 + 1] * dy + w_pos[c * 3 + 2] * dz
                 + w_dist[c] * dn + w_mask[c];
        }
        pout[c] = val;
    }
}

// Write strided slice dst[r, col_off .. col_off + sub_cols - 1] = src[r, 0 .. sub_cols - 1]
__global__ void write_strided_cols_kernel(const float* __restrict__ src,
                                          float* __restrict__ dst,
                                          size_t rows, int sub_cols, int total_cols, int col_off) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = rows * sub_cols;
    if (idx >= tot) return;
    int c = static_cast<int>(idx % sub_cols);
    size_t r = idx / sub_cols;
    dst[r * total_cols + col_off + c] = src[idx];
}

// Compute FourierEmbedding(c_noise[0]) -> [256] directly on GPU (graph-capture-safe!)
__global__ void fourier_embed_1_kernel(const float* __restrict__ d_c_noise,
                                       const float* __restrict__ w,
                                       const float* __restrict__ b,
                                       float* __restrict__ out, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        float t = d_c_noise[0];
        out[d] = cosf(kTwoPi * (b[d] + t * w[d]));
    }
}

__global__ void broadcast_add_vec_to_rows_kernel(const float* __restrict__ base, // [N, D]
                                                 const float* __restrict__ vec,  // [D]
                                                 float* __restrict__ out,        // [N, D]
                                                 int N, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * D;
    if (idx < total) out[idx] = base[idx] + vec[idx % D];
}

// Deterministic, zero-atomicAdd batched atom->token mean pooling via CSR token->atom list
__global__ void dm_atom_to_tok_pool_csr_kernel(const float* __restrict__ q_to_a,
                                               const int32_t* __restrict__ tok_off,
                                               const int32_t* __restrict__ tok_idx,
                                               float* __restrict__ a_out,
                                               int B_samp, int M, int N, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B_samp) * N * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int t = static_cast<int>(tmp % N);
    int bs = static_cast<int>(tmp / N);
    int beg = tok_off[t];
    int end = tok_off[t + 1];
    int cnt = end - beg;
    if (cnt <= 0) {
        a_out[idx] = 0.0f;
        return;
    }
    float inv = 1.0f / (static_cast<float>(cnt) + 1e-6f);
    float sum = 0.0f;
    size_t base_b = static_cast<size_t>(bs) * M;
    for (int p = beg; p < end; ++p) {
        int m = tok_idx[p];
        sum += q_to_a[(base_b + static_cast<size_t>(m)) * D + d];
    }
    a_out[idx] = sum * inv;
}

// 3x3 symmetric Jacobi eigendecomposition for host Kabsch alignment in reverse diffusion
void jacobi_sym3_bg(double A[3][3], double V[3][3], double d[3]) {
    for (int i = 0; i < 3; ++i) {
        d[i] = A[i][i];
        for (int j = 0; j < 3; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
        if (off < 1e-14) break;
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int k = 0; k < 3; ++k) {
            int p = pairs[k][0], q = pairs[k][1];
            double apq = A[p][q];
            if (std::fabs(apq) < 1e-15) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;
            double app = A[p][p], aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r == p || r == q) continue;
                double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
            }
            for (int r = 0; r < 3; ++r) {
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = c * vrp - s * vrq;
                V[r][q] = s * vrp + c * vrq;
            }
        }
    }
    for (int i = 0; i < 3; ++i) d[i] = A[i][i];
}

// Weighted Kabsch alignment: align mobile (x_noisy) onto target (x_denoised) over atom_mask
void kabsch_align_host(float* mobile, const float* target, const float* mask, int M) {
    double com_m[3] = {0, 0, 0}, com_t[3] = {0, 0, 0}, wsum = 0.0;
    for (int i = 0; i < M; ++i) {
        double w = mask[i];
        if (w <= 0.0) continue;
        wsum += w;
        for (int c = 0; c < 3; ++c) {
            com_m[c] += w * mobile[i * 3 + c];
            com_t[c] += w * target[i * 3 + c];
        }
    }
    if (wsum < 3.0) return;
    for (int c = 0; c < 3; ++c) { com_m[c] /= wsum; com_t[c] /= wsum; }

    double C[3][3] = {};
    for (int i = 0; i < M; ++i) {
        double w = mask[i];
        if (w <= 0.0) continue;
        double p[3] = {mobile[i * 3 + 0] - com_m[0], mobile[i * 3 + 1] - com_m[1], mobile[i * 3 + 2] - com_m[2]};
        double q[3] = {target[i * 3 + 0] - com_t[0], target[i * 3 + 1] - com_t[1], target[i * 3 + 2] - com_t[2]};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                C[r][c] += w * q[r] * p[c];
    }
    double CtC[3][3] = {};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                CtC[i][j] += C[k][i] * C[k][j];
    double V[3][3], evals[3];
    jacobi_sym3_bg(CtC, V, evals);
    int ord[3] = {0, 1, 2};
    for (int a = 0; a < 3; ++a)
        for (int b = a + 1; b < 3; ++b)
            if (evals[ord[b]] > evals[ord[a]]) std::swap(ord[a], ord[b]);
    double Vs[3][3], sig[3];
    for (int col = 0; col < 3; ++col) {
        sig[col] = std::sqrt(std::max(0.0, evals[ord[col]]));
        for (int row = 0; row < 3; ++row) Vs[row][col] = V[row][ord[col]];
    }
    double detV = Vs[0][0] * (Vs[1][1] * Vs[2][2] - Vs[1][2] * Vs[2][1])
                - Vs[0][1] * (Vs[1][0] * Vs[2][2] - Vs[1][2] * Vs[2][0])
                + Vs[0][2] * (Vs[1][0] * Vs[2][1] - Vs[1][1] * Vs[2][0]);
    if (detV < 0.0) {
        for (int row = 0; row < 3; ++row) Vs[row][2] = -Vs[row][2];
    }
    double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    if (sig[0] > 1e-6 && sig[1] > 1e-6) {
        double Us[3][3] = {};
        for (int col = 0; col < 2; ++col) {
            for (int row = 0; row < 3; ++row) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += C[row][k] * Vs[k][col];
                Us[row][col] = s / sig[col];
            }
        }
        Us[0][2] = Us[1][0] * Us[2][1] - Us[2][0] * Us[1][1];
        Us[1][2] = Us[2][0] * Us[0][1] - Us[0][0] * Us[2][1];
        Us[2][2] = Us[0][0] * Us[1][1] - Us[1][0] * Us[0][1];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += Us[i][k] * Vs[j][k];
                R[i][j] = s;
            }
    }
    for (int i = 0; i < M; ++i) {
        double x = mobile[i * 3 + 0] - com_m[0];
        double y = mobile[i * 3 + 1] - com_m[1];
        double z = mobile[i * 3 + 2] - com_m[2];
        mobile[i * 3 + 0] = static_cast<float>(R[0][0] * x + R[0][1] * y + R[0][2] * z + com_t[0]);
        mobile[i * 3 + 1] = static_cast<float>(R[1][0] * x + R[1][1] * y + R[1][2] * z + com_t[1]);
        mobile[i * 3 + 2] = static_cast<float>(R[2][0] * x + R[2][1] * y + R[2][2] * z + com_t[2]);
    }
}

// Build exact BoltzGen dilated Karras sigma schedule (verbatim port of diffusion.py:484-527)
std::vector<float> build_sigma_schedule(const BoltzGenSamplerParams& p) {
    int n = p.num_sampling_steps;
    if (n <= 0) throw std::runtime_error("build_sigma_schedule: num_sampling_steps must be > 0");
    std::vector<double> t(n);
    if (p.dilated_schedule) {
        double start = p.time_dilation_start;
        double end = p.time_dilation_end;
        double dilation = p.time_dilation;
        double x = end - start;
        double l = start;
        double u = 1.0 - end;
        if (l + u <= 0.0 || dilation <= 0.0 || (dilation - 1.0) * x > l + u) {
            throw std::runtime_error("build_sigma_schedule: invalid dilation parameters (dilation too large)");
        }
        double inv_dilation = 1.0 / dilation;
        double ratio = (l + u + (1.0 - dilation) * x) / (l + u);
        double inv_ratio = 1.0 / ratio;
        double lprime = l * ratio;
        double xprime = x * dilation;
        for (int i = 0; i < n; ++i) {
            double ts = (n > 1) ? static_cast<double>(i) / (n - 1) : 0.0;
            if (ts < lprime) {
                t[i] = ts * inv_ratio;
            } else if (ts < lprime + xprime) {
                t[i] = (ts - lprime) * inv_dilation + l;
            } else {
                t[i] = (ts - (lprime + xprime)) * inv_ratio + l + x;
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            t[i] = (n > 1) ? static_cast<double>(i) / (n - 1) : 0.0;
        }
    }

    double inv_rho = 1.0 / p.rho;
    double smax_r = std::pow(static_cast<double>(p.sigma_max), inv_rho);
    double smin_r = std::pow(static_cast<double>(p.sigma_min), inv_rho);
    std::vector<float> sigmas(n + 1);
    for (int i = 0; i < n; ++i) {
        double sig = std::pow(smax_r + t[i] * (smin_r - smax_r), static_cast<double>(p.rho));
        sigmas[i] = static_cast<float>(sig * p.sigma_data);
    }
    sigmas[n] = 0.0f;
    return sigmas;
}

} // namespace

// ============================================================================
// BoltzGenEngine Lifecycle & Buffer Management
// ============================================================================

BoltzGenEngine::BoltzGenEngine() {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
}

BoltzGenEngine::~BoltzGenEngine() {
    destroy_diff_graph();
    free_design_buffers();
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

void BoltzGenEngine::destroy_diff_graph() {
    if (diff_graph_exec_) { cudaGraphExecDestroy(diff_graph_exec_); diff_graph_exec_ = nullptr; }
    if (diff_graph_) { cudaGraphDestroy(diff_graph_); diff_graph_ = nullptr; }
    graph_M_ = 0;
    graph_N_ = 0;
    graph_B_ = 0;
    diff_graph_scratch_base_ = nullptr;
    if (pf_graph_exec_) { cudaGraphExecDestroy(pf_graph_exec_); pf_graph_exec_ = nullptr; }
    if (pf_graph_) { cudaGraphDestroy(pf_graph_); pf_graph_ = nullptr; }
    pf_graph_N_ = 0;
    pf_graph_scratch_used_ = 0;
    pf_graph_scratch_base_ = nullptr;
}

void BoltzGenEngine::free_design_buffers() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_s_inputs_);
    freep(d_s_trunk_);
    freep(d_z_trunk_);
    freep(d_rel_pos_);
    freep(d_s_base_);
    freep(d_dc_q_);
    freep(d_dc_c_);
    freep(d_atom_enc_bias_);
    freep(d_atom_dec_bias_);
    freep(d_tok_trans_bias_);
    freep(d_atom_mask_);
    freep(d_atom_mask_k_);
    freep(d_tok_mask_);
    freep(d_pair_mask_);
    freep(d_atom_to_tok_);
    freep(d_tok_atom_off_);
    freep(d_tok_atom_idx_);
    freep(d_step_r_in_);
    freep(d_step_c_noise_);
    freep(d_step_r_out_);
    step_batch_cap_ = 0;
    cur_M_ = 0;
    cur_N_ = 0;
}

void BoltzGenEngine::alloc_design_buffers(int M, int N) {
    if (cur_M_ == M && cur_N_ == N) return;
    destroy_diff_graph();
    free_design_buffers();
    int NN = N * N;
    int K_win = M / 32;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    CUDA_CHECK(cudaMalloc(&d_s_inputs_, static_cast<size_t>(N) * cfg_.token_s * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s_trunk_, static_cast<size_t>(N) * cfg_.token_s * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_trunk_, static_cast<size_t>(NN) * cfg_.token_z * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rel_pos_, static_cast<size_t>(NN) * cfg_.token_z * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s_base_, static_cast<size_t>(N) * cfg_.tfmr_s * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dc_q_, static_cast<size_t>(M) * cfg_.atom_s * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dc_c_, static_cast<size_t>(M) * cfg_.atom_s * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atom_enc_bias_, num_pairs * cfg_.atom_encoder_depth * cfg_.atom_encoder_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atom_dec_bias_, num_pairs * cfg_.atom_decoder_depth * cfg_.atom_decoder_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok_trans_bias_, static_cast<size_t>(NN) * cfg_.token_transformer_depth * cfg_.token_transformer_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atom_mask_, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atom_mask_k_, static_cast<size_t>(K_win) * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok_mask_, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pair_mask_, static_cast<size_t>(NN) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atom_to_tok_, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_atom_off_, (static_cast<size_t>(N) + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_atom_idx_, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_step_r_in_, static_cast<size_t>(M) * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_step_c_noise_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_step_r_out_, static_cast<size_t>(M) * 3 * sizeof(float)));
    step_batch_cap_ = 1;

    cur_M_ = M;
    cur_N_ = N;
}

void BoltzGenEngine::ensure_step_buffers(int B_samp) {
    if (B_samp <= 0) throw std::runtime_error("BoltzGenEngine: B_samp must be > 0");
    if (B_samp > step_batch_cap_) {
        if (diff_graph_exec_) { cudaGraphExecDestroy(diff_graph_exec_); diff_graph_exec_ = nullptr; }
        if (diff_graph_) { cudaGraphDestroy(diff_graph_); diff_graph_ = nullptr; }
        graph_M_ = 0; graph_N_ = 0; graph_B_ = 0;
        diff_graph_scratch_base_ = nullptr;
        if (d_step_r_in_) { cudaFree(d_step_r_in_); d_step_r_in_ = nullptr; }
        if (d_step_r_out_) { cudaFree(d_step_r_out_); d_step_r_out_ = nullptr; }
        size_t bytes = static_cast<size_t>(B_samp) * cur_M_ * 3 * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_step_r_in_, bytes));
        CUDA_CHECK(cudaMalloc(&d_step_r_out_, bytes));
        step_batch_cap_ = B_samp;
    }
    // Ensure scratch arena can hold peak batched diffusion activations without mid-capture reallocation
    size_t Bz = static_cast<size_t>(B_samp);
    size_t Mz = static_cast<size_t>(cur_M_);
    size_t Nz = static_cast<size_t>(cur_N_);
    size_t peak_atom = Bz * Mz * (24ULL * cfg_.atom_s + static_cast<size_t>(cfg_.tfmr_s)) * sizeof(float);
    size_t peak_tok = (Bz * Mz * static_cast<size_t>(cfg_.atom_s)
                     + Nz * static_cast<size_t>(cfg_.tfmr_s)
                     + Bz * (Nz * 16ULL * cfg_.tfmr_s
                             + Nz * Nz * (static_cast<size_t>(cfg_.token_transformer_heads) * 2ULL))) * sizeof(float);
    size_t need = std::max(peak_atom, peak_tok) + 64ULL * 1024 * 1024;
    if (need > scratch_.capacity()) {
        const void* old_base = scratch_.base();
        scratch_.reserve(need);
        if (scratch_.base() != old_base) {
            destroy_diff_graph();
        }
    }
}

// ============================================================================
// DiffusionConditioning + Step-Invariant SingleConditioning s_base
// ============================================================================

void BoltzGenEngine::run_diffusion_conditioning_on_device(const BoltzGenHostInputs& in, BoltzGenDebugDump* dbg) {
    ArenaScope scope(scratch_);
    int M = cur_M_;
    int N = cur_N_;
    int NN = N * N;
    int K_win = M / 32;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    // 1. PairwiseConditioning: cat(z_trunk, rel_pos) -> LN(256) -> Linear(256->128) + 2x Transition(128, 256)
    float* d_z_cond = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
    {
        ArenaScope ps(scratch_);
        float* d_cat = scratch_.alloc<float>(static_cast<size_t>(NN) * (2 * cfg_.token_z));
        size_t tot = static_cast<size_t>(NN) * (2 * cfg_.token_z);
        concat_last_dim_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_z_trunk_, d_rel_pos_, d_cat, NN, cfg_.token_z, cfg_.token_z);
        if (fast_mode_) {
            __nv_bfloat16* d_ln = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(NN) * (2 * cfg_.token_z));
            launch_layernorm_to_bf16(d_cat, w_.dc_pw_ln_w, w_.dc_pw_ln_b, d_ln, NN, 2 * cfg_.token_z, kBoltzLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, d_ln, shadow_.map(w_.dc_pw_lin_w), nullptr, d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z);
        } else {
            float* d_ln = scratch_.alloc<float>(static_cast<size_t>(NN) * (2 * cfg_.token_z));
            launch_layernorm_f32(d_cat, w_.dc_pw_ln_w, w_.dc_pw_ln_b, d_ln, NN, 2 * cfg_.token_z, stream_);
            linear_f32(cublas_, stream_, d_ln, w_.dc_pw_lin_w, nullptr, d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z);
        }
    }
    if (fast_mode_) {
        run_transition_bf16(cublas_, stream_, d_z_cond, w_.dc_pw_trans[0], shadow_, d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, scratch_, 1.0f);
        run_transition_bf16(cublas_, stream_, d_z_cond, w_.dc_pw_trans[1], shadow_, d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, scratch_, 1.0f);
    } else {
        run_transition_f32(cublas_, stream_, d_z_cond, w_.dc_pw_trans[0], d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, scratch_, 1.0f);
        run_transition_f32(cublas_, stream_, d_z_cond, w_.dc_pw_trans[1], d_z_cond, NN, cfg_.token_z, 2 * cfg_.token_z, cfg_.token_z, scratch_, 1.0f);
    }

    // 2. AtomEncoder(structure_prediction=True) -> d_dc_q_, d_dc_c_, d_p
    float* d_p = scratch_.alloc<float>(num_pairs * cfg_.atom_z);
    {
        ArenaScope as(scratch_);
        float* d_af = scratch_.alloc<float>(static_cast<size_t>(M) * 388);
        float* d_rp = scratch_.alloc<float>(static_cast<size_t>(M) * 3);
        int32_t* d_uid = scratch_.alloc<int32_t>(M);
        CUDA_CHECK(cudaMemcpyAsync(d_af, in.atom_feats.data(), static_cast<size_t>(M) * 388 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_rp, in.ref_pos.data(), static_cast<size_t>(M) * 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_uid, in.ref_space_uid.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        linear_f32(cublas_, stream_, d_af, w_.dc_ae_embed_w, w_.dc_ae_embed_b, d_dc_c_, M, cfg_.atom_s, 388);
        // q = c BEFORE adding s_to_c! (Exact match to encoders.py:555-563!)
        CUDA_CHECK(cudaMemcpyAsync(d_dc_q_, d_dc_c_, static_cast<size_t>(M) * cfg_.atom_s * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

        // c += broadcast(s_to_c_trans(s_trunk))
        float* d_s_ln = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.token_s);
        float* d_s2c = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.atom_s);
        launch_layernorm_f32(d_s_trunk_, w_.dc_ae_s2c_ln_w, w_.dc_ae_s2c_ln_b, d_s_ln, N, cfg_.token_s, stream_);
        linear_f32(cublas_, stream_, d_s_ln, w_.dc_ae_s2c_lin_w, nullptr, d_s2c, N, cfg_.atom_s, cfg_.token_s);
        size_t tot_ma = static_cast<size_t>(M) * cfg_.atom_s;
        broadcast_tok_to_atom_add_batched_kernel<<<(tot_ma + 255) / 256, 256, 0, stream_>>>(
            d_dc_c_, d_s2c, d_atom_to_tok_, 1, M, N, cfg_.atom_s);

        // z_to_p_trans(z_cond) -> [N, N, 16]
        float* d_z_ln = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
        float* d_z2p = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.atom_z);
        launch_layernorm_f32(d_z_cond, w_.dc_ae_z2p_ln_w, w_.dc_ae_z2p_ln_b, d_z_ln, NN, cfg_.token_z, stream_);
        linear_f32(cublas_, stream_, d_z_ln, w_.dc_ae_z2p_lin_w, nullptr, d_z2p, NN, cfg_.atom_z, cfg_.token_z);

        // c_to_p_trans_{q,k}(ReLU(c))
        float* d_c_relu = scratch_.alloc<float>(tot_ma);
        CUDA_CHECK(cudaMemcpyAsync(d_c_relu, d_dc_c_, tot_ma * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        relu_inplace_d_kernel<<<(tot_ma + 255) / 256, 256, 0, stream_>>>(d_c_relu, tot_ma);
        float* d_cq = scratch_.alloc<float>(static_cast<size_t>(M) * cfg_.atom_z);
        float* d_ck = scratch_.alloc<float>(static_cast<size_t>(M) * cfg_.atom_z);
        linear_f32(cublas_, stream_, d_c_relu, w_.dc_ae_c2pq_w, nullptr, d_cq, M, cfg_.atom_z, cfg_.atom_s);
        linear_f32(cublas_, stream_, d_c_relu, w_.dc_ae_c2pk_w, nullptr, d_ck, M, cfg_.atom_z, cfg_.atom_s);

        dc_atom_pair_init_kernel<<<(num_pairs + 255) / 256, 256, 0, stream_>>>(
            d_rp, d_atom_mask_, d_uid, d_atom_to_tok_,
            w_.dc_ae_pos_w, w_.dc_ae_dist_w, w_.dc_ae_mask_w,
            d_z2p, d_cq, d_ck, d_p, K_win, M, N, cfg_.atom_z);

        // p += p_mlp(p)
        size_t tot_p = num_pairs * cfg_.atom_z;
        float* d_p1 = scratch_.alloc<float>(tot_p);
        float* d_p2 = scratch_.alloc<float>(tot_p);
        CUDA_CHECK(cudaMemcpyAsync(d_p1, d_p, tot_p * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        relu_inplace_d_kernel<<<(tot_p + 255) / 256, 256, 0, stream_>>>(d_p1, tot_p);
        linear_relu_f32(cublas_, stream_, d_p1, w_.dc_ae_pmlp1_w, nullptr, d_p2, static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z);
        linear_relu_f32(cublas_, stream_, d_p2, w_.dc_ae_pmlp3_w, nullptr, d_p1, static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z);
        linear_f32(cublas_, stream_, d_p1, w_.dc_ae_pmlp5_w, nullptr, d_p, static_cast<int>(num_pairs), cfg_.atom_z, cfg_.atom_z, 1.0f);
    }

    // 3. Project per-layer attention pair biases: atom_enc_bias, atom_dec_bias, token_trans_bias
    {
        ArenaScope bs(scratch_);
        float* d_p_ln = scratch_.alloc<float>(num_pairs * cfg_.atom_z);
        float* d_sub = scratch_.alloc<float>(num_pairs * cfg_.atom_encoder_heads);
        int tot_enc_h = cfg_.atom_encoder_depth * cfg_.atom_encoder_heads;
        for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
            launch_layernorm_f32(d_p, w_.dc_atom_enc_proj_z[l].ln_w, w_.dc_atom_enc_proj_z[l].ln_b,
                                 d_p_ln, static_cast<int>(num_pairs), cfg_.atom_z, stream_);
            linear_f32(cublas_, stream_, d_p_ln, w_.dc_atom_enc_proj_z[l].lin_w, nullptr,
                       d_sub, static_cast<int>(num_pairs), cfg_.atom_encoder_heads, cfg_.atom_z);
            size_t t = num_pairs * cfg_.atom_encoder_heads;
            write_strided_cols_kernel<<<(t + 255) / 256, 256, 0, stream_>>>(
                d_sub, d_atom_enc_bias_, num_pairs, cfg_.atom_encoder_heads, tot_enc_h, l * cfg_.atom_encoder_heads);
        }
        int tot_dec_h = cfg_.atom_decoder_depth * cfg_.atom_decoder_heads;
        for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
            launch_layernorm_f32(d_p, w_.dc_atom_dec_proj_z[l].ln_w, w_.dc_atom_dec_proj_z[l].ln_b,
                                 d_p_ln, static_cast<int>(num_pairs), cfg_.atom_z, stream_);
            linear_f32(cublas_, stream_, d_p_ln, w_.dc_atom_dec_proj_z[l].lin_w, nullptr,
                       d_sub, static_cast<int>(num_pairs), cfg_.atom_decoder_heads, cfg_.atom_z);
            size_t t = num_pairs * cfg_.atom_decoder_heads;
            write_strided_cols_kernel<<<(t + 255) / 256, 256, 0, stream_>>>(
                d_sub, d_atom_dec_bias_, num_pairs, cfg_.atom_decoder_heads, tot_dec_h, l * cfg_.atom_decoder_heads);
        }
    }
    {
        ArenaScope ts(scratch_);
        float* d_z_ln = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_z);
        float* d_sub = scratch_.alloc<float>(static_cast<size_t>(NN) * cfg_.token_transformer_heads);
        int tot_tok_h = cfg_.token_transformer_depth * cfg_.token_transformer_heads;
        for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
            if (fast_mode_) {
                __nv_bfloat16* d_z_ln_b = reinterpret_cast<__nv_bfloat16*>(d_z_ln);
                launch_layernorm_to_bf16(d_z_cond, w_.dc_token_trans_proj_z[l].ln_w, w_.dc_token_trans_proj_z[l].ln_b,
                                         d_z_ln_b, NN, cfg_.token_z, kBoltzLnEps, stream_);
                linear_bf16_f32out(cublas_, stream_, d_z_ln_b, shadow_.map(w_.dc_token_trans_proj_z[l].lin_w), nullptr,
                                   d_sub, NN, cfg_.token_transformer_heads, cfg_.token_z);
            } else {
                launch_layernorm_f32(d_z_cond, w_.dc_token_trans_proj_z[l].ln_w, w_.dc_token_trans_proj_z[l].ln_b,
                                     d_z_ln, NN, cfg_.token_z, stream_);
                linear_f32(cublas_, stream_, d_z_ln, w_.dc_token_trans_proj_z[l].lin_w, nullptr,
                           d_sub, NN, cfg_.token_transformer_heads, cfg_.token_z);
            }
            size_t t = static_cast<size_t>(NN) * cfg_.token_transformer_heads;
            write_strided_cols_kernel<<<(t + 255) / 256, 256, 0, stream_>>>(
                d_sub, d_tok_trans_bias_, NN, cfg_.token_transformer_heads, tot_tok_h, l * cfg_.token_transformer_heads);
        }
    }

    // 4. Precompute step-invariant SingleConditioning prefix: s_base = single_embed(norm_single(cat(s_trunk, s_inputs)))
    {
        ArenaScope ss(scratch_);
        float* d_cat = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.tfmr_s);
        float* d_ln = scratch_.alloc<float>(static_cast<size_t>(N) * cfg_.tfmr_s);
        size_t tot = static_cast<size_t>(N) * cfg_.tfmr_s;
        concat_last_dim_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            d_s_trunk_, d_s_inputs_, d_cat, N, cfg_.token_s, cfg_.token_s);
        launch_layernorm_f32(d_cat, w_.sc_norm_w, w_.sc_norm_b, d_ln, N, cfg_.tfmr_s, stream_);
        linear_f32(cublas_, stream_, d_ln, w_.sc_embed_w, w_.sc_embed_b, d_s_base_, N, cfg_.tfmr_s, cfg_.tfmr_s);
    }

    if (dbg) {
        dbg->dc_q.resize(static_cast<size_t>(M) * cfg_.atom_s);
        dbg->dc_c.resize(static_cast<size_t>(M) * cfg_.atom_s);
        dbg->dc_tok_bias.resize(static_cast<size_t>(NN) * cfg_.token_transformer_depth * cfg_.token_transformer_heads);
        CUDA_CHECK(cudaMemcpyAsync(dbg->dc_q.data(), d_dc_q_, dbg->dc_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->dc_c.data(), d_dc_c_, dbg->dc_c.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(dbg->dc_tok_bias.data(), d_tok_trans_bias_, dbg->dc_tok_bias.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
}

// ============================================================================
// Graph-Capture-Safe DiffusionModule (score_model) Forward Step (Batched B >= 1)
// Reads d_step_r_in_ [B_samp, M, 3] and d_step_c_noise_ [1], writes d_step_r_out_ [B_samp, M, 3]
// ============================================================================

void BoltzGenEngine::run_score_model_on_device(int B_samp) {
    scratch_.reset();
    ArenaScope scope(scratch_);
    int M = cur_M_;
    int N = cur_N_;
    int BM = B_samp * M;
    int BN = B_samp * N;
    int K_win = M / 32;
    int D_a = cfg_.atom_s;
    int D_t = cfg_.tfmr_s;

    // 1. SingleConditioning(c_noise, s_base) -> d_s [N, 768] (shared across all B_samp!)
    float* d_s = scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
    {
        ArenaScope fs(scratch_);
        float* d_f = scratch_.alloc<float>(cfg_.dim_fourier);
        float* d_fln = scratch_.alloc<float>(cfg_.dim_fourier);
        float* d_f2s = scratch_.alloc<float>(D_t);
        fourier_embed_1_kernel<<<(cfg_.dim_fourier + 255) / 256, 256, 0, stream_>>>(
            d_step_c_noise_, w_.sc_fourier_w, w_.sc_fourier_b, d_f, cfg_.dim_fourier);
        launch_layernorm_f32(d_f, w_.sc_fourier_ln_w, w_.sc_fourier_ln_b, d_fln, 1, cfg_.dim_fourier, stream_);
        linear_f32(cublas_, stream_, d_fln, w_.sc_fourier_to_s_w, nullptr, d_f2s, 1, D_t, cfg_.dim_fourier);
        size_t tot_s = static_cast<size_t>(N) * D_t;
        broadcast_add_vec_to_rows_kernel<<<(tot_s + 255) / 256, 256, 0, stream_>>>(d_s_base_, d_f2s, d_s, N, D_t);
    }
    if (fast_mode_) {
        run_transition_bf16(cublas_, stream_, d_s, w_.sc_trans[0], shadow_, d_s, N, D_t, 2 * D_t, D_t, scratch_, 1.0f);
        run_transition_bf16(cublas_, stream_, d_s, w_.sc_trans[1], shadow_, d_s, N, D_t, 2 * D_t, D_t, scratch_, 1.0f);
    } else {
        run_transition_f32(cublas_, stream_, d_s, w_.sc_trans[0], d_s, N, D_t, 2 * D_t, D_t, scratch_, 1.0f);
        run_transition_f32(cublas_, stream_, d_s, w_.sc_trans[1], d_s, N, D_t, 2 * D_t, D_t, scratch_, 1.0f);
    }

    __nv_bfloat16* d_dc_c_bf16 = nullptr;
    __nv_bfloat16* d_s_bf16 = nullptr;
    if (fast_mode_) {
        d_dc_c_bf16 = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D_a);
        d_s_bf16 = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(N) * D_t);
        launch_cast_f32_to_bf16(d_dc_c_, d_dc_c_bf16, static_cast<size_t>(M) * D_a, stream_);
        launch_cast_f32_to_bf16(d_s, d_s_bf16, static_cast<size_t>(N) * D_t, stream_);
    }

    // 2. AtomAttentionEncoder(structure_prediction=True): q = tile(dc_q) + r_to_q(r_in) -> 3x AtomTransformer -> pool to a [B*N, 768]
    float* d_q = scratch_.alloc<float>(static_cast<size_t>(BM) * D_a);
    if (B_samp == 1) {
        CUDA_CHECK(cudaMemcpyAsync(d_q, d_dc_q_, static_cast<size_t>(M) * D_a * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    } else {
        size_t stride_q = static_cast<size_t>(M) * D_a;
        size_t tot_q = static_cast<size_t>(B_samp) * stride_q;
        tile_f32_kernel<<<(tot_q + 255) / 256, 256, 0, stream_>>>(d_dc_q_, d_q, B_samp, stride_q);
    }
    linear_f32(cublas_, stream_, d_step_r_in_, w_.dm_r_to_q_w, nullptr, d_q, BM, D_a, 3, /*beta=*/1.0f);

    int tot_enc_h = cfg_.atom_encoder_depth * cfg_.atom_encoder_heads;
    for (int l = 0; l < cfg_.atom_encoder_depth; ++l) {
        if (fast_mode_) {
            run_diff_transformer_layer_bf16(
                cublas_, stream_, d_q, d_dc_c_, d_dc_c_bf16, d_atom_enc_bias_, d_atom_mask_k_,
                w_.dm_atom_enc_layers[l], shadow_, K_win, 32, 128, D_a, D_a, cfg_.atom_encoder_heads,
                tot_enc_h, l * cfg_.atom_encoder_heads, /*windowed_atom_keys=*/true, scratch_, B_samp);
        } else {
            run_diff_transformer_layer_f32(
                cublas_, stream_, d_q, d_dc_c_, d_atom_enc_bias_, d_atom_mask_k_, w_.dm_atom_enc_layers[l],
                K_win, 32, 128, D_a, D_a, cfg_.atom_encoder_heads,
                tot_enc_h, l * cfg_.atom_encoder_heads, /*windowed_atom_keys=*/true, scratch_, B_samp);
        }
    }

    float* d_a = scratch_.alloc<float>(static_cast<size_t>(BN) * D_t);
    {
        ArenaScope ps(scratch_);
        float* d_q2a = scratch_.alloc<float>(static_cast<size_t>(BM) * D_t);
        if (fast_mode_) {
            linear_f32in_bf16tc_f32out(cublas_, stream_, d_q, shadow_.map(w_.dm_atom_to_tok_w), nullptr, d_q2a, BM, D_t, D_a, scratch_);
            size_t tot_ma = static_cast<size_t>(BM) * D_t;
            add_bias_relu_kernel<<<(tot_ma + 255) / 256, 256, 0, stream_>>>(d_q2a, nullptr, static_cast<size_t>(BM), D_t);
        } else {
            linear_relu_f32(cublas_, stream_, d_q, w_.dm_atom_to_tok_w, nullptr, d_q2a, BM, D_t, D_a);
        }
        size_t tot_na = static_cast<size_t>(BN) * D_t;
        dm_atom_to_tok_pool_csr_kernel<<<(tot_na + 255) / 256, 256, 0, stream_>>>(
            d_q2a, d_tok_atom_off_, d_tok_atom_idx_, d_a, B_samp, M, N, D_t);

        // a += broadcast(s_to_a_linear(s)) (s_to_a computed once on [N, 768])
        float* d_s2a = (B_samp == 1) ? d_a : scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
        float s2a_beta = (B_samp == 1) ? 1.0f : 0.0f;
        if (fast_mode_) {
            __nv_bfloat16* d_s_ln = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(N) * D_t);
            launch_layernorm_to_bf16(d_s, w_.dm_s_to_a_ln_w, w_.dm_s_to_a_ln_b, d_s_ln, N, D_t, kBoltzLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, d_s_ln, shadow_.map(w_.dm_s_to_a_lin_w), nullptr, d_s2a, N, D_t, D_t, s2a_beta);
        } else {
            float* d_s_ln = scratch_.alloc<float>(static_cast<size_t>(N) * D_t);
            launch_layernorm_f32(d_s, w_.dm_s_to_a_ln_w, w_.dm_s_to_a_ln_b, d_s_ln, N, D_t, stream_);
            linear_f32(cublas_, stream_, d_s_ln, w_.dm_s_to_a_lin_w, nullptr, d_s2a, N, D_t, D_t, s2a_beta);
        }
        if (B_samp > 1) {
            size_t tot_a = static_cast<size_t>(BN) * D_t;
            size_t stride_a = static_cast<size_t>(N) * D_t;
            add_bcast_f32_kernel<<<(tot_a + 255) / 256, 256, 0, stream_>>>(d_a, d_s2a, tot_a, stride_a);
        }
    }

    // 3. 24-layer DiffusionTransformer(dim=768, heads=16)
    int tot_tok_h = cfg_.token_transformer_depth * cfg_.token_transformer_heads;
    for (int l = 0; l < cfg_.token_transformer_depth; ++l) {
        if (fast_mode_) {
            run_diff_transformer_layer_bf16(
                cublas_, stream_, d_a, d_s, d_s_bf16, d_tok_trans_bias_, d_tok_mask_,
                w_.dm_token_layers[l], shadow_, 1, N, N, D_t, D_t, cfg_.token_transformer_heads,
                tot_tok_h, l * cfg_.token_transformer_heads, /*windowed_atom_keys=*/false, scratch_, B_samp);
        } else {
            run_diff_transformer_layer_f32(
                cublas_, stream_, d_a, d_s, d_tok_trans_bias_, d_tok_mask_, w_.dm_token_layers[l],
                1, N, N, D_t, D_t, cfg_.token_transformer_heads,
                tot_tok_h, l * cfg_.token_transformer_heads, /*windowed_atom_keys=*/false, scratch_, B_samp);
        }
    }

    // 4. a_norm -> AtomAttentionDecoder: q += broadcast(a_to_q(a_norm)) -> 3x AtomTransformer -> LN -> Linear(128->3)
    {
        ArenaScope ds(scratch_);
        float* d_a2q = scratch_.alloc<float>(static_cast<size_t>(BN) * D_a);
        if (fast_mode_) {
            __nv_bfloat16* d_a_ln = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(BN) * D_t);
            launch_layernorm_to_bf16(d_a, w_.dm_a_norm_w, w_.dm_a_norm_b, d_a_ln, BN, D_t, kBoltzLnEps, stream_);
            linear_bf16_f32out(cublas_, stream_, d_a_ln, shadow_.map(w_.dm_a_to_q_w), nullptr, d_a2q, BN, D_a, D_t);
        } else {
            float* d_a_ln = scratch_.alloc<float>(static_cast<size_t>(BN) * D_t);
            launch_layernorm_f32(d_a, w_.dm_a_norm_w, w_.dm_a_norm_b, d_a_ln, BN, D_t, stream_);
            linear_f32(cublas_, stream_, d_a_ln, w_.dm_a_to_q_w, nullptr, d_a2q, BN, D_a, D_t);
        }
        size_t tot_ma = static_cast<size_t>(BM) * D_a;
        broadcast_tok_to_atom_add_batched_kernel<<<(tot_ma + 255) / 256, 256, 0, stream_>>>(
            d_q, d_a2q, d_atom_to_tok_, B_samp, M, N, D_a);
    }

    int tot_dec_h = cfg_.atom_decoder_depth * cfg_.atom_decoder_heads;
    for (int l = 0; l < cfg_.atom_decoder_depth; ++l) {
        if (fast_mode_) {
            run_diff_transformer_layer_bf16(
                cublas_, stream_, d_q, d_dc_c_, d_dc_c_bf16, d_atom_dec_bias_, d_atom_mask_k_,
                w_.dm_atom_dec_layers[l], shadow_, K_win, 32, 128, D_a, D_a, cfg_.atom_decoder_heads,
                tot_dec_h, l * cfg_.atom_decoder_heads, /*windowed_atom_keys=*/true, scratch_, B_samp);
        } else {
            run_diff_transformer_layer_f32(
                cublas_, stream_, d_q, d_dc_c_, d_atom_dec_bias_, d_atom_mask_k_, w_.dm_atom_dec_layers[l],
                K_win, 32, 128, D_a, D_a, cfg_.atom_decoder_heads,
                tot_dec_h, l * cfg_.atom_decoder_heads, /*windowed_atom_keys=*/true, scratch_, B_samp);
        }
    }

    float* d_q_ln = scratch_.alloc<float>(static_cast<size_t>(BM) * D_a);
    launch_layernorm_f32(d_q, w_.dm_pos_ln_w, w_.dm_pos_ln_b, d_q_ln, BM, D_a, stream_);
    linear_f32(cublas_, stream_, d_q_ln, w_.dm_pos_lin_w, nullptr, d_step_r_out_, BM, 3, D_a);
}

void BoltzGenEngine::denoise_step(const float* h_r_noisy, float sigma, bool use_cuda_graph,
                                  std::vector<float>& out_x_denoised,
                                  std::vector<float>* out_r_update) {
    denoise_step_batched(1, h_r_noisy, sigma, use_cuda_graph, out_x_denoised, out_r_update);
}

void BoltzGenEngine::denoise_step_batched(int B_samp, const float* h_r_noisy, float sigma, bool use_cuda_graph,
                                          std::vector<float>& out_x_denoised,
                                          std::vector<float>* out_r_update) {
    if (cur_M_ <= 0) throw std::runtime_error("BoltzGenEngine::denoise_step_batched: call prepare_design() first");
    ensure_step_buffers(B_samp);
    int M = cur_M_;
    size_t n_floats = static_cast<size_t>(B_samp) * M * 3;
    double sd = cfg_.sigma_data;
    double sig = sigma;
    double denom = sig * sig + sd * sd;
    float c_skip = static_cast<float>((sd * sd) / denom);
    float c_out = static_cast<float>((sig * sd) / std::sqrt(denom));
    float c_in = static_cast<float>(1.0 / std::sqrt(denom));
    float c_noise = static_cast<float>(0.25 * std::log(sig / sd));

    std::vector<float> r_scaled(n_floats);
    for (size_t i = 0; i < n_floats; ++i) r_scaled[i] = h_r_noisy[i] * c_in;

    CUDA_CHECK(cudaMemcpyAsync(d_step_r_in_, r_scaled.data(), n_floats * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_step_c_noise_, &c_noise, sizeof(float), cudaMemcpyHostToDevice, stream_));

    if (use_cuda_graph) {
        if (!diff_graph_exec_ || graph_M_ != M || graph_N_ != cur_N_ || graph_B_ != B_samp ||
            diff_graph_scratch_base_ != scratch_.base()) {
            if (diff_graph_exec_) { cudaGraphExecDestroy(diff_graph_exec_); diff_graph_exec_ = nullptr; }
            if (diff_graph_) { cudaGraphDestroy(diff_graph_); diff_graph_ = nullptr; }
            run_score_model_on_device(B_samp);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            {
                StreamCaptureGuard guard(stream_);
                run_score_model_on_device(B_samp);
                guard.end(&diff_graph_);
            }
            CUDA_CHECK(cudaGraphInstantiate(&diff_graph_exec_, diff_graph_, nullptr, nullptr, 0));
            graph_M_ = M;
            graph_N_ = cur_N_;
            graph_B_ = B_samp;
            diff_graph_scratch_base_ = scratch_.base();
        }
        CUDA_CHECK(cudaGraphLaunch(diff_graph_exec_, stream_));
    } else {
        run_score_model_on_device(B_samp);
    }

    std::vector<float> r_upd(n_floats);
    CUDA_CHECK(cudaMemcpyAsync(r_upd.data(), d_step_r_out_, n_floats * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    out_x_denoised.resize(n_floats);
    for (size_t i = 0; i < n_floats; ++i) {
        out_x_denoised[i] = c_skip * h_r_noisy[i] + c_out * r_upd[i];
    }
    if (out_r_update) *out_r_update = std::move(r_upd);
}

std::vector<float> BoltzGenEngine::build_sigma_schedule(const BoltzGenSamplerParams& params) {
    return ::cudesign::boltzgen::build_sigma_schedule(params);
}

void BoltzGenEngine::sample_trajectory(const BoltzGenSamplerParams& params, uint64_t seed,
                                       bool use_cuda_graph, std::vector<float>& out_coords) {
    sample_trajectories_batched(1, params, seed, use_cuda_graph, out_coords);
}

void BoltzGenEngine::sample_trajectories_batched(int B_samp, const BoltzGenSamplerParams& params, uint64_t seed,
                                                 bool use_cuda_graph, std::vector<float>& out_coords) {
    if (cur_M_ <= 0) throw std::runtime_error("BoltzGenEngine::sample_trajectories_batched: call prepare_design() first");
    if (B_samp <= 0) throw std::runtime_error("BoltzGenEngine::sample_trajectories_batched: B_samp must be > 0");
    ensure_step_buffers(B_samp);
    int M = cur_M_;
    size_t stride = static_cast<size_t>(M) * 3;
    auto sigmas = build_sigma_schedule(params);
    int n_steps = params.num_sampling_steps;

    // Independent per-sample RNG + normal_distribution states (sample 0 uses exact `seed`
    // and never shares Box-Muller spare variates across samples, so B=1 and sample 0 of B>1 match!)
    std::vector<std::mt19937_64> rngs(static_cast<size_t>(B_samp));
    std::vector<std::normal_distribution<double>> norms(static_cast<size_t>(B_samp));
    for (int bs = 0; bs < B_samp; ++bs) {
        rngs[bs].seed(seed + static_cast<uint64_t>(bs) * 0x9E3779B97F4A7C15ULL);
    }

    std::vector<float> x(static_cast<size_t>(B_samp) * stride);
    for (int bs = 0; bs < B_samp; ++bs) {
        float* xb = x.data() + static_cast<size_t>(bs) * stride;
        for (size_t i = 0; i < stride; ++i) xb[i] = static_cast<float>(sigmas[0] * norms[bs](rngs[bs]));
    }

    std::vector<float> x_denoised;
    for (int step = 0; step < n_steps; ++step) {
        float sigma_tm = sigmas[step];
        float sigma_t = sigmas[step + 1];

        // Per-sample centering, random SO(3) augmentation, and churn/noise injection
        float gamma = (sigma_t > params.gamma_min) ? params.gamma_0 : 0.0f;
        float t_hat = sigma_tm * (1.0f + gamma);
        double ns = static_cast<double>(params.noise_scale);
        double noise_var = ns * ns * std::max(0.0, static_cast<double>(t_hat) * t_hat - static_cast<double>(sigma_tm) * sigma_tm);
        double noise_std = ns * std::sqrt(noise_var);

        for (int bs = 0; bs < B_samp; ++bs) {
            float* xb = x.data() + static_cast<size_t>(bs) * stride;
            auto& rng = rngs[bs];
            auto& norm01 = norms[bs];

            double mean[3] = {0, 0, 0}, wsum = 0.0;
            for (int i = 0; i < M; ++i) {
                if (h_atom_mask_[i] > 0.5f) {
                    wsum += 1.0;
                    for (int c = 0; c < 3; ++c) mean[c] += xb[i * 3 + c];
                }
            }
            if (wsum > 0.0) {
                for (int c = 0; c < 3; ++c) mean[c] /= wsum;
                for (int i = 0; i < M; ++i)
                    for (int c = 0; c < 3; ++c)
                        xb[i * 3 + c] -= static_cast<float>(mean[c]);
            }

            if (params.coordinate_augmentation) {
                double q[4] = {norm01(rng), norm01(rng), norm01(rng), norm01(rng)};
                double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + 1e-12;
                for (int k = 0; k < 4; ++k) q[k] /= qn;
                double r = q[0], a = q[1], b = q[2], c = q[3];
                double R[3][3] = {
                    {1 - 2 * (b * b + c * c), 2 * (a * b - c * r),     2 * (a * c + b * r)},
                    {2 * (a * b + c * r),     1 - 2 * (a * a + c * c), 2 * (b * c - a * r)},
                    {2 * (a * c - b * r),     2 * (b * c + a * r),     1 - 2 * (a * a + b * b)},
                };
                double tr[3] = {norm01(rng), norm01(rng), norm01(rng)};
                for (int i = 0; i < M; ++i) {
                    double px = xb[i * 3 + 0], py = xb[i * 3 + 1], pz = xb[i * 3 + 2];
                    xb[i * 3 + 0] = static_cast<float>(R[0][0] * px + R[0][1] * py + R[0][2] * pz + tr[0]);
                    xb[i * 3 + 1] = static_cast<float>(R[1][0] * px + R[1][1] * py + R[1][2] * pz + tr[1]);
                    xb[i * 3 + 2] = static_cast<float>(R[2][0] * px + R[2][1] * py + R[2][2] * pz + tr[2]);
                }
            }

            for (size_t i = 0; i < stride; ++i) {
                xb[i] += static_cast<float>(noise_std * norm01(rng));
            }
        }

        denoise_step_batched(B_samp, x.data(), t_hat, use_cuda_graph, x_denoised);

        if (params.alignment_reverse_diff) {
            for (int bs = 0; bs < B_samp; ++bs) {
                kabsch_align_host(x.data() + static_cast<size_t>(bs) * stride,
                                  x_denoised.data() + static_cast<size_t>(bs) * stride,
                                  h_atom_mask_.data(), M);
            }
        }

        // Euler step: x_next = x + step_scale * (sigma_t - t_hat) * (x - x_denoised) / t_hat
        float coeff = params.step_scale * (sigma_t - t_hat) / t_hat;
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = x[i] + coeff * (x[i] - x_denoised[i]);
        }
    }
    out_coords = std::move(x);
}

} // namespace boltzgen
} // namespace cudesign
