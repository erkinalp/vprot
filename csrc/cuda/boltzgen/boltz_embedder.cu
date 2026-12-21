#include "boltz_embedder.cuh"

namespace cudesign {
namespace boltzgen {

namespace {

__global__ void relu_inplace_kernel(float* x, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v = x[idx];
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

// Fused AtomEncoder pair init: p[k, w, h, 16] = (pos(d) + dist(dn) + mask(v))*v + cq[q] + ck[src]
__global__ void atom_pair_init_kernel(
    const float* __restrict__ ref_pos,        // [M, 3]
    const float* __restrict__ atom_mask,      // [M]
    const int32_t* __restrict__ ref_uid,      // [M]
    const float* __restrict__ w_pos,          // [16, 3]
    const float* __restrict__ w_dist,         // [16]
    const float* __restrict__ w_mask,         // [16]
    const float* __restrict__ cq_proj,        // [M, 16] = c_to_p_trans_q(ReLU(c))
    const float* __restrict__ ck_proj,        // [M, 16] = c_to_p_trans_k(ReLU(c))
    float* __restrict__ p_out,                // [K_win, 32, 128, 16]
    int K_win, int M, int atom_z) {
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

    float* pout = p_out + pair_idx * atom_z;
    const float* cq = cq_proj + static_cast<size_t>(q_idx) * atom_z;
    const float* ck = in_bounds ? (ck_proj + static_cast<size_t>(src_idx) * atom_z) : nullptr;
    for (int c = 0; c < atom_z; ++c) {
        float val = cq[c] + (ck ? ck[c] : 0.0f);
        if (valid) {
            val += w_pos[c * 3 + 0] * dx + w_pos[c * 3 + 1] * dy + w_pos[c * 3 + 2] * dz
                 + w_dist[c] * dn + w_mask[c];
        }
        pout[c] = val;
    }
}

// Deterministic zero-atomicAdd atom->token mean pooling (1 block per token, ascending atom order)
__global__ void atom_to_token_pool_det_kernel(const float* __restrict__ q_to_a,       // [M, D]
                                              const int32_t* __restrict__ atom_to_tok,// [M]
                                              float* __restrict__ a_out,              // [N, D]
                                              int M, int N, int D) {
    int t = blockIdx.x;
    if (t >= N) return;
    extern __shared__ float smem[];
    float* s_acc = smem; // [D]
    __shared__ int s_tok[256];
    __shared__ int s_atoms[256];
    __shared__ int s_n_hit;
    __shared__ int s_total_cnt;

    for (int d = threadIdx.x; d < D; d += blockDim.x) s_acc[d] = 0.0f;
    if (threadIdx.x == 0) s_total_cnt = 0;
    __syncthreads();

    for (int m0 = 0; m0 < M; m0 += 256) {
        int m = m0 + threadIdx.x;
        s_tok[threadIdx.x] = (m < M) ? atom_to_tok[m] : -1;
        __syncthreads();

        if (threadIdx.x == 0) {
            int n_hit = 0;
            int lim = (m0 + 256 <= M) ? 256 : (M - m0);
            for (int i = 0; i < lim; ++i) {
                if (s_tok[i] == t) s_atoms[n_hit++] = m0 + i;
            }
            s_n_hit = n_hit;
            s_total_cnt += n_hit;
        }
        __syncthreads();

        int n_hit = s_n_hit;
        for (int k = 0; k < n_hit; ++k) {
            const float* row = q_to_a + static_cast<size_t>(s_atoms[k]) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                s_acc[d] += row[d];
            }
        }
        __syncthreads();
    }

    float inv = (s_total_cnt > 0) ? (1.0f / (static_cast<float>(s_total_cnt) + 1e-6f)) : 0.0f;
    float* out_row = a_out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out_row[d] = s_acc[d] * inv;
    }
}

__global__ void add_token_conditionings_kernel(
    float* __restrict__ s,                   // [N, D]
    const int32_t* __restrict__ method_feat, // [N]
    const float* __restrict__ method_w,      // [12, D]
    const int32_t* __restrict__ modified,    // [N]
    const float* __restrict__ modified_w,    // [2, D]
    const float* __restrict__ cyclic,        // [N]
    const float* __restrict__ cyclic_w,      // [D]
    const int32_t* __restrict__ mol_type,    // [N]
    const float* __restrict__ mol_type_w,    // [4, D]
    const int32_t* __restrict__ design_mask, // [N]
    const float* __restrict__ design_w,      // [2, D]
    const int32_t* __restrict__ binding_type,// [N]
    const float* __restrict__ binding_w,     // [3, D]
    const int32_t* __restrict__ ss_type,     // [N]
    const float* __restrict__ ss_w,          // [4, D]
    int N, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    int n = static_cast<int>(idx / D);

    float acc = s[idx];
    if (method_w && method_feat) {
        int v = method_feat[n];
        if (v >= 0 && v < 12) acc += method_w[static_cast<size_t>(v) * D + d];
    }
    if (modified_w && modified) {
        int v = modified[n];
        if (v >= 0 && v < 2) acc += modified_w[static_cast<size_t>(v) * D + d];
    }
    if (cyclic_w && cyclic) {
        float cyc = fminf(cyclic[n], 1.0f);
        acc += cyclic_w[d] * cyc;
    }
    if (mol_type_w && mol_type) {
        int v = mol_type[n];
        if (v >= 0 && v < 4) acc += mol_type_w[static_cast<size_t>(v) * D + d];
    }
    if (design_w && design_mask) {
        int v = design_mask[n];
        if (v >= 0 && v < 2) acc += design_w[static_cast<size_t>(v) * D + d];
    }
    if (binding_w && binding_type) {
        int v = binding_type[n];
        if (v >= 0 && v < 3) acc += binding_w[static_cast<size_t>(v) * D + d];
    }
    if (ss_w && ss_type) {
        int v = ss_type[n];
        if (v >= 0 && v < 4) acc += ss_w[static_cast<size_t>(v) * D + d];
    }
    s[idx] = acc;
}

} // namespace

InputEmbedderWeights bind_input_embedder(const WeightSlab& slab, const InputEmbedderConfig& cfg,
                                         const std::string& pfx) {
    InputEmbedderWeights w;
    w.embed_atom_w = slab.f32(pfx + "atom_encoder.embed_atom_features.weight");
    w.embed_atom_b = slab.f32(pfx + "atom_encoder.embed_atom_features.bias");
    w.pair_ref_pos_w = slab.f32(pfx + "atom_encoder.embed_atompair_ref_pos.weight");
    w.pair_ref_dist_w = slab.f32(pfx + "atom_encoder.embed_atompair_ref_dist.weight");
    w.pair_mask_w = slab.f32(pfx + "atom_encoder.embed_atompair_mask.weight");
    w.c_to_p_k_w = slab.f32(pfx + "atom_encoder.c_to_p_trans_k.1.weight");
    w.c_to_p_q_w = slab.f32(pfx + "atom_encoder.c_to_p_trans_q.1.weight");
    w.p_mlp_1_w = slab.f32(pfx + "atom_encoder.p_mlp.1.weight");
    w.p_mlp_3_w = slab.f32(pfx + "atom_encoder.p_mlp.3.weight");
    w.p_mlp_5_w = slab.f32(pfx + "atom_encoder.p_mlp.5.weight");

    w.enc_proj_z_ln_w = slab.f32(pfx + "atom_enc_proj_z.0.weight");
    w.enc_proj_z_ln_b = slab.f32(pfx + "atom_enc_proj_z.0.bias");
    w.enc_proj_z_w = slab.f32(pfx + "atom_enc_proj_z.1.weight");

    w.atom_layers.resize(cfg.atom_encoder_depth);
    for (int l = 0; l < cfg.atom_encoder_depth; ++l) {
        std::string lpfx = pfx + "atom_attention_encoder.atom_encoder.diffusion_transformer.layers."
                         + std::to_string(l) + ".";
        w.atom_layers[l] = bind_diff_transformer_layer(slab, lpfx);
    }
    w.atom_to_token_w = slab.f32(pfx + "atom_attention_encoder.atom_to_token_trans.0.weight");

    w.res_type_w = slab.f32(pfx + "res_type_encoding.weight");
    w.msa_profile_w = slab.f32(pfx + "msa_profile_encoding.weight");
    if (cfg.add_method_conditioning) w.method_emb_w = slab.f32(pfx + "method_conditioning_init.weight");
    if (cfg.add_modified_flag) w.modified_emb_w = slab.f32(pfx + "modified_conditioning_init.weight");
    if (cfg.add_cyclic_flag) w.cyclic_w = slab.f32(pfx + "cyclic_conditioning_init.weight");
    if (cfg.add_mol_type_feat) w.mol_type_emb_w = slab.f32(pfx + "mol_type_conditioning_init.weight");
    if (cfg.add_design_mask_flag) w.design_mask_emb_w = slab.f32(pfx + "design_mask_conditioning_init.weight");
    if (cfg.add_binding_specification) w.binding_emb_w = slab.f32(pfx + "binding_specification_conditioning_init.weight");
    if (cfg.add_ss_specification) w.ss_emb_w = slab.f32(pfx + "ss_specification_init.weight");
    return w;
}

void run_input_embedder_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const InputEmbedderDeviceInputs& in,
                            const InputEmbedderWeights& w,
                            const InputEmbedderConfig& cfg,
                            float* d_s_out,
                            DeviceArena& scratch) {
    ArenaScope scope(scratch);
    int M = in.M;
    int N = in.N;
    int K_win = M / 32;
    int D_a = cfg.atom_s;
    int D_z = cfg.atom_z;
    int D_t = cfg.token_s;
    int n_bias_ch = cfg.atom_encoder_depth * cfg.atom_encoder_heads;
    size_t num_pairs = static_cast<size_t>(K_win) * 32 * 128;

    // 1. AtomEncoder: c = embed_atom_features(atom_feats), q = c
    float* d_c = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
    float* d_q = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
    linear_f32(cublas, stream, in.d_atom_feats, w.embed_atom_w, w.embed_atom_b, d_c, M, D_a, cfg.atom_feature_dim);
    CUDA_CHECK(cudaMemcpyAsync(d_q, d_c, static_cast<size_t>(M) * D_a * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    // Pre-project ReLU(c) for q and k atom-pair terms
    float* d_p = scratch.alloc<float>(num_pairs * D_z);
    {
        ArenaScope sp(scratch);
        float* d_c_relu = scratch.alloc<float>(static_cast<size_t>(M) * D_a);
        CUDA_CHECK(cudaMemcpyAsync(d_c_relu, d_c, static_cast<size_t>(M) * D_a * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(static_cast<size_t>(M) * D_a + 255) / 256, 256, 0, stream>>>(
            d_c_relu, static_cast<size_t>(M) * D_a);

        float* d_cq = scratch.alloc<float>(static_cast<size_t>(M) * D_z);
        float* d_ck = scratch.alloc<float>(static_cast<size_t>(M) * D_z);
        linear_f32(cublas, stream, d_c_relu, w.c_to_p_q_w, nullptr, d_cq, M, D_z, D_a);
        linear_f32(cublas, stream, d_c_relu, w.c_to_p_k_w, nullptr, d_ck, M, D_z, D_a);

        atom_pair_init_kernel<<<(num_pairs + 255) / 256, 256, 0, stream>>>(
            in.d_ref_pos, in.d_atom_pad_mask, in.d_ref_space_uid,
            w.pair_ref_pos_w, w.pair_ref_dist_w, w.pair_mask_w,
            d_cq, d_ck, d_p, K_win, M, D_z);

        // p = p + p_mlp(p): ReLU -> L1 -> ReLU -> L3 -> ReLU -> L5
        float* d_p1 = scratch.alloc<float>(num_pairs * D_z);
        float* d_p2 = scratch.alloc<float>(num_pairs * D_z);
        CUDA_CHECK(cudaMemcpyAsync(d_p1, d_p, num_pairs * D_z * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        relu_inplace_kernel<<<(num_pairs * D_z + 255) / 256, 256, 0, stream>>>(d_p1, num_pairs * D_z);
        linear_relu_f32(cublas, stream, d_p1, w.p_mlp_1_w, nullptr, d_p2, static_cast<int>(num_pairs), D_z, D_z);
        linear_relu_f32(cublas, stream, d_p2, w.p_mlp_3_w, nullptr, d_p1, static_cast<int>(num_pairs), D_z, D_z);
        linear_f32(cublas, stream, d_p1, w.p_mlp_5_w, nullptr, d_p, static_cast<int>(num_pairs), D_z, D_z, /*beta=*/1.0f);
    }

    // 2. atom_enc_proj_z: LayerNorm(16) -> LinearNoBias(16 -> depth * heads)
    float* d_bias = scratch.alloc<float>(num_pairs * n_bias_ch);
    {
        ArenaScope sb(scratch);
        float* d_p_ln = scratch.alloc<float>(num_pairs * D_z);
        launch_layernorm_f32(d_p, w.enc_proj_z_ln_w, w.enc_proj_z_ln_b, d_p_ln, static_cast<int>(num_pairs), D_z, stream);
        linear_f32(cublas, stream, d_p_ln, w.enc_proj_z_w, nullptr, d_bias, static_cast<int>(num_pairs), n_bias_ch, D_z);
    }

    // 3. AtomAttentionEncoder: gather windowed atom mask once, run depth AtomTransformer layers
    float* d_mask_k = scratch.alloc<float>(static_cast<size_t>(K_win) * 128);
    launch_gather_atom_keys(in.d_atom_pad_mask, d_mask_k, K_win, M, 1, stream);

    for (int l = 0; l < cfg.atom_encoder_depth; ++l) {
        run_diff_transformer_layer_f32(
            cublas, stream, d_q, d_c, d_bias, d_mask_k, w.atom_layers[l],
            K_win, 32, 128, D_a, D_a, cfg.atom_encoder_heads,
            n_bias_ch, l * cfg.atom_encoder_heads, /*windowed_atom_keys=*/true, scratch);
    }

    // 4. atom_to_token_trans (LinearNoBias(128->384) -> ReLU) + deterministic mean-pool to tokens
    {
        ArenaScope sp(scratch);
        float* d_q_to_a = scratch.alloc<float>(static_cast<size_t>(M) * D_t);
        linear_relu_f32(cublas, stream, d_q, w.atom_to_token_w, nullptr, d_q_to_a, M, D_t, D_a);
        atom_to_token_pool_det_kernel<<<N, 256, static_cast<size_t>(D_t) * sizeof(float), stream>>>(
            d_q_to_a, in.d_atom_to_tok_idx, d_s_out, M, N, D_t);
    }

    // 5. Add res_type_encoding + msa_profile_encoding + token conditioning embeddings
    linear_f32(cublas, stream, in.d_res_type, w.res_type_w, nullptr, d_s_out, N, D_t, 33, /*beta=*/1.0f);
    linear_f32(cublas, stream, in.d_profile_del, w.msa_profile_w, nullptr, d_s_out, N, D_t, 34, /*beta=*/1.0f);

    size_t total_nd = static_cast<size_t>(N) * D_t;
    add_token_conditionings_kernel<<<(total_nd + 255) / 256, 256, 0, stream>>>(
        d_s_out,
        in.d_method_feature, w.method_emb_w,
        in.d_modified, w.modified_emb_w,
        in.d_cyclic, w.cyclic_w,
        in.d_mol_type, w.mol_type_emb_w,
        in.d_design_mask, w.design_mask_emb_w,
        in.d_binding_type, w.binding_emb_w,
        in.d_ss_type, w.ss_emb_w,
        N, D_t);
}

} // namespace boltzgen
} // namespace cudesign
