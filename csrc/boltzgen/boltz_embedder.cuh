#pragma once

#include "boltz_ops.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
namespace boltzgen {

struct InputEmbedderConfig {
    int atom_s = 128;
    int atom_z = 16;
    int token_s = 384;
    int token_z = 128;
    int atom_feature_dim = 388;
    int atom_encoder_depth = 1; // 1 for BoltzIF, 3 for BoltzGen
    int atom_encoder_heads = 4;
    bool add_method_conditioning = true;
    bool add_modified_flag = true;
    bool add_cyclic_flag = true;
    bool add_mol_type_feat = true;
    bool add_design_mask_flag = false;      // true in BoltzGen
    bool add_binding_specification = false; // true in BoltzGen
    bool add_ss_specification = false;      // true in BoltzGen
};

struct InputEmbedderWeights {
    // AtomEncoder (structure_prediction=False)
    const float* embed_atom_w = nullptr;       // [128, 388]
    const float* embed_atom_b = nullptr;       // [128]
    const float* pair_ref_pos_w = nullptr;     // [16, 3]
    const float* pair_ref_dist_w = nullptr;    // [16, 1]
    const float* pair_mask_w = nullptr;        // [16, 1]
    const float* c_to_p_k_w = nullptr;         // [16, 128]
    const float* c_to_p_q_w = nullptr;         // [16, 128]
    const float* p_mlp_1_w = nullptr;          // [16, 16]
    const float* p_mlp_3_w = nullptr;          // [16, 16]
    const float* p_mlp_5_w = nullptr;          // [16, 16]

    // atom_enc_proj_z
    const float* enc_proj_z_ln_w = nullptr;    // [16]
    const float* enc_proj_z_ln_b = nullptr;    // [16]
    const float* enc_proj_z_w = nullptr;       // [depth * heads, 16]

    // AtomAttentionEncoder
    std::vector<DiffTransformerLayerWeights> atom_layers;
    const float* atom_to_token_w = nullptr;    // [384, 128]

    // Token-level embeddings
    const float* res_type_w = nullptr;         // [384, 33]
    const float* msa_profile_w = nullptr;      // [384, 34]
    const float* method_emb_w = nullptr;       // [12, 384]
    const float* modified_emb_w = nullptr;     // [2, 384]
    const float* cyclic_w = nullptr;           // [384, 1]
    const float* mol_type_emb_w = nullptr;     // [4, 384]
    const float* design_mask_emb_w = nullptr;  // [2, 384]
    const float* binding_emb_w = nullptr;      // [3, 384]
    const float* ss_emb_w = nullptr;           // [4, 384]
};

struct InputEmbedderDeviceInputs {
    int M = 0; // padded atom count (multiple of 32)
    int N = 0; // token count
    const float* d_atom_feats = nullptr;        // [M, 388]
    const float* d_ref_pos = nullptr;           // [M, 3]
    const float* d_atom_pad_mask = nullptr;     // [M] (0/1 float)
    const int32_t* d_ref_space_uid = nullptr;   // [M]
    const int32_t* d_atom_to_tok_idx = nullptr; // [M] (-1 if padded atom, else 0..N-1)
    const float* d_res_type = nullptr;          // [N, 33]
    const float* d_profile_del = nullptr;       // [N, 34] (cat(profile[33], deletion_mean[1]))
    const int32_t* d_method_feature = nullptr;  // [N]
    const int32_t* d_modified = nullptr;        // [N]
    const float* d_cyclic = nullptr;            // [N]
    const int32_t* d_mol_type = nullptr;        // [N]
    const int32_t* d_design_mask = nullptr;     // [N] (optional)
    const int32_t* d_binding_type = nullptr;    // [N] (optional)
    const int32_t* d_ss_type = nullptr;         // [N] (optional)
};

InputEmbedderWeights bind_input_embedder(const WeightSlab& slab, const InputEmbedderConfig& cfg,
                                         const std::string& pfx = "input_embedder.");

// Runs Boltz InputEmbedder on GPU -> d_s_out [N, 384]
void run_input_embedder_f32(cublasHandle_t cublas, cudaStream_t stream,
                            const InputEmbedderDeviceInputs& in,
                            const InputEmbedderWeights& w,
                            const InputEmbedderConfig& cfg,
                            float* d_s_out,
                            DeviceArena& scratch);

} // namespace boltzgen
} // namespace cudesign
