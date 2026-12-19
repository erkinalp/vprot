#pragma once

#include "boltz_embedder.cuh"
#include "boltz_ops.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
namespace boltzgen {

struct BoltzIFConfig {
    InputEmbedderConfig embedder; // depth=1, heads=4, add_design_mask_flag=false
    int node_dim = 128;
    int pair_dim = 128;
    int hidden_dim = 128;
    int num_heads = 4;
    int topk = 30;
    int num_encoder_layers = 6;
    int num_decoder_layers = 3;
    int r_max = 32;
    int num_tokens = 33;
    int canonicals_offset = 2;
    int num_canonical = 20;
};

struct BatchNormEvalWeights {
    const float* w = nullptr;
    const float* b = nullptr;
    const float* mean = nullptr;
    const float* var = nullptr;
};

struct MLPAttnGNNWeights {
    // edge_FFN: (384->128->GELU->128->BN)
    const float *edge_w0, *edge_b0, *edge_w2, *edge_b2;
    BatchNormEvalWeights edge_bn;
    // attn_weight_mlp: (384->128->GELU->128->GELU->4)
    const float *aw_w0, *aw_b0, *aw_w2, *aw_b2, *aw_w4, *aw_b4;
    // attn_value_mlp: (256->128->GELU->128->GELU->128)
    const float *av_w0, *av_b0, *av_w2, *av_b2, *av_w4, *av_b4;
    // attn_output_linear: (512->128->BN)
    const float *ao_w0, *ao_b0;
    BatchNormEvalWeights ao_bn;
    // attn_FFN: (128->128->GELU->128->BN)
    const float *ff_w0, *ff_b0, *ff_w2, *ff_b2;
    BatchNormEvalWeights ff_bn;
};

struct MLPAttnGNNDecoderWeights {
    // attn_weight_mlp: (384->128->GELU->128->GELU->4)
    const float *aw_w0, *aw_b0, *aw_w2, *aw_b2, *aw_w4, *aw_b4;
    // attn_value_mlp: (256->128->GELU->128->GELU->128)
    const float *av_w0, *av_b0, *av_w2, *av_b2, *av_w4, *av_b4;
    // attn_output_linear: (512->128->BN)
    const float *ao_w0, *ao_b0;
    BatchNormEvalWeights ao_bn;
    // attn_FFN: (128->128->GELU->128->BN)
    const float *ff_w0, *ff_b0, *ff_w2, *ff_b2;
    BatchNormEvalWeights ff_bn;
};

struct BoltzIFWeights {
    InputEmbedderWeights embedder;
    // InverseFoldingEncoder
    const float *lin_tok_to_node_w, *lin_tok_to_node_b; // [128, 384]
    const float *lin_tok_to_pair_w, *lin_tok_to_pair_b; // [128, 332]
    const float *gauss_offset;                          // [16]
    std::vector<MLPAttnGNNWeights> enc_layers;
    // InverseFoldingDecoder
    std::vector<MLPAttnGNNDecoderWeights> dec_layers;
    const float *seq_to_s_w, *seq_to_s_b;               // [128, 33]
    const float *predictor_w;                           // [33, 128] (no bias)
};

// Host inputs for a single BoltzIF structure (protein + DNA/RNA + small molecules)
struct BoltzIFHostInputs {
    int M = 0; // padded atoms (multiple of 32)
    int N = 0; // total tokens

    // InputEmbedder features
    std::vector<float> atom_feats;        // [M, 388]
    std::vector<float> ref_pos;           // [M, 3]
    std::vector<float> atom_pad_mask;     // [M]
    std::vector<int32_t> ref_space_uid;   // [M]
    std::vector<int32_t> atom_to_tok_idx; // [M] (-1 for pad)
    std::vector<float> res_type;          // [N, 33]
    std::vector<float> profile_del;       // [N, 34]
    std::vector<int32_t> method_feature;  // [N]
    std::vector<int32_t> modified;        // [N]
    std::vector<float> cyclic;            // [N]
    std::vector<int32_t> mol_type;        // [N]

    // InverseFoldingEncoder geometry & graph features
    std::vector<uint8_t> valid_mask;      // [N] (token_resolved_mask & token_pad_mask)
    std::vector<float> center_coords;     // [N, 3]
    std::vector<float> bb4_coords;        // [N, 4, 3] (r_repr = token_to_bb4_atoms @ coords)
    std::vector<int32_t> asym_id;         // [N] (feature_asym_id)
    std::vector<int32_t> res_index;       // [N] (feature_residue_index)
    std::vector<float> token_bonds;       // [N, N]
    std::vector<int32_t> type_bonds;      // [N, N]

    // InverseFoldingDecoder sampling inputs
    std::vector<uint8_t> design_mask;     // [N] (1 = design, 0 = fixed context)
    std::vector<int32_t> res_type_clone;  // [N] (0..32 token id for fixed residues)
    std::vector<float> constraint_mask;   // [N, 20] additive logit bias (0.0 or -1e6), optional
};

struct BoltzIFSampleOptions {
    float temperature = 0.1f;
    bool greedy = false;
    uint64_t seed = 42;
};

struct BoltzIFEncodedState {
    int N = 0;
    int N_valid = 0;
    int K = 0;
    std::vector<int32_t> valid_to_orig;   // [N_valid]
    std::vector<int32_t> src_knn;         // [N_valid * K] (compact valid node indices)
    std::vector<float> h_s_inputs;        // [N * 384] (optional debug)
    std::vector<float> h_s_enc;           // [N_valid * 128] (optional debug)
    std::vector<float> h_z_enc;           // [N_valid * K * 128] (optional debug)
};

class BoltzIFEngine {
public:
    BoltzIFEngine();
    ~BoltzIFEngine();

    void load_weights(const std::string& cudw_path, const BoltzIFConfig& cfg = BoltzIFConfig{});

    // Encode backbone + all-atom ligand/NA context once on GPU (s_enc, z_enc stay resident on GPU!)
    void encode(const BoltzIFHostInputs& in, BoltzIFEncodedState* debug_out = nullptr);

    // Sample B sequences autoregressively in parallel on GPU from the resident encoded state.
    // If forced_orders is provided ([B, num_design], compact valid node indices), uses exact orders
    // (for bit-exact oracle verification!). If forced_uniforms ([B, num_design]) is provided, uses them
    // for CDF sampling. Otherwise draws random permutations & uniforms from opts.seed.
    void sample_batched(int B,
                        const BoltzIFHostInputs& in,
                        const BoltzIFSampleOptions& opts,
                        std::vector<int32_t>& out_tokens,          // [B, N] (0..32)
                        std::vector<float>* out_logits = nullptr,  // [B, N, 33]
                        const int32_t* forced_orders = nullptr,    // [B, num_design] compact valid idx
                        const float* forced_uniforms = nullptr);   // [B, num_design] in [0, 1)

    cudaStream_t stream() const { return stream_; }
    VmmStats vmm_stats() const { return scratch_.stats(); }
    size_t trim_scratch() {
        scratch_.reset();
        return scratch_.trim_physical(0);
    }

private:
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    WeightSlab slab_;
    BoltzIFConfig cfg_;
    BoltzIFWeights w_;
    DeviceArena scratch_;

    // Resident encoded graph on GPU for batched sampling
    int enc_N_ = 0;
    int enc_Nv_ = 0;
    int enc_K_ = 0;
    std::vector<int32_t> valid_to_orig_;
    std::vector<int32_t> orig_to_valid_;
    float* d_s_enc_ = nullptr;        // [N_valid, 128]
    float* d_z_enc_ = nullptr;        // [N_valid * K, 128]
    int32_t* d_src_knn_ = nullptr;    // [N_valid * K]
    float* d_seq_table_ = nullptr;    // [34, 128] (0..32 = W[:, tok] + b; 33 = b for zero one-hot!)
    size_t enc_cap_nv_ = 0;
    size_t enc_cap_e_ = 0;

    void free_encoded_buffers();
    void ensure_encoded_buffers(int N_valid, int K);
};

} // namespace boltzgen
} // namespace cudesign
