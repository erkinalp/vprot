#pragma once

#include "boltz_embedder_metal.hpp"
#include "metal_ctx.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
namespace boltzgen {

struct BoltzIFConfig {
    InputEmbedderConfig embedder;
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
    metal::PrecisionMode precision = metal::PrecisionMode::Fast;
};

struct BoltzIFHostInputs {
    int M = 0;
    int N = 0;

    std::vector<float> atom_feats;        // [M, 388]
    std::vector<float> ref_pos;           // [M, 3]
    std::vector<float> atom_pad_mask;     // [M]
    std::vector<int32_t> ref_space_uid;   // [M]
    std::vector<int32_t> atom_to_tok_idx; // [M]
    std::vector<float> res_type;          // [N, 33]
    std::vector<float> profile_del;       // [N, 34]
    std::vector<int32_t> method_feature;  // [N]
    std::vector<int32_t> modified;        // [N]
    std::vector<float> cyclic;            // [N]
    std::vector<int32_t> mol_type;        // [N]

    std::vector<uint8_t> valid_mask;      // [N]
    std::vector<float> center_coords;     // [N, 3]
    std::vector<float> bb4_coords;        // [N, 4, 3]
    std::vector<int32_t> asym_id;         // [N]
    std::vector<int32_t> res_index;       // [N]
    std::vector<float> token_bonds;       // [N, N]
    std::vector<int32_t> type_bonds;      // [N, N]

    std::vector<uint8_t> design_mask;     // [N]
    std::vector<int32_t> res_type_clone;  // [N]
    std::vector<float> constraint_mask;   // [N, 20], optional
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
    std::vector<int32_t> valid_to_orig;
    std::vector<int32_t> src_knn;
    std::vector<float> h_s_inputs;
    std::vector<float> h_s_enc;
    std::vector<float> h_z_enc;
};

class BoltzIFEngine {
public:
    BoltzIFEngine();
    ~BoltzIFEngine();

    BoltzIFEngine(const BoltzIFEngine&) = delete;
    BoltzIFEngine& operator=(const BoltzIFEngine&) = delete;

    void load_weights(const std::string& cudw_path, const BoltzIFConfig& cfg = BoltzIFConfig{});

    void encode(const BoltzIFHostInputs& in, BoltzIFEncodedState* debug_out = nullptr);

    void sample_batched(int B,
                        const BoltzIFHostInputs& in,
                        const BoltzIFSampleOptions& opts,
                        std::vector<int32_t>& out_tokens,
                        std::vector<float>* out_logits = nullptr,
                        const int32_t* forced_orders = nullptr,
                        const float* forced_uniforms = nullptr);

    metal::MetalMemStats vmm_stats() const { return scratch_.stats(); }
    size_t trim_scratch() {
        scratch_.reset();
        f16_scratch_.reset();
        return scratch_.trim_physical(0) + f16_scratch_.trim_physical(0);
    }
    std::string device_name() const { return ctx_.device_name(); }

private:
    struct BatchNormW {
        metal::MetalSlice w, b, mean, var;
    };

    struct EncLayerW {
        metal::MetalSlice edge_w0, edge_w0_16, edge_b0, edge_w2, edge_w2_16, edge_b2;
        BatchNormW edge_bn;
        metal::MetalSlice aw_w0, aw_w0_16, aw_b0, aw_w2, aw_w2_16, aw_b2, aw_w4, aw_w4_16, aw_b4;
        metal::MetalSlice av_w0, av_w0_16, av_b0, av_w2, av_w2_16, av_b2, av_w4, av_w4_16, av_b4;
        metal::MetalSlice ao_w0, ao_w0_16, ao_b0;
        BatchNormW ao_bn;
        metal::MetalSlice ff_w0, ff_w0_16, ff_b0, ff_w2, ff_w2_16, ff_b2;
        BatchNormW ff_bn;
    };

    struct DecLayerW {
        metal::MetalSlice aw_w0, aw_w0_16, aw_b0, aw_w2, aw_w2_16, aw_b2, aw_w4, aw_w4_16, aw_b4;
        metal::MetalSlice av_w0, av_w0_16, av_b0, av_w2, av_w2_16, av_b2, av_w4, av_w4_16, av_b4;
        metal::MetalSlice ao_w0, ao_w0_16, ao_b0;
        BatchNormW ao_bn;
        metal::MetalSlice ff_w0, ff_w0_16, ff_b0, ff_w2, ff_w2_16, ff_b2;
        BatchNormW ff_bn;
    };

    struct Weights {
        InputEmbedderWeightsMetal embedder;
        metal::MetalSlice lin_tok_to_node_w, lin_tok_to_node_w16, lin_tok_to_node_b;
        metal::MetalSlice lin_tok_to_pair_w, lin_tok_to_pair_w16, lin_tok_to_pair_b;
        metal::MetalSlice gauss_offset;
        std::vector<EncLayerW> enc_layers;
        std::vector<DecLayerW> dec_layers;
        metal::MetalSlice seq_to_s_w, seq_to_s_b;
        metal::MetalSlice predictor_w;
    };

    void ensure_encoded_buffers(int N_valid, int K);
    void run_bn_resadd(const metal::MetalSlice& X, const BatchNormW& bn,
                       const metal::MetalSlice& dst, int rows, int C);

    metal::MetalContext ctx_;
    metal::MetalWeightSlab slab_;
    BoltzIFConfig cfg_;
    Weights w_;
    metal::MetalArena scratch_;
    metal::MetalArena f16_scratch_;

    int enc_N_ = 0;
    int enc_Nv_ = 0;
    int enc_K_ = 0;
    std::vector<int32_t> valid_to_orig_;
    std::vector<int32_t> orig_to_valid_;

    metal::MetalBuffer s_enc_buf_;
    metal::MetalBuffer z_enc_buf_;
    metal::MetalBuffer src_knn_buf_;
    metal::MetalBuffer seq_table_buf_;
    size_t enc_cap_nv_ = 0;
    size_t enc_cap_e_ = 0;
};

}  // namespace boltzgen
}  // namespace cudesign
