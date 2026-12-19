#pragma once

#include "cuda_utils.cuh"
#include "pdb_quiver.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace cudesign {
namespace mpnn {

struct MpnnConfig {
    int hidden_dim = 128;
    int num_encoder_layers = 3;
    int num_decoder_layers = 3;
    int vocab = 21;
    int top_k = 48;
    int num_rbf = 16;
    int num_pos_emb = 16;
    int max_rel_pos = 32;
    float scale = 30.0f;
};

struct EncLayerWeights {
    const float *W1_w, *W1_b;
    const float *W2_w, *W2_b;
    const float *W3_w, *W3_b;
    const float *W11_w, *W11_b;
    const float *W12_w, *W12_b;
    const float *W13_w, *W13_b;
    const float *norm1_w, *norm1_b;
    const float *norm2_w, *norm2_b;
    const float *norm3_w, *norm3_b;
    const float *dense_in_w, *dense_in_b;
    const float *dense_out_w, *dense_out_b;
};

struct DecLayerWeights {
    const float *W1_w, *W1_b;
    const float *W2_w, *W2_b;
    const float *W3_w, *W3_b;
    const float *norm1_w, *norm1_b;
    const float *norm2_w, *norm2_b;
    const float *dense_in_w, *dense_in_b;
    const float *dense_out_w, *dense_out_b;
};

struct MpnnWeights {
    const float *pos_w, *pos_b;           // [16, 66], [16]
    const float *edge_emb_w;              // [128, 416] (bias=False)
    const float *norm_edges_w, *norm_edges_b; // [128], [128]
    const float *W_e_w, *W_e_b;           // [128, 128], [128]
    const float *W_s_w;                   // [21, 128]
    const float *W_out_w, *W_out_b;       // [21, 128], [21]
    std::vector<EncLayerWeights> enc;
    std::vector<DecLayerWeights> dec;
};

// Resident backbone encoding shared across all sampled/scored sequences for one structure.
struct EncodedBackbone {
    int L = 0;
    int K = 0;
    float* d_h_V = nullptr;    // [L, H]
    float* d_h_E = nullptr;    // [L, K, H]
    int32_t* d_E_idx = nullptr; // [L, K]
    float* d_mask = nullptr;   // [L]
};

struct MpnnSampleOptions {
    float temperature = 1e-6f;
    float omit_AAs[21] = {0}; // 1.0f for omitted AAs (e.g. C and X)
    float bias_AAs[21] = {0};
    bool greedy = false; // If true (or temperature <= 1e-5f and no uniforms), pick argmax
};

struct MpnnOutput {
    std::vector<int32_t> S;          // [B * L] sampled sequence indices (0..20)
    std::vector<float> probs;        // [B * L * 21] masked probabilities at sampled steps
    std::vector<float> log_probs;    // [B * L * 21] parallel forward() log_probs (if requested)
    std::vector<float> scores;       // [B] negative log-likelihood on designed positions
};

struct MultistateBackbone {
    int L = 0;
    const float* X = nullptr;             // [L * 12] (N, CA, C, O)
    const float* mask = nullptr;          // [L]
    const int32_t* residue_idx = nullptr; // [L]
    const int32_t* chain_labels = nullptr;// [L]
    const int32_t* S_true = nullptr;      // [L]
    float weight = 1.0f;                  // tied_beta state weight (default 1.0)
};

struct MultistateResult {
    int B = 0;
    int G = 0;
    int num_states = 0;
    std::vector<int32_t> group_tokens;    // [B * G] sampled AA index (0..20) per tied group
    std::vector<float> group_probs;       // [B * G * 21] combined softmax probs at each tied step
    std::vector<std::vector<int32_t>> state_S; // [num_states][B * L_s] full sequences per state
    std::vector<std::vector<float>> state_scores; // [num_states][B] NLL over designed positions per state
    std::vector<float> combined_scores;   // [B] weighted mean NLL across states
};

class ProteinMPNNEngine {
public:
    ProteinMPNNEngine();
    ~ProteinMPNNEngine();

    ProteinMPNNEngine(const ProteinMPNNEngine&) = delete;
    ProteinMPNNEngine& operator=(const ProteinMPNNEngine&) = delete;

    void load_weights(const std::string& cudw_path, const MpnnConfig& cfg = MpnnConfig());

    // Encode a single backbone [L, 4, 3] into resident GPU buffers.
    // X_host: [L * 4 * 3] float32 (N, CA, C, O)
    // mask_host: [L] float32 (1.0 valid, 0.0 missing)
    // residue_idx_host: [L] int32
    // chain_labels_host: [L] int32
    void encode_backbone(int L,
                         const float* X_host,
                         const float* mask_host,
                         const int32_t* residue_idx_host,
                         const int32_t* chain_labels_host);

    // Exact parity with ProteinMPNN.forward(): parallel teacher-forced log_probs [B, L, 21]
    // S_host: [B, L] int32
    // decoding_order_host: [B, L] int32 (explicit decoding order matching upstream argsort)
    void forward_log_probs(int B,
                           const int32_t* S_host,
                           const int32_t* decoding_order_host,
                           float* out_log_probs_host);

    // Exact parity with ProteinMPNN.sample(): batched autoregressive sampling of B sequences
    // sharing the encoded backbone!
    // S_true_host: [B, L] int32
    // chain_mask_eff_host: [B, L] float32 (chain_M * chain_M_pos * mask: 1=design, 0=fixed)
    // decoding_order_host: [B, L] int32
    // uniforms_host: optional [B, L] float32 in [0, 1) for deterministic multinomial sampling.
    //                If nullptr, uses greedy argmax (or host RNG if !greedy).
    void sample_batched(int B,
                        const int32_t* S_true_host,
                        const float* chain_mask_eff_host,
                        const int32_t* decoding_order_host,
                        const MpnnSampleOptions& opts,
                        const float* uniforms_host,
                        int32_t* out_S_host,
                        float* out_probs_host,
                        float* out_logits_host = nullptr);

    // Native CUDA multi-state tied-position ProteinMPNN / AbMPNN sampling matching
    // Kuhlman-Lab `tied_sample` (used by Germinal-multi & single-state Germinal with K=1).
    // tied_groups: [G][num_states] 0-based residue index in each state for each tied designable position.
    // group_order_host: optional [B * G] permutation of 0..G-1 per batch item (defaults to 0..G-1).
    // uniforms_host: optional [B * G] uniform draws in [0, 1) (if nullptr, uses greedy argmax).
    MultistateResult sample_multistate(int B,
                                       const std::vector<MultistateBackbone>& states,
                                       const std::vector<std::vector<int32_t>>& tied_groups,
                                       const MpnnSampleOptions& opts,
                                       const int32_t* group_order_host = nullptr,
                                       const float* uniforms_host = nullptr);

    // Accessors for testing/verification of intermediate tensors
    const EncodedBackbone& encoded() const { return enc_state_; }
    const MpnnConfig& config() const { return cfg_; }
    cudaStream_t stream() const { return stream_; }
    VmmStats enc_vmm_stats() const { return enc_arena_.stats(); }
    VmmStats dec_vmm_stats() const { return dec_arena_.stats(); }
    size_t trim_scratch() {
        enc_arena_.reset();
        dec_arena_.reset();
        enc_cap_L_ = 0; enc_cap_K_ = 0;
        dec_cap_B_ = 0; dec_cap_L_ = 0; dec_cap_K_ = 0;
        return enc_arena_.trim_physical(0) + dec_arena_.trim_physical(0);
    }

    // Dump encoded h_V [L, H], h_E [L, K, H], E_idx [L, K] to host for layer-by-layer parity checks
    void copy_encoded_to_host(std::vector<float>& h_V,
                              std::vector<float>& h_E,
                              std::vector<int32_t>& E_idx) const;

private:
    void ensure_enc_capacity(int L, int K);
    void ensure_dec_capacity(int B, int L, int K);

    MpnnConfig cfg_;
    WeightSlab slab_;
    MpnnWeights w_{};
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;

    EncodedBackbone enc_state_;
    int enc_cap_L_ = 0;
    int enc_cap_K_ = 0;
    DeviceArena enc_arena_;

    int dec_cap_B_ = 0;
    int dec_cap_L_ = 0;
    int dec_cap_K_ = 0;
    DeviceArena dec_arena_;

    // Persistent encoder outputs (allocated separately from scratch arena)
    float* d_enc_h_V_ = nullptr;
    float* d_enc_h_E_ = nullptr;
    int32_t* d_enc_E_idx_ = nullptr;
    float* d_enc_mask_ = nullptr;
};

} // namespace mpnn
} // namespace cudesign
