#pragma once

#include "bc2_val_predictor.hpp"
#include "metal_ctx.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace bc2 {
namespace af2m {

using vprot::metal::MetalBuffer;
using vprot::metal::MetalContext;
using vprot::metal::MetalSlice;

// Growable chunked bump-pointer arena backed by MTLResourceStorageModeShared buffers.
// Existing MetalSlice handles remain valid across chunk growth!
class ChunkedArena {
 public:
  static constexpr size_t kAlign = 256;
  static constexpr size_t kDefaultChunkBytes = 256ULL << 20;  // 256 MiB per chunk

  ChunkedArena() = default;
  ~ChunkedArena() { release(); }

  ChunkedArena(const ChunkedArena&) = delete;
  ChunkedArena& operator=(const ChunkedArena&) = delete;

  struct Mark {
    size_t chunk_idx = 0;
    size_t used = 0;
  };

  Mark mark() const { return Mark{cur_chunk_, cur_used_}; }
  void restore(Mark m) {
    cur_chunk_ = m.chunk_idx;
    cur_used_ = m.used;
  }
  void reset() {
    cur_chunk_ = 0;
    cur_used_ = 0;
  }

  MetalSlice alloc_bytes(size_t nbytes) {
    if (nbytes == 0) nbytes = 4;
    const size_t aligned = (nbytes + kAlign - 1) & ~(kAlign - 1);
    while (cur_chunk_ < chunks_.size()) {
      if (cur_used_ + aligned <= chunks_[cur_chunk_]->bytes) {
        size_t off = cur_used_;
        cur_used_ += aligned;
        auto& b = *chunks_[cur_chunk_];
        return MetalSlice{b.mtl_buf, reinterpret_cast<uint8_t*>(b.cpu_ptr) + off, off, nbytes};
      }
      cur_chunk_++;
      cur_used_ = 0;
    }
    size_t cap = std::max(kDefaultChunkBytes, aligned);
    auto nb = std::make_unique<MetalBuffer>();
    nb->allocate(cap);
    cur_chunk_ = chunks_.size();
    cur_used_ = aligned;
    MetalSlice s{nb->mtl_buf, nb->cpu_ptr, 0, nbytes};
    chunks_.push_back(std::move(nb));
    return s;
  }

  template <typename T>
  MetalSlice alloc(size_t count) {
    return alloc_bytes(std::max<size_t>(1, count) * sizeof(T));
  }

  MetalSlice alloc_zeros(MetalContext& ctx, size_t count) {
    MetalSlice s = alloc<float>(count);
    ctx.fill_zero(s, std::max<size_t>(1, count) * sizeof(float));
    return s;
  }

  MetalSlice clone_f32(MetalContext& ctx, const MetalSlice& src, size_t count) {
    MetalSlice dst = alloc<float>(count);
    ctx.copy(dst, src, count * sizeof(float));
    return dst;
  }

  size_t held_bytes() const {
    size_t total = 0;
    for (const auto& c : chunks_) total += c->bytes;
    return total;
  }

  void release() {
    chunks_.clear();
    cur_chunk_ = 0;
    cur_used_ = 0;
  }

 private:
  std::vector<std::unique_ptr<MetalBuffer>> chunks_;
  size_t cur_chunk_ = 0;
  size_t cur_used_ = 0;
};

struct ArenaScope {
  ChunkedArena& arena;
  ChunkedArena::Mark saved;
  explicit ArenaScope(ChunkedArena& a) : arena(a), saved(a.mark()) {}
  ~ArenaScope() { arena.restore(saved); }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;
};

// ----------------------------------------------------------------------------
// Parameter Descriptors (matching colabfold-cuda/grad Haiku layout [K, N])
// ----------------------------------------------------------------------------

struct Param {
  std::string name;
  MetalSlice w;
  size_t n = 0;
};

struct Linear {
  Param w, b;
  int K = 0, N = 0;
  bool hasBias = true;
};

struct LayerNorm {
  Param g, b;
  int C = 0;
  float eps = 1e-5f;
};

struct Attention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 0, H = 0, D = 0, O = 0;
  bool gating = true;
  MetalSlice Wpack;  // Pre-packed [C, (3 or 4)*HD] at load time
};

struct GlobalAttention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 64, H = 8, D = 8;
};

struct Transition {
  LayerNorm ln;
  Linear l1, l2;
};

struct TriMul {
  LayerNorm lnIn, lnCenter;
  Linear proj, gate, out, gating;
  int C = 128, I = 128;
  bool outgoing = true;
  bool masked = true;
};

struct Opm {
  LayerNorm ln;
  Linear left, right;
  Param wo, bo;
  int C = 256, O = 32, Cz = 128;
  MetalSlice wt;  // Pre-transposed [O, O*Cz] for factored OPM
};

struct RowAttn {
  LayerNorm qn, pn;
  Param feat2d;
  Attention at;
};

struct TriAttn {
  LayerNorm qn;
  Param feat2d;
  Attention at;
  bool perColumn = false;
};

struct ColAttn {
  LayerNorm qn;
  Attention at;
};

struct ColGlobal {
  LayerNorm qn;
  GlobalAttention at;
};

struct PairBlock {
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
  Transition trans;
  bool attnFirst = false;
  int Cz = 64, H = 4;
};

struct Block {
  bool extra = false;
  bool opmFirst = true;
  bool dropout = false;
  uint64_t dropSeed = 0;
  int Cm = 256, Cz = 128;
  Opm opm;
  RowAttn row;
  ColAttn col;
  ColGlobal colg;
  Transition msaTrans, pairTrans;
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
};

struct Embedder {
  int C = 256, Cz = 128, Ce = 64, F = 49, rel = 73;
  bool multimer = false;
  Linear msa, oneD, extra;
  Param left, leftB, right, rightB, dg, dgB, relW, relB;
  LayerNorm prevRow, prevPair;
};

struct Templates {
  bool multimer = true;
  LayerNorm qln;
  Linear w8, outLin;
  Param w[8], b[8];
  Linear emb;
  Param qw, kw, vw, ow, ob;
  int H = 0, D = 0;
  std::vector<PairBlock> blocks;
  LayerNorm outLn;
  int C = 64, Cz = 128;
  MetalSlice wcat;  // Stacked [88, C] for multimer
};

struct TemplateRows {
  Linear single, proj;
  int F = 0;
};

struct StructureModule {
  int C = 384, C2 = 128, H = 12, Cs = 16, Pq = 4, Pv = 8, iterations = 8, Csc = 128;
  float positionScale = 10.0f;
  bool stopRotGradient = false;
  float dropRate = 0.0f;
  uint64_t dropSeed = 0;
  LayerNorm singleLn, pairLn, attnLn, transLn;
  Linear initial, qs, ks, vs, qp, kp, vp, b2d, out, tr0, tr1, tr2, quat;
  Param pointWeights;
  Linear scIn, scIn1, res1[2], res2[2], angles;
  int Fw() const { return H * Cs + 4 * H * Pv + H * C2; }
};

struct Heads {
  int Cm = 256, Cz = 128, Cs = 384, msaClasses = 22, dgBins = 64, paeBins = 64, plddtBins = 50, plddtHidden = 128;
  Linear single, plddt0, plddt1, plddtOut, pae, dgHalf, maskedMsa, resolved;
  LayerNorm plddtLn;
  bool hasPae = true;
};

// ----------------------------------------------------------------------------
// Saved Activations & Runtime Context
// ----------------------------------------------------------------------------

struct LnSave {
  MetalSlice x, mean, rstd;
};

struct AttnSave {
  MetalSlice x, qkvg, o, og;
  int B = 0, Q = 0, bdiv = 1;
};

struct GaSave {
  MetalSlice x, k, v, g, w, wa, q;
  int B = 0, S = 0;
};

struct TransSave {
  LnSave ln;
  MetalSlice xn, h;
  size_t rows = 0;
};

struct TriMulSave {
  LnSave lnIn, lnC;
  MetalSlice xn, proj, gate, A, B, center, cn, og;
  int L = 0, batch = 1;
};

struct OpmSave {
  LnSave ln;
  MetalSlice xn, lm, rm, norm;
  int S = 0, L = 0, batch = 1;
  bool factored = false;
};

struct TaSave {
  LnSave q;
  MetalSlice xn, nb, maskT;
  AttnSave a;
};

struct PairBlockSave {
  TriMulSave tOut, tIn;
  TaSave st, en;
  TransSave tr;
};

struct BlockSave {
  int S = 0, L = 0, batch = 1;
  MetalSlice msa0, pair0;
  MetalSlice msa1, msa2, msa3;
  MetalSlice pair1, pair2, pair3, pair4, pair5, pairOpm;
  OpmSave opm;
  LnSave rowQ, rowP;
  MetalSlice rowXn, rowPn, rowNb;
  AttnSave rowA;
  LnSave colQ;
  MetalSlice colX, colXn, colMask;
  AttnSave colA;
  GaSave colG;
  TransSave msaT, pairT;
  TriMulSave tOut, tIn;
  LnSave stQ, enQ;
  MetalSlice stXn, enX, enXn, stNb, enNb, pairMaskT;
  AttnSave stA, enA;
};

struct TemplatesSave {
  std::vector<MetalSlice> ins, outs, reps;
  std::vector<LnSave> lo;
  MetalSlice qn, qterm, summed;
  LnSave lq;
  MetalSlice q, k, v, w, o;
  int L = 0, T = 0;
};

struct SmRun {
  MetalSlice initial, act0, act2d, b2d, w, ri;
  LnSave ls, lp;
  std::vector<MetalSlice> acts, rigs;
  MetalSlice traj, unAll, anglesAll, un, angles, pos14, pos37, frames;
  int L = 0;
};

struct HeadSave {
  MetalSlice singleOut, lnA, h0, r0, h1, r1, dgh;
  LnSave ln;
};

struct HeadOut {
  MetalSlice single, plddt, pae, distogram, maskedMsa, resolved;
};

struct ResidueTables {
  MetalSlice defaultFrames, litPos, atom14Mask, atom37Mask;
  MetalSlice atom14Group, atom37To14;
  MetalSlice aatype;
};

struct EmbedInputs {
  MetalSlice msaFeat, aatype, ri, asym, entity, sym;
  MetalSlice extraMsa, hasDel, delVal;
  MetalSlice prevRow, prevPair, prevPos;
  MetalSlice targetFeat, offset;
  int L = 0, N = 0, E = 0;
};

struct ResidentCheckpoint {
  std::string name;
  CheckpointMeta meta;
  Embedder emb;
  Templates tmpl;
  TemplateRows tmplRows;
  std::vector<Block> extraBlocks;
  std::vector<Block> mainBlocks;
  StructureModule sm;
  Heads heads;
  MetalBuffer weight_slab;
  MetalBuffer packed_slab;
  MetalBuffer weight_slab_f16;
  MetalBuffer packed_slab_f16;
};

// Scoped opt-in FP16 fast-forward GEMM guard (active when use_bf16=true; strict FP32 when false)
struct FastF16Scope {
  const ResidentCheckpoint* prev;
  explicit FastF16Scope(const ResidentCheckpoint* ckpt);
  ~FastF16Scope();
  FastF16Scope(const FastF16Scope&) = delete;
  FastF16Scope& operator=(const FastF16Scope&) = delete;
};

// Parameter iteration helpers (exact Haiku parameter names matching weights.py)
using ParamFn = std::function<void(const std::string&, Param&, size_t)>;
void for_each_param(Embedder& e, const ParamFn& f);
void for_each_param(Templates& m, bool multimer, int nb, int H, int factor, int attH, int attD, const ParamFn& f);
void for_each_param(TemplateRows& r, int F, const ParamFn& f);
void for_each_param(Block& b, const ParamFn& f);
void for_each_param(StructureModule& m, const ParamFn& f);
void for_each_param(Heads& h, const ParamFn& f);

// Global Metal context initialized with AF2 shaders
MetalContext& af2_metal_ctx();

// Pre-pack frozen checkpoint weights (QKV(G), OPM wt, multimer template wcat)
void prepack_checkpoint(MetalContext& ctx, ResidentCheckpoint& ckpt);

// Core AF2 primitives
uint64_t mix64_host(uint64_t x);
void flush_batch(MetalContext& ctx);

void pair_mask_fwd(MetalContext& ctx, const MetalSlice& seqMask, const MetalSlice& pairMask, int L);
void atom37_mask_fwd(MetalContext& ctx, const MetalSlice& aatype, const MetalSlice& seqMask,
                     const MetalSlice& table37, const MetalSlice& outMask, int L);
void tmpl_pair_feat_fwd(MetalContext& ctx, const MetalSlice& tAatype, const MetalSlice& tPos,
                        const MetalSlice& tMask, const MetalSlice& asymId, const MetalSlice& F,
                        int L, bool multimer, bool maskInterchain);

void linear_fwd(MetalContext& ctx, const Linear& l, const MetalSlice& x, const MetalSlice& y,
                size_t rows, float beta = 0.0f);
void linear_bwd_dx(MetalContext& ctx, const Linear& l, const MetalSlice& dy, const MetalSlice& dx,
                   size_t rows, bool accumulate = false);

void embed_forward(MetalContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                   const MetalSlice& msa, const MetalSlice& pair, const MetalSlice& extra);
void embed_backward_inputs(MetalContext& ctx, ChunkedArena& arena, const Embedder& e, const EmbedInputs& in,
                           const MetalSlice& dmsa, const MetalSlice& dpair,
                           const MetalSlice& dMsaFeat, const MetalSlice& dTargetFeat);

void rows_forward(MetalContext& ctx, ChunkedArena& arena, const TemplateRows& r,
                  const MetalSlice& feat, const MetalSlice& out, size_t rows);

TemplatesSave templates_forward(MetalContext& ctx, ChunkedArena& arena, const Templates& m,
                                const std::vector<MetalSlice>& F, const MetalSlice& pair,
                                const MetalSlice& pairMask, int L, const MetalSlice& out);
void templates_backward(MetalContext& ctx, ChunkedArena& arena, const Templates& m,
                        const std::vector<MetalSlice>& F, const TemplatesSave& s,
                        const MetalSlice& pair, const MetalSlice& pairMask,
                        const MetalSlice& dout, const MetalSlice& dpair);

BlockSave block_forward(MetalContext& ctx, ChunkedArena& arena, const Block& b,
                        const MetalSlice& msa, const MetalSlice& pair,
                        const MetalSlice& msaMask, const MetalSlice& pairMask,
                        const MetalSlice& msaOut, const MetalSlice& pairOut,
                        int S, int L, int batch = 1);
void block_forward_nosave(MetalContext& ctx, ChunkedArena& arena, const Block& b,
                          const MetalSlice& msa, const MetalSlice& pair,
                          const MetalSlice& msaMask, const MetalSlice& pairMask,
                          const MetalSlice& msaOut, const MetalSlice& pairOut,
                          int S, int L, int batch = 1);
void block_backward(MetalContext& ctx, ChunkedArena& arena, const Block& b, const BlockSave& s,
                    const MetalSlice& msaMask, const MetalSlice& pairMask,
                    const MetalSlice& dm, const MetalSlice& dp);

void sm_forward(MetalContext& ctx, ChunkedArena& arena, const StructureModule& m, SmRun& r,
                const MetalSlice& single, const MetalSlice& pair, const MetalSlice& mask,
                const ResidueTables& T, int L);
void sm_backward(MetalContext& ctx, ChunkedArena& arena, const StructureModule& m, const SmRun& r,
                 const MetalSlice& mask, const ResidueTables& T,
                 const MetalSlice& dactLast, const MetalSlice& dpos37,
                 const MetalSlice& dsingle, const MetalSlice& dpair);

HeadSave heads_forward(MetalContext& ctx, ChunkedArena& arena, const Heads& h,
                       const MetalSlice& msa, const MetalSlice& pair, const MetalSlice& act,
                       int L, int N, HeadOut& o);
void heads_backward(MetalContext& ctx, ChunkedArena& arena, const Heads& h, const HeadSave& s,
                    const MetalSlice& pair, const MetalSlice& act, int L, int N,
                    const HeadOut& d, const MetalSlice& dmsa, const MetalSlice& dpair,
                    const MetalSlice& dact);

}  // namespace af2m
}  // namespace bc2
