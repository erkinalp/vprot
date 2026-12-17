# `cuDesign` Phase 2 — Native C++/CUDA `BoltzGen` Architecture & Parity Plan

> **Core Mantra:** **Lossless parity first.** Every Phase 2 engine is verified in strict IEEE FP32 (`CUBLAS_PEDANTIC_MATH` vs upstream PyTorch `allow_tf32=False`) against deterministic `HannesStark/boltzgen` (`0.3.2`) oracles before enabling mixed-precision / CUDA Graph speedups.

## 1. Upstream Model & Checkpoint Inventory

All BoltzGen checkpoints live under `weights/boltzgen/` (git-excluded) and share a single unified architectural family:

| Stage | Model / Checkpoint | Params / Size | Native `cuDesign` Target | Status |
|---|---|---:|---|---|
| **Inverse Folding (Polymer Default)** | `SolubleMPNN` (`solublempnn_v_48_020.pt`) | 1.66M / 6.4 MB | Existing `cudesign-mpnn` (`solublempnn_v48_020.cudw`) | Weight-packed & ready (118/118 tensors match) |
| **Inverse Folding (All-Atom: Protein+DNA+RNA+Ligand)** | `BoltzIF` (`boltzgen1_ifold.ckpt`) | 3.05M / 12 MB | **Phase 2A: `cudesign-boltzif`** | Next up |
| **All-Atom Generative Design** | `BoltzGen-1` (`boltzgen1_diverse.ckpt`, `boltzgen1_adherence.ckpt`) | 496.5M / 1.84 GB | **Phase 2B: `cudesign-boltzgen`** | Planned right after 2A |
| **Refolding & Confidence Filtering** | `Boltz-2` (`boltz2_conf_final.ckpt` / `af3am-boltz2`) | ~496M | **Phase 2C: `cf-af3 --model=boltz2 --serve=<dir>` bridge** | `colabfold-cuda/cpp` initialized |

---

## 2. Shared Architectural Primitives (`csrc/boltzgen/`)

Inspecting both `boltzgen1_ifold.ckpt` (357 tensors) and `boltzgen1_diverse.ckpt` (4,739 tensors) reveals complete architectural alignment across `BoltzIF` and `BoltzGen`:

1. **Shared `Boltz` Ops (`csrc/boltzgen/boltz_ops.cuh`):**
   - `LayerNorm` (affine, weight-only non-bias, and non-affine for `AdaLN`)
   - `BatchNorm1d` (frozen eval affine `y = (x - mean) * inv_std * weight + bias` for `BoltzIF` `SyncBatchNorm`)
   - `AdaLN`: `sigmoid(s_scale(s_norm(s))) * a_norm(a) + s_bias(s_norm(s))`
   - `SwiGLU`: `(x, g) = chunk(2)` → `silu(g) * x`
   - `ConditionedTransitionBlock`: `a' = AdaLN(a, s)`, `b = SwiGLU(W_sw(a')) * W_ab(a')`, `out = sigmoid(W_out(s)) * W_ba(b)`
   - `AttentionPairBias`: multi-head SDPA in FP32 with pair bias `[B, H, Q, K]`, mask `-1e6`, and output gate `sigmoid(proj_g(s))`
   - `DiffusionTransformerLayer` (reused 1:1 in `AtomTransformer` (`dim=128, heads=4, W=32, H=128`) and `DiffusionTransformer` (`dim=768, heads=16, depth=24`))
2. **Shared `InputEmbedder` (`csrc/boltzgen/boltz_embedder.{cuh,cu}`):**
   - `AtomEncoder` (`atom_feature_dim=388 → atom_s=128`, windowed `W=32, H=128` pair features `d`, `1/(1+||d||^2)`, `v`, `c_to_p_trans_{q,k}`, 3-layer ReLU `p_mlp` → `atom_z=16`)
   - `atom_enc_proj_z`: `LayerNorm(16) → LinearNoBias(16 → depth * 4)`
   - `AtomAttentionEncoder`: `depth`-layer windowed `AtomTransformer` (`depth=1` in `BoltzIF`, `depth=3` in `BoltzGen`), `LinearNoBias(128 → 384) → ReLU`, mean-pool via `atom_to_token`
   - Token sum: `res_type_encoding(33→384) + msa_profile_encoding(34→384)` + conditioning embeddings (`method`, `modified`, `cyclic`, `mol_type`, plus `design_mask`, `binding_type`, `ss_type` for `BoltzGen`).

---

## 3. Phased Implementation & Lossless Oracle Gates

### Phase 2A — `cudesign-boltzif` (`BoltzIF` All-Atom Inverse Folding)
- **Weight Packer:** `cudesign/boltzgen/pack_weights.py` (packs both `boltzgen1_ifold.ckpt` and `boltzgen1_diverse.ckpt` into 256B-aligned `CUDW` slabs).
- **Engine (`csrc/boltzgen/boltzif_engine.{cuh,cu}` + `boltzif_main.cu`):**
  1. Shared `InputEmbedder` (`depth=1, heads=4`, `s_inputs: [N, 384]`).
  2. `InverseFoldingEncoder`:
     - `topk=30` spatial k-NN graph over `valid_mask` tokens (`center_coords`), sorting/grouping incoming edges per `dst` once.
     - `332`-d all-atom edge features: `4×4` `bb4` Euclidean distances with `GaussianSmearing(0..20, 16)` (`256`) + clipped relative residue index `[-32..32, 65]` (`66`) + `same_chain (1)` + `same_residue (1)` + `token_bonds (1)` + `one_hot(type_bonds, 7)`.
     - `s = Linear(384→128)`, `z = Linear(332→128)`, followed by 6 layers of `MLPAttnGNN` (edge FFN + 4-head scatter-softmax MLP attention + node FFN, frozen eval `BatchNorm1d`).
  3. `InverseFoldingDecoder` (batched `B` sequences in parallel on GPU!):
     - 3 layers of `MLPAttnGNNDecoder`, autoregressive over `order` (`design_mask` tokens) with `aa_constraint_mask`, `inverse_fold_restriction`, homomer `symmetric_group` logit averaging, and temperature / greedy sampling over the 20 canonical AAs (`const.canonicals_offset=2..21`).
     - Eliminates Python's ~3,750–40,000 tiny per-token kernel launches via batched GPU execution + fused scatter-softmax/attention kernels.
- **Oracle Parity Gate (`tests/boltzif_oracle.py`):**
  - Fixture: `third_party/boltzgen/example/inverse_folding/1brs.yaml` (protein complex) + small-molecule ligand complex (`4g37` / `chorismite`).
  - Strict FP32 gates (`allow_tf32=False` vs `CUBLAS_PEDANTIC_MATH`):
    - `s_inputs` max diff `< 1e-4`
    - Encoder `s`, `z` max diff `< 1e-4`
    - Autoregressive `logits` at matched decode order max diff `< 1e-4`, **100% bit-exact greedy & matched-RNG sampled sequences**.

### Phase 2B — `cudesign-boltzgen` (`BoltzGen-1` Pairformer + All-Atom EDM Denoiser)
- **Trunk Modules (`csrc/boltzgen/boltzgen_trunk.{cuh,cu}`):**
  - `InputEmbedder` (`depth=3`) + `RelativePositionEncoder(139→128)` (cyclic wrap) + `token_bonds` + `ContactConditioning`.
  - `TokenDistanceModule`: `DistanceTokenEncoder` (`4×4` bb4 `GaussianSmearing(0..2, 32)` + `d` + `rel_pos` → `Transition` → `512` + 38-bin distogram → `550→64` + 2-block `PairformerNoSeq(64)`), hoisted across recycles.
  - `TemplateModule` (2-block `PairformerNoSeq(64)`, skipped when empty).
  - `MSAModule` (4 blocks: `PairWeightedAveraging(64, 128, 32, 8)` + `Transition(64)` + `OuterProductMean(64→32→128)` + `PairformerNoSeqLayer(128)`).
  - `PairformerModule` (64 blocks, `token_s=384, token_z=128`, `TriMulOut/In`, `TriAttnStart/End`, `AttentionPairBias(384, 128, 16)`, SwiGLU `Transition`).
- **Diffusion Module (`csrc/boltzgen/boltzgen_diffusion.{cuh,cu}`):**
  - `DiffusionConditioning` (`PairwiseConditioning`, `AtomEncoder(structure_prediction=True)`, precomputed `atom_enc_bias`, `atom_dec_bias`, `token_trans_bias`).
  - `DiffusionModule` (`SingleConditioning(768)` + `AtomAttentionEncoder` + 24-layer `DiffusionTransformer(768, 16)` + `AtomAttentionDecoder`), with whole-step CUDA Graph capture.
  - `AtomDiffusion` dilated-Karras 500-step EDM reverse sampler (`sampling_schedule="dilated"`, `time_dilation=2.667`, `step_scale` / `noise_scale` schedules, per-step 3D Kabsch alignment).
- **Oracle Parity Gates (`tests/boltzgen_oracle.py`):**
  - Fixture: `3ivq` (140-res target + 32-res cyclic peptide, deterministic shape) and VHH nanobody (`1nb0` + `gontivimab`).
  - Stage-by-stage strict FP32 parity: `s_inputs`, `z_init`, `TokenDistanceModule`, `MSAModule`, `Pairformer` 1-block & full 64-block trunk (`< 5e-4`), `DiffusionConditioning`, single-step denoiser `x_denoised` RMSD `< 1e-3 Å`, and CUDA Graph vs eager `< 1e-5 Å`.

### Phase 2C — Resident `Boltz-2` Refolding Bridge (`cf-af3 --model=boltz2`)
- Build `third_party/colabfold-cuda/cf-af3` for `sm_80;89;90;120;121`.
- Wire `cudesign/boltzgen/refold_bridge.py` + C++ `.job` client against `cf-af3 --model=boltz2 --serve=<dir>` for resident-weight multi-design refolding (`pLDDT`, `i_pAE`, `i_pTM`, `pTM`, `design_to_target_iptm`).
