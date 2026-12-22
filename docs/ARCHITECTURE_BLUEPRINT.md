# `vProt` Architecture & Implementation Blueprint

## Vision

`vProt` *(formerly `cuDesign`)* is a standalone native C++/CUDA and Apple Silicon Metal suite for biomolecular and antibody binder design, conceived in the spirit of `ColabDesign` + `colabfold-cuda` + `colabfold-metal` + `bindcraft2-cuda`. Rather than wrapping slow Python/PyTorch execution loops, each model family compiles to a resident-weight native GPU engine with whole-step CUDA Graphs (NVIDIA) or unified-memory MPS/MSL pipelines (Apple Silicon), zero-copy device arenas, batched multi-design scheduling, and strict numerical parity against the upstream reference implementation.

## Architectural Synergy Across Engines

| Layer | Shared Across | Native CUDA (`csrc/cuda/`) | Native Apple Silicon Metal (`csrc/metal/`) |
|---|---|---|---|
| **Shared Formats & IPC (`csrc/common/`)** | All engines | Backend-agnostic `.cudw` slab reader (`cudw_reader.hpp`), `.qv` Quiver/PDB I/O (`pdb_quiver.hpp`), and JSON-over-stdio `--serve` protocol (`serve_ipc.hpp`) | Identical headers and `.cudw` weight files shared verbatim |
| **Weight Slab & Arena** | All engines | Single-slab 16B-aligned GPU upload, growable CUDA VMM scratch arena (`csrc/cuda/common/vmm_arena.cuh`), resident multi-checkpoint pool | Zero-copy `MTLResourceStorageModeShared` slabs, bump-allocated `MetalArena` / `ChunkedArena`, unified memory reporting |
| **Pairformer / Triangle Core** | `boltzgen`, `rfantibody` (2D), `af2`/`af3` | Direct reuse & extension of `colabfold-cuda/af3/src/` (`trunk.cuh`, `pairtrack.cuh`, `fusedtriangle.cuh`, `flash.cuh`, `diffusion.cuh`) | Runtime-compiled embedded MSL (`embed_msl.py`, Xcode CLT only) + cached `MPSMatrixMultiplication` + 32×32 tiled TriMul + hardware `simd_sum`/`simd_max` reductions |
| **Graph Inverse Folding** | `ProteinMPNN`, `SolubleMPNN`, `AbMPNN`, `BoltzIF` | Fused k-NN RBF edge featurizer + BF16/FP16 encoder/decoder + batched & multi-state autoregressive sampling (`csrc/cuda/mpnn/`) | Fused small-`M` (`M <= 16`) simdgroup-reduction kernels + MPS GEMMs + 1-ULP minimax `erf_exact` (`csrc/metal/mpnn/`, `csrc/metal/boltzgen/`) |
| **3-Track SE(3) Core** | `RFdiffusion_Ab` & `RF2_Ab` | Zero-DGL 1D/2D + SE(3)-Transformer spherical harmonics/Clebsch-Gordan CUDA kernels + rigid-body frame updates (`csrc/cuda/rfantibody/`) | Zero-DGL native Metal SE(3)-Transformer, `RF2_Ab`, `RFdiffusion_Ab`, and fused 3-stage `vprot-rfab` (`csrc/metal/rfantibody/`) |
| **Differentiable AF2 & Physics** | `bindcraft2`, `germinal`, `germinal-multi`, `relax` | `nanobind` XLA FFI `_core` (`csrc/cuda/bindcraft2/`) + CUDA Graphs + optional cuEquivariance + native CUDA `vprot-relax` (`csrc/cuda/relax/`) | Zero-atomic-float Metal AF2 forward+backward XLA FFI `_core` (`csrc/metal/bindcraft2/`) + native Metal Amber99SB `vprot-relax` (`csrc/metal/relax/`) |
| **Validation Refolding** | `boltzgen` (Boltz-2), `rfantibody` (`RF2_Ab`), general (`AF2`/`AF3`) | Resident `cf-af3 --model=boltz2`, native `RF2_Ab`, and `cf-af2` (`third_party/colabfold-cuda`) | Resident Metal `cf-af3 --model=boltz2`, native Metal `RF2_Ab`, Metal `_core` (`bc2_af2_forward`), and `cf-af2` (`third_party/colabfold-metal`) |

---

## Phased Delivery Plan & Verification Gates

### Phase 0 — Repository Setup & Upstream Submodules (CPU-Only)
- Initialize `cuDesign` standalone repository with clean public/internal separation.
- Pin upstream references under `third_party/`:
  - `third_party/boltzgen` (`HannesStark/boltzgen`)
  - `third_party/RFantibody` (`RosettaCommons/RFantibody`)
  - `third_party/colabfold-cuda` (`sanjyotshenoy/colabfold-cuda`)
- Document exact checkpoint formats, layer inventories, and featurization contracts from upstream codebases.

### Phase 1 — Native CUDA RFantibody Engine (`csrc/rfantibody/`, `csrc/mpnn/`, `cudesign/rfantibody/`)
*Why first:* Upstream `RFantibody` suffers from both DGL/PyTorch `SE3Transformer` build/runtime overhead (especially on CUDA 12/13, Blackwell `sm_120`, and DGX Spark `sm_121`) and three separate Python processes exchanging intermediate PDB/`.qv` files on disk. Both `RFdiffusion_Ab` and `RF2_Ab` share the same RoseTTAFold2 3-track (1D + 2D + 3D SE(3)-Transformer) backbone, so building a zero-DGL native CUDA 3-track + `ProteinMPNN` engine once accelerates the entire `RFdiffusion_Ab → ProteinMPNN → RF2_Ab` antibody & nanobody pipeline in a single resident GPU process.

1. **Phase 1A — Native CUDA `ProteinMPNN` (`csrc/mpnn/`) + Oracle Parity:**
   - Run upstream `ProteinMPNN` on canonical RFantibody VHH (`h-NbBCII10`) and Fab (`hu-4D5-8_Fv`) inputs to dump deterministic reference logits and CDR sequences (`tests/rfantibody_mpnn_oracle.py`).
   - Implement standalone C++/CUDA `ProteinMPNN` (5-atom k-NN RBF edge featurizer + 3 encoder + 3 decoder message-passing layers + masked autoregressive CDR decoding) + native `.qv` Quiver and PDB I/O (`csrc/common/`).
   - Batched evaluation of 64–256 sequences per backbone in `< 5 ms`.
2. **Phase 1B — Zero-DGL Native CUDA SE(3)-Transformer & `RF2_Ab` (`csrc/rfantibody/`):**
   - Run upstream `RosettaCommons/RFantibody` `RF2_Ab` on canonical VHH/Fab targets to dump deterministic intermediate & final tensors (`tests/rfantibody_oracle.py`).
   - Implement the shared 3-track CUDA core: 1D MSA/sequence track + 2D template/pair track (framework distance/dihedral template embedder + axial/triangle attention & updates) + 3D **SE(3)-Transformer** (exact spherical harmonics `Y_lm`, radial MLP, Clebsch-Gordan equivariant basis & equivariant attention in pure CUDA — zero DGL dependency) + rigid-body frame updates + recycling & auxiliary confidence heads (`i_pAE`, `pLDDT`, `CDR_RMSD`).
   - Validate per-block and end-to-end deterministic `RF2_Ab` parity before adding diffusion sampling noise.
3. **Phase 1C — Native CUDA `RFdiffusion_Ab`, Whole-Step CUDA Graphs & Resident 3-Stage Pipeline:**
   - Extend the verified 3-track + SE(3) CUDA core with `RFdiffusion_Ab` timestep/self-conditioning embeddings, motif-mask freezing, and exact Euclidean + IGSO(3) reverse diffusion (`T=50`).
   - Capture the `RFdiffusion_Ab` denoising step and `RF2_Ab` recycle step in **whole-step CUDA Graphs**.
   - Fuse `RFdiffusion_Ab → ProteinMPNN → RF2_Ab` in a single resident GPU executable streaming native `.qv` Quiver data with zero intermediate PDB disk I/O.
4. **Phase 1 Verification Gate:**
   - `ProteinMPNN` logit max diff `< 1e-3` (FP32) & bit-exact greedy CDR sequences; `RF2_Ab` `|Δi_pAE| < 3e-3`, backbone RMSD `< 0.05 Å`; single-step `RFdiffusion_Ab` Cα/N/C/O RMSD `< 0.02 Å` at matched noise.
   - End-to-end paired VHH/Fab campaign benchmark vs upstream PyTorch `RFantibody` (throughput, latency, NVML peak VRAM).

### Phase 2 — Native CUDA BoltzGen Engine (`csrc/boltzgen/`, `cudesign/boltzgen/`)
*Synergy:* BoltzGen shares its Pairformer trunk, atom encoder/decoder, EDM diffusion denoiser, and Boltz-2 refolding backbone directly with `colabfold-cuda/af3/` (which already runs Boltz-2 6.5× faster than PyTorch) and reuses `csrc/mpnn/` for `BoltzIF`.

1. **Phase 2A — Oracle Fixture Harness (`tests/boltzgen_oracle.py`):**
   - Run upstream `HannesStark/boltzgen` on deterministic seeds for `nanobody-anything` (e.g., PD-L1 VHH) and `protein-anything` specs.
   - Dump intermediate tensors: input token/atom features, recycled Pairformer `(s, z)`, single EDM denoising step `x_denoised` for fixed noise `ε`, `BoltzIF` logits, and Boltz-2 refold coordinates + confidence metrics (`pLDDT`, `i_pTM`, `i_pAE`).
2. **Phase 2B — Native CUDA Pairformer + EDM Denoiser:**
   - Extend `colabfold-cuda/af3/src/` with BoltzGen's design-conditioning embeddings (binding-site/hotspot masks, framework/CDR masks, covalent/symmetry constraints, sequence-structure co-design heads).
   - Capture the entire EDM denoising step (200 steps/sample) in a **whole-step CUDA Graph** with device-side timestep/noise buffers -> near-zero host launch overhead.
   - Support batched sampling (`B` designs concurrently sharing resident weights).
3. **Phase 2C — Native CUDA `BoltzIF` + Resident Boltz-2 Refold:**
   - Port `BoltzIF` inverse folding to `csrc/mpnn/` (shared graph-transformer / MPNN kernels).
   - Route refolding directly through resident `cf-af3 --model=boltz2` (zero process respawn, zero weight reload).
4. **Phase 2 Verification Gate:**
   - Pairformer `(s, z)` max abs diff `< 1e-2` (BF16) / `< 1e-4` (FP32); single-step EDM denoised all-atom RMSD `< 0.02 Å` at matched noise `ε`; `BoltzIF` top-1 sequence agreement `> 99%` & logit cos-sim `> 0.999`; Boltz-2 refold `|Δi_pTM| < 2e-3`, Cα RMSD `< 0.05 Å`.
   - End-to-end paired `nanobody-anything` benchmark vs upstream PyTorch BoltzGen on RTX PRO 6000 / H200 / A100 / DGX Spark.

### Phase 3 — Unified `cuDesign` Hub & Differentiable Engines
- Unified Python & CLI API (`vprot run --engine vprot-boltzgen|vprot-rfantibody|vprot-bindcraft2|vprot-germinal|vprot-germinal-multi ...`) mirroring ColabDesign's ergonomics.
- Optional differentiable gradient-based antibody/binder hallucination bridging `bindcraft2-cuda` (`af2`/`grad`) and `colabfold-cuda/grad` (`train-boltz2` / `train-of3`).
- Prebuilt native binary releases (`x86_64` CUDA 12/13 + `aarch64` DGX Spark `sm_121`).
- **Formal PTX Verification Track (Planned — [Lachesis](https://github.com/builtin-pb/Lachesis)):** Formally verify custom PTX/fused CUDA kernels (`fused_attention_se3_kernel`, `versatile_conv`, and Phase 2 BoltzGen Tensor-Core kernels) for memory safety, data-race freedom, termination, and strict numerical bounds using Lean 4 PTX semantics.

### Phase 4 — Native Apple Silicon Metal Backend (`csrc/metal/`, Shipped)
- **Full Feature Parity on macOS (`arm64`):** Ported all 5 engine families (`vprot-mpnn`, `vprot-boltzif`, `vprot-boltzgen`, `vprot-relax`, `vprot-rfab`/`vprot-rf2`/`vprot-rfdiff`/`vprot-test-se3`, and differentiable AF2 `_core` for `BindCraft2`/`Germinal`/`Germinal-multi`) plus `third_party/colabfold-metal` (`cf-af2`/`cf-af3`) behind an `if(APPLE)` CMake dispatch.
- **Zero-Xcode Build & Strict Oracle Gate:** Runtime-compiled embedded MSL shaders (`csrc/metal/common/embed_msl.py`, Xcode Command Line Tools only) verified against upstream CPU PyTorch/JAX FP32 oracles (`100%` MPNN/BoltzIF greedy parity, `0.000018 Å` AF2 Cα RMSD, `grad cos = 1.000000`, `59 passed` unit gate, `macos-15` GitHub Actions CI).
- See [docs/METAL_BACKEND.md](METAL_BACKEND.md) for the complete Metal architecture, parity tables, and Apple M4 Pro benchmarks.
