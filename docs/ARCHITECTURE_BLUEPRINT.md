# `cuDesign` Architecture & Implementation Blueprint

## Vision

`cuDesign` is a standalone native C++/CUDA suite for biomolecular and antibody binder design, conceived in the spirit of `ColabDesign` + `colabfold-cuda` + `bindcraft2-cuda`. Rather than wrapping slow Python/PyTorch execution loops, each model family compiles to a resident-weight native CUDA engine with whole-step CUDA Graphs, zero-copy device arenas, batched multi-design scheduling, and strict numerical parity against the upstream reference implementation.

## Architectural Synergy Across Engines

| Layer | Shared Across | Native CUDA Strategy |
|---|---|---|
| **Weight Slab & Arena (`csrc/common/`)** | All engines | Single-slab 16B-aligned GPU upload (eliminates thousands of `cudaMalloc`/`cudaMemcpy` calls), growable VMM scratch arena (`cuMemCreate`/`cuMemMap`), resident multi-checkpoint pool |
| **Pairformer / Triangle Core** | `boltzgen`, `rfantibody` (2D track), `af2`/`af3` | Direct reuse & extension of `colabfold-cuda/af3/src/` (`trunk.cuh`, `pairtrack.cuh`, `fusedtriangle.cuh`, `flash.cuh`, `diffusion.cuh`, `atom.cuh`) |
| **Graph Inverse Folding (`csrc/mpnn/`)** | `rfantibody` (`ProteinMPNN`), `boltzgen` (`BoltzIF`), general binder design | Fused k-NN distance/RBF edge featurizer + resident BF16/FP16 message-passing encoder/decoder + batched autoregressive sampling (100+ sequences in milliseconds, bit-identical deterministic seed parity) |
| **3-Track SE(3) Core (`csrc/rfantibody/`)** | `RFdiffusion_Ab` & `RF2_Ab` | Shared 1D/2D Evoformer-like track + native CUDA SE(3)-Transformer / Tensor-Field-Network spherical harmonics & Clebsch-Gordan message passing + rigid-body IPA/frame updates |
| **Validation Refolding** | `boltzgen` (Boltz-2), `rfantibody` (RF2_Ab), general (AF2/AF3) | Resident `cf-af3 --model=boltz2`, native `RF2_Ab`, and `cf-af2` (zero cold reloads between designs) |
| **Streaming I/O** | All engines | Native C++ `.qv` Quiver + mmCIF/PDB reader/writer keeping multi-design campaigns resident in GPU memory from generation through filtering |

---

## Phased Delivery Plan & Verification Gates

### Phase 0 — Repository Setup & Upstream Submodules (CPU-Only)
- Initialize `cuDesign` standalone repository with clean public/internal separation.
- Pin upstream references under `third_party/`:
  - `third_party/boltzgen` (`HannesStark/boltzgen`)
  - `third_party/RFantibody` (`RosettaCommons/RFantibody`)
  - `third_party/colabfold-cuda` (`sanjyotshenoy/colabfold-cuda`)
- Document exact checkpoint formats, layer inventories, and featurization contracts from upstream codebases.

### Phase 1 — Native CUDA BoltzGen Engine (`csrc/boltzgen/`, `cudesign/boltzgen/`)
*Why first:* BoltzGen shares its Pairformer trunk, atom encoder/decoder, EDM diffusion denoiser, and Boltz-2 refolding backbone directly with `colabfold-cuda/af3/` (which already runs Boltz-2 6.5× faster than PyTorch).

1. **Phase 1A — Oracle Fixture Harness (`tests/boltzgen_oracle.py`):**
   - Run upstream `HannesStark/boltzgen` on deterministic seeds for `nanobody-anything` (e.g., PD-L1 VHH) and `protein-anything` specs.
   - Dump intermediate tensors: input token/atom features, recycled Pairformer `(s, z)`, single EDM denoising step `x_denoised` for fixed noise `ε`, `BoltzIF` logits, and Boltz-2 refold coordinates + confidence metrics (`pLDDT`, `i_pTM`, `i_pAE`).
2. **Phase 1B — Native CUDA Pairformer + EDM Denoiser:**
   - Extend `colabfold-cuda/af3/src/` with BoltzGen's design-conditioning embeddings (binding-site/hotspot masks, framework/CDR masks, covalent/symmetry constraints, sequence-structure co-design heads).
   - Capture the entire EDM denoising step (200 steps/sample) in a **whole-step CUDA Graph** with device-side timestep/noise buffers -> near-zero host launch overhead.
   - Support batched sampling (`B` designs concurrently sharing resident weights).
3. **Phase 1C — Native CUDA `BoltzIF` + Resident Boltz-2 Refold:**
   - Port `BoltzIF` inverse folding to `csrc/mpnn/` (shared graph-transformer / MPNN kernels).
   - Route refolding directly through resident `cf-af3 --model=boltz2` (zero process respawn, zero weight reload).
4. **Phase 1 Verification Gate:**
   - Pairformer `(s, z)` max abs diff `< 1e-2` (BF16) / `< 1e-4` (FP32); single-step EDM denoised all-atom RMSD `< 0.02 Å` at matched noise `ε`; `BoltzIF` top-1 sequence agreement `> 99%` & logit cos-sim `> 0.999`; Boltz-2 refold `|Δi_pTM| < 2e-3`, Cα RMSD `< 0.05 Å`.
   - End-to-end paired `nanobody-anything` benchmark vs upstream PyTorch BoltzGen on RTX PRO 6000 / H200 / A100 / DGX Spark.

### Phase 2 — Native CUDA RFantibody Engine (`csrc/rfantibody/`, `csrc/mpnn/`, `cudesign/rfantibody/`)
*Goal:* Accelerate the full `RFdiffusion_Ab → ProteinMPNN → RF2_Ab` antibody & nanobody pipeline in a single resident GPU process.

1. **Phase 2A — Oracle Fixture Harness (`tests/rfantibody_oracle.py`):**
   - Run upstream `RosettaCommons/RFantibody` on deterministic VHH and Fab targets (fixed framework template + CDR loop ranges + epitope hotspots).
   - Dump fixed-noise single-step `RFdiffusion_Ab` backbone updates, `ProteinMPNN` CDR log-probabilities, and `RF2_Ab` predicted complex coordinates + `i_pAE` / `pLDDT` / `CDR_RMSD`.
2. **Phase 2B — Native CUDA `ProteinMPNN` (`csrc/mpnn/`):**
   - Standalone C++/CUDA ProteinMPNN (k-NN RBF edge features + 3 encoder + 3 decoder message-passing layers + masked autoregressive CDR decoding).
   - Batched evaluation of 64–256 sequences per backbone in `< 5 ms`.
3. **Phase 2C — Shared 3-Track CUDA Core (`RFdiffusion_Ab` + `RF2_Ab`):**
   - Native CUDA 1D MSA/sequence track + 2D template/pair track (framework distance/dihedral template embedder + axial/triangle attention & updates) + 3D **SE(3)-Transformer** (fused spherical harmonics `Y_lm`, radial MLP, Clebsch-Gordan tensor product & equivariant attention in registers/shared memory — replacing DGL/PyTorch scatter overhead!).
   - Whole-step CUDA Graph capture for the `T=50` `RFdiffusion_Ab` denoising loop and `RF2_Ab` recycling loop.
   - Native `.qv` Quiver streaming: zero intermediate PDB disk I/O between stages.
4. **Phase 2 Verification Gate:**
   - Single-step `RFdiffusion_Ab` Cα/N/C/O RMSD `< 0.02 Å` at matched noise; `ProteinMPNN` logit max diff `< 1e-3` (FP32) / bit-exact greedy CDR sequences; `RF2_Ab` `|Δi_pAE| < 3e-3`, backbone RMSD `< 0.05 Å`.
   - End-to-end paired 100-design VHH/Fab campaign benchmark vs upstream PyTorch `RFantibody`.

### Phase 3 — Unified `cuDesign` Hub & Differentiable Engines
- Unified Python & CLI API (`cudesign run --engine boltzgen|rfantibody|bindcraft2 ...`) mirroring ColabDesign's ergonomics.
- Optional differentiable gradient-based antibody/binder hallucination bridging `bindcraft2-cuda` (`af2`/`grad`) and `colabfold-cuda/grad` (`train-boltz2` / `train-of3`).
- Prebuilt native binary releases (`x86_64` CUDA 12/13 + `aarch64` DGX Spark `sm_121`).
