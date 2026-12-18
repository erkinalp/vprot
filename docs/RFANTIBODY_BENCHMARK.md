# `cuDesign` Phase 1 — Zero-DGL Native C++/CUDA `RFantibody` Report & Benchmarks

> **Core Mantra:** **Lossless parity first.** All numbers below are measured in **strict IEEE FP32** (`CUBLAS_PEDANTIC_MATH` in `cuDesign`; `allow_tf32=False` in upstream PyTorch/DGL) with zero accuracy shortcuts.

## 1. Architecture Summary

`cuDesign` replaces the entire 3-stage Python/PyTorch/DGL/e3nn `RosettaCommons/RFantibody` stack (`RFdiffusion_Ab` → `ProteinMPNN` → `RF2_Ab`) with five self-contained native C++/CUDA binaries and a unified Python CLI (`cudesign`):

| Binary / Target | Purpose | Dependencies |
|---|---|---|
| `cudesign-mpnn` | Standalone batched `ProteinMPNN` inverse folding + `.qv` Quiver I/O | CUDA Toolkit + cuBLAS only |
| `cudesign-test-se3` | Zero-DGL `SE3Transformer` standalone oracle verifier (`rf2` & `rfdiff` modes) | CUDA Toolkit + cuBLAS only |
| `cudesign-rf2` | Zero-DGL 40-block multi-recycle `RF2_Ab` complex structure predictor | CUDA Toolkit + cuBLAS only |
| `cudesign-rfdiff` | Zero-DGL 40-block `RFdiffusion_Ab` denoiser + whole-step trunk CUDA Graphs + IGSO(3)/Euclidean reverse diffusion | CUDA Toolkit + cuBLAS only |
| `cudesign-rfab` | **100% standalone zero-Python resident 3-stage pipeline** (native C++ `AbPose` → `RFdiffusion_Ab` → `ProteinMPNN` → `RF2_Ab` → `.qv`) with **0 intermediate PDB files** | CUDA Toolkit + cuBLAS only |

### Key Native CUDA Innovations
- **Zero-DGL `SE3Transformer` (`csrc/rfantibody/se3.{cuh,cu}`):** Replaces `dgl`, `e3nn`, and NVIDIA `se3_transformer` with closed-form `l ∈ {0, 1, 2}` spherical harmonics, precomputed Clebsch-Gordan / Wigner-3j bases (`5.96e-8` / 1 ULP match to `e3nn==0.5.9`), chunked radial MLP contractions (`kEdgeChunk = 32768`), and a warp-reduced 2-pass `fused_attention_se3_kernel`.
- **256B-Aligned Flat `CUDW` Weight Slabs (`csrc/common/cuda_utils.cuh`):** Loads all 3 models (`RFdiffusion_Ab` 240 MB + `ProteinMPNN` 6.6 MB + `RF2_Ab` 292 MB = 538 MB) directly into contiguous GPU memory in **`325 ms` total** (17×–60× faster than upstream PyTorch checkpoint + DGL startup).
- **Scoped Zero-Copy Scratch Arena (`DeviceArena` + `ArenaScope`):** Eliminates PyTorch allocator fragmentation and cuts `RF2_Ab` GPU VRAM footprint by **2.58×** (`2,149 MiB` vs `5,546 MiB` reserved on L40S); all 3 models run resident simultaneously in only **`4,022 MiB`** total GPU VRAM.
- **Native C++ `AbPose` Featurizer (`csrc/rfantibody/ab_pose.hpp`):** Parses HLT framework (`H`/`L`) and target (`T`) PDBs, samples fresh CDR loop lengths (N-terminal shrink/expand), computes `interchain_mask`, `+200` target `idx` jump, hotspots, target CoM centering, exact `alpha_t` backbone torsions (refreshed per denoising step `t`), and forward Euclidean + SO(3) $x_T$ diffusion in **`~1.4 ms/design`** with **zero Python runtime dependencies**.
- **Trunk CUDA Graph Capture (`RFdiffAbEngine`):** Captures >2,500 kernels across embeddings, `templ_emb`, 4 `extra_block`s, and 32 `main_block`s into a single `cudaGraphLaunch` with `< 5e-6 Å` diff vs eager, and automatically destroys & re-captures when sampled CDR loop lengths change `L` across designs.

---

## 2. Lossless Oracle Parity Gates (Strict IEEE FP32)

All parity checks compare native CUDA outputs against deterministic upstream `RosettaCommons/RFantibody` PyTorch/DGL/e3nn oracles (`allow_tf32=False`):

### 2.1 `ProteinMPNN` (`cudesign-mpnn` vs upstream `ProteinMPNN_v48_noise_0.2.pt`)

| Complex | Length `L` | `E_idx` Exact | `h_V` Max Diff | `log_probs` Max Diff | `sample_logits` Max Diff | Sampled Sequence Match |
|---|---:|---:|---:|---:|---:|---:|
| **Fab (`H+L+T`)** `ab_rfdiffusion_output.pdb` | 478 | 22,944 / 22,944 (100%) | `4.14e-6` | `5.58e-5` | `4.51e-5` | **1,912 / 1,912 (100% bit-exact)** |
| **VHH (`H+T`)** `nb_des_0.pdb` | 364 | 17,472 / 17,472 (100%) | `4.53e-6` | `4.05e-5` | `3.98e-5` | **1,456 / 1,456 (100% bit-exact)** |

### 2.2 Zero-DGL `SE3Transformer` (`cudesign-test-se3` vs upstream `DGL + e3nn==0.5.9`)

| Mode | Equivariant Bases (`in0/1`, `out0/1`) | `out0` Max Diff | `out1` Max Diff | Cosine Sim |
|---|---:|---:|---:|---:|
| **`rf2`** (`populate_edge=arcsin`, `final_layer=lin`) | `5.96e-8` (1 ULP) | `5.96e-7` | `2.09e-7` | `1.0000000` |
| **`rfdiff`** (`populate_edge=lin`, `final_layer=conv` + `self_interaction`) | `5.96e-8` (1 ULP) | `2.29e-5` | `1.14e-5` | `1.0000000` |

### 2.3 Zero-DGL `RF2_Ab` (`cudesign-rf2` vs upstream `RF2_ab.pt`, VHH `L=364`, L40S)

| Cycle | Cα RMSD | Backbone (N,Cα,C) RMSD | `pLDDT` (ref) | `|ΔpLDDT|` | `i_pAE` (ref) | `|Δi_pAE|` |
|---|---:|---:|---:|---:|---:|---:|
| **Cycle 0** | **`0.00017 Å`** | **`0.00017 Å`** | `0.870462` (`0.870463`) | `5.36e-7` | `18.529011` (`18.529034`) | `2.29e-5` |
| **Cycle 1 (post-recycle + idealize)** | **`0.00018 Å`** | **`0.00019 Å`** | `0.872980` (`0.872981`) | `1.19e-6` | `17.159454` (`17.159481`) | `2.67e-5` |

### 2.4 Zero-DGL `RFdiffusion_Ab` (`cudesign-rfdiff` vs upstream `RFdiffusion_Ab.pt`, VHH `L=364`, L40S)

| Step | Cα RMSD | Backbone RMSD | `pLDDT` Max Diff | `logits_aa` Max Diff | `alpha` Max Diff | Cosine Sim |
|---|---:|---:|---:|---:|---:|---:|
| **Step `t=50` (non-selfcond)** | **`0.00063 Å`** | **`0.00062 Å`** | `1.05e-4` | `1.19e-3` | `1.34e-3` | `1.0000000` |
| **Step `t=49` (selfcond)** | **`0.00013 Å`** | **`0.00013 Å`** | `2.40e-5` | `1.05e-3` | `4.62e-3` | `1.0000000` |
| **Trunk CUDA Graph vs Eager (`t=49`)** | — | `max_abs = 3.82e-6 Å` | — | — | — | `1.0000000` |
| **Native GPU `xyz_to_t2d` + `correct_selfcond`** | — | `mean_abs = 6.33e-6` (`mask_max = 0.0`, `bin_flips = 0.0007%`) | — | — | — | — |

### 2.5 Native C++ `AbPose` Featurizer (`cudesign-rfab featurize-verify` vs upstream `AbSampler`)

| Test Case | `L` / `binderlen` | `idx`, `masks`, `interchain`, `hotspots`, `seq_T`, `t1d`, `xyz_true` | `alpha_t_init` Max Diff | 1-Indexed CDR Map (`H1..L3`) |
|---|---:|---:|---:|---:|
| **VHH (`h-NbBCII10` + `rsv_site3`, shrink H1 / keep H2 / expand H3)** | `372` / `121` | **`0.000e+00` (100% bit-exact)** | **`4.95e-6`** | **100% exact** |
| **Fab H+L (`hu-4D5-8_Fv` + `rsv_site3`, 6 CDR loops + `interchain_mask`)** | `479` / `228` | **`0.000e+00` (100% bit-exact)** | **`2.03e-6`** | **100% exact** |
| **VHH empty specs (`H1:,H2:,H3:` preserving native lengths)** | `378` / `127` | **`0.000e+00` (100% bit-exact)** | **`2.21e-6`** | **100% exact** |

---

## 3. Paired Benchmarks on NVIDIA L40S (Strict IEEE FP32)

### 3.1 `ProteinMPNN` Batched Throughput (Fab `L=478`, `K=48`)

| Batch `B` | Upstream PyTorch (ms) | PyTorch (seq/s) | PyTorch VRAM | `cuDesign` CUDA (ms) | `cuDesign` (seq/s) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 629.34 | 1.6 | 138.7 MiB | **68.77** | **14.5** | **9.15×** |
| 16 | 699.86 | 22.9 | 1,882.3 MiB | **76.53** | **209.1** | **9.15×** |
| 64 | 993.26 | 64.4 | 7,462.2 MiB | **115.63** | **553.5** | **8.59×** |
| 128 | 1,412.03 | 90.6 | 14,896.4 MiB | **170.59** | **750.3** | **8.28×** |

### 3.2 `RF2_Ab` Multi-Recycle Prediction (VHH `L=364`, 10 recycles = 11 cycles)

| Metric | Upstream PyTorch/DGL | `cuDesign` Zero-DGL CUDA | Improvement |
|---|---:|---:|---:|
| **Weight Load Time** | 1,951.5 ms | **115.7 ms** | **16.9× faster** |
| **Per-Cycle Latency** | 1,622.1 ms/cycle | **1,124.5 ms/cycle** | **1.44× faster** |
| **Full Design (11 cycles)** | 17,843.3 ms | **12,369.6 ms** | **1.44× faster** |
| **GPU VRAM (reserved / used)** | 5,546.0 MiB | **2,149.1 MiB** | **2.58× lower VRAM** |

### 3.3 `RFdiffusion_Ab` & Resident 3-Stage Single-Process Pipeline (`cudesign-rfab`, VHH `L=364`, `T=50`)

- **Standalone `cudesign-rfdiff` (L40S, strict FP32, CUDA Graph ON):** weight load **`87.4 ms`**, **`791.2 ms/step`** (`39.56 s` for 50 steps), **`2,123 MiB`** GPU VRAM.
- **Resident 3-Stage `cudesign-rfab run-all` (1 backbone × `T=50` → 2 CDR sequences → 2 × 10-recycle `RF2_Ab` → streaming `.qv`, 0 intermediate PDB files):**
  - **NVIDIA L40S (`sm_89`):** load **`325.0 ms`** | `RFdiffusion_Ab = 40.08 s` | `ProteinMPNN = 80.4 ms` | `RF2_Ab = 24.89 s` (`12.44 s/design`) | **Total = `65.39 s`** | **`4,022.2 MiB`** VRAM for all 3 models resident simultaneously.
  - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, post-Audit #2 exact IGSO(3) & RF2 bridge):** load **`513.6 ms`** | `RFdiffusion_Ab = 25.96 s` (`519 ms/step`, `rfdiff_pLDDT = 0.9961`) | `ProteinMPNN = 136.3 ms` | `RF2_Ab = 14.69 s` (`7.35 s/design`) | **Total = `41.35 s`** | **`4,090.5 MiB`** VRAM | top design **`RF2_pLDDT = 0.9080`, `i_pAE = 4.9282`**.
- **100% Standalone Zero-Python Multi-Design VHH & Fab H+L (`cudesign-rfab run-all --target ... --framework ... --design-loops ...`, NVIDIA L40S, `T=50`, `recycles=10`):**
  - **Multi-Design VHH (`h-NbBCII10` + `rsv_site3`, 2 designs × 2 seqs = 4 scored designs):** Design 0 sampled `L=370` (`H3:11`) and Design 1 sampled `L=365` (`H3:6`) with automatic CUDA Graph re-capture; **`AbPose = 2.83 ms` total (`1.4 ms/design`)**, `load = 998.1 ms`, `RFdiffusion_Ab = 83.49 s`, `ProteinMPNN = 159.4 ms`, `RF2_Ab = 52.11 s`, **Total = `136.79 s`**, **`4,082.2 MiB`** VRAM, top `RF2_pLDDT = 0.9073`, 0 intermediate PDBs, all 4 `.qv` records verified by upstream `Quiver`.
  - **Fab H+L (`hu-4D5-8_Fv` + `rsv_site3`, 1 design × 1 seq, 6 CDR loops):** Sampled `L=475` (`binder=224`, `H1:7, H2:6, H3:6, L1:13, L2:7, L3:9`); **`AbPose = 2.46 ms`**, `load = 345.2 ms`, `RFdiffusion_Ab = 76.26 s`, `ProteinMPNN = 127.4 ms`, `RF2_Ab = 24.13 s`, **Total = `100.90 s`**, **`5,230.2 MiB`** VRAM, **`RF2_pLDDT = 0.9116`**, `.qv` verified by upstream `Quiver` (1,900 ATOM lines, `H/L/T` chains, 48 CDR labels).
- **Blackwell (`sm_120`) Compatibility:** Upstream PyTorch 2.3+cu118+DGL fails on Blackwell RTX PRO 6000 (`no kernel image`), whereas `cuDesign` compiles and passes lossless parity natively on `sm_80;89;90;120;121`.

### 3.4 Default `--fast` Mode (Hand-Tuned Tensor-Core Micro-Kernels + Factorized `SE3` + Whole-Cycle CUDA Graphs)

`cudesign-rf2`, `cudesign-rfdiff`, and `cudesign-rfab` provide two clean precision modes: **`--fast`** (default: hand-tuned Tensor-Core micro-kernels with FP32 accumulation, FP32 residuals, FP32 LayerNorms, and FP32 softmax) and **`--exact`** (opt-in strict lossless IEEE FP32):
- **Factorized `SE3Transformer` Contraction + L2-Resident FP16 `d_kv` + 1-Pass Online Softmax + Deterministic Full-Graph CSR (`csrc/rfantibody/se3.cu`):** Reorders `RadialMLP.w2 + VersatileConvSE3` onto `N` nodes first (`T0[s, o, f, m]`), executes `kv_in0` + `kv_in1` + inline sparse spherical harmonics (`b00`/`b01`/`b11`) in a single warp-per-edge kernel (and likewise for `RFdiffusion_Ab`'s `fin_conv_out0`/`fin_conv_out1`), eliminates the `~812 MB` `radial_w` HBM buffer (~30× fewer FLOPs), stores `d_kv` in L2-resident FP16 (`~25 MB`), reads it once via 1-pass online softmax, and builds full-graph CSR deterministically with zero `atomicAdd`.
- **Zero-Transpose Single-GEMM `BiasedAxialAttn` (`csrc/rfantibody/rf2_ops.cuh`):** Fuses `transpose_pair_ij + LN → FP16`, packs `[W_q; W_k; W_v; W_g]` into one `[4*HD, C]` FP16 GEMM (`AxialAttnCache`), replaces `H × L` tiny `M=32` `attn @ V` GEMMs with **1 single `H`-batched giant `[L*D, L] × [L, L]` GEMM**, and fuses the row transpose into the output gate permute for direct `beta = 1.0f` residual add.
- **Shared `FusedTriMul` & `FusedTransition` (`csrc/common/fused_trimul.cuh`, `fused_transition.cuh`) + Whole-Cycle CUDA Graphs:** Generalized with bias support for `RF2_Ab` `TriMul` (`(128,32)` & `(64,32)`) and ReLU `FFN` (`(128,256)` & `(64,128)`), captured into persistent whole-cycle trunk CUDA Graphs in both `RF2AbEngine` and `RFdiffAbEngine`.

#### Measured Performance & Parity on NVIDIA RTX PRO 6000 Blackwell (`VHH L=364/370` & `Fab H+L L=475`)

| Engine / Stage | `--exact` FP32 | **`--fast` (Default)** | Speedup vs FP32 | Accuracy (`--fast` vs `--exact`) | GPU VRAM (`--fast`) |
|---|---:|---:|---:|---|---:|
| **`cudesign-rf2`** (10 recycles = 11 cycles, VHH `L=364`) | `7,306.3 ms` (`664.2 ms/cycle`) | **`2,663.0 ms` (`242.1 ms/cycle`)** | **`2.74×`** | **`0.168 Å` Cα RMSD** (`0.152 Å` Kabsch), `\|ΔpLDDT\|=3.2e-5`, `\|Δi_pAE\|=0.022` | `2,482.5 MiB` |
| **`cudesign-rfdiff`** (50 steps, CUDA Graph, VHH `L=364`) | `25,362.5 ms` (`507.3 ms/step`) | **`10,499.9 ms` (`210.0 ms/step`)** | **`2.42×`** | `0.0178 Å` (`t=50`), **`0.0032 Å`** (`t=49`) Cα RMSD | `2,298.5 MiB` |
| **3-Stage `cudesign-rfab run-all` (VHH `L=370`, 1×1, `T=50`, `rec=10`)** | ~`33.3 s` | **`14.33 s`** (`11.07 s` RFdiff + `133 ms` MPNN + `2.86 s` RF2) | **`~2.3×`** | `rfdiff_pLDDT=0.9967`, `RF2_pLDDT=0.8941` | `4,386.5 MiB` |
| **3-Stage `cudesign-rfab run-all` (Fab H+L `L=475`, 6 CDRs, 1×1)** | `100.90 s` (L40S) | **`25.86 s`** (`20.23 s` RFdiff + `59.6 ms` MPNN + `5.37 s` RF2) | — | `rfdiff_pLDDT=0.9920`, `RF2_pLDDT=0.9081` | `5,568.5 MiB` |
