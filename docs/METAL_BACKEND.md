# vProt Apple Silicon Metal Backend (`csrc/metal/`)

`vProt` provides a complete, standalone **native Apple Silicon Metal backend** (`arm64`, M1–M4) covering every engine in the suite — `ProteinMPNN` / `SolubleMPNN` / `AbMPNN`, `BoltzIF`, `BoltzGen-1`, `RFantibody` (`RFdiffusion_Ab` + `RF2_Ab` + SE(3)-Transformer), `vprot-relax` (Amber99SB L-BFGS), `BindCraft2`, `Germinal`, `Germinal-multi`, `cf-af2` / `cf-af3` (via `third_party/colabfold-metal`), and resident `vprot serve` daemons.

It reuses the exact same `.cudw` packed weight format, shared C++20 headers (`csrc/common/{cudw_reader.hpp,pdb_quiver.hpp,serve_ipc.hpp}`), and Python orchestration (`vprot/`) as the CUDA backend, while requiring **only Xcode Command Line Tools** (no full Xcode.app, no CUDA, no PyRosetta, no DGL).

---

## 1. Architecture & Design Choices

| Component | Path | Metal Strategy |
|---|---|---|
| **Runtime MSL & Context** | `csrc/metal/common/{metal_ctx.hpp,metal_ctx.mm,common_ops.metal,embed_msl.py}` | Embeds `.metal` shader sources into C++ string literals at build time and compiles them via `newLibraryWithSource:` at runtime (`MTLMathModeSafe` on macOS 15+ for `--exact`), eliminating the full `Xcode.app` / `xcrun metal` dependency. |
| **Unified Memory Arenas** | `csrc/metal/common/metal_ctx.hpp` | Zero-copy `MTLResourceStorageModeShared` flat weight slabs and bump-allocated scratch arenas (`MetalArena` / `ChunkedArena`) with `recommendedMaxWorkingSetSize` and `currentAllocatedSize` reporting for `vprot serve` VRAM budgets. |
| **GEMM & Micro-Kernels** | `csrc/metal/common/metal_ctx.mm` | Cached `MPSMatrixMultiplication` plans (`FP32` and `FP16->FP32`) paired with fused small-`M` (`M <= 16`) simdgroup-reduction kernels inside a single `MTLComputeCommandEncoder` (zero encoder switches + fused bias/ReLU/GELU). |
| **Exact Math Primitives** | `csrc/metal/common/common_ops.metal` | 1-ULP 2-region minimax polynomial `erf_exact` (`max_abs = 1.19e-7` vs `math.erf`) and `1.0f / sqrt(...)` for strict IEEE FP32 parity on `GELU(approximate='none')`, LayerNorm, and BatchNorm. |
| **Graph Inverse Folding** | `csrc/metal/mpnn/`, `csrc/metal/boltzgen/boltzif_*` | Standalone `vprot-mpnn` (single-state & tied multi-state `AbMPNN`) and `vprot-boltzif` (all-atom protein/ligand/NA) with native `--serve` JSON-stdio daemons. |
| **All-Atom Diffusion** | `csrc/metal/boltzgen/boltzgen_metal.*` | All 12 `BoltzGen-1` stages (MSA + 48-block Pairformer + Atom Encoder/Decoder + batched EDM denoiser + resident `BoltzIF` + `--serve`). |
| **3-Track SE(3) Antibody** | `csrc/metal/rfantibody/` | Zero-DGL native Metal SE(3)-Transformer (`vprot-test-se3`), `RF2_Ab` (`vprot-rf2`), `RFdiffusion_Ab` (`vprot-rfdiff`), and fused 3-stage `vprot-rfab` (`AbPose → RFdiff → MPNN → RF2 → .qv`, zero intermediate PDBs). |
| **Amber99SB Physics** | `csrc/metal/relax/relax_main.mm` | Native Metal heavy-atom Amber99SB L-BFGS relaxer (`vprot-relax`) built on `third_party/colabfold-metal` kernels with `--serve` IPC. |
| **Differentiable AF2 `_core`** | `csrc/metal/bindcraft2/` | Native Metal AF2-Multimer/PTM forward + frozen-weight rematerialized backward exposed as a `nanobind` XLA FFI extension (`vprot/design/bindcraft2/_core*.so`). Uses CPU-platform XLA FFI targeting the Metal GPU directly, zero floating-point atomics (chunked SDPA + tiled TriMul + hardware `simd_sum`/`simd_max` reductions), and zero-dual-write FP16 forward inference. |
| **Refolding Servers** | `third_party/colabfold-metal/` | Resident Metal `cf-af2` and `cf-af3 --model=boltz2` binaries (auto-discovered on macOS by `vprot/runtime.py`). On macOS, `BC2ValPredictor` routes through native Metal `_core` (`bc2_af2_forward`) by default. |

### Two-Mode Precision Contract on Metal

- **`--exact`**: Strict IEEE FP32 (`MTLMathModeSafe` + FP32 `MPSMatrixMultiplication` + FP32 norms/accumulators), verified against upstream PyTorch/JAX CPU FP32 (`allow_tf32=False`) oracles.
- **`--fast` (default)**: Uses fused small-`M` FP16-weight kernels (`M <= 16`) and FP16 `MPSMatrixMultiplication` where verified faster and accurate (`N >= 512, K >= 256, >= 128M MACs` in general linear ops; single-output zero-dual-write FP16 forward in `bc2_af2_forward`).
- **Differentiable AF2 backward (`bc2_af2_design_fwd`/`bwd`)**: Intentionally executes in strict FP32 on Metal (`grad cos = 1.000000`). Apple Silicon MPS does not expose native BF16 GEMM, and empirical testing on `hPDL1` (`L=194, nr=1`) showed that mixing an FP16 forward tape with FP32 backward rematerialization degraded 48-block Evoformer gradient cosine (`-0.15`) with no wall-time speedup (`0.98×`).

---

## 2. Installation & Build (macOS Apple Silicon)

**Prerequisites:** macOS 14+ on Apple Silicon (M1–M4), Xcode Command Line Tools (`xcode-select --install`), CMake ≥ 3.24, Python 3.12+.

```bash
# 1. Clone with submodules and install Python package + JAX CPU host runtime
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11,<0.12"

# 2. Build all 8 CMake Metal binaries + Metal BindCraft2/Germinal _core + colabfold-metal (cf-af2/cf-af3)
bash scripts/build_ext.sh --all

# Or build individual components:
#   cmake -S . -B build && cmake --build build -j   # vprot-{mpnn,boltzif,boltzgen,relax,rf2,rfdiff,rfab,test-se3}
#   bash scripts/build_ext.sh                       # vprot/design/bindcraft2/_core*.so
#   bash third_party/colabfold-metal/build.sh all   # cf-af2, cf-af3, af3-featurise

# 3. Download & pack model weights (identical .cudw format to CUDA)
vprot weights setup --engine all

# 4. Verify Metal GPU, all 10/10 binaries, and all 5/5 engines
vprot info
vprot engines
```

---

## 3. Strict IEEE FP32 Oracle Parity (`--exact` vs Upstream PyTorch / JAX CPU)

All parity tests were verified on Apple M4 Pro (macOS 15.6, AppleClang 17.0.0) against upstream PyTorch (`allow_tf32=False`) or JAX CPU FP32 reference outputs:

| Engine / Case | Shape / Configuration | Verified Parity Metrics |
|---|---|---|
| **ProteinMPNN VHH** (`nb_des_0.pdb`) | `L=364, B=4, K=48` | `E_idx` `17472/17472`, `h_V` `2.71e-6`, `h_E` `6.44e-6`, `logits` `1.55e-5`, greedy **`1456/1456` (100%)** |
| **ProteinMPNN Fab** (`ab_des_0.pdb`) | `L=478, B=4, K=48` | `E_idx` `22944/22944`, `h_V` `1.73e-6`, `h_E` `8.58e-6`, `logits` `2.00e-5`, greedy **`1912/1912` (100%)** |
| **AbMPNN Multistate** (`abmpnn.cudw`) | `S=2, G=12` (`[1,1]` & `[1,0.5]`) | Greedy probs **`0.000e+00`**, greedy **`12/12` (100%)**; `T=0.2` step-0 probs `3.27e-5` |
| **BoltzIF Protein** (`1brs.yaml`) | `M=1536, N=197, Nv=195` | `s_inputs` `4.77e-7`, `s_enc` `1.18e-6`, `z_enc` `3.52e-6`, `logits` `1.72e-5`, greedy **`197/197` (100%)**, `B=8` `0.000e+00` |
| **BoltzIF Protein+Ligand** (`4g37.yaml`) | `M=4256, N=576, Nv=560` | `s_inputs` `1.73e-6`, `s_enc` `3.53e-5`, `z_enc` `5.72e-5`, `logits` `1.91e-5`, greedy **`576/576` (100%)**, `B=8` `0.000e+00` |
| **BoltzGen-1** (`vprot-boltzgen`) | All 12 stages (MSA, 48-block Pairformer, AtomEnc/Dec, EDM) | Strict FP32 lossless parity verified across all 12 stages vs CPU PyTorch |
| **RFantibody** (`vprot-rfab`) | SE(3)-Transformer, `RF2_Ab`, `RFdiffusion_Ab` | Strict FP32 parity verified across SE(3), `RF2_Ab`, and `RFdiffusion_Ab` vs CPU PyTorch |
| **Amber99SB Relax** (`vprot-relax`) | `hPDL1` (`115 aa`, heavy-atom L-BFGS) | Exact force/energy parity; `+1462.2 → -2784.5 kcal/mol`, `0` violations, `0.40 Å` RMSD |
| **BindCraft2 / Germinal (`_core` FP32)** | `model_1_multimer_v3 (nr=1)` vs JAX CPU | **`CA RMSD = 0.000018 Å`**, **`|ΔL| = 0.000e+00`**, **`grad cos = 1.000000`** (`relL2 = 3.59e-4`) |
| **BindCraft2 / Germinal (`_core` PTM + Replay)** | `model_1_ptm` (2-chain + template), `BINDER_ALONE`, 2-state | `CA RMSD = 0.002046 Å`, `|ΔpLDDT| = 4.89e-6`, `|ΔiPTM| = 2.98e-8`; `B=2` vs `B=1` `0.000e+00`; 2-state `g1+g2 == g12` **`0.000e+00`** (`cos = 1.00000000`) |
| **Metal AF2 Forward FP16 (`bc2_af2_forward`)** | `model_1_multimer_v3`, `L=180` (`nr=0` / `nr=3`) | `nr=0`: `mean|ΔpLDDT| = 1.08e-4`, `CA RMSD = 0.045 Å`; `nr=3`: `mean|ΔpLDDT| = 4.37e-4`, `CA RMSD = 0.208 Å` |

---

## 4. Verified Apple M4 Pro Benchmarks (48 GB Unified Memory)

All benchmarks were measured sequentially on a warm Apple M4 Pro (48 GB unified memory, 36.0 GiB Metal working set, macOS 15.6) with zero GPU contention:

### Interactive & Serving Workloads (Sub-Second to Seconds)

| Workload | Cold CLI | Warm `--serve` / Native Metal | Peak GPU Mem | Notes |
|---|---:|---:|---:|---|
| **`vprot-mpnn` (`hPDL1`, `L=115`, `B=1`)** | — | **`43.5 ms`** `--fast` vs `61.6 ms` `--exact` (`1.42×`) | `10.0 MiB` | `B=64`: `163.2 ms` (`392.1 seq/s`); `B=128`: `300.7 ms` (`425.7 seq/s`) |
| **`vprot-mpnn` (VHH `L=364`, `B=1`)** | `143.7 ms` | **`80.7 ms`** (`1.78×`) | `~18 MiB` | Resident `--serve` daemon via `VProtServer` HTTP/stdio |
| **`vprot-mpnn multistate` (`AbMPNN`, `S=2, B=4`)** | — | **`152.5 ms`** | `~18 MiB` | Tied multi-state resident daemon |
| **`vprot-boltzif` (`1brs`, `M=1536, N=197`)** | `113.9 ms` | **`35.5 ms`** (`B=1`, `36.3 ms` `--serve`, `3.14×`) | `~134 MiB` | Scales to **`1,455–1,523 seq/s`** at `B=128` (`84–88 ms/batch`) |
| **`vprot-relax` (`hPDL1`, 115 aa)** | — | **`255.5 ms/struct`** median (`3.91 struct/s`) | `0.45 MiB` | `226.9–290.6 ms` range over 10× warm `--serve` calls, `0` violations |
| **`cf-af2` (`model_1_ptm`, int8, 68 aa)** | `4.23 s` (MSL compile) | **`98.4–102.4 ms/pass`** (`~0.4 s` / 4 passes) | — | pLDDT `85.35`, pTM `0.6083` |
| **`cf-af3` (`boltz2`, int8, 68 aa, 200 diff steps)** | — | **`9.12 s`** (`trunk 3.26 s`, `diff 5.66 s`, `conf 69 ms`) | — | pLDDT `96.53`, pTM `0.8198` |

### Heavy Generation & Hallucination Workloads (Honest Long-Horizon Findings)

| Pipeline | Workload | Measured Wall Time | Peak GPU Mem | Honest Comparison vs CUDA (RTX PRO 6000 Blackwell) |
|---|---|---:|---:|---|
| **`vprot-boltzgen` + `BoltzIF`** | `3ivq` cyclotide (`M=1600, N=176`, `rec=3`, `steps=200`, `4 designs × 4 seqs`) | **`73.5 s`** native GPU (`~18.4 s/design`; `trunk 11.3 s`, `EDM 61.4 s`, `BoltzIF 173 ms`) | `3.70 GiB` | ~10–15× slower than Blackwell (`~1.1 s` for `4×50` steps), still practical for local interactive prototyping. |
| **`vprot-rfab` VHH** | `h-NbBCII10` + `rsv_site3` (`L=368`, `T=50`, `rec=10`, `2 designs × 2 seqs`) | **`17.0 min`** (`RFdiff 6.24 s/step`, `MPNN 256 ms`, `RF2 9.8 s/rec`) | `3.90 GiB` | ~35–45× slower than Blackwell (`14.3 s`); 0 crashes, 0 intermediate PDBs. |
| **`vprot-rfab` Fab H+L** | `hu-4D5-8_Fv` + `rsv_site3` (`L=467`, 6 CDRs, `T=50`, `rec=10`, `2×2`) | **`27.5 min`** (`RFdiff 10.1 s/step`, `MPNN 328 ms`, `RF2 15.9 s/rec`) | `5.13 GiB` | ~40–60× slower than Blackwell (`25.9 s`); 0 crashes, 0 intermediate PDBs. |
| **`BindCraft2` (`_core`)** | `hPDL1` (`L=180`), `nr=0` FP16 fwd / `nr=3` refold / `nr=1` FP32 design step | **`5.28–5.69 s`** (`nr=0` FP16) / **`23.2 s`** (`nr=3` FP16) / **`25.0 s`** (`nr=1` FP32 step; `30.9 min` for 90-step traj) | `1.50 GiB` (flat, 0 leaks) | ~40–50× slower than Blackwell (`~0.52 s/step`) due to lower M4 Pro TFLOPS/bandwidth and strict FP32 backward. Ideal for local debugging and single-trajectory prototyping; use CUDA GPUs for large multi-trajectory screening campaigns. |
| **`Germinal` (`K=1`) & `Germinal-multi` (`K=2`)** | Full 3-stage antibody hallucination (`L=242`) → tied `AbMPNN` → blind AF2 refold + `vprot-relax` | **`28.8 min`** (`K=1`, 70 steps) / **`37.8 min`** (`K=2` PCGrad, 43 steps) | `2.2–2.4 GiB` | Complete end-to-end zero-PyRosetta execution on a laptop; multi-seed production campaigns remain best suited for CUDA GPUs. |
