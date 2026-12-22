# Native CUDA `Germinal`, `Germinal-multi`, Multi-State `AbMPNN`, and `cudesign-relax` Verification & Benchmarks

This report documents the architecture, strict numerical oracle parity, and GPU performance of **`cudesign.germinal`**, **`cudesign.germinal-multi`**, native CUDA multi-state **`cudesign-mpnn` (`AbMPNN`)**, and the zero-dependency native CUDA Amber99SB relaxer **`cudesign-relax`** (built from `third_party/colabfold-cuda/omm/relax`).

All three pipeline stages run **100% PyRosetta-free** and plug directly into the Unified `vProt` Hub (`vprot run --engine vprot-germinal` / `vprot-germinal-multi` and `vprot.run(...)`).

---

## Architecture Reuse Across `cuDesign`

| Stage | Upstream Dependency (`Germinal` / `Germinal-multi`) | Native CUDA `cuDesign` Engine |
|---|---|---|
| **Stage 1: Antibody Hallucination** | ColabDesign / JAX AF2-Multimer + IgLM/AbLang + PCGrad/MGDA | `cudesign/germinal/hallucination.py` + `losses.py` + `ablm.py` on native CUDA `bc2_cuda._core` (XLA FFI + BF16 Tensor Core / FP32 `--exact` + whole-step CUDA Graphs) |
| **Stage 2: CDR Inverse Folding** | PyTorch `AbMPNN` (`K=1`) / Kuhlman-Lab `tied_sample` (`K>=2`) | Native C++/CUDA `cudesign-mpnn multistate` with packed `weights/germinal/abmpnn.cudw` (`6.64 MB`, 256B-aligned CUDW) |
| **Stage 3A: Blind Co-Folding** | AF2 / AF3 / Chai-1 / Protenix | Resident native CUDA `af2` (`bc2_cuda._core` blind template-free binder) or resident `cf-af3 --model=boltz2` (`Boltz2RefoldServer`) |
| **Stage 3B: Force-Field Relaxation** | PyRosetta `FastRelax` / OpenMM + PDBFixer | Zero-dependency native CUDA `cudesign-relax` (`amber99sb` GPU L-BFGS + harmonic restraints, `~200–250 ms`) |
| **Stage 3C: Biophysical Filtering** | PyRosetta `InterfaceAnalyzerMover` + `ShapeComplementarityFilter` + `SAP` | Pure-NumPy/SciPy `cudesign/relax/biophysics.py` (Shrake-Rupley SASA, Lawrence-Colman SC + CDR loop SC, H-bonds, salt bridges, buried unsat, SAP, clashes, hotspot/CDR contacts, Kabsch RMSD, exact Zhu et al. `pDockQ2`, Dunbrack `ipSAE`, optional GPU `amber_dE`) |

---

## Strict Oracle Parity Gates

### 1. Multi-State `AbMPNN` (`cudesign-mpnn multistate-verify` vs Kuhlman-Lab PyTorch `ProteinMPNN.tied_sample`)

Verified in strict IEEE FP32 (`CUBLAS_PEDANTIC_MATH` vs upstream PyTorch `allow_tf32=False`) across `S = 2` antibody-antigen complexes (`G = 12` tied CDR positions, `weights/germinal/abmpnn.cudw` packed from upstream `abmpnn.pkl`):

| State Weights | Temperature | Exact Tokens | Max Prob Abs Diff | Combined NLL | Hardware |
|---|---|---:|---:|---:|---|
| `[1.0, 1.0]` | `1e-6` (greedy) | **`12 / 12`** | **`0.000e+00`** | `1.5963` | `NVIDIA L40S` & `RTX PRO 6000 Blackwell` |
| `[1.0, 0.5]` | `1e-6` (greedy) | **`12 / 12`** | **`0.000e+00`** | `1.5200` | `NVIDIA L40S` & `RTX PRO 6000 Blackwell` |
| `[1.0, 1.0]` | `0.2` (step-0 dist) | — | **`3.159e-05`** (`L40S`) / **`3.070e-05`** (`RTX PRO 6000`) | `1.5963` | `NVIDIA L40S` & `RTX PRO 6000 Blackwell` |

### 2. Germinal AF2-Multimer Differentiable Trunk (`--fast` BF16 vs `--exact` FP32)

Measured on PD-L1 + VHH nanobody (`L = 256`, `recycles = 1`, `model_1_multimer_v3`, full 10-term Germinal loss including framework contact offset, beta-strand CDR penalty, helix penalty, `i_ptm`, `i_plddt`, `i_pae`, `rg`) on **`NVIDIA RTX PRO 6000 Blackwell`**:

| Precision Mode | Loss | `|ΔLoss|` | Gradient Cosine | Steady-State `val_and_grad` Step | Speedup |
|---|---:|---:|---:|---:|---:|
| `--exact` (FP32) | `3.9145` | — | — | `1,589.6 ms` | `1.00×` |
| **`--fast` (BF16, default)** | `3.9142` | **`0.0003`** | **`0.985253`** | **`416.7 ms`** | **`3.81×`** |

### 3. Native CUDA Amber99SB GPU Relaxer (`cudesign-relax`)

Measured on full-atom `pdl1.pdb` (`NVIDIA RTX PRO 6000 Blackwell`):

- **Wall time (including CUDA init & hydrogen placement):** **`233.0 ms`**
- **Amber99SB potential energy:** `4,046.8 -> -6,411.7 kcal/mol`
- **Heavy-atom RMSD:** `0.405 Å` (`1` restraint pass, **`0` stereochemical violations**)

---

## Paired Apples-to-Apples Speedups vs Upstream `Germinal` (`NVIDIA RTX PRO 6000 Blackwell`)

Measured via [benchmarks/bench_germinal.py](../benchmarks/bench_germinal.py) in isolated subprocesses on the exact same GPU, same AF2-Multimer weights (`model_1_multimer_v3`), same target/framework complexes, and same Germinal loss formulation (median of 5 steady-state steps after warmup):

### Stage 1 — AF2-Multimer Differentiable Hallucination (`val_and_grad`)

| Workload | Upstream `Germinal` (ColabDesign JAX) | `cuDesign` `--fast` (Native CUDA BF16) | **Speedup vs Upstream** | Projected 105-Step Trajectory (`60+35+10`) |
|---|---:|---:|---:|---|
| **`VHH -> PD-L1` (`L=246`, `rec=3`, default)** | `1,776.0 ms/step` | **`520.6 ms/step`** | **`3.41×`** | **`186.5 s` → `54.7 s`** (`-2.2 min/traj`) |
| **`VHH -> PD-L1` (`L=246`, `rec=1`)** | `1,101.2 ms/step` | **`358.2 ms/step`** | **`3.07×`** | **`115.6 s` → `37.6 s`** |
| **`scFv -> EGFR` (`L=431`, `rec=3`, default)** | `9,319.2 ms/step` | **`1,995.1 ms/step`** | **`4.67×`** | **`978.5 s` (16.3 min) → `209.5 s` (3.5 min)** |

*(At `L=246, rec=3`, `cuDesign --exact` FP32 measures `2,094.7 ms/step`, giving **`4.02×`** `--fast` vs `--exact`.)*

### Stage 2 — `AbMPNN` CDR Redesign (`PD-L1 + VHH`, 37 CDR positions)

Upstream `third_party/germinal` spawns a fresh `abmpnn_worker` per trajectory (`mk_mpnn_model` cold init + JIT + sample):

| Batch Size (`num_seqs`) | Upstream JAX `AbMPNN` (cold per-traj) | `cuDesign` `cudesign-mpnn` (e2e w/ weight load) | **Speedup vs Upstream** |
|---:|---:|---:|---:|
| **`B = 16`** *(Germinal default)* | `3,846.7 ms` | **`292.4 ms`** | **`13.16×`** |
| **`B = 64`** | `3,174.4 ms` | **`316.5 ms`** | **`10.03×`** |

*(For a warm already-JIT-compiled JAX session, `m.sample` runs in `29.4–38.5 ms`, while `cudesign-mpnn`'s `~290 ms` subprocess wall time is dominated by CUDA context init + weight load.)*

---

## End-to-End 3-Stage GPU Verification (`NVIDIA RTX PRO 6000 Blackwell`)

Verified via `tests/germinal_gpu_verify.py` (default `--fast` mode, zero PyRosetta, full `cudesign_run.json` & `germinal_results.json` output):

| Benchmark | Targets × Binder | Hallucination (`logits / softmax / search`) | Stage 2 `cudesign-mpnn multistate` | Stage 3 `cudesign-relax` | End-to-End Total | Clashes |
|---|---|---|---:|---:|---:|---:|
| **`Germinal` (`vhh` preset)** | `PD-L1` × `VHH` (`L=256`) | `20 / 10 / 3` steps (`rec=1`) | `171.2 ms` (`S=1, G=32, B=8`) | `254.0 ms` (+ GPU `amber_dE`) | **`94.00 s`** (3 candidates) | **`0`** |
| **`Germinal-multi` (`scfv` preset)** | `EGFR WT + Mutant` × `scFv` (`L=437 × 2`) | `15 / 6 / 2` steps (`rec=1`, PCGrad) | `185.2 ms` (`S=2, G=38, B=8`) | enabled across both targets | **`155.53 s`** (3 candidates) | **`0`** |

Combined CPU + GPU pytest suite (`tests/test_smoke.py`, `tests/test_hub.py`, `tests/test_germinal.py`): **`23 passed in 12.20s`**.

---

## Quick Start

```bash
# 1. Build native CUDA relaxer and multi-state MPNN
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;89;90;120;121"
cmake --build build --target vprot-mpnn vprot-relax -j

# 2. Pack upstream AbMPNN weights (one-time)
python vprot/design/mpnn/pack_weights.py \
  --ckpt third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl \
  --out weights/germinal/abmpnn.cudw

# 3. Single-target vProt-Germinal (VHH -> PD-L1, PyRosetta-free)
vprot run --engine vprot-germinal \
  --target third_party/germinal/pdbs/pdl1.pdb \
  --framework third_party/germinal/pdbs/nb.pdb \
  --hotspots A56 --preset vhh --num-designs 2 --out-dir out_germinal

# 4. Multi-target vProt-Germinal-Multi (scFv -> EGFR WT + Mutant, PCGrad + multi-state vprot-abmpnn)
vprot run --engine vprot-germinal-multi \
  --targets third_party/germinal-multi/pdbs/egfr_diii.pdb third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb \
  --framework third_party/germinal-multi/pdbs/scfv.pdb \
  --hotspots A43,A98,A133 --preset scfv --multi-grad-merge pcgrad --num-designs 2 --out-dir out_gmulti

# 5. Standalone native CUDA Amber99SB relaxation + PyRosetta-free interface scoring
vprot relax --pdb complex.pdb --out complex_relaxed.pdb --score --amber-de
```
