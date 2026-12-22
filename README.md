# vProt

**A high-throughput, memory-efficient GPU inference and design engine for protein foundation models** — part of the **[vBio Project](https://github.com/vbio-project)** *(formerly `cuDesign`; inspired by [vLLM](https://github.com/vllm-project/vllm), [ColabDesign](https://github.com/sokrypton/ColabDesign), [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda), and [bindcraft2-cuda](https://github.com/sanjyotshenoy/bindcraft2-cuda))*.

> [!CAUTION]
> **Important Disclaimers — Please Read Before Using `vProt`**
>
> 1. **License Scope, Weights & Upstream Ownership:** `vProt`'s Apache License 2.0 covers **only** original code written for `vProt`. `vProt` does **not** bundle, mirror, or re-license any model weights—checkpoints are downloaded directly from upstream hosts and remain governed solely by their authors' terms (reimplementing inference kernels does not alter upstream weight or third-party code licenses). See [Model Weights & Third-Party Licenses](#model-weights--third-party-licenses), [LICENSE](LICENSE), [NOTICE](NOTICE), and [LICENSES/](LICENSES/).
> 2. **Upstream Model Behavior & Accuracy:** These optimized native implementations have no bearing on how the original upstream models work or on their scientific accuracy. `vProt` aims to maintain numerical parity with each upstream oracle as closely as possible, and we continue working to preserve and verify that parity.
> 3. **Vibecoded — Issues & PRs Welcome:** This project is **vibecoded**, so things can break. If something isn't working as expected, please [open an issue](https://github.com/vbio-project/vprot/issues), and you are welcome to open pull requests (see [CONTRIBUTING.md](CONTRIBUTING.md)).

`vProt` replaces fragile Python/PyTorch/JAX/DGL/PyRosetta stacks with resident-weight native C++/CUDA and Apple Silicon Metal engines, whole-step CUDA Graphs, shared Tensor Core / MPS micro-kernels, and zero-copy memory arenas — delivering multi-× speedups and major VRAM reductions with **strict numerical parity** against upstream PyTorch/JAX oracles across NVIDIA Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), DGX Spark (`sm_121`), and **Apple Silicon Metal (`arm64`, M1–M4)**.

> **Note:** `vprot` (`import vprot`) is the primary CLI and Python package (the legacy `cudesign` CLI alias remains supported for backward compatibility). **`vProt v0.2.0`** ships resident multi-model GPU serving (`vprot serve`), CUDA VMM virtualized arenas (`csrc/cuda/common/vmm_arena.cuh`), LRU CUDA Graph pools, continuous length-bucketed batching, the `VProtClient` Python SDK, and a full native Apple Silicon Metal backend (`csrc/metal/`) — see [docs/SERVING_ARCHITECTURE.md](docs/SERVING_ARCHITECTURE.md), [docs/METAL_BACKEND.md](docs/METAL_BACKEND.md), [ROADMAP.md](ROADMAP.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## Supported Engines (`v0.2.0`)

Every engine below is **GPU-verified, audited, Hub-integrated (`vprot run`), and servable via persistent VRAM daemons (`vprot serve`)** across both **NVIDIA CUDA** and **Apple Silicon Metal**, with default `--fast` and opt-in `--exact` (strict IEEE FP32 lossless) modes:

| Engine ID | Upstream Reference | Scope | Status & Verified Highlights |
|---|---|---|---|
| **`vprot-rfantibody`** (`vprot.design.rfantibody`) | [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody) | Zero-DGL resident 3-track SE(3) `RFdiffusion_Ab` + native `vprot-mpnn` + `vprot-rf2` + `.qv` Quiver streaming (`vprot-rfab`, 0 intermediate PDBs) | **Ready** — Lossless FP32 (`0.00018 Å`), `2.87×` `--fast` (`14.3 s` VHH / `25.9 s` Fab), `2.58×` lower VRAM |
| **`vprot-mpnn` / `vprot-abmpnn` / `vprot-boltzif`** (`vprot.design.mpnn`) | ProteinMPNN / SolubleMPNN / AbMPNN / BoltzIF | Standalone fused C++/CUDA & Metal single- and multi-state (`tied_sample`) inverse folding (`vprot-mpnn`, `vprot-boltzif`) | **Ready** — Bit-exact FP32 (`0.0` greedy), `8.3×–283×` throughput (`9,444 seq/s` CUDA / `1,523 seq/s` Metal BoltzIF) |
| **`vprot-boltzgen`** (`vprot.design.boltzgen`) | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | Recycled 64-block Pairformer + 24-layer batched all-atom EDM denoiser (`vprot-boltzgen`) + `vprot-boltzif` + resident `vprot-boltz2` refolding | **Ready** — Lossless FP32 (`0.00029 Å`), `4.93×` trunk, `6.75×` EDM (`1,831 designs/min` at `B=16`) |
| **`vprot-bindcraft2`** (`vprot.design.bindcraft2`) | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | Differentiable AF2-Multimer/PTM hallucination (`vprot.design.bindcraft2._core` nanobind + XLA FFI + CUDA Graphs / Metal) + resident `vprot-af2` refolding | **Ready** — 54-test CUDA GPU gate + strict Metal FP32 grad `cos = 1.000000` |
| **`vprot-germinal`** & **`vprot-germinal-multi`** (`vprot.design.germinal`) | [SantiagoMille/germinal](https://github.com/SantiagoMille/germinal) & [twidatalla/germinal-multi](https://github.com/twidatalla/germinal-multi) | 100% PyRosetta-free single- & multi-target antibody hallucination (`_core` + AbLM + PCGrad/MGDA) → multi-state `vprot-abmpnn` → blind `vprot-af2`/`vprot-boltz2` co-folding + `vprot-relax` + biophysical filtering | **Ready** — **`3.41×–4.67×`** vs upstream JAX (`VHH`/`scFv`), **`13.2×`** per-traj `vprot-abmpnn`, `~230 ms` GPU relax |
| **`vprot-relax`** (`vprot.design.relax`) | `colabfold-cuda` / `colabfold-metal` | Standalone zero-dependency native CUDA & Metal Amber99SB GPU relaxer (`vprot-relax`) + pure-NumPy/SciPy interface biophysical scorer (SASA, SC, H-bonds, SAP, `pDockQ2`, `ipSAE`, `amber_dE`) | **Ready** — `93 ms` warm CUDA / `256 ms` warm Metal on PD-L1 (`0` violations), zero PyRosetta/OpenMM deps |

## Benchmarks at a Glance

![vProt Native CUDA Speedups Across Protein Foundation Model Families](docs/assets/vprot_speedups.png)

![Batched Inverse Folding Throughput: ProteinMPNN and BoltzIF](docs/assets/vprot_inverse_folding.png)

> All charts are generated reproducibly from verified benchmark reports via `python benchmarks/plot_readme_charts.py`. See [docs/RFANTIBODY_BENCHMARK.md](docs/RFANTIBODY_BENCHMARK.md), [docs/BOLTZGEN_BENCHMARK.md](docs/BOLTZGEN_BENCHMARK.md), [docs/GERMINAL_BENCHMARK.md](docs/GERMINAL_BENCHMARK.md), [docs/SERVING_ARCHITECTURE.md](docs/SERVING_ARCHITECTURE.md), and [docs/METAL_BACKEND.md](docs/METAL_BACKEND.md) for full tables and strict IEEE FP32 parity gates.

## Architecture Principles

1. **Zero-overhead resident GPU execution:** Load model weights once in flat 16B-aligned GPU slabs; run entire multi-design campaigns (diffusion → sequence design → refolding/filtering) without reloading checkpoints or spawning cold Python processes.
2. **Whole-step CUDA Graphs & custom Tensor Core fusions:** Eliminate thousands of PyTorch eager kernel launches per denoising/recycling step while preserving FP32 geometry and attention accuracy.
3. **Strict oracle parity gates:** Every engine ships with deterministic PyTorch/JAX oracle fixtures (`tests/`) verifying Cα/all-atom RMSD, CDR loop geometry, sequence log-probabilities, and confidence metrics (`pLDDT`, `i_pAE`, `i_pTM`) before claiming speedups.
4. **Zero-dependency native portability:** Pure C++/CUDA & Objective-C++/Metal core (`csrc/`) with optional `nanobind` Python orchestration (`vprot/`), supporting CUDA 12.x and 13.x on x86_64/aarch64 NVIDIA GPUs as well as native Apple Silicon Metal on macOS (`arm64`, Xcode Command Line Tools only).

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full phased implementation plan, [docs/METAL_BACKEND.md](docs/METAL_BACKEND.md) for the native Apple Silicon Metal architecture, parity & M4 Pro benchmarks, [docs/RFANTIBODY_BENCHMARK.md](docs/RFANTIBODY_BENCHMARK.md) for Phase 1 (`RFantibody` + `ProteinMPNN`), [docs/BOLTZGEN_BENCHMARK.md](docs/BOLTZGEN_BENCHMARK.md) + [docs/BOLTZGEN_ARCHITECTURE.md](docs/BOLTZGEN_ARCHITECTURE.md) for Phase 2 (`BoltzGen-1`, `BoltzIF`, `SolubleMPNN`, `Boltz-2`), and [docs/GERMINAL_BENCHMARK.md](docs/GERMINAL_BENCHMARK.md) for PyRosetta-free `Germinal`, `Germinal-multi`, multi-state `AbMPNN`, and `vprot-relax`.

## Installation (Prebuilt Native Binaries — No Local `nvcc` Required)

Prebuilt `manylinux_2_28` binaries (static `libcudart`, SHA-256 verified) are published automatically on GitHub Releases (`native-<hash>`) for `x86_64` & `aarch64` (DGX Spark `sm_121`) across CUDA 12 & 13:

```bash
# 1. Clone with submodules and install Python package (Python 3.12+)
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[cuda12]"    # or ".[cuda13]" on CUDA 13 / DGX Spark

# 2. Fetch SHA-256-verified prebuilt native binaries for ALL engines (or compile locally if unavailable)
vprot fetch --all             # or: bash scripts/build_ext.sh --all

# 3. Download & pack model weights for any engine (or --engine all)
vprot weights status
vprot weights setup --engine vprot-germinal   # or vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, all

# 4. Verify GPU, native binaries, and registered engines
vprot info
vprot engines
```

## Unified Hub (`vprot run` & Python API)

Run any native engine (`vprot-rfantibody`, `vprot-boltzgen`, `vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi`) from a single CLI or Python API with automatic weight discovery, `--fast` default / `--exact` opt-in precision, `--dry-run`, JSON/YAML job configs, and normalized `vprot_run.json` output summaries:

```bash
# Inspect registered engines and binary/weight readiness
vprot engines

# vProt-RFantibody (auto-discovers weights under weights/rfantibody/)
vprot run --engine vprot-rfantibody \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "H1:7,H2:6,H3:5-13" --hotspots "T305,T456" \
  --num-designs 4 --seqs-per-design 2 --out-dir out_rfab

# vProt-BoltzGen -> vProt-BoltzIF -> optional vProt-Boltz2 refolding
vprot run --engine vprot-boltzgen --fixture fixtures/boltzgen_3ivq \
  --num-designs 4 --batch-size 4 --seqs-per-design 4 --out-dir out_bg

# vProt-BindCraft2 differentiable AF2 hallucination
vprot run --engine vprot-bindcraft2 --settings third_party/BindCraft2/examples/pdl1_denovo.json --out-dir out_bc2

# vProt-Germinal (single-target VHH/scFv) & vProt-Germinal-Multi (simultaneous K-target co-optimization, 100% PyRosetta-free)
vprot run --engine vprot-germinal --target third_party/germinal/pdbs/pdl1.pdb \
  --framework third_party/germinal/pdbs/nb.pdb --hotspots A56 --preset vhh --out-dir out_germ

vprot run --engine vprot-germinal-multi \
  --targets third_party/germinal-multi/pdbs/egfr_diii.pdb third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb \
  --framework third_party/germinal-multi/pdbs/scfv.pdb --hotspots A43,A98,A133 --preset scfv --out-dir out_gmulti

# Standalone native CUDA Amber99SB GPU relaxation + PyRosetta-free interface scoring
vprot relax --pdb complex.pdb --out complex_relaxed.pdb --score --amber-de

# Or from Python:
#   import vprot
#   res = vprot.run("vprot-germinal-multi", out_dir="out_gmulti", targets=[...], framework=..., hotspots="A43,A98,A133")
```

## Resident Multi-Model Serving (`vprot serve` & `VProtClient` — `v0.2.0`)

Keep `vprot-mpnn`, `vprot-abmpnn`, `vprot-boltzif`, `vprot-relax`, `vprot-rfantibody`, `vprot-boltzgen`, `vprot-rf2`, `vprot-boltz2`, and `vprot-af2` resident in GPU VRAM behind a zero-dependency async HTTP/1.1 + SSE API backed by 2 MiB **CUDA VMM** virtualized arenas (`1,364 MiB` reclaimable physical scratch via `POST /v1/models/trim`), **LRU CUDA Graph Pools** (`15/15` cross-length RFdiff + `2/2` RF2 cache hits), and **continuous length-bucketed batching**:

```bash
# Start resident serving daemon with vprot-mpnn & vprot-relax preloaded
vprot serve --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.85 \
  --preload vprot-mpnn,vprot-relax \
  --batch-wait-ms 15 --max-batch-size 16
```

```python
from vprot import VProtClient

with VProtClient("http://127.0.0.1:8000") as client:
    # 13.5–31.5 ms warm HTTP inverse folding (avoids ~300 ms/call process & weight-load startup)
    mpnn = client.inverse_fold(pdb_path="vhh.pdb", model="vprot-mpnn", num_seqs=8, temp=0.1)
    ab   = client.inverse_fold(pdbs=["wt.pdb", "mut.pdb"], model="vprot-abmpnn", binder_chain="B", design_positions="26-36")

    # 102 ms warm HTTP (93 ms GPU) Amber99SB relaxation + PyRosetta-free biophysics
    rel  = client.relax(pdb_path="complex.pdb", score=True)

    # Streaming vprot-rfantibody / vprot-boltzgen design over Server-Sent Events (SSE)
    for ev in client.design_stream(engine="vprot-rfantibody", target="rsv.pdb", framework="vhh.pdb", design_loops="H1:7,H2:6,H3:10-14"):
        print(ev["event"], ev["data"])
```

See [docs/SERVING_ARCHITECTURE.md](docs/SERVING_ARCHITECTURE.md) for the full API reference, VMM/GraphPool design, security flags (`--api-key`, `--allow-read-root`), and verified RTX PRO 6000 Blackwell & Apple M4 Pro benchmarks.

![Resident Multi-Model Serving: Warm Steady-State HTTP Latency & 4-Arch Soak](docs/assets/vprot_serving_latency.png)

## Quick Start — Zero-DGL `RFantibody` & `ProteinMPNN`

```bash
# 1. Build all native binaries (NVIDIA CUDA shown; on macOS arm64 omit -DCMAKE_CUDA_ARCHITECTURES)
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;89;90;120;121"
cmake --build build -j

# 2. Pack upstream .pt checkpoints into 256B-aligned .cudw slabs (one-time)
python vprot/design/mpnn/pack_weights.py --ckpt weights/rfantibody/ProteinMPNN_v48_noise_0.2.pt --out weights/rfantibody/proteinmpnn_v48_020.cudw
python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RF2_ab.pt --out weights/rfantibody/rf2_ab.cudw
python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RFdiffusion_Ab.pt --out weights/rfantibody/rfdiffusion_ab.cudw

# 3. Run the 100% standalone zero-Python 3-stage RFantibody pipeline directly from PDBs!
#    (Native C++ AbPose -> RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab -> .qv, 0 intermediate PDBs)
#    Default is --fast (Tensor Core / MPS micro-kernels); pass --exact for strict lossless IEEE FP32!
./build/vprot-rfab run-all \
  --rfdiff-weights weights/rfantibody/rfdiffusion_ab.cudw \
  --mpnn-weights weights/rfantibody/proteinmpnn_v48_020.cudw \
  --rf2-weights weights/rfantibody/rf2_ab.cudw \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:5-13" \
  --hotspots "T305,T456" \
  --num-designs 2 --seqs-per-design 2 --T 50 --recycles 10 \
  --out-quiver designs.qv

# 4. Or inspect GPUs & built binaries via the Python CLI
vprot info
vprot mpnn --help
vprot rfantibody run --help
vprot boltzgen design --help
vprot boltzgen ifold --help
vprot boltzgen refold --help
```

## Quick Start — Native `BoltzGen-1`, `BoltzIF` & `Boltz-2` Bridge

```bash
# 1. Pack upstream BoltzGen / BoltzIF / SolubleMPNN checkpoints into 256B-aligned .cudw slabs
python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_ifold.ckpt --out weights/boltzgen/boltzgen1_ifold.cudw
python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_diverse.ckpt --out weights/boltzgen/boltzgen1_diverse.cudw
python vprot/design/mpnn/pack_weights.py --ckpt weights/boltzgen/solublempnn_v_48_020.pt --out weights/boltzgen/solublempnn_v48_020.cudw

# 2. Build cf-af3 for resident Boltz-2 refolding (CUDA example; on macOS use third_party/colabfold-metal/build.sh)
bash third_party/colabfold-cuda/build.sh af3 --archs="80 89"

# 3. Run strict IEEE FP32 oracle verification, batched EDM benchmarks, or resident BoltzGen -> BoltzIF -> Boltz-2 pipeline!
python tests/boltzif_oracle.py --bench
python tests/boltzgen_oracle.py --recycles 3 --sigma 16.0 --bench
./build/vprot-boltzgen bench --weights weights/boltzgen/boltzgen1_diverse.cudw --fixture fixtures/boltzgen_3ivq --M 1600 --N 176 --recycles 3 --steps 50 --batch-size 16
vprot boltzgen run-all --weights weights/boltzgen/boltzgen1_diverse.cudw --if-weights weights/boltzgen/boltzgen1_ifold.cudw --fixture fixtures/boltzgen_3ivq --out-dir out_bg --M 1600 --N 176 --num-designs 4 --batch-size 4 --seqs-per-design 4
```

## Quick Start — Native `BindCraft2` Hallucination

```bash
# 1. Install BindCraft2 + vProt CUDA 12 (or cuda13 on DGX Spark; omit cuda12 on macOS Metal) in a Python 3.12 venv
pip install -e third_party/BindCraft2 -e ".[cuda12,dev]"

# 2. Fetch prebuilt verified native binaries (or pass --from-source to compile locally)
bash scripts/build_ext.sh --from-source --with-cf-af2

# 3. Verify GPU, _core extension, cuEquivariance, cf-af2, and AF2 checkpoints
vprot info
vprot bindcraft2 selfcheck   # or: bc2-cuda selfcheck

# 4. Run any BindCraft2 campaign accelerated on native GPU
vprot bindcraft2 run --settings third_party/BindCraft2/examples/pdl1_denovo.json
```

## Quick Start — PyRosetta-Free `Germinal`, `Germinal-multi` & `vprot-relax`

```bash
# 1. Pack upstream AbMPNN checkpoint (one-time)
python vprot/design/mpnn/pack_weights.py \
  --ckpt third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl \
  --out weights/germinal/abmpnn.cudw

# 2. Single-target vProt-Germinal (VHH -> PD-L1)
vprot run --engine vprot-germinal \
  --target third_party/germinal/pdbs/pdl1.pdb \
  --framework third_party/germinal/pdbs/nb.pdb \
  --hotspots A56 --preset vhh --num-designs 2 --out-dir out_germinal

# 3. Multi-target vProt-Germinal-Multi (scFv -> EGFR WT + Mutant, PCGrad + multi-state vprot-abmpnn)
vprot run --engine vprot-germinal-multi \
  --targets third_party/germinal-multi/pdbs/egfr_diii.pdb third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb \
  --framework third_party/germinal-multi/pdbs/scfv.pdb \
  --hotspots A43,A98,A133 --preset scfv --multi-grad-merge pcgrad --num-designs 2 --out-dir out_gmulti

# 4. Standalone native Amber99SB GPU relaxation + PyRosetta-free interface scoring
vprot relax --pdb complex.pdb --out complex_relaxed.pdb --score --amber-de
```

## Apple Silicon (macOS Metal)

All `vProt` engines (`vprot-rfantibody`, `vprot-boltzgen`, `vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi`, `vprot-mpnn`, `vprot-abmpnn`, `vprot-boltzif`, `vprot-relax`, `vprot serve`) ship with a native **Apple Silicon Metal** backend (`csrc/metal/`) using unified zero-copy `MTLResourceStorageModeShared` buffers, runtime-compiled MSL shaders, and `MPSMatrixMultiplication` — requiring **only Xcode Command Line Tools** (no full Xcode, CUDA, or PyRosetta).

```bash
# 1. Prerequisites: macOS 14+ (Apple Silicon M1-M4), Xcode Command Line Tools, CMake >= 3.24, Python 3.12
git clone --recursive https://github.com/vbio-project/vprot.git
cd vprot
pip install -e ".[dev]" "jax>=0.11,<0.12"

# 2. Build all native Metal binaries + BindCraft2/Germinal _core + colabfold-metal (cf-af2 / cf-af3)
bash scripts/build_ext.sh --all

# 3. Download & pack weights (reuses the exact same .cudw format as CUDA)
vprot weights setup --engine all

# 4. Verify Metal GPU, all 10/10 native binaries, and all 5/5 registered engines
vprot info
vprot engines
```

**Verified Apple M4 Pro (48 GB unified memory, warm) highlights:**

![Cross-Backend Profile: Apple Silicon Metal vs NVIDIA CUDA](docs/assets/vprot_metal_vs_cuda.png)

| Engine / Binary | Verified Parity vs CPU Oracle | Warm M4 Pro Metal Performance |
|---|---|---|
| **`vprot-mpnn`** (`ProteinMPNN` / `SolubleMPNN` / `AbMPNN`) | `--exact` `max diff 1.55e-5` (`100%` greedy VHH `1456/1456`, Fab `1912/1912`, AbMPNN `12/12`) | `43.5 ms` (`hPDL1` `B=1`, `1.42×` vs `--exact`), `425.7 seq/s` (`B=128`); `80.7 ms` VHH `--serve` |
| **`vprot-boltzif`** (`BoltzIF`) | `max diff 1.72e-5` (`1brs` `197/197`), `1.91e-5` (`4g37` `576/576`), `B=8` `0.000e+00` | `35.5 ms` (`1brs` `B=1`, `36.3 ms` `--serve`), up to `1,455–1,523 seq/s` (`B=128`) |
| **`vprot-relax`** (Amber99SB Metal) | `0` violations, `+1462.2 → −2784.5 kcal/mol`, `0.40 Å` RMSD (`hPDL1`) | `255.5 ms/struct` median warm `--serve` (`3.91 struct/s`), `100%` PyRosetta-free |
| **`vprot-boltzgen`** (`BoltzGen-1` + `BoltzIF` + `cf-af3` Boltz-2) | Strict FP32 lossless parity across all 12 stages | `73.5 s` (`3ivq`, `4 designs × 200 EDM steps` + `16 BoltzIF`, `~18.4 s/design`); `cf-af3` `9.12 s` (`68 aa`) |
| **`vprot-rfab`** (`RFdiff_Ab` + `MPNN` + `RF2_Ab`) | Strict FP32 SE(3), RF2_Ab, and RFdiffusion_Ab parity | `17.0 min` VHH (`L=368`) / `27.5 min` Fab (`L=467`) for `2 designs × 2 seqs` (`T=50, rec=10`) |
| **`BindCraft2` / `Germinal` (`_core` Metal AF2)** | Strict FP32 `CA RMSD 0.000018 Å`, `|ΔL| = 0.0`, grad `cos = 1.000000`; FP16 fwd `mean|ΔpLDDT| 1.08e-4` (`0.045 Å`) | `5.28–5.69 s` warm FP16 fwd (`L=180, nr=0`), `23.2 s` (`nr=3`); `25.0 s` strict FP32 `nr=1` design step; `cf-af2` `~100 ms/pass` (`68 aa`) |

> **Precision note on Metal:** `--exact` enforces strict IEEE FP32 oracle parity everywhere; default `--fast` uses Metal FP16 `MPSMatrixMultiplication` where verified. Differentiable AF2 hallucination (`bc2_af2_design_fwd`/`bwd`) runs in strict FP32 on Metal because Apple Silicon MPS does not expose native BF16 GEMM (preserving `grad cos = 1.000000` across 48 Evoformer blocks). See [docs/METAL_BACKEND.md](docs/METAL_BACKEND.md) for full architecture details, strict parity tables, and long-horizon M4 Pro benchmarks.

## Repository Layout

```text
vprot/
├── csrc/
│   ├── common/       # Shared backend-agnostic C++ headers (cudw_reader.hpp, serve_ipc.hpp)
│   ├── cuda/         # Native CUDA backends (common/, mpnn/, boltzgen/, rfantibody/, relax/, bindcraft2/)
│   └── metal/        # Native Apple Silicon Metal backends (common/, mpnn/, boltzgen/, rfantibody/, relax/, bindcraft2/)
├── vprot/            # Unified Hub CLI, design/{rfantibody,boltzgen,bindcraft2,germinal,mpnn,relax}, serve/
├── third_party/      # Upstream submodules (RFantibody, boltzgen, BindCraft2, colabfold-cuda, colabfold-metal, germinal, germinal-multi)
├── scripts/          # Build, DGX Spark setup, and verified prebuilt helpers
├── tests/            # Smoke, serving, deterministic oracle parity, and BindCraft2 test suites
├── benchmarks/       # Paired upstream-vs-vProt throughput, latency & VRAM harnesses
├── LICENSES/         # Upstream / file-specific licenses (AriaxBio-SAL-1.0 for async_stage.py)
└── docs/             # Architecture blueprint & technical reports
```

## Model Weights & Third-Party Licenses

`vProt` original code (`csrc/`, `vprot/` except where noted below, `scripts/`, `benchmarks/`, `tests/`) is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).

**Model weights are never bundled, mirrored, or re-licensed by `vProt`.** Reimplementing inference kernels under Apache 2.0 does not alter or supersede any upstream weight license or third-party code restriction. `vprot weights setup` downloads checkpoints directly from each upstream project's official host, displays the upstream license before downloading, and packs them locally on your machine into `.cudw` format. Check each upstream license before commercial or hosted deployment:

### Model Weights

| Model / Weights | Used By | Official Upstream Source | Weight License | Notes |
|---|---|---|---|---|
| **RFdiffusion_Ab** & **RF2_Ab** | `vprot-rfantibody`, `vprot-rf2` | [IPD / UW (`RFantibody`)](https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE) | **MIT** | Upstream MIT license explicitly covers both code and weights |
| **ProteinMPNN** (`v_48_020`) & **SolubleMPNN** | `vprot-rfantibody`, `vprot-mpnn`, `vprot-solublempnn`, `vprot-boltzgen` | [ProteinMPNN](https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE) / IPD | **MIT** | Permissive |
| **BoltzGen-1** (`diverse` / `adherence`), **BoltzIF**, `mols/` | `vprot-boltzgen`, `vprot-boltzif`, `vprot-mpnn` | [HuggingFace `boltzgen/boltzgen-1`](https://github.com/HannesStark/boltzgen/blob/main/LICENSE) | **MIT** | Permissive |
| **Boltz-2** *(optional refolding via `cf-af3 --model=boltz2`)* | `vprot-boltz2`, `vprot-boltzgen`, `vprot-germinal` | [Boltz (`jwohlwend/boltz`)](https://github.com/jwohlwend/boltz/blob/main/LICENSE) | **MIT** | Permissive |
| **AlphaFold 2** (`params_model_*.npz`) | `vprot-af2`, `vprot-bindcraft2`, `vprot-germinal`, `vprot-germinal-multi` | [Google DeepMind AlphaFold 2](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE) | **CC BY 4.0** | Attribution required |
| **AbMPNN** (`abmpnn.pkl`) | `vprot-abmpnn`, `vprot-germinal`, `vprot-germinal-multi`, `vprot-mpnn` | [OPIG / Zenodo `10.5281/zenodo.8164693`](https://doi.org/10.5281/zenodo.8164693) | **CC BY 4.0** | Attribution required |
| **AlphaFold 3** *(optional; only if explicitly run via `cf-af3 --model=af3`)* | `cf-af3` (`colabfold-cuda`/`metal`) | [Google DeepMind AF3](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) | **Non-Commercial Academic Only** | Not bundled; gated behind `--accept-model-terms=alphafold3` |
| **IgLM** *(optional; only if `--ablm-model iglm`)* | `vprot-germinal` | Johns Hopkins University | **Non-Commercial Academic Only** | Not bundled; `vProt` defaults to pure-NumPy `germline` (no IgLM / no PyRosetta) |

### Third-Party Code & Hosting Restrictions

- **BindCraft2** (`third_party/BindCraft2`): Governed by the **BindCraft2 Source-Available License (Hosting-Restricted)** ([`third_party/BindCraft2/LICENSE`](third_party/BindCraft2/LICENSE)). Free for internal academic and commercial use; offering BindCraft2 (e.g., via `vprot serve`) as a hosted/SaaS service to third parties requires a commercial hosting license from the University of Zurich / Pacesa Lab.
- **TurboCraft2** (`vprot/design/bindcraft2/async_stage.py`): Adapted from TurboCraft2 and governed by the **AriaxBio Source-Available License 1.0** ([`LICENSES/AriaxBio-SAL-1.0.txt`](LICENSES/AriaxBio-SAL-1.0.txt)).
- **Other submodules** (`RFantibody`, `boltzgen`, `colabfold-cuda`, `colabfold-metal`, `germinal`, `germinal-multi`) and optional runtime-loaded libraries (`cuequivariance-ops`) remain under their own respective licenses — see [NOTICE](NOTICE) for full attribution.

## Acknowledgements

Development, verification, and GPU benchmarking of `vProt` were supported in part by the **University of Pittsburgh Center for Research Computing and Data** (`RRID:SCR_022735`) through the computing resources provided—specifically the HTC cluster, which is supported by NIH award number `S10OD028483`.
