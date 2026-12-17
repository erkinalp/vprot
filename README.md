# cuDesign

**Native C++/CUDA engines for biomolecular and antibody binder design** — in the spirit of [ColabDesign](https://github.com/sokrypton/ColabDesign), [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda), and [bindcraft2-cuda](https://github.com/sanjyotshenoy/bindcraft2-cuda).

`cuDesign` replaces Python/PyTorch/JAX kernel launch bottlenecks with resident-weight C++/CUDA engines, CUDA Graphs, zero-copy memory arenas, and fused Tensor Core kernels — targeting multi-× speedups and dramatic VRAM reductions with **strict numerical parity** against upstream PyTorch/JAX oracles across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), and DGX Spark (`sm_121`).

## Target Engines & Roadmap

| Engine | Upstream Reference | Target Scope | Status |
|---|---|---|---|
| **`cudesign.rfantibody`** | [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody) | Zero-DGL resident-weight 3-track SE(3) `RFdiffusion_Ab` + native CUDA `ProteinMPNN` + `RF2_Ab` validation with zero-disk-thrash `.qv` Quiver streaming | Phase 1 — Verified Lossless |
| **`cudesign.mpnn`** | ProteinMPNN / SolubleMPNN / BoltzIF | Standalone fused C++/CUDA graph-message-passing inverse folding shared across all engines (`cudesign-mpnn` + `cudesign-boltzif`) | Phase 1 & 2A — Verified Lossless (8.3×–283×) |
| **`cudesign.boltzgen`** | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | Recycled 64-block Pairformer trunk + 24-layer all-atom EDM denoiser (`cudesign-boltzgen`) + `BoltzIF` (`cudesign-boltzif`) + resident `cf-af3 --model=boltz2` refolding | Phase 2 — Verified Lossless (`--fast` 5.4× EDM) |
| **`cudesign.bindcraft2`** | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | Differentiable AF2 multimer/ptm hallucination (`bc2_cuda._core` nanobind + XLA FFI + whole-step CUDA Graphs + optional cuEquivariance) + resident `cf-af2` refolding (`v0.3.0`) | Phase 3A — Integrated & Verified |

## Architecture Principles

1. **Zero-overhead resident GPU execution:** Load model weights once in flat 16B-aligned GPU slabs; run entire multi-design campaigns (diffusion → sequence design → refolding/filtering) without reloading checkpoints or spawning cold Python processes.
2. **Whole-step CUDA Graphs & custom Tensor Core fusions:** Eliminate thousands of PyTorch eager kernel launches per denoising/recycling step while preserving FP32 geometry and attention accuracy.
3. **Strict oracle parity gates:** Every engine ships with deterministic PyTorch/JAX oracle fixtures (`tests/`) verifying Cα/all-atom RMSD, CDR loop geometry, sequence log-probabilities, and confidence metrics (`pLDDT`, `i_pAE`, `i_pTM`) before claiming speedups.
4. **Zero-dependency native portability:** Pure C++/CUDA core (`csrc/`) with optional `nanobind` Python orchestration (`cudesign/`), supporting CUDA 12.x and 13.x on x86_64 data-center GPUs and aarch64 DGX Spark (`sm_121`).

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full phased implementation plan, [docs/RFANTIBODY_BENCHMARK.md](docs/RFANTIBODY_BENCHMARK.md) for Phase 1 (`RFantibody` + `ProteinMPNN`) benchmarks, and [docs/BOLTZGEN_BENCHMARK.md](docs/BOLTZGEN_BENCHMARK.md) + [docs/BOLTZGEN_ARCHITECTURE.md](docs/BOLTZGEN_ARCHITECTURE.md) for Phase 2 (`BoltzGen-1`, `BoltzIF`, `SolubleMPNN`, and `Boltz-2` refolding bridge) lossless parity gates and paired L40S benchmarks.

## Quick Start (Phase 1 — Zero-DGL `RFantibody` & `ProteinMPNN`)

```bash
# 1. Build all native CUDA binaries (Ampere / Ada / Hopper / Blackwell / DGX Spark)
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;89;90;120;121"
cmake --build build -j

# 2. Pack upstream .pt checkpoints into 256B-aligned CUDW slabs (one-time)
python cudesign/mpnn/pack_weights.py --ckpt weights/rfantibody/ProteinMPNN_v48_noise_0.2.pt --out weights/rfantibody/proteinmpnn_v48_020.cudw
python cudesign/rfantibody/pack_weights.py --ckpt weights/rfantibody/RF2_ab.pt --out weights/rfantibody/rf2_ab.cudw
python cudesign/rfantibody/pack_weights.py --ckpt weights/rfantibody/RFdiffusion_Ab.pt --out weights/rfantibody/rfdiffusion_ab.cudw

# 3. Run the 100% standalone zero-Python 3-stage RFantibody pipeline directly from PDBs!
#    (Native C++ AbPose -> RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab -> .qv, 0 intermediate PDBs)
#    Default is strict lossless IEEE FP32 (--exact); pass --fast for BF16 Tensor Core + FP32 SE3 acceleration!
./build/cudesign-rfab run-all \
  --rfdiff-weights weights/rfantibody/rfdiffusion_ab.cudw \
  --mpnn-weights weights/rfantibody/proteinmpnn_v48_020.cudw \
  --rf2-weights weights/rfantibody/rf2_ab.cudw \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:5-13" \
  --hotspots "T305,T456" \
  --num-designs 2 --seqs-per-design 2 --T 50 --recycles 10 \
  --out-quiver designs.qv --fast

# 4. Or inspect GPUs & built binaries via the optional Python CLI wrapper
python -m cudesign.cli info
python -m cudesign.cli mpnn --help
python -m cudesign.cli rfantibody run --help
python -m cudesign.cli boltzgen design --help
python -m cudesign.cli boltzgen ifold --help
python -m cudesign.cli boltzgen refold --help
```

## Quick Start (Phase 2 — Native CUDA `BoltzGen-1`, `BoltzIF` & `Boltz-2` Bridge)

```bash
# 1. Pack upstream BoltzGen / BoltzIF / SolubleMPNN checkpoints into 256B-aligned CUDW slabs
python cudesign/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_ifold.ckpt --out weights/boltzgen/boltzgen1_ifold.cudw
python cudesign/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_diverse.ckpt --out weights/boltzgen/boltzgen1_diverse.cudw
python cudesign/mpnn/pack_weights.py --ckpt weights/boltzgen/solublempnn_v_48_020.pt --out weights/boltzgen/solublempnn_v48_020.cudw

# 2. Build cf-af3 for resident Boltz-2 refolding (optional, sm_80/89 example)
bash third_party/colabfold-cuda/build.sh af3 --archs="80 89"

# 3. Run strict IEEE FP32 oracle verification, batched EDM benchmarks, or resident BoltzGen -> BoltzIF -> Boltz-2 pipeline!
python tests/boltzif_oracle.py --bench
python tests/boltzgen_oracle.py --recycles 3 --sigma 16.0 --bench
./build/cudesign-boltzgen bench --weights weights/boltzgen/boltzgen1_diverse.cudw --fixture fixtures/boltzgen_3ivq --M 1600 --N 176 --recycles 3 --steps 50 --batch-size 16 --fast
cudesign boltzgen run-all --weights weights/boltzgen/boltzgen1_diverse.cudw --if-weights weights/boltzgen/boltzgen1_ifold.cudw --fixture fixtures/boltzgen_3ivq --out-dir out_bg --M 1600 --N 176 --num-designs 4 --batch-size 4 --seqs-per-design 4 --fast
```

## Quick Start (Phase 3A — Native CUDA `BindCraft2` Hallucination)

```bash
# 1. Install BindCraft2 + cuDesign CUDA 12 (or cuda13 on DGX Spark) in a Python 3.12 venv
pip install -e third_party/BindCraft2 -e ".[cuda12,dev]"

# 2. Fetch prebuilt verified native binaries (or pass --from-source to compile locally)
bash scripts/build_ext.sh --from-source --with-cf-af2

# 3. Verify GPU, _core extension, cuEquivariance, cf-af2, and AF2 checkpoints
cudesign info
cudesign bindcraft2 selfcheck   # or: bc2-cuda selfcheck

# 4. Run any BindCraft2 campaign accelerated on native CUDA
cudesign bindcraft2 run --settings third_party/BindCraft2/examples/pdl1_denovo.json
```

## Repository Layout

```text
cuDesign/
├── csrc/
│   ├── common/       # Shared VMM arena, cuBLASLt plans, CUDA Graph helpers, CIF/Quiver I/O
│   ├── mpnn/         # Native CUDA ProteinMPNN / SolubleMPNN / BoltzIF
│   ├── boltzgen/     # Native CUDA BoltzGen (Pairformer + EDM denoiser + Boltz-2 refold bridge)
│   └── rfantibody/   # Native CUDA RFdiffusion_Ab + RF2_Ab (3-track 1D/2D/SE(3) kernels)
├── cudesign/         # Unified Python CLI, orchestration, oracle parity harnesses & refold bridges
├── bindcraft2/       # Integrated bindcraft2-cuda v0.3.0 (bc2_cuda, nanobind csrc, tests, benchmarks)
├── third_party/      # Upstream submodules (RFantibody, boltzgen, BindCraft2, colabfold-cuda)
├── scripts/          # Build, DGX Spark setup, source hashing, and verified prebuilt fetch helpers
├── tests/            # Top-level smoke & deterministic oracle parity test suites
├── benchmarks/       # Paired upstream-vs-cuDesign throughput, latency & NVML VRAM harnesses
├── LICENSES/         # Upstream / file-specific licenses (AriaxBio-SAL-1.0 for async_stage.py)
└── docs/             # Architecture blueprint & technical reports
```

## License

`cuDesign` original code is released under the **Coffee-Ware License** ([LICENSE](LICENSE)). `bindcraft2/bc2_cuda/async_stage.py` is adapted from BindCraft2 and remains governed by the **AriaxBio Source-Available License 1.0** ([LICENSES/AriaxBio-SAL-1.0.txt](LICENSES/AriaxBio-SAL-1.0.txt)). Third-party submodules under `third_party/` (`RFantibody`, `boltzgen`, `BindCraft2`, `colabfold-cuda`) remain under their own original licenses ([NOTICE](NOTICE)).
