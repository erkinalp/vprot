# cuDesign

**Native C++/CUDA engines for biomolecular and antibody binder design** — in the spirit of [ColabDesign](https://github.com/sokrypton/ColabDesign), [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda), and [bindcraft2-cuda](https://github.com/sanjyotshenoy/bindcraft2-cuda).

`cuDesign` replaces Python/PyTorch/JAX kernel launch bottlenecks with resident-weight C++/CUDA engines, CUDA Graphs, zero-copy memory arenas, and fused Tensor Core kernels — targeting multi-× speedups and dramatic VRAM reductions with **strict numerical parity** against upstream PyTorch/JAX oracles across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), and DGX Spark (`sm_121`).

## Target Engines & Roadmap

| Engine | Upstream Reference | Target Scope | Status |
|---|---|---|---|
| **`cudesign.boltzgen`** | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | Recycled Pairformer trunk + all-atom EDM denoiser + `BoltzIF` inverse folding + resident `cf-af3 --model=boltz2` refolding (nanobody, antibody, protein, peptide & small-molecule binder protocols) | Phase 1 — Setup & Oracle Parity |
| **`cudesign.rfantibody`** | [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody) | Resident-weight 3-track SE(3) `RFdiffusion_Ab` + native CUDA `ProteinMPNN` + `RF2_Ab` validation with zero-disk-thrash `.qv` Quiver streaming | Phase 2 — Setup & Oracle Parity |
| **`cudesign.mpnn`** | ProteinMPNN / SolubleMPNN / BoltzIF | Standalone fused C++/CUDA graph-message-passing inverse folding shared across all engines | Phase 1–2 Shared Core |
| **`cudesign.hallucination`** | ColabDesign / BindCraft2 | Unified CLI bridge to differentiable AF2/AF3 gradient design engines (`bindcraft2-cuda`, `colabfold-cuda/grad`) | Phase 3 — Planned |

## Architecture Principles

1. **Zero-overhead resident GPU execution:** Load model weights once in flat 16B-aligned GPU slabs; run entire multi-design campaigns (diffusion → sequence design → refolding/filtering) without reloading checkpoints or spawning cold Python processes.
2. **Whole-step CUDA Graphs & custom Tensor Core fusions:** Eliminate thousands of PyTorch eager kernel launches per denoising/recycling step while preserving FP32 geometry and attention accuracy.
3. **Strict oracle parity gates:** Every engine ships with deterministic PyTorch/JAX oracle fixtures (`tests/`) verifying Cα/all-atom RMSD, CDR loop geometry, sequence log-probabilities, and confidence metrics (`pLDDT`, `i_pAE`, `i_pTM`) before claiming speedups.
4. **Zero-dependency native portability:** Pure C++/CUDA core (`csrc/`) with optional `nanobind` Python orchestration (`cudesign/`), supporting CUDA 12.x and 13.x on x86_64 data-center GPUs and aarch64 DGX Spark (`sm_121`).

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full phased implementation plan.

## Repository Layout

```text
cuDesign/
├── csrc/
│   ├── common/       # Shared VMM arena, cuBLASLt plans, CUDA Graph helpers, CIF/Quiver I/O
│   ├── mpnn/         # Native CUDA ProteinMPNN / SolubleMPNN / BoltzIF
│   ├── boltzgen/     # Native CUDA BoltzGen (Pairformer + EDM denoiser + Boltz-2 refold bridge)
│   └── rfantibody/   # Native CUDA RFdiffusion_Ab + RF2_Ab (3-track 1D/2D/SE(3) kernels)
├── cudesign/         # Python CLI, orchestration, oracle parity harnesses & nanobind wrappers
├── third_party/      # Upstream reference submodules (RFantibody, boltzgen, colabfold-cuda)
├── tests/            # Deterministic oracle parity & regression test suite
├── benchmarks/       # Paired upstream-vs-cuDesign throughput, latency & NVML VRAM harnesses
└── docs/             # Architecture blueprint & technical reports
```

## License

`cuDesign` original code is released under the **Coffee-Ware License** ([LICENSE](LICENSE)). Third-party submodules under `third_party/` remain under their original licenses ([NOTICE](NOTICE)).
