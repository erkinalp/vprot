# vProt

**A high-throughput, memory-efficient native C++/CUDA and Apple Silicon Metal inference and design engine for protein foundation models** — part of the **[vBio Project](https://github.com/vbio-project)**.

`vProt` replaces fragile Python/PyTorch/JAX/DGL/PyRosetta stacks with resident-weight native GPU engines, whole-step CUDA Graphs, CUDA VMM virtualized arenas, and unified Metal buffers — delivering multi-× speedups and lower VRAM with **strict numerical parity** (`--exact` IEEE FP32) against upstream oracles across NVIDIA Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), DGX Spark (`sm_121`), and Apple Silicon (`M1`–`M4`).

!!! warning "Important Disclaimers"
    1. **License Scope & Weights:** `vProt`'s Apache License 2.0 covers **only** original code written for `vProt`. `vProt` never bundles, mirrors, or re-licenses any model weights — see [Model Weights & Licenses](licensing.md).
    2. **Upstream Model Behavior:** Native reimplementations aim for numerical parity with each upstream oracle and have no bearing on upstream scientific claims.
    3. **Vibecoded — Issues & PRs Welcome:** Things can break; please [open an issue or PR](https://github.com/vbio-project/vprot/issues) on GitHub.

## Supported Engines (`v0.2.0`)

Every engine below is GPU-verified, Hub-integrated (`vprot run`), and servable via persistent VRAM daemons (`vprot serve`) on both **NVIDIA CUDA** and **Apple Silicon Metal**, with default `--fast` and opt-in `--exact` (strict IEEE FP32) modes:

| Engine ID | Upstream Reference | Scope | Verified Highlights |
|---|---|---|---|
| **`vprot-rfantibody`** | [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody) | Zero-DGL resident 3-track SE(3) `RFdiffusion_Ab` + `vprot-mpnn` + `vprot-rf2` + `.qv` Quiver streaming | Lossless FP32 (`0.00018 Å`), `2.87×` `--fast`, `2.58×` lower VRAM |
| **`vprot-mpnn` / `vprot-abmpnn` / `vprot-boltzif`** | ProteinMPNN / SolubleMPNN / AbMPNN / BoltzIF | Standalone fused CUDA & Metal single- and multi-state inverse folding | Bit-exact FP32 (`0.0` greedy), up to `9,444 seq/s` CUDA / `1,523 seq/s` Metal |
| **`vprot-boltzgen`** | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | Recycled 64-block Pairformer + 24-layer batched all-atom EDM + `vprot-boltzif` + `vprot-boltz2` refolding | Lossless FP32 (`0.00029 Å`), `4.93×` trunk, `6.75×` EDM (`1,831 designs/min` at `B=16`) |
| **`vprot-bindcraft2`** | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | Differentiable AF2-Multimer/PTM hallucination (`_core` nanobind + XLA FFI) + resident `vprot-af2` refolding | 54-test CUDA GPU gate + strict Metal FP32 grad `cos = 1.000000` |
| **`vprot-germinal`** & **`vprot-germinal-multi`** | [SantiagoMille/germinal](https://github.com/SantiagoMille/germinal) & [twidatalla/germinal-multi](https://github.com/twidatalla/germinal-multi) | 100% PyRosetta-free single- & multi-target antibody hallucination + multi-state `vprot-abmpnn` + `vprot-relax` | `3.41×–4.67×` vs upstream JAX, `13.2×` per-traj `vprot-abmpnn`, `~230 ms` GPU relax |
| **`vprot-relax`** | `colabfold-cuda` / `colabfold-metal` | Zero-dependency native CUDA & Metal Amber99SB GPU relaxer + PyRosetta-free interface scorer | `93 ms` warm GPU (`102 ms` HTTP) CUDA / `256 ms` Metal (`0` violations) |

## Benchmarks at a Glance

![vProt Native CUDA Speedups Across Protein Foundation Model Families](assets/vprot_speedups.png)

![Batched Inverse Folding Throughput: ProteinMPNN and BoltzIF](assets/vprot_inverse_folding.png)

![Resident Multi-Model Serving: Warm Steady-State HTTP Latency & 4-Arch Soak](assets/vprot_serving_latency.png)

![Cross-Backend Profile: Apple Silicon Metal vs NVIDIA CUDA](assets/vprot_metal_vs_cuda.png)

## Where to Go Next

- **[Installation](getting-started/installation.md)** — Prebuilt CUDA 12/13 binaries, building from source, Apple Silicon Metal, and weight setup.
- **[Quick Start & Hub CLI](getting-started/quickstart.md)** — Run any engine with `vprot run`, launch `vprot serve`, or use `VProtClient`.
- **[Resident Serving & VMM](SERVING_ARCHITECTURE.md)** — REST/SSE API, CUDA VMM virtualized arenas, LRU CUDA Graph pools, and continuous batching.
- **[Model Weights & Licenses](licensing.md)** — Exact upstream license table for every supported checkpoint and third-party submodule.
