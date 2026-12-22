# vProt Roadmap

`vProt` (part of **`vbio-project`**) aims to be the **high-throughput, memory-efficient inference, serving, and design engine for protein foundation models** — spanning structure prediction, binder design, inverse folding, force-field relaxation, and protein language models.

---

## `v0.1.0` — Native Multi-Engine Foundation (Shipped)
- **Zero-DGL `RFantibody` (`vprot-rfab`)**: 100% standalone C++/CUDA 3-stage pipeline (`AbPose` → `RFdiffusion_Ab` → `ProteinMPNN` → `RF2_Ab` → `.qv`, `14.3 s` VHH / `25.9 s` Fab).
- **`BoltzGen-1` + `BoltzIF` + `Boltz-2`**: Batched all-atom EDM denoiser (`1,831 designs/min` at `B=16`, `4.93×` trunk, `5.42×` EDM) + resident `cf-af3 --model=boltz2` refolding.
- **`BindCraft2` (`bc2_cuda._core`)**: Differentiable AF2-Multimer/PTM hallucination + resident `cf-af2` refolding.
- **100% PyRosetta-Free `Germinal` & `Germinal-multi`**: `3.41×–4.67×` faster hallucination vs upstream JAX, bit-exact native CUDA multi-state `AbMPNN` (`13.2×` per-traj), and `~230 ms` GPU Amber99SB relaxation (`vprot-relax`) + biophysical scoring.
- **Unified Hub & Packaging**: `vprot run`, `vprot weights`, `vprot fetch --all`, `vprot relax`, and automated `manylinux_2_28` prebuilt releases (`x86_64` & `aarch64` × CUDA 12/13).

---

## `v0.2.0` — Resident Multi-Model Serving (`vprot serve`), Virtualized GPU Memory & Apple Silicon Metal (Shipped)
- **CUDA VMM Virtualized Memory Pool (`csrc/cuda/common/vmm_arena.cuh`)**: `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` 2 MiB physical pages (via dynamic `libcuda.so.1` resolution, preserving static `libcudart` portability) enabling in-place growable `O(L²)` pair-scratch arenas with **bit-exact `0.0` CUDA Graph replay** after `4 → 128 MiB` growth and **100% physical VRAM reclamation** (`1,364 MiB` reclaimed on idle resident daemons via `POST /v1/models/trim`).
- **Persistent Resident Daemons**: Native JSON-over-stdio `--serve` mode across `vprot-mpnn`, `vprot-boltzif`, `vprot-relax`, `vprot-rfab`, and `vprot-boltzgen` + `cf-af2`/`cf-af3 --model=boltz2` with VRAM-budgeted LRU eviction (`--gpu-memory-utilization`), cutting cold latencies (`321–353 ms`) to **`13.5–18.2 ms` (`18×–26×` on MPNN/AbMPNN/BoltzIF)** and **`93.2 ms` (`3.56×` on Amber99SB relax)**.
- **Continuous Length-Bucketed Batcher & LRU CUDA Graph Pool (`csrc/cuda/common/graph_pool.cuh`)**: Coalesces concurrent requests by `(model, L_bucket)` (`8/8` coalescing verified on burst traffic) and caches CUDA Graphs across variable lengths (`15/15` RFdiff + `2/2` RF2 cache hits on `L=369 → 373 → 369`, `2.02×` BoltzGen cached `B=4` replay).
- **Standard REST / SSE API & Python SDK**: Zero-dependency async HTTP/1.1 + SSE `vprot serve` (`POST /v1/fold`, `/v1/inverse-fold`, `/v1/design`, `/v1/relax`, `POST /v1/models/{load,unload,trim}`, `GET /v1/models`, `GET /health`, `GET /metrics`, `GET /openapi.json`), Bearer auth + path containment, and `VProtClient`.
- **Native Apple Silicon Metal Backend (`csrc/metal/`)**: Full native macOS `arm64` Metal support across all 5 engine families (`vprot-mpnn`, `vprot-boltzif`, `vprot-boltzgen`, `vprot-relax`, `vprot-rfab`, Metal AF2 `_core` for `BindCraft2`/`Germinal`/`Germinal-multi`, and `third_party/colabfold-metal`) with strict IEEE FP32 oracle parity, `--serve` daemons, and `macos-15` CI — see [docs/METAL_BACKEND.md](docs/METAL_BACKEND.md).

---

## `v0.3` — Protein-Native Throughput Unlocks & Native Protein Language Models
- **Target Prefix Caching**: Cache target antigen Pairformer/Evoformer conditioning (`s_trunk`, `z_trunk`) as shared read-only physical pages across thousands of candidate binder designs.
- **Ragged (`varlen`) Pair Attention & `B=K` Batched `Germinal-multi`**: Eliminate padding waste on heterogeneous batches and fuse same-length multi-target escape panels into a single forward+backward launch.
- **Native CUDA Protein Language Models (`csrc/plm/`)**: `ESM-C` (300M/600M), `IgLM`, and `AbLang` using FlashAttention + fused SwiGLU/RoPE for `POST /v1/embed` and 100% native zero-PyTorch `Germinal` AbLM guidance.
- **Multi-GPU Async Pipeline Router**: Overlap diffusion/hallucination on GPU 0 with continuous refolding + Amber99SB relaxation on GPUs 1..N.

---

## `v0.4` — Hardware Backends, Model Adapter SDK & Browser Studio
- **Declarative `ModelAdapter` SDK**: Clean plugin interface for community model ports (`OpenFold3`, `Chai-1`, `Protenix`, `LigandMPNN`, `RFD4-Proteina`, `ESM3`) onto shared `csrc/common/` ops.
- **Multi-Vendor Hardware Backends**: AMD ROCm/HIP (`MI300X`) backend abstractions and fused FlashAttention / BF16-when-available Metal kernel optimizations (building on the shipped Apple Silicon Metal backend).
- **Browser Studio (`vprot ui`)**: Lightweight local/cluster web workspace with **Mol\*** 3D hotspot/CDR selection and live trajectory streaming backed by `vprot serve`.
