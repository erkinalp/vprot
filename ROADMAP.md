# vProt Roadmap

`vProt` (part of **`vbio-project`**) aims to be the **high-throughput, memory-efficient inference, serving, and design engine for protein foundation models** — spanning structure prediction, binder design, inverse folding, force-field relaxation, and protein language models.

---

## `v0.1.0` — Native Multi-Engine Foundation (Shipped)
- **Zero-DGL `RFantibody` (`cudesign-rfab`)**: 100% standalone C++/CUDA 3-stage pipeline (`AbPose` → `RFdiffusion_Ab` → `ProteinMPNN` → `RF2_Ab` → `.qv`, `14.3 s` VHH / `25.9 s` Fab).
- **`BoltzGen-1` + `BoltzIF` + `Boltz-2`**: Batched all-atom EDM denoiser (`1,831 designs/min` at `B=16`, `4.93×` trunk, `5.42×` EDM) + resident `cf-af3 --model=boltz2` refolding.
- **`BindCraft2` (`bc2_cuda._core`)**: Differentiable AF2-Multimer/PTM hallucination + resident `cf-af2` refolding.
- **100% PyRosetta-Free `Germinal` & `Germinal-multi`**: `3.41×–4.67×` faster hallucination vs upstream JAX, bit-exact native CUDA multi-state `AbMPNN` (`13.2×` per-traj), and `~230 ms` GPU Amber99SB relaxation (`cudesign-relax`) + biophysical scoring.
- **Unified Hub & Packaging**: `vprot run`, `vprot weights`, `vprot fetch --all`, `vprot relax`, and automated `manylinux_2_28` prebuilt releases (`x86_64` & `aarch64` × CUDA 12/13).

---

## `v0.2` — Resident Multi-Model Serving (`vprot serve`) & Virtualized GPU Memory
- **CUDA VMM Virtualized Memory Pool (`csrc/common/vmm_arena.cuh`)**: `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` 2 MiB physical pages enabling growable `O(L²)` pair-scratch arenas without breaking captured CUDA Graphs, plus zero-fragmentation multi-model VRAM residency.
- **Persistent Resident Daemons**: Keep `mpnn`, `boltzif`, `relax`, `rfab`, `boltzgen`, `af2`, and `boltz2` resident in VRAM with LRU eviction (`--gpu-memory-utilization`), cutting MPNN/relax latency from `~250 ms` subprocess cold starts to **`~15–60 ms`**.
- **Continuous Length-Bucketed Batcher & CUDA Graph Pool**: Coalesce incoming requests by `(model, L_bucket)` and dispatch cached CUDA Graphs.
- **Standard REST / SSE API & Python SDK**: `POST /v1/fold`, `/v1/inverse-fold`, `/v1/design`, `/v1/relax`, `GET /v1/models`, `GET /health`, and `VProtClient`.

---

## `v0.3` — Protein-Native Throughput Unlocks & Native Protein Language Models
- **Target Prefix Caching**: Cache target antigen Pairformer/Evoformer conditioning (`s_trunk`, `z_trunk`) as shared read-only physical pages across thousands of candidate binder designs.
- **Ragged (`varlen`) Pair Attention & `B=K` Batched `Germinal-multi`**: Eliminate padding waste on heterogeneous batches and fuse same-length multi-target escape panels into a single forward+backward launch.
- **Native CUDA Protein Language Models (`csrc/plm/`)**: `ESM-C` (300M/600M), `IgLM`, and `AbLang` using FlashAttention + fused SwiGLU/RoPE for `POST /v1/embed` and 100% native zero-PyTorch `Germinal` AbLM guidance.
- **Multi-GPU Async Pipeline Router**: Overlap diffusion/hallucination on GPU 0 with continuous refolding + Amber99SB relaxation on GPUs 1..N.

---

## `v0.4` — Hardware Backends, Model Adapter SDK & Browser Studio
- **Declarative `ModelAdapter` SDK**: Clean plugin interface for community model ports (`OpenFold3`, `Chai-1`, `Protenix`, `LigandMPNN`, `RFD4-Proteina`, `ESM3`) onto shared `csrc/common/` ops.
- **Multi-Vendor Hardware Backends**: AMD ROCm/HIP (`MI300X`) and Apple Silicon (`Metal`/`MLX`) backend abstractions.
- **Browser Studio (`vprot ui`)**: Lightweight local/cluster web workspace with **Mol\*** 3D hotspot/CDR selection and live trajectory streaming backed by `vprot serve`.
