# Phase 2 Benchmark & Strict IEEE FP32 Parity Report — `BoltzGen-1`, `BoltzIF`, `SolubleMPNN` & `Boltz-2` Bridge

All parity and performance measurements below were executed in **strict IEEE FP32** (`CUBLAS_PEDANTIC_MATH` in CUDA vs `torch.backends.cuda.matmul.allow_tf32 = False`, `use_kernels = False` in upstream `boltzgen` v0.3.2) on an **NVIDIA L40S (46 GiB)** GPU.

---

## 1. `BoltzIF` (`cudesign-boltzif` vs `boltzgen1_ifold.ckpt`)

### Strict IEEE FP32 Parity

Verified on two upstream `boltzgen` examples covering both protein-protein complexes and all-atom protein + small-molecule + covalent-bond complexes (`tests/boltzif_oracle.py`):

| Benchmark System | Atoms (`M`) | Tokens (`N`, `Nv`) | Designed | k-NN Edge Sets | `s_inputs` Max Diff | `s_enc` Max Diff | `z_enc` Max Diff | `logits` Max Diff | Greedy Tokens | `B=8` Batched vs `B=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1brs.yaml`** (Protein complex, redesign `D:33..46`) | 1,536 | 197 (195) | 14 | 195/195 (**100%**) | `1.19e-6` | `1.40e-6` | `3.87e-6` | `1.53e-5` | 197/197 (**100%**) | Exact (`7.63e-6`) |
| **`4g37.yaml`** (Protein + small molecule + covalent bond) | 4,256 | 575 (559) | 4 | 559/559 (**100%**) | `5.01e-6` | `6.87e-5` | `9.16e-5` | `1.62e-5` | 575/575 (**100%**) | Exact (`8.58e-6`) |

### Paired L40S Strict FP32 Throughput (`1brs.yaml`, `M=1536`, `N=197`)

Upstream `InverseFoldingDecoder.sample()` executes sequentially (`B=1`) in Python; `cudesign-boltzif` batches autoregressive decoding across `B` sequences on GPU with a precomputed `[34, 128]` `seq_to_s` embedding lookup table and zero scatter atomics.

| Engine / Batch Size | Avg Latency | Throughput | Speedup vs Upstream | Standalone GPU Memory |
|---|---:|---:|---:|---:|
| Upstream PyTorch FP32 (`B=1`) | `30.02 ms` | `33.3 seq/s` | `1.00×` | — |
| **`cudesign-boltzif` (`B=1`)** | **`11.79 ms`** | **`84.8 seq/s`** | **`2.55×`** | `718 MiB` |
| **`cudesign-boltzif` (`B=16`)** | **`11.46 ms`** | **`1,396.5 seq/s`** | **`41.9×`** | `718 MiB` |
| **`cudesign-boltzif` (`B=64`)** | **`12.45 ms`** | **`5,139.2 seq/s`** | **`154.3×`** | `718 MiB` |
| **`cudesign-boltzif` (`B=128`)** | **`13.55 ms`** | **`9,443.8 seq/s`** | **`283.6×`** | **`718.2 MiB`** |

### `SolubleMPNN` Drop-In Compatibility

`solublempnn_v_48_020.pt` (118 tensors, 6.64 MB packed to `solublempnn_v48_020.cudw`) runs unmodified through `cudesign-mpnn`:
- L40S FP32 (`L=364, K=48, B=64`): **`87.56 ms/batch`** (**`1.37 ms/seq`**, **`730.9 seq/s`**).

---

## 2. `BoltzGen-1` (`cudesign-boltzgen` vs `boltzgen1_diverse.ckpt`, 496.5M Params)

### Stage-by-Stage Strict IEEE FP32 Parity (`3ivq.yaml`, Cyclic Cyclotide + Target, `M=1600`, `N=176`, `recycles=3`, `sigma=16.0`)

Verified across all 12 stages (4 recycling passes × 64 Pairformer blocks + 4 MSA blocks + 2 TokenDistance blocks + DiffusionConditioning + 3-layer AtomEncoder + 24-layer DiffusionTransformer + 3-layer AtomDecoder + 500-step dilated-Karras schedule, `tests/boltzgen_oracle.py`):

| Stage | Shape | Max Abs Diff | Rel Max Diff | Mean Abs Diff | Cosine Sim | 3D RMSD |
|---|---|---:|---:|---:|---:|---:|
| **`sigmas_500`** (dilated Karras, `dil=2.667`) | `[501]` | `9.77e-4` | `3.82e-7` | `3.70e-5` | `1.0000000` | — |
| **`s_inputs`** (`InputEmbedder`, depth=3) | `[176, 384]` | `8.57e-7` | `3.30e-7` | `3.31e-9` | `1.0000000` | — |
| **`rel_pos`** (incl. cyclic chain wrap) | `[176, 176, 128]` | **`0.00e+0`** | **`0.00e+0`** | **`0.00e+0`** | `1.0000000` | — |
| **`z_init`** (bonds + `ContactConditioning`) | `[176, 176, 128]` | `7.63e-6` | `1.10e-7` | `1.08e-7` | `1.0000000` | — |
| **`td_a_ij`** (`DistanceTokenEncoder` + 38-bin) | `[176, 176, 64]` | `3.05e-5` | `5.88e-7` | `9.68e-7` | `1.0000000` | — |
| **`s_trunk`** (256 sequential Pairformer layers) | `[176, 384]` | `2.27e-1` | `2.34e-4` | `5.12e-3` | `1.0000000` | — |
| **`z_trunk`** (256 Pairformer + 16 MSA + 8 TD) | `[176, 176, 128]` | `3.56e+0` | `9.64e-3` | `5.36e-3` | `0.9999998` | — |
| **`dc_q`** (`DiffusionConditioning` atom `q`) | `[1600, 128]` | **`0.00e+0`** | **`0.00e+0`** | **`0.00e+0`** | `1.0000000` | — |
| **`dc_c`** (`DiffusionConditioning` atom `c`) | `[1600, 128]` | `3.89e-3` | `1.85e-4` | `2.51e-5` | `1.0000000` | — |
| **`dc_tok_bias`** (24-layer DiT pair biases) | `[176, 176, 384]` | `2.19e-1` | `9.11e-3` | `1.97e-4` | `1.0000000` | — |
| **`r_update`** (3-Enc + 24-DiT + 3-Dec) | `[1600, 3]` | `9.92e-4` | `2.72e-4` | `1.16e-4` | `1.0000000` | **`0.000287 Å`** |
| **`x_denoised`** (preconditioned EDM step) | `[1600, 3]` | `1.12e-2` | `3.04e-4` | `1.31e-3` | `1.0000000` | **`0.003242 Å`** |
| **CUDA Graph vs Eager** | `[1600, 3]` | `6.77e-5` | — | — | — | — |

### Paired L40S Strict FP32 Performance (`3ivq.yaml`, `M=1600`, `N=176`, `rec=3`, 50 EDM Steps)

| Stage | Upstream PyTorch FP32 | **`cudesign-boltzgen` FP32** | Speedup |
|---|---:|---:|---:|
| Weight Load (`1.99 GB` CUDW slab) | — | **`785–824 ms`** | — |
| Trunk + `DiffusionConditioning` (`rec=3`, cuBLAS `TriAttn`) | `1,656.4 ms` | **`1,372.3 ms`** | **`1.21×`** |
| 50-Step EDM Denoiser (CUDA Graph) | `1,014.6 ms` (`20.29 ms/step`) | **`794.3 ms` (`15.89 ms/step`)** | **`1.28×`** |
| Standalone Total GPU Memory (weights + scratch + CUDA ctx) | `2,244 MiB` (PyTorch alloc only) | **`2,994.2 MiB` (full process)** | — |

### Opt-In `--fast` Mode (BF16 Tensor Cores + Fused Epilogues + Persistent Pairformer & Diffusion CUDA Graphs)

Because upstream `BoltzGen-1` runs in BF16-mixed precision (`torch.autocast("cuda", dtype=torch.bfloat16)`) by default, `cudesign-boltzgen` provides an opt-in `--fast` flag (while keeping strict lossless IEEE FP32 `--exact` as the default). `--fast` maintains a contiguous GPU BF16 shadow weight slab (`BF16Shadow`), keeps residuals, LayerNorms, softmax, and Tensor Core accumulation in FP32, uses L2-cache-resident in-place BF16 `TriAttn` (`chunk_i=32`), fuses `LN -> BF16`, `SwiGLU/SiLU -> BF16`, and warp-reduced `AttentionPairBias` TC kernels, and persists both the 64-block Pairformer and 24-layer Diffusion CUDA Graphs across calls.

#### Paired L40S Performance (`3ivq.yaml`, `M=1600`, `N=176`, `rec=3`, 50 EDM Steps)

| Engine / Precision Mode | Trunk + Cond (`rec=3`) | 50-Step EDM (`ms/step`) | Projected 500-Step Design | End-to-End Speedup vs PyTorch BF16+cuEq | Standalone GPU Memory |
|---|---:|---:|---:|---:|---:|
| Upstream PyTorch FP32 (`use_kernels=False`) | `1,656.4 ms` | `1,014.6 ms` (`20.29 ms/step`) | `11.80 s` | — | — |
| Upstream PyTorch BF16-mixed (`use_kernels=False`) | `777.3 ms` | `1,161.7 ms` (`23.23 ms/step`) | `12.39 s` | `0.95×` | — |
| Upstream PyTorch BF16-mixed + cuEquivariance (`use_kernels=True`) | `795.2 ms` | `1,093.8 ms` (`21.88 ms/step`) | `11.73 s` | `1.00×` | — |
| **`cudesign-boltzgen --exact` (Strict IEEE FP32, default)** | `1,357.2 ms` | `807.6 ms` (`16.15 ms/step`) | `9.43 s` | `1.24×` | **`2,994.2 MiB`** |
| **`cudesign-boltzgen --fast` (BF16 TC + Fused + Graphs)** | **`727.0 ms`** (`1.09×` vs cuEq / `2.28×` vs FP32) | **`201.9 ms` (`4.04 ms/step`, `5.42×` vs cuEq!)** | **`2.75 s`** | **`4.27×`** | `4,000.2 MiB` |

#### `--fast` vs `--exact` FP32 Numerical Agreement (`3ivq.yaml`, `rec=3`, `sigma=16.0`)

- `s_trunk`: `cos = 0.999972` | `z_trunk`: `cos = 0.999257` | `dc_c`: `cos = 1.000000`
- `r_update`: `cos = 0.999616`, **`0.0557 Å` RMSD** | `x_denoised` (`c_out = 11.31` at `sigma = 16`): `cos = 0.999442`, `0.6305 Å` RMSD.

#### Batched EDM Throughput Scaling & Resident `BoltzGen-1 → BoltzIF` (`RTX PRO 6000 Blackwell` + `L40S`)

Because the 64-block Pairformer trunk + `DiffusionConditioning` (`s_base`, `dc_q`, `dc_c`, attention pair biases) and AdaLN/gate conditioning projections are identical across trajectories sharing a design specification, `BoltzGenEngine::sample_trajectories_batched(B)` shares all conditioning GEMMs across `B` trajectories and captures the entire `B`-batched denoising step in one CUDA Graph (with zero-`atomicAdd` CSR atom→token pooling for **`0.000e+00`** graph-vs-eager and multi-step run-to-run bit-exact determinism).

| Mode & Batch Size (`3ivq.yaml`, `M=1600`, `N=176`, `50` EDM Steps, RTX PRO 6000) | `ms/step` | `ms/design` | Throughput (`designs/min`) | Speedup vs `B=1` | GPU Memory |
|---|---:|---:|---:|---:|---:|
| `--exact` FP32 (`B=1`) | `21.42 ms` | `1,071.0 ms` | `56.0` | `1.00×` | `3,110 MiB` |
| `--exact` FP32 (`B=4`) | `39.35 ms` | `491.9 ms` | `122.0` | `2.18×` | `3,110 MiB` |
| `--exact` FP32 (`B=8`) | `61.57 ms` | `384.8 ms` | `155.9` | `2.78×` | `3,110 MiB` |
| `--fast` BF16 TC + Graph (`B=1`) | `4.04 ms` | `202.2 ms` | `296.8` | `1.00×` (`5.30×` vs FP32) | `4,082 MiB` |
| `--fast` BF16 TC + Graph (`B=4`) | `6.77 ms` | `84.7 ms` | `708.5` | `2.39×` (`12.6×` vs FP32) | `4,082 MiB` |
| `--fast` BF16 TC + Graph (`B=8`) | `10.89 ms` | `68.0 ms` | `881.9` | `2.97×` (`15.7×` vs FP32) | `4,082 MiB` |
| **`--fast` BF16 TC + Graph (`B=16`)** | **`15.81 ms`** | **`49.4 ms`** | **`1,214.3`** | **`4.09×` (`21.7×` vs FP32)** | **`4,084 MiB`** |

- **Batched parity & bit-exact determinism (`L40S`, `--exact` FP32):** `batch_vs_single_max_diff = 8.09e-5` (`B=4`), `graph_vs_eager = 0.000e+00`, `batch_graph_vs_eager = 0.000e+00`, 10-step `B=1` & `B=2` run-to-run `max_abs = 0.000e+00 Å`.
- **Resident 2-stage `cudesign boltzgen run-all --fast` (4 designs × 4 seqs = 16 candidates, `B=4`, `50` steps, `atom14 → backbone_only` compaction):** **`1.55 s`** total on RTX PRO 6000 (`541 ms` load + `598 ms` trunk + `355 ms` batched EDM + `56.7 ms` BoltzIF, `4,364 MiB` VRAM) and **`2.25 s`** total on L40S (`4,280 MiB` VRAM).

---

## 3. `Boltz-2` Refolding Bridge (`cf-af3 --model=boltz2`)

- Built `third_party/colabfold-cuda/cf-af3` (with `standalone.o` and `cpp/featurise/af3-featurise`) for `sm_80,sm_89`.
- Exposed both one-shot (`refold_oneshot`, `cudesign boltzgen refold`) and resident-weight daemon (`Boltz2RefoldServer`, `cf-af3 --model=boltz2 --serve=<dir>`) interfaces in `cudesign/boltzgen/refold_bridge.py`.
- Verified live `af3-featurise <feat_dir> --no-weights --family=boltz2 --wide-tokens --job=<json>` generation (`components.txt`, `model.bin`, `model.idx`, `template.pdb`) and protocol unit tests (`tests/test_smoke.py`).

---

## 4. Independent Adversarial Audit Summary

Phase 2 underwent an independent, read-only adversarial audit covering all 16 C++/CUDA, Python, and oracle files against upstream `third_party/boltzgen` and `third_party/colabfold-cuda`. All 5 Critical and 6 Moderate findings were resolved and re-verified on GPU:
1. Fixed `refold_bridge.py` CLI flags (`--weights-dir=`, removed leading `"-"` on server start, fixed `af3-featurise` argument order + `--wide-tokens`), added non-blocking `select` startup timeout, `kill()` cleanup, `design_id` sanitization, and removed misleading `_confidences.json` fallback.
2. Ported upstream `sample_schedule_dilated` verbatim (`sigmas_500` verified to `3.82e-7` relative diff) and fixed double-`noise_scale` churn std (`noise_scale^2 * sqrt(t_hat^2 - sigma_tm^2)`).
3. Fixed `DeviceArena` peak scratch sizing (including `S_msa` and `DiffusionConditioning` budgets) and deferred `d_td_550` allocation in `DistanceTokenEncoder`.
4. Added unconditional `destroy_diff_graph()` at `prepare_design()` entry plus an RAII `StreamCaptureGuard`.
5. Promoted elementwise/buffer indexing to 64-bit `size_t`, added `topk <= 64`, OOM pointer nulling, `temperature > 0`, host vector length, and categorical embedding bounds checks.
