# vProt v0.2 — Multi-Architecture Paper-Scale Iso-GPU-Budget Long-Horizon Benchmark Report

Rigorous, claim-protected, sharded paper-scale trajectory generation benchmarks comparing **`vProt v0.2`** (resident `vprot serve` + CUDA VMM virtualized arenas + `LruGraphPool` + continuous length-bucketed batching) against **upstream reference engines** under the **exact same per-shard wall-clock GPU budget** on the **exact same physical GPU card** across all four NVIDIA GPU architectures (`Ampere sm_80`, `Ada sm_89`, `Hopper sm_90`, `Blackwell sm_120`).

## Traceability & Audit Guarantees

- **Per-Shard Provenance**: Every sealed shard under `benchmarks/results/long_horizon_v02/campaign_v02/<arch>/<cell>/shard_NNN/` stores `manifest.json` (git SHA, submodule SHAs, binary SHA-256 hashes, Slurm Job ID, NVML GPU UUID/driver), `nvml_timeseries.csv` (1 Hz VRAM/util/power/temp/clocks on exact `CUDA_VISIBLE_DEVICES`), `trajectories.jsonl` + `trajectories.csv`, `summary.json`, and `shard_done.json`.
- **Atomic Shard Guards**: Every shard executed under `scripts/vprot_shard_guard.sh` (atomic `mkdir` claim locks, fail-safe `sacct` owner verification, >=85% free-VRAM preflight, exact `expected_sm` assertion, and output-count sealing).

## 1. Hardware & Provenance Summary

| Architecture | GPU Model | VRAM | Driver | Unique GPUs Used | Git SHA | Sealed Shards |
|---|---|---:|---|---:|---|---|
| **A100 (sm_80)** | `NVIDIA A100-SXM4-80GB` | `81920 MiB` | `595.91.07` | `22` | `13fe7cd` | `41/41` |
| **L40S (sm_89)** | `NVIDIA L40S` | `46068 MiB` | `595.91.07` | `12` | `13fe7cd` | `41/41` |
| **H200 (sm_90)** | `NVIDIA H200` | `143771 MiB` | `595.91.07` | `18` | `13fe7cd` | `41/41` |
| **RTX PRO 6000 (sm_120)** | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | `97887 MiB` | `595.91.07` | `35` | `13fe7cd,cded4bc,d39e928,f32bbf5` | `71/71` |

![Iso-GPU-Budget Yield](assets/long_horizon_iso_budget_yield.png)

## 2. BoltzGen-1 — 10,080 Full 500-Step EDM Trajectories + BoltzIF (All 4 Architectures)

| Architecture | Shards | Total GPU Budget | `vProt` 500-Step Designs (Rate) | Upstream Designs in Same Budget | Iso-Budget Yield | `vProt` ms/EDM Step | `vProt` Peak VRAM / Drift | `vProt` Energy |
|---|---|---:|---|---|---:|---:|---|---:|
| **A100 (sm_80)** | `10/10` | `1.31 GPU-hr` | **`10,080`** (`128.0 des/min`) | `4,880` | **`2.07×`** | `13.54 ms` | `5456 MiB` (`0.00` MiB/m) | `0.17 kJ/des` |
| **L40S (sm_89)** | `10/10` | `1.12 GPU-hr` | **`10,080`** (`150.4 des/min`) | `6,928` | **`1.45×`** | `11.79 ms` | `5305 MiB` (`-0.00` MiB/m) | `0.13 kJ/des` |
| **H200 (sm_90)** | `10/10` | `0.69 GPU-hr` | **`10,080`** (`245.1 des/min`) | `5,552` | **`1.82×`** | `6.51 ms` | `5648 MiB` (`0.00` MiB/m) | `0.12 kJ/des` |
| **RTX PRO 6000 (sm_120)** | `10/10` | `0.82 GPU-hr` | **`10,080`** (`204.0 des/min`) | `7,488` | **`1.35×`** | `8.61 ms` | `5530 MiB` (`0.00` MiB/m) | `0.14 kJ/des` |

## 3. RFantibody — 10,000 Flagship (Blackwell) & 1,000/Arch Variable-Length CDR Trajectories (`T=50`, `recycles=10`)

| Architecture | Shards | Total GPU Budget | `vProt` Trajs (p50 / p95) | Upstream Trajs in Same Budget | Iso-Budget Yield | `vProt` Mean pLDDT / i_pAE | `vProt` Peak VRAM / Drift | `vProt` Energy |
|---|---|---:|---|---|---:|---|---|---:|
| **A100 (sm_80)** | `20/20` | `7.83 GPU-hr` | **`1,000`** (`28.04s` / `30.10s`) | `310` (p50 `86.4s`) | **`3.23×`** | `0.8967` / `19.29` | `5506 MiB` (`-1.09` MiB/m) | `8.57 kJ/traj` |
| **L40S (sm_89)** | `20/20` | `6.82 GPU-hr` | **`1,000`** (`24.57s` / `25.31s`) | `342` (p50 `68.2s`) | **`2.92×`** | `0.8966` / `19.28` | `5337 MiB` (`-0.12` MiB/m) | `8.23 kJ/traj` |
| **H200 (sm_90)** | `20/20` | `4.72 GPU-hr` | **`1,000`** (`16.71s` / `18.16s`) | `356` (p50 `46.0s`) | **`2.81×`** | `0.8967` / `19.29` | `5478 MiB` (`-0.17` MiB/m) | `6.86 kJ/traj` |
| **RTX PRO 6000 (sm_120)** | `50/50` | `42.87 GPU-hr` | **`10,000`** (`15.40s` / `15.77s`) | Unsupported (`cu118` / `sm_120`) | ∞ (native only) | `0.8972` / `18.51` | `5360 MiB` (`-0.01` MiB/m) | `6.73 kJ/traj` |

## 4. Germinal — 100 Full 105-Step Antibody Hallucination Trajectories (All 4 Architectures)

| Architecture | Shards | Total GPU Budget | `vProt` E2E Trajs (p50) | Upstream JAX Trajs (Steps) in Same Budget | Iso-Budget Yield | `vProt` AbMPNN / Relax HTTP | `vProt` Mean pLDDT / iPTM / pDockQ2 | Zero-Clash | `vProt` Energy |
|---|---|---:|---|---|---:|---|---|---:|---:|
| **A100 (sm_80)** | `10/10` | `2.92 GPU-hr` | **`100`** (`103.7s`) | `37` (`4,154` steps) | **`2.70×`** (`2.53×` steps) | `30.6 ms` / `1613.9 ms` | `0.825` / `0.670` / `0.011` | `88%` | `28.46 kJ/traj` |
| **L40S (sm_89)** | `10/10` | `2.91 GPU-hr` | **`100`** (`134.1s`) | `32` (`3,906` steps) | **`3.12×`** (`2.69×` steps) | `21.3 ms` / `1066.3 ms` | `0.835` / `0.679` / `0.011` | `85%` | `33.78 kJ/traj` |
| **H200 (sm_90)** | `10/10` | `1.41 GPU-hr` | **`100`** (`46.8s`) | `40` (`4,661` steps) | **`2.50×`** (`2.25×` steps) | `27.8 ms` / `871.8 ms` | `0.825` / `0.662` / `0.011` | `82%` | `21.65 kJ/traj` |
| **RTX PRO 6000 (sm_120)** | `10/10` | `1.48 GPU-hr` | **`100`** (`50.8s`) | `29` (`3,494` steps) | **`3.45×`** (`3.01×` steps) | `16.1 ms` / `854.1 ms` | `0.829` / `0.670` / `0.011` | `83%` | `23.67 kJ/traj` |

## 5. Multi-Model `vprot serve` Sustained Soak (`1,000` Requests) vs Equal-Budget Cold CLI

| Architecture | GPU Budget | `vProt serve` Reqs (req/s) | Cold CLI Reqs in Same Budget | Speedup | Max Coalesced | p50 MPNN / AbMPNN / BoltzIF / Relax (ms) | VMM Trim |
|---|---:|---|---:|---:|---:|---|---:|
| **A100 (sm_80)** | `56.7 s` | **`1,000`** (`17.6 req/s`) | `128` | **`7.81×`** | `8/8` | `333.8 / 29.4 / 21.7 / 138.4` | `596.0 MiB` |
| **L40S (sm_89)** | `39.7 s` | **`1,000`** (`25.2 req/s`) | `117` | **`8.55×`** | `8/8` | `198.6 / 18.9 / 14.7 / 98.5` | `596.0 MiB` |
| **H200 (sm_90)** | `57.3 s` | **`1,000`** (`17.4 req/s`) | `74` | **`13.51×`** | `8/8` | `458.3 / 29.9 / 27.1 / 100.5` | `596.0 MiB` |
| **RTX PRO 6000 (sm_120)** | `37.5 s` | **`1,000`** (`26.7 req/s`) | `120` | **`8.33×`** | `8/8` | `177.2 / 14.9 / 11.8 / 110.2` | `596.0 MiB` |

## 6. Cross-Architecture Scaling & Long-Horizon Telemetry

![Cross-Architecture Throughput & Energy Scaling](assets/long_horizon_arch_scaling.png)

![Long-Horizon NVML VRAM & Cross-Length GraphPool Telemetry](assets/long_horizon_telemetry_vram_latency.png)

## 7. High-Throughput End-to-End Oracle Parity (`23/23` Shards, `L40S sm_89`)

Full statistical parity analysis comparing **`vProt v0.2`** against **upstream reference oracles** end-to-end across all three generative binder-design pipelines is documented in [ORACLE_PARITY_REPORT.md](ORACLE_PARITY_REPORT.md):

| Pipeline | Paired Sample Size | Headline Parity Result |
|---|---|---|
| **RFantibody** (`RFdiff → MPNN → RF2_Ab`) | `N=100` shared-BB + `300 vs 300` E2E | Shared-BB `--fast` vs `--exact`: `100.00%` CDR ID, `|ΔpLDDT|=0.00010`, `0.134 Å` RMSD; E2E binder hit rate (`i_pAE < 10`): **`2.33% (7/300)` vs `2.33% (7/300)`** |
| **BoltzGen-1 + BoltzIF + `cf-af2`** | `256 vs 256` 500-step + `128 vs 128` refolds | Cyclic closure `3.807` vs `3.807 Å` (`MWU p=0.657`), `0%` vs `0%` clashes, BoltzIF entropy `3.186` vs `3.200` (`KS p=0.174`), `cf-af2` `pLDDT` (`p=0.526`) / `ipTM` (`p=0.965`) / complex `scRMSD` (`p=0.526`) |
| **Germinal** (Fixed-Framework VHH, 105-step) | `50 vs 50` seed-matched + blind refold/relax | Hallucination `ipTM` p50 `0.7499` vs `0.7495` (`MWU p=0.161`); blind-refold `pDockQ2` **`0.0107` vs `0.0107`** (`KS p=0.967, MWU p=0.978`), `ipTM` (`p=0.272`), H-bonds (`p=0.912`), zero-clash `78%` vs `68%` |

![High-Throughput End-to-End Oracle Parity](assets/long_horizon_oracle_parity.png)

