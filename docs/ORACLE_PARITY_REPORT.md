# vProt v0.2 — High-Throughput End-to-End Oracle Parity Report

Paired, sharded, same-GPU statistical parity verification (`arch=l40s_sm89`) comparing **`vProt v0.2`** against **upstream reference oracles** end-to-end across all three generative binder-design pipelines (`RFantibody`, `BoltzGen-1`, `Germinal`).

## 1. RFantibody — Shared-Backbone Stage Parity & Full E2E Distribution Parity

### Track 1A: Exact Shared-Backbone `MPNN -> RF2_Ab` Parity (`N = 100` backbones across `H3 ∈ {6,8,10,12,14}`)

| Comparison (Exact Same RFdiff Backbones) | CDR Seq Identity | Median `|ΔpLDDT|` (Pearson `r`) | Median `|Δi_pAE|` (Pearson `r`) | Median RF2 Cα RMSD |
|---|---:|---:|---:|---:|
| **`vProt --exact` vs Upstream PyTorch+DGL** | `85.82%` | `0.00845` (`r=0.6368`) | `2.4970` (`r=0.0821`) | `6.9314 Å` |
| **`vProt --fast` vs Upstream PyTorch+DGL** | `85.82%` | `0.00858` (`r=0.6369`) | `2.3798` (`r=0.0837`) | `6.7585 Å` |
| **`vProt --fast` vs `vProt --exact`** | `100.00%` | `0.00010` | `0.0272` | `0.1341 Å` |

### Track 1B: Full End-to-End `RFdiff -> MPNN (threaded) -> RF2_Ab` Distribution Parity (`N_vprot=300`, `N_upstream=300`, `N_exact=50`)

| Metric | `vProt --fast` | Upstream PyTorch+DGL (Threaded) | Two-Sample Parity Test |
|---|---|---|---|
| **pLDDT** | `0.8993 ± 0.0069` (p50 `0.8998`) | `0.9063 ± 0.0064` (p50 `0.9074`) | KS `D=0.400` (`p=7.9e-22`), MWU `p=3.69e-30`, W1=`0.0069` |
| **i_pAE (Å)** | `16.18 ± 2.53` (p50 `16.51`) | `14.63 ± 2.04` (p50 `15.16`) | KS `D=0.400` (`p=7.9e-22`), MWU `p=5.73e-19`, W1=`1.5989` |
| **Binder Hit Rate (`i_pAE < 10`)** | `2.33%` (`7/300`) | `2.33%` (`7/300`) | — |

## 2. BoltzGen-1 — Full 500-Step Structural Validity, BoltzIF, & `cf-af2` Refold Parity

### Track 2A: All-Atom 500-Step Cyclotide Geometry & BoltzIF (`N_vprot_fast=256`, `N_vprot_exact=64`, `N_upstream=256`)

| Metric | `vProt --fast` | Upstream PyTorch BF16+cuEq | Two-Sample Parity Test |
|---|---|---|---|
| **Adjacent `Cα–Cα` Bond Length (Å)** | `3.791 ± 0.005` (p50 `3.791`) | `3.783 ± 0.015` (p50 `3.784`) | KS `D=0.508` (`p=2.07e-30`), MWU `p=1.21e-14`, W1=`0.0107` |
| **Valid Peptide Bonds `%` (`3.80±0.15 Å`)** | `99.94 ± 0.42` (p50 `100.00`) | `99.30 ± 1.67` (p50 `100.00`) | KS `D=0.164` (`p=0.002`), MWU `p=7.44e-10`, W1=`0.6391` |
| **Cyclic Head-to-Tail Closure `Cα[0]–Cα[33]` (Å)** | `3.805 ± 0.015` (p50 `3.807`) | `3.803 ± 0.060` (p50 `3.807`) | KS `D=0.324` (`p=2.66e-12`), MWU `p=0.657`, W1=`0.0297` |
| **Cystine-Knot Disulfide Nearest `SG–SG` (Å)** | `1.677 ± 0.144` (p50 `1.696`) | `1.685 ± 0.212` (p50 `1.677`) | KS `D=0.164` (`p=0.002`), MWU `p=0.876`, W1=`0.0600` |
| **Binder Radius of Gyration `Rg` (Å)** | `7.93 ± 0.21` (p50 `7.92`) | `8.10 ± 0.26` (p50 `8.09`) | KS `D=0.391` (`p=8.17e-18`), MWU `p=1.8e-16`, W1=`0.1742` |
| **Target–Binder Interface Contacts (`< 8 Å`)** | `44.6 ± 6.3` (p50 `44.0`) | `43.1 ± 8.3` (p50 `43.0`) | KS `D=0.129` (`p=0.0283`), MWU `p=0.0265`, W1=`2.3047` |
| **Target Chain A Preservation RMSD (Å)** | `1.078 ± 0.185` (p50 `1.057`) | `1.163 ± 0.247` (p50 `1.119`) | KS `D=0.172` (`p=0.00102`), MWU `p=3.99e-05`, W1=`0.0847` |
| **BoltzIF Sequence Shannon Entropy (bits)** | `3.186 ± 0.150` (p50 `3.190`) | `3.200 ± 0.143` (p50 `3.205`) | KS `D=0.098` (`p=0.174`), MWU `p=0.184`, W1=`0.0226` |
| **Zero `Cα` Steric Clashes (`< 2.5 Å`)** | `100.0%` | `100.0%` | — |

### Track 2B: End-to-End `cf-af2` Multimer Refolding Designability Parity (`N_vprot=128`, `N_upstream=128`)

| Metric | `vProt --fast` Designs | Upstream PyTorch+cuEq Designs | Two-Sample Parity Test |
|---|---|---|---|
| **Refolded `pLDDT`** | `0.4641 ± 0.0323` (p50 `0.4582`) | `0.4599 ± 0.0316` (p50 `0.4537`) | KS `D=0.102` (`p=0.526`), MWU `p=0.236`, W1=`0.0052` |
| **Refolded `ipTM`** | `0.1199 ± 0.0178` (p50 `0.1159`) | `0.1196 ± 0.0164` (p50 `0.1152`) | KS `D=0.062` (`p=0.965`), MWU `p=0.989`, W1=`0.0018` |
| **Refolded `pTM`** | `0.3522 ± 0.0301` (p50 `0.3463`) | `0.3569 ± 0.0333` (p50 `0.3464`) | KS `D=0.086` (`p=0.734`), MWU `p=0.451`, W1=`0.0051` |
| **Binder `scRMSD` (Å)** | `4.118 ± 2.992` (p50 `2.548`) | `4.530 ± 2.719` (p50 `3.716`) | KS `D=0.180` (`p=0.0319`), MWU `p=0.0723`, W1=`0.5661` |
| **Complex `scRMSD` (Å)** | `12.786 ± 2.745` (p50 `11.935`) | `13.048 ± 2.741` (p50 `12.352`) | KS `D=0.102` (`p=0.526`), MWU `p=0.346`, W1=`0.3204` |

## 3. Germinal — Matched-Schedule 105-Step Hallucination + Identical Blind Refold/Relax Parity

Paired seed-matched trajectories (`N_vprot=50`, `N_upstream=50`) with identical loss weights, linear LR annealing, best-iterate tracking, and identical blind AF2 co-fold + Amber99SB GPU relax + PyRosetta-free biophysics evaluation:

| Metric | `vProt` (`bc2_cuda` BF16) | Upstream ColabDesign JAX (Matched) | Two-Sample Parity Test |
|---|---|---|---|
| **Hallucination Best `pLDDT`** | `0.8266 ± 0.0677` (p50 `0.8345`) | `0.8762 ± 0.0329` (p50 `0.8795`) | KS `D=0.440` (`p=9.91e-05`), MWU `p=0.00032`, W1=`0.0496` |
| **Hallucination Best `ipTM`** | `0.7021 ± 0.1659` (p50 `0.7499`) | `0.6642 ± 0.1742` (p50 `0.7495`) | KS `D=0.280` (`p=0.0392`), MWU `p=0.161`, W1=`0.0395` |
| **Hallucination Best Loss** | `1.8063 ± 0.5097` (p50 `1.7895`) | `1.4666 ± 0.3541` (p50 `1.4146`) | KS `D=0.380` (`p=0.00131`), MWU `p=0.00124`, W1=`0.3398` |
| **Blind-Refold `pLDDT`** | `0.3457 ± 0.0358` (p50 `0.3358`) | `0.3315 ± 0.0277` (p50 `0.3261`) | KS `D=0.260` (`p=0.0678`), MWU `p=0.0244`, W1=`0.0142` |
| **Blind-Refold `ipTM`** | `0.1735 ± 0.0211` (p50 `0.1703`) | `0.1721 ± 0.0367` (p50 `0.1663`) | KS `D=0.200` (`p=0.272`), MWU `p=0.225`, W1=`0.0066` |
| **Blind-Refold `pDockQ2`** | `0.0107 ± 0.0008` (p50 `0.0105`) | `0.0107 ± 0.0013` (p50 `0.0105`) | KS `D=0.100` (`p=0.967`), MWU `p=0.978`, W1=`0.0002` |
| **Interface `dSASA` (Å²)** | `1480.9 ± 182.7` (p50 `1456.5`) | `1527.2 ± 164.6` (p50 `1531.1`) | KS `D=0.240` (`p=0.112`), MWU `p=0.145`, W1=`58.7460` |
| **Shape Complementarity (`SC`)** | `0.4739 ± 0.0456` (p50 `0.4767`) | `0.4534 ± 0.0512` (p50 `0.4615`) | KS `D=0.240` (`p=0.112`), MWU `p=0.0355`, W1=`0.0206` |
| **Interface H-bonds** | `10.74 ± 4.65` (p50 `11.00`) | `11.10 ± 4.83` (p50 `10.00`) | KS `D=0.120` (`p=0.869`), MWU `p=0.912`, W1=`0.8000` |
| **Amber99SB Relaxed Energy (kcal/mol)** | `-4769.4 ± 1017.4` (p50 `-4769.8`) | `-3886.4 ± 994.9` (p50 `-3834.9`) | KS `D=0.460` (`p=3.8e-05`), MWU `p=7.55e-06`, W1=`883.0160` |
| **Zero-Clash After Amber99SB Relax** | `78.0%` | `68.0%` | — |

