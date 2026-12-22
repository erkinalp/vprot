# vProt-Germinal, vProt-Germinal-Multi & vProt-Relax

100% PyRosetta-free single- and multi-target antibody hallucination (`_core` AF2-Multimer + AbLM + PCGrad/MGDA) → multi-state `vprot-abmpnn` → blind `vprot-af2` / `vprot-boltz2` co-folding → native GPU Amber99SB `vprot-relax` + pure-NumPy/SciPy interface biophysical filtering.

## 1. Setup Weights

```bash
vprot weights setup --engine vprot-germinal
```

Or pack the upstream `abmpnn.pkl` checkpoint manually:

```bash
python vprot/design/mpnn/pack_weights.py \
  --ckpt third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl \
  --out weights/germinal/abmpnn.cudw
```

## 2. Single-Target & Multi-Target Antibody Design

```bash
# Single-target vProt-Germinal (VHH -> PD-L1)
vprot run --engine vprot-germinal \
  --target third_party/germinal/pdbs/pdl1.pdb \
  --framework third_party/germinal/pdbs/nb.pdb \
  --hotspots A56 --preset vhh --num-designs 2 --out-dir out_germinal

# Multi-target vProt-Germinal-Multi (scFv -> EGFR WT + Mutant, PCGrad + multi-state vprot-abmpnn)
vprot run --engine vprot-germinal-multi \
  --targets third_party/germinal-multi/pdbs/egfr_diii.pdb third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb \
  --framework third_party/germinal-multi/pdbs/scfv.pdb \
  --hotspots A43,A98,A133 --preset scfv --multi-grad-merge pcgrad --num-designs 2 --out-dir out_gmulti
```

## 3. Standalone GPU Amber99SB Relaxation (`vprot-relax`)

Zero PyRosetta or OpenMM runtime dependencies — runs natively on NVIDIA CUDA (`~93 ms` warm GPU) and Apple Silicon Metal (`~256 ms` warm):

```bash
vprot relax --pdb complex.pdb --out complex_relaxed.pdb --score --amber-de
```

See [Germinal Benchmarks](../GERMINAL_BENCHMARK.md) for strict FP32 parity gates and paired JAX speedups.
