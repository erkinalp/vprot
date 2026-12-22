# vProt-RFantibody & vProt-MPNN

Zero-DGL resident 3-stage antibody/nanobody design (`AbPose` → `RFdiffusion_Ab` → `ProteinMPNN` → `RF2_Ab` → `.qv` Quiver streaming, zero intermediate PDBs) across NVIDIA CUDA and Apple Silicon Metal.

## 1. Setup Weights

Download and pack checkpoints automatically:

```bash
vprot weights setup --engine vprot-rfantibody
```

Or pack existing upstream `.pt` checkpoints manually into 256B-aligned `.cudw` slabs:

```bash
python vprot/design/mpnn/pack_weights.py --ckpt weights/rfantibody/ProteinMPNN_v48_noise_0.2.pt --out weights/rfantibody/proteinmpnn_v48_020.cudw
python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RF2_ab.pt --out weights/rfantibody/rf2_ab.cudw
python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RFdiffusion_Ab.pt --out weights/rfantibody/rfdiffusion_ab.cudw
```

## 2. Run via Unified Hub

```bash
vprot run --engine vprot-rfantibody \
  --target third_party/RFantibody/scripts/examples/example_inputs/rsv_site3.pdb \
  --framework third_party/RFantibody/scripts/examples/example_inputs/h-NbBCII10.pdb \
  --design-loops "H1:7,H2:6,H3:5-13" --hotspots "T305,T456" \
  --num-designs 4 --seqs-per-design 2 --out-dir out_rfab
```

## 3. Standalone Zero-Python Native Binary (`vprot-rfab`)

Default is `--fast` (Tensor Core / MPS micro-kernels); pass `--exact` for strict lossless IEEE FP32 oracle parity:

```bash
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
```

Direct CLI passthrough helpers:

```bash
vprot mpnn --help
vprot rfantibody run --help
vprot rfantibody rfdiff --help
vprot rfantibody rf2 --help
```

See [RFantibody Benchmarks](../RFANTIBODY_BENCHMARK.md) for strict FP32 parity gates and L40S/Blackwell benchmarks.
