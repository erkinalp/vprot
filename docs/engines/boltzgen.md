# vProt-BoltzGen, vProt-BoltzIF & vProt-Boltz2 Refolding

Native GPU all-atom binder generation combining a recycled 64-block Pairformer, 24-layer batched all-atom EDM denoiser (`vprot-boltzgen`), all-atom inverse folding (`vprot-boltzif`), and resident Boltz-2 refolding (`cf-af3 --model=boltz2`).

## 1. Setup Weights

```bash
vprot weights setup --engine vprot-boltzgen
```

Or pack checkpoints manually:

```bash
python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_ifold.ckpt --out weights/boltzgen/boltzgen1_ifold.cudw
python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_diverse.ckpt --out weights/boltzgen/boltzgen1_diverse.cudw
python vprot/design/mpnn/pack_weights.py --ckpt weights/boltzgen/solublempnn_v_48_020.pt --out weights/boltzgen/solublempnn_v48_020.cudw
```

Build `cf-af3` for optional resident Boltz-2 refolding:

```bash
# NVIDIA CUDA (adjust --archs for your GPU)
bash third_party/colabfold-cuda/build.sh af3 --archs="80 89 90 120"

# Apple Silicon Metal
bash third_party/colabfold-metal/build.sh
```

## 2. Run via Unified Hub or Native Binaries

```bash
# Unified Hub
vprot run --engine vprot-boltzgen --fixture fixtures/boltzgen_3ivq \
  --num-designs 4 --batch-size 4 --seqs-per-design 4 --out-dir out_bg

# Strict IEEE FP32 oracle verification & batched EDM benchmarks
python tests/boltzif_oracle.py --bench
python tests/boltzgen_oracle.py --recycles 3 --sigma 16.0 --bench
./build/vprot-boltzgen bench --weights weights/boltzgen/boltzgen1_diverse.cudw \
  --fixture fixtures/boltzgen_3ivq --M 1600 --N 176 --recycles 3 --steps 50 --batch-size 16

# End-to-end BoltzGen -> BoltzIF -> optional Boltz-2 refolding
vprot boltzgen run-all \
  --weights weights/boltzgen/boltzgen1_diverse.cudw \
  --if-weights weights/boltzgen/boltzgen1_ifold.cudw \
  --fixture fixtures/boltzgen_3ivq --out-dir out_bg \
  --M 1600 --N 176 --num-designs 4 --batch-size 4 --seqs-per-design 4
```

See [BoltzGen Architecture](../BOLTZGEN_ARCHITECTURE.md) and [BoltzGen Benchmarks](../BOLTZGEN_BENCHMARK.md) for deep dives.
