#!/usr/bin/env python3
"""
Pack upstream BoltzGen / BoltzIF PyTorch Lightning checkpoints (.ckpt)
into 256-byte-aligned flat FP32 CUDW weight slabs for native C++/CUDA execution.

Supports:
  - boltzgen1_ifold.ckpt   (BoltzIF all-atom inverse folding, ~3.05M params -> ~12 MB CUDW)
  - boltzgen1_diverse.ckpt (BoltzGen-1 design model, ~496.5M params -> ~1.99 GB CUDW)
  - boltzgen1_adherence.ckpt
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from vprot.design.mpnn.pack_weights import write_cudw


class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _SafeUnpickler(pickle.Unpickler):
    """Allow loading .ckpt state_dict even without boltzgen installed in active venv."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except Exception:
            return _Stub


class _SafePickleMod:
    Unpickler = _SafeUnpickler

    @staticmethod
    def load(f, **kwargs):
        return _SafeUnpickler(f).load()


def pack_boltzgen_checkpoint(ckpt_path: Path, out_path: Path, meta_out: Path | None = None) -> None:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_SafePickleMod)

    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    hp = ckpt.get("hyper_parameters", {})

    tensors: dict[str, np.ndarray] = {}
    skipped_scalar = 0
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        # Skip PyTorch BatchNorm num_batches_tracked scalar counters
        if k.endswith(".num_batches_tracked"):
            skipped_scalar += 1
            continue
        arr = v.detach().cpu().contiguous()
        if arr.dtype in (torch.float16, torch.bfloat16, torch.float64):
            arr = arr.float()
        elif arr.dtype == torch.int64:
            if arr.numel() > 0:
                mn = int(arr.min().item())
                mx = int(arr.max().item())
                if mn < -(1 << 31) or mx > (1 << 31) - 1:
                    raise OverflowError(f"Tensor {k} int64 range [{mn}, {mx}] exceeds int32")
            arr = arr.int()
        elif arr.dtype == torch.bool:
            arr = arr.to(torch.uint8)
        elif arr.dtype not in (torch.float32, torch.int32, torch.uint8):
            arr = arr.float()
        tensors[k] = arr.numpy()

    write_cudw(tensors, out_path)

    if meta_out is not None:
        meta = {
            "source_ckpt": ckpt_path.name,
            "num_tensors": len(tensors),
            "skipped_counters": skipped_scalar,
            "total_params": int(sum(a.size for a in tensors.values())),
            "hyper_parameters": {
                k: v for k, v in hp.items()
                if isinstance(v, (bool, int, float, str, list, dict, type(None)))
            },
        }
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(meta, indent=2, default=str))
        print(f"Wrote metadata -> {meta_out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack BoltzGen / BoltzIF .ckpt -> CUDW flat GPU slab")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=None)
    args = ap.parse_args()
    pack_boltzgen_checkpoint(args.ckpt, args.out, args.meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
