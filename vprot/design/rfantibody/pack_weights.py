"""Pack RF2_ab.pt and RFdiffusion_Ab.pt checkpoints into flat aligned CUDW slabs + metadata JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vprot.design.mpnn.pack_weights import write_cudw


def inspect_and_pack(ckpt_path: Path, out_cudw: Path, out_meta: Path | None = None, state_key: str = "model_state_dict") -> None:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    print(f"Checkpoint {ckpt_path.name} top-level keys: {list(ckpt.keys())}")
    sd = ckpt[state_key] if state_key in ckpt else ckpt
    tensors: dict[str, np.ndarray] = {}
    shape_map: dict[str, list[int]] = {}
    for k, v in sd.items():
        if torch.is_tensor(v):
            arr = v.detach().cpu().to(torch.float32).numpy()
            tensors[k] = arr
            shape_map[k] = list(arr.shape)
    write_cudw(tensors, out_cudw)
    if out_meta is not None:
        meta = {
            "ckpt": str(ckpt_path),
            "top_keys": list(ckpt.keys()),
            "num_tensors": len(tensors),
            "shapes": shape_map,
        }
        if "config_dict" in ckpt:
            try:
                from omegaconf import OmegaConf
                meta["config_dict"] = OmegaConf.to_container(ckpt["config_dict"], resolve=False)
            except Exception:
                meta["config_dict"] = str(ckpt["config_dict"])
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        out_meta.write_text(json.dumps(meta, indent=2, default=str))
        print(f"Wrote metadata -> {out_meta}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--meta", type=Path, default=None)
    p.add_argument("--state-key", type=str, default="model_state_dict")
    args = p.parse_args()
    inspect_and_pack(args.ckpt, args.out, args.meta, args.state_key)


if __name__ == "__main__":
    main()
