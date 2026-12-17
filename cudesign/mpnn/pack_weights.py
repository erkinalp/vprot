"""Pack ProteinMPNN PyTorch checkpoint (.pt) into flat 16B-aligned CUDW binary slab."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict

import numpy as np


def write_cudw(tensors: Dict[str, np.ndarray], out_path: Path) -> None:
    """Write a dict of contiguous float32/int32 numpy arrays to CUDW v1 format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dtype_map = {
        np.dtype(np.float32): 0,
        np.dtype(np.int32): 3,
        np.dtype(np.int64): 4,
    }

    names = sorted(tensors.keys())
    offsets = []
    cur = 0
    arrs = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        if arr.dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype {arr.dtype} for tensor {name}")
        cur = (cur + 255) & ~255  # 256-byte align each tensor in GPU slab
        offsets.append(cur)
        cur += arr.nbytes
        arrs.append(arr)

    header = bytearray()
    header += b"CUDW"
    header += struct.pack("<III", 1, len(names), 0)
    for name, arr, off in zip(names, arrs, offsets):
        nb = name.encode("utf-8")
        header += struct.pack("<I", len(nb))
        header += nb
        header += struct.pack("<I", arr.ndim)
        for s in arr.shape:
            header += struct.pack("<q", int(s))
        header += struct.pack("<IQQ", dtype_map[arr.dtype], off, arr.nbytes)

    # Reserve 8 bytes for data_offset, then pad to 256B boundary
    data_offset = (len(header) + 8 + 255) & ~255
    header += struct.pack("<Q", data_offset)
    header += b"\x00" * (data_offset - len(header))

    with open(out_path, "wb") as f:
        f.write(header)
        pos = 0
        for arr, off in zip(arrs, offsets):
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(arr.tobytes())
            pos = off + arr.nbytes

    print(f"Wrote {len(names)} tensors ({cur / 1e6:.2f} MB slab) -> {out_path}")


def pack_proteinmpnn(ckpt_path: Path, out_path: Path) -> None:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    tensors = {}
    for k, v in sd.items():
        tensors[k] = v.detach().cpu().to(torch.float32).numpy()
    write_cudw(tensors, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Pack ProteinMPNN .pt checkpoint into CUDW format.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pack_proteinmpnn(args.ckpt, args.out)


if __name__ == "__main__":
    main()
