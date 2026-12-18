"""Pack ProteinMPNN / SolubleMPNN / AbMPNN checkpoints (.pt or ColabDesign .pkl) into CUDW binary slab."""
from __future__ import annotations

import argparse
import pickle
import re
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


def _convert_haiku_abmpnn_pkl(sd: dict) -> Dict[str, np.ndarray]:
    """Convert ColabDesign/Haiku ProteinMPNN/AbMPNN parameter tree to PyTorch ProteinMPNN tensor names."""
    tensors: Dict[str, np.ndarray] = {}

    def _arr(val: object, transpose_2d: bool = False) -> np.ndarray:
        a = np.asarray(val, dtype=np.float32)
        if transpose_2d and a.ndim == 2:
            a = np.ascontiguousarray(a.T)
        return np.ascontiguousarray(a)

    for mod_path, params in sd.items():
        if not isinstance(params, dict):
            continue
        if mod_path.endswith("positional_encodings/~/embedding_linear"):
            tensors["features.embeddings.linear.weight"] = _arr(params["w"], transpose_2d=True)
            tensors["features.embeddings.linear.bias"] = _arr(params["b"])
        elif mod_path.endswith("edge_embedding"):
            tensors["features.edge_embedding.weight"] = _arr(params["w"], transpose_2d=True)
        elif mod_path.endswith("norm_edges"):
            tensors["features.norm_edges.weight"] = _arr(params["scale"])
            tensors["features.norm_edges.bias"] = _arr(params["offset"])
        elif mod_path.endswith("/~/W_e"):
            tensors["W_e.weight"] = _arr(params["w"], transpose_2d=True)
            tensors["W_e.bias"] = _arr(params["b"])
        elif mod_path.endswith("/~/embed_token"):
            # Embedding lookup table is already [21, 128]
            tensors["W_s.weight"] = _arr(params["W_s"], transpose_2d=False)
        elif mod_path.endswith("/~/W_out"):
            tensors["W_out.weight"] = _arr(params["w"], transpose_2d=True)
            tensors["W_out.bias"] = _arr(params["b"])
        else:
            m_enc = re.search(r"enc(\d+)_(norm\d+|W\d+|dense_W_in|dense_W_out)$", mod_path)
            m_dec = re.search(r"dec(\d+)_(norm\d+|W\d+|dense_W_in|dense_W_out)$", mod_path)
            if m_enc or m_dec:
                kind = "encoder_layers" if m_enc else "decoder_layers"
                m = m_enc or m_dec
                assert m is not None
                layer_idx, sub = m.group(1), m.group(2)
                prefix = f"{kind}.{layer_idx}."
                if sub.startswith("norm"):
                    tensors[f"{prefix}{sub}.weight"] = _arr(params["scale"])
                    tensors[f"{prefix}{sub}.bias"] = _arr(params["offset"])
                elif sub == "dense_W_in":
                    tensors[f"{prefix}dense.W_in.weight"] = _arr(params["w"], transpose_2d=True)
                    tensors[f"{prefix}dense.W_in.bias"] = _arr(params["b"])
                elif sub == "dense_W_out":
                    tensors[f"{prefix}dense.W_out.weight"] = _arr(params["w"], transpose_2d=True)
                    tensors[f"{prefix}dense.W_out.bias"] = _arr(params["b"])
                else:
                    tensors[f"{prefix}{sub}.weight"] = _arr(params["w"], transpose_2d=True)
                    tensors[f"{prefix}{sub}.bias"] = _arr(params["b"])

    if len(tensors) != 118:
        raise ValueError(f"Expected 118 ProteinMPNN tensors from Haiku .pkl, got {len(tensors)}")
    return tensors


def pack_proteinmpnn(ckpt_path: Path, out_path: Path) -> None:
    if ckpt_path.suffix.lower() in (".pkl", ".pickle"):
        with ckpt_path.open("rb") as fh:
            ckpt = pickle.load(fh)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        tensors = _convert_haiku_abmpnn_pkl(sd)
        write_cudw(tensors, out_path)
        return

    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    tensors = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            tensors[k] = t.to(torch.float32).numpy()
        elif t.dtype in (torch.int32, torch.int64):
            tensors[k] = t.numpy()
    write_cudw(tensors, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Pack ProteinMPNN/AbMPNN .pt or .pkl checkpoint into CUDW format.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pack_proteinmpnn(args.ckpt, args.out)


if __name__ == "__main__":
    main()
