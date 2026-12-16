"""CUDA runtime detection and environment helpers for cuDesign."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    name: str
    compute_cap: str
    memory_mib: int
    driver_version: str


def detect_gpus() -> list[GpuInfo]:
    """Query local NVIDIA GPUs via nvidia-smi without importing torch/jax."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return []
    out: list[GpuInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                mem = int(float(parts[2]))
            except ValueError:
                mem = 0
            out.append(GpuInfo(name=parts[0], compute_cap=parts[1], memory_mib=mem, driver_version=parts[3]))
    return out


def default_cache_dir() -> str:
    return os.environ.get("CUDESIGN_CACHE_DIR", os.path.abspath("weights"))
