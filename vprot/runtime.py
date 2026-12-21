"""GPU runtime detection (CUDA / Apple Silicon Metal) and environment helpers for vProt."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    name: str
    compute_cap: str
    memory_mib: int
    driver_version: str


def _detect_apple_metal_gpu() -> list[GpuInfo]:
    """Detect Apple Silicon Metal GPU and unified memory on macOS arm64."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return []
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        mem_bytes = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except Exception:
        return []
    mem_mib = mem_bytes // (1024 * 1024)
    mac_ver = platform.mac_ver()[0] or "macOS"
    return [GpuInfo(name=brand or "Apple Silicon GPU", compute_cap="metal", memory_mib=mem_mib, driver_version=f"macOS {mac_ver}")]


def detect_gpus() -> list[GpuInfo]:
    """Query local GPUs (NVIDIA via nvidia-smi, or Apple Silicon Metal on macOS arm64)."""
    if shutil.which("nvidia-smi") is None:
        return _detect_apple_metal_gpu()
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
    return os.environ.get("VPROT_CACHE_DIR", os.environ.get("CUDESIGN_CACHE_DIR", os.path.abspath("weights")))


def discover_nvidia_lib_dirs() -> list[str]:
    """Locate pip-installed NVIDIA shared library directories (e.g. nvidia/cublas/lib).

    Allows prebuilt native binaries (`vprot-rfab`, `vprot-boltzgen`, `vprot-mpnn`, etc.)
    to find `libcublas.so.*` / `libcublasLt.so.*` on machines without a system CUDA toolkit.
    """
    import importlib.util
    from pathlib import Path

    dirs: list[str] = []
    seen: set[str] = set()
    for pkg in ("nvidia.cublas", "nvidia.cuda_runtime", "nvidia.cudnn", "nvidia.cusolver", "nvidia.cusparse"):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            lib_dir = Path(loc) / "lib"
            if lib_dir.is_dir():
                s = str(lib_dir)
                if s not in seen:
                    seen.add(s)
                    dirs.append(s)
    return dirs


def native_library_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return process environment with pip-installed NVIDIA lib dirs appended to LD_LIBRARY_PATH."""
    env = dict(os.environ if base_env is None else base_env)
    extra = discover_nvidia_lib_dirs()
    if not extra:
        return env
    cur = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    merged: list[str] = list(cur)
    for d in extra:
        if d not in merged:
            merged.append(d)
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    return env
