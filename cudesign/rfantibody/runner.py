"""Python wrappers for native C++/CUDA RFantibody & ProteinMPNN binaries."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def find_native_binary(name: str) -> Path | None:
    """Locate a built cuDesign native executable (`build/<name>`, env `CUDESIGN_BIN_DIR`, or PATH)."""
    env_dir = os.environ.get("CUDESIGN_BIN_DIR")
    if env_dir:
        cand = Path(env_dir) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    repo_root = Path(__file__).resolve().parents[2]
    for cand in (repo_root / "build" / name, Path.cwd() / "build" / name):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    which = shutil.which(name)
    return Path(which) if which else None


def list_available_binaries() -> dict[str, Path | None]:
    names = (
        "cudesign-mpnn",
        "cudesign-rfdiff",
        "cudesign-rf2",
        "cudesign-rfab",
        "cudesign-test-se3",
        "cudesign-test-vmm",
        "cudesign-boltzif",
        "cudesign-boltzgen",
        "cudesign-relax",
    )
    return {n: find_native_binary(n) for n in names}


def run_native_binary(name: str, args: list[str], check: bool = False) -> int:
    """Execute a native cuDesign CUDA binary with forwarded CLI arguments."""
    bin_path = find_native_binary(name)
    if bin_path is None:
        raise FileNotFoundError(
            f"Native binary '{name}' not found. Build with `cmake -S . -B build && cmake --build build -j` "
            f"or set CUDESIGN_BIN_DIR."
        )
    from cudesign.runtime import native_library_env

    proc = subprocess.run([str(bin_path), *args], check=check, env=native_library_env())
    return int(proc.returncode)
