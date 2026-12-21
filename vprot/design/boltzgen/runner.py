"""Python wrappers for native C++/CUDA BoltzGen-1, BoltzIF, and cf-af3 binaries."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from vprot.design.rfantibody.runner import find_native_binary, run_native_binary


def find_colabfold_cuda_binary(name: str) -> Path | None:
    """Locate a built colabfold-cuda (or colabfold-metal on macOS) executable (`cf-af3`, `af3-featurise`, etc.)."""
    env_dirs = [
        os.environ.get("VPROT_COLABFOLD_METAL_DIR") if sys.platform == "darwin" else None,
        os.environ.get("VPROT_COLABFOLD_CUDA_DIR"),
        os.environ.get("CUDESIGN_COLABFOLD_CUDA_DIR"),
    ]
    for env_dir in env_dirs:
        if not env_dir:
            continue
        for rel in (Path(name), Path("cpp/featurise") / name):
            cand = Path(env_dir) / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

    repo_root = Path(__file__).resolve().parents[3]
    subdirs = ("colabfold-metal", "colabfold-cuda") if sys.platform == "darwin" else ("colabfold-cuda", "colabfold-metal")
    candidates: list[Path] = []
    for sub in subdirs:
        candidates.extend(
            [
                repo_root / "third_party" / sub / name,
                repo_root / "third_party" / sub / "cpp" / "featurise" / name,
            ]
        )
    candidates.append(repo_root / "build" / name)
    for sub in subdirs:
        candidates.extend(
            [
                Path.cwd() / "third_party" / sub / name,
                Path.cwd() / "third_party" / sub / "cpp" / "featurise" / name,
            ]
        )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    which = shutil.which(name)
    return Path(which) if which else None


def list_boltzgen_binaries() -> dict[str, Path | None]:
    """Return paths to Phase 2 native binaries (or None if not yet built)."""
    return {
        "vprot-boltzif": find_native_binary("vprot-boltzif"),
        "vprot-boltzgen": find_native_binary("vprot-boltzgen"),
        "vprot-mpnn": find_native_binary("vprot-mpnn"),
        "cf-af3": find_colabfold_cuda_binary("cf-af3"),
        "af3-featurise": find_colabfold_cuda_binary("af3-featurise"),
    }


def run_boltzif(args: list[str], check: bool = False) -> int:
    """Run native CUDA BoltzIF (`vprot-boltzif`) with forwarded CLI arguments."""
    return run_native_binary("vprot-boltzif", args, check=check)


def run_boltzgen(args: list[str], check: bool = False) -> int:
    """Run native CUDA BoltzGen-1 (`vprot-boltzgen`) with forwarded CLI arguments."""
    return run_native_binary("vprot-boltzgen", args, check=check)


def run_cf_af3(args: list[str], check: bool = False) -> int:
    """Run native CUDA `cf-af3` (with `--model=boltz2` for Boltz-2 refolding)."""
    bin_path = find_colabfold_cuda_binary("cf-af3")
    if bin_path is None:
        raise FileNotFoundError(
            "Native binary 'cf-af3' not found. Build with "
            "`bash third_party/colabfold-cuda/build.sh af3` or set CUDESIGN_COLABFOLD_CUDA_DIR."
        )
    from vprot.runtime import native_library_env

    proc = subprocess.run([str(bin_path), *args], check=check, env=native_library_env())
    return int(proc.returncode)
