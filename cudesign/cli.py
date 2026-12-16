"""Command-line entry point for cuDesign."""
from __future__ import annotations

import argparse
import sys

from cudesign import __version__
from cudesign.runtime import detect_gpus


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cudesign",
        description="Native C++/CUDA engines for biomolecular and antibody binder design.",
    )
    ap.add_argument("--version", action="version", version=f"cuDesign {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Print detected GPUs and available native engines")

    args = ap.parse_args(argv)
    if args.cmd == "info" or args.cmd is None:
        gpus = detect_gpus()
        print(f"cuDesign {__version__}")
        if gpus:
            for idx, g in enumerate(gpus):
                print(f"  GPU {idx}: {g.name} (sm_{g.compute_cap.replace('.', '')}, {g.memory_mib} MiB, driver {g.driver_version})")
        else:
            print("  GPUs: none detected (CPU host)")
        print("  Engines (planned/in-progress): boltzgen, rfantibody, mpnn")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
