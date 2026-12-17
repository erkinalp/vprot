"""Command-line entry point for cuDesign."""
from __future__ import annotations

import argparse
import sys

from cudesign import __version__
from cudesign.rfantibody.runner import list_available_binaries, run_native_binary
from cudesign.runtime import detect_gpus


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Direct passthrough so `--help` and native flags reach CUDA executables unmodified
    if raw and raw[0] == "mpnn":
        return run_native_binary("cudesign-mpnn", raw[1:])
    if len(raw) >= 2 and raw[0] == "rfantibody" and raw[1] in ("run", "rfdiff", "rf2"):
        mapping = {
            "run": "cudesign-rfab",
            "rfdiff": "cudesign-rfdiff",
            "rf2": "cudesign-rf2",
        }
        return run_native_binary(mapping[raw[1]], raw[2:])

    ap = argparse.ArgumentParser(
        prog="cudesign",
        description="Native C++/CUDA engines for biomolecular and antibody binder design.",
    )
    ap.add_argument("--version", action="version", version=f"cuDesign {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("info", help="Print detected GPUs and available native CUDA binaries")

    p_mpnn = sub.add_parser("mpnn", help="Run native CUDA ProteinMPNN (cudesign-mpnn)")
    p_mpnn.add_argument("extra", nargs=argparse.REMAINDER)

    p_rfab = sub.add_parser("rfantibody", help="Run zero-DGL native CUDA RFantibody engines")
    rfab_sub = p_rfab.add_subparsers(dest="rfab_cmd")
    for sub_name, desc in (
        ("run", "Resident 3-stage pipeline (cudesign-rfab)"),
        ("rfdiff", "Zero-DGL RFdiffusion_Ab backbone denoiser (cudesign-rfdiff)"),
        ("rf2", "Zero-DGL RF2_Ab structure predictor (cudesign-rf2)"),
    ):
        sp = rfab_sub.add_parser(sub_name, help=desc)
        sp.add_argument("extra", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)
    if args.cmd == "info" or args.cmd is None:
        gpus = detect_gpus()
        print(f"cuDesign {__version__}")
        if gpus:
            for idx, g in enumerate(gpus):
                print(
                    f"  GPU {idx}: {g.name} (sm_{g.compute_cap.replace('.', '')}, "
                    f"{g.memory_mib} MiB, driver {g.driver_version})"
                )
        else:
            print("  GPUs: none detected (CPU host)")
        bins = list_available_binaries()
        found = [k for k, v in bins.items() if v is not None]
        print(f"  Native CUDA binaries: {', '.join(found) if found else 'none built yet'}")
        print("  Engines: rfantibody (Phase 1 ready), mpnn (ready), boltzgen (Phase 2 planned)")
        return 0

    if args.cmd == "mpnn":
        return run_native_binary("cudesign-mpnn", list(args.extra))

    if args.cmd == "rfantibody":
        mapping = {
            "run": "cudesign-rfab",
            "rfdiff": "cudesign-rfdiff",
            "rf2": "cudesign-rf2",
        }
        if args.rfab_cmd not in mapping:
            p_rfab.print_help()
            return 1
        return run_native_binary(mapping[args.rfab_cmd], list(args.extra))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
