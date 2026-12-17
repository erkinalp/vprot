"""Command-line entry point for cuDesign."""
from __future__ import annotations

import argparse
import sys

from cudesign import __version__
from cudesign.boltzgen.runner import find_colabfold_cuda_binary, run_cf_af3
from cudesign.rfantibody.runner import list_available_binaries, run_native_binary
from cudesign.runtime import detect_gpus


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Direct passthrough so `--help` and native flags reach CUDA executables unmodified
    if raw and raw[0] == "mpnn":
        return run_native_binary("cudesign-mpnn", raw[1:])
    if raw and raw[0] == "boltzif":
        return run_native_binary("cudesign-boltzif", raw[1:])
    if raw and raw[0] == "boltzgen":
        if len(raw) >= 2 and raw[1] == "ifold":
            return run_native_binary("cudesign-boltzif", raw[2:])
        if len(raw) >= 2 and raw[1] == "refold":
            return run_cf_af3(["--model=boltz2", *raw[2:]])
        if len(raw) >= 2 and raw[1] == "run-all":
            from cudesign.boltzgen.pipeline import main as boltzgen_run_all_main

            return boltzgen_run_all_main(raw[2:])
        if len(raw) >= 2 and raw[1] in ("design", "run"):
            return run_native_binary("cudesign-boltzgen", raw[2:])
    if len(raw) >= 2 and raw[0] == "rfantibody" and raw[1] in ("run", "rfdiff", "rf2"):
        mapping = {
            "run": "cudesign-rfab",
            "rfdiff": "cudesign-rfdiff",
            "rf2": "cudesign-rf2",
        }
        return run_native_binary(mapping[raw[1]], raw[2:])
    if raw and raw[0] in ("bindcraft2", "bc2"):
        try:
            from bc2_cuda import cli as bc2_cli
        except ImportError as exc:
            print(
                f"bc2_cuda is not available in this Python environment ({exc}). "
                "Install bindcraft2 dependencies (pip install -e third_party/BindCraft2 && pip install -e '.[cuda12,dev]') "
                "or ensure bindcraft2/ is on PYTHONPATH.",
                file=sys.stderr,
            )
            return 1
        return int(bc2_cli.main(raw[1:]) or 0)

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

    p_boltzif = sub.add_parser("boltzif", help="Run native CUDA BoltzIF all-atom inverse folding (cudesign-boltzif)")
    p_boltzif.add_argument("extra", nargs=argparse.REMAINDER)

    p_bgen = sub.add_parser("boltzgen", help="Run native CUDA BoltzGen-1, BoltzIF, and Boltz-2 refolding")
    bgen_sub = p_bgen.add_subparsers(dest="bgen_cmd")
    for sub_name, desc in (
        ("design", "All-atom BoltzGen-1 diffusion generator (cudesign-boltzgen)"),
        ("ifold", "All-atom BoltzIF inverse folding (cudesign-boltzif)"),
        ("refold", "Boltz-2 structure refolding via cf-af3 --model=boltz2"),
        ("run-all", "Resident end-to-end BoltzGen-1 -> BoltzIF -> optional Boltz-2 refolding pipeline"),
    ):
        sp = bgen_sub.add_parser(sub_name, help=desc)
        sp.add_argument("extra", nargs=argparse.REMAINDER)

    p_bc2 = sub.add_parser("bindcraft2", aliases=["bc2"], help="Run native CUDA BindCraft2 differentiable AF2 design (bc2_cuda)")
    p_bc2.add_argument("extra", nargs=argparse.REMAINDER)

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
        cf_af3 = find_colabfold_cuda_binary("cf-af3")
        if cf_af3 is not None:
            found.append("cf-af3")
        cf_af2 = find_colabfold_cuda_binary("cf-af2")
        if cf_af2 is not None:
            found.append("cf-af2")
        print(f"  Native CUDA binaries: {', '.join(found) if found else 'none built yet'}")
        print("  Engines: rfantibody (Phase 1 ready), mpnn (ready), boltzgen (Phase 2 ready), bindcraft2 (v0.3.0 integrated)")
        return 0

    if args.cmd == "mpnn":
        return run_native_binary("cudesign-mpnn", list(args.extra))

    if args.cmd == "boltzif":
        return run_native_binary("cudesign-boltzif", list(args.extra))

    if args.cmd == "boltzgen":
        if args.bgen_cmd == "design":
            return run_native_binary("cudesign-boltzgen", list(args.extra))
        if args.bgen_cmd == "ifold":
            return run_native_binary("cudesign-boltzif", list(args.extra))
        if args.bgen_cmd == "refold":
            return run_cf_af3(["--model=boltz2", *list(args.extra)])
        if args.bgen_cmd == "run-all":
            from cudesign.boltzgen.pipeline import main as boltzgen_run_all_main

            return boltzgen_run_all_main(list(args.extra))
        p_bgen.print_help()
        return 1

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
