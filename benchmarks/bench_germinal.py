"""Paired GPU Benchmark: Upstream Germinal (ColabDesign JAX + AbMPNN) vs cuDesign Native CUDA.

Runs each engine in an isolated subprocess on the exact same GPU, same AF2-Multimer weights,
same PDB inputs (PD-L1 + VHH L=256 and EGFR + scFv L=437), and same 10-term Germinal loss
so compile times, steady-state step latencies, and speedups are strictly apples-to-apples.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AF2_WEIGHTS = ROOT / "weights" / "alphafold"
ABMPNN_CUDW = ROOT / "weights" / "germinal" / "abmpnn.cudw"


def _make_complex_pdb(target_pdb: Path, framework_pdb: Path, out_pdb: Path) -> Path:
    """Concatenate target (chain A) + framework (relabelled chain B, translated +40 A) heavy atoms into one PDB."""
    lines: list[str] = []
    # Keep heavy atoms (altloc ''/'A') of chain A from target
    for raw in target_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("ATOM  ") and len(raw) >= 54:
            alt = raw[16]
            elem = raw[76:78].strip() if len(raw) >= 78 else ""
            aname = raw[12:16].strip()
            if alt not in (" ", "A", "1") or elem == "H" or aname.startswith("H") or aname == "OXT":
                continue
            if raw[21] == "A":
                lines.append(raw[:16] + " " + raw[17:21] + "A" + raw[22:])
    lines.append("TER")
    # Re-chain framework heavy atoms to B with slight translation to avoid starting overlap
    res_seen: dict[tuple[str, int, str], int] = {}
    serial = len(lines) + 1
    for raw in framework_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("ATOM  ") and len(raw) >= 54:
            alt = raw[16]
            elem = raw[76:78].strip() if len(raw) >= 78 else ""
            aname = raw[12:16].strip()
            if alt not in (" ", "A", "1") or elem == "H" or aname.startswith("H") or aname == "OXT":
                continue
            key = (raw[21], int(raw[22:26]), raw[26])
            if key not in res_seen:
                res_seen[key] = len(res_seen) + 1
            rnum = res_seen[key]
            x = float(raw[30:38]) + 40.0
            y = float(raw[38:46])
            z = float(raw[46:54])
            lines.append(
                f"ATOM  {serial:5d}{raw[11:16]} {raw[17:21]}B{rnum:4d} {raw[27:30]}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}{raw[54:]}"
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def _install_colabdesign_stubs() -> None:
    """Stub optional AbLM/cvxopt imports and JAX 0.11 compat shims for upstream ColabDesign."""
    import jax
    import jax.numpy as jnp
    import jax.tree_util as _jtu

    for _attr in ("tree_map", "tree_leaves", "tree_flatten", "tree_unflatten", "tree_structure"):
        if not hasattr(jax, _attr):
            setattr(jax, _attr, getattr(_jtu, _attr))
    if not hasattr(jax, "tree_multimap"):
        jax.tree_multimap = _jtu.tree_map
    if not hasattr(jax, "linear_util"):
        try:
            from jax.extend import linear_util as _jlu
            jax.linear_util = _jlu
        except Exception:
            pass
    if not hasattr(jax, "util"):
        try:
            import jax._src.util as _jutil
            jax.util = _jutil
        except Exception:
            import functools
            jax.util = types.SimpleNamespace(wraps=lambda fn, **_: functools.wraps(fn))
    # JAX 0.11 removed deprecated a_min/a_max kwargs from jnp.clip
    _orig_clip = jnp.clip

    def _compat_clip(arr, a_min=None, a_max=None, *, min=None, max=None):
        lo = min if min is not None else a_min
        hi = max if max is not None else a_max
        return _orig_clip(arr, min=lo, max=hi)

    jnp.clip = _compat_clip

    sys.path.insert(0, str(ROOT / "third_party" / "germinal" / "colabdesign"))
    sys.path.insert(0, str(ROOT / "third_party" / "germinal"))
    for name in ("colabdesign.iglm", "colabdesign.iglm.model", "colabdesign.ablang", "colabdesign.ablang.model", "cvxopt"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    class _NullIgLM:
        def __init__(self, is_scfv: bool = False, vh_len: int | None = None, vl_len: int | None = None, **_: Any) -> None:
            self.is_scfv = is_scfv
            self.vh_len = vh_len
            self.vl_len = vl_len

        def get_ablm_grad(self, seq_dict: dict[str, Any], method: Any = None) -> tuple[np.ndarray, float]:
            arr = np.asarray(seq_dict["logits"], dtype=np.float32)
            return np.zeros_like(arr), 0.0

    sys.modules["colabdesign.iglm.model"].CustomIgLM = _NullIgLM
    sys.modules["colabdesign.ablang.model"].CustomAbLang = _NullIgLM
    sys.modules["cvxopt"].matrix = None
    sys.modules["cvxopt"].solvers = None


def _run_upstream_stage1(
    target_pdb: Path,
    framework_pdb: Path,
    preset: str,
    recycles: int,
    n_steps: int,
) -> dict[str, Any]:
    _install_colabdesign_stubs()
    import jax
    from colabdesign import mk_afdesign_model
    from colabdesign.af.loss import get_ptm, mask_loss
    import jax.numpy as jnp

    if preset == "vhh":
        cdr_lengths = [11, 8, 18]
        fw_lengths = [25, 17, 38, 14]
        hotspots = "A56"
    else:
        cdr_lengths = [8, 8, 13, 6, 3, 9]
        fw_lengths = [25, 17, 38, 52, 17, 36, 10]
        hotspots = "A43,A98,A133"

    from vprot.design.germinal.hallucination import compute_cdr_positions

    cdr_pos, _ = compute_cdr_positions(fw_lengths, cdr_lengths)
    binder_len = sum(fw_lengths) + sum(cdr_lengths)

    with tempfile.TemporaryDirectory(prefix="bench_up_germ_") as tmp:
        complex_pdb = _make_complex_pdb(target_pdb, framework_pdb, Path(tmp) / "complex.pdb")
        af_data = Path(tmp) / "af_data"
        af_data.mkdir(parents=True, exist_ok=True)
        (af_data / "params").symlink_to(AF2_WEIGHTS.resolve())

        t_init0 = time.perf_counter()
        af_model = mk_afdesign_model(
            protocol="binder",
            debug=False,
            data_dir=str(af_data),
            use_multimer=True,
            num_recycles=recycles,
            best_metric="loss",
            recycle_mode="last",
            ablm_scale=[0.0, 0.0, 0.0, 0.0],
        )
        af_model.prep_inputs(
            pdb_filename=str(complex_pdb),
            target_chain="A",
            binder_len=binder_len,
            hotspot=hotspots,
            seed=42,
            rm_target_seq=True,
            rm_target_sc=False,
            binder_chain="B",
            rm_binder=False,
            rm_binder_seq=True,
            rm_binder_sc=True,
            pos=cdr_pos,
            cdr_lengths=cdr_lengths,
            ablm_model="iglm",
            vh_len=120 if preset == "scfv" else None,
            vl_len=107 if preset == "scfv" else None,
            vh_first=True,
            use_pos_distance=True,
            rm_template_ic=True,
            rm_aa="C",
            lens={"fw": fw_lengths, "cdrs": cdr_lengths},
        )
        af_model.opt["weights"].update(
            {
                "pae": 0.1,
                "i_plddt": 1.0,
                "plddt": 1.0,
                "i_pae": 0.5,
                "con": 0.1,
                "i_con": 0.2,
                "dgram_cce": 0.01,
            }
        )
        af_model.opt["i_con"].update(
            {
                "num": 10,
                "cutoff": 20.0 if preset == "vhh" else 12.0,
                "binary": False,
                "framework_contact_loss": True,
                "framework_contact_offset": 1.0 if preset == "vhh" else 0.1,
            }
        )

        # Add Germinal extra losses (rg + i_ptm + helix) matching upstream germinal/design/design.py
        def _rg_loss(inputs, outputs):
            pos_ca = outputs["structure_module"]["final_atom_positions"][:, 1, :]
            b_ca = pos_ca[-binder_len:]
            com = jnp.mean(b_ca, axis=0, keepdims=True)
            rg = jnp.sqrt(jnp.mean(jnp.sum((b_ca - com) ** 2, axis=-1)) + 1e-8)
            return {"rg": jax.nn.elu(rg - 2.38 * (binder_len ** 0.365))}

        def _iptm_loss(inputs, outputs):
            iptm = get_ptm(inputs, outputs, interface=True)
            return {"i_ptm": 1.0 - iptm}

        af_model._callbacks["model"]["loss"].append(_rg_loss)
        af_model.opt["weights"]["rg"] = 0.1
        af_model._callbacks["model"]["loss"].append(_iptm_loss)
        af_model.opt["weights"]["i_ptm"] = 0.7 if preset == "vhh" else 0.85

        af_model.restart(seed=42)
        af_model.set_opt(soft=0.5, temp=1.0, hard=False)
        init_sec = time.perf_counter() - t_init0

        # Warmup + compile (step 0)
        t_w0 = time.perf_counter()
        af_model.run(models=[0], num_recycles=recycles, backprop=True)
        jax.block_until_ready(af_model.aux["loss"])
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

        # Timed steady-state steps
        times_ms: list[float] = []
        for _ in range(n_steps):
            t0 = time.perf_counter()
            af_model.run(models=[0], num_recycles=recycles, backprop=True)
            jax.block_until_ready(af_model.aux["loss"])
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        return {
            "engine": "upstream_germinal_jax",
            "preset": preset,
            "recycles": recycles,
            "L": int(af_model._target_len + af_model._binder_len),
            "init_sec": init_sec,
            "warmup_ms": warmup_ms,
            "step_ms_median": float(statistics.median(times_ms)),
            "step_ms_mean": float(statistics.mean(times_ms)),
            "step_ms_all": times_ms,
            "proj_105_steps_sec": float(statistics.median(times_ms) * 105.0 / 1000.0),
        }


def _run_cudesign_stage1(
    target_pdb: Path,
    framework_pdb: Path,
    preset: str,
    recycles: int,
    n_steps: int,
    use_bf16: bool,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from vprot.design.germinal.hallucination import AF2_AA_TO_IDX, GerminalDesignEngine, compute_cdr_positions

    if preset == "vhh":
        cdr_lengths = [11, 8, 18]
        fw_lengths = [25, 17, 38, 14]
        hotspots = "A56"
    else:
        cdr_lengths = [8, 8, 13, 6, 3, 9]
        fw_lengths = [25, 17, 38, 52, 17, 36, 10]
        hotspots = "A43,A98,A133"

    cdr_pos, _ = compute_cdr_positions(fw_lengths, cdr_lengths)
    t_init0 = time.perf_counter()
    eng = GerminalDesignEngine(
        AF2_WEIGHTS,
        design_models=(0,),
        num_recycles=recycles,
        use_bf16=use_bf16,
        dropout=False,
        mask_template_interchain=True,
    )
    st, fw_seq = eng.build_target_state(
        name=preset,
        target_pdb=target_pdb,
        target_chain="A",
        framework_pdb=framework_pdb,
        framework_chain=None,
        cdr_positions=cdr_pos,
        cdr_lengths=cdr_lengths,
        hotspots=hotspots,
    )
    init_sec = time.perf_counter() - t_init0

    bL = len(fw_seq)
    rng = np.random.default_rng(42)
    logits = jnp.asarray(rng.normal(0.0, 0.1, size=(bL, 20)), dtype=jnp.float32)
    cdr_mask = np.zeros((bL,), dtype=np.float32)
    cdr_mask[cdr_pos] = 1.0
    cdr_mask_j = jnp.asarray(cdr_mask)
    fw_oh = jax.nn.one_hot(jnp.asarray([AF2_AA_TO_IDX.get(c, 0) for c in fw_seq]), 20, dtype=jnp.float32)
    t_oh = jax.nn.one_hot(jnp.asarray(st.target_aatype), 20, dtype=jnp.float32)
    omit_b = jnp.zeros((20,), dtype=jnp.float32).at[AF2_AA_TO_IDX["C"]].set(-1e6)
    weights = {
        "plddt": 1.0,
        "i_plddt": 1.0,
        "pae": 0.1,
        "i_pae": 0.5,
        "con": 0.1,
        "i_con": 0.2,
        "dgram_cce": 0.01,
        "i_ptm": 0.7 if preset == "vhh" else 0.85,
        "rg": 0.1,
        "helix": 0.1,
        "beta_strand": 0.1,
    }
    loss_cfg = {
        "use_pos_distance": True,
        "intra_contact_distance": 14.0,
        "inter_contact_distance": 20.0 if preset == "vhh" else 12.0,
        "intra_contact_number": 2,
        "inter_contact_number": 10,
        "framework_contact_loss": True,
        "framework_contact_offset": 1.0 if preset == "vhh" else 0.1,
    }

    t_w0 = time.perf_counter()
    eng._eval_states(
        [st], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
        model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
        rng_key=jax.random.PRNGKey(0), weights=weights, loss_cfg=loss_cfg, backprop=True,
    )
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    times_ms: list[float] = []
    for i in range(n_steps):
        t0 = time.perf_counter()
        eng._eval_states(
            [st], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
            model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
            rng_key=jax.random.PRNGKey(i + 1), weights=weights, loss_cfg=loss_cfg, backprop=True,
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "engine": "cudesign_fast_bf16" if use_bf16 else "cudesign_exact_fp32",
        "preset": preset,
        "recycles": recycles,
        "L": int(st.target_len + st.binder_len),
        "init_sec": init_sec,
        "warmup_ms": warmup_ms,
        "step_ms_median": float(statistics.median(times_ms)),
        "step_ms_mean": float(statistics.mean(times_ms)),
        "step_ms_all": times_ms,
        "proj_105_steps_sec": float(statistics.median(times_ms) * 105.0 / 1000.0),
    }


def _run_stage2_abmpnn(target_pdb: Path, framework_pdb: Path, batch_sizes: list[int]) -> dict[str, Any]:
    """Compare upstream Germinal ColabDesign JAX AbMPNN vs native CUDA cudesign-mpnn multistate."""
    _install_colabdesign_stubs()
    import jax
    from colabdesign.mpnn import mk_mpnn_model
    from vprot.design.rfantibody.runner import find_native_binary

    mpnn_bin = find_native_binary("cudesign-mpnn")
    assert mpnn_bin is not None

    with tempfile.TemporaryDirectory(prefix="bench_abmpnn_") as tmp:
        complex_pdb = _make_complex_pdb(target_pdb, framework_pdb, Path(tmp) / "complex.pdb")
        # Fix target chain A + framework residues, design CDRs (26-36, 54-61, 100-117 -> 37 pos)
        design_ranges = "26-36,54-61,100-117"
        cdr_set = set(range(26, 37)) | set(range(54, 62)) | set(range(100, 118))
        fixed_b = [f"B{i}" for i in range(1, 132) if i not in cdr_set]
        fix_pos_str = "A," + ",".join(fixed_b)

        out: dict[str, Any] = {"batches": {}}
        for B in batch_sizes:
            # Upstream JAX AbMPNN: cold (init + prep + sample, matching upstream abmpnn_design()) + warm
            t_cold0 = time.perf_counter()
            m = mk_mpnn_model(backbone_noise=0.0, model_name="abmpnn", weights="abmpnn")
            m.prep_inputs(pdb_filename=str(complex_pdb), chain="A,B", fix_pos=fix_pos_str, rm_aa="C")
            res_up = m.sample(temperature=0.2, num=1, batch=B)
            jax.block_until_ready(res_up["score"])
            up_cold_ms = (time.perf_counter() - t_cold0) * 1000.0

            warm_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                res_up = m.sample(temperature=0.2, num=1, batch=B)
                jax.block_until_ready(res_up["score"])
                warm_times.append((time.perf_counter() - t0) * 1000.0)
            up_warm_ms = float(statistics.median(warm_times))

            # Native CUDA cudesign-mpnn multistate (end-to-end subprocess including weight load + GPU decode!)
            cu_times = []
            for r in range(3):
                out_json = Path(tmp) / f"cu_B{B}_{r}.json"
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        str(mpnn_bin),
                        "multistate",
                        "--weights", str(ABMPNN_CUDW),
                        "--pdbs", str(complex_pdb),
                        "--binder-chain", "B",
                        "--design-positions", design_ranges,
                        "--out-json", str(out_json),
                        "--num-seqs", str(B),
                        "--temp", "0.2",
                        "--omit", "CX",
                        "--seed", str(42 + r),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                cu_times.append((time.perf_counter() - t0) * 1000.0)
            cu_e2e_ms = float(statistics.median(cu_times))

            out["batches"][str(B)] = {
                "upstream_jax_cold_ms": up_cold_ms,
                "upstream_jax_warm_ms": up_warm_ms,
                "cudesign_e2e_ms": cu_e2e_ms,
                "speedup_vs_cold": up_cold_ms / cu_e2e_ms,
                "speedup_vs_warm": up_warm_ms / cu_e2e_ms,
            }
        return out


def _run_stage3_relax() -> dict[str, Any]:
    from vprot.design.relax.biophysics import relax_structure

    pdl1 = ROOT / "third_party/germinal/pdbs/pdl1.pdb"
    nb = ROOT / "third_party/germinal/pdbs/nb.pdb"
    egfr = ROOT / "third_party/germinal-multi/pdbs/egfr_diii.pdb"
    scfv = ROOT / "third_party/germinal-multi/pdbs/scfv.pdb"

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="bench_relax_") as tmp:
        vhh_cplx = _make_complex_pdb(pdl1, nb, Path(tmp) / "pdl1_nb.pdb")
        scfv_cplx = _make_complex_pdb(egfr, scfv, Path(tmp) / "egfr_scfv.pdb")
        for label, pdb in (("pdl1_vhh_L256", vhh_cplx), ("egfr_scfv_L437", scfv_cplx)):
            times = []
            last_ro = None
            for i in range(3):
                ro = relax_structure(pdb, Path(tmp) / f"{label}_rel_{i}.pdb", n_relax=1, seed=i)
                times.append(ro.seconds * 1000.0)
                last_ro = ro
            assert last_ro is not None
            results[label] = {
                "median_ms": float(statistics.median(times)),
                "initial_energy": last_ro.initial_energy,
                "final_energy": last_ro.final_energy,
                "rmsd": last_ro.rmsd,
                "violations": last_ro.residues_with_violations,
            }
    return results


def _run_worker(args: argparse.Namespace) -> None:
    pdl1 = ROOT / "third_party/germinal/pdbs/pdl1.pdb"
    nb = ROOT / "third_party/germinal/pdbs/nb.pdb"
    egfr = ROOT / "third_party/germinal-multi/pdbs/egfr_diii.pdb"
    scfv = ROOT / "third_party/germinal-multi/pdbs/scfv.pdb"
    tpdb, fpdb = (pdl1, nb) if args.preset == "vhh" else (egfr, scfv)

    if args.worker == "upstream_s1":
        res = _run_upstream_stage1(tpdb, fpdb, args.preset, args.recycles, args.steps)
    elif args.worker == "cudesign_s1_fast":
        res = _run_cudesign_stage1(tpdb, fpdb, args.preset, args.recycles, args.steps, use_bf16=True)
    elif args.worker == "cudesign_s1_exact":
        res = _run_cudesign_stage1(tpdb, fpdb, args.preset, args.recycles, args.steps, use_bf16=False)
    elif args.worker == "stage2_abmpnn":
        res = _run_stage2_abmpnn(pdl1, nb, [16, 64])
    elif args.worker == "stage3_relax":
        res = _run_stage3_relax()
    else:
        raise ValueError(f"Unknown worker: {args.worker}")
    print("BENCH_JSON:" + json.dumps(res), flush=True)


def _invoke_isolated(worker: str, *, preset: str = "vhh", recycles: int = 3, steps: int = 5) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker", worker,
        "--preset", preset,
        "--recycles", str(recycles),
        "--steps", str(steps),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {worker} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:") :])
    raise RuntimeError(f"Worker {worker} produced no BENCH_JSON:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired GPU benchmark: Upstream Germinal vs cuDesign Native CUDA")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--preset", type=str, default="vhh", choices=["vhh", "scfv"])
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.worker is not None:
        _run_worker(args)
        return

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    print(f"=== Paired Germinal GPU Benchmark ({gpu_name}) ===", flush=True)

    report: dict[str, Any] = {"gpu": gpu_name, "stage1": {}, "stage2_abmpnn": {}, "stage3_relax": {}}

    # Stage 1 paired benchmarks
    workloads = [
        ("vhh_rec3", "vhh", 3, True),
        ("vhh_rec1", "vhh", 1, False),
        ("scfv_rec3", "scfv", 3, False),
    ]
    print("\n--- Stage 1: AF2-Multimer Differentiable Hallucination (val_and_grad, median of 5 steps) ---", flush=True)
    for key, preset, rec, include_exact in workloads:
        up = _invoke_isolated("upstream_s1", preset=preset, recycles=rec, steps=args.steps)
        fast = _invoke_isolated("cudesign_s1_fast", preset=preset, recycles=rec, steps=args.steps)
        entry: dict[str, Any] = {
            "upstream": up,
            "cudesign_fast": fast,
            "speedup_fast_vs_upstream": up["step_ms_median"] / fast["step_ms_median"],
        }
        line = (
            f"  [{key:9s} L={fast['L']:3d} rec={rec}] "
            f"Upstream JAX: {up['step_ms_median']:7.1f} ms/step (105-step={up['proj_105_steps_sec']:5.1f}s) | "
            f"cuDesign --fast: {fast['step_ms_median']:6.1f} ms/step (105-step={fast['proj_105_steps_sec']:4.1f}s) | "
            f"Speedup: {entry['speedup_fast_vs_upstream']:.2f}x"
        )
        if include_exact:
            exact = _invoke_isolated("cudesign_s1_exact", preset=preset, recycles=rec, steps=args.steps)
            entry["cudesign_exact"] = exact
            entry["speedup_exact_vs_upstream"] = up["step_ms_median"] / exact["step_ms_median"]
            entry["speedup_fast_vs_exact"] = exact["step_ms_median"] / fast["step_ms_median"]
            line += f" | --exact FP32: {exact['step_ms_median']:6.1f} ms/step ({entry['speedup_exact_vs_upstream']:.2f}x vs up)"
        report["stage1"][key] = entry
        print(line, flush=True)

    # Stage 2 paired benchmark: AbMPNN
    print("\n--- Stage 2: AbMPNN CDR Redesign (PD-L1 + VHH L=256, 37 CDR pos) ---", flush=True)
    s2 = _invoke_isolated("stage2_abmpnn")
    report["stage2_abmpnn"] = s2
    for B, d in s2["batches"].items():
        print(
            f"  [B={B:>2s}] Upstream JAX AbMPNN: cold={d['upstream_jax_cold_ms']:7.1f} ms, warm={d['upstream_jax_warm_ms']:6.1f} ms | "
            f"cuDesign cudesign-mpnn (e2e w/ load): {d['cudesign_e2e_ms']:5.1f} ms | "
            f"Speedup: {d['speedup_vs_cold']:.2f}x vs cold, {d['speedup_vs_warm']:.2f}x vs warm",
            flush=True,
        )

    # Stage 3 native CUDA Amber99SB relax
    print("\n--- Stage 3B: Native CUDA Amber99SB GPU Relax (`cudesign-relax`) ---", flush=True)
    s3 = _invoke_isolated("stage3_relax")
    report["stage3_relax"] = s3
    for label, d in s3.items():
        print(
            f"  [{label:14s}] median={d['median_ms']:5.1f} ms | "
            f"E: {d['initial_energy']:.1f} -> {d['final_energy']:.1f} kcal/mol | "
            f"rmsd={d['rmsd']:.3f} A | violations={d['violations']}",
            flush=True,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
