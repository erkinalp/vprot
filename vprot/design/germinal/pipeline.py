"""End-to-end 3-stage PyRosetta-free Germinal & Germinal-multi native CUDA pipeline.

Stage 1: Native CUDA AF2-Multimer + Antibody LM Hallucination (`GerminalDesignEngine` on `bc2_cuda._core`)
Stage 2: Native CUDA AbMPNN Single-State (`K=1`) / Multi-State (`K>=2`) Redesign (`cudesign-mpnn multistate`)
Stage 3: Blind Resident Co-Folding (`af2` native CUDA or `boltz2` via `cf-af3`) + Native CUDA Amber99SB
         GPU Relaxation (`cudesign-relax` / `omm-relax`) + PyRosetta-Free Biophysical Filtering.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from vprot.design.boltzgen.refold_bridge import Boltz2RefoldServer, build_af3_job_spec
from vprot.design.germinal.hallucination import (
    AF2_AA_TO_IDX,
    AF2_ALPHABET,
    GerminalDesignEngine,
    HallucinationResult,
    TargetStateTemplate,
    _align_to_target,
    compute_cdr_positions,
    write_complex_pdb,
)
from vprot.design.relax.biophysics import (
    compute_ipsae,
    compute_pdockq2,
    find_relax_binary,
    parse_structure_atoms,
    score_interface_pyrosetta_free,
)
from vprot.design.rfantibody.runner import find_native_binary

# Built-in presets matching upstream Germinal (`vhh_pdl1.yaml`) and Germinal-multi (`multi.yaml`)
PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "vhh": {
        "type": "nb",
        "cdr_lengths": [11, 8, 18],
        "fw_lengths": [25, 17, 38, 14],
        "weights_plddt": 1.0,
        "weights_i_plddt": 1.0,
        "weights_pae_intra": 0.1,
        "weights_pae_inter": 0.5,
        "weights_iptm": 0.7,
        "weights_con_intra": 0.1,
        "weights_con_inter": 0.2,
        "weights_rg": 0.1,
        "weights_helix": 0.1,
        "weights_beta": 0.1,
        "intra_contact_distance": 14.0,
        "inter_contact_distance": 20.0,
        "intra_contact_number": 2,
        "inter_contact_number": 10,
        "framework_contact_loss": True,
        "framework_contact_offset": 1.0,
        "logits_steps": 60,
        "softmax_steps": 35,
        "search_steps": 10,
        "search_mutation_rate": 0.05,
        "plddt_threshold": 0.75,
        "i_ptm_threshold": 0.68,
        "i_pae_threshold": 0.30,
        "seq_entropy_threshold": 0.10,
        "ablm_model": "auto",
        "grad_merge_method": "pcgrad",
        "ablm_scale": [0.0, 0.2, 0.4, 1.0],
        "ablm_temp": 0.6,
        "iglm_species": "[CAMEL]",
        "mpnn_fix_interface": True,
        "num_seqs": 16,
        "max_mpnn_sequences": 4,
        "sampling_temp": 0.2,
        "atom_distance_cutoff": 3.0,
        "omit_AAs": "C",
        "learning_rate": 0.1,
        "linear_lr_annealing": True,
        "min_lr_scale": 0.25,
        "normalize_gradient": True,
        "num_recycles_design": 3,
        "use_rg_loss": True,
        "use_i_ptm_loss": True,
        "use_helix_loss": True,
        "use_beta_loss": True,
        "beta_loss_type": "strand",
        "rm_template_seq": True,
        "rm_template_sc": False,
        "rm_binder": False,
        "rm_binder_seq": True,
        "rm_binder_sc": True,
    },
    "scfv": {
        "type": "scfv",
        "cdr_lengths": [8, 8, 13, 6, 3, 9],
        "fw_lengths": [25, 17, 38, 52, 17, 36, 10],
        "vh_first": True,
        "vh_len": 120,
        "vl_len": 107,
        "multi_grad_merge_method": "pcgrad",
        "weights_plddt": 0.5,
        "weights_i_plddt": 1.0,
        "weights_pae_intra": 0.1,
        "weights_pae_inter": 0.75,
        "weights_iptm": 0.85,
        "weights_con_intra": 0.1,
        "weights_con_inter": 0.2,
        "weights_rg": 0.1,
        "weights_helix": 0.01,
        "weights_beta": 0.01,
        "intra_contact_distance": 14.0,
        "inter_contact_distance": 12.0,
        "intra_contact_number": 2,
        "inter_contact_number": 10,
        "framework_contact_loss": True,
        "framework_contact_offset": 0.1,
        "logits_steps": 40,
        "softmax_steps": 10,
        "search_steps": 5,
        "search_mutation_rate": 0.05,
        "plddt_threshold": 0.80,
        "i_ptm_threshold": 0.73,
        "i_pae_threshold": 0.22,
        "seq_entropy_threshold": 0.09,
        "ablm_model": "auto",
        "grad_merge_method": "pcgrad",
        "ablm_scale": [0.0, 0.2, 0.4, 1.0],
        "ablm_temp": 0.6,
        "iglm_species": "[HUMAN]",
        "mpnn_fix_interface": True,
        "num_seqs": 16,
        "max_mpnn_sequences": 4,
        "sampling_temp": 0.1,
        "atom_distance_cutoff": 2.6,
        "omit_AAs": "C",
        "learning_rate": 0.1,
        "linear_lr_annealing": True,
        "min_lr_scale": 0.25,
        "normalize_gradient": True,
        "num_recycles_design": 3,
        "use_rg_loss": True,
        "use_i_ptm_loss": True,
        "use_helix_loss": True,
        "use_beta_loss": True,
        "beta_loss_type": "strand",
        "rm_template_seq": True,
        "rm_template_sc": False,
        "rm_binder": False,
        "rm_binder_seq": True,
        "rm_binder_sc": True,
    },
}


def _find_interface_binder_pos0(
    pdb_path: Path | str,
    target_chains: Sequence[str],
    binder_chain: str,
    cutoff: float,
) -> set[int]:
    """Return 0-based binder residue indices with any heavy atom within `cutoff` Å of target."""
    if cutoff <= 0.0:
        return set()
    atoms = parse_structure_atoms(pdb_path)
    t_set = set(target_chains)
    t_h = np.where(atoms.is_heavy & np.array([c in t_set for c in atoms.chain], dtype=bool))[0]
    b_h = np.where(atoms.is_heavy & (atoms.chain == binder_chain))[0]
    if t_h.size == 0 or b_h.size == 0:
        return set()
    b_uids = sorted(set(int(u) for u in atoms.res_uid[b_h]))
    uid_to_pos0 = {uid: i for i, uid in enumerate(b_uids)}
    hits = cKDTree(atoms.xyz[b_h]).query_ball_tree(cKDTree(atoms.xyz[t_h]), r=float(cutoff))
    return {uid_to_pos0[int(atoms.res_uid[b_h[i]])] for i, h in enumerate(hits) if h}


def _format_1based_ranges(pos0: Sequence[int]) -> str:
    arr = sorted(set(int(p) + 1 for p in pos0))
    if not arr:
        return ""
    ranges: list[str] = []
    start = end = arr[0]
    for v in arr[1:]:
        if v == end + 1:
            end = v
        else:
            ranges.append(f"{start}" if start == end else f"{start}-{end}")
            start = end = v
    ranges.append(f"{start}" if start == end else f"{start}-{end}")
    return ",".join(ranges)


def run_abmpnn_multistate(
    pdb_paths: Sequence[Path | str],
    *,
    mpnn_weights: Path | str,
    cdr_positions: Sequence[int],
    out_json: Path,
    target_chain: str = "A",
    binder_chain: str = "B",
    fix_interface: bool = True,
    atom_distance_cutoff: float = 3.0,
    num_seqs: int = 16,
    max_mpnn_sequences: int = 4,
    temperature: float = 0.1,
    omit_aas: str = "CX",
    state_weights: Sequence[float] | None = None,
    seed: int = 42,
    exclude_sequences: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run native CUDA `cudesign-mpnn multistate` (K=1 Germinal or K>=2 Germinal-multi)."""
    mpnn_bin = find_native_binary("cudesign-mpnn")
    if mpnn_bin is None:
        raise FileNotFoundError(
            "Native binary 'cudesign-mpnn' not found. Build with `cmake --build build --target cudesign-mpnn`."
        )

    t_chains = [c.strip() for c in target_chain.split(",") if c.strip()]
    cdr_set = set(int(p) for p in cdr_positions)
    if fix_interface and atom_distance_cutoff > 0.0:
        iface_union: set[int] = set()
        for p in pdb_paths:
            iface_union |= _find_interface_binder_pos0(p, t_chains, binder_chain, atom_distance_cutoff)
        designable = sorted(cdr_set - iface_union)
    else:
        designable = sorted(cdr_set)

    if not designable:
        return []

    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(mpnn_bin),
        "multistate",
        "--weights",
        str(mpnn_weights),
        "--pdbs",
        ",".join(str(p) for p in pdb_paths),
        "--binder-chain",
        str(binder_chain),
        "--design-positions",
        _format_1based_ranges(designable),
        "--out-json",
        str(out_json),
        "--num-seqs",
        str(int(num_seqs)),
        "--temp",
        str(float(temperature)),
        "--omit",
        str(omit_aas or "X"),
        "--seed",
        str(int(seed)),
    ]
    if state_weights:
        cmd.extend(["--state-weights", ",".join(str(float(w)) for w in state_weights)])

    from vprot.runtime import native_library_env

    subprocess.run(cmd, check=True, env=native_library_env())
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    excl = exclude_sequences or set()
    unique: dict[str, dict[str, Any]] = {}
    for item in payload.get("sequences", []):
        seq = str(item["seq"])
        if seq in excl:
            continue
        if seq not in unique or float(item["score"]) < float(unique[seq]["score"]):
            unique[seq] = {
                "seq": seq,
                "score": float(item["score"]),
                "seqid": float(item.get("seqid", 0.0)),
                "state_scores": [float(s) for s in item.get("state_scores", [])],
            }
    ranked = sorted(unique.values(), key=lambda x: x["score"])
    return ranked[: int(max_mpnn_sequences)]


def _blind_refold_af2(
    engine: GerminalDesignEngine,
    blind_states: Sequence[TargetStateTemplate],
    binder_seq: str,
    out_dir: Path,
    cand_id: str,
    *,
    val_model: str,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Blindly co-fold `binder_seq` against each target using resident native CUDA AF2-Multimer."""
    import jax
    import jax.numpy as jnp

    bL = len(binder_seq)
    seq_idx = np.array([AF2_AA_TO_IDX.get(aa, 0) for aa in binder_seq], dtype=np.int32)
    seq_oh = jax.nn.one_hot(jnp.asarray(seq_idx), 20, dtype=jnp.float32)
    zero_mask = jnp.zeros((bL,), dtype=jnp.float32)
    zero_bias = jnp.zeros((20,), dtype=jnp.float32)
    t_ohs = [jax.nn.one_hot(jnp.asarray(st.target_aatype), 20, dtype=jnp.float32) for st in blind_states]
    weights = {"plddt": 1.0, "i_pae": 1.0, "i_ptm": 1.0}
    loss_cfg = {"use_pos_distance": False, "framework_contact_loss": False}

    _, _, _, per_state = engine._eval_states(
        blind_states,
        t_ohs,
        seq_oh * 10.0,
        seq_oh,
        zero_mask,
        zero_bias,
        model_name=val_model,
        soft=1.0,
        hard=1.0,
        temp=1e-2,
        rng_key=jax.random.PRNGKey(int(seed)),
        weights=weights,
        loss_cfg=loss_cfg,
        backprop=False,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for s_idx, (st, ps) in enumerate(zip(blind_states, per_state)):
        aligned = _align_to_target(ps["atom37"], st.target_pos37, st.target_mask37)
        pdb_out = write_complex_pdb(
            out_dir / f"{cand_id}_t{s_idx}.pdb",
            aligned,
            ps["atom37_mask"],
            ps["aatype"],
            ps["plddt_vec"],
            st.target_len,
            target_chain="A",
            binder_chain="B",
            target_resseq=st.target_resseq,
        )
        t_m = np.zeros(st.target_len + st.binder_len, dtype=bool)
        t_m[: st.target_len] = True
        b_m = ~t_m
        pdq2 = compute_pdockq2(ps["plddt_vec"], ps["pae_mat"], aligned[:, 1, :], t_m, b_m)
        ipsae = compute_ipsae(ps["pae_mat"], t_m, b_m)
        results.append(
            {
                "target_idx": s_idx,
                "target_name": st.name,
                "pdb_path": str(pdb_out),
                "external_plddt": float(ps["plddt"]),
                "external_iptm": float(ps["iptm"]),
                "external_ptm": float(ps["ptm"]),
                "external_ipae": float(ps["ipae"] * 31.0),
                "external_pae": float(ps["pae"] * 31.0),
                "pdockq2": float(pdq2),
                "ipsae": float(ipsae),
            }
        )
    return results


def _parse_boltz2_confidences(
    cif_path: Path,
    summary_conf: dict[str, Any],
    target_len: int,
    binder_len: int,
) -> dict[str, float]:
    """Parse real pLDDT, ipTM, pTM, iPAE, PAE, pDockQ2, and ipSAE from cf-af3 Boltz-2 outputs."""
    iptm = float(summary_conf.get("iptm") or 0.0)
    ptm = float(summary_conf.get("ptm") or 0.0)
    mean_plddt = summary_conf.get("mean_plddt")
    chain_plddt = summary_conf.get("chain_plddt")
    if isinstance(chain_plddt, list) and len(chain_plddt) >= 2 and chain_plddt[1] is not None:
        ext_plddt = float(chain_plddt[1])
    elif mean_plddt is not None:
        ext_plddt = float(mean_plddt)
    else:
        ext_plddt = 0.0
    if ext_plddt > 1.5:
        ext_plddt /= 100.0

    ext_ipae = 0.0
    ext_pae = 0.0
    pdq2 = 0.0
    ipsae = 0.0

    stem = cif_path.with_suffix("")
    full_conf_path = Path(f"{stem}_confidences.json")
    if not full_conf_path.is_file():
        alt = cif_path.parent / "confidences.json"
        if alt.is_file():
            full_conf_path = alt

    if full_conf_path.is_file():
        try:
            full_conf = json.loads(full_conf_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            full_conf = {}
        pae_raw = full_conf.get("pae")
        if isinstance(pae_raw, list) and pae_raw:
            pae_mat = np.asarray(pae_raw, dtype=np.float64)
            L_tot = target_len + binder_len
            if pae_mat.ndim == 2 and pae_mat.shape == (L_tot, L_tot):
                t_m = np.zeros(L_tot, dtype=bool)
                t_m[:target_len] = True
                b_m = ~t_m
                ext_pae = float(np.mean(pae_mat[b_m, :]))
                ext_ipae = float(0.5 * (np.mean(pae_mat[t_m][:, b_m]) + np.mean(pae_mat[b_m][:, t_m])))
                ipsae = compute_ipsae(pae_mat, t_m, b_m)

                atoms = parse_structure_atoms(cif_path)
                ca_xyz = atoms.ca_coords(["A", "B"])
                if ca_xyz.shape == (L_tot, 3):
                    # Build per-residue pLDDT from atom_plddts if length matches, else CA B-factors
                    atom_plddts = full_conf.get("atom_plddts")
                    plddt_vec = np.full(L_tot, ext_plddt, dtype=np.float64)
                    if isinstance(atom_plddts, list) and len(atom_plddts) == len(atoms.res_uid):
                        ap = np.asarray(atom_plddts, dtype=np.float64)
                        if float(np.max(ap)) > 1.5:
                            ap = ap / 100.0
                        for r_i in range(min(L_tot, atoms.num_residues)):
                            m_r = atoms.res_uid == r_i
                            if np.any(m_r):
                                plddt_vec[r_i] = float(np.mean(ap[m_r]))
                    else:
                        ca_m = (atoms.atom_name == "CA") & np.isin(atoms.chain, ["A", "B"])
                        if int(np.sum(ca_m)) == L_tot:
                            bf = atoms.bfactor[ca_m].astype(np.float64)
                            plddt_vec = bf / 100.0 if float(np.max(bf)) > 1.5 else bf
                    if ext_plddt <= 0.0:
                        ext_plddt = float(np.mean(plddt_vec[b_m]))
                    pdq2 = compute_pdockq2(plddt_vec, pae_mat, ca_xyz, t_m, b_m)

    return {
        "external_plddt": float(ext_plddt),
        "external_iptm": float(iptm),
        "external_ptm": float(ptm),
        "external_ipae": float(ext_ipae),
        "external_pae": float(ext_pae),
        "pdockq2": float(pdq2),
        "ipsae": float(ipsae),
    }


def run_germinal_pipeline(
    *,
    target_pdbs: Sequence[Path | str],
    framework_pdb: Path | str,
    out_dir: Path | str,
    af2_weights_dir: Path | str,
    abmpnn_weights: Path | str,
    target_chain: str = "A",
    framework_chain: str | None = None,
    binder_chain: str = "B",
    hotspots: Sequence[str | None] | str | None = None,
    preset: str = "vhh",
    cdr_lengths: Sequence[int] | None = None,
    fw_lengths: Sequence[int] | None = None,
    cdr_positions: Sequence[int] | None = None,
    num_designs: int = 2,
    logits_steps: int | None = None,
    softmax_steps: int | None = None,
    search_steps: int | None = None,
    num_recycles: int | None = None,
    design_models: Sequence[int] = (0, 1, 2, 3, 4),
    ablm_model: str | None = None,
    grad_merge_method: str | None = None,
    multi_grad_merge_method: str | None = None,
    num_mpnn_seqs: int | None = None,
    max_mpnn_sequences: int | None = None,
    mpnn_temp: float | None = None,
    refold_backend: str = "af2",
    boltz2_weights: Path | str | None = None,
    relax: bool = True,
    n_relax: int = 1,
    compute_amber_dE: bool = False,
    skip_failed_trajectories: bool = False,
    fast_mode: bool = True,
    seed: int = 42,
    run_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full 3-stage native CUDA Germinal (`K=1`) or Germinal-multi (`K>=2`) pipeline."""
    t_total0 = time.perf_counter()
    if not target_pdbs:
        raise ValueError("Provide at least one target PDB.")
    preset_key = preset.strip().lower()
    if preset_key not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(PRESET_CONFIGS.keys())}")

    cfg = dict(PRESET_CONFIGS[preset_key])
    if run_overrides:
        cfg.update(run_overrides)
    if cdr_lengths is not None:
        cfg["cdr_lengths"] = [int(x) for x in cdr_lengths]
    if fw_lengths is not None:
        cfg["fw_lengths"] = [int(x) for x in fw_lengths]
    if logits_steps is not None:
        cfg["logits_steps"] = int(logits_steps)
    if softmax_steps is not None:
        cfg["softmax_steps"] = int(softmax_steps)
    if search_steps is not None:
        cfg["search_steps"] = int(search_steps)
    if num_recycles is not None:
        cfg["num_recycles_design"] = int(num_recycles)
    if ablm_model is not None:
        cfg["ablm_model"] = str(ablm_model)
    if grad_merge_method is not None:
        cfg["grad_merge_method"] = str(grad_merge_method)
    if multi_grad_merge_method is not None:
        cfg["multi_grad_merge_method"] = str(multi_grad_merge_method)
    if num_mpnn_seqs is not None:
        cfg["num_seqs"] = int(num_mpnn_seqs)
    if max_mpnn_sequences is not None:
        cfg["max_mpnn_sequences"] = int(max_mpnn_sequences)
    if mpnn_temp is not None:
        cfg["sampling_temp"] = float(mpnn_temp)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Normalize hotspots per target
    n_targets = len(target_pdbs)
    if hotspots is None:
        hs_list: list[str | None] = [None] * n_targets
    elif isinstance(hotspots, str):
        hs_list = [hotspots] * n_targets
    else:
        hs_list = [str(h) if h is not None else None for h in hotspots]
        if len(hs_list) == 1 and n_targets > 1:
            hs_list = hs_list * n_targets
        elif len(hs_list) != n_targets:
            raise ValueError(f"hotspots length ({len(hs_list)}) != target_pdbs length ({n_targets})")

    # Derive CDR positions (and CDR3 subset for Germinal hotspot filter)
    if cdr_positions is not None:
        cdr_pos = sorted(set(int(p) for p in cdr_positions))
        cdr3_pos: list[int] = cdr_pos
    else:
        cdr_pos, per_cdr = compute_cdr_positions(cfg["fw_lengths"], cfg["cdr_lengths"])
        # For VHH (3 CDRs) CDR3 is per_cdr[2]; for scFv (6 CDRs) H3 is per_cdr[2]
        cdr3_pos = per_cdr[2] if len(per_cdr) >= 3 else cdr_pos

    engine = GerminalDesignEngine(
        af2_weights_dir,
        design_models=design_models,
        num_recycles=int(cfg["num_recycles_design"]),
        use_bf16=bool(fast_mode),
        dropout=False,
        mask_template_interchain=True,
    )

    states: list[TargetStateTemplate] = []
    blind_states: list[TargetStateTemplate] = []
    fw_seq = ""
    target_seqs: list[str] = []
    for k, (tpdb, hs) in enumerate(zip(target_pdbs, hs_list)):
        tname = Path(tpdb).stem
        st, b_seq = engine.build_target_state(
            name=tname,
            target_pdb=tpdb,
            target_chain=target_chain,
            framework_pdb=framework_pdb,
            framework_chain=framework_chain,
            cdr_positions=cdr_pos,
            cdr_lengths=cfg["cdr_lengths"],
            hotspots=hs,
            rm_target_seq=bool(cfg.get("rm_template_seq", True)),
            rm_target_sc=bool(cfg.get("rm_template_sc", False)),
            rm_binder=bool(cfg.get("rm_binder", False)),
            rm_binder_seq=bool(cfg.get("rm_binder_seq", True)),
            rm_binder_sc=bool(cfg.get("rm_binder_sc", True)),
            beta_loss_type=str(cfg.get("beta_loss_type", "strand")),
        )
        # Blind validation template: target template kept, binder template completely removed!
        st_blind, _ = engine.build_target_state(
            name=tname,
            target_pdb=tpdb,
            target_chain=target_chain,
            framework_pdb=framework_pdb,
            framework_chain=framework_chain,
            cdr_positions=cdr_pos,
            cdr_lengths=cfg["cdr_lengths"],
            hotspots=hs,
            rm_target_seq=False,
            rm_target_sc=False,
            rm_binder=True,
            rm_binder_seq=True,
            rm_binder_sc=True,
        )
        states.append(st)
        blind_states.append(st_blind)
        fw_seq = b_seq
        target_seqs.append("".join(AF2_ALPHABET[int(a)] if 0 <= int(a) < 20 else "A" for a in st.target_aatype))

    expected_len = sum(cfg["fw_lengths"]) + sum(cfg["cdr_lengths"])
    if cdr_positions is None and len(fw_seq) != expected_len:
        raise ValueError(
            f"Framework PDB length ({len(fw_seq)}) does not match sum(fw_lengths) + sum(cdr_lengths) = "
            f"{sum(cfg['fw_lengths'])} + {sum(cfg['cdr_lengths'])} = {expected_len} for preset '{preset_key}'. "
            "Pass explicit --fw-lengths / --cdr-lengths or cdr_positions matching your framework PDB."
        )

    do_relax = bool(relax) and (find_relax_binary() is not None)
    val_model = engine.model_names[-1]
    trajectories_out: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []

    boltz2_srv: Boltz2RefoldServer | None = None
    if refold_backend == "boltz2":
        if boltz2_weights is None:
            raise ValueError("--boltz2-weights is required when refold_backend='boltz2'")
        boltz2_srv = Boltz2RefoldServer(
            out_path / "refold_boltz2" / "serve",
            weights_dir=Path(boltz2_weights),
            exact_fp32=not fast_mode,
        )
        boltz2_srv.__enter__()

    try:
        for d_idx in range(int(num_designs)):
            d_name = f"germinal_{d_idx:04d}"
            # Stage 1: Native CUDA Hallucination
            hres: HallucinationResult = engine.run_trajectory(
                design_name=d_name,
                states=states,
                framework_seq=fw_seq,
                cdr_positions=cdr_pos,
                out_dir=out_path,
                run_cfg=cfg,
                seed=int(seed) + d_idx * 1009,
            )

            if skip_failed_trajectories and not hres.passed_gate:
                trajectories_out.append(
                    {
                        "design_name": d_name,
                        "sequence": hres.sequence,
                        "passed_hallucination_gate": hres.passed_gate,
                        "terminate_reason": hres.terminate_reason,
                        "plddt": hres.plddt,
                        "iptm": hres.iptm,
                        "ipae": hres.ipae,
                        "loss": hres.loss,
                        "lm_ll": hres.lm_ll,
                        "ablm_backend": hres.ablm_backend,
                        "hallucination_sec": hres.elapsed_sec,
                        "mpnn_sec": 0.0,
                        "mpnn_candidates": 0,
                        "skipped_stage2_3": True,
                        "pdb_paths": hres.pdb_paths,
                        "per_target_metrics": hres.per_target_metrics,
                    }
                )
                continue

            # Stage 2: Native CUDA AbMPNN / Multi-State MPNN Redesign
            t_mpnn0 = time.perf_counter()
            mpnn_seqs = run_abmpnn_multistate(
                hres.pdb_paths,
                mpnn_weights=abmpnn_weights,
                cdr_positions=cdr_pos,
                out_json=out_path / "mpnn" / f"{d_name}_mpnn.json",
                target_chain="A",
                binder_chain="B",
                fix_interface=bool(cfg.get("mpnn_fix_interface", True)),
                atom_distance_cutoff=float(cfg.get("atom_distance_cutoff", 3.0)),
                num_seqs=int(cfg.get("num_seqs", 16)),
                max_mpnn_sequences=int(cfg.get("max_mpnn_sequences", 4)),
                temperature=float(cfg.get("sampling_temp", 0.1)),
                omit_aas=str(cfg.get("omit_AAs") or "X") + "X",
                seed=int(seed) + d_idx * 10007,
                exclude_sequences={hres.sequence},
            )
            mpnn_sec = time.perf_counter() - t_mpnn0

            # Evaluate hallucinated sequence + top AbMPNN redesigned sequences in Stage 3
            seq_pool: list[dict[str, Any]] = [
                {"source": "hallucinated", "seq": hres.sequence, "mpnn_score": None, "seqid": 1.0}
            ]
            for s_i, m in enumerate(mpnn_seqs):
                seq_pool.append(
                    {
                        "source": f"abmpnn_{s_i}",
                        "seq": m["seq"],
                        "mpnn_score": m["score"],
                        "seqid": m["seqid"],
                    }
                )

            trajectories_out.append(
                {
                    "design_name": d_name,
                    "sequence": hres.sequence,
                    "passed_hallucination_gate": hres.passed_gate,
                    "terminate_reason": hres.terminate_reason,
                    "plddt": hres.plddt,
                    "iptm": hres.iptm,
                    "ipae": hres.ipae,
                    "loss": hres.loss,
                    "lm_ll": hres.lm_ll,
                    "ablm_backend": hres.ablm_backend,
                    "hallucination_sec": hres.elapsed_sec,
                    "mpnn_sec": mpnn_sec,
                    "mpnn_candidates": len(mpnn_seqs),
                    "pdb_paths": hres.pdb_paths,
                    "per_target_metrics": hres.per_target_metrics,
                }
            )

            # Stage 3: Blind Resident Co-Folding + Native CUDA cudesign-relax + Biophysical Scoring
            for s_idx, entry in enumerate(seq_pool):
                cand_id = f"{d_name}_{entry['source']}"
                refold_dir = out_path / "validated" / cand_id
                t_val0 = time.perf_counter()
                if boltz2_srv is not None:
                    fold_results: list[dict[str, Any]] = []
                    for k_t, tseq in enumerate(target_seqs):
                        spec = build_af3_job_spec(
                            f"{cand_id}_t{k_t}",
                            [
                                {"kind": "protein", "id": "A", "sequence": tseq},
                                {"kind": "protein", "id": "B", "sequence": entry["seq"]},
                            ],
                            seeds=[1],
                        )
                        rf = boltz2_srv.refold_job_spec(
                            spec,
                            refold_dir / f"{cand_id}_t{k_t}.cif",
                            work_dir=refold_dir / "work",
                        )
                        if not rf.ok:
                            raise RuntimeError(
                                f"Boltz-2 refolding failed for {cand_id}_t{k_t} (exit_code={rf.exit_code}, "
                                f"output_exists={rf.output_path.is_file()})."
                            )
                        b2_metrics = _parse_boltz2_confidences(
                            rf.output_path,
                            rf.confidences,
                            target_len=states[k_t].target_len,
                            binder_len=len(entry["seq"]),
                        )
                        fold_results.append(
                            {
                                "target_idx": k_t,
                                "target_name": states[k_t].name,
                                "pdb_path": str(rf.output_path),
                                **b2_metrics,
                            }
                        )
                else:
                    fold_results = _blind_refold_af2(
                        engine,
                        blind_states,
                        entry["seq"],
                        refold_dir,
                        cand_id,
                        val_model=val_model,
                        seed=int(seed) + d_idx * 97 + s_idx,
                    )

                per_target_bio: list[dict[str, Any]] = []
                for k_t, fres in enumerate(fold_results):
                    bio = score_interface_pyrosetta_free(
                        fres["pdb_path"],
                        target_chain="A",
                        binder_chain="B",
                        cdr_positions=cdr_pos,
                        cdr3_positions=cdr3_pos,
                        hotspots=hs_list[k_t],
                        reference_pdb=hres.pdb_paths[k_t],
                        relax=do_relax,
                        n_relax=n_relax,
                        compute_amber_dE=compute_amber_dE,
                    )
                    per_target_bio.append({**fres, **bio})

                # Multi-target conservative aggregation: worst ipTM/pLDDT/SC/dSASA across targets
                min_iptm = min(x["external_iptm"] for x in per_target_bio)
                min_plddt = min(x["external_plddt"] for x in per_target_bio)
                min_ipsae = min(x["ipsae"] for x in per_target_bio)
                max_clashes = max(x["clashes"] for x in per_target_bio)
                min_dsasa = min(x["interface_dSASA"] for x in per_target_bio)
                min_sc = min(x["interface_sc"] for x in per_target_bio)
                min_hbonds = min(x["interface_hbonds"] for x in per_target_bio)
                mean_score = 0.5 * min_iptm + 0.3 * min_plddt + 0.2 * min_ipsae

                all_candidates.append(
                    {
                        "design_id": cand_id,
                        "parent_design": d_name,
                        "source": entry["source"],
                        "sequence": entry["seq"],
                        "mpnn_score": entry["mpnn_score"],
                        "seqid": entry["seqid"],
                        "ranking_score": float(mean_score),
                        "min_external_iptm": float(min_iptm),
                        "min_external_plddt": float(min_plddt),
                        "min_ipsae": float(min_ipsae),
                        "max_clashes": int(max_clashes),
                        "min_interface_dSASA": float(min_dsasa),
                        "min_interface_sc": float(min_sc),
                        "min_interface_hbonds": int(min_hbonds),
                        "validation_sec": time.perf_counter() - t_val0,
                        "per_target": per_target_bio,
                    }
                )
    finally:
        if boltz2_srv is not None:
            boltz2_srv.__exit__(None, None, None)

    all_candidates.sort(key=lambda c: c["ranking_score"], reverse=True)

    manifest = {
        "engine": "germinal-multi" if n_targets >= 2 else "germinal",
        "preset": preset_key,
        "mode": "bf16-fast" if fast_mode else "fp32-exact",
        "num_targets": n_targets,
        "targets": [str(p) for p in target_pdbs],
        "framework": str(framework_pdb),
        "refold_backend": refold_backend,
        "relax_enabled": do_relax,
        "elapsed_sec": time.perf_counter() - t_total0,
        "trajectories": trajectories_out,
        "candidates": all_candidates,
    }
    (out_path / "germinal_results.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
