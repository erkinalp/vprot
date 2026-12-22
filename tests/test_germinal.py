"""CPU unit tests for Germinal, Germinal-multi, AbLM guidance, biophysical scoring, and Hub integration."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vprot
from vprot.cli import main as cli_main
from vprot.design.germinal.ablm import GermlinePriorGuidance, make_ablm_guidance
from vprot.design.germinal.hallucination import compute_cdr_positions
from vprot.design.germinal.losses import (
    ablm_scale_schedule,
    build_beta_sheet_masks,
    compute_germinal_losses,
    merge_target_gradients,
    mgda,
    normalize_ablm_grad,
    pcgrad,
)
from vprot.design.relax.biophysics import (
    cif_to_pdb,
    compute_ipsae,
    compute_kabsch_rmsd,
    compute_pdockq2,
    compute_shrake_rupley_sasa,
    parse_structure_atoms,
    score_interface_pyrosetta_free,
)


def test_cdr_position_derivation_vhh_and_scfv() -> None:
    vhh_pos, vhh_per = compute_cdr_positions([25, 17, 38, 14], [11, 8, 18])
    assert len(vhh_per) == 3
    assert vhh_per[0] == list(range(25, 36))
    assert vhh_per[1] == list(range(53, 61))
    assert vhh_per[2] == list(range(99, 117))
    assert len(vhh_pos) == 37

    scfv_pos, scfv_per = compute_cdr_positions([25, 17, 38, 52, 17, 36, 10], [8, 8, 13, 6, 3, 9])
    assert len(scfv_per) == 6
    assert len(scfv_pos) == 47
    assert sum([25, 17, 38, 52, 17, 36, 10]) + sum([8, 8, 13, 6, 3, 9]) == 242


def test_pcgrad_mgda_and_target_merge_math() -> None:
    # Conflicting vectors (dot < 0): pcgrad must project out conflicting component symmetrically
    g1 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    g2 = np.array([[-1.0, 0.5], [0.0, 0.0]], dtype=np.float32)
    comb, g1p, g2p = pcgrad(g1, g2)
    assert np.dot(g1p.ravel(), g2.ravel()) == pytest.approx(0.0, abs=1e-6)
    assert np.dot(g2p.ravel(), g1.ravel()) == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(comb, g1p + g2p, atol=1e-6)

    # Non-conflicting vectors: pcgrad returns exact sum
    g3 = np.array([[1.0, 2.0]], dtype=np.float32)
    g4 = np.array([[0.5, 1.0]], dtype=np.float32)
    comb2, _, _ = pcgrad(g3, g4)
    assert np.allclose(comb2, g3 + g4, atol=1e-6)

    # MGDA exact 2-task minimum-norm point: w0*g1 + (1-w0)*g2 orthogonal to (g1 - g2)
    w, g_mgda = mgda([g1, g2])
    assert w.shape == (2,)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-7)
    assert np.all(w >= 0.0)
    if 0.0 < w[0] < 1.0:
        assert np.dot(g_mgda.ravel(), (g1 - g2).ravel()) == pytest.approx(0.0, abs=1e-5)

    # Multi-target merge: pcgrad for K=2 and K=3, sum for K=3
    g5 = np.array([[0.2, -0.3], [0.1, 0.4]], dtype=np.float32)
    m2 = merge_target_gradients([g1, g2], method="pcgrad")
    assert np.allclose(m2, comb, atol=1e-6)
    m3 = merge_target_gradients([g1, g2, g5], method="sum")
    assert np.allclose(m3, g1 + g2 + g5, atol=1e-6)
    m3_pc = merge_target_gradients([g1, g2, g5], method="pcgrad")
    assert m3_pc.shape == g1.shape and np.all(np.isfinite(m3_pc))
    # Pairwise PCGrad with conflicting g1 & g2 must differ from raw sum
    assert not np.allclose(m3_pc, g1 + g2 + g5, atol=1e-4)

    # Norm scaling & ablm_scale_schedule
    normed = normalize_ablm_grad(g2, g1)
    assert np.linalg.norm(normed) == pytest.approx(np.linalg.norm(g1), rel=1e-5)
    assert ablm_scale_schedule([0.0, 0.2, 0.4, 1.0], 0, 60, 0.0, is_softmax_phase=False) == pytest.approx(0.2 / 60, rel=1e-5)
    assert ablm_scale_schedule([0.0, 0.2, 0.4, 1.0], 10, 35, 1.0, is_softmax_phase=True) == pytest.approx(0.4, rel=1e-5)


def test_germline_ablm_finite_difference_gradient() -> None:
    fw = "QVQLVESGGGLVQAGGSLRLSCAAS" + "AAAAAAAAAA" + "WFRQAPGKEREFVAA"
    cdrs = list(range(25, 35))
    ablm = GermlinePriorGuidance(fw, cdrs, species="[CAMEL]", temp=0.6, omit_aas="C")
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 0.5, size=(len(fw), 20)).astype(np.float64)
    grad, ll = ablm.get_grad(logits)
    assert np.isfinite(ll)
    # Framework gradients must be strictly zero
    assert np.max(np.abs(grad[:25])) == 0.0
    assert np.max(np.abs(grad[35:])) == 0.0

    # Check analytical gradient against central finite differences on CDR positions
    def eval_loss(lg: np.ndarray) -> float:
        z = lg / ablm.tau
        z = z - np.max(z, axis=-1, keepdims=True)
        p = np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True)
        return float(-np.mean(np.sum(p * ablm.log_target_p, axis=-1)))

    eps = 1e-5
    max_err = 0.0
    for pos in (25, 29, 34):
        for aa in (0, 7, 15, 18):
            lp = logits.copy()
            lm = logits.copy()
            lp[pos, aa] += eps
            lm[pos, aa] -= eps
            fd = (eval_loss(lp) - eval_loss(lm)) / (2.0 * eps)
            max_err = max(max_err, abs(fd - float(grad[pos, aa])))
    assert max_err < 1e-5, f"GermlinePriorGuidance gradient mismatch: {max_err}"

    # Auto backend cleanly resolves without raising when PyTorch/IgLM/AbLang are absent
    auto_ablm = make_ablm_guidance("auto", framework_seq=fw, cdr_positions=cdrs)
    g_auto, _ = auto_ablm.get_grad(logits.astype(np.float32))
    assert g_auto.shape == (len(fw), 20)

    # Explicit iglm request must raise actionable ImportError when iglm is not installed
    try:
        import iglm  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="iglm"):
            make_ablm_guidance("iglm", framework_seq=fw, cdr_positions=cdrs)


def test_germinal_jax_losses_differentiable_and_finite() -> None:
    tL, bL = 16, 20
    L = tL + bL
    rng = np.random.default_rng(123)
    atom37 = jnp.asarray(rng.normal(0.0, 5.0, size=(L, 37, 3)), dtype=jnp.float32)
    plddt_l = jnp.asarray(rng.normal(0.0, 1.0, size=(L, 50)), dtype=jnp.float32)
    pae_l = jnp.asarray(rng.normal(0.0, 1.0, size=(L, L, 64)), dtype=jnp.float32)
    dgram_l = jnp.asarray(rng.normal(0.0, 1.0, size=(L, L, 64)), dtype=jnp.float32)

    seq_mask = jnp.ones((L,), dtype=jnp.float32)
    res_idx = jnp.concatenate([jnp.arange(tL), jnp.arange(bL)]).astype(jnp.int32)
    asym_id = jnp.concatenate([jnp.ones(tL), jnp.full(bL, 2)]).astype(jnp.int32)
    t_mask = jnp.concatenate([jnp.ones(tL), jnp.zeros(bL)])
    b_mask = 1.0 - t_mask
    cdr_mask = jnp.zeros((L,), dtype=jnp.float32).at[tL + 4 : tL + 12].set(1.0)
    fw_mask = b_mask * (1.0 - cdr_mask)
    hs_mask = jnp.zeros((L,), dtype=jnp.float32).at[2:6].set(1.0)
    cb_xyz = atom37[:, 1, :]
    cb_mask = b_mask
    fw_pair = jnp.outer(fw_mask, fw_mask)
    bs_masks_np, bs_gids_np = build_beta_sheet_masks(L, list(range(tL + 4, tL + 12)), [8])
    bs_masks = jnp.asarray(bs_masks_np, dtype=jnp.float32)
    bs_gids = jnp.asarray(bs_gids_np, dtype=jnp.int32)

    weights = {
        "plddt": 1.0, "i_plddt": 1.0, "pae": 0.1, "i_pae": 0.5, "con": 0.1,
        "i_con": 0.2, "dgram_cce": 0.01, "i_ptm": 0.7, "rg": 0.1, "helix": 0.1,
        "beta_strand": 0.1, "termini": 0.1,
    }
    cfg = {
        "use_pos_distance": True, "intra_contact_distance": 14.0, "inter_contact_distance": 20.0,
        "intra_contact_number": 2, "inter_contact_number": 10,
        "framework_contact_loss": True, "framework_contact_offset": 1.0,
    }

    def _fn(a37, pl, pa, dg):
        loss, metrics = compute_germinal_losses(
            a37, pl, pa, dg,
            seq_mask=seq_mask, residue_index=res_idx, asym_id=asym_id,
            target_mask=t_mask, binder_mask=b_mask, cdr_mask=cdr_mask, fw_mask=fw_mask,
            hotspot_mask=hs_mask, true_cb_xyz=cb_xyz, true_cb_mask=cb_mask,
            fw_pair_mask=fw_pair, weights=weights, cfg=cfg, beta_sheet_masks=bs_masks, beta_sheet_group_ids=bs_gids,
        )
        return loss, metrics

    (loss_v, metrics), grads = jax.value_and_grad(_fn, argnums=(0, 1, 2, 3), has_aux=True)(
        atom37, plddt_l, pae_l, dgram_l
    )
    assert np.isfinite(float(loss_v))
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
        assert float(np.linalg.norm(np.asarray(g))) > 0.0
    assert 0.0 <= float(metrics["binder_plddt"]) <= 1.0
    assert 0.0 <= float(metrics["iptm_score"]) <= 1.0


def test_biophysics_kabsch_sasa_pdockq2_ipsae_and_interface_scorer() -> None:
    rng = np.random.default_rng(42)
    pts = rng.normal(0.0, 10.0, size=(30, 3))
    # Random proper rotation + translation -> Kabsch RMSD must be ~0
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    pts_rot = pts @ q.T + np.array([5.0, -3.0, 8.0])
    assert compute_kabsch_rmsd(pts, pts_rot) < 1e-12

    # Single carbon sphere SASA = 4*pi*(1.7 + 1.4)^2
    sasa_1 = compute_shrake_rupley_sasa(np.zeros((1, 3)), ["C"], probe_radius=1.4, n_sphere_points=92)
    assert sasa_1[0] == pytest.approx(4.0 * np.pi * (3.1 ** 2), rel=1e-5)

    # pDockQ2 & ipSAE on synthetic tight low-PAE interface (80+80 residues -> d0 ~ 3.2 Å)
    n_chain = 80
    ca = np.zeros((2 * n_chain, 3), dtype=np.float64)
    ca[:n_chain, 0] = np.arange(n_chain) * 3.8
    ca[n_chain:, 0] = np.arange(n_chain) * 3.8
    ca[n_chain:, 1] = 5.5
    plddt = np.full(2 * n_chain, 0.92)
    pae = np.full((2 * n_chain, 2 * n_chain), 2.5)
    t_m = np.arange(2 * n_chain) < n_chain
    b_m = ~t_m
    assert compute_pdockq2(plddt, pae, ca, t_m, b_m) > 0.5
    assert compute_ipsae(pae, t_m, b_m) > 0.5

    # Real complex scoring on shipped Fab PDB
    fab_pdb = Path("third_party/RFantibody/scripts/examples/example_inputs/hu-4D5-8_Fv.pdb")
    if fab_pdb.is_file():
        scores = score_interface_pyrosetta_free(fab_pdb, target_chain="L", binder_chain="H")
        assert scores["clashes"] == 0
        assert scores["interface_dSASA"] > 500.0
        assert scores["interface_hbonds"] >= 1
        assert scores["interface_nres"] >= 5


def test_hub_germinal_and_germinal_multi_dry_run_and_cli(tmp_path: Path, capsys) -> None:
    engines = vprot.list_engines()
    assert "vprot-germinal" in engines and "vprot-germinal-multi" in engines

    # Dry-run single-target vprot-germinal
    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-germinal",
            "--target",
            "third_party/germinal/pdbs/pdl1.pdb",
            "--framework",
            "third_party/germinal/pdbs/nb.pdb",
            "--hotspots",
            "A56",
            "--out-dir",
            str(tmp_path / "out_germ"),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-germinal" in out and "precision=fast" in out
    assert not (tmp_path / "out_germ").exists()

    # Dry-run multi-target vprot-germinal-multi with `--exact`
    rc2 = cli_main(
        [
            "run",
            "--engine",
            "vprot-germinal-multi",
            "--targets",
            "third_party/germinal-multi/pdbs/egfr_diii.pdb",
            "third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb",
            "--framework",
            "third_party/germinal-multi/pdbs/scfv.pdb",
            "--hotspots",
            "A43,A98,A133",
            "--out-dir",
            str(tmp_path / "out_gmulti"),
            "--exact",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "engine=vprot-germinal-multi" in out2 and "precision=exact" in out2

    # Reject vprot-germinal-multi with < 2 targets
    with pytest.raises(ValueError, match="at least 2 target PDBs"):
        vprot.run(
            "vprot-germinal-multi",
            out_dir=tmp_path / "bad_multi",
            target="third_party/germinal/pdbs/pdl1.pdb",
            framework="third_party/germinal/pdbs/nb.pdb",
            dry_run=True,
        )


def test_cif_to_pdb_and_boltz2_confidence_parser(tmp_path: Path) -> None:
    from vprot.design.germinal.pipeline import _parse_boltz2_confidences

    cif_text = (
        "data_test\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.B_iso_or_equiv\n"
        "ATOM 1 C CA . ALA A 1 0.0 0.0 0.0 92.0\n"
        "ATOM 2 C CA . ALA A 2 3.8 0.0 0.0 90.0\n"
        "ATOM 3 C CA . GLY B 1 0.0 5.5 0.0 88.0\n"
        "ATOM 4 C CA . GLY B 2 3.8 5.5 0.0 91.0\n"
    )
    cif_path = tmp_path / "pred.cif"
    cif_path.write_text(cif_text, encoding="utf-8")
    pdb_out = cif_to_pdb(cif_path, tmp_path / "pred.pdb")
    atoms = parse_structure_atoms(pdb_out)
    assert atoms.num_residues == 4
    assert list(atoms.res_chain) == ["A", "A", "B", "B"]

    # Write matching cf-af3 *_confidences.json and verify real metrics parsed
    pae = [[1.0, 1.5, 2.2, 2.5], [1.5, 1.0, 2.4, 2.1], [2.2, 2.4, 1.0, 1.2], [2.5, 2.1, 1.2, 1.0]]
    (tmp_path / "pred_confidences.json").write_text(
        json.dumps({"pae": pae, "atom_plddts": [92.0, 90.0, 88.0, 91.0]}),
        encoding="utf-8",
    )
    parsed = _parse_boltz2_confidences(
        cif_path,
        {"iptm": 0.81, "ptm": 0.84, "mean_plddt": 90.25, "chain_plddt": [91.0, 89.5]},
        target_len=2,
        binder_len=2,
    )
    assert parsed["external_iptm"] == pytest.approx(0.81)
    assert parsed["external_plddt"] == pytest.approx(0.895)
    assert parsed["external_ipae"] == pytest.approx(2.3, rel=1e-4)
    assert parsed["pdockq2"] > 0.5
    # With nr=2 (<27), d0 = 1.24*(27-15)^(1/3) - 1.8 ~= 1.038 Å -> ipSAE ~= 0.177
    assert parsed["ipsae"] == pytest.approx(0.1772, abs=1e-3)
