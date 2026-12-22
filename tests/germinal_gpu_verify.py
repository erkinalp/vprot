"""End-to-End GPU Verification & Benchmark for Native CUDA Germinal, Germinal-multi, and vprot-relax."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import vprot
from vprot.design.germinal.hallucination import GerminalDesignEngine, compute_cdr_positions
from vprot.design.relax.biophysics import relax_structure, score_interface_pyrosetta_free

ROOT = Path(__file__).resolve().parents[1]
AF2_WEIGHTS = ROOT / "weights" / "alphafold"
ABMPNN_WEIGHTS = ROOT / "weights" / "germinal" / "abmpnn.cudw"


def gpu_mem_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return -1.0


def test_cudesign_relax() -> None:
    print("\n=== [1/4] Native CUDA Amber99SB GPU Relaxer (`vprot-relax`) ===")
    pdl1_pdb = ROOT / "third_party/germinal/pdbs/pdl1.pdb"
    with tempfile.TemporaryDirectory(prefix="cudesign_relax_gpu_") as tmp:
        out_pdb = Path(tmp) / "pdl1_relaxed.pdb"
        ro = relax_structure(pdl1_pdb, out_pdb, n_relax=1, seed=0)
        print(
            f"  [PASS] pdl1.pdb relaxed in {ro.seconds*1000:.1f} ms | "
            f"E: {ro.initial_energy:.1f} -> {ro.final_energy:.1f} kcal/mol | "
            f"rmsd={ro.rmsd:.3f} A | passes={ro.passes} | violations={ro.residues_with_violations}"
        )
        assert ro.residues_with_violations == 0
        assert ro.final_energy < ro.initial_energy


def test_fast_vs_exact_grad_parity() -> None:
    print("\n=== [2/4] Germinal AF2-Multimer --fast (BF16) vs --exact (FP32) Gradient Parity ===")
    pdl1 = ROOT / "third_party/germinal/pdbs/pdl1.pdb"
    nb = ROOT / "third_party/germinal/pdbs/nb.pdb"
    cdr_pos, _ = compute_cdr_positions([25, 17, 38, 14], [11, 8, 18])

    eng_fast = GerminalDesignEngine(AF2_WEIGHTS, design_models=(0,), num_recycles=1, use_bf16=True)
    st_f, fw_seq = eng_fast.build_target_state(
        name="pdl1", target_pdb=pdl1, target_chain="A", framework_pdb=nb, framework_chain=None,
        cdr_positions=cdr_pos, cdr_lengths=[11, 8, 18], hotspots="A56",
    )
    eng_exact = GerminalDesignEngine(AF2_WEIGHTS, design_models=(0,), num_recycles=1, use_bf16=False)
    st_e, _ = eng_exact.build_target_state(
        name="pdl1", target_pdb=pdl1, target_chain="A", framework_pdb=nb, framework_chain=None,
        cdr_positions=cdr_pos, cdr_lengths=[11, 8, 18], hotspots="A56",
    )

    bL = len(fw_seq)
    rng = np.random.default_rng(7)
    logits = jnp.asarray(rng.normal(0.0, 0.1, size=(bL, 20)), dtype=jnp.float32)
    cdr_mask = np.zeros((bL,), dtype=np.float32)
    cdr_mask[cdr_pos] = 1.0
    cdr_mask_j = jnp.asarray(cdr_mask)
    from vprot.design.germinal.hallucination import AF2_AA_TO_IDX
    fw_oh = jax.nn.one_hot(jnp.asarray([AF2_AA_TO_IDX.get(c, 0) for c in fw_seq]), 20, dtype=jnp.float32)
    t_oh = jax.nn.one_hot(jnp.asarray(st_f.target_aatype), 20, dtype=jnp.float32)
    omit_b = jnp.zeros((20,), dtype=jnp.float32)
    weights = {"plddt": 1.0, "i_plddt": 1.0, "pae": 0.1, "i_pae": 0.5, "con": 0.1, "i_con": 0.2, "i_ptm": 0.7, "rg": 0.1, "helix": 0.1, "beta_strand": 0.1}
    loss_cfg = {"use_pos_distance": True, "framework_contact_loss": True, "framework_contact_offset": 1.0}

    # Warmup + time steady-state val_and_grad
    loss_f, grad_f, agg_f, _ = eng_fast._eval_states(
        [st_f], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
        model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
        rng_key=jax.random.PRNGKey(0), weights=weights, loss_cfg=loss_cfg, backprop=True,
    )
    t0 = time.perf_counter()
    loss_f, grad_f, agg_f, _ = eng_fast._eval_states(
        [st_f], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
        model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
        rng_key=jax.random.PRNGKey(0), weights=weights, loss_cfg=loss_cfg, backprop=True,
    )
    dt_fast_ms = (time.perf_counter() - t0) * 1000.0

    loss_e, grad_e, agg_e, _ = eng_exact._eval_states(
        [st_e], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
        model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
        rng_key=jax.random.PRNGKey(0), weights=weights, loss_cfg=loss_cfg, backprop=True,
    )
    t1 = time.perf_counter()
    loss_e, grad_e, agg_e, _ = eng_exact._eval_states(
        [st_e], [t_oh], logits, fw_oh, cdr_mask_j, omit_b,
        model_name="model_1_multimer_v3", soft=0.5, hard=0.0, temp=1.0,
        rng_key=jax.random.PRNGKey(0), weights=weights, loss_cfg=loss_cfg, backprop=True,
    )
    dt_exact_ms = (time.perf_counter() - t1) * 1000.0

    assert grad_f is not None and grad_e is not None
    gf, ge = grad_f.ravel().astype(np.float64), grad_e.ravel().astype(np.float64)
    cos = float(np.dot(gf, ge) / (np.linalg.norm(gf) * np.linalg.norm(ge) + 1e-12))
    print(
        f"  [PASS] loss_fast={loss_f:.4f} vs loss_exact={loss_e:.4f} (diff={abs(loss_f-loss_e):.4f}) | "
        f"grad_cos={cos:.6f} | step_fast={dt_fast_ms:.1f} ms vs step_exact={dt_exact_ms:.1f} ms "
        f"({dt_exact_ms/dt_fast_ms:.2f}x)"
    )
    assert np.isfinite(loss_f) and np.isfinite(loss_e)
    assert abs(loss_f - loss_e) < 0.05, f"BF16 vs FP32 loss mismatch: {abs(loss_f - loss_e)}"
    assert cos > 0.94, f"BF16 vs FP32 gradient cosine too low: {cos}"


def test_e2e_germinal_single_target() -> None:
    print("\n=== [3/4] End-to-End 3-Stage Germinal (VHH -> PD-L1, --fast, PyRosetta-free) ===")
    pdl1 = ROOT / "third_party/germinal/pdbs/pdl1.pdb"
    nb = ROOT / "third_party/germinal/pdbs/nb.pdb"
    with tempfile.TemporaryDirectory(prefix="cudesign_germ_e2e_") as tmp:
        res = vprot.run(
            "vprot-germinal",
            out_dir=Path(tmp) / "out_germ",
            target=pdl1,
            framework=nb,
            hotspots="A56",
            preset="vhh",
            num_designs=1,
            logits_steps=20,
            softmax_steps=10,
            search_steps=3,
            recycles=1,
            seqs_per_design=8,
            max_mpnn_sequences=2,
            ablm_model="germline",
            relax=True,
            compute_amber_dE=True,
            seed=42,
        )
        assert res.exit_code == 0
        assert len(res.candidates) >= 1
        top = res.candidates[0]
        pt0 = top["per_target"][0]
        assert pt0["amber_dE"] is not None and np.isfinite(pt0["amber_dE"])
        assert np.isfinite(pt0["pdockq2"]) and np.isfinite(pt0["ipsae"])
        print(
            f"  [PASS] Germinal VHH->PDL1 complete in {res.elapsed_sec:.2f} s | "
            f"candidates={len(res.candidates)} | top={top['design_id']} | "
            f"pLDDT={top['min_external_plddt']:.3f} | ipTM={top['min_external_iptm']:.3f} | "
            f"pDockQ2={pt0['pdockq2']:.3f} | ipSAE={top['min_ipsae']:.3f} | "
            f"dSASA={top['min_interface_dSASA']:.1f} | SC={top['min_interface_sc']:.3f} | "
            f"hbonds={top['min_interface_hbonds']} | unsat={pt0['interface_delta_unsat_hbonds']} | "
            f"clashes={top['max_clashes']} | sap={pt0['sap_max']:.2f} | "
            f"amber_dE={pt0['amber_dE']:.1f} kcal/mol | relax_ms={pt0['relax']['seconds']*1000:.1f} | "
            f"gpu_used={gpu_mem_mib():.0f} MiB"
        )
        assert (Path(tmp) / "out_germ" / "vprot_run.json").is_file()
        assert (Path(tmp) / "out_germ" / "germinal_results.json").is_file()


def test_e2e_germinal_multi_egfr() -> None:
    print("\n=== [4/4] End-to-End 3-Stage Germinal-multi (2-Target EGFR WT+Mutant scFv, PCGrad + Multi-State AbMPNN) ===")
    egfr_wt = ROOT / "third_party/germinal-multi/pdbs/egfr_diii.pdb"
    egfr_mut = ROOT / "third_party/germinal-multi/pdbs/egfr_diii_challenge.pdb"
    scfv = ROOT / "third_party/germinal-multi/pdbs/scfv.pdb"
    with tempfile.TemporaryDirectory(prefix="cudesign_gmulti_e2e_") as tmp:
        res = vprot.run(
            "vprot-germinal-multi",
            out_dir=Path(tmp) / "out_gmulti",
            targets=[egfr_wt, egfr_mut],
            framework=scfv,
            hotspots="A43,A98,A133",
            preset="scfv",
            num_designs=1,
            logits_steps=15,
            softmax_steps=6,
            search_steps=2,
            recycles=1,
            seqs_per_design=8,
            max_mpnn_sequences=2,
            ablm_model="germline",
            multi_grad_merge_method="pcgrad",
            relax=True,
            seed=42,
        )
        assert res.exit_code == 0
        assert len(res.candidates) >= 1
        top = res.candidates[0]
        assert len(top["per_target"]) == 2
        print(
            f"  [PASS] Germinal-multi scFv->EGFR(WT+Mut) complete in {res.elapsed_sec:.2f} s | "
            f"candidates={len(res.candidates)} | top={top['design_id']} | "
            f"min_pLDDT={top['min_external_plddt']:.3f} | min_ipTM={top['min_external_iptm']:.3f} | "
            f"min_dSASA={top['min_interface_dSASA']:.1f} | min_SC={top['min_interface_sc']:.3f} | "
            f"max_clashes={top['max_clashes']} | gpu_used={gpu_mem_mib():.0f} MiB"
        )
        assert (Path(tmp) / "out_gmulti" / "vprot_run.json").is_file()
        assert (Path(tmp) / "out_gmulti" / "germinal_results.json").is_file()


def main() -> None:
    test_cudesign_relax()
    test_fast_vs_exact_grad_parity()
    test_e2e_germinal_single_target()
    test_e2e_germinal_multi_egfr()
    print("\nALL GERMINAL, GERMINAL-MULTI, AND CUDESIGN-RELAX GPU CHECKS PASSED!")


if __name__ == "__main__":
    main()
