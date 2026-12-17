#!/usr/bin/env python3
"""
Lossless CPU Oracle Verification for Native C++ AbPose Featurizer (`ab_pose.hpp`).

Compares `./build/cudesign-rfab featurize-verify` directly against upstream
`RosettaCommons/RFantibody` `AbSampler.sample_init()` + `AbSampler._preprocess()`
on BOTH:
  1. VHH Nanobody (`h-NbBCII10.pdb` + `rsv_site3.pdb`) — shrinking + keeping + expanding loops
  2. Fab H+L (`hu-4D5-8_Fv.pdb` + `rsv_site3.pdb`) — H+L interchain_mask + 6 CDR loops

Verifies:
  - Exact L, binderlen, and 1-indexed CDR loop maps (H1..L3)
  - Bit-exact (max_abs == 0.0) idx, loop_mask, target_mask, diffusion_mask,
    interchain_mask, hotspots, seq_T_onehot, and t1d_init
  - Lossless (< 1e-5) xyz_true_bb (centered on target CA CoM) and alpha_t_init
"""

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parent.parent
RFAB_SRC = ROOT / "third_party" / "RFantibody" / "src"
sys.path.insert(0, str(RFAB_SRC))

from rfantibody.rfdiffusion.inference import model_runners  # noqa: E402

EXAMPLE_DIR = ROOT / "third_party" / "RFantibody" / "scripts" / "examples" / "example_inputs"
RFDIFF_CKPT = ROOT / "weights" / "rfantibody" / "RFdiffusion_Ab.pt"
CONF_DIR = ROOT / "third_party" / "RFantibody" / "scripts" / "config" / "inference"
BIN_RFAB = ROOT / "build" / "cudesign-rfab"


def run_case(name: str, target_pdb: Path, framework_pdb: Path, design_loops: list[str], hotspots: list[str]):
    print(f"\n=== Oracle Verification: {name} ===")
    print(f"  target={target_pdb.name} framework={framework_pdb.name}")
    print(f"  design_loops={design_loops} hotspots={hotspots}")

    random.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(ROOT / "tmp" / "igso3_cache", exist_ok=True)
    orig_cwd = os.getcwd()
    os.chdir(ROOT / "tmp" / "igso3_cache")

    overrides = [
        "inference.deterministic=True",
        f"inference.ckpt_override_path={RFDIFF_CKPT}",
        f"antibody.target_pdb={target_pdb}",
        f"antibody.framework_pdb={framework_pdb}",
        "antibody.design_loops=[" + ",".join(design_loops) + "]",
        "ppi.hotspot_res=[" + ",".join(hotspots) + "]",
        "diffuser.T=50",
        "inference.num_designs=1",
    ]

    with initialize_config_dir(version_base=None, config_dir=str(CONF_DIR)):
        conf = compose(config_name="antibody", overrides=overrides)

    # Monkey-patch load_model so we do pure CPU AbPose/AbSampler featurization with zero GPU!
    orig_load_model = model_runners.AbSampler.load_model

    def _cpu_noop_load_model(self):
        self.device = torch.device("cpu")
        return None

    model_runners.AbSampler.load_model = _cpu_noop_load_model
    try:
        sampler = model_runners.AbSampler(conf)
        x_init, seq_init = sampler.sample_init()
        # Upstream _preprocess at t=T (50)
        msa_masked, msa_full, seq_in, xt_in, idx_pdb, t1d, t2d, xyz_t, alpha_t = sampler._preprocess(
            seq_init, x_init, t=50
        )
    finally:
        model_runners.AbSampler.load_model = orig_load_model
        os.chdir(orig_cwd)

    pose = sampler.pose
    item = sampler.ab_item
    L = pose.length()
    binderlen = pose.binder_len()

    # Read exact sampled loop lengths & 1-indexed CDR dict from upstream AbPose
    forced_parts = []
    py_cdr_dict = {}
    comb_masks = pose.combine_loop_masks()
    for lp in ["L1", "L2", "L3", "H1", "H2", "H3"]:
        mask = comb_masks[lp]
        idxs = [int(i) + 1 for i in np.where(mask.cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask))[0]]
        py_cdr_dict[lp] = idxs
        if len(idxs) > 0:
            forced_parts.append(f"{lp}:{len(idxs)}")
    forced_csv = ",".join(forced_parts)
    print(f"  Upstream L={L} binderlen={binderlen} forced_lengths={forced_csv}")

    # Upstream xyz_true centered on diffusion_mask (target) CA CoM (float64 CoM matches C++ double accumulation)
    xyz_true_bb = item.inputs.xyz_true[:, :3, :].cpu().numpy().astype(np.float32)
    diff_mask = sampler.diffusion_mask.cpu().numpy().astype(np.uint8)
    tgt_com = xyz_true_bb[diff_mask.astype(bool), 1, :].astype(np.float64).mean(axis=0, keepdims=True)
    xyz_true_centered = (xyz_true_bb.astype(np.float64) - tgt_com[:, None, :]).astype(np.float32)

    # Upstream x_init backbone [L, 3, 3]
    x_init_bb = x_init[:, :3, :].cpu().numpy().astype(np.float32)

    # Extract upstream reference tensors
    py_seq_oh = seq_init.cpu().numpy().astype(np.float32)
    py_idx = idx_pdb[0].cpu().numpy().astype(np.int32)
    py_loop_mask = item.loop_mask.cpu().numpy().astype(np.uint8)
    py_target_mask = item.target_mask.cpu().numpy().astype(np.uint8)
    py_interchain_mask = item.interchain_mask.cpu().numpy().astype(np.uint8)
    py_hotspots = item.hotspots.cpu().numpy().astype(np.float32)
    py_t1d = t1d[0, 0].cpu().numpy().astype(np.float32)
    py_alpha_t = alpha_t[0, 0].cpu().numpy().astype(np.float32)

    with tempfile.TemporaryDirectory(dir=str(ROOT / "tmp")) as tmpdir:
        tmp = Path(tmpdir)
        x_ov_path = tmp / "py_x_init_bb.f32"
        x_init_bb.tofile(x_ov_path)

        cmd = [
            str(BIN_RFAB),
            "featurize-verify",
            "--target", str(target_pdb),
            "--framework", str(framework_pdb),
            "--design-loops", ",".join(design_loops),
            "--hotspots", ",".join(hotspots),
            "--forced-lengths", forced_csv,
            "--xyz-init-override", str(x_ov_path),
            "--T", "50",
            "--seed", "0",
            "--out-dir", str(tmp),
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(" ", res.stdout.strip())

        meta = json.loads((tmp / "cu_meta.json").read_text())
        assert meta["L"] == L, f"L mismatch: {meta['L']} != {L}"
        assert meta["binderlen"] == binderlen, f"binderlen mismatch: {meta['binderlen']} != {binderlen}"
        for lp in ["L1", "L2", "L3", "H1", "H2", "H3"]:
            assert meta["cdr_dict"][lp] == py_cdr_dict[lp], (
                f"CDR {lp} mismatch: C++={meta['cdr_dict'][lp]} vs Py={py_cdr_dict[lp]}"
            )

        def load_f32(fname, shape):
            return np.fromfile(tmp / fname, dtype=np.float32).reshape(shape)

        def load_u8(fname, shape):
            return np.fromfile(tmp / fname, dtype=np.uint8).reshape(shape)

        def load_i32(fname, shape):
            return np.fromfile(tmp / fname, dtype=np.int32).reshape(shape)

        cu_xyz_true = load_f32("cu_xyz_true_bb.f32", (L, 3, 3))
        cu_seq_oh = load_f32("cu_seq_T_onehot.f32", (L, 22))
        cu_idx = load_i32("cu_idx.i32", (L,))
        cu_loop_mask = load_u8("cu_loop_mask.u8", (L,))
        cu_target_mask = load_u8("cu_target_mask.u8", (L,))
        cu_diff_mask = load_u8("cu_diffusion_mask.u8", (L,))
        cu_ic_mask = load_u8("cu_interchain_mask.u8", (L, L))
        cu_hotspots = load_f32("cu_hotspots.f32", (L,))
        cu_t1d = load_f32("cu_t1d_init.f32", (L, 23))
        cu_alpha_t = load_f32("cu_alpha_t_init.f32", (L, 30))

        # Verify bit-exact discrete tensors
        exact_checks = [
            ("idx", cu_idx, py_idx),
            ("loop_mask", cu_loop_mask, py_loop_mask),
            ("target_mask", cu_target_mask, py_target_mask),
            ("diffusion_mask", cu_diff_mask, diff_mask),
            ("interchain_mask", cu_ic_mask, py_interchain_mask),
            ("hotspots", cu_hotspots, py_hotspots),
            ("seq_T_onehot", cu_seq_oh, py_seq_oh),
            ("t1d_init", cu_t1d, py_t1d),
        ]
        for label, a, b in exact_checks:
            diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            print(f"  [CHECK] {label:16s} max_abs={diff:.3e}")
            assert diff == 0.0, f"{label} mismatch: max_abs={diff}"

        # Verify xyz_true_bb on non-expanded residues (expanded residues have random uniform(0,5) coords before diffusion!)
        # Note: loop residues are diffused anyway; check ALL non-loop + non-expanded residues!
        non_loop = ~py_loop_mask.astype(bool)
        xyz_diff = float(np.max(np.abs(cu_xyz_true[non_loop] - xyz_true_centered[non_loop])))
        print(f"  [CHECK] {'xyz_true_bb(fw+T)':16s} max_abs={xyz_diff:.3e}")
        assert xyz_diff < 1e-5, f"xyz_true_bb mismatch: {xyz_diff}"

        # Verify alpha_t_init on ALL L residues (including loops!)
        alpha_diff = float(np.max(np.abs(cu_alpha_t - py_alpha_t)))
        print(f"  [CHECK] {'alpha_t_init':16s} max_abs={alpha_diff:.3e}")
        assert alpha_diff < 1e-5, f"alpha_t_init mismatch: {alpha_diff}"

        # Also verify native C++ forward diffusion (without --xyz-init-override) keeps target fixed and diffuses binder!
        tmp2 = tmp / "native_diff"
        subprocess.run([
            str(BIN_RFAB), "featurize-verify",
            "--target", str(target_pdb),
            "--framework", str(framework_pdb),
            "--design-loops", ",".join(design_loops),
            "--hotspots", ",".join(hotspots),
            "--forced-lengths", forced_csv,
            "--T", "50", "--seed", "123",
            "--out-dir", str(tmp2),
        ], check=True, capture_output=True, text=True)
        cu_xT = np.fromfile(tmp2 / "cu_xyz_init_bb.f32", dtype=np.float32).reshape((L, 3, 3))
        cu_xt_true = np.fromfile(tmp2 / "cu_xyz_true_bb.f32", dtype=np.float32).reshape((L, 3, 3))
        tgt_fixed_diff = float(np.max(np.abs(cu_xT[diff_mask.astype(bool)] - cu_xt_true[diff_mask.astype(bool)])))
        binder_ca = cu_xT[~diff_mask.astype(bool), 1, :]
        binder_ca_std = float(np.std(binder_ca))
        binder_ca_mean_vec = np.mean(binder_ca, axis=0)
        py_binder_ca_std = float(np.std(x_init_bb[~diff_mask.astype(bool), 1, :]))
        py_binder_ca_mean_vec = np.mean(x_init_bb[~diff_mask.astype(bool), 1, :], axis=0)
        mean_diff = float(np.linalg.norm(binder_ca_mean_vec - py_binder_ca_mean_vec))
        # Check rigid-body preservation of N-CA (~1.46 A) and CA-C (~1.52 A) bond lengths on binder
        n_ca = np.linalg.norm(cu_xT[~diff_mask.astype(bool), 0, :] - binder_ca, axis=-1)
        ca_c = np.linalg.norm(cu_xT[~diff_mask.astype(bool), 2, :] - binder_ca, axis=-1)
        print(
            f"  [CHECK] {'native_xT_tgt_fix':16s} max_abs={tgt_fixed_diff:.3e} | "
            f"binder_CA_std={binder_ca_std:.2f} A (upstream={py_binder_ca_std:.2f} A) | "
            f"mean_diff_vs_py={mean_diff:.2f} A | N-CA={n_ca.mean():.3f} A CA-C={ca_c.mean():.3f} A"
        )
        assert tgt_fixed_diff == 0.0, f"Target moved during forward diffusion: {tgt_fixed_diff}"
        assert 2.5 < binder_ca_std < 6.5, f"Unexpected binder x_T CA std: {binder_ca_std}"
        assert mean_diff < 2.5, f"Binder x_T CA mean diverged from upstream E[x_T]: {mean_diff}"
        assert 1.35 < float(n_ca.min()) and float(n_ca.max()) < 1.60, f"Broken N-CA bond: {n_ca.min()}..{n_ca.max()}"
        assert 1.40 < float(ca_c.min()) and float(ca_c.max()) < 1.65, f"Broken CA-C bond: {ca_c.min()}..{ca_c.max()}"
        # Verify cu_template.pdb parses cleanly with expected residue & CDR remark counts
        tmpl_lines = (tmp / "cu_template.pdb").read_text().splitlines()
        tmpl_ca = [l for l in tmpl_lines if l.startswith("ATOM") and l[12:16].strip() == "CA"]
        tmpl_cdr = [l for l in tmpl_lines if l.startswith("REMARK PDBinfo-LABEL:")]
        assert len(tmpl_ca) == L, f"cu_template.pdb CA count {len(tmpl_ca)} != {L}"
        assert len(tmpl_cdr) == sum(len(v) for v in py_cdr_dict.values())

    print(f"  ==> PASS: {name}")


def main():
    assert BIN_RFAB.exists(), f"Missing binary: {BIN_RFAB}"
    assert RFDIFF_CKPT.exists(), f"Missing checkpoint: {RFDIFF_CKPT}"

    # Case 1: VHH Nanobody (shrink H1: 10->7, keep H2: 6->6, expand H3: 9->13!)
    run_case(
        "VHH (h-NbBCII10 + rsv_site3, shrink H1 / keep H2 / expand H3)",
        EXAMPLE_DIR / "rsv_site3.pdb",
        EXAMPLE_DIR / "h-NbBCII10.pdb",
        ["L1:8-13", "L2:7", "L3:9-11", "H1:7", "H2:6", "H3:13"],
        ["T305", "T456"],
    )

    # Case 2: Fab H+L (hu-4D5-8_Fv + rsv_site3, H+L interchain_mask + 6 CDR loops with shrink/keep/expand)
    run_case(
        "Fab H+L (hu-4D5-8_Fv + rsv_site3, 6 CDR loops + interchain_mask)",
        EXAMPLE_DIR / "rsv_site3.pdb",
        EXAMPLE_DIR / "hu-4D5-8_Fv.pdb",
        ["L1:8-13", "L2:7", "L3:9-11", "H1:7", "H2:6", "H3:5-13"],
        ["T305", "T456"],
    )

    # Case 3: Empty loop spec ("H1:,H2:,H3:") preserves original VHH lengths without resizing
    run_case(
        "VHH empty loop specs (H1:,H2:,H3: preserve original lengths)",
        EXAMPLE_DIR / "rsv_site3.pdb",
        EXAMPLE_DIR / "h-NbBCII10.pdb",
        ["H1:", "H2:", "H3:"],
        ["T305", "T456"],
    )

    print("\nALL NATIVE C++ AbPose ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
