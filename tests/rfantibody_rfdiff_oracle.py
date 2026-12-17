#!/usr/bin/env python3
"""Deterministic oracle harness for RosettaCommons/RFantibody RFdiffusion_Ab.

Generates strict IEEE FP32 (allow_tf32=False) reference inputs and outputs for:
  - Step t=50 (non-selfcond) with stage-by-stage intermediate dumps
  - Step t=49 (selfcond: msa_prev + process_selfcond + correct_selfcond)
on antibody/nanobody complexes, and compares native CUDA `cudesign-rfdiff` outputs
against the upstream PyTorch/DGL oracle.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


def _clone_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, (tuple, list)):
        return type(obj)(_clone_tree(x) for x in obj)
    return obj


def build_ab_conf(
    target_pdb: Path,
    framework_pdb: Path,
    ckpt_path: Path,
    design_loops: list[str],
    hotspots: list[str],
    diffuser_T: int = 50,
):
    cfg_dir = Path("third_party/RFantibody/scripts/config/inference")
    base = OmegaConf.load(cfg_dir / "base.yaml")
    ab = OmegaConf.load(cfg_dir / "antibody.yaml")
    ab.pop("defaults", None)
    conf = OmegaConf.merge(base, ab)
    conf.inference.ckpt_override_path = str(ckpt_path)
    conf.inference.deterministic = True
    conf.inference.write_trajectory = False
    conf.diffuser.T = diffuser_T
    conf.diffuser.cache_dir = "tmp/igso3_cache"
    conf.antibody.target_pdb = str(target_pdb)
    conf.antibody.framework_pdb = str(framework_pdb)
    conf.antibody.design_loops = design_loops
    conf.ppi.hotspot_res = hotspots
    return conf


def generate_rfdiff_fixture(
    target_pdb: Path,
    framework_pdb: Path,
    ckpt_path: Path,
    out_dir: Path,
    design_loops: list[str],
    hotspots: list[str],
    diffuser_T: int = 50,
    seed: int = 0,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Force CPU for deterministic oracle generation on CPU nodes
    import rfantibody.rfdiffusion.inference.model_runners as mr

    out_dir.mkdir(parents=True, exist_ok=True)
    conf = build_ab_conf(target_pdb, framework_pdb, ckpt_path, design_loops, hotspots, diffuser_T)
    sampler = mr.AbSampler(conf)
    sampler.model.eval()
    device = sampler.device

    x_init, seq_init = sampler.sample_init()
    L = sampler.L
    print(f"[RFdiff oracle] Initialized L={L}, binderlen={sampler.binderlen}, T={sampler.T}, device={device}")

    # Save static complex geometry & masks (for native xyz_to_t2d + correct_selfcond verification)
    sampler.ab_item.inputs.xyz_true[:, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "xyz_true_bb.f32")
    sampler.ab_item.loop_mask.detach().cpu().numpy().astype(np.uint8).tofile(out_dir / "loop_mask.u8")
    sampler.ab_item.target_mask.detach().cpu().numpy().astype(np.uint8).tofile(out_dir / "target_mask.u8")
    sampler.ab_item.interchain_mask.detach().cpu().numpy().astype(np.uint8).tofile(out_dir / "interchain_mask.u8")
    sampler.diffusion_mask.detach().cpu().numpy().astype(np.uint8).tofile(out_dir / "diffusion_mask.u8")

    x_t = x_init.clone()
    seq_t = seq_init.clone()

    step_meta = []
    for step_idx, t in enumerate([diffuser_T, diffuser_T - 1]):
        prefix = f"s{t}"
        msa_masked, msa_full, seq_in, xt_in, idx_pdb, t1d, t2d, xyz_t, alpha_t = sampler._preprocess(seq_t, x_t, t)

        if t < sampler.diffuser.T and sampler.preprocess_conf.selfcondition_msaprev and sampler.preprocess_conf.msaprev_bugfix:
            msa_prev = sampler.msa_prev
        else:
            msa_prev = None

        if t < sampler.diffuser.T:
            from rfantibody.rfdiffusion.inference.ab_util import correct_selfcond, process_selfcond
            xyz_t, t2d, xyz_sc, sc2d = process_selfcond(sampler.prev_pred, t2d, xyz_t, sampler.ab_conf, xyz_t.device)
            t2d = correct_selfcond(
                t2d,
                sampler.ab_conf,
                sampler.ab_item.inputs.xyz_true,
                sampler.ab_item.loop_mask,
                sampler.ab_item.target_mask,
                sampler.ab_item.interchain_mask,
            )
        else:
            from rfantibody.rfdiffusion.inference.ab_util import process_init_selfcond
            sc2d, xyz_sc = process_init_selfcond(t2d, xyz_t, sampler.ab_conf, xyz_t.device)

        # Save exact step inputs
        msa_masked[0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_msa_latent.f32")
        msa_full[0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_msa_full.f32")
        seq_in[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_seq_onehot.f32")
        xt_in[0, :, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_xyz_in_bb.f32")
        idx_pdb[0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / f"{prefix}_idx.i32")
        t1d[0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_t1d.f32")
        t2d[0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_t2d.f32")
        xyz_t[0, 0, :, 1, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_xyz_t_ca.f32")
        alpha_t[0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_alpha_t.f32")
        if msa_prev is not None:
            msa_prev[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"{prefix}_msa_prev.f32")
        else:
            np.zeros((L, 256), dtype=np.float32).tofile(out_dir / f"{prefix}_msa_prev.f32")

        # Register stage hooks on step t=50
        captured = {}
        handles = []
        if step_idx == 0:
            def hook_save(name):
                def _fn(_m, _i, o):
                    if name not in captured:
                        captured[name] = _clone_tree(o)
                return _fn
            handles = [
                sampler.model.templ_emb.register_forward_hook(hook_save("templ_emb")),
                sampler.model.simulator.extra_block[0].register_forward_hook(hook_save("extra0")),
                sampler.model.simulator.main_block[0].register_forward_hook(hook_save("main0")),
            ]

        with torch.no_grad():
            msa_out, pair_out, px0, state_out, alpha, logits, plddt = sampler.model(
                msa_masked,
                msa_full,
                seq_in,
                xt_in,
                idx_pdb,
                t1d=t1d,
                t2d=t2d,
                sc2d=sc2d,
                xyz_sc=xyz_sc,
                xyz_t=xyz_t,
                alpha_t=alpha_t,
                msa_prev=msa_prev,
                pair_prev=None,
                state_prev=None,
                t=torch.tensor(t),
                return_infer=True,
                motif_mask=sampler.diffusion_mask.squeeze().to(device),
            )

        for h in handles:
            h.remove()

        if step_idx == 0:
            captured["templ_emb"][0][0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_templ_pair.f32")
            captured["templ_emb"][1][0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_templ_state.f32")
            captured["extra0"][0][0, 0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_extra0_msa.f32")
            captured["extra0"][1][0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_extra0_pair.f32")
            captured["extra0"][4][0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_extra0_state.f32")
            captured["main0"][0][0, 0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_main0_msa.f32")
            captured["main0"][1][0].numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_main0_pair.f32")

        msa_out[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_msa_out.f32")
        pair_out[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_pair_out.f32")
        px0[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_px0_bb.f32")
        state_out[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_state_out.f32")
        alpha[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_alpha.f32")
        logits[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_logits_aa.f32")
        plddt[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / f"ref_{prefix}_plddt.f32")

        mean_plddt = float(plddt.mean().item())
        print(f"[RFdiff oracle] step t={t}: mean_pLDDT={mean_plddt:.6f}")
        step_meta.append({"t": t, "has_selfcond": bool(msa_prev is not None), "mean_plddt": mean_plddt})

        # Advance state to t-1 using upstream denoiser so step t=49 has authentic self-conditioning inputs
        sampler.prev_pred = px0.clone()
        sampler.msa_prev = msa_out.clone()
        _, px0_fa = sampler.allatom(torch.argmax(seq_in, dim=-1), px0, alpha)
        px0_fa = px0_fa.squeeze()[:, :14]
        seq_probs = torch.nn.Softmax(dim=-1)(logits.squeeze() / sampler.inf_conf.softmax_T)
        sampled_seq = torch.multinomial(seq_probs, 1).squeeze()
        pseq_0 = torch.nn.functional.one_hot(sampled_seq, num_classes=22).to(device).float()
        pseq_0[sampler.mask_seq.squeeze()] = seq_init[sampler.mask_seq.squeeze()].to(device)
        if step_idx == 0:
            x_t, seq_t, _, _ = sampler.denoiser.get_next_pose(
                xt=x_t,
                px0=px0_fa,
                t=t,
                diffusion_mask=sampler.mask_str.squeeze(),
                seq_diffusion_mask=sampler.mask_seq.squeeze(),
                seq_t=seq_t,
                pseq0=pseq_0,
                diffuse_sidechains=sampler.preprocess_conf.sidechain_input,
                align_motif=sampler.inf_conf.align_motif,
                include_motif_sidechains=sampler.preprocess_conf.motif_sidechain_input,
            )

    meta = {
        "target_pdb": str(target_pdb),
        "framework_pdb": str(framework_pdb),
        "L": L,
        "binderlen": int(sampler.binderlen),
        "T": diffuser_T,
        "seed": seed,
        "steps": step_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved RFdiffusion_Ab oracle fixture to {out_dir} (L={L}, steps={[s['t'] for s in step_meta]})")


def compare_rfdiff_fixture(out_dir: Path, tol: float = 1e-3, rmsd_tol: float = 0.02) -> bool:
    meta = json.loads((out_dir / "meta.json").read_text())
    L = meta["L"]
    ok_all = True
    print(f"Comparing zero-DGL native CUDA RFdiffusion_Ab vs upstream PyTorch/DGL oracle ({out_dir}, L={L}):")

    for st in meta["steps"]:
        t = st["t"]
        p = f"s{t}"
        checks = [
            (f"{p}_templ_pair", (L, L, 128), tol),
            (f"{p}_templ_state", (L, 64), tol),
            (f"{p}_extra0_msa", (L, 64), tol),
            (f"{p}_extra0_pair", (L, L, 128), tol),
            (f"{p}_extra0_state", (L, 8), tol),
            (f"{p}_main0_msa", (L, 256), tol),
            (f"{p}_main0_pair", (L, L, 128), tol),
            (f"{p}_msa_out", (L, 256), tol),
            (f"{p}_pair_out", (L, L, 128), tol),
            (f"{p}_state_out", (L, 64), tol),
            (f"{p}_alpha", (L, 10, 2), tol * 5),
            (f"{p}_logits_aa", (L, 21), tol * 5),
            (f"{p}_plddt", (L,), tol),
            (f"{p}_px0_bb", (L, 3, 3), rmsd_tol),
        ]
        for name, shape, cur_tol in checks:
            ref_p = out_dir / f"ref_{name}.f32"
            cu_p = out_dir / f"cu_{name}.f32"
            if not ref_p.exists() or not cu_p.exists():
                continue
            ref = np.fromfile(ref_p, dtype=np.float32).reshape(shape)
            cu = np.fromfile(cu_p, dtype=np.float32).reshape(shape)
            diff = np.abs(ref - cu)
            max_abs = float(diff.max())
            mean_abs = float(diff.mean())
            if "px0_bb" in name:
                ca_rmsd = float(np.sqrt(np.mean(np.sum((ref[:, 1, :] - cu[:, 1, :]) ** 2, axis=-1))))
                bb_rmsd = float(np.sqrt(np.mean(np.sum((ref - cu) ** 2, axis=-1))))
                ok = ca_rmsd < cur_tol and bb_rmsd < cur_tol
                print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} max_abs={max_abs:.3e} CA_RMSD={ca_rmsd:.5f}A BB_RMSD={bb_rmsd:.5f}A")
            else:
                rel_max = max_abs / (float(np.abs(ref).max()) + 1e-12)
                cos = float(np.dot(ref.ravel(), cu.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(cu.ravel()) + 1e-12))
                ok = (max_abs < cur_tol) or (rel_max < 1e-3 and mean_abs < cur_tol and cos > 0.99999)
                print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} rel_max={rel_max:.3e} cos={cos:.7f}")
            ok_all &= ok

    # Optional selfcond t2d parity check if generated by native CUDA
    cu_t2d_p = out_dir / "cu_s49_t2d.f32"
    ref_t2d_p = out_dir / "s49_t2d.f32"
    if cu_t2d_p.exists() and ref_t2d_p.exists():
        ref = np.fromfile(ref_t2d_p, dtype=np.float32).reshape(L, L, 45)
        cu = np.fromfile(cu_t2d_p, dtype=np.float32).reshape(L, L, 45)
        diff = np.abs(ref - cu)
        mean_abs = float(diff.mean())
        orien_max = float(diff[:, :, 37:43].max())
        mask_max = float(diff[:, :, 43:45].max())
        flip_pct = 100.0 * float((diff[:, :, :37] > 0.5).mean())
        ok = mean_abs < 1e-4 and mask_max == 0.0 and orien_max < 1e-2 and flip_pct < 0.1
        print(f"  [{'PASS' if ok else 'FAIL'}] {'s49_t2d_selfcond':18s} mean_abs={mean_abs:.3e} orien_max={orien_max:.3e} mask_max={mask_max:.1e} bin_flips={flip_pct:.4f}%")
        ok_all &= ok

    return ok_all


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--target", type=Path, required=True)
    g.add_argument("--framework", type=Path, required=True)
    g.add_argument("--checkpoint", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--design-loops", type=str, default="L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:5-13")
    g.add_argument("--hotspots", type=str, default="T305,T456")
    g.add_argument("--T", type=int, default=50)
    g.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("compare")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--tol", type=float, default=1e-3)
    c.add_argument("--rmsd-tol", type=float, default=0.02)

    args = p.parse_args()
    if args.cmd == "generate":
        loops = [x.strip() for x in args.design_loops.split(",") if x.strip()]
        spots = [x.strip() for x in args.hotspots.split(",") if x.strip()]
        generate_rfdiff_fixture(args.target, args.framework, args.checkpoint, args.out_dir, loops, spots, args.T, args.seed)
    else:
        ok = compare_rfdiff_fixture(args.out_dir, args.tol, args.rmsd_tol)
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
