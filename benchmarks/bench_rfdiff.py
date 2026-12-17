#!/usr/bin/env python3
"""Benchmark upstream PyTorch/DGL RFdiffusion_Ab single-step / 50-step latency and peak VRAM."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf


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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--framework", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--design-loops", type=str, default="L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:5-13")
    p.add_argument("--hotspots", type=str, default="T305,T456")
    p.add_argument("--T", type=int, default=50)
    p.add_argument("--steps", type=int, default=10, help="Measured denoising steps (extrapolated to T)")
    p.add_argument("--allow-tf32", action="store_true")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32

    import rfantibody.rfdiffusion.inference.model_runners as mr
    from rfantibody.rfdiffusion.inference.ab_util import correct_selfcond, process_selfcond

    loops = [x.strip() for x in args.design_loops.split(",") if x.strip()]
    spots = [x.strip() for x in args.hotspots.split(",") if x.strip()]

    t_load0 = time.perf_counter()
    conf = build_ab_conf(args.target, args.framework, args.checkpoint, loops, spots, args.T)
    sampler = mr.AbSampler(conf)
    sampler.model.eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    x_init, seq_init = sampler.sample_init()
    L = sampler.L
    device = sampler.device
    msa_masked, msa_full, seq_in, xt_in, idx_pdb, t1d, t2d, xyz_t, alpha_t = sampler._preprocess(seq_init, x_init, args.T)

    # Warmup step t=T
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        msa_prev, _, px0, _, _, _, _ = sampler.model(
            msa_masked, msa_full, seq_in, xt_in, idx_pdb,
            t1d=t1d, t2d=t2d, sc2d=None, xyz_sc=None, xyz_t=xyz_t, alpha_t=alpha_t,
            msa_prev=None, pair_prev=None, state_prev=None, t=torch.tensor(args.T),
            return_infer=True, motif_mask=sampler.diffusion_mask.squeeze().to(device),
        )
    xyz_t, t2d, xyz_sc, sc2d = process_selfcond(px0, t2d, xyz_t, sampler.ab_conf, device)
    t2d = correct_selfcond(
        t2d, sampler.ab_conf, sampler.ab_item.inputs.xyz_true,
        sampler.ab_item.loop_mask, sampler.ab_item.target_mask, sampler.ab_item.interchain_mask,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Timed steps (selfcond forward pass — exact match to cudesign-rfdiff bench!)
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(args.steps):
            sampler.model(
                msa_masked, msa_full, seq_in, xt_in, idx_pdb,
                t1d=t1d, t2d=t2d, sc2d=sc2d, xyz_sc=xyz_sc, xyz_t=xyz_t, alpha_t=alpha_t,
                msa_prev=msa_prev, pair_prev=None, state_prev=None, t=torch.tensor(args.T - 1),
                return_infer=True, motif_mask=sampler.diffusion_mask.squeeze().to(device),
            )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        resv_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
    else:
        peak_mb = resv_mb = 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_step = elapsed_ms / args.steps
    print(
        f"[upstream RFdiffusion_Ab PyTorch/DGL] L={L} steps={args.steps} "
        f"load={load_ms:.1f}ms {ms_per_step:.2f}ms/step (T={args.T}: {ms_per_step * args.T:.1f}ms) "
        f"peak_alloc={peak_mb:.1f}MiB peak_resv={resv_mb:.1f}MiB"
    )


if __name__ == "__main__":
    main()
