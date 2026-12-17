#!/usr/bin/env python3
"""Benchmark upstream PyTorch/DGL RF2_Ab latency and peak VRAM for paired comparison with cuDesign."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from rfantibody.rf2.modules.model_runner import AbPredictor
from rfantibody.rf2.modules.parsers import parse_HLT_remarked
from rfantibody.rf2.modules.pose_util import parsed_to_pose
from rfantibody.rf2.modules.preprocess import Preprocess, pose_to_inference_RFinput
from rfantibody.rf2.network.predict import pae_unbin


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdb", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--recycles", type=int, default=10)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--allow-tf32", action="store_true")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32

    device = "cuda" if torch.cuda.is_available() else "cpu"
    conf = OmegaConf.load("third_party/RFantibody/src/rfantibody/rf2/config/base.yaml")
    conf.model.model_weights = str(args.checkpoint)
    conf.inference.num_recycles = args.recycles
    conf.inference.seed = 42

    t_load0 = time.perf_counter()
    preprocess_fn = Preprocess(pose_to_inference_RFinput, conf)
    predictor = AbPredictor(conf, preprocess_fn, device=device)
    predictor.model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    parsed = parse_HLT_remarked(str(args.pdb))
    pose = parsed_to_pose(parsed)
    network_input, xyz_prev, mask_recycle, *_ = preprocess_fn(pose, device=device)
    network_input = {k: v[None] for k, v in network_input.items()}
    L = int(network_input["seq"].shape[1])

    lddt_bins = predictor.lddt_bins.to(device)
    same_chain = pose.same_chain.to(device)

    def run_once():
        output_i = {
            "msa_prev": None,
            "pair_prev": None,
            "state_prev": None,
            "xyz_prev": xyz_prev[None].clone(),
            "alpha": None,
            "mask_recycle": mask_recycle.clone(),
        }
        outputs_keys = ["msa_prev", "pair_prev", "state_prev", "xyz_prev", "alpha", "mask_recycle"]
        best_plddt, best_ipae = -1.0, 999.0
        with torch.no_grad():
            for _ in range(args.recycles + 1):
                cur_prev = {k: v for k, v in output_i.items() if k in outputs_keys}
                input_i = {**network_input, **cur_prev}
                input_i.pop("alpha", None)
                input_i["xyz_t"] = input_i["xyz_t"].clone()[..., 1, :]
                raw_out = predictor.model(**input_i)
                output_i = predictor._output_dictionary(raw_out, input_i)
                pred_lddt = (nn.Softmax(dim=1)(output_i["pred_lddt"]) * lddt_bins[None, :, None]).sum(dim=1)
                pae = pae_unbin(output_i["logits_pae"])
                plddt = pred_lddt.mean().item()
                if plddt > best_plddt:
                    best_plddt = plddt
                    best_ipae = pae[0, ~same_chain].mean().item()
        return best_plddt, best_ipae

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    plddt, ipae = run_once()
    if device == "cuda":
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        resv_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
    else:
        peak_mb = resv_mb = 0.0

    times = []
    for _ in range(args.iters):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        plddt, ipae = run_once()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(times) / len(times)
    per_cyc = avg_ms / (args.recycles + 1)
    print(
        f"[upstream RF2_Ab PyTorch/DGL] L={L} recycles={args.recycles} "
        f"load={load_ms:.1f}ms avg={avg_ms:.1f}ms ({per_cyc:.1f}ms/cycle) "
        f"peak_alloc={peak_mb:.1f}MiB peak_resv={resv_mb:.1f}MiB pLDDT={plddt:.6f} i_pAE={ipae:.6f}"
    )


if __name__ == "__main__":
    main()
