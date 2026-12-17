"""Paired benchmark: upstream PyTorch ProteinMPNN vs native CUDA cudesign-mpnn."""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def bench_upstream_pytorch(pdb_path: Path, ckpt_path: Path, batches: list[int], iters: int = 10) -> dict[int, dict]:
    from rfantibody.proteinmpnn.model.protein_mpnn_utils import ProteinMPNN, tied_featurize
    from rfantibody.proteinmpnn.sample_features import SampleFeatures
    from rfantibody.proteinmpnn.util_protein_mpnn import generate_seqopt_features, set_default_args
    from rfantibody.util.pose import Pose

    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    pose = Pose.from_pdb(str(pdb_path))
    sf = SampleFeatures(pose, str(pdb_path))
    sf.loop_string2fixed_res("H1,H2,H3,L1,L2,L3")
    tmp_pdb = Path("tmp/_bench_mpnn_tmp.pdb")
    tmp_pdb.parent.mkdir(parents=True, exist_ok=True)
    sf.pose.dump_pdb(str(tmp_pdb))
    feature_dict = generate_seqopt_features(str(tmp_pdb), sf.chains)
    tmp_pdb.unlink()

    masked_chains = sf.chains[:-1]
    visible_chains = [sf.chains[-1]]
    chain_id_dict = {feature_dict["name"]: (masked_chains, visible_chains)}
    fixed_positions_dict = {feature_dict["name"]: sf.fixed_res}

    model = ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=0.0,
        k_neighbors=48,
    ).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = {}
    for B in batches:
        arg_dict = set_default_args(B, omit_AAs=["C", "X"], allow_x=False)
        arg_dict["temperature"] = 0.1
        batch_clones = [dict(feature_dict) for _ in range(B)]
        (
            X, S, mask, lengths, chain_M, chain_encoding_all,
            _, _, _, _, chain_M_pos, omit_AA_mask, residue_idx,
            _, _, pssm_coef, pssm_bias, pssm_log_odds_all, bias_by_res_all, _
        ) = tied_featurize(
            batch_clones, device, chain_id_dict, fixed_positions_dict,
            None, None, None, None
        )
        pssm_log_odds_mask = (pssm_log_odds_all > 0).float()

        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            randn = torch.randn(chain_M.shape, device=device)
            # Warmup
            _ = model.sample(
                X, randn, S, chain_M, chain_encoding_all, residue_idx,
                mask=mask, temperature=0.1, omit_AAs_np=arg_dict["omit_AAs_np"],
                bias_AAs_np=arg_dict["bias_AAs_np"], chain_M_pos=chain_M_pos,
                omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef, pssm_bias=pssm_bias,
                pssm_multi=0, pssm_log_odds_flag=False, pssm_log_odds_mask=pssm_log_odds_mask,
                pssm_bias_flag=False, bias_by_res=bias_by_res_all
            )
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = model.sample(
                    X, randn, S, chain_M, chain_encoding_all, residue_idx,
                    mask=mask, temperature=0.1, omit_AAs_np=arg_dict["omit_AAs_np"],
                    bias_AAs_np=arg_dict["bias_AAs_np"], chain_M_pos=chain_M_pos,
                    omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef, pssm_bias=pssm_bias,
                    pssm_multi=0, pssm_log_odds_flag=False, pssm_log_odds_mask=pssm_log_odds_mask,
                    pssm_bias_flag=False, bias_by_res=bias_by_res_all
                )
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        results[B] = {"ms": ms, "seq_per_s": 1000.0 * B / ms, "peak_mb": peak_mb}
    return results


def bench_native_cuda(bin_path: Path, cudw_path: Path, pdb_path: Path, batches: list[int], iters: int = 20) -> dict[int, dict]:
    results = {}
    for B in batches:
        out = subprocess.check_output(
            [str(bin_path), "bench", "--weights", str(cudw_path), "--pdb", str(pdb_path),
             "--B", str(B), "--iters", str(iters), "--K", "48"],
            text=True,
        )
        m = re.search(r"->\s+([\d.]+)\s+ms/batch\s+\(([\d.]+)\s+ms/seq,\s+([\d.]+)\s+seq/s\)", out)
        if not m:
            raise RuntimeError(f"Failed to parse bench output: {out}")
        ms = float(m.group(1))
        sps = float(m.group(3))
        results[B] = {"ms": ms, "seq_per_s": sps}
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdb", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cudw", type=Path, required=True)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--batches", type=str, default="1,16,64,128")
    args = p.parse_args()

    batches = [int(x) for x in args.batches.split(",")]
    pt = bench_upstream_pytorch(args.pdb, args.ckpt, batches)
    cu = bench_native_cuda(args.bin, args.cudw, args.pdb, batches)

    print("\n| Batch B | PyTorch (ms) | PyTorch (seq/s) | PyTorch VRAM (MB) | cuDesign (ms) | cuDesign (seq/s) | Speedup |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for B in batches:
        sp = pt[B]["ms"] / cu[B]["ms"]
        print(
            f"| {B} | {pt[B]['ms']:.2f} | {pt[B]['seq_per_s']:.1f} | {pt[B]['peak_mb']:.1f} | "
            f"{cu[B]['ms']:.2f} | {cu[B]['seq_per_s']:.1f} | **{sp:.2f}x** |"
        )


if __name__ == "__main__":
    main()
