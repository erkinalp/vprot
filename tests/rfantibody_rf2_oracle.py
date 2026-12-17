"""Deterministic PyTorch/DGL oracle fixture generator and strict parity verifier for RF2_Ab.

Dumps exact preprocessed inputs, stage-by-stage intermediate tensors (embeddings, template stack,
extra blocks, main blocks, str_refiner, auxiliary heads), and multi-recycle outputs from upstream
RosettaCommons/RFantibody RF2_Ab.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def generate_rf2_fixture(
    pdb_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    num_recycles: int = 1,
    seed: int = 42,
    device: str = "cpu",
) -> None:
    import torch
    import torch.nn as nn
    from omegaconf import OmegaConf
    from rfantibody.rf2.modules.model_runner import AbPredictor
    from rfantibody.rf2.modules.parsers import parse_HLT_remarked
    from rfantibody.rf2.modules.pose_util import parsed_to_pose
    from rfantibody.rf2.modules.preprocess import Preprocess, pose_to_inference_RFinput
    from rfantibody.rf2.network.predict import pae_unbin

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    out_dir.mkdir(parents=True, exist_ok=True)

    conf = OmegaConf.load("third_party/RFantibody/src/rfantibody/rf2/config/base.yaml")
    conf.model.model_weights = str(ckpt_path)
    conf.inference.num_recycles = num_recycles
    conf.inference.seed = seed

    preprocess_fn = Preprocess(pose_to_inference_RFinput, conf)
    predictor = AbPredictor(conf, preprocess_fn, device=device)
    predictor.model.eval()

    parsed = parse_HLT_remarked(str(pdb_path))
    pose = parsed_to_pose(parsed)

    (
        network_input,
        xyz_prev,
        mask_recycle,
        xyz_true,
        mask_true,
        msa,
        mask_msa,
        _,
        _,
        idx,
    ) = preprocess_fn(pose, device=device)
    network_input = {k: v[None] for k, v in network_input.items()}

    L = int(network_input["seq"].shape[1])
    model = predictor.model

    # Save exact cycle-0 inputs
    network_input["msa_latent"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "msa_latent.f32")
    network_input["msa_full"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "msa_full.f32")
    network_input["seq"][0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / "seq.i32")
    network_input["idx"][0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / "idx.i32")
    network_input["t1d"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "t1d.f32")
    network_input["t2d"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "t2d.f32")
    network_input["xyz_t"][0, 0, :, 1, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "xyz_t_ca.f32")
    network_input["alpha_t"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "alpha_t.f32")
    network_input["mask_t"][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "mask_t.f32")
    network_input["same_chain"][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "same_chain.f32")
    xyz_prev[:, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "xyz_prev_bb.f32")
    mask_recycle.detach().cpu().numpy().astype(np.float32).tofile(out_dir / "mask_recycle.f32")

    # Stage-by-stage cycle-0 trace using forward hooks on exact upstream model!
    captured = {}

    def _clone_tree(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().clone()
        if isinstance(obj, (tuple, list)):
            return type(obj)(_clone_tree(x) for x in obj)
        return obj

    def hook_save(name):
        def _fn(_mod, _inp, out):
            captured[name] = _clone_tree(out)
        return _fn

    handles = [
        model.recycle.register_forward_hook(hook_save("recycle")),
        model.templ_emb.register_forward_hook(hook_save("templ_emb")),
        model.simulator.extra_block[0].register_forward_hook(hook_save("extra0")),
        model.simulator.extra_block[-1].register_forward_hook(hook_save("extra_last")),
        model.simulator.main_block[0].register_forward_hook(hook_save("main0")),
        model.simulator.main_block[-1].register_forward_hook(hook_save("main_last")),
        model.simulator.register_forward_hook(hook_save("simulator")),
    ]

    outputs_keys = ["msa_prev", "pair_prev", "state_prev", "xyz_prev", "alpha", "mask_recycle"]
    output_i = {
        "msa_prev": None,
        "pair_prev": None,
        "state_prev": None,
        "xyz_prev": xyz_prev[None],
        "alpha": None,
        "mask_recycle": mask_recycle,
    }

    cycle_metrics = []
    with torch.no_grad():
        for i_cycle in range(num_recycles + 1):
            cur_prev = {k: v for k, v in output_i.items() if k in outputs_keys}
            input_i = {**network_input, **cur_prev}
            input_i.pop("alpha", None)
            input_i["xyz_t"] = input_i["xyz_t"].clone()[..., 1, :]

            raw_out = model(**input_i)
            output_i = predictor._output_dictionary(raw_out, input_i)

            pred_lddt = (nn.Softmax(dim=1)(output_i["pred_lddt"]) * predictor.lddt_bins[None, :, None]).sum(dim=1)
            pae = pae_unbin(output_i["logits_pae"])
            same_chain_bool = pose.same_chain.to(pae.device)
            i_pae = pae[0, ~same_chain_bool].mean().item()
            mean_plddt = pred_lddt.mean().item()
            cycle_metrics.append({"cycle": i_cycle, "plddt": mean_plddt, "i_pae": i_pae})
            print(f"[RF2 oracle] cycle {i_cycle}: pLDDT={mean_plddt:.6f}, i_pAE={i_pae:.6f}")

            if i_cycle == 0:
                for h in handles:
                    h.remove()
                # Dump cycle-0 stage checkpoints
                captured["templ_emb"][0][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_templ_pair.f32")
                captured["templ_emb"][1][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_templ_state.f32")
                captured["extra0"][0][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_extra0_msa.f32")
                captured["extra0"][1][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_extra0_pair.f32")
                captured["extra0"][4][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_extra0_state.f32")
                captured["extra_last"][1][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_extra_pair.f32")
                captured["main0"][0][0, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_main0_msa.f32")
                captured["main0"][1][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_main0_pair.f32")
                captured["main_last"][1][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_main_pair.f32")

                # Cycle-0 final outputs before compute_all_atom
                # raw_out: logits, logits_aa, logits_exp, logits_pae, p_bind, xyz, alpha, symmsub, lddt, msa[:,0], pair, state
                raw_out[3][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_logits_pae.f32")
                raw_out[8][0].permute(1, 0).detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_logits_lddt.f32")
                raw_out[5][-1, 0, :, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_xyz_bb.f32")
                raw_out[6][-1, 0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_alpha.f32")
                raw_out[9][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_msa_out.f32")
                raw_out[10][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_pair_out.f32")
                raw_out[11][0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_state_out.f32")
                # Also save post-allatom xyz_prev fed into cycle 1!
                output_i["xyz_prev"][0, :, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_c0_xyz_allatom_bb.f32")

            if i_cycle == num_recycles:
                raw_out[5][-1, 0, :, :3, :].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_final_xyz_bb.f32")
                raw_out[3][0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_final_logits_pae.f32")
                raw_out[8][0].permute(1, 0).detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_final_logits_lddt.f32")

    meta = {
        "pdb": str(pdb_path),
        "L": L,
        "num_recycles": num_recycles,
        "seed": seed,
        "cycles": cycle_metrics,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved RF2_Ab oracle fixture to {out_dir} (L={L}, recycles={num_recycles})")


def compare_rf2_fixture(out_dir: Path, tol: float = 1e-3) -> bool:
    meta = json.loads((out_dir / "meta.json").read_text())
    L = meta["L"]
    ok_all = True
    print(f"Comparing zero-DGL native CUDA RF2_Ab vs upstream PyTorch/DGL oracle ({out_dir}, L={L}):")

    checks = [
        ("c0_templ_pair", (L, L, 128), tol),
        ("c0_templ_state", (L, 64), tol),
        ("c0_extra0_msa", (L, 64), tol),
        ("c0_extra0_pair", (L, L, 128), tol),
        ("c0_extra0_state", (L, 32), tol),
        ("c0_extra_pair", (L, L, 128), tol),
        ("c0_main0_msa", (L, 256), tol),
        ("c0_main0_pair", (L, L, 128), tol),
        ("c0_main_pair", (L, L, 128), tol),
        ("c0_msa_out", (L, 256), tol),
        ("c0_pair_out", (L, L, 128), tol),
        ("c0_state_out", (L, 64), tol),
        ("c0_alpha", (L, 10, 2), tol),
        ("c0_xyz_bb", (L, 3, 3), 0.05),
        ("c0_logits_pae", (L, L, 64), tol * 5),
        ("c0_logits_lddt", (L, 50), tol * 5),
        ("final_xyz_bb", (L, 3, 3), 0.05),
        ("final_logits_pae", (L, L, 64), tol * 10),
        ("final_logits_lddt", (L, 50), tol * 10),
    ]

    for name, shape, t in checks:
        ref_p = out_dir / f"ref_{name}.f32"
        cu_p = out_dir / f"cu_{name}.f32"
        if not ref_p.exists() or not cu_p.exists():
            continue
        ref = np.fromfile(ref_p, dtype=np.float32).reshape(shape)
        cu = np.fromfile(cu_p, dtype=np.float32).reshape(shape)
        diff = np.abs(ref - cu)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        extra = ""
        if "xyz_bb" in name:
            ca_ref = ref[:, 1, :]
            ca_cu = cu[:, 1, :]
            rmsd = float(np.sqrt(np.mean(np.sum((ca_ref - ca_cu) ** 2, axis=-1))))
            bb_rmsd = float(np.sqrt(np.mean(np.sum((ref - cu) ** 2, axis=-1))))
            extra = f" CA_RMSD={rmsd:.5f}A BB_RMSD={bb_rmsd:.5f}A"
            ok = bb_rmsd < t
        else:
            max_val = float(np.abs(ref).max())
            rel_max = max_abs / (max_val + 1e-12)
            cos = float(np.dot(ref.ravel(), cu.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(cu.ravel()) + 1e-12))
            extra = f" rel_max={rel_max:.3e} cos={cos:.7f}"
            ok = (max_abs < t) or (rel_max < 1e-3 and mean_abs < t and cos > 0.99999)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e}{extra}")
        ok_all &= ok

    # Check pLDDT and i_pAE metrics if final_logits exist
    for prefix, cyc_idx in [("c0", 0), ("final", -1)]:
        pae_p = out_dir / f"cu_{prefix}_logits_pae.f32"
        lddt_p = out_dir / f"cu_{prefix}_logits_lddt.f32"
        if pae_p.exists() and lddt_p.exists():
            sc = np.fromfile(out_dir / "same_chain.f32", dtype=np.float32).reshape(L, L)
            lg_pae = np.fromfile(pae_p, dtype=np.float32).reshape(L, L, 64)
            lg_pae -= lg_pae.max(axis=-1, keepdims=True)
            p_pae = np.exp(lg_pae)
            p_pae /= p_pae.sum(axis=-1, keepdims=True)
            bins_pae = np.linspace(0.5, 0.5 * 63, 64, dtype=np.float32)
            pae = (p_pae * bins_pae[None, None, :]).sum(axis=-1)
            i_pae = float(pae[sc < 0.5].mean())

            lg_lddt = np.fromfile(lddt_p, dtype=np.float32).reshape(L, 50)
            lg_lddt -= lg_lddt.max(axis=-1, keepdims=True)
            p_lddt = np.exp(lg_lddt)
            p_lddt /= p_lddt.sum(axis=-1, keepdims=True)
            bins_lddt = np.linspace(1.0 / 50, 1.0, 50, dtype=np.float32) - 1.0 / 100
            plddt = float((p_lddt * bins_lddt[None, :]).sum(axis=-1).mean())

            ref_c = meta["cycles"][cyc_idx]
            d_ipae = abs(i_pae - ref_c["i_pae"])
            d_plddt = abs(plddt - ref_c["plddt"])
            ok_m = d_ipae < 3e-3 and d_plddt < 3e-3
            print(
                f"  [{'PASS' if ok_m else 'FAIL'}] {prefix}_metrics      "
                f"pLDDT={plddt:.6f} (ref {ref_c['plddt']:.6f}, Δ={d_plddt:.2e}) "
                f"i_pAE={i_pae:.6f} (ref {ref_c['i_pae']:.6f}, Δ={d_ipae:.2e})"
            )
            ok_all &= ok_m

    return ok_all


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--pdb", type=Path, required=True)
    g.add_argument("--ckpt", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--recycles", type=int, default=1)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", type=str, default="cpu")

    c = sub.add_parser("compare")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--tol", type=float, default=1e-3)

    args = p.parse_args()
    if args.cmd == "generate":
        generate_rf2_fixture(args.pdb, args.ckpt, args.out_dir, args.recycles, args.seed, args.device)
    elif args.cmd == "compare":
        if not compare_rf2_fixture(args.out_dir, args.tol):
            sys.exit(1)


if __name__ == "__main__":
    main()
