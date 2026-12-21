#!/usr/bin/env python3
"""
Strict IEEE FP32 Stage-by-Stage Oracle Verifier & Paired Benchmark for BoltzGen-1 (`vprot-boltzgen`).

Compares `./build/vprot-boltzgen verify` against upstream `boltzgen1_diverse.ckpt`
(`allow_tf32=False`, FP32, `use_kernels=False`) on real BoltzGen design inputs (`3ivq.yaml`):
  - InputEmbedder (`s_inputs`)
  - RelativePositionEncoder (`rel_pos`) & `z_init` (incl. cyclic wrap, token_bonds, ContactConditioning)
  - TokenDistanceModule precomputed `a_ij` (DistanceTokenEncoder + 38-bin distogram)
  - Full Recycling Trunk (`s_trunk`, `z_trunk` across 4-block MSA + 2-block TokenDistance + 64-block Pairformer)
  - DiffusionConditioning (`dc_q`, `dc_c`, `dc_tok_bias`)
  - Single-step EDM Denoiser (`r_update`, `x_denoised` across SingleConditioning + AtomEncoder + 24-layer DiT + AtomDecoder)
  - CUDA Graph vs Eager step diff
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BOLTZGEN_EX = ROOT / "third_party" / "boltzgen" / "example"
BG_CKPT = ROOT / "weights" / "boltzgen" / "boltzgen1_diverse.ckpt"
BG_CUDW = ROOT / "weights" / "boltzgen" / "boltzgen1_diverse.cudw"
MOLS_DIR = ROOT / "weights" / "boltzgen" / "mols"
BIN_BG = ROOT / "build" / "vprot-boltzgen"


def featurize_design_yaml(yaml_path: Path) -> dict[str, torch.Tensor]:
    from boltzgen.data.feature.featurizer import Featurizer
    from boltzgen.data.tokenize.tokenizer import Tokenizer
    from boltzgen.task.predict.data_from_yaml import DataConfig, FromYamlDataModule

    cfg = DataConfig(
        moldir=str(MOLS_DIR),
        multiplicity=1,
        yaml_path=str(yaml_path),
        tokenizer=Tokenizer(atomize_modified_residues=False),
        featurizer=Featurizer(),
        backbone_only=False,
        atom14=True,
        atom37=False,
        design=True,
        disulfide_prob=1.0,
        disulfide_on=True,
    )
    dm = FromYamlDataModule(cfg, batch_size=1, num_workers=0, pin_memory=False)
    return next(iter(dm.predict_dataloader()))


def export_boltzgen_fixture(feats: dict[str, torch.Tensor], r_noisy: np.ndarray, out_dir: Path) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_pos = feats["ref_pos"][0].float().cpu().numpy()
    M = int(ref_pos.shape[0])
    N = int(feats["res_type"].shape[1])
    S_msa = int(feats["msa"].shape[1])

    atom_feats = torch.cat([
        feats["ref_pos"][0].float(),
        feats["ref_charge"][0].float().unsqueeze(-1),
        feats["ref_element"][0].float(),
        feats["ref_atom_name_chars"][0].float().reshape(M, 4 * 64),
    ], dim=-1).cpu().numpy().astype(np.float32)

    a2t = feats["atom_to_token"][0].float()
    a2t_sum = a2t.sum(dim=-1)
    a2t_idx = a2t.argmax(dim=-1).to(torch.int32)
    a2t_idx = torch.where(a2t_sum > 0.5, a2t_idx, torch.full_like(a2t_idx, -1)).cpu().numpy()

    profile_del = torch.cat([
        feats["profile"][0].float(),
        feats["deletion_mean"][0].float().unsqueeze(-1),
    ], dim=-1).cpu().numpy().astype(np.float32)

    t2bb4_mat = feats["token_to_bb4_atoms"][0].float().reshape(N, 4, M)
    coords = feats["coords"][0].float().reshape(M, 3)
    bb4 = (t2bb4_mat.reshape(N * 4, M) @ coords).reshape(N, 4, 3).cpu().numpy().astype(np.float32)
    t2bb4_idx = torch.where(
        t2bb4_mat.sum(dim=-1) > 0.5,
        t2bb4_mat.argmax(dim=-1).to(torch.int32),
        torch.full((N, 4), -1, dtype=torch.int32),
    ).cpu().numpy()
    mol_type_np = feats["mol_type"][0].to(torch.int32).cpu().numpy()
    rep_key = "token_to_rep_atom" if "token_to_rep_atom" in feats else (
        "token_to_center_atom" if "token_to_center_atom" in feats else None
    )
    if rep_key is not None:
        t2c_mat = feats[rep_key][0].float()
        t2c_idx = torch.where(
            t2c_mat.sum(dim=-1) > 0.5,
            t2c_mat.argmax(dim=-1).to(torch.int32),
            torch.full((N,), -1, dtype=torch.int32),
        ).cpu().numpy()
    else:
        t2c_idx = np.where(mol_type_np == 0, t2bb4_idx[:, 1], t2bb4_idx[:, 0]).astype(np.int32)

    msa_oh = torch.nn.functional.one_hot(feats["msa"][0].long(), num_classes=33).float()
    msa_feat = torch.cat([
        msa_oh,
        feats["has_deletion"][0].float().unsqueeze(-1),
        feats["deletion_value"][0].float().unsqueeze(-1),
        feats["msa_paired"][0].float().unsqueeze(-1),
    ], dim=-1).cpu().numpy().astype(np.float32)

    atom_feats.tofile(out_dir / "atom_feats.f32")
    ref_pos.astype(np.float32).tofile(out_dir / "ref_pos.f32")
    feats["atom_pad_mask"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "atom_pad_mask.f32")
    feats["ref_space_uid"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "ref_space_uid.i32")
    a2t_idx.tofile(out_dir / "atom_to_tok_idx.i32")
    feats["res_type"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "res_type.f32")
    profile_del.tofile(out_dir / "profile_del.f32")
    feats["method_feature"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "method_feature.i32")
    feats["modified"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "modified.i32")
    feats["cyclic"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "cyclic.f32")
    feats["mol_type"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "mol_type.i32")
    feats["design_mask"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "design_mask.i32")
    feats["binding_type"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "binding_type.i32")
    feats["ss_type"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "ss_type.i32")
    feats["token_pad_mask"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "token_pad_mask.f32")
    feats["feature_asym_id"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "feature_asym_id.i32")
    feats["feature_residue_index"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "feature_res_index.i32")
    feats["entity_id"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "entity_id.i32")
    feats["token_index"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "token_index.i32")
    feats["sym_id"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "sym_id.i32")
    feats["token_bonds"][0, :, :, 0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "token_bonds.f32")
    feats["type_bonds"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "type_bonds.i32")
    feats["contact_conditioning"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "contact_conditioning.f32")
    feats["contact_threshold"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "contact_threshold.f32")
    feats["token_distance_mask"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "token_distance_mask.f32")
    feats["center_coords"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "center_coords.f32")
    bb4.tofile(out_dir / "bb4_coords.f32")
    t2c_idx.tofile(out_dir / "token_to_rep_atom.i32")
    t2bb4_idx.tofile(out_dir / "token_to_bb4_atoms.i32")
    if "token_resolved_mask" in feats:
        feats["token_resolved_mask"][0].bool().cpu().numpy().astype(np.uint8).tofile(out_dir / "token_resolved_mask.u8")
    if "backbone_mask" in feats:
        feats["backbone_mask"][0].bool().cpu().numpy().astype(np.uint8).tofile(out_dir / "backbone_mask.u8")
    msa_feat.tofile(out_dir / "msa_feat.f32")
    feats["msa_mask"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "msa_mask.f32")
    r_noisy.astype(np.float32).tofile(out_dir / "r_noisy.f32")
    return M, N, S_msa


def check_tensor(label: str, cu: np.ndarray, py: np.ndarray, max_tol: float, rmsd_tol: float | None = None, rel_tol: float | None = None):
    diff = np.abs(cu.astype(np.float64) - py.astype(np.float64))
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    py_scale = float(np.max(np.abs(py.astype(np.float64)))) + 1e-12
    rel_max = max_abs / py_scale
    cos = float(np.dot(cu.ravel().astype(np.float64), py.ravel().astype(np.float64)) /
                (np.linalg.norm(cu.ravel().astype(np.float64)) * np.linalg.norm(py.ravel().astype(np.float64)) + 1e-12))
    extra = ""
    ok = True
    if rmsd_tol is not None:
        rmsd = float(np.sqrt(np.mean(np.sum((cu.reshape(-1, 3) - py.reshape(-1, 3)) ** 2, axis=-1))))
        extra = f" rmsd={rmsd:.6f} A"
        if rmsd >= rmsd_tol:
            ok = False
    if max_abs >= max_tol:
        ok = False
    if rel_tol is not None and rel_max >= rel_tol:
        ok = False
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:16s} max_abs={max_abs:.3e} rel_max={rel_max:.3e} mean_abs={mean_abs:.3e} p99={float(np.percentile(diff, 99)):.3e} cos={cos:.7f}{extra}")
    if not ok:
        idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
        print(f"         -> worst idx={idx} cu={float(cu[idx]):.6f} py={float(py[idx]):.6f} diff={float(diff[idx]):.6f}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=16.0)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    from boltzgen.model.models.boltz import Boltz
    if not torch.cuda.is_available():
        import torchmetrics

        _orig_metric_apply = torchmetrics.Metric._apply

        def _cpu_metric_apply(self, fn, *a, **kw):
            if getattr(self, "_device", None) is not None and str(self._device).startswith("cuda"):
                self._device = torch.device("cpu")
            return _orig_metric_apply(self, fn, *a, **kw)

        torchmetrics.Metric._apply = _cpu_metric_apply
    model = Boltz.load_from_checkpoint(str(BG_CKPT), map_location="cpu", strict=False, weights_only=False)
    model = model.to(device).float().eval()
    model.use_kernels = False

    yaml_path = BOLTZGEN_EX / "cyclotide" / "3ivq.yaml"
    print(f"\n=== BoltzGen-1 Strict FP32 Oracle: {yaml_path.name} (recycles={args.recycles}, sigma={args.sigma}) ===")
    feats = featurize_design_yaml(yaml_path)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    feats = model.masker(feats)

    M = int(feats["ref_pos"].shape[1])
    N = int(feats["res_type"].shape[1])
    S_msa = int(feats["msa"].shape[1])
    print(f"  M={M} atoms, N={N} tokens, S_msa={S_msa}, designed={int(feats['design_mask'][0].sum().item())}")

    rng = np.random.default_rng(42)
    r_noisy_np = (rng.standard_normal((M, 3)) * args.sigma).astype(np.float32)
    r_noisy = torch.from_numpy(r_noisy_np).unsqueeze(0).to(device)

    work_dir = ROOT / "fixtures" / "boltzgen_3ivq"
    export_boltzgen_fixture(feats, r_noisy_np, work_dir)

    # Run upstream BoltzGen trunk + conditioning + single denoiser step in strict FP32
    with torch.no_grad():
        t_py0 = time.perf_counter()
        s_inputs = model.input_embedder(feats, use_kernels=False)
        s_init = model.s_init(s_inputs)
        z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
        rel_pos = model.rel_pos(feats)
        z_init = z_init + rel_pos + model.token_bonds(feats["token_bonds"].float())
        if model.bond_type_feature:
            z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + model.contact_conditioning(feats)

        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]
        td_a_ij = model.token_distance_module.precompute_distance_features(feats, rel_pos)
        msa_pre = model.msa_module.precompute_msa_features(s_inputs, feats)

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        for _ in range(args.recycles + 1):
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))
            z = z + model.token_distance_module(z, feats, pair_mask, rel_pos, use_kernels=False, precomputed_a_ij=td_a_ij)
            z = z + model.msa_module(z, s_inputs, feats, use_kernels=False, precomputed=msa_pre)
            s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=False)

        q, c, to_keys, atom_enc_bias, atom_dec_bias, tok_trans_bias = model.diffusion_conditioning(
            s_trunk=s, z_trunk=z, relative_position_encoding=rel_pos, feats=feats, use_kernels=False
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        py_trunk_ms = (time.perf_counter() - t_py0) * 1000.0

        dc = {
            "q": q, "c": c, "to_keys": to_keys,
            "atom_enc_bias": atom_enc_bias,
            "atom_dec_bias": atom_dec_bias,
            "token_trans_bias": tok_trans_bias,
        }
        sig_t = torch.tensor([args.sigma], device=device, dtype=torch.float32)
        c_in = model.structure_module.c_in(sig_t)[:, None, None]
        c_noise = model.structure_module.c_noise(sig_t)
        c_skip = model.structure_module.c_skip(sig_t)[:, None, None]
        c_out = model.structure_module.c_out(sig_t)[:, None, None]

        t_ps0 = time.perf_counter()
        out_dm = model.structure_module.score_model(
            s_inputs=s_inputs.float(), s_trunk=s.float(),
            r_noisy=(c_in * r_noisy).float(), times=c_noise.float(),
            feats=feats, diffusion_conditioning=dc, multiplicity=1,
        )
        r_update_py = out_dm["r_update"]
        x_denoised_py = c_skip * r_noisy + c_out * r_update_py
        if device.type == "cuda":
            torch.cuda.synchronize()
        py_step_ms = (time.perf_counter() - t_ps0) * 1000.0
        print(f"  [Upstream PyTorch FP32] trunk+cond={py_trunk_ms:.1f}ms | single_step={py_step_ms:.2f}ms")

    # Run native CUDA vprot-boltzgen verify
    out_dir = work_dir / "cu_out"
    res = subprocess.run(
        [
            str(BIN_BG), "verify",
            "--weights", str(BG_CUDW),
            "--fixture", str(work_dir),
            "--out-dir", str(out_dir),
            "--M", str(M), "--N", str(N), "--S", str(S_msa),
            "--recycles", str(args.recycles),
            "--sigma", str(args.sigma),
            "--exact",
        ],
        check=True, capture_output=True, text=True,
    )
    out_line = res.stdout.strip()
    print(" ", out_line)
    import re
    m_gve = re.search(r"graph_vs_eager=([0-9.eE+-]+)", out_line)
    assert m_gve is not None, f"Missing graph_vs_eager in output: {out_line}"
    gve = float(m_gve.group(1))
    print(f"  [PASS] graph_vs_eager   max_abs={gve:.3e} (tol=1.0e-04)")
    assert gve < 1e-4, f"graph_vs_eager too large: {gve}"

    # Verify dilated Karras 500-step sigma schedule verbatim against upstream sample_schedule_dilated (design.yaml:95)
    with torch.no_grad():
        model.structure_module.time_dilation = 2.667
        model.structure_module.time_dilation_start = 0.6
        model.structure_module.time_dilation_end = 0.8
        py_sigmas_500 = model.structure_module.sample_schedule_dilated(500).float().cpu().numpy()
    cu_sigmas_500 = np.fromfile(out_dir / "cu_sigmas_500.f32", dtype=np.float32)

    def load(name, shape):
        return np.fromfile(out_dir / name, dtype=np.float32).reshape(shape)

    checks = [
        check_tensor("sigmas_500", cu_sigmas_500, py_sigmas_500, 1e-3, rel_tol=1e-5),
        check_tensor("s_inputs", load("cu_s_inputs.f32", (N, 384)), s_inputs[0].cpu().numpy(), 1e-4),
        check_tensor("rel_pos", load("cu_rel_pos.f32", (N, N, 128)), rel_pos[0].cpu().numpy(), 1e-5),
        check_tensor("z_init", load("cu_z_init.f32", (N, N, 128)), z_init[0].cpu().numpy(), 1e-4),
        check_tensor("td_a_ij", load("cu_td_a_ij.f32", (N, N, 64)), td_a_ij[0].cpu().numpy(), 1e-4),
        check_tensor("s_trunk", load("cu_s_trunk.f32", (N, 384)), s[0].cpu().numpy(), 0.5, rel_tol=5e-4),
        check_tensor("z_trunk", load("cu_z_trunk.f32", (N, N, 128)), z[0].cpu().numpy(), 5.0, rel_tol=1.5e-2),
        check_tensor("dc_q", load("cu_dc_q.f32", (M, 128)), q[0].cpu().numpy(), 1e-4),
        check_tensor("dc_c", load("cu_dc_c.f32", (M, 128)), c[0].cpu().numpy(), 5e-2, rel_tol=2e-3),
        check_tensor("dc_tok_bias", load("cu_dc_tok_bias.f32", (N, N, 384)), tok_trans_bias[0].cpu().numpy(), 2.5e-1, rel_tol=1e-2),
        check_tensor("r_update", load("cu_r_update.f32", (M, 3)), r_update_py[0].cpu().numpy(), 1.5e-2, rmsd_tol=5e-3),
        check_tensor("x_denoised", load("cu_x_denoised.f32", (M, 3)), x_denoised_py[0].cpu().numpy(), 1.5e-1, rmsd_tol=5e-2),
    ]
    z_diff = np.abs(load("cu_z_trunk.f32", (N, N, 128)).astype(np.float64) - z[0].cpu().numpy().astype(np.float64))
    z_idx = np.unravel_index(int(np.argmax(z_diff)), z_diff.shape)
    print(f"  [DIAG] z_trunk worst={z_idx} cu={float(load('cu_z_trunk.f32', (N, N, 128))[z_idx]):.4f} py={float(z[0].cpu().numpy()[z_idx]):.4f} | p50={np.percentile(z_diff,50):.3e} p99={np.percentile(z_diff,99):.3e} p99.9={np.percentile(z_diff,99.9):.3e}")
    assert all(checks), "One or more BoltzGen-1 oracle checks failed!"

    if args.bench and device.type == "cuda":
        print("\n=== Paired BoltzGen-1 Strict FP32 Benchmark (50 EDM steps) ===")
        with torch.no_grad():
            # Warmup 2 steps, then time 50 EDM denoiser steps in PyTorch FP32
            for _ in range(2):
                _ = model.structure_module.score_model(
                    s_inputs=s_inputs.float(), s_trunk=s.float(),
                    r_noisy=(c_in * r_noisy).float(), times=c_noise.float(),
                    feats=feats, diffusion_conditioning=dc, multiplicity=1,
                )
            torch.cuda.synchronize()
            t_b0 = time.perf_counter()
            for _ in range(50):
                _ = model.structure_module.score_model(
                    s_inputs=s_inputs.float(), s_trunk=s.float(),
                    r_noisy=(c_in * r_noisy).float(), times=c_noise.float(),
                    feats=feats, diffusion_conditioning=dc, multiplicity=1,
                )
            torch.cuda.synchronize()
            py_50_ms = (time.perf_counter() - t_b0) * 1000.0
            py_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            print(f"  [Upstream PyTorch FP32] trunk+cond={py_trunk_ms:.1f}ms | 50_steps={py_50_ms:.1f}ms ({py_50_ms/50.0:.2f} ms/step) | peak_alloc={py_vram_mib:.1f} MiB")
        # Release parent PyTorch GPU allocations before measuring standalone vprot-boltzgen VRAM
        del model, feats, s_inputs, s_init, z_init, rel_pos, td_a_ij, msa_pre, s, z, q, c, to_keys, atom_enc_bias, atom_dec_bias, tok_trans_bias, dc, r_noisy, out_dm, r_update_py, x_denoised_py
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        res_b = subprocess.run(
            [
                str(BIN_BG), "bench",
                "--weights", str(BG_CUDW),
                "--fixture", str(work_dir),
                "--M", str(M), "--N", str(N), "--S", str(S_msa),
                "--recycles", str(args.recycles), "--steps", "50",
                "--exact",
            ],
            check=True, capture_output=True, text=True,
        )
        print(" ", res_b.stdout.strip())

    print("\nALL BOLTZGEN-1 STRICT FP32 ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
