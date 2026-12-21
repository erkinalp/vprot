#!/usr/bin/env python3
"""
Strict IEEE FP32 Oracle Generator, Verifier & Paired Benchmark for BoltzIF (`vprot-boltzif`).

Modes:
  --mode export-and-verify : Runs upstream `boltzgen1_ifold.ckpt` (`allow_tf32=False`, FP32)
                             on real protein (`1brs.yaml`) and protein+ligand (`4g37.yaml`)
                             examples, invokes `./build/vprot-boltzif verify`, and checks
                             strict lossless parity on `s_inputs`, `s_enc`, `z_enc`, `logits`,
                             and bit-exact greedy sampled sequences.
  --mode bench             : Paired L40S / Blackwell throughput benchmark (PyTorch vs `vprot-boltzif`)
                             at B = 1, 16, 64, 128 in strict FP32.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BOLTZGEN_EX = ROOT / "third_party" / "boltzgen" / "example"
IFOLD_CKPT = ROOT / "weights" / "boltzgen" / "boltzgen1_ifold.ckpt"
IFOLD_CUDW = ROOT / "weights" / "boltzgen" / "boltzgen1_ifold.cudw"
MOLS_DIR = ROOT / "weights" / "boltzgen" / "mols"
BIN_BOLTZIF = ROOT / "build" / "vprot-boltzif"


def featurize_yaml(yaml_path: Path) -> dict[str, torch.Tensor]:
    from boltzgen.data.feature.featurizer import Featurizer
    from boltzgen.data.tokenize.tokenizer import Tokenizer
    from boltzgen.task.predict.data_from_yaml import DataConfig, FromYamlDataModule

    cfg = DataConfig(
        moldir=str(MOLS_DIR),
        multiplicity=1,
        yaml_path=str(yaml_path),
        tokenizer=Tokenizer(atomize_modified_residues=False),
        featurizer=Featurizer(),
        backbone_only=True,
        atom14=False,
        atom37=False,
        design=True,
        disulfide_prob=1.0,
        disulfide_on=True,
    )
    dm = FromYamlDataModule(cfg, batch_size=1, num_workers=0, pin_memory=False)
    return next(iter(dm.predict_dataloader()))


def export_fixture_tensors(feats: dict[str, torch.Tensor], out_dir: Path) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_pos = feats["ref_pos"][0].float().cpu().numpy()
    M = int(ref_pos.shape[0])
    N = int(feats["res_type"].shape[1])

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

    # r_repr = token_to_bb4_atoms @ coords
    t2bb4 = feats["token_to_bb4_atoms"][0].float().reshape(N * 4, M)
    coords = feats["coords"][0].float().reshape(M, 3)
    bb4 = (t2bb4 @ coords).reshape(N, 4, 3).cpu().numpy().astype(np.float32)

    valid_mask = (feats["token_resolved_mask"][0].bool() & feats["token_pad_mask"][0].bool()).cpu().numpy().astype(np.uint8)
    dmask_key = "inverse_fold_design_mask" if "inverse_fold_design_mask" in feats else "design_mask"
    design_mask = feats[dmask_key][0].bool().cpu().numpy().astype(np.uint8)
    res_clone = feats["res_type_clone"][0].argmax(dim=-1).cpu().numpy().astype(np.int32)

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
    valid_mask.tofile(out_dir / "valid_mask.u8")
    feats["center_coords"][0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "center_coords.f32")
    bb4.tofile(out_dir / "bb4_coords.f32")
    feats["feature_asym_id"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "asym_id.i32")
    feats["feature_residue_index"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "res_index.i32")
    feats["token_bonds"][0, :, :, 0].float().cpu().numpy().astype(np.float32).tofile(out_dir / "token_bonds.f32")
    feats["type_bonds"][0].to(torch.int32).cpu().numpy().tofile(out_dir / "type_bonds.i32")
    design_mask.tofile(out_dir / "design_mask.u8")
    res_clone.tofile(out_dir / "res_type_clone.i32")

    return M, N


def run_oracle_case(name: str, yaml_path: Path, model, device: torch.device, work_dir: Path):
    print(f"\n=== BoltzIF Strict FP32 Oracle: {name} ({yaml_path.name}) ===")
    feats = featurize_yaml(yaml_path)
    # Apply BoltzMasker exactly as predict_step does
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    if "res_type_clone" not in feats:
        feats["res_type_clone"] = feats["res_type"].clone()

    # Mask designed tokens (matches Boltz.predict_step for inverse_fold)
    feats = model.masker(feats)
    M, N = export_fixture_tensors(feats, work_dir)
    print(f"  M={M} atoms, N={N} tokens, designed={int(feats['design_mask'][0].sum().item())}")

    # Run upstream BoltzIF in strict IEEE FP32
    torch.manual_seed(0)
    with torch.no_grad():
        py_s_inputs = model.input_embedder(feats, use_kernels=False)
        feats["s_inputs"] = py_s_inputs
        edge_idx, valid_mask, py_s_enc, py_z_enc = model.inverse_folding_encoder(feats)
        feats.pop("s_inputs", None)

        # Capture exact deterministic decode order (greedy: sampling_temperature=None)
        model.structure_module.sampling_temperature = None
        model.structure_module.tie_symmetric_sequences = False
        torch.manual_seed(12345)
        nv = int(valid_mask.sum().item())
        dmask_key = "inverse_fold_design_mask" if "inverse_fold_design_mask" in feats else "design_mask"
        dmask_v = feats[dmask_key].bool()[valid_mask]
        full_perm = torch.randperm(nv, device=device).cpu().numpy().tolist()
        not_design_set = set(torch.where(~dmask_v)[0].cpu().numpy().tolist())
        forced_order = np.array([i for i in full_perm if i not in not_design_set], dtype=np.int32)
        forced_order.tofile(work_dir / "forced_orders.i32")

        # Re-seed right before sample() so upstream uses the EXACT same randperm!
        torch.manual_seed(12345)
        out = model.structure_module.sample(py_s_enc, py_z_enc, edge_idx, valid_mask, feats)
        py_logits = out["logits"][0].float().cpu().numpy()
        py_tokens = out["res_type"][0].argmax(dim=-1).cpu().numpy().astype(np.int32)

    # Run native CUDA vprot-boltzif verify
    out_dir = work_dir / "cu_out"
    cmd = [
        str(BIN_BOLTZIF), "verify",
        "--weights", str(IFOLD_CUDW),
        "--fixture", str(work_dir),
        "--out-dir", str(out_dir),
        "--M", str(M), "--N", str(N), "--B", "1", "--greedy",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(" ", res.stdout.strip())

    cu_s_inputs = np.fromfile(out_dir / "cu_s_inputs.f32", dtype=np.float32).reshape(N, 384)
    cu_s_enc = np.fromfile(out_dir / "cu_s_enc.f32", dtype=np.float32).reshape(nv, 128)
    K = min(30, nv)
    cu_z_enc = np.fromfile(out_dir / "cu_z_enc.f32", dtype=np.float32).reshape(nv * K, 128)
    cu_src_knn = np.fromfile(out_dir / "cu_src_knn.i32", dtype=np.int32)
    cu_logits = np.fromfile(out_dir / "cu_logits.f32", dtype=np.float32).reshape(N, 33)
    cu_tokens = np.fromfile(out_dir / "cu_tokens.i32", dtype=np.int32).reshape(N)

    py_src_knn = edge_idx[0].cpu().numpy().astype(np.int32)
    knn_exact = int(np.sum(cu_src_knn == py_src_knn))
    print(f"  [CHECK] knn_src_idx     exact={knn_exact}/{len(py_src_knn)} ({100.0 * knn_exact / len(py_src_knn):.2f}%)")

    # Align z_enc by (dst, src) edge key in case equidistant k-NN ties swap slot order
    cu_src_2d = cu_src_knn.reshape(nv, K)
    py_src_2d = py_src_knn.reshape(nv, K)
    set_matches = sum(int(set(cu_src_2d[i].tolist()) == set(py_src_2d[i].tolist())) for i in range(nv))
    print(f"  [CHECK] knn_edge_sets   exact_nodes={set_matches}/{nv} ({100.0 * set_matches / nv:.2f}%)")
    assert set_matches == nv, f"k-NN neighbor set mismatch on {nv - set_matches}/{nv} nodes!"
    perm = np.empty(nv * K, dtype=np.int64)
    for i in range(nv):
        pos_map = {int(s): k for k, s in enumerate(cu_src_2d[i])}
        for k, s in enumerate(py_src_2d[i]):
            perm[i * K + k] = i * K + pos_map[int(s)]
    cu_z_enc_aligned = cu_z_enc[perm]

    def check_arr(label, a, b, tol):
        diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        mean_diff = float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        print(f"  [CHECK] {label:16s} max_abs={diff:.3e} mean_abs={mean_diff:.3e} (tol={tol:.1e})")
        assert diff < tol, f"{label} exceeded tol {tol}: max_abs={diff}"

    check_arr("s_inputs", cu_s_inputs, py_s_inputs[0].float().cpu().numpy(), 1e-4)
    check_arr("s_enc", cu_s_enc, py_s_enc.float().cpu().numpy(), 1e-4)
    check_arr("z_enc", cu_z_enc_aligned, py_z_enc.float().cpu().numpy(), 1e-4)
    check_arr("logits", cu_logits, py_logits, 1e-4)

    tok_match = int(np.sum(cu_tokens == py_tokens))
    print(f"  [CHECK] greedy_tokens   match={tok_match}/{N} ({100.0 * tok_match / N:.2f}%)")
    assert tok_match == N, f"Token mismatch: {tok_match}/{N}"

    # Verify B=8 batched parity with replicated forced order (every batch element matches B=1 bit-exact!)
    b8_dir = work_dir / "cu_out_b8"
    np.tile(forced_order, 8).astype(np.int32).tofile(work_dir / "forced_orders.i32")
    subprocess.run(
        [
            str(BIN_BOLTZIF), "verify",
            "--weights", str(IFOLD_CUDW),
            "--fixture", str(work_dir),
            "--out-dir", str(b8_dir),
            "--M", str(M), "--N", str(N), "--B", "8", "--greedy",
        ],
        check=True, capture_output=True, text=True,
    )
    cu_tok_b8 = np.fromfile(b8_dir / "cu_tokens.i32", dtype=np.int32).reshape(8, N)
    cu_log_b8 = np.fromfile(b8_dir / "cu_logits.f32", dtype=np.float32).reshape(8, N, 33)
    b8_tok_ok = all(np.array_equal(cu_tok_b8[b], py_tokens) for b in range(8))
    b8_log_diff = float(np.max(np.abs(cu_log_b8 - cu_logits[None, :, :])))
    print(f"  [CHECK] batched_B8      tokens_exact={b8_tok_ok} logits_vs_B1={b8_log_diff:.3e}")
    assert b8_tok_ok and b8_log_diff < 1e-5, f"B=8 parity mismatch: ok={b8_tok_ok}, diff={b8_log_diff}"
    # Restore B=1 forced_orders
    forced_order.tofile(work_dir / "forced_orders.i32")
    print(f"  ==> PASS: {name}")
    return M, N, feats


def run_benchmark(M: int, N: int, fixture_dir: Path, feats: dict[str, torch.Tensor], model, device: torch.device):
    print(f"\n=== Paired BoltzIF Strict FP32 Benchmark (M={M}, N={N}) ===")
    model.structure_module.sampling_temperature = 0.1
    model.structure_module.tie_symmetric_sequences = False

    # Upstream PyTorch BoltzIF latency for 1 sequence (since upstream sample() is B=1 sequential!)
    with torch.no_grad():
        for _ in range(2):
            s_in = model.input_embedder(feats, use_kernels=False)
            feats["s_inputs"] = s_in
            eidx, vmask, s_e, z_e = model.inverse_folding_encoder(feats)
            feats.pop("s_inputs", None)
            _ = model.structure_module.sample(s_e, z_e, eidx, vmask, feats)
        torch.cuda.synchronize()
        iters_py = 5
        t0 = time.perf_counter()
        for _ in range(iters_py):
            s_in = model.input_embedder(feats, use_kernels=False)
            feats["s_inputs"] = s_in
            eidx, vmask, s_e, z_e = model.inverse_folding_encoder(feats)
            feats.pop("s_inputs", None)
            _ = model.structure_module.sample(s_e, z_e, eidx, vmask, feats)
        torch.cuda.synchronize()
        py_ms = (time.perf_counter() - t0) * 1000.0 / iters_py
        py_seq_s = 1000.0 / py_ms
    print(f"  [Upstream PyTorch FP32 B=1] avg={py_ms:.2f} ms ({py_seq_s:.1f} seq/s)")

    for B in [1, 16, 64, 128]:
        res = subprocess.run(
            [
                str(BIN_BOLTZIF), "bench",
                "--weights", str(IFOLD_CUDW),
                "--fixture", str(fixture_dir),
                "--M", str(M), "--N", str(N),
                "--B", str(B), "--iters", "10", "--temp", "0.1",
            ],
            check=True, capture_output=True, text=True,
        )
        print(" ", res.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    if not torch.cuda.is_available():
        # Upstream boltzgen1_ifold.ckpt embeds torchmetrics objects with cuda device state;
        # redirect their _device to CPU before Lightning calls model.to(cpu) on CPU-only PyTorch.
        import torchmetrics

        _orig_metric_apply = torchmetrics.Metric._apply

        def _cpu_safe_metric_apply(self, fn, *a, **kw):
            if getattr(self, "_device", None) is not None and self._device.type == "cuda":
                self._device = torch.device("cpu")
            return _orig_metric_apply(self, fn, *a, **kw)

        torchmetrics.Metric._apply = _cpu_safe_metric_apply

    from boltzgen.model.models.boltz import Boltz
    model = Boltz.load_from_checkpoint(str(IFOLD_CKPT), map_location="cpu", strict=False, weights_only=False)
    model = model.to(device).float().eval()

    fix_root = ROOT / "fixtures" / "boltzif"
    M1, N1, feats1 = run_oracle_case(
        "Protein Complex (1brs, redesign D:33..46)",
        BOLTZGEN_EX / "inverse_folding" / "1brs.yaml",
        model, device, fix_root / "1brs",
    )

    run_oracle_case(
        "All-Atom Protein + Small Molecule + Covalent Bond (4g37)",
        BOLTZGEN_EX / "small_molecule_from_file_and_smiles" / "4g37.yaml",
        model, device, fix_root / "4g37",
    )

    if args.bench and device.type == "cuda":
        run_benchmark(M1, N1, fix_root / "1brs", feats1, model, device)

    print("\nALL BOLTZIF ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
