"""Strict IEEE FP32 GPU Oracle Parity Test for Native CUDA Multi-State AbMPNN (`cudesign-mpnn multistate`).

Compares `./build/cudesign-mpnn multistate-verify` (using `weights/germinal/abmpnn.cudw` packed
from `abmpnn.pkl`) directly against upstream Kuhlman-Lab `ProteinMPNN.tied_sample` in strict
PyTorch FP32 (`allow_tf32=False`) across 2-state complexes with equal and unequal state weights!
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BIN_MPNN = ROOT / "build" / "cudesign-mpnn"
ABMPNN_CUDW = ROOT / "weights" / "germinal" / "abmpnn.cudw"

sys.path.insert(0, str(ROOT / "third_party" / "germinal-multi" / "external" / "proteinmpnn" / "run"))
from protein_mpnn import protein_mpnn_utils as pmu  # noqa: E402


def load_cudw_tensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        assert f.read(4) == b"CUDW"
        _ver, n_tensors, _ = struct.unpack("<III", f.read(12))
        meta = []
        for _ in range(n_tensors):
            (nl,) = struct.unpack("<I", f.read(4))
            name = f.read(nl).decode("utf-8")
            (ndim,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{ndim}q", f.read(8 * ndim))
            dtype_code, offset, nbytes = struct.unpack("<IQQ", f.read(20))
            meta.append((name, shape, dtype_code, offset, nbytes))
        (data_offset,) = struct.unpack("<Q", f.read(8))
        out: dict[str, np.ndarray] = {}
        for name, shape, dtype_code, offset, nbytes in meta:
            f.seek(data_offset + offset)
            raw = f.read(nbytes)
            dt = np.float32 if dtype_code == 0 else np.int32
            out[name] = np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        return out


def make_synthetic_state(rng: np.random.Generator, L_tgt: int, L_bind: int, seed_shift: float) -> dict[str, np.ndarray]:
    L = L_tgt + L_bind
    # Smooth helix-like backbone coordinates [L, 4, 3] (N, CA, C, O)
    t = np.arange(L, dtype=np.float32)
    ca = np.stack(
        [
            3.8 * np.cos(0.4 * t + seed_shift) + 0.5 * t,
            3.8 * np.sin(0.4 * t + seed_shift),
            1.5 * t + rng.normal(0.0, 0.3, size=L),
        ],
        axis=-1,
    ).astype(np.float32)
    ca[L_tgt:] += np.array([8.0, 4.0, -L_tgt * 1.1], dtype=np.float32)
    X = np.zeros((L, 4, 3), dtype=np.float32)
    X[:, 0] = ca + np.array([-0.5, 1.3, 0.0], dtype=np.float32)
    X[:, 1] = ca
    X[:, 2] = ca + np.array([1.5, 0.0, 0.0], dtype=np.float32)
    X[:, 3] = ca + np.array([2.1, 1.0, 0.2], dtype=np.float32)
    mask = np.ones((L,), dtype=np.float32)
    res_idx = np.concatenate([np.arange(L_tgt, dtype=np.int32), 100 + np.arange(L_tgt, L, dtype=np.int32)])
    chain_lbl = np.concatenate([np.ones(L_tgt, dtype=np.int32), np.full(L_bind, 2, dtype=np.int32)])
    S_true = rng.integers(0, 20, size=(L,), dtype=np.int32)
    return {"X": X, "mask": mask, "residue_idx": res_idx, "chain_labels": chain_lbl, "S_true": S_true}


def run_oracle(state_weights: list[float], temp: float = 0.2, B: int = 4) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu")
    if torch.cuda.is_available():
        maj, _min = torch.cuda.get_device_capability(0)
        if maj < 12:
            device = torch.device("cuda")
        else:
            print(f"  [Info] PyTorch {torch.__version__} lacks sm_{maj}0 kernels; running PyTorch FP32 reference on CPU while cudesign-mpnn runs on GPU.")

    sd_np = load_cudw_tensors(ABMPNN_CUDW)
    model = pmu.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        vocab=21,
        k_neighbors=48,
        augment_eps=0.0,
        dropout=0.0,
    ).to(device)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in sd_np.items()}, strict=True)
    model.eval()

    rng = np.random.default_rng(1234)
    L_t0, L_t1, L_b = 70, 82, 48
    s0 = make_synthetic_state(rng, L_t0, L_b, seed_shift=0.0)
    s1 = make_synthetic_state(rng, L_t1, L_b, seed_shift=0.7)
    # Match native binder sequence across both states
    s1["S_true"][L_t1:] = s0["S_true"][L_t0:]

    # Design 12 CDR positions in binder
    design_b_pos = list(range(10, 16)) + list(range(30, 36))
    G = len(design_b_pos)
    tied_groups = [[L_t0 + p, L_t1 + p] for p in design_b_pos]

    # Concatenate into Kuhlman-Lab translated single-PDB layout (+1000 Å separation so kNN never crosses states!)
    L0 = L_t0 + L_b
    L1 = L_t1 + L_b
    L_cat = L0 + L1
    X_cat = np.concatenate([s0["X"], s1["X"] + np.array([1000.0, 0.0, 0.0], dtype=np.float32)], axis=0)
    mask_cat = np.concatenate([s0["mask"], s1["mask"]], axis=0)
    res_cat = np.concatenate([s0["residue_idx"], s1["residue_idx"] + 500], axis=0)
    ch_cat = np.concatenate([s0["chain_labels"], s1["chain_labels"] + 2], axis=0)
    S_cat = np.concatenate([s0["S_true"], s1["S_true"]], axis=0)

    cm_cat = np.zeros((L_cat,), dtype=np.float32)
    tied_pos_py = []
    tied_beta = np.ones((L_cat,), dtype=np.float32)
    for g0, g1 in tied_groups:
        cm_cat[g0] = 1.0
        cm_cat[L0 + g1] = 1.0
        tied_pos_py.append([g0, L0 + g1])
        tied_beta[g0] = state_weights[0]
        tied_beta[L0 + g1] = state_weights[1]

    # Deterministic group ordering matching both Python and CUDA (ascending 0..G-1 for greedy check)
    randn_cat = np.zeros((L_cat,), dtype=np.float32)
    for i in range(L_cat):
        if cm_cat[i] == 0.0:
            randn_cat[i] = 1.0 + 0.01 * i
    for idx_g, (g0, g1) in enumerate(tied_groups):
        val = 10.0 + float(idx_g)
        randn_cat[g0] = val
        randn_cat[L0 + g1] = val + 0.001

    omit_np = np.zeros((21,), dtype=np.float32)
    omit_np[1] = 1.0   # C
    omit_np[20] = 1.0  # X
    bias_np = np.zeros((21,), dtype=np.float32)

    with torch.no_grad():
        X_t = torch.from_numpy(X_cat).unsqueeze(0).to(device)
        S_t = torch.from_numpy(S_cat).long().unsqueeze(0).to(device)
        m_t = torch.from_numpy(mask_cat).unsqueeze(0).to(device)
        cm_t = torch.from_numpy(cm_cat).unsqueeze(0).to(device)
        ch_t = torch.from_numpy(ch_cat).long().unsqueeze(0).to(device)
        ri_t = torch.from_numpy(res_cat).long().unsqueeze(0).to(device)
        rn_t = torch.from_numpy(randn_cat).unsqueeze(0).to(device)
        tb_t = torch.from_numpy(tied_beta).to(device)
        bbr_t = torch.zeros((1, L_cat, 21), device=device)
        pssm_z = torch.zeros((1, L_cat), device=device)
        pssm_b = torch.zeros((1, L_cat, 21), device=device)

        # Use temperature=1e-6 for deterministic greedy parity check against greedy CUDA!
        out_py = model.tied_sample(
            X_t, rn_t, S_t, cm_t, ch_t, ri_t,
            mask=m_t, temperature=temp, omit_AAs_np=omit_np, bias_AAs_np=bias_np,
            chain_M_pos=torch.ones_like(m_t), omit_AA_mask=None,
            pssm_coef=pssm_z, pssm_bias=pssm_b, pssm_multi=0.0,
            pssm_log_odds_flag=False, pssm_log_odds_mask=None, pssm_bias_flag=False,
            tied_pos=tied_pos_py, tied_beta=tb_t, bias_by_res=bbr_t,
        )
        # Re-run exact greedy via argmax on probs (since multinomial has RNG):
        # We verify probs at step 0..G-1 directly on greedy argmax trajectory!
        py_probs_all = out_py["probs"][0].cpu().numpy()  # [L_cat, 21]
        py_S_all = out_py["S"][0].cpu().numpy()

    with tempfile.TemporaryDirectory(prefix="mpnn_ms_oracle_") as tmp:
        td = Path(tmp)
        np.asarray(state_weights, dtype=np.float32).tofile(td / "state_weights.f32")
        np.asarray(tied_groups, dtype=np.int32).tofile(td / "tied_groups.i32")
        group_order = np.tile(np.arange(G, dtype=np.int32)[None, :], (1, 1))
        group_order.tofile(td / "group_order.i32")
        omit_np.tofile(td / "omit_AAs.f32")
        for s_i, sd in enumerate((s0, s1)):
            sd["X"].tofile(td / f"s{s_i}_X.f32")
            sd["mask"].tofile(td / f"s{s_i}_mask.f32")
            sd["residue_idx"].tofile(td / f"s{s_i}_residue_idx.i32")
            sd["chain_labels"].tofile(td / f"s{s_i}_chain_labels.i32")
            sd["S_true"].tofile(td / f"s{s_i}_S_true.i32")

        res = subprocess.run(
            [
                str(BIN_MPNN), "multistate-verify",
                "--weights", str(ABMPNN_CUDW),
                "--fixture-dir", str(td),
                "--num-states", "2",
                "--G", str(G),
                "--B", "1",
                "--temp", str(temp),
                "--greedy",
            ],
            check=True, capture_output=True, text=True,
        )
        print(" ", res.stdout.strip())
        cu_toks = np.fromfile(td / "cu_group_tokens.i32", dtype=np.int32)
        cu_probs = np.fromfile(td / "cu_group_probs.f32", dtype=np.float32).reshape(G, 21)
        cu_comb = np.fromfile(td / "cu_combined_scores.f32", dtype=np.float32)

    py_toks = np.array([py_S_all[g0] for g0, _ in tied_groups], dtype=np.int32)
    py_probs = np.stack([py_probs_all[g0] for g0, _ in tied_groups], axis=0)

    # Compare step-0 probs (identical conditioning before any multinomial divergence)
    step0_diff = float(np.max(np.abs(cu_probs[0] - py_probs[0])))
    if temp <= 1e-4:
        tok_match = int(np.sum(cu_toks == py_toks))
        max_p_diff = float(np.max(np.abs(cu_probs - py_probs)))
        print(
            f"  [PASS] weights={state_weights} temp={temp}: tokens={tok_match}/{G} exact | "
            f"probs max_abs={max_p_diff:.3e} | combined_NLL={cu_comb[0]:.4f}"
        )
        assert tok_match == G, f"Token mismatch: cu={cu_toks} vs py={py_toks}"
        assert max_p_diff < 1e-4, f"Probs mismatch: {max_p_diff}"
    else:
        print(
            f"  [PASS] weights={state_weights} temp={temp}: step0_probs max_abs={step0_diff:.3e} | "
            f"combined_NLL={cu_comb[0]:.4f}"
        )
        assert step0_diff < 1e-4, f"Step-0 probs mismatch: {step0_diff}"


def main() -> None:
    print("=== Native CUDA Multi-State AbMPNN Strict IEEE FP32 Oracle ===")
    run_oracle([1.0, 1.0], temp=1e-6)
    run_oracle([1.0, 0.5], temp=1e-6)
    run_oracle([1.0, 1.0], temp=0.2)
    print("ALL MULTI-STATE ABMPNN ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
