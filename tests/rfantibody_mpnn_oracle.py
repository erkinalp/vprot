"""Deterministic PyTorch oracle fixture generator and strict parity verifier for ProteinMPNN.

Generates exact intermediate and output tensors from upstream RosettaCommons/RFantibody
ProteinMPNN (`third_party/RFantibody/src/rfantibody/proteinmpnn/model/protein_mpnn_utils.py`)
and compares them layer-by-layer against native CUDA `cudesign-mpnn`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _import_upstream():
    import torch
    from rfantibody.proteinmpnn.model.protein_mpnn_utils import (
        ProteinMPNN,
        _S_to_seq,
        _scores,
        cat_neighbors_nodes,
        gather_nodes,
        tied_featurize,
    )
    from rfantibody.proteinmpnn.sample_features import SampleFeatures
    from rfantibody.proteinmpnn.util_protein_mpnn import (
        generate_seqopt_features,
        set_default_args,
    )
    from rfantibody.util.pose import Pose

    return (
        torch,
        ProteinMPNN,
        _S_to_seq,
        _scores,
        cat_neighbors_nodes,
        gather_nodes,
        tied_featurize,
        SampleFeatures,
        generate_seqopt_features,
        set_default_args,
        Pose,
    )


def generate_fixture(
    pdb_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    loop_string: str = "H1,H2,H3,L1,L2,L3",
    batch_size: int = 4,
    k_neighbors: int = 48,
    temperature: float = 1e-6,
    omit_aas: str = "CX",
    seed: int = 42,
    device: str = "cpu",
) -> None:
    (
        torch,
        ProteinMPNN,
        _S_to_seq,
        _scores,
        cat_neighbors_nodes,
        gather_nodes,
        tied_featurize,
        SampleFeatures,
        generate_seqopt_features,
        set_default_args,
        Pose,
    ) = _import_upstream()

    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Use strict FP32 math on GPU too (disable TF32) so oracle is IEEE FP32 ground truth
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    pose = Pose.from_pdb(str(pdb_path))
    sf = SampleFeatures(pose, str(pdb_path))
    sf.loop_string2fixed_res(loop_string)

    tmp_pdb = out_dir / "_tmp_pose.pdb"
    sf.pose.dump_pdb(str(tmp_pdb))
    feature_dict = generate_seqopt_features(str(tmp_pdb), sf.chains)
    tmp_pdb.unlink()

    masked_chains = sf.chains[:-1]
    visible_chains = [sf.chains[-1]]
    chain_id_dict = {feature_dict["name"]: (masked_chains, visible_chains)}
    fixed_positions_dict = {feature_dict["name"]: sf.fixed_res}

    omit_list = [ch for ch in omit_aas.upper() if ch in "ARNDCQEGHILKMFPSTWYVX"]
    arg_dict = set_default_args(batch_size, omit_AAs=omit_list, allow_x=False)
    arg_dict["temperature"] = temperature

    batch_clones = [dict(feature_dict) for _ in range(batch_size)]
    (
        X,
        S,
        mask,
        lengths,
        chain_M,
        chain_encoding_all,
        chain_list_list,
        visible_list_list,
        masked_list_list,
        masked_chain_length_list_list,
        chain_M_pos,
        omit_AA_mask,
        residue_idx,
        dihedral_mask,
        tied_pos_list_of_lists_list,
        pssm_coef,
        pssm_bias,
        pssm_log_odds_all,
        bias_by_res_all,
        tied_beta,
    ) = tied_featurize(
        batch_clones,
        device,
        chain_id_dict,
        fixed_positions_dict,
        arg_dict["omit_AA_dict"],
        arg_dict["tied_positions_dict"],
        arg_dict["pssm_dict"],
        arg_dict["bias_by_res_dict"],
    )

    model = ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=0.0,
        k_neighbors=k_neighbors,
    ).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    B, L = S.shape
    chain_mask_eff = chain_M * chain_M_pos * mask

    with torch.no_grad():
        randn = torch.randn((B, L), device=device)
        decoding_order = torch.argsort((chain_mask_eff + 0.0001) * torch.abs(randn))

        # 1. Intermediate encoder tensors (single backbone)
        E, E_idx = model.features(X[:1], mask[:1], residue_idx[:1], chain_encoding_all[:1])
        h_V = torch.zeros((1, L, 128), device=device)
        h_E = model.W_e(E)
        mask_attend = gather_nodes(mask[:1].unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask[:1].unsqueeze(-1) * mask_attend
        for layer in model.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask[:1], mask_attend)

        # 2. Exact parallel forward() log_probs with explicit decoding_order
        log_probs = model(
            X,
            S,
            mask,
            chain_M * chain_M_pos,
            residue_idx,
            chain_encoding_all,
            randn,
            use_input_decoding_order=True,
            decoding_order=decoding_order,
        )

        # 3. Exact greedy autoregressive sample() with the exact same decoding_order
        #    (also record raw logits before temperature/softmax)
        mask_size = E_idx.shape[1]
        E_idx_b = E_idx.expand(B, -1, -1)
        h_V_b = h_V.expand(B, -1, -1).contiguous()
        h_E_b = h_E.expand(B, -1, -1, -1).contiguous()

        perm_rev = torch.nn.functional.one_hot(decoding_order, num_classes=mask_size).float()
        order_mask_bw = torch.einsum(
            "ij, biq, bjp->bqp",
            1.0 - torch.triu(torch.ones(mask_size, mask_size, device=device)),
            perm_rev,
            perm_rev,
        )
        m_att = torch.gather(order_mask_bw, 2, E_idx_b).unsqueeze(-1)
        m_1d = mask.view(B, L, 1, 1)
        mask_bw = m_1d * m_att
        mask_fw = m_1d * (1.0 - m_att)

        h_S = torch.zeros_like(h_V_b)
        S_sample = torch.zeros((B, L), dtype=torch.int64, device=device)
        all_probs = torch.zeros((B, L, 21), device=device, dtype=torch.float32)
        all_logits = torch.zeros((B, L, 21), device=device, dtype=torch.float32)
        h_V_stack = [h_V_b] + [torch.zeros_like(h_V_b) for _ in range(len(model.decoder_layers))]
        constant = torch.tensor(arg_dict["omit_AAs_np"], device=device, dtype=torch.float32)
        constant_bias = torch.tensor(arg_dict["bias_AAs_np"], device=device, dtype=torch.float32)

        h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E_b, E_idx_b)
        h_EXV_enc = cat_neighbors_nodes(h_V_b, h_EX_enc, E_idx_b)
        h_EXV_enc_fw = mask_fw * h_EXV_enc

        for t_ in range(L):
            t = decoding_order[:, t_]
            cm_t = torch.gather(chain_mask_eff, 1, t[:, None])
            m_t = torch.gather(mask, 1, t[:, None])
            E_idx_t = torch.gather(E_idx_b, 1, t[:, None, None].repeat(1, 1, E_idx_b.shape[-1]))
            h_E_t = torch.gather(h_E_b, 1, t[:, None, None, None].repeat(1, 1, h_E_b.shape[-2], h_E_b.shape[-1]))
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            h_EXV_t = torch.gather(
                h_EXV_enc_fw,
                1,
                t[:, None, None, None].repeat(1, 1, h_EXV_enc_fw.shape[-2], h_EXV_enc_fw.shape[-1]),
            )
            for l_idx, layer in enumerate(model.decoder_layers):
                h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
                h_V_t = torch.gather(h_V_stack[l_idx], 1, t[:, None, None].repeat(1, 1, 128))
                mbw_t = torch.gather(mask_bw, 1, t[:, None, None, None].repeat(1, 1, mask_bw.shape[-2], 1))
                h_ESV_t = mbw_t * h_ESV_dec_t + h_EXV_t
                h_V_stack[l_idx + 1].scatter_(
                    1, t[:, None, None].repeat(1, 1, 128), layer(h_V_t, h_ESV_t, mask_V=m_t)
                )
            h_V_t = torch.gather(h_V_stack[-1], 1, t[:, None, None].repeat(1, 1, 128))[:, 0]
            raw_logits = model.W_out(h_V_t)
            all_logits.scatter_(1, t[:, None, None].repeat(1, 1, 21), raw_logits[:, None, :])
            scaled = raw_logits / temperature - constant[None, :] * 1e8 + constant_bias[None, :] / temperature
            probs = torch.nn.functional.softmax(scaled, dim=-1)
            S_t = torch.argmax(scaled, dim=-1, keepdim=True)
            all_probs.scatter_(1, t[:, None, None].repeat(1, 1, 21), (cm_t[:, :, None] * probs[:, None, :]).float())
            S_true_t = torch.gather(S, 1, t[:, None])
            S_t = (S_t * cm_t + S_true_t * (1.0 - cm_t)).long()
            h_S.scatter_(1, t[:, None, None].repeat(1, 1, 128), model.W_s(S_t))
            S_sample.scatter_(1, t[:, None], S_t)

        # Also cross-check against stock model.sample() directly!
        sample_stock = model.sample(
            X,
            randn,
            S,
            chain_M,
            chain_encoding_all,
            residue_idx,
            mask=mask,
            temperature=temperature,
            omit_AAs_np=arg_dict["omit_AAs_np"],
            bias_AAs_np=arg_dict["bias_AAs_np"],
            chain_M_pos=chain_M_pos,
            omit_AA_mask=omit_AA_mask,
            pssm_coef=pssm_coef,
            pssm_bias=pssm_bias,
            pssm_multi=0,
            pssm_log_odds_flag=False,
            pssm_log_odds_mask=(pssm_log_odds_all > 0).float(),
            pssm_bias_flag=False,
            bias_by_res=bias_by_res_all,
        )
        stock_match = torch.equal(S_sample, sample_stock["S"])
        assert stock_match, "Internal oracle mismatch with stock model.sample()!"

    # Save raw binary inputs and reference outputs
    X[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "X.f32")
    mask[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "mask.f32")
    residue_idx[0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / "residue_idx.i32")
    chain_encoding_all[0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / "chain_labels.i32")
    S.detach().cpu().numpy().astype(np.int32).tofile(out_dir / "S_true.i32")
    chain_mask_eff.detach().cpu().numpy().astype(np.float32).tofile(out_dir / "chain_mask_eff.f32")
    decoding_order.detach().cpu().numpy().astype(np.int32).tofile(out_dir / "decoding_order.i32")
    arg_dict["omit_AAs_np"].astype(np.float32).tofile(out_dir / "omit_AAs.f32")

    h_V[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_h_V.f32")
    h_E[0].detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_h_E.f32")
    E_idx[0].detach().cpu().numpy().astype(np.int32).tofile(out_dir / "ref_E_idx.i32")
    log_probs.detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_log_probs.f32")
    S_sample.detach().cpu().numpy().astype(np.int32).tofile(out_dir / "ref_S_sample.i32")
    all_probs.detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_sample_probs.f32")
    all_logits.detach().cpu().numpy().astype(np.float32).tofile(out_dir / "ref_sample_logits.f32")

    meta = {
        "pdb": str(pdb_path),
        "L": int(L),
        "B": int(B),
        "K": int(E_idx.shape[-1]),
        "temperature": float(temperature),
        "n_designed": int(chain_mask_eff[0].sum().item()),
        "stock_sample_exact_match": bool(stock_match),
        "designed_seqs": [_S_to_seq(S_sample[b], chain_M[b]) for b in range(B)],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Generated ProteinMPNN oracle fixture in {out_dir}: L={L}, B={B}, K={meta['K']}, n_designed={meta['n_designed']}")


def compare_fixture(out_dir: Path, max_diff_tol: float = 1e-4) -> bool:
    meta = json.loads((out_dir / "meta.json").read_text())
    L, B, K = meta["L"], meta["B"], meta["K"]

    def check_f32(name: str, shape: tuple[int, ...], tol: float) -> tuple[bool, float, float]:
        ref = np.fromfile(out_dir / f"ref_{name}.f32", dtype=np.float32).reshape(shape)
        cu = np.fromfile(out_dir / f"cu_{name}.f32", dtype=np.float32).reshape(shape)
        diff = np.abs(ref - cu)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        cos = float(np.dot(ref.ravel(), cu.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(cu.ravel()) + 1e-12))
        ok = max_abs < tol
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:16s} shape={str(shape):16s} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} cos={cos:.8f} (tol={tol:.1e})")
        return ok, max_abs, cos

    print(f"Comparing native CUDA ProteinMPNN vs PyTorch oracle ({out_dir}, L={L}, B={B}, K={K}):")
    ok_all = True

    ref_eidx = np.fromfile(out_dir / "ref_E_idx.i32", dtype=np.int32).reshape(L, K)
    cu_eidx = np.fromfile(out_dir / "cu_E_idx.i32", dtype=np.int32).reshape(L, K)
    eidx_eq = int(np.sum(ref_eidx == cu_eidx))
    eidx_ok = eidx_eq == ref_eidx.size
    print(f"  [{'PASS' if eidx_ok else 'FAIL'}] {'E_idx':16s} exact_match={eidx_eq}/{ref_eidx.size}")
    ok_all &= eidx_ok

    for name, shape in [
        ("h_V", (L, 128)),
        ("h_E", (L, K, 128)),
        ("log_probs", (B, L, 21)),
        ("sample_logits", (B, L, 21)),
        ("sample_probs", (B, L, 21)),
    ]:
        ok, _, _ = check_f32(name, shape, max_diff_tol)
        ok_all &= ok

    ref_S = np.fromfile(out_dir / "ref_S_sample.i32", dtype=np.int32).reshape(B, L)
    cu_S = np.fromfile(out_dir / "cu_S_sample.i32", dtype=np.int32).reshape(B, L)
    seq_eq = int(np.sum(ref_S == cu_S))
    seq_ok = seq_eq == ref_S.size
    print(f"  [{'PASS' if seq_ok else 'FAIL'}] {'S_sample':16s} exact_match={seq_eq}/{ref_S.size}")
    ok_all &= seq_ok

    if not ok_all:
        print("PARITY CHECK FAILED!")
        return False
    print("ALL PROTEINMPNN LOSSLESS PARITY CHECKS PASSED!")
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--pdb", type=Path, required=True)
    g.add_argument("--ckpt", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--loops", type=str, default="H1,H2,H3,L1,L2,L3")
    g.add_argument("--B", type=int, default=4)
    g.add_argument("--K", type=int, default=48)
    g.add_argument("--temp", type=float, default=1e-6)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", type=str, default="cpu")

    c = sub.add_parser("compare")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--tol", type=float, default=1e-4)

    args = p.parse_args()
    if args.cmd == "generate":
        generate_fixture(
            pdb_path=args.pdb,
            ckpt_path=args.ckpt,
            out_dir=args.out_dir,
            loop_string=args.loops,
            batch_size=args.B,
            k_neighbors=args.K,
            temperature=args.temp,
            seed=args.seed,
            device=args.device,
        )
    elif args.cmd == "compare":
        if not compare_fixture(args.out_dir, max_diff_tol=args.tol):
            sys.exit(1)


if __name__ == "__main__":
    main()
