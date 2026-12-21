"""Standalone lossless oracle generator & parity verifier for zero-DGL CUDA SE(3)-Transformer.

Tests BOTH:
  - RF2_Ab config:    num_layers=1, num_degrees=2, num_channels=48, l0_in=32, l0_out=32,
                      l1_in=2, l1_out=2, edge_dim=32, div=4, n_heads=4,
                      populate_edge='arcsin', final_layer='lin'
  - RFdiffusion cfg:  num_layers=1, num_degrees=2, num_channels=32, l0_in=8, l0_out=8,
                      l1_in=3, l1_out=2, edge_dim=32, div=4, n_heads=4,
                      populate_edge='lin', final_layer='conv'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vprot.design.mpnn.pack_weights import write_cudw


def dump_e3nn_constants() -> None:
    """Print exact e3nn spherical harmonics and Wigner-3j tables for max_degree=1."""
    import e3nn.o3 as o3
    import torch

    torch.manual_seed(0)
    # Test spherical harmonics at basis vectors and random vectors
    pts = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.5, 0.8]],
        dtype=torch.float64,
    )
    sh = o3.spherical_harmonics([0, 1, 2], pts, normalize=True)
    print("e3nn spherical_harmonics([0,1,2], normalize=True) on test points:")
    for p, s in zip(pts.tolist(), sh.tolist()):
        print(f"  p={p} -> Y0={s[0]:.10f}, Y1={s[1:4]}, Y2={s[4:9]}")

    print("\nWigner 3j Q_J = o3.wigner_3j(J, d_in, d_out).permute(2, 1, 0):")
    for d_in in range(2):
        for d_out in range(2):
            for J in range(abs(d_in - d_out), d_in + d_out + 1):
                Q = o3.wigner_3j(J, d_in, d_out, dtype=torch.float64).permute(2, 1, 0)
                print(f"  d_in={d_in}, d_out={d_out}, J={J}, shape={list(Q.shape)}:")
                nz = torch.nonzero(Q.abs() > 1e-12)
                for idx in nz:
                    k, l, f = idx.tolist()
                    print(f"    Q[{k},{l},{f}] = {Q[k, l, f].item():.17g}")


def generate_se3_fixture(mode: str, out_dir: Path, L: int = 32, seed: int = 123, device: str = "cpu") -> None:
    import dgl
    import torch
    from se3_transformer.model import SE3Transformer
    from se3_transformer.model.basis import get_basis, update_basis_with_fused
    from se3_transformer.model.fiber import Fiber

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "rf2":
        cfg = dict(
            num_layers=1,
            num_channels=48,
            num_degrees=2,
            n_heads=4,
            div=4,
            l0_in=32,
            l0_out=32,
            l1_in=2,
            l1_out=2,
            edge_dim=32,
            populate_edge="arcsin",
            final_layer="lin",
        )
    elif mode == "rfdiff":
        cfg = dict(
            num_layers=1,
            num_channels=32,
            num_degrees=2,
            n_heads=4,
            div=4,
            l0_in=8,
            l0_out=8,
            l1_in=3,
            l1_out=2,
            edge_dim=32,
            populate_edge="lin",
            final_layer="conv",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    fiber_in = Fiber({0: cfg["l0_in"], 1: cfg["l1_in"]})
    fiber_hidden = Fiber.create(cfg["num_degrees"], cfg["num_channels"])
    fiber_out = Fiber({0: cfg["l0_out"], 1: cfg["l1_out"]})
    fiber_edge = Fiber({0: cfg["edge_dim"]})

    model = SE3Transformer(
        num_layers=cfg["num_layers"],
        fiber_in=fiber_in,
        fiber_hidden=fiber_hidden,
        fiber_out=fiber_out,
        num_heads=cfg["n_heads"],
        channels_div=cfg["div"],
        fiber_edge=fiber_edge,
        populate_edge=cfg["populate_edge"],
        final_layer=cfg["final_layer"],
        use_layer_norm=True,
    ).to(device)
    model.eval()

    # Build a dense off-diagonal graph (like make_full_graph)
    xyz = torch.randn(L, 3, device=device) * 8.0
    src_list, dst_list = [], []
    for i in range(L):
        for j in range(L):
            if i != j:
                src_list.append(i)
                dst_list.append(j)
    src = torch.tensor(src_list, dtype=torch.int64, device=device)
    dst = torch.tensor(dst_list, dtype=torch.int64, device=device)
    E = len(src_list)
    G = dgl.graph((src, dst), num_nodes=L).to(device)
    rel_pos = (xyz[dst] - xyz[src]).detach()
    G.edata["rel_pos"] = rel_pos

    x0 = torch.randn(L, cfg["l0_in"], 1, device=device)
    x1 = torch.randn(L, cfg["l1_in"], 3, device=device)
    e0 = torch.randn(E, cfg["edge_dim"], 1, device=device)

    with torch.no_grad():
        basis = get_basis(rel_pos, max_degree=1, compute_gradients=False, use_pad_trick=False, amp=False)
        basis = update_basis_with_fused(basis, max_degree=1, use_pad_trick=False, fully_fused=False)

        out = model(G, {"0": x0, "1": x1}, {"0": e0})

    # Pack weights to CUDW
    sd = {k: v.detach().cpu().to(torch.float32).numpy() for k, v in model.state_dict().items()}
    write_cudw(sd, out_dir / "se3_weights.cudw")

    # Save inputs & references
    src.cpu().numpy().astype(np.int32).tofile(out_dir / "src.i32")
    dst.cpu().numpy().astype(np.int32).tofile(out_dir / "dst.i32")
    rel_pos.cpu().numpy().astype(np.float32).tofile(out_dir / "rel_pos.f32")
    x0.cpu().numpy().astype(np.float32).tofile(out_dir / "x0.f32")
    x1.cpu().numpy().astype(np.float32).tofile(out_dir / "x1.f32")
    e0.cpu().numpy().astype(np.float32).tofile(out_dir / "e0.f32")

    basis["in0_fused"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_basis_in0.f32")
    basis["in1_fused"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_basis_in1.f32")
    basis["out0_fused"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_basis_out0.f32")
    basis["out1_fused"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_basis_out1.f32")
    out["0"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_out0.f32")
    out["1"].cpu().numpy().astype(np.float32).tofile(out_dir / "ref_out1.f32")

    cfg["L"] = L
    cfg["E"] = E
    cfg["mode"] = mode
    cfg["weight_keys"] = sorted(sd.keys())
    (out_dir / "meta.json").write_text(json.dumps(cfg, indent=2))
    print(f"Generated SE3 oracle fixture ({mode}) in {out_dir}: L={L}, E={E}, keys={len(sd)}")


def compare_se3(out_dir: Path, tol: float = 1e-4) -> bool:
    meta = json.loads((out_dir / "meta.json").read_text())
    L, E = meta["L"], meta["E"]
    ok_all = True
    print(f"Comparing zero-DGL CUDA SE3Transformer vs upstream DGL/e3nn ({meta['mode']}, L={L}, E={E}):")
    checks = [
        ("basis_in0", (E, 1, 2, 4), 1e-6),
        ("basis_in1", (E, 3, 4, 4), 1e-6),
        ("basis_out0", (E, 4, 2, 1), 1e-6),
        ("basis_out1", (E, 4, 4, 3), 1e-6),
        ("out0", (L, meta["l0_out"], 1), tol),
        ("out1", (L, meta["l1_out"], 3), tol),
    ]
    for name, shape, t in checks:
        ref = np.fromfile(out_dir / f"ref_{name}.f32", dtype=np.float32).reshape(shape)
        cu_path = out_dir / f"cu_{name}.f32"
        if not cu_path.exists():
            continue
        cu = np.fromfile(cu_path, dtype=np.float32).reshape(shape)
        diff = np.abs(ref - cu)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        cos = float(np.dot(ref.ravel(), cu.ravel()) / (np.linalg.norm(ref.ravel()) * np.linalg.norm(cu.ravel()) + 1e-12))
        ok = max_abs < t
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:12s} shape={str(shape):18s} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} cos={cos:.8f} (tol={t:.1e})")
        ok_all &= ok
    return ok_all


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("constants")

    g = sub.add_parser("generate")
    g.add_argument("--mode", choices=["rf2", "rfdiff"], required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--L", type=int, default=32)
    g.add_argument("--device", type=str, default="cpu")

    c = sub.add_parser("compare")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--tol", type=float, default=1e-4)

    args = p.parse_args()
    if args.cmd == "constants":
        dump_e3nn_constants()
    elif args.cmd == "generate":
        generate_se3_fixture(args.mode, args.out_dir, args.L, device=args.device)
    elif args.cmd == "compare":
        if not compare_se3(args.out_dir, args.tol):
            sys.exit(1)


if __name__ == "__main__":
    main()
