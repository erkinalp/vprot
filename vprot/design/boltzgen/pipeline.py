"""Resident 3-stage BoltzGen-1 -> BoltzIF -> Boltz-2 end-to-end design pipeline.

Orchestrates:
  1. Optional YAML featurization with BoltzMasker (or consumes a pre-featurized fixture directory
     with zero PyTorch).
  2. Single resident GPU `cudesign-boltzgen run-all` invocation executing:
       - BoltzGen-1 Pairformer trunk + DiffusionConditioning (once),
       - Batched CUDA-Graphed EDM reverse diffusion (`--batch-size B`),
       - Resident BoltzIF batched inverse folding (atom14 -> backbone_only compaction, zero reload).
  3. Optional resident `Boltz2RefoldServer` (`cf-af3 --model=boltz2 --serve`) refolding & ranking
     across all designed candidates, writing `<out-dir>/ranked_designs.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from vprot.design.boltzgen.refold_bridge import Boltz2RefoldServer, build_af3_job_spec
from vprot.design.boltzgen.runner import find_native_binary


def _asym_index_to_chain_id(idx: int) -> str:
    """Convert 0-based chain index to valid AF3/mmCIF chain ID (A..Z, AA..ZZ)."""
    if idx < 0:
        raise ValueError(f"Chain index must be >= 0, got {idx}")
    chars: list[str] = []
    n = idx
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _featurize_yaml_to_fixture(yaml_path: Path, mols_dir: Path, out_dir: Path) -> tuple[int, int, int]:
    """Featurize a BoltzGen YAML design spec (with BoltzMasker) into a binary fixture directory."""
    import numpy as np
    import torch
    from boltzgen.data.feature.featurizer import Featurizer
    from boltzgen.data.tokenize.tokenizer import Tokenizer
    from boltzgen.model.modules.masker import BoltzMasker
    from boltzgen.task.predict.data_from_yaml import DataConfig, FromYamlDataModule

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = DataConfig(
        moldir=str(mols_dir),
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
    feats = next(iter(dm.predict_dataloader()))
    # Match upstream BoltzGen design masking (zeroes design ref_pos/profile/token_bonds & masks designed residues)
    feats = BoltzMasker(mask=True, mask_backbone=False)(feats)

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
        # Protein bb4 = [N, CA, C, O] -> index 1; DNA/RNA bb4 = [C1', C3', C4', P] -> index 0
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
    mol_type_np.tofile(out_dir / "mol_type.i32")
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
    (out_dir / "meta.json").write_text(json.dumps({"M": M, "N": N, "S_msa": S_msa}, indent=2) + "\n")
    return M, N, S_msa


def build_refold_chains_from_record(
    chains_map: dict[str, str],
    chain_kinds: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Convert numeric asym_id -> sequence map from designs.json into AF3/Boltz-2 chain specs."""
    ordered = sorted(chains_map.items(), key=lambda kv: int(kv[0]))
    out: list[dict[str, Any]] = []
    for idx, (asym, seq) in enumerate(ordered):
        if not seq:
            continue
        kind = (chain_kinds or {}).get(asym, "protein")
        if kind not in ("protein", "dna", "rna"):
            continue
        out.append({"kind": kind, "id": _asym_index_to_chain_id(idx), "sequence": seq})
    return out


def run_boltzgen_pipeline(
    *,
    weights: Path,
    if_weights: Path,
    out_dir: Path,
    fixture_dir: Path | None = None,
    yaml_path: Path | None = None,
    mols_dir: Path | None = None,
    M: int | None = None,
    N: int | None = None,
    S_msa: int | None = None,
    recycles: int = 3,
    steps: int = 500,
    num_designs: int = 4,
    batch_size: int = 4,
    seqs_per_design: int = 4,
    temp: float = 0.1,
    greedy: bool = False,
    seed: int = 42,
    fast_mode: bool = True,
    refold: bool = False,
    boltz2_weights: Path | None = None,
    refold_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Run resident BoltzGen-1 -> BoltzIF -> optional Boltz-2 refolding and return ranked manifest."""
    if yaml_path is not None and fixture_dir is not None:
        raise ValueError("Provide either --yaml or --fixture, not both.")
    if yaml_path is None and fixture_dir is None:
        raise ValueError("Provide either --fixture or --yaml.")
    if recycles < 0:
        raise ValueError(f"recycles must be >= 0, got {recycles}")
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    if num_designs <= 0:
        raise ValueError(f"num_designs must be > 0, got {num_designs}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if seqs_per_design <= 0:
        raise ValueError(f"seqs_per_design must be > 0, got {seqs_per_design}")
    if temp <= 0.0:
        raise ValueError(f"temp must be > 0, got {temp}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if yaml_path is not None:
        if mols_dir is None:
            raise ValueError("--mols-dir is required when featurizing from --yaml")
        fixture_dir = out_dir / "fixture"
        M, N, S_msa = _featurize_yaml_to_fixture(Path(yaml_path), Path(mols_dir), fixture_dir)
    else:
        assert fixture_dir is not None
        fixture_dir = Path(fixture_dir)
        meta_path = fixture_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if M is None and "M" in meta:
                M = int(meta["M"])
            if N is None and "N" in meta:
                N = int(meta["N"])
            if S_msa is None and "S_msa" in meta:
                S_msa = int(meta["S_msa"])
        if M is None or N is None:
            raise ValueError("Provide --M and --N (or a fixture directory containing meta.json)")
        if S_msa is None:
            S_msa = 1

    if M <= 0 or M % 32 != 0:
        raise ValueError(f"M must be a positive multiple of 32, got {M}")
    if N <= 0:
        raise ValueError(f"N must be > 0, got {N}")
    if S_msa <= 0:
        raise ValueError(f"S_msa must be > 0, got {S_msa}")

    bg_bin = find_native_binary("cudesign-boltzgen")
    if bg_bin is None:
        raise FileNotFoundError("Native binary 'cudesign-boltzgen' not found. Build with `cmake --build build`.")

    cmd = [
        str(bg_bin),
        "run-all",
        "--weights", str(weights),
        "--if-weights", str(if_weights),
        "--fixture", str(fixture_dir),
        "--out-dir", str(out_dir),
        "--M", str(M),
        "--N", str(N),
        "--S", str(S_msa),
        "--recycles", str(recycles),
        "--steps", str(steps),
        "--num-designs", str(num_designs),
        "--batch-size", str(batch_size),
        "--seqs-per-design", str(seqs_per_design),
        "--temp", str(temp),
        "--seed", str(seed),
        "--fast" if fast_mode else "--exact",
    ]
    if greedy:
        cmd.append("--greedy")

    from vprot.runtime import native_library_env

    subprocess.run(cmd, check=True, env=native_library_env())
    manifest = json.loads((out_dir / "designs.json").read_text())

    candidates: list[dict[str, Any]] = []
    for design in manifest.get("designs", []):
        d_idx = int(design["design_idx"])
        for seq_entry in design.get("sequences", []):
            s_idx = int(seq_entry["seq_idx"])
            candidates.append({
                "design_id": f"d{d_idx:04d}_s{s_idx:02d}",
                "design_idx": d_idx,
                "seq_idx": s_idx,
                "coords_file": design["coords_file"],
                "chains": seq_entry["chains"],
                "chain_kinds": seq_entry.get("chain_kinds", {}),
                "refold": None,
            })

    if refold:
        if boltz2_weights is None:
            raise ValueError("--boltz2-weights is required when --refold is enabled")
        refold_dir = out_dir / "refold"
        serve_dir = refold_dir / "serve"
        work_dir = refold_dir / "work"
        refold_dir.mkdir(parents=True, exist_ok=True)
        t_rf0 = time.perf_counter()
        with Boltz2RefoldServer(
            serve_dir,
            weights_dir=boltz2_weights,
            exact_fp32=not fast_mode,
        ) as srv:
            for cand in candidates:
                chains_spec = build_refold_chains_from_record(cand["chains"], cand.get("chain_kinds"))
                if not chains_spec:
                    cand["refold"] = {
                        "ok": False,
                        "exit_code": -1,
                        "output_path": "",
                        "iptm": None,
                        "ptm": None,
                        "ranking_score": None,
                        "error": "No polymer chains available for refolding",
                    }
                    continue
                spec = build_af3_job_spec(cand["design_id"], chains_spec, seeds=refold_seeds or [1])
                res = srv.refold_job_spec(
                    spec,
                    refold_dir / f"{cand['design_id']}.cif",
                    work_dir=work_dir,
                )
                cand["refold"] = {
                    "ok": res.ok,
                    "exit_code": res.exit_code,
                    "output_path": str(res.output_path),
                    "iptm": res.iptm,
                    "ptm": res.ptm,
                    "ranking_score": res.ranking_score,
                }
        manifest["timing_ms"]["boltz2_refold"] = (time.perf_counter() - t_rf0) * 1000.0
        candidates.sort(
            key=lambda c: (
                c["refold"]["ranking_score"] if (c["refold"] and c["refold"]["ranking_score"] is not None) else -1.0,
                c["refold"]["iptm"] if (c["refold"] and c["refold"]["iptm"] is not None) else -1.0,
                c["refold"]["ptm"] if (c["refold"] and c["refold"]["ptm"] is not None) else -1.0,
            ),
            reverse=True,
        )

    manifest["candidates"] = candidates
    (out_dir / "ranked_designs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cudesign boltzgen run-all",
        description="Resident end-to-end BoltzGen-1 (batched EDM) -> BoltzIF -> optional Boltz-2 refolding pipeline.",
    )
    ap.add_argument("--weights", type=Path, required=True, help="Path to boltzgen1_diverse.cudw")
    ap.add_argument("--if-weights", type=Path, required=True, help="Path to boltzgen1_ifold.cudw")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--fixture", type=Path, default=None, help="Pre-featurized fixture directory")
    src_grp.add_argument("--yaml", type=Path, default=None, help="BoltzGen design YAML (requires boltzgen Python env)")
    ap.add_argument("--mols-dir", type=Path, default=None, help="BoltzGen mols directory (when using --yaml)")
    ap.add_argument("--M", type=int, default=None, help="Padded atom count (multiple of 32)")
    ap.add_argument("--N", type=int, default=None, help="Token count")
    ap.add_argument("--S", type=int, default=None, help="MSA row count (default: meta.json or 1)")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--num-designs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seqs-per-design", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="Tensor Core fast path (default)")
    mode_grp.add_argument("--exact", action="store_true", help="Strict lossless IEEE FP32")
    ap.add_argument("--refold", action="store_true", help="Refold all designed sequences via resident cf-af3 --model=boltz2")
    ap.add_argument("--boltz2-weights", type=Path, default=None, help="Boltz-2 weights directory for cf-af3")
    ap.add_argument("--refold-seeds", type=int, nargs="+", default=None, help="Model seeds for Boltz-2 refolding")

    args = ap.parse_args(argv)
    run_boltzgen_pipeline(
        weights=args.weights,
        if_weights=args.if_weights,
        out_dir=args.out_dir,
        fixture_dir=args.fixture,
        yaml_path=args.yaml,
        mols_dir=args.mols_dir,
        M=args.M,
        N=args.N,
        S_msa=args.S,
        recycles=args.recycles,
        steps=args.steps,
        num_designs=args.num_designs,
        batch_size=args.batch_size,
        seqs_per_design=args.seqs_per_design,
        temp=args.temp,
        greedy=args.greedy,
        seed=args.seed,
        fast_mode=not args.exact,
        refold=args.refold,
        boltz2_weights=args.boltz2_weights,
        refold_seeds=args.refold_seeds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
