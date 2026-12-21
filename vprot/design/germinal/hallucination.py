"""Native CUDA AF2-Multimer Hallucination Engine for Germinal & Germinal-multi.

Executes single-target (`K=1`, Germinal) and multi-target (`K>=2`, Germinal-multi)
antibody CDR hallucination directly on `bc2_cuda._core` (resident AF2-Multimer checkpoints,
zero-copy XLA FFI forward & frozen-weight backward, BF16 Tensor Core default / strict FP32
opt-in, low-VRAM sequential multi-state gradient accumulation).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from vprot.design.germinal.ablm import AF2_ALPHABET, AbLMGuidance, make_ablm_guidance
from vprot.design.germinal.losses import (
    ablm_scale_schedule,
    build_beta_sheet_masks,
    compute_germinal_losses,
    merge_target_gradients,
    mgda,
    normalize_ablm_grad,
    pae_from_logits,
    pcgrad,
    plddt_from_logits,
)
from vprot.design.relax.biophysics import AtomTable, compute_ipsae, compute_pdockq2, parse_structure_atoms

# Standard AlphaFold2 atom37 ordering
ATOM37_NAMES: tuple[str, ...] = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG",
    "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1",
    "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2",
    "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
)
ATOM37_INDEX: dict[str, int] = {name: i for i, name in enumerate(ATOM37_NAMES)}
BB_ATOM_INDICES: tuple[int, ...] = (
    ATOM37_INDEX["N"],
    ATOM37_INDEX["CA"],
    ATOM37_INDEX["C"],
    ATOM37_INDEX["CB"],
    ATOM37_INDEX["O"],
)

ONE_TO_THREE: dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
AF2_AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AF2_ALPHABET)}


def compute_cdr_positions(
    fw_lengths: Sequence[int],
    cdr_lengths: Sequence[int],
) -> tuple[list[int], list[list[int]]]:
    """Derive 0-based CDR residue indices from alternating `(fw_lengths, cdr_lengths)`."""
    if len(fw_lengths) != len(cdr_lengths) + 1:
        raise ValueError(
            f"Expected len(fw_lengths) == len(cdr_lengths) + 1, got {len(fw_lengths)} and {len(cdr_lengths)}"
        )
    all_cdrs: list[int] = []
    per_cdr: list[list[int]] = []
    cursor = 0
    for i, clen in enumerate(cdr_lengths):
        cursor += int(fw_lengths[i])
        seg = list(range(cursor, cursor + int(clen)))
        per_cdr.append(seg)
        all_cdrs.extend(seg)
        cursor += int(clen)
    return all_cdrs, per_cdr


def _extract_chain_atom37(
    atoms: AtomTable,
    chains: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract `(pos37 [N, 37, 3], mask37 [N, 37], aatype [N], resseq [N], chain_id [N], seq)`."""
    keep = set(chains)
    chain_order = {c: idx + 1 for idx, c in enumerate(chains)}
    sel_uids = [uid for uid in range(atoms.num_residues) if str(atoms.res_chain[uid]) in keep]
    if not sel_uids:
        raise ValueError(f"Chains {chains} not found in structure (available: {sorted(set(atoms.res_chain))})")
    uid_to_local = {uid: i for i, uid in enumerate(sel_uids)}
    n_res = len(sel_uids)

    pos37 = np.zeros((n_res, 37, 3), dtype=np.float32)
    mask37 = np.zeros((n_res, 37), dtype=np.float32)
    aatype = np.zeros((n_res,), dtype=np.int32)
    resseq = np.zeros((n_res,), dtype=np.int32)
    chain_id = np.zeros((n_res,), dtype=np.int32)
    seq_chars: list[str] = []

    for i, uid in enumerate(sel_uids):
        aa1 = str(atoms.res_aa[uid])
        aatype[i] = AF2_AA_TO_IDX.get(aa1, 20)
        resseq[i] = int(atoms.res_resseq[uid])
        chain_id[i] = chain_order[str(atoms.res_chain[uid])]
        seq_chars.append(aa1 if aa1 in AF2_AA_TO_IDX else "A")

    for aidx in range(atoms.num_atoms):
        uid = int(atoms.res_uid[aidx])
        loc = uid_to_local.get(uid)
        if loc is None:
            continue
        aname = str(atoms.atom_name[aidx])
        slot = ATOM37_INDEX.get(aname)
        if slot is not None:
            pos37[loc, slot] = atoms.xyz[aidx].astype(np.float32)
            mask37[loc, slot] = 1.0

    return pos37, mask37, aatype, resseq, chain_id, "".join(seq_chars)


def _parse_hotspot_indices(
    hotspots: str | Sequence[int | str] | None,
    target_resseq: np.ndarray,
    target_chain_id: np.ndarray,
    target_chains: Sequence[str],
) -> list[int]:
    if not hotspots:
        return []
    chain_to_id = {c: idx + 1 for idx, c in enumerate(target_chains)}
    default_cid = 1
    tokens = (
        [t.strip() for t in hotspots.replace(";", ",").split(",") if t.strip()]
        if isinstance(hotspots, str)
        else [str(t).strip() for t in hotspots if str(t).strip()]
    )
    want: set[tuple[int, int]] = set()
    for tok in tokens:
        if tok[0].isalpha():
            cid = chain_to_id.get(tok[0], default_cid)
            num = tok[1:]
        else:
            cid = default_cid
            num = tok
        if "-" in num:
            lo, hi = num.split("-", 1)
            for r in range(int(lo), int(hi) + 1):
                want.add((cid, r))
        else:
            want.add((cid, int(num)))
    out = [
        i
        for i in range(len(target_resseq))
        if (int(target_chain_id[i]), int(target_resseq[i])) in want
    ]
    return out


def _align_to_target(
    pred_pos37: np.ndarray,
    target_pos37: np.ndarray,
    target_mask37: np.ndarray,
) -> np.ndarray:
    """Rigidly superpose predicted complex onto the input target Cα coordinates."""
    t_len = target_pos37.shape[0]
    ca_mask = target_mask37[:, 1] > 0.5
    if int(np.sum(ca_mask)) < 3:
        return pred_pos37
    p = pred_pos37[:t_len, 1, :][ca_mask].astype(np.float64)
    q = target_pos37[:, 1, :][ca_mask].astype(np.float64)
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    u, _s, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = (pred_pos37.astype(np.float64) - p.mean(axis=0)) @ rot.T + q.mean(axis=0)
    return aligned.astype(np.float32)


def write_complex_pdb(
    out_path: Path,
    atom37: np.ndarray,
    atom37_mask: np.ndarray,
    aatype: np.ndarray,
    plddt: np.ndarray,
    target_len: int,
    *,
    target_chain: str = "A",
    binder_chain: str = "B",
    target_resseq: np.ndarray | None = None,
) -> Path:
    """Write a clean 2-chain (target A, binder B) PDB from AF2 atom37 coordinates."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    serial = 1
    total_len = int(aatype.shape[0])
    for i in range(total_len):
        is_binder = i >= target_len
        ch = binder_chain if is_binder else target_chain
        rnum = (i - target_len + 1) if is_binder else (int(target_resseq[i]) if target_resseq is not None else i + 1)
        aa1 = AF2_ALPHABET[int(aatype[i])] if 0 <= int(aatype[i]) < 20 else "A"
        res3 = ONE_TO_THREE.get(aa1, "ALA")
        bf = float(plddt[i]) * 100.0 if float(plddt[i]) <= 1.05 else float(plddt[i])
        for slot in range(37):
            if atom37_mask[i, slot] < 0.5:
                continue
            aname = ATOM37_NAMES[slot]
            elem = aname[0]
            x, y, z = atom37[i, slot]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            lines.append(
                f"ATOM  {serial:5d} {aname_fmt} {res3:>3s} {ch:1s}{rnum:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{bf:6.2f}          {elem:>2s}\n"
            )
            serial += 1
        if i + 1 == target_len or i + 1 == total_len:
            lines.append(f"TER   {serial:5d}      {res3:>3s} {ch:1s}{rnum:4d}\n")
            serial += 1
    lines.append("END\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


@dataclass
class TargetStateTemplate:
    """Precomputed static template & loss masks for one antigen-antibody state (padded to multiple of 8)."""

    name: str
    target_len: int
    binder_len: int
    L_pad: int
    target_aatype: np.ndarray       # [tL] int32
    target_resseq: np.ndarray       # [tL] int32
    target_pos37: np.ndarray        # [tL, 37, 3] float32
    target_mask37: np.ndarray       # [tL, 37] float32
    # Padded [L_pad, ...] JAX arrays passed directly to `make_differentiable_af2_trunk`
    residue_index: jax.Array
    offset: jax.Array
    asym_id: jax.Array
    entity_id: jax.Array
    sym_id: jax.Array
    seq_mask: jax.Array
    msa_mask: jax.Array
    t_aatype: jax.Array
    t_pos: jax.Array
    t_mask: jax.Array
    t1d_feat: jax.Array
    t1d_mask: jax.Array
    target_mask: jax.Array
    binder_mask: jax.Array
    cdr_mask: jax.Array
    fw_mask: jax.Array
    hotspot_mask: jax.Array
    true_cb_xyz: jax.Array
    true_cb_mask: jax.Array
    fw_pair_mask: jax.Array
    beta_sheet_masks: jax.Array
    beta_sheet_group_ids: jax.Array


@dataclass
class HallucinationResult:
    """Output of a single Germinal or Germinal-multi hallucination trajectory."""

    design_name: str
    sequence: str
    passed_gate: bool
    terminate_reason: str
    plddt: float
    iptm: float
    ptm: float
    ipae: float
    pae: float
    loss: float
    lm_ll: float
    per_target_metrics: list[dict[str, float]] = field(default_factory=list)
    pdb_paths: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    ablm_backend: str = "germline"


class GerminalDesignEngine:
    """Resident native CUDA AF2-Multimer hallucination engine for Germinal & Germinal-multi."""

    def __init__(
        self,
        af2_weights_dir: Path | str,
        *,
        design_models: Sequence[int] = (0, 1, 2, 3, 4),
        num_recycles: int = 3,
        use_bf16: bool = True,
        dropout: bool = False,
        mask_template_interchain: bool = True,
    ) -> None:
        from vprot.design.bindcraft2.predictor import _load_many_into_pool
        from vprot.design.bindcraft2.runtime import configure_cuda_runtime

        configure_cuda_runtime()
        self.af2_weights_dir = str(af2_weights_dir)
        self.model_names = tuple(f"model_{int(i) + 1}_multimer_v3" for i in design_models)
        self.num_recycles = int(num_recycles)
        self.use_bf16 = bool(use_bf16)
        self.dropout = bool(dropout)
        self.mask_template_interchain = bool(mask_template_interchain)

        loaded = _load_many_into_pool(self.af2_weights_dir, self.model_names)
        self.model_ids = {m: mid for m, (mid, _ckpt) in loaded.items()}
        self._step_fn_cache: dict[tuple, Any] = {}
        self._fwd_fn_cache: dict[tuple, Any] = {}

    def build_target_state(
        self,
        *,
        name: str,
        target_pdb: Path | str,
        target_chain: str,
        framework_pdb: Path | str,
        framework_chain: str | None,
        cdr_positions: Sequence[int],
        cdr_lengths: Sequence[int],
        hotspots: str | Sequence[int | str] | None = None,
        rm_target_seq: bool = True,
        rm_target_sc: bool = False,
        rm_binder: bool = False,
        rm_binder_seq: bool = True,
        rm_binder_sc: bool = True,
        beta_loss_type: str = "strand",
    ) -> tuple[TargetStateTemplate, str]:
        """Build padded native CUDA AF2-Multimer template features for one target + antibody framework."""
        from vprot.design.bindcraft2.predictor import _template_1d_features

        tgt_chains = [c.strip() for c in target_chain.split(",") if c.strip()]
        t_atoms = parse_structure_atoms(target_pdb)
        t_pos37, t_mask37, t_aa, t_resseq, t_cid, _t_seq = _extract_chain_atom37(t_atoms, tgt_chains)
        tL = int(t_aa.shape[0])

        f_atoms = parse_structure_atoms(framework_pdb)
        avail_fw = list(f_atoms.chain_sequences().keys())
        fw_chains = [c.strip() for c in framework_chain.split(",")] if framework_chain else [avail_fw[0]]
        b_pos37, b_mask37, b_aa, _b_resseq, _b_cid, b_seq = _extract_chain_atom37(f_atoms, fw_chains)
        bL = int(b_aa.shape[0])

        total_real = tL + bL
        L_pad = ((total_real + 7) // 8) * 8

        # Build residue_index, asym_id, entity_id, sym_id, seq_mask
        res_idx = np.zeros((L_pad,), dtype=np.int32)
        asym = np.zeros((L_pad,), dtype=np.int32)
        entity = np.zeros((L_pad,), dtype=np.int32)
        sym = np.ones((L_pad,), dtype=np.int32)
        seq_mask = np.zeros((L_pad,), dtype=np.float32)

        # Target chains: 0-based residue index per chain
        chain_local_cnt: dict[int, int] = {}
        for i in range(tL):
            cid = int(t_cid[i])
            res_idx[i] = chain_local_cnt.get(cid, 0)
            chain_local_cnt[cid] = res_idx[i] + 1
            asym[i] = cid
            entity[i] = cid
            seq_mask[i] = 1.0

        binder_cid = int(t_cid.max()) + 1
        for j in range(bL):
            res_idx[tL + j] = j
            asym[tL + j] = binder_cid
            entity[tL + j] = binder_cid
            seq_mask[tL + j] = 1.0

        # Padding residues get their own dummy chain id so they never leak into target/binder interfaces
        if L_pad > total_real:
            pad_cid = binder_cid + 1
            asym[total_real:] = pad_cid
            entity[total_real:] = pad_cid

        offset = (res_idx[:, None] - res_idx[None, :]).astype(np.int32)

        # Template arrays [1, L_pad, ...]
        cdr_set = set(int(p) for p in cdr_positions)
        tmpl_pos = np.zeros((1, L_pad, 37, 3), dtype=np.float32)
        tmpl_mask = np.zeros((1, L_pad, 37), dtype=np.float32)
        tmpl_aa = np.full((1, L_pad), 21, dtype=np.int32)  # 21 = gap/masked template residue

        # Target template
        t_m = t_mask37.copy()
        if rm_target_sc:
            bb_keep = np.zeros(37, dtype=np.float32)
            bb_keep[list(BB_ATOM_INDICES)] = 1.0
            t_m = t_m * bb_keep[None, :]
        tmpl_pos[0, :tL] = t_pos37 * t_m[..., None]
        tmpl_mask[0, :tL] = t_m
        if not rm_target_seq:
            tmpl_aa[0, :tL] = t_aa

        # Binder framework template (CDRs unmasked from template so AF2 hallucinates them freely!)
        if not rm_binder:
            b_m = b_mask37.copy()
            if rm_binder_sc:
                bb_keep = np.zeros(37, dtype=np.float32)
                bb_keep[list(BB_ATOM_INDICES)] = 1.0
                b_m = b_m * bb_keep[None, :]
            for j in range(bL):
                if j in cdr_set:
                    b_m[j] = 0.0
            tmpl_pos[0, tL:total_real] = b_pos37 * b_m[..., None]
            tmpl_mask[0, tL:total_real] = b_m
            if not rm_binder_seq:
                for j in range(bL):
                    if j not in cdr_set:
                        tmpl_aa[0, tL + j] = b_aa[j]

        t_aa_j = jnp.asarray(tmpl_aa, dtype=jnp.int32)
        t_pos_j = jnp.asarray(tmpl_pos, dtype=jnp.float32)
        t_mask_j = jnp.asarray(tmpl_mask, dtype=jnp.float32)
        t1d_feat, t1d_mask = _template_1d_features(t_aa_j, t_pos_j, t_mask_j, is_multimer=True)

        # Masks for Germinal losses
        target_mask = np.zeros((L_pad,), dtype=np.float32)
        target_mask[:tL] = 1.0
        binder_mask = np.zeros((L_pad,), dtype=np.float32)
        binder_mask[tL:total_real] = 1.0
        cdr_mask = np.zeros((L_pad,), dtype=np.float32)
        for p in cdr_set:
            if 0 <= p < bL:
                cdr_mask[tL + p] = 1.0
        fw_mask = binder_mask * (1.0 - cdr_mask)

        hs_local = _parse_hotspot_indices(hotspots, t_resseq, t_cid, tgt_chains)
        hotspot_mask = np.zeros((L_pad,), dtype=np.float32)
        for hi in hs_local:
            hotspot_mask[hi] = 1.0

        # True CB (or CA for Gly) coordinates on framework for dgram_cce anchor
        cb_xyz = np.zeros((L_pad, 3), dtype=np.float32)
        cb_mask = np.zeros((L_pad,), dtype=np.float32)
        for j in range(bL):
            if b_mask37[j, ATOM37_INDEX["CB"]] > 0.5:
                cb_xyz[tL + j] = b_pos37[j, ATOM37_INDEX["CB"]]
                cb_mask[tL + j] = 1.0
            elif b_mask37[j, ATOM37_INDEX["CA"]] > 0.5:
                cb_xyz[tL + j] = b_pos37[j, ATOM37_INDEX["CA"]]
                cb_mask[tL + j] = 1.0
        fw_pair_mask = np.outer(fw_mask, fw_mask).astype(np.float32)

        if beta_loss_type == "sheet":
            bs_masks, bs_gids = build_beta_sheet_masks(L_pad, [tL + p for p in sorted(cdr_set)], cdr_lengths)
        else:
            bs_masks = np.zeros((0, L_pad, L_pad), dtype=np.float32)
            bs_gids = np.zeros((0,), dtype=np.int32)

        state = TargetStateTemplate(
            name=name,
            target_len=tL,
            binder_len=bL,
            L_pad=L_pad,
            target_aatype=t_aa,
            target_resseq=t_resseq,
            target_pos37=t_pos37,
            target_mask37=t_mask37,
            residue_index=jnp.asarray(res_idx, dtype=jnp.int32),
            offset=jnp.asarray(offset, dtype=jnp.int32),
            asym_id=jnp.asarray(asym, dtype=jnp.int32),
            entity_id=jnp.asarray(entity, dtype=jnp.int32),
            sym_id=jnp.asarray(sym, dtype=jnp.int32),
            seq_mask=jnp.asarray(seq_mask, dtype=jnp.float32),
            msa_mask=jnp.asarray(seq_mask[None, :], dtype=jnp.float32),
            t_aatype=t_aa_j,
            t_pos=t_pos_j,
            t_mask=t_mask_j,
            t1d_feat=t1d_feat,
            t1d_mask=t1d_mask,
            target_mask=jnp.asarray(target_mask, dtype=jnp.float32),
            binder_mask=jnp.asarray(binder_mask, dtype=jnp.float32),
            cdr_mask=jnp.asarray(cdr_mask, dtype=jnp.float32),
            fw_mask=jnp.asarray(fw_mask, dtype=jnp.float32),
            hotspot_mask=jnp.asarray(hotspot_mask, dtype=jnp.float32),
            true_cb_xyz=jnp.asarray(cb_xyz, dtype=jnp.float32),
            true_cb_mask=jnp.asarray(cb_mask, dtype=jnp.float32),
            fw_pair_mask=jnp.asarray(fw_pair_mask, dtype=jnp.float32),
            beta_sheet_masks=jnp.asarray(bs_masks, dtype=jnp.float32),
            beta_sheet_group_ids=jnp.asarray(bs_gids, dtype=jnp.int32),
        )
        return state, b_seq

    def _get_step_fn(
        self,
        model_name: str,
        L_pad: int,
        target_len: int,
        binder_len: int,
        weights: dict[str, float],
        loss_cfg: dict[str, Any],
    ):
        from vprot.design.bindcraft2.design_step import make_differentiable_af2_trunk

        w_key = tuple(sorted((k, float(v)) for k, v in weights.items()))
        cfg_key = tuple(sorted((k, v) for k, v in loss_cfg.items() if isinstance(v, (int, float, bool, str))))
        cache_key = (model_name, L_pad, target_len, binder_len, w_key, cfg_key, self.num_recycles, self.use_bf16, self.dropout)
        fn = self._step_fn_cache.get(cache_key)
        if fn is not None:
            return fn

        model_id = self.model_ids[model_name]
        trunk = make_differentiable_af2_trunk(
            model_id=model_id,
            L=L_pad,
            num_recycle=self.num_recycles,
            use_bf16=self.use_bf16,
            mask_template_interchain=self.mask_template_interchain,
            dropout=self.dropout,
        )

        def _seq_features(
            cdr_logits: jax.Array,
            fw_onehot: jax.Array,
            cdr_mask_b: jax.Array,
            target_onehot: jax.Array,
            omit_bias: jax.Array,
            soft: jax.Array,
            hard: jax.Array,
            temp: jax.Array,
        ):
            # Match ColabDesign shared/model.py:243-252:
            # NEVER pass -1e6 omit_bias into raw un-softmaxed AF2 target_feat/msa_feat!
            # Scale by alpha=2.0 before softmax, apply omit_bias strictly inside softmax.
            masked_logits = 2.0 * cdr_logits + omit_bias[None, :]
            probs = jax.nn.softmax(masked_logits / temp, axis=-1)
            hard_oh = jax.nn.one_hot(jnp.argmax(probs, axis=-1), 20, dtype=jnp.float32)
            ste = hard_oh + probs - jax.lax.stop_gradient(probs)
            soft_mix = (1.0 - hard) * probs + hard * ste
            binder_feat = (1.0 - soft) * cdr_logits + soft * soft_mix
            binder_feat = cdr_mask_b[:, None] * binder_feat + (1.0 - cdr_mask_b[:, None]) * fw_onehot
            # Match ColabDesign pssm_hard=True: use STE hard profile when hard=1 else probs
            prof_cdr = (1.0 - hard) * probs + hard * ste
            binder_prof = cdr_mask_b[:, None] * prof_cdr + (1.0 - cdr_mask_b[:, None]) * fw_onehot

            pad_len = L_pad - target_len - binder_len
            seq_feat = jnp.concatenate(
                [target_onehot, binder_feat, jnp.zeros((pad_len, 20), dtype=jnp.float32)], axis=0
            )
            seq_prof = jnp.concatenate(
                [target_onehot, binder_prof, jnp.zeros((pad_len, 20), dtype=jnp.float32)], axis=0
            )
            target_feat = jnp.pad(seq_feat, [[0, 0], [0, 1]])
            msa_feat = (
                jnp.zeros((1, L_pad, 49), dtype=jnp.float32)
                .at[:, :, 0:20]
                .set(seq_feat[None])
                .at[:, :, 25:45]
                .set(seq_prof[None])
            )
            aatype = jax.lax.stop_gradient(jnp.argmax(seq_prof, axis=-1).astype(jnp.int32))
            return target_feat, msa_feat, aatype, probs

        @jax.jit
        def _val_and_grad(
            cdr_logits,
            fw_onehot,
            cdr_mask_b,
            target_onehot,
            omit_bias,
            soft,
            hard,
            temp,
            drop_seed,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            target_mask,
            binder_mask,
            cdr_mask,
            fw_mask,
            hotspot_mask,
            true_cb_xyz,
            true_cb_mask,
            fw_pair_mask,
            beta_sheet_masks,
            beta_sheet_group_ids,
        ):
            def _loss_fn(logits_arg):
                tf, mf, aatype, probs = _seq_features(
                    logits_arg, fw_onehot, cdr_mask_b, target_onehot, omit_bias, soft, hard, temp
                )
                atom37, atom37_mask, plddt_l, pae_l, dgram_l, _exp = trunk(
                    tf, mf, aatype, residue_index, offset, asym_id, entity_id, sym_id,
                    seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
                )
                total_loss, metrics = compute_germinal_losses(
                    atom37, plddt_l, pae_l, dgram_l,
                    seq_mask=seq_mask, residue_index=residue_index, asym_id=asym_id,
                    target_mask=target_mask, binder_mask=binder_mask, cdr_mask=cdr_mask,
                    fw_mask=fw_mask, hotspot_mask=hotspot_mask, true_cb_xyz=true_cb_xyz,
                    true_cb_mask=true_cb_mask, fw_pair_mask=fw_pair_mask,
                    weights=weights, cfg=loss_cfg,
                    beta_sheet_masks=beta_sheet_masks if beta_sheet_masks.shape[0] > 0 else None,
                    beta_sheet_group_ids=beta_sheet_group_ids if beta_sheet_masks.shape[0] > 0 else None,
                )
                plddt_vec = plddt_from_logits(plddt_l)
                pae_mat = pae_from_logits(pae_l)
                aux = (metrics, atom37, atom37_mask, plddt_vec, pae_mat, aatype, probs)
                return total_loss, aux

            (loss_val, aux), grad_logits = jax.value_and_grad(_loss_fn, has_aux=True)(cdr_logits)
            # Zero out gradient on locked framework residues
            grad_logits = grad_logits * cdr_mask_b[:, None]
            return loss_val, grad_logits, aux

        @jax.jit
        def _forward_only(
            cdr_logits,
            fw_onehot,
            cdr_mask_b,
            target_onehot,
            omit_bias,
            soft,
            hard,
            temp,
            drop_seed,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            target_mask,
            binder_mask,
            cdr_mask,
            fw_mask,
            hotspot_mask,
            true_cb_xyz,
            true_cb_mask,
            fw_pair_mask,
            beta_sheet_masks,
            beta_sheet_group_ids,
        ):
            tf, mf, aatype, probs = _seq_features(
                cdr_logits, fw_onehot, cdr_mask_b, target_onehot, omit_bias, soft, hard, temp
            )
            atom37, atom37_mask, plddt_l, pae_l, dgram_l, _exp = trunk(
                tf, mf, aatype, residue_index, offset, asym_id, entity_id, sym_id,
                seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
            )
            total_loss, metrics = compute_germinal_losses(
                atom37, plddt_l, pae_l, dgram_l,
                seq_mask=seq_mask, residue_index=residue_index, asym_id=asym_id,
                target_mask=target_mask, binder_mask=binder_mask, cdr_mask=cdr_mask,
                fw_mask=fw_mask, hotspot_mask=hotspot_mask, true_cb_xyz=true_cb_xyz,
                true_cb_mask=true_cb_mask, fw_pair_mask=fw_pair_mask,
                weights=weights, cfg=loss_cfg,
                beta_sheet_masks=beta_sheet_masks if beta_sheet_masks.shape[0] > 0 else None,
                beta_sheet_group_ids=beta_sheet_group_ids if beta_sheet_masks.shape[0] > 0 else None,
            )
            plddt_vec = plddt_from_logits(plddt_l)
            pae_mat = pae_from_logits(pae_l)
            return total_loss, (metrics, atom37, atom37_mask, plddt_vec, pae_mat, aatype, probs)

        self._step_fn_cache[cache_key] = _val_and_grad
        self._fwd_fn_cache[cache_key] = _forward_only
        return _val_and_grad

    def _eval_states(
        self,
        states: Sequence[TargetStateTemplate],
        target_onehots: Sequence[jax.Array],
        cdr_logits: jax.Array,
        fw_onehot: jax.Array,
        cdr_mask_b: jax.Array,
        omit_bias: jax.Array,
        *,
        model_name: str,
        soft: float,
        hard: float,
        temp: float,
        rng_key: jax.Array,
        weights: dict[str, float],
        loss_cfg: dict[str, Any],
        backprop: bool = True,
        multi_grad_merge_method: str = "pcgrad",
    ) -> tuple[float, np.ndarray | None, dict[str, float], list[dict[str, Any]]]:
        """Run native CUDA AF2 forward (and optional backward) across 1 or K targets sequentially."""
        per_state_info: list[dict[str, Any]] = []
        per_state_grads: list[np.ndarray] = []

        for s_idx, (st, t_oh) in enumerate(zip(states, target_onehots)):
            rng_key, sub = jax.random.split(rng_key)
            dseed = jax.random.bits(sub, (2,), dtype=jnp.uint32).view(jnp.int32)
            step_fn = self._get_step_fn(model_name, st.L_pad, st.target_len, st.binder_len, weights, loss_cfg)
            w_key = tuple(sorted((k, float(v)) for k, v in weights.items()))
            cfg_key = tuple(sorted((k, v) for k, v in loss_cfg.items() if isinstance(v, (int, float, bool, str))))
            cache_key = (model_name, st.L_pad, st.target_len, st.binder_len, w_key, cfg_key, self.num_recycles, self.use_bf16, self.dropout)
            call_fn = step_fn if backprop else self._fwd_fn_cache[cache_key]

            args = (
                cdr_logits,
                fw_onehot,
                cdr_mask_b,
                t_oh,
                omit_bias,
                jnp.asarray(soft, dtype=jnp.float32),
                jnp.asarray(hard, dtype=jnp.float32),
                jnp.asarray(temp, dtype=jnp.float32),
                dseed,
                st.residue_index,
                st.offset,
                st.asym_id,
                st.entity_id,
                st.sym_id,
                st.seq_mask,
                st.msa_mask,
                st.t_aatype,
                st.t_pos,
                st.t_mask,
                st.t1d_feat,
                st.t1d_mask,
                st.target_mask,
                st.binder_mask,
                st.cdr_mask,
                st.fw_mask,
                st.hotspot_mask,
                st.true_cb_xyz,
                st.true_cb_mask,
                st.fw_pair_mask,
                st.beta_sheet_masks,
                st.beta_sheet_group_ids,
            )
            if backprop:
                loss_v, grad_v, aux = call_fn(*args)
                per_state_grads.append(np.asarray(grad_v, dtype=np.float32))
            else:
                loss_v, aux = call_fn(*args)

            metrics, atom37, atom37_mask, plddt_vec, pae_mat, aatype, probs = aux
            real_len = st.target_len + st.binder_len
            per_state_info.append(
                {
                    "name": st.name,
                    "loss": float(loss_v),
                    "plddt": float(metrics["binder_plddt"]),
                    "iptm": float(metrics["iptm_score"]),
                    "ptm": float(metrics["ptm"]),
                    "ipae": float(metrics["i_pae"]),
                    "pae": float(metrics["pae"]),
                    "atom37": np.asarray(atom37[:real_len], dtype=np.float32),
                    "atom37_mask": np.asarray(atom37_mask[:real_len], dtype=np.float32),
                    "plddt_vec": np.asarray(plddt_vec[:real_len], dtype=np.float32),
                    "pae_mat": np.asarray(pae_mat[:real_len, :real_len], dtype=np.float32),
                    "aatype": np.asarray(aatype[:real_len], dtype=np.int32),
                    "probs": np.asarray(probs, dtype=np.float32),
                }
            )

        agg = {
            "loss": float(np.mean([x["loss"] for x in per_state_info])),
            "plddt": float(np.mean([x["plddt"] for x in per_state_info])),
            "iptm": float(np.mean([x["iptm"] for x in per_state_info])),
            "ptm": float(np.mean([x["ptm"] for x in per_state_info])),
            "ipae": float(np.mean([x["ipae"] for x in per_state_info])),
            "pae": float(np.mean([x["pae"] for x in per_state_info])),
        }
        merged_grad = (
            merge_target_gradients(per_state_grads, method=multi_grad_merge_method)
            if backprop
            else None
        )
        return agg["loss"], merged_grad, agg, per_state_info

    def run_trajectory(
        self,
        *,
        design_name: str,
        states: Sequence[TargetStateTemplate],
        framework_seq: str,
        cdr_positions: Sequence[int],
        out_dir: Path,
        run_cfg: dict[str, Any],
        seed: int = 42,
        stages: tuple[str, ...] = ("logits", "soft", "greedy"),
    ) -> HallucinationResult:
        """Run one complete Germinal / Germinal-multi hallucination trajectory on native CUDA."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(int(seed))
        jax_key = jax.random.PRNGKey(int(seed))
        bL = len(framework_seq)
        cdr_pos_arr = np.asarray(sorted(set(int(p) for p in cdr_positions)), dtype=np.int32)
        cdr_mask_np = np.zeros((bL,), dtype=np.float32)
        cdr_mask_np[cdr_pos_arr] = 1.0
        cdr_mask_b = jnp.asarray(cdr_mask_np, dtype=jnp.float32)

        fw_idx = np.array([AF2_AA_TO_IDX.get(aa, 0) for aa in framework_seq], dtype=np.int32)
        fw_onehot = jax.nn.one_hot(jnp.asarray(fw_idx), 20, dtype=jnp.float32)
        target_onehots = [
            jax.nn.one_hot(jnp.asarray(st.target_aatype), 20, dtype=jnp.float32)
            for st in states
        ]

        omit_aas = str(run_cfg.get("omit_AAs") or "")
        if omit_aas.lower() in ("false", "none"):
            omit_aas = ""
        omit_bias_np = np.zeros((20,), dtype=np.float32)
        for ch in omit_aas.upper():
            idx = AF2_AA_TO_IDX.get(ch)
            if idx is not None:
                omit_bias_np[idx] = -1e6
        omit_bias = jnp.asarray(omit_bias_np, dtype=jnp.float32)

        # Initialize CDR logits with Gumbel noise matching Germinal `seq_init_mode=["gumbel", "soft"]`
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=(bL, 20)).astype(np.float32)
        gumbel = -np.log(-np.log(u))
        seq_logits = 0.01 * gumbel * cdr_mask_np[:, None] + 10.0 * np.asarray(fw_onehot) * (1.0 - cdr_mask_np[:, None])
        seq_logits = seq_logits.astype(np.float32)

        # Build AbLM guidance backend
        ablm: AbLMGuidance = make_ablm_guidance(
            str(run_cfg.get("ablm_model", "auto")),
            framework_seq=framework_seq,
            cdr_positions=cdr_pos_arr,
            is_scfv=(str(run_cfg.get("type", "nb")).lower() == "scfv"),
            vh_first=bool(run_cfg.get("vh_first", True)),
            vh_len=run_cfg.get("vh_len"),
            vl_len=run_cfg.get("vl_len"),
            species=str(run_cfg.get("iglm_species", "[HUMAN]")),
            temp=float(run_cfg.get("ablm_temp", run_cfg.get("iglm_temp", 0.6))),
            omit_aas=omit_aas,
            seed=seed,
        )

        # Assemble Germinal loss weights
        weights = {
            "plddt": float(run_cfg.get("weights_plddt", 1.0)),
            "i_plddt": float(run_cfg.get("weights_i_plddt", 1.0)),
            "pae": float(run_cfg.get("weights_pae_intra", 0.1)),
            "i_pae": float(run_cfg.get("weights_pae_inter", 0.5)),
            "con": float(run_cfg.get("weights_con_intra", 0.1)),
            "i_con": float(run_cfg.get("weights_con_inter", 0.2)),
            "dgram_cce": float(run_cfg.get("dgram_cce", 0.01)),
            "i_ptm": float(run_cfg.get("weights_iptm", 0.7)) if run_cfg.get("use_i_ptm_loss", True) else 0.0,
            "rg": float(run_cfg.get("weights_rg", 0.1)) if run_cfg.get("use_rg_loss", True) else 0.0,
            "helix": float(run_cfg.get("weights_helix", 0.1)) if run_cfg.get("use_helix_loss", True) else 0.0,
            "beta_strand": float(run_cfg.get("weights_beta", 0.1)) if run_cfg.get("use_beta_loss", True) else 0.0,
            "termini": float(run_cfg.get("weights_termini_loss", 0.1)) if run_cfg.get("use_termini_distance_loss", False) else 0.0,
        }
        loss_cfg = {
            "use_pos_distance": bool(run_cfg.get("use_pos_distance", True)),
            "intra_contact_distance": float(run_cfg.get("intra_contact_distance", 14.0)),
            "inter_contact_distance": float(run_cfg.get("inter_contact_distance", 20.0)),
            "intra_contact_number": int(run_cfg.get("intra_contact_number", 2)),
            "inter_contact_number": int(run_cfg.get("inter_contact_number", 10)),
            "framework_contact_loss": bool(run_cfg.get("framework_contact_loss", True)),
            "framework_contact_offset": float(run_cfg.get("framework_contact_offset", 1.0)),
        }

        grad_merge = str(run_cfg.get("grad_merge_method", run_cfg.get("iglm_grad_merge_method", "pcgrad"))).lower()
        multi_grad_merge = str(run_cfg.get("multi_grad_merge_method", "pcgrad")).lower()
        ablm_scale_cfg = run_cfg.get("ablm_scale", run_cfg.get("iglm_scale", [0.0, 0.2, 0.4, 1.0]))
        base_lr = float(run_cfg.get("learning_rate", 0.1))
        linear_anneal = bool(run_cfg.get("linear_lr_annealing", True))
        min_lr_scale = float(run_cfg.get("min_lr_scale", 0.25))
        norm_seq_grad = bool(run_cfg.get("normalize_gradient", True))

        save_filters = {
            "plddt": float(run_cfg.get("plddt_threshold", 0.75)),
            "i_ptm": float(run_cfg.get("i_ptm_threshold", 0.65)),
            "i_pae": float(run_cfg.get("i_pae_threshold", 0.30)),
        }
        seq_entropy_thr = run_cfg.get("seq_entropy_threshold", 0.10)
        if seq_entropy_thr == 0:
            seq_entropy_thr = None

        logits_steps = int(run_cfg.get("logits_steps", 60))
        softmax_steps = int(run_cfg.get("softmax_steps", 35))
        search_steps = int(run_cfg.get("search_steps", 10))
        greedy_tries = max(1, math.ceil(bL * float(run_cfg.get("search_mutation_rate", 0.05))))
        sample_models = bool(run_cfg.get("sample_models", True))

        best: dict[str, Any] = {"loss": float("inf"), "passed_filters": False}
        sqrt_cdr = math.sqrt(max(len(cdr_pos_arr), 1))

        def _pick_model(step_idx: int) -> str:
            if sample_models and len(self.model_names) > 1:
                return self.model_names[int(rng.integers(0, len(self.model_names)))]
            return self.model_names[step_idx % len(self.model_names)]

        def _seq_from_logits(lg: np.ndarray) -> str:
            masked = 2.0 * lg + omit_bias_np[None, :]
            chars = list(framework_seq)
            for p in cdr_pos_arr:
                chars[int(p)] = AF2_ALPHABET[int(np.argmax(masked[int(p)]))]
            return "".join(chars)

        def _update_best(
            loss_val: float,
            agg: dict[str, float],
            per_state: list[dict[str, Any]],
            lg: np.ndarray,
            ll: float,
            prefer_filters: bool = False,
        ) -> None:
            passes = (
                agg["plddt"] > save_filters["plddt"]
                and agg["iptm"] >= save_filters["i_ptm"]
                and agg["ipae"] < save_filters["i_pae"]
            )
            # Once a filter-passing iterate exists in Stage 2/3, never overwrite it with a failing iterate!
            if prefer_filters and best.get("passed_filters", False) and not passes:
                return
            improved = (
                (prefer_filters and passes and not best.get("passed_filters", False))
                or (loss_val < best["loss"])
            )
            if improved:
                best.clear()
                best.update(
                    {
                        "loss": loss_val,
                        "passed_filters": passes,
                        "agg": dict(agg),
                        "per_state": per_state,
                        "logits": lg.copy(),
                        "lm_ll": float(ll),
                        "mean_soft_pseudo": float(np.mean(np.max(per_state[0]["probs"][cdr_pos_arr], axis=-1))),
                    }
                )

        def _grad_step(
            step_i: int,
            total_i: int,
            soft: float,
            hard: float,
            temp: float,
            is_softmax_phase: bool,
        ) -> tuple[float, dict[str, float], float]:
            nonlocal seq_logits, jax_key
            jax_key, sub = jax.random.split(jax_key)
            mname = _pick_model(step_i)
            loss_v, af_grad, agg, per_state = self._eval_states(
                states, target_onehots, jnp.asarray(seq_logits), fw_onehot, cdr_mask_b, omit_bias,
                model_name=mname, soft=soft, hard=hard, temp=temp, rng_key=sub,
                weights=weights, loss_cfg=loss_cfg, backprop=True,
                multi_grad_merge_method=multi_grad_merge,
            )
            assert af_grad is not None
            # Pass omit-masked logits to AbLM so omitted AAs (e.g. C) have zero probability/argmax
            ablm_grad, ll = ablm.get_grad(2.0 * seq_logits + omit_bias_np[None, :])
            ablm_s = ablm_scale_schedule(ablm_scale_cfg, step_i, total_i, soft, is_softmax_phase=is_softmax_phase)
            if ablm_s > 0.0 and ablm.backend_name != "none":
                norm_ab = normalize_ablm_grad(ablm_grad, af_grad)
                scaled_ab = ablm_s * norm_ab
                if grad_merge == "pcgrad":
                    g_comb, _, _ = pcgrad(af_grad, scaled_ab)
                elif grad_merge == "mgda":
                    _, g_comb = mgda([af_grad, scaled_ab])
                else:
                    g_comb = af_grad + scaled_ab
            else:
                g_comb = af_grad

            g_comb = g_comb * cdr_mask_np[:, None]
            if norm_seq_grad:
                gnorm = float(np.linalg.norm(g_comb))
                if gnorm > 1e-12:
                    g_comb = g_comb * (sqrt_cdr / (gnorm + 1e-8))

            # Temperature-coupled LR scale (colabdesign/af/design.py:569) + optional linear annealing
            lr_temp_scale = (1.0 - soft) + soft * temp
            lr_anneal = (
                (1.0 - (1.0 - min_lr_scale) * (step_i / max(total_i - 1, 1)))
                if (linear_anneal and total_i > 1)
                else 1.0
            )
            seq_logits = seq_logits - (base_lr * lr_temp_scale * lr_anneal) * g_comb
            _update_best(loss_v, agg, per_state, seq_logits, ll, prefer_filters=is_softmax_phase)
            return loss_v, agg, ll

        # Phase 1: Logits Optimization (soft: 0 -> 1)
        for i in range(logits_steps):
            soft_i = (i + 1) / max(logits_steps, 1)
            _grad_step(i, logits_steps, soft=soft_i, hard=0.0, temp=1.0, is_softmax_phase=False)

        init_agg = best["agg"]
        run_later = ("soft" in stages) or ("greedy" in stages)
        fail_conf = False
        terminate_reason = ""

        if run_later:
            if init_agg["plddt"] > save_filters["plddt"] and init_agg["iptm"] >= save_filters["i_ptm"]:
                # Phase 2: Softmax Annealing (temp: 1.0 -> 1e-2)
                if "soft" in stages and softmax_steps > 0:
                    if run_cfg.get("clear_best", True) and (
                        seq_entropy_thr is not None and best.get("mean_soft_pseudo", 1.0) < seq_entropy_thr
                    ):
                        best["loss"] = float("inf")
                        best["passed_filters"] = False
                    for i in range(softmax_steps):
                        frac = (i + 1) / max(softmax_steps, 1)
                        temp_i = 1e-2 + (1.0 - 1e-2) * ((1.0 - frac) ** 2)
                        _grad_step(i, softmax_steps, soft=1.0, hard=0.0, temp=temp_i, is_softmax_phase=True)

                soft_agg = best["agg"]
                soft_ok = (
                    soft_agg["plddt"] > save_filters["plddt"]
                    and soft_agg["iptm"] >= save_filters["i_ptm"]
                    and soft_agg["ipae"] < save_filters["i_pae"]
                    and (seq_entropy_thr is None or best.get("mean_soft_pseudo", 1.0) >= seq_entropy_thr)
                )
                if soft_ok and "greedy" in stages and search_steps > 0:
                    # Phase 3: PSSM Semigreedy Discrete Refinement (forward-only native CUDA!)
                    cur_logits = best["logits"].copy()
                    cur_masked = 2.0 * cur_logits + omit_bias_np[None, :]
                    pssm = np.exp(cur_masked - np.max(cur_masked, axis=-1, keepdims=True))
                    pssm = pssm / np.sum(pssm, axis=-1, keepdims=True)
                    cur_seq_idx = np.argmax(cur_masked, axis=-1)
                    lm_weight = float(ablm_scale_cfg[-1]) if isinstance(ablm_scale_cfg, (list, tuple)) else float(ablm_scale_cfg)
                    cur_obj = float(best["loss"]) - lm_weight * float(best.get("lm_ll", 0.0))

                    # Weight mutation site sampling by (1 - plddt) on CDRs matching ColabDesign
                    cdr_plddt = np.mean(
                        [ps["plddt_vec"][st.target_len : st.target_len + bL][cdr_pos_arr] for st, ps in zip(states, best["per_state"])],
                        axis=0,
                    )
                    pos_w = np.clip(1.0 - cdr_plddt, 1e-3, 1.0)
                    pos_w = pos_w / np.sum(pos_w)

                    for s_step in range(search_steps):
                        cand_best_obj = float("inf")
                        cand_best_tuple = None
                        for t_try in range(greedy_tries):
                            cand_idx = cur_seq_idx.copy()
                            mut_pos = int(rng.choice(cdr_pos_arr, p=pos_w))
                            # Mask out incumbent AA so every try proposes a genuinely new mutation
                            aa_p = pssm[mut_pos].copy()
                            aa_p[int(cur_seq_idx[mut_pos])] = 0.0
                            p_sum = float(np.sum(aa_p))
                            if p_sum <= 1e-12:
                                continue
                            aa_p /= p_sum
                            mut_aa = int(rng.choice(20, p=aa_p))
                            cand_idx[mut_pos] = mut_aa
                            cand_lg = np.full((bL, 20), -10.0, dtype=np.float32)
                            cand_lg[np.arange(bL), cand_idx] = 10.0
                            jax_key, sub = jax.random.split(jax_key)
                            loss_c, _, agg_c, ps_c = self._eval_states(
                                states, target_onehots, jnp.asarray(cand_lg), fw_onehot, cdr_mask_b, omit_bias,
                                model_name=_pick_model(s_step * greedy_tries + t_try),
                                soft=1.0, hard=1.0, temp=1e-2, rng_key=sub,
                                weights=weights, loss_cfg=loss_cfg, backprop=False,
                            )
                            _, ll_c = ablm.get_grad(2.0 * cand_lg + omit_bias_np[None, :])
                            obj_c = loss_c - lm_weight * ll_c
                            if obj_c < cand_best_obj:
                                cand_best_obj = obj_c
                                cand_best_tuple = (loss_c, agg_c, ps_c, cand_lg, cand_idx, ll_c)
                        if cand_best_tuple is not None and cand_best_obj < cur_obj:
                            loss_c, agg_c, ps_c, cand_lg, cand_idx, ll_c = cand_best_tuple
                            cur_obj = cand_best_obj
                            cur_seq_idx = cand_idx
                            _update_best(loss_c, agg_c, ps_c, cand_lg, ll_c, prefer_filters=True)
                elif not soft_ok:
                    fail_conf = True
                    terminate_reason = "LowConfidence_Softmax"
            else:
                fail_conf = True
                terminate_reason = "LowConfidence_Logits"

        final_agg = best["agg"]
        final_seq = _seq_from_logits(best["logits"])
        passed = (
            not fail_conf
            and final_agg["plddt"] >= save_filters["plddt"]
            and final_agg["iptm"] >= save_filters["i_ptm"]
            and final_agg["ipae"] < save_filters["i_pae"]
        )
        if not passed and not terminate_reason:
            terminate_reason = "LowConfidence_Final"

        # Align & write hallucinated PDB(s)
        struct_dir = out_dir / "trajectories" / "structures"
        struct_dir.mkdir(parents=True, exist_ok=True)
        pdb_paths: list[str] = []
        per_target_summary: list[dict[str, float]] = []
        for idx_s, (st, ps) in enumerate(zip(states, best["per_state"])):
            aligned_xyz = _align_to_target(ps["atom37"], st.target_pos37, st.target_mask37)
            fname = f"{design_name}.pdb" if len(states) == 1 else f"{design_name}_target{idx_s}.pdb"
            p_out = write_complex_pdb(
                struct_dir / fname,
                aligned_xyz,
                ps["atom37_mask"],
                ps["aatype"],
                ps["plddt_vec"],
                st.target_len,
                target_chain="A",
                binder_chain="B",
                target_resseq=st.target_resseq,
            )
            pdb_paths.append(str(p_out))
            t_m = np.zeros(st.target_len + st.binder_len, dtype=bool)
            t_m[: st.target_len] = True
            b_m = ~t_m
            pdq2 = compute_pdockq2(ps["plddt_vec"], ps["pae_mat"], aligned_xyz[:, 1, :], t_m, b_m)
            ipsae = compute_ipsae(ps["pae_mat"], t_m, b_m)
            per_target_summary.append(
                {
                    "target_idx": idx_s,
                    "plddt": ps["plddt"],
                    "iptm": ps["iptm"],
                    "ptm": ps["ptm"],
                    "ipae": ps["ipae"],
                    "pae": ps["pae"],
                    "pdockq2": pdq2,
                    "ipsae": ipsae,
                    "loss": ps["loss"],
                }
            )

        return HallucinationResult(
            design_name=design_name,
            sequence=final_seq,
            passed_gate=passed,
            terminate_reason=terminate_reason,
            plddt=final_agg["plddt"],
            iptm=final_agg["iptm"],
            ptm=final_agg["ptm"],
            ipae=final_agg["ipae"],
            pae=final_agg["pae"],
            loss=final_agg["loss"],
            lm_ll=float(best.get("lm_ll", 0.0)),
            per_target_metrics=per_target_summary,
            pdb_paths=pdb_paths,
            elapsed_sec=time.perf_counter() - t0,
            ablm_backend=ablm.backend_name,
        )
