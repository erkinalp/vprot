"""Exact Germinal & Germinal-multi differentiable JAX losses and gradient-merging operators.

Implements verbatim parity with:
  - `third_party/germinal/colabdesign/colabdesign/af/loss.py` (`_loss_binder`, `framework_contact_loss`)
  - `third_party/germinal/germinal/design/design.py` (`add_rg_loss`, `add_i_ptm_loss`, `add_helix_loss`,
    `add_beta_strand_loss`, `add_beta_sheet_loss`, `add_termini_distance_loss`)
  - `third_party/germinal/colabdesign/colabdesign/af/design.py` (`pcgrad`, `mgda`, `normalize_ablm_grad`,
    `ablm_scale` annealing)
  - `third_party/germinal-multi/colabdesign/colabdesign/af/design.py` (`multi_grad_merge_method`)
"""

from __future__ import annotations

from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

# Standard AF2 distogram bin centers (64 bins spanning 2.3125..21.6875 Å)
DGRAM_BREAKS = jnp.linspace(2.3125, 21.6875, 63, dtype=jnp.float32)
DGRAM_BINS = jnp.append(DGRAM_BREAKS, DGRAM_BREAKS[-1] + (DGRAM_BREAKS[-1] - DGRAM_BREAKS[-2]))

# Standard AF2 PAE bin centers (64 bins spanning 0..31.5 Å)
PAE_BREAKS = jnp.linspace(0.0, 31.0, 63, dtype=jnp.float32)
PAE_STEP = PAE_BREAKS[1] - PAE_BREAKS[0]
PAE_CENTERS = jnp.concatenate([PAE_BREAKS - 0.5 * PAE_STEP, PAE_BREAKS[-1:] + 0.5 * PAE_STEP])
PAE_CENTERS = jnp.clip(PAE_CENTERS, 0.0, 31.5)

# Standard AF2 pLDDT bin centers (50 bins spanning 0.01..0.99)
PLDDT_CENTERS = (jnp.arange(50, dtype=jnp.float32) + 0.5) / 50.0


def plddt_from_logits(plddt_logits: jax.Array) -> jax.Array:
    """Per-residue expected pLDDT in [0, 1] from [L, 50] logits."""
    return jnp.sum(jax.nn.softmax(plddt_logits, axis=-1) * PLDDT_CENTERS[None, :], axis=-1)


def pae_from_logits(pae_logits: jax.Array) -> jax.Array:
    """Expected PAE matrix [L, L] in Å from [L, L, 64] logits."""
    return jnp.sum(jax.nn.softmax(pae_logits, axis=-1) * PAE_CENTERS[None, None, :], axis=-1)


def compute_ptm(
    pae_logits: jax.Array,
    seq_mask: jax.Array,
    asym_id: jax.Array,
    *,
    interface: bool = False,
) -> jax.Array:
    """Differentiable AF2 pTM / interface ipTM matching `colabdesign.af.loss.get_ptm`."""
    num_res = jnp.maximum(jnp.sum(seq_mask), 1.0)
    clipped = jnp.maximum(num_res, 19.0)
    d0 = 1.24 * (clipped - 15.0) ** (1.0 / 3.0) - 1.8
    d0 = jnp.maximum(d0, 1.0)

    probs = jax.nn.softmax(pae_logits, axis=-1)  # [L, L, 64]
    tm_terms = 1.0 / (1.0 + (PAE_CENTERS / d0) ** 2)  # [64]
    expected_tm = jnp.sum(probs * tm_terms[None, None, :], axis=-1)  # [L, L]

    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    if interface:
        pair_mask = pair_mask * (asym_id[:, None] != asym_id[None, :]).astype(jnp.float32)

    norm = jnp.sum(pair_mask, axis=-1) + 1e-8
    per_res_tm = jnp.sum(expected_tm * pair_mask, axis=-1) / norm
    return jnp.max(per_res_tm * seq_mask)


def _con_loss_matrix(
    dgram_logits: jax.Array,
    cutoff: float,
    *,
    cutoff_lower: float | None = None,
    binary: bool = False,
    invert_band: bool = False,
) -> jax.Array:
    """Per-pair distogram contact loss matching ColabDesign & Germinal `_get_con_loss`."""
    if invert_band:
        assert cutoff_lower is not None
        bins = jnp.logical_or(DGRAM_BINS > cutoff, DGRAM_BINS < cutoff_lower).astype(jnp.float32)
    else:
        bins = (DGRAM_BINS < cutoff).astype(jnp.float32)
        if cutoff_lower is not None:
            bins = bins * (DGRAM_BINS > cutoff_lower).astype(jnp.float32)

    px = jax.nn.softmax(dgram_logits, axis=-1)
    px_ = jax.nn.softmax(dgram_logits - 1e7 * (1.0 - bins), axis=-1)
    con_cat = -jnp.sum(px_ * jax.nn.log_softmax(dgram_logits, axis=-1), axis=-1)
    con_bin = -jnp.log(jnp.sum(bins * px, axis=-1) + 1e-8)
    return con_bin if binary else con_cat


def get_con_loss(
    dgram_logits: jax.Array,
    *,
    cutoff: float = 14.0,
    num: int = 2,
    seqsep: int = 9,
    binary: bool = False,
    mask_1d: jax.Array,
    mask_1b: jax.Array,
    residue_index: jax.Array,
) -> jax.Array:
    """Top-`num` closest contact loss per residue matching `colabdesign.af.loss.get_con_loss`."""
    x = _con_loss_matrix(dgram_logits, cutoff=cutoff, binary=binary)
    offset = jnp.abs(residue_index[:, None] - residue_index[None, :])
    mask_2d = mask_1d[:, None] * mask_1b[None, :]
    if seqsep > 0:
        # Only enforce seqsep when mask_1d and mask_1b overlap (intra-chain)
        same_set = (mask_1d[:, None] * mask_1b[:, None]) > 0.5
        sep_ok = (offset >= seqsep) | (~same_set)
        mask_2d = mask_2d * sep_ok.astype(jnp.float32)

    # For each row i in mask_1d, average the `num` smallest contact losses over valid columns j
    large = 1e6
    masked_x = jnp.where(mask_2d > 0.5, x, large)
    k = max(1, int(num))
    # Sort ascending along columns and take smallest k entries
    sorted_x = jnp.sort(masked_x, axis=-1)[:, :k]
    valid_cnt = jnp.minimum(jnp.sum(mask_2d > 0.5, axis=-1), k)
    valid_k = (jnp.arange(k)[None, :] < valid_cnt[:, None]).astype(jnp.float32)
    row_loss = jnp.sum(jnp.where(valid_k > 0.5, sorted_x, 0.0), axis=-1) / (jnp.sum(valid_k, axis=-1) + 1e-8)
    row_mask = (valid_cnt > 0).astype(jnp.float32) * mask_1d
    return jnp.sum(row_loss * row_mask) / (jnp.sum(row_mask) + 1e-8)


def get_dgram_cce_loss(
    dgram_logits: jax.Array,
    true_cb_xyz: jax.Array,
    true_cb_mask: jax.Array,
    pair_mask: jax.Array,
) -> jax.Array:
    """Framework distogram categorical cross-entropy anchoring antibody framework geometry."""
    d2 = jnp.sum(jnp.square(true_cb_xyz[:, None, :] - true_cb_xyz[None, :, :]), axis=-1)
    true_bins = jnp.sum((d2[..., None] > jnp.square(DGRAM_BREAKS)[None, None, :]).astype(jnp.int32), axis=-1)
    true_oh = jax.nn.one_hot(true_bins, 64, dtype=jnp.float32)
    cce = -jnp.sum(true_oh * jax.nn.log_softmax(dgram_logits, axis=-1), axis=-1)
    w = pair_mask * true_cb_mask[:, None] * true_cb_mask[None, :]
    return jnp.sum(cce * w) / (jnp.sum(w) + 1e-8)


def build_beta_sheet_masks(
    total_len: int,
    cdr_positions_global: Sequence[int],
    cdr_lengths: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute CDR hairpin pairing masks and per-CDR group IDs matching `add_beta_sheet_loss`."""
    pos = np.sort(np.asarray(cdr_positions_global, dtype=np.int32))
    ranges: list[np.ndarray] = []
    cursor = 0
    for clen in cdr_lengths:
        seg = pos[cursor : cursor + int(clen)]
        cursor += int(clen)
        if len(seg) >= 7:
            ranges.append(seg)
    if not ranges:
        return np.zeros((0, total_len, total_len), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    all_masks: list[np.ndarray] = []
    group_ids: list[int] = []
    for g_idx, cdr_range in enumerate(ranges):
        cdr_start, cdr_end = int(cdr_range[0]), int(cdr_range[-1])
        offset = len(cdr_range) // 3
        lower_offset = 3
        diag_len = (len(cdr_range) - offset) // 2
        for pairing_pos in range(cdr_end - lower_offset, cdr_end + offset + 1):
            m = np.zeros((total_len, total_len), dtype=np.float32)
            for i in range(diag_len):
                r, c = cdr_start + i, pairing_pos - i
                if 0 <= r < total_len and 0 <= c < total_len:
                    m[r, c] = 1.0
            all_masks.append(m)
            group_ids.append(g_idx)
        for pairing_pos in range(cdr_start - offset, cdr_start + lower_offset + 1):
            m = np.zeros((total_len, total_len), dtype=np.float32)
            for i in range(diag_len):
                r, c = pairing_pos + i, cdr_end - i
                if 0 <= r < total_len and 0 <= c < total_len:
                    m[r, c] = 1.0
            all_masks.append(m)
            group_ids.append(g_idx)
    return np.stack(all_masks, axis=0), np.asarray(group_ids, dtype=np.int32)


def compute_germinal_losses(
    atom37: jax.Array,
    plddt_logits: jax.Array,
    pae_logits: jax.Array,
    dgram_logits: jax.Array,
    *,
    seq_mask: jax.Array,
    residue_index: jax.Array,
    asym_id: jax.Array,
    target_mask: jax.Array,
    binder_mask: jax.Array,
    cdr_mask: jax.Array,
    fw_mask: jax.Array,
    hotspot_mask: jax.Array,
    true_cb_xyz: jax.Array,
    true_cb_mask: jax.Array,
    fw_pair_mask: jax.Array,
    weights: dict[str, float],
    cfg: dict[str, Any],
    beta_sheet_masks: jax.Array | None = None,
    beta_sheet_group_ids: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact Germinal / Germinal-multi weighted total loss and metric dictionary."""
    plddt_vec = plddt_from_logits(plddt_logits)  # [L] in [0, 1]
    pae_mat = pae_from_logits(pae_logits)        # [L, L] in Å

    pos_id = cdr_mask if cfg.get("use_pos_distance", True) else binder_mask
    tgt_for_icon = jnp.where(jnp.sum(hotspot_mask) > 0.5, hotspot_mask, target_mask)

    # 1. Core confidence losses
    plddt_loss = 1.0 - jnp.sum(plddt_vec * binder_mask) / (jnp.sum(binder_mask) + 1e-8)
    i_plddt_loss = 1.0 - jnp.sum(plddt_vec * pos_id) / (jnp.sum(pos_id) + 1e-8)

    # Binder PAE (binder rows to all real residues, matching colabdesign/af/loss.py:77) & interface PAE
    b_pair = binder_mask[:, None] * seq_mask[None, :]
    pae_loss = jnp.sum((pae_mat / 31.0) * b_pair) / (jnp.sum(b_pair) + 1e-8)

    i_pair = pos_id[:, None] * tgt_for_icon[None, :]
    i_pae_fwd = jnp.sum((pae_mat / 31.0) * i_pair) / (jnp.sum(i_pair) + 1e-8)
    i_pae_rev = jnp.sum((pae_mat / 31.0) * i_pair.T) / (jnp.sum(i_pair.T) + 1e-8)
    i_pae_loss = 0.5 * (i_pae_fwd + i_pae_rev)

    # 2. Contact losses (intra + interface with exact framework_contact_loss repulsion!)
    con_loss = get_con_loss(
        dgram_logits,
        cutoff=float(cfg.get("intra_contact_distance", 14.0)),
        num=int(cfg.get("intra_contact_number", 2)),
        seqsep=9,
        binary=False,
        mask_1d=binder_mask,
        mask_1b=binder_mask,
        residue_index=residue_index,
    )
    i_con_raw = get_con_loss(
        dgram_logits,
        cutoff=float(cfg.get("inter_contact_distance", 20.0)),
        num=int(cfg.get("inter_contact_number", 10)),
        seqsep=0,
        binary=False,
        mask_1d=tgt_for_icon,
        mask_1b=pos_id,
        residue_index=residue_index,
    )
    if cfg.get("framework_contact_loss", True):
        fw_i_con = get_con_loss(
            dgram_logits,
            cutoff=float(cfg.get("inter_contact_distance", 20.0)),
            num=int(cfg.get("inter_contact_number", 10)),
            seqsep=0,
            binary=False,
            mask_1d=target_mask,
            mask_1b=fw_mask,
            residue_index=residue_index,
        )
        offset_fw = float(cfg.get("framework_contact_offset", 1.0))
        i_con_loss = i_con_raw * (i_con_raw / jnp.maximum(fw_i_con - offset_fw, 1e-8))
    else:
        i_con_loss = i_con_raw

    # 3. Framework distogram CCE
    dgram_cce = get_dgram_cce_loss(dgram_logits, true_cb_xyz, true_cb_mask, fw_pair_mask)

    # 4. pTM & interface ipTM
    ptm_val = compute_ptm(pae_logits, seq_mask, asym_id, interface=False)
    iptm_val = compute_ptm(pae_logits, seq_mask, asym_id, interface=True)
    i_ptm_loss = 1.0 - iptm_val

    # 5. Radius of gyration loss on binder Cα atoms
    ca = atom37[:, 1, :]  # CA is atom37 index 1
    n_b = jnp.maximum(jnp.sum(binder_mask), 1.0)
    ca_mean = jnp.sum(ca * binder_mask[:, None], axis=0) / n_b
    rg_val = jnp.sqrt(jnp.sum(jnp.sum(jnp.square(ca - ca_mean[None, :]), axis=-1) * binder_mask) / n_b + 1e-8)
    rg_th = 2.38 * (n_b ** 0.365)
    rg_loss = jax.nn.elu(rg_val - rg_th)

    # 6. CDR helix suppression loss (2.0..6.2 Å at i, i+3)
    x_helix = _con_loss_matrix(dgram_logits, cutoff=6.2, cutoff_lower=2.0, binary=True, invert_band=True)
    cdr_2d = cdr_mask[:, None] * cdr_mask[None, :]
    offset_mat = residue_index[:, None] - residue_index[None, :]
    helix_mask = ((offset_mat == 3) & (cdr_2d > 0.5)).astype(jnp.float32)
    helix_loss = jnp.sum(x_helix * helix_mask) / (jnp.sum(helix_mask) + 1e-8)

    # 7. CDR beta-strand / beta-sheet suppression loss (max per CDR, summed across CDRs)
    if beta_sheet_masks is not None and beta_sheet_masks.shape[0] > 0:
        x_bs = _con_loss_matrix(dgram_logits, cutoff=6.0, cutoff_lower=4.4, binary=True, invert_band=True)
        bs_vals = jax.vmap(lambda m: jnp.sum(jnp.where(m > 0.5, x_bs, 0.0)) / (jnp.sum(m) + 1e-8))(beta_sheet_masks)
        if beta_sheet_group_ids is not None and beta_sheet_group_ids.shape[0] == bs_vals.shape[0]:
            # Per-CDR max then sum (up to 6 CDRs for scFv)
            n_groups = 6
            per_g = jax.vmap(
                lambda g: jnp.where(
                    jnp.any(beta_sheet_group_ids == g),
                    jnp.max(jnp.where(beta_sheet_group_ids == g, bs_vals, -1e9)),
                    0.0,
                )
            )(jnp.arange(n_groups, dtype=jnp.int32))
            beta_loss = jnp.sum(per_g)
        else:
            beta_loss = jnp.max(bs_vals)
    else:
        x_beta = _con_loss_matrix(dgram_logits, cutoff=11.5, cutoff_lower=9.75, binary=True, invert_band=True)
        # Dilate CDR mask by +/- 1 matching germinal design.py:668
        cdr_dil = jnp.clip(
            cdr_mask
            + jnp.pad(cdr_mask[1:], (0, 1))
            + jnp.pad(cdr_mask[:-1], (1, 0)),
            0.0,
            1.0,
        ) * binder_mask
        diag_mask = jnp.diagonal(cdr_dil[:, None] * cdr_dil[None, :], offset=3)
        diag_vals = jnp.sort(diag_mask * jnp.diagonal(x_beta, offset=3))[::-1]
        k_top = jnp.maximum(jnp.floor(jnp.sum(cdr_mask) / 3.0), 1.0)
        top_mask = (jnp.arange(diag_vals.shape[0], dtype=jnp.float32) < k_top).astype(jnp.float32)
        beta_loss = jnp.sum(diag_vals * top_mask) / (jnp.sum(top_mask) + 1e-8)

    # 8. Optional N/C-termini distance loss
    b_indices = jnp.arange(seq_mask.shape[0], dtype=jnp.float32)
    first_b = jnp.argmin(jnp.where(binder_mask > 0.5, b_indices, 1e9))
    last_b = jnp.argmax(jnp.where(binder_mask > 0.5, b_indices, -1.0))
    term_dist = jnp.sqrt(jnp.sum(jnp.square(ca[first_b] - ca[last_b])) + 1e-8)
    termini_loss = jax.nn.relu(term_dist - float(cfg.get("termini_threshold", 7.0)))

    losses = {
        "plddt": plddt_loss,
        "i_plddt": i_plddt_loss,
        "pae": pae_loss,
        "i_pae": i_pae_loss,
        "con": con_loss,
        "i_con": i_con_loss,
        "dgram_cce": dgram_cce,
        "i_ptm": i_ptm_loss,
        "rg": rg_loss,
        "helix": helix_loss,
        "beta_strand": beta_loss,
        "termini": termini_loss,
    }
    total = jnp.zeros((), dtype=jnp.float32)
    for k, val in losses.items():
        w = float(weights.get(k, 0.0))
        if w != 0.0:
            total = total + w * val

    metrics = {
        **losses,
        "loss": total,
        "binder_plddt": 1.0 - plddt_loss,
        "ptm": ptm_val,
        "iptm_score": iptm_val,
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Gradient Merging Operators (NumPy, matching upstream ColabDesign/Germinal)
# ---------------------------------------------------------------------------


def normalize_ablm_grad(ablm_grad: np.ndarray, af2_grad: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Rescale AbLM gradient norm to match AF2 gradient norm (`colabdesign/af/design.py:35-45`)."""
    ab_norm = float(np.linalg.norm(ablm_grad))
    if ab_norm < eps:
        return np.zeros_like(ablm_grad)
    af_norm = float(np.linalg.norm(af2_grad))
    return ablm_grad * (af_norm / (ab_norm + 1e-7))


def pcgrad(g1: np.ndarray, g2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projected Conflicting Gradients (Yu et al., 2020) matching Germinal `pcgrad`."""
    g1_m = np.array(g1, dtype=np.float64, copy=True)
    g2_m = np.array(g2, dtype=np.float64, copy=True)
    f1 = g1_m.ravel()
    f2 = g2_m.ravel()
    dot = float(np.dot(f1, f2))
    n1_sq = float(np.dot(f1, f1))
    n2_sq = float(np.dot(f2, f2))
    cos = dot / (np.sqrt(n1_sq * n2_sq) + 1e-8)
    if cos < 0.0:
        if n2_sq > 1e-16:
            g1_m = g1_m - (dot / n2_sq) * g2
        if n1_sq > 1e-16:
            g2_m = g2_m - (dot / n1_sq) * g1
    combined = (g1_m + g2_m).astype(np.float32)
    return combined, g1_m.astype(np.float32), g2_m.astype(np.float32)


def mgda(grad_list: Sequence[np.ndarray], epsilon: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-norm-point MGDA (Desideri / Sener & Koltun) without cvxopt."""
    t_cnt = len(grad_list)
    if t_cnt == 1:
        return np.array([1.0], dtype=np.float64), np.asarray(grad_list[0], dtype=np.float32)
    if t_cnt == 2:
        g1 = np.asarray(grad_list[0], dtype=np.float64).ravel()
        g2 = np.asarray(grad_list[1], dtype=np.float64).ravel()
        diff = g1 - g2
        denom = float(np.dot(diff, diff)) + epsilon
        w0 = float(np.clip(np.dot(g2 - g1, g2) / denom, 0.0, 1.0))
        w = np.array([w0, 1.0 - w0], dtype=np.float64)
        comb = (w[0] * grad_list[0] + w[1] * grad_list[1]).astype(np.float32)
        return w, comb

    # Projected Frank-Wolfe for T >= 3 tasks
    flat = np.stack([np.asarray(g, dtype=np.float64).ravel() for g in grad_list], axis=0)
    G = flat @ flat.T + epsilon * np.eye(t_cnt)
    w = np.full(t_cnt, 1.0 / t_cnt, dtype=np.float64)
    for _ in range(100):
        grad_w = G @ w
        idx = int(np.argmin(grad_w))
        e = np.zeros(t_cnt, dtype=np.float64)
        e[idx] = 1.0
        d = e - w
        denom = float(d @ G @ d)
        if denom <= 1e-16:
            break
        gamma = float(np.clip(-float(w @ G @ d) / denom, 0.0, 1.0))
        w = w + gamma * d
        if gamma < 1e-9:
            break
    comb = sum(w[i] * np.asarray(grad_list[i], dtype=np.float64) for i in range(t_cnt)).astype(np.float32)
    return w, comb


def merge_target_gradients(target_grads: Sequence[np.ndarray], method: str = "pcgrad") -> np.ndarray:
    """Combine per-target AF2 gradients for Germinal-multi (`pcgrad` pairwise for K>=2, `sum`, `mean`, `mgda`)."""
    if len(target_grads) == 1:
        return np.asarray(target_grads[0], dtype=np.float32)
    m = method.strip().lower()
    if m == "pcgrad":
        if len(target_grads) == 2:
            comb, _, _ = pcgrad(target_grads[0], target_grads[1])
            return comb
        # Full multi-task PCGrad (Yu et al., 2020): project each g_i against every conflicting g_j
        gs = [np.asarray(g, dtype=np.float64) for g in target_grads]
        proj = [g.copy() for g in gs]
        for i in range(len(gs)):
            for j in range(len(gs)):
                if i == j:
                    continue
                dot = float(np.dot(proj[i].ravel(), gs[j].ravel()))
                if dot < 0.0:
                    denom = float(np.dot(gs[j].ravel(), gs[j].ravel()))
                    if denom > 1e-16:
                        proj[i] = proj[i] - (dot / denom) * gs[j]
        return np.sum(np.stack(proj, axis=0), axis=0).astype(np.float32)
    if m == "sum":
        return np.sum(np.stack([np.asarray(g, dtype=np.float32) for g in target_grads], axis=0), axis=0)
    if m == "mean":
        return np.mean(np.stack([np.asarray(g, dtype=np.float32) for g in target_grads], axis=0), axis=0)
    if m == "mgda":
        _, comb = mgda(target_grads)
        return comb
    raise ValueError(f"Unknown multi_grad_merge_method {method!r}; expected 'pcgrad', 'sum', 'mean', or 'mgda'.")


def ablm_scale_schedule(
    ablm_scale: Sequence[float] | float,
    step: int,
    iters: int,
    soft: float,
    *,
    is_softmax_phase: bool = False,
) -> float:
    """Exact Germinal `ablm_scale` annealing schedule (`colabdesign/af/design.py:572-580`)."""
    if isinstance(ablm_scale, (int, float)):
        return float(ablm_scale)
    arr = [float(x) for x in ablm_scale]
    if not arr or sum(arr) < 0.0:
        return 0.0
    if len(arr) >= 3:
        if is_softmax_phase:
            base = arr[-2]
            min_s = base
        else:
            base = arr[1]
            min_s = arr[0]
        return float(max(base * max((step + 1) / max(iters, 1), soft), min_s))
    return float(arr[-1])
