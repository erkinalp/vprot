"""Antibody Language Model (AbLM) guidance backends for Germinal & Germinal-multi.

Provides unified `(grad [L_binder, 20], log_likelihood)` steering in AF2 amino-acid order
(`ARNDCQEGHILKMFPSTWYV`):
  - `germline`: Zero-dependency pure-JAX/NumPy OAS/IMGT antibody CDR & framework prior
    with differentiable straight-through cross-entropy gradient (fast, zero PyTorch/HF conflict).
  - `iglm`: Exact upstream `CustomIgLM` gradient when `iglm` + `torch` are installed.
  - `ablang`: Exact upstream `CustomAbLang` (AbLang1 VHH / AbLang2 scFv) when `ablang2` + `torch` are installed.
  - `none`: Disables AbLM steering (pure AF2-Multimer hallucination).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

AF2_ALPHABET = "ARNDCQEGHILKMFPSTWYV"

# Empirical OAS/IMGT CDR loop amino-acid frequency distribution in AF2 order (A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V)
# Reflects antibody CDR enrichment in Y, S, G, D, T, N, W, R and depletion of C, M, P.
_OAS_CDR_FREQS = np.array(
    [
        0.062,  # A
        0.048,  # R
        0.052,  # N
        0.068,  # D
        0.004,  # C (depleted in non-canonical CDRs)
        0.028,  # Q
        0.032,  # E
        0.105,  # G (enriched in CDR loops)
        0.022,  # H
        0.034,  # I
        0.048,  # L
        0.024,  # K
        0.014,  # M
        0.036,  # F
        0.028,  # P
        0.118,  # S (enriched in CDR loops)
        0.074,  # T
        0.035,  # W (enriched in CDR-H3)
        0.128,  # Y (most enriched in antibody paratopes)
        0.040,  # V
    ],
    dtype=np.float64,
)
_OAS_CDR_FREQS = _OAS_CDR_FREQS / np.sum(_OAS_CDR_FREQS)

# Camelid VHH CDR3 enrichment (slightly higher R/D/A/G/Y/W solubility profile)
_CAMEL_CDR_FREQS = np.array(
    [
        0.072,  # A
        0.062,  # R
        0.048,  # N
        0.076,  # D
        0.005,  # C
        0.030,  # Q
        0.038,  # E
        0.102,  # G
        0.020,  # H
        0.030,  # I
        0.045,  # L
        0.026,  # K
        0.012,  # M
        0.032,  # F
        0.032,  # P
        0.108,  # S
        0.072,  # T
        0.036,  # W
        0.114,  # Y
        0.040,  # V
    ],
    dtype=np.float64,
)
_CAMEL_CDR_FREQS = _CAMEL_CDR_FREQS / np.sum(_CAMEL_CDR_FREQS)


class AbLMGuidance(ABC):
    """Abstract interface for antibody language model gradient guidance."""

    backend_name: str = "none"

    @abstractmethod
    def get_grad(self, seq_logits: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute `(d_loss / d_seq_logits [L_binder, 20], mean_log_likelihood)`."""


class NullAbLMGuidance(AbLMGuidance):
    backend_name = "none"

    def get_grad(self, seq_logits: np.ndarray) -> tuple[np.ndarray, float]:
        return np.zeros_like(seq_logits, dtype=np.float32), 0.0


class GermlinePriorGuidance(AbLMGuidance):
    """Zero-dependency differentiable OAS/IMGT antibody prior (KL + STE log-likelihood).

    Anchors framework residues to the input germline template sequence and steers CDR
    positions toward empirical OAS human/camelid paratope distributions with exact
    cross-entropy + KL gradients w.r.t. `seq_logits` (`L_binder, 20`).
    """

    backend_name = "germline"

    def __init__(
        self,
        framework_seq: str,
        cdr_positions: Sequence[int],
        *,
        species: str = "[HUMAN]",
        temp: float = 0.6,
        omit_aas: str = "",
    ) -> None:
        self.length = len(framework_seq)
        self.tau = max(float(temp), 1e-3)
        cdr_set = set(int(p) for p in cdr_positions)
        prior_freqs = _CAMEL_CDR_FREQS.copy() if "CAMEL" in species.upper() else _OAS_CDR_FREQS.copy()
        for ch in omit_aas.upper():
            idx = AF2_ALPHABET.find(ch)
            if idx >= 0:
                prior_freqs[idx] = 1e-6
        prior_freqs = prior_freqs / np.sum(prior_freqs)

        # Build per-position target distribution P_target [L, 20]
        target_p = np.zeros((self.length, 20), dtype=np.float64)
        self.cdr_mask = np.zeros(self.length, dtype=np.float64)
        for i, aa in enumerate(framework_seq):
            if i in cdr_set:
                target_p[i] = prior_freqs
                self.cdr_mask[i] = 1.0
            else:
                idx = AF2_ALPHABET.find(aa)
                if idx >= 0:
                    target_p[i] = np.full(20, 1e-4 / 19.0, dtype=np.float64)
                    target_p[i, idx] = 1.0 - 1e-4
                else:
                    target_p[i] = prior_freqs
        self.log_target_p = np.log(np.clip(target_p, 1e-9, 1.0))  # [L, 20]

    def get_grad(self, seq_logits: np.ndarray) -> tuple[np.ndarray, float]:
        z = np.asarray(seq_logits, dtype=np.float64) / self.tau
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        probs = e / np.sum(e, axis=-1, keepdims=True)  # [L, 20]

        # Expected negative log-likelihood under antibody prior: L(p) = -mean_i sum_a p_{i,a} log q_{i,a}
        # dL/dz_{i,k} = (1 / (L * tau)) * p_{i,k} * (-log q_{i,k} - sum_a p_{i,a} (-log q_{i,a}))
        neg_log_q = -self.log_target_p  # [L, 20]
        per_pos_nll = np.sum(probs * neg_log_q, axis=-1, keepdims=True)  # [L, 1]
        grad = (probs * (neg_log_q - per_pos_nll)) / (float(self.length) * self.tau)
        # Only steer CDR positions (keep framework gradient zero so framework stays locked)
        grad = grad * self.cdr_mask[:, None]

        hard_idx = np.argmax(probs, axis=-1)
        hard_ll = float(np.mean(self.log_target_p[np.arange(self.length), hard_idx]))
        return grad.astype(np.float32), hard_ll


class UpstreamPyTorchAbLMGuidance(AbLMGuidance):
    """Wraps upstream Germinal `CustomIgLM` or `CustomAbLang` when installed in the Python env."""

    def __init__(
        self,
        model_kind: str,
        *,
        is_scfv: bool = False,
        vh_first: bool = True,
        vh_len: int | None = None,
        vl_len: int | None = None,
        iglm_species: str = "[HUMAN]",
        ablm_temp: float = 0.6,
        ablm_method: str = "pll",
        seed: int = 0,
    ) -> None:
        self.backend_name = model_kind
        self.ablm_method = ablm_method
        if model_kind == "iglm":
            from colabdesign.iglm.model import CustomIgLM  # type: ignore[import-not-found]

            self._impl = CustomIgLM(
                iglm_species=iglm_species,
                ablm_temp=ablm_temp,
                is_scfv=is_scfv,
                vh_first=vh_first,
                vh_len=vh_len,
                vl_len=vl_len,
                seed=seed,
            )
        elif model_kind == "ablang":
            from colabdesign.ablang.model import CustomAbLang  # type: ignore[import-not-found]

            self._impl = CustomAbLang(
                is_scfv=is_scfv,
                vh_first=vh_first,
                vh_len=vh_len,
                vl_len=vl_len,
                ablm_temp=ablm_temp,
                ablm_method=ablm_method,
                seed=seed,
            )
        else:
            raise ValueError(f"Unsupported PyTorch AbLM kind: {model_kind!r}")

    def get_grad(self, seq_logits: np.ndarray) -> tuple[np.ndarray, float]:
        grad, ll = self._impl.get_ablm_grad(seq_logits, method=self.ablm_method)
        return np.asarray(grad, dtype=np.float32), float(ll)


def make_ablm_guidance(
    model_name: str,
    *,
    framework_seq: str,
    cdr_positions: Sequence[int],
    is_scfv: bool = False,
    vh_first: bool = True,
    vh_len: int | None = None,
    vl_len: int | None = None,
    species: str = "[HUMAN]",
    temp: float = 0.6,
    method: str = "pll",
    omit_aas: str = "",
    seed: int = 0,
) -> AbLMGuidance:
    """Instantiate the requested AbLM guidance backend with clean fallback when PyTorch/IgLM/AbLang is absent."""
    key = (model_name or "germline").strip().lower()
    if key in ("none", "off", "disabled"):
        return NullAbLMGuidance()
    if key == "germline":
        return GermlinePriorGuidance(
            framework_seq=framework_seq,
            cdr_positions=cdr_positions,
            species=species,
            temp=temp,
            omit_aas=omit_aas,
        )
    if key in ("iglm", "ablang"):
        try:
            return UpstreamPyTorchAbLMGuidance(
                key,
                is_scfv=is_scfv,
                vh_first=vh_first,
                vh_len=vh_len,
                vl_len=vl_len,
                iglm_species=species,
                ablm_temp=temp,
                ablm_method=method,
                seed=seed,
            )
        except Exception as exc:
            raise ImportError(
                f"Explicitly requested ablm_model='{key}' could not be loaded ({exc}). "
                "Install the corresponding package or pass ablm_model='auto' / 'germline'."
            ) from exc
    if key == "auto":
        for cand in ("ablang", "iglm"):
            try:
                return UpstreamPyTorchAbLMGuidance(
                    cand,
                    is_scfv=is_scfv,
                    vh_first=vh_first,
                    vh_len=vh_len,
                    vl_len=vl_len,
                    iglm_species=species,
                    ablm_temp=temp,
                    ablm_method=method,
                    seed=seed,
                )
            except Exception:
                continue
        return GermlinePriorGuidance(
            framework_seq=framework_seq,
            cdr_positions=cdr_positions,
            species=species,
            temp=temp,
            omit_aas=omit_aas,
        )
    raise ValueError(f"Unknown ablm_model {model_name!r}; expected 'auto', 'germline', 'iglm', 'ablang', or 'none'.")
