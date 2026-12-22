"""Generate publication-grade benchmark charts for README.md (saved to docs/assets/).

All data points are taken directly from verified repository benchmark reports:
  - docs/RFANTIBODY_BENCHMARK.md
  - docs/BOLTZGEN_BENCHMARK.md
  - docs/GERMINAL_BENCHMARK.md
  - docs/SERVING_ARCHITECTURE.md
  - docs/METAL_BACKEND.md

Saves clean, light-card 200 DPI PNGs that render crisply in both GitHub Light
and GitHub Dark themes.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = REPO_ROOT / "tmp"
TMP_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(TMP_DIR / "mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT_DIR = REPO_ROOT / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Warm editorial palette (renders crisply on both GitHub Light and Dark)
C_BG = "#FCFCFB"
C_PANEL = "#F6F5F0"
C_INK = "#111110"
C_MUTED = "#5C5A55"
C_GRID = "#E2E0D8"
C_REF = "#7A7770"
C_REF_LT = "#C2BFB6"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_PURPLE = "#6D28D9"
C_SLATE = "#334155"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": C_GRID,
    "axes.linewidth": 0.9,
    "axes.facecolor": C_BG,
    "figure.facecolor": C_BG,
    "savefig.facecolor": C_BG,
    "xtick.color": C_MUTED,
    "ytick.color": C_INK,
    "text.color": C_INK,
})


def _style_ax(ax, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_GRID)
    ax.spines["bottom"].set_color(C_GRID)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.75, linestyle="--", alpha=0.85)
    ax.set_axisbelow(True)


def _badge(ax, x: float, y: float, text: str, color: str, ha: str = "left", fontsize: float = 8.2) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.32", facecolor=color, edgecolor="none"),
    )


def build_speedups_overview() -> Path:
    """Chart 1: Paired Speedups vs Upstream PyTorch/JAX & End-to-End Wall-Time Wins."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.19, right=0.96, top=0.81, bottom=0.14, wspace=0.44)

    fig.suptitle(
        "vProt Native CUDA Speedups Across Protein Foundation Model Families",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.02,
        0.90,
        "Paired apples-to-apples benchmarks on the same GPU vs upstream PyTorch / DGL / ColabDesign JAX  (strict FP32 oracle parity verified)",
        fontsize=9.3,
        color=C_MUTED,
    )

    # Panel A: Paired Speedups vs Upstream (log scale)
    labels = [
        "BoltzIF (B=128 vs B=1)\nL40S · Strict FP32",
        "AbMPNN CDR Redesign\nBlackwell · B=16 per-traj",
        "ProteinMPNN (Fab B=16)\nL40S · Strict FP32",
        "Germinal scFv -> EGFR\nBlackwell · rec=3 --fast",
        "BoltzGen-1 (3ivq 500-step)\nL40S · vs BF16+cuEq",
        "Germinal VHH -> PD-L1\nBlackwell · rec=3 --fast",
        "RF2_Ab (VHH 11 cycles)\nL40S · Strict FP32 (2.58x less VRAM)",
    ][::-1]
    speedups = [283.6, 13.16, 9.15, 4.67, 4.27, 3.41, 1.44][::-1]
    colors = [C_TEAL, C_ORANGE, C_TEAL, C_PURPLE, C_BLUE, C_PURPLE, C_SLATE][::-1]

    y = np.arange(len(labels))
    ax1.barh(y, speedups, height=0.60, color=colors, edgecolor="none", alpha=0.93)
    ax1.axvline(1.0, color=C_REF, linewidth=1.1, linestyle=":")
    ax1.set_xscale("log")
    ax1.set_xlim(0.85, 800)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Speedup vs Upstream Reference (×, log scale, higher is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. Paired Speedups vs Upstream PyTorch / JAX", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1, "x")

    for yi, sp, col in zip(y, speedups, colors):
        txt = f"{sp:.0f}×" if sp >= 100 else f"{sp:.2f}×"
        _badge(ax1, sp * 1.14, yi, txt, col)

    # Panel B: Concrete End-to-End Wall-Time Reduction (Paired)
    wf_labels = [
        "Germinal scFv -> EGFR\n(105 steps, Blackwell)",
        "Germinal VHH -> PD-L1\n(105 steps, Blackwell)",
        "RFantibody VHH (3-stage)\n(T=50, rec=10, Blackwell*)",
        "RF2_Ab (11 cycles, VHH)\n(L40S, Strict FP32)",
        "BoltzGen-1 (500-step)\n(3ivq, L40S vs BF16+cuEq)",
    ][::-1]
    t_up = [978.5, 186.5, 33.3, 17.84, 11.73][::-1]
    t_vp = [209.5, 54.7, 14.33, 12.37, 2.75][::-1]
    y2 = np.arange(len(wf_labels))
    h = 0.34

    ax2.barh(y2 + h / 2, t_up, height=h, color=C_REF_LT, label="Upstream (or --exact FP32*)")
    ax2.barh(y2 - h / 2, t_vp, height=h, color=C_BLUE, label="vProt Native CUDA")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 4200)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(wf_labels, fontsize=8.5)
    ax2.set_xlabel("Wall-Clock Time (seconds, log scale, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. End-to-End Trajectory & Design Wall Time", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    _style_ax(ax2, "x")
    ax2.legend(loc="lower right", frameon=True, facecolor=C_PANEL, edgecolor=C_GRID, fontsize=8.2)

    for yi, u, v in zip(y2, t_up, t_vp):
        ax2.text(u * 1.12, yi + h / 2, f"{u:.1f}s" if u >= 10 else f"{u:.2f}s", va="center", fontsize=8.0, color=C_MUTED)
        ax2.text(v * 1.12, yi - h / 2, f"{v:.1f}s ({u/v:.1f}×)" if v >= 10 else f"{v:.2f}s ({u/v:.1f}×)",
                 va="center", fontsize=8.1, fontweight="bold", color=C_BLUE)

    fig.text(
        0.02,
        0.02,
        "*Upstream RFantibody PyTorch/DGL fails on Blackwell (sm_120); RFantibody bar compares vProt --fast (14.3s) vs vProt --exact FP32 (33.3s).",
        fontsize=7.8,
        color=C_MUTED,
        style="italic",
    )

    out = OUT_DIR / "vprot_speedups.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_inverse_folding_scaling() -> Path:
    """Chart 2: Batched Inverse Folding Throughput (ProteinMPNN & BoltzIF, CUDA + Metal)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.16, wspace=0.24)

    fig.suptitle(
        "Batched Inverse Folding Throughput: ProteinMPNN & All-Atom BoltzIF",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.02,
        0.895,
        "Zero-overhead batched autoregressive decoding across NVIDIA CUDA (L40S) and Apple Silicon Metal (M4 Pro)",
        fontsize=9.3,
        color=C_MUTED,
    )

    # Panel A: ProteinMPNN
    bs = [1, 16, 64, 128]
    x = np.arange(len(bs))
    mpnn_pt = [1.6, 22.9, 64.4, 90.6]
    mpnn_cuda = [14.5, 209.1, 553.5, 750.3]
    mpnn_metal_pdl1 = [23.0, 223.8, 392.1, 425.7]
    mpnn_metal_fab = [8.7, 49.4, 74.9, 88.1]

    ax1.plot(x, mpnn_cuda, marker="o", linewidth=2.4, markersize=7, color=C_BLUE, label="vProt CUDA L40S (Fab L=478, FP32)")
    ax1.plot(x, mpnn_metal_pdl1, marker="s", linewidth=2.1, markersize=6.5, color=C_TEAL, label="vProt Metal M4 Pro (PD-L1 L=115, --fast)")
    ax1.plot(x, mpnn_metal_fab, marker="^", linewidth=1.8, markersize=6, color=C_ORANGE, linestyle="--", label="vProt Metal M4 Pro (Fab L=478)")
    ax1.plot(x, mpnn_pt, marker="D", linewidth=1.8, markersize=5.5, color=C_REF, linestyle=":", label="Upstream PyTorch L40S (Fab L=478, FP32)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B={b}" for b in bs], fontsize=9.0)
    ax1.set_ylabel("Throughput (sequences / second)", fontsize=9.2, color=C_MUTED)
    ax1.set_ylim(0, 880)
    ax1.set_title("A. ProteinMPNN Throughput Scaling", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1, "y")
    ax1.legend(loc="upper left", frameon=True, facecolor=C_PANEL, edgecolor=C_GRID, fontsize=8.0)

    ax1.annotate("750.3 seq/s\n(8.28× vs PyTorch)", xy=(3, 750.3), xytext=(2.05, 735),
                 fontsize=8.1, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    ax1.annotate("425.7 seq/s", xy=(3, 425.7), xytext=(2.42, 470),
                 fontsize=8.1, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax1.text(3, 108, "90.6", ha="center", fontsize=8.0, color=C_REF)

    # Panel B: BoltzIF (1brs, M=1536, N=197)
    bif_pt = [33.3, 33.3, 33.3, 33.3]  # Upstream executes sequentially B=1
    bif_cuda = [84.8, 1396.5, 5139.2, 9443.8]
    bif_metal = [28.2, 375.1, 1103.1, 1523.1]

    ax2.plot(x, bif_cuda, marker="o", linewidth=2.4, markersize=7, color=C_BLUE, label="vProt CUDA L40S (Strict FP32)")
    ax2.plot(x, bif_metal, marker="s", linewidth=2.1, markersize=6.5, color=C_TEAL, label="vProt Metal M4 Pro (Apple Silicon)")
    ax2.plot(x, bif_pt, marker="D", linewidth=1.8, markersize=5.5, color=C_REF, linestyle=":", label="Upstream PyTorch L40S (sequential B=1)")

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B={b}" for b in bs], fontsize=9.0)
    ax2.set_ylabel("Throughput (seq / s, log scale)", fontsize=9.2, color=C_MUTED)
    ax2.set_ylim(15, 26000)
    ax2.set_title("B. BoltzIF All-Atom Throughput (1brs, M=1536, N=197)", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor=C_PANEL, edgecolor=C_GRID, fontsize=8.0)

    _badge(ax2, 2.95, 13800, "9,444 seq/s (283.6×)", C_BLUE, ha="right", fontsize=8.0)
    _badge(ax2, 2.95, 2350, "1,523 seq/s (45.7×)", C_TEAL, ha="right", fontsize=8.0)
    ax2.text(2.98, 42, "33.3 seq/s", ha="right", fontsize=8.0, color=C_REF)

    out = OUT_DIR / "vprot_inverse_folding.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_serving_latency() -> Path:
    """Chart 3: Resident Serving (vprot serve) Cold CLI vs Warm GPU Latency (CUDA + Metal)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.16, wspace=0.38)

    fig.suptitle(
        "Resident Multi-Model Serving (vprot serve): Cold Subprocess vs Warm Daemon",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.02,
        0.895,
        "Persistent JSON-over-stdio daemons eliminate model reload & context startup overhead on both CUDA and Apple Silicon Metal",
        fontsize=9.3,
        color=C_MUTED,
    )

    # Panel A: NVIDIA RTX PRO 6000 Blackwell
    lbl1 = [
        "BoltzIF (1brs, B=8)\nHTTP",
        "ProteinMPNN (B=1)\nGPU daemon",
        "AbMPNN (S=2, B=8)\nHTTP",
        "ProteinMPNN (B=8)\nGPU daemon",
        "Amber99SB Relax\nGPU daemon",
    ][::-1]
    cold1 = [353.4, 328.0, 321.4, 332.1, 331.9][::-1]
    warm1 = [13.5, 15.0, 15.0, 18.2, 93.2][::-1]
    y1 = np.arange(len(lbl1))
    h = 0.35

    ax1.barh(y1 + h / 2, cold1, height=h, color=C_REF_LT, label="Cold CLI Subprocess")
    ax1.barh(y1 - h / 2, warm1, height=h, color=C_BLUE, label="Warm vprot serve")
    ax1.set_xlim(0, 460)
    ax1.set_ylim(-1.15, 4.60)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbl1, fontsize=8.5)
    ax1.set_xlabel("Latency (milliseconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. NVIDIA RTX PRO 6000 Blackwell (CUDA VMM)", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1, "x")
    ax1.legend(loc="lower right", frameon=True, facecolor=C_PANEL, edgecolor=C_GRID, fontsize=8.2)

    for yi, c, w in zip(y1, cold1, warm1):
        ax1.text(c + 6, yi + h / 2, f"{c:.1f} ms", va="center", fontsize=8.0, color=C_MUTED)
        _badge(ax1, w + 8, yi - h / 2, f"{w:.1f} ms ({c/w:.1f}×)", C_BLUE, fontsize=7.8)

    # Panel B: Apple M4 Pro Metal
    lbl2 = [
        "BoltzIF (1brs, B=1)\n--fast",
        "ProteinMPNN (VHH L=364)\n--fast",
        "AbMPNN (S=2, B=4)\nwarm --serve",
        "Amber99SB Relax\nhPDL1 warm --serve",
    ][::-1]
    cold2 = [113.9, 143.7, np.nan, np.nan][::-1]
    warm2 = [36.3, 80.7, 152.5, 255.5][::-1]
    y2 = np.arange(len(lbl2))

    for yi, c, w in zip(y2, cold2, warm2):
        if not np.isnan(c):
            ax2.barh(yi + h / 2, c, height=h, color=C_REF_LT)
            ax2.barh(yi - h / 2, w, height=h, color=C_TEAL)
            ax2.text(c + 5, yi + h / 2, f"{c:.1f} ms", va="center", fontsize=8.0, color=C_MUTED)
            _badge(ax2, w + 7, yi - h / 2, f"{w:.1f} ms ({c/w:.2f}×)", C_TEAL, fontsize=7.8)
        else:
            ax2.barh(yi, w, height=h * 1.1, color=C_TEAL)
            ax2.text(w + 7, yi, f"{w:.1f} ms warm", va="center", fontsize=8.2, fontweight="bold", color=C_TEAL)

    ax2.set_xlim(0, 365)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbl2, fontsize=8.5)
    ax2.set_xlabel("Latency (milliseconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. Apple M4 Pro (48 GB Unified Metal)", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    _style_ax(ax2, "x")
    ax2.legend(
        handles=[
            Patch(facecolor=C_REF_LT, label="Cold CLI Subprocess"),
            Patch(facecolor=C_TEAL, label="Warm Metal --serve"),
        ],
        loc="upper right",
        frameon=True,
        facecolor=C_PANEL,
        edgecolor=C_GRID,
        fontsize=8.2,
    )

    out = OUT_DIR / "vprot_serving_latency.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_metal_vs_cuda() -> Path:
    """Chart 4: Honest Apple Silicon M4 Pro Metal vs NVIDIA Blackwell CUDA Comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.80, bottom=0.16, wspace=0.38)

    fig.suptitle(
        "Cross-Backend Profile: Apple Silicon Metal (M4 Pro) vs NVIDIA CUDA (RTX PRO 6000)",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.02,
        0.895,
        "Interactive tasks (inverse folding & Amber99SB relax) run sub-second on M4 Pro; heavy diffusion & Evoformer backprop scale ~10–50× faster on Blackwell",
        fontsize=9.1,
        color=C_MUTED,
    )

    # Panel A: Interactive Workloads (ms, linear)
    lbl1 = [
        "ProteinMPNN\n(B=1 warm)",
        "BoltzIF (1brs)\n(warm daemon)",
        "Amber99SB Relax\n(hPDL1 115 aa)",
    ][::-1]
    m4_ms = [43.5, 36.3, 255.5][::-1]
    cuda_ms = [15.0, 13.5, 93.2][::-1]
    y1 = np.arange(len(lbl1))
    h = 0.34

    ax1.barh(y1 + h / 2, m4_ms, height=h, color=C_TEAL, label="Apple M4 Pro (Metal, 48 GB unified)")
    ax1.barh(y1 - h / 2, cuda_ms, height=h, color=C_BLUE, label="RTX PRO 6000 Blackwell (CUDA)")
    ax1.set_xlim(0, 335)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbl1, fontsize=8.8)
    ax1.set_xlabel("Warm Latency (milliseconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. Interactive Workloads (Sub-Second on Laptop)", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1, "x")
    ax1.legend(loc="upper right", frameon=True, facecolor=C_PANEL, edgecolor=C_GRID, fontsize=8.0)

    for yi, m, c in zip(y1, m4_ms, cuda_ms):
        ax1.text(m + 6, yi + h / 2, f"{m:.1f} ms", va="center", fontsize=8.3, fontweight="bold", color=C_TEAL)
        ax1.text(c + 6, yi - h / 2, f"{c:.1f} ms", va="center", fontsize=8.3, fontweight="bold", color=C_BLUE)

    # Panel B: Heavy Diffusion & Hallucination (seconds, log scale)
    lbl2 = [
        "AF2 Design Step\n(L=180–246, nr=1)",
        "BoltzGen-1 Design\n(3ivq, per design)",
        "RFantibody VHH\n(T=50, rec=10, 1×1)",
    ][::-1]
    m4_s = [25.0, 18.4, 509.0][::-1]       # 25.0s FP32 step, 73.5s/4=18.4s (200 steps), 1018s/2=509s (2 designs)
    cuda_s = [0.358, 0.284, 14.33][::-1]   # 358.2ms Germinal VHH rec=1, 1.137s/4=0.284s (50 steps), 14.33s 1x1
    y2 = np.arange(len(lbl2))

    ax2.barh(y2 + h / 2, m4_s, height=h, color=C_TEAL, label="Apple M4 Pro (Metal)")
    ax2.barh(y2 - h / 2, cuda_s, height=h, color=C_BLUE, label="RTX PRO 6000 Blackwell (CUDA)")
    ax2.set_xscale("log")
    ax2.set_xlim(0.1, 6500)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbl2, fontsize=8.8)
    ax2.set_xlabel("Wall Time (seconds, log scale, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. Heavy Generation & Evoformer Backprop", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    _style_ax(ax2, "x")

    for yi, m, c in zip(y2, m4_s, cuda_s):
        ax2.text(m * 1.15, yi + h / 2, f"{m:.1f}s", va="center", fontsize=8.3, fontweight="bold", color=C_TEAL)
        ax2.text(c * 1.15, yi - h / 2, f"{c:.2f}s" if c < 10 else f"{c:.1f}s", va="center", fontsize=8.3, fontweight="bold", color=C_BLUE)

    fig.text(
        0.02,
        0.02,
        "Note: M4 Pro BoltzGen ran 200 EDM steps/design (73.5s for 4 designs) vs Blackwell 50 steps/design (1.14s for 4); M4 Pro AF2 backprop runs strict FP32 vs Blackwell BF16.",
        fontsize=7.7,
        color=C_MUTED,
        style="italic",
    )

    out = OUT_DIR / "vprot_metal_vs_cuda.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        build_speedups_overview(),
        build_inverse_folding_scaling(),
        build_serving_latency(),
        build_metal_vs_cuda(),
    ]
    for p in paths:
        print(f"Generated: {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
