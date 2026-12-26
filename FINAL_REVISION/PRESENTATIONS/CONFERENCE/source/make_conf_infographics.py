#!/usr/bin/env python3
"""Generate custom high-DPI infographics for the 11-slide Conference Deck."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ASSETS = Path("/mnt/work/projects/wdiff/FINAL_REVISION/PRESENTATIONS/CONFERENCE/source/assets")
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def make_slide2_three_worlds() -> None:
    """Three 24x24 heatmaps with identical Frobenius norm (0.08) but distinct geometry."""
    rng = np.random.default_rng(7)
    n = 24
    # 1. Rank-1 spike
    u = np.zeros((n, 1))
    u[8:13, 0] = [0.4, 0.9, 1.0, 0.85, 0.35]
    v = np.zeros((1, n))
    v[0, 6:14] = [0.3, 0.7, 0.95, 1.0, 0.9, 0.65, 0.4, 0.2]
    m1 = u @ v
    m1 = m1 / np.linalg.norm(m1) * 0.08

    # 2. Low-rank subspace (rank 4)
    a = rng.normal(0, 1, (n, 4))
    b = rng.normal(0, 1, (4, n))
    m2 = a @ b
    m2 = m2 / np.linalg.norm(m2) * 0.08

    # 3. Diffuse noise
    m3 = rng.normal(0, 1, (n, n))
    m3 = m3 / np.linalg.norm(m3) * 0.08

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
    titles = [
        ("Rank-1-Dominant\n(Single Direction)", m1, "#0F766E"),
        ("Low-Rank-Dominant\n(Compact Subspace)", m2, "#1D4ED8"),
        ("No Detected Signal\n(Diffuse Noise)", m3, "#B91C1C"),
    ]
    for ax, (title, mat, col) in zip(axes, titles):
        ax.imshow(np.abs(mat), cmap="Blues", aspect="equal")
        ax.set_title(title, fontsize=13, fontweight="bold", color=col, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(col)
            spine.set_linewidth(2.0)
        ax.text(
            0.5, -0.10, "Frobenius Norm  ΔF = 0.08",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=11.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
        )
    fig.subplots_adjust(wspace=0.22, bottom=0.16, top=0.80, left=0.03, right=0.97)
    fig.savefig(ASSETS / "slide2_same_norm_three_worlds.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_slide7_cross_domain_grid() -> None:
    """Visual card grid of the 6 cross-domain + geometric operators in wdiff."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    cards = [
        (0.2, 6.8, 4.6, 2.9, "#EFF6FF", "#1D4ED8",
         "1. Grassmannian & Uhlmann", "Principal angles + rank-16 fidelity\nDolphin3.0 74.8° vs Hermes-3 27.0°"),
        (5.2, 6.8, 4.6, 2.9, "#F0FDF4", "#0F766E",
         "2. MELO Relative Change", "|ΔW_ij| / (|W_ij| + ε)\nMedian 0.016–0.097 (mean 1356x)"),
        (0.2, 3.5, 4.6, 2.9, "#F5F3FF", "#6D28D9",
         "3. ResiRuler Displacement", "Per-neuron row L2 norm ||ΔW_i,:||_2\nAblation 0.07–0.21 vs R1 3.78–4.03"),
        (5.2, 3.5, 4.6, 2.9, "#FFFBEB", "#B45309",
         "4. PDBFlex Cos & DDM Corr.", "Flattened cosine & Pearson/Spearman\n196/196 low_alignment (mean 0.018)"),
        (0.2, 0.2, 4.6, 2.9, "#FEF2F2", "#B91C1C",
         "5. MAD Dispersion Heuristic", "Flags |ΔW_ij| > 3·σ_MAD (uncalibrated)\n10.7% LFM3 · 15.0% Qwen · 8.7% R1"),
        (5.2, 0.2, 4.6, 2.9, "#F1F5F9", "#334155",
         "6. Row/Col L1 & Static Lens", "Induced L1 discrepancy (76–668)\n+ Chunked W_U u_1 lens (<70 MB)"),
    ]
    for x, y, w, h, bg, bd, head, body in cards:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor=bg, edgecolor=bd, linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + 0.22, y + h - 0.55, head, fontsize=11.5, fontweight="bold", color=bd, va="top")
        ax.text(x + 0.22, y + h - 1.18, body, fontsize=9.8, color="#1E293B", va="top", linespacing=1.35)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(ASSETS / "slide7_cross_domain_toolkit.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_slide11_pillars() -> None:
    """Three-pillar dark-navy visual anchor for Slide 11 close."""
    fig, ax = plt.subplots(figsize=(11.5, 3.3), dpi=300)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    pillars = [
        (0.2, 0.25, 3.6, 3.4, "#1E293B", "#38BDF8",
         "1. Align First", "1.366 → 0.000", "Exact RoPE deinterleaving\n& mmap 1-pair streaming"),
        (4.2, 0.25, 3.6, 3.4, "#1E293B", "#34D399",
         "2. Flip Signs, Not Seats", "40/40 → 0–1/40", "Single-step max-SV RMT\nwith 24-step Lanczos (19.1s)"),
        (8.2, 0.25, 3.6, 3.4, "#1E293B", "#FBBF24",
         "3. Audit Honestly", "290 Tests Pass", "Full-Frobenius E1, geometry,\n& explicit Q4_K_M limits"),
    ]
    for x, y, w, h, bg, ac, title, stat, desc in pillars:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.22",
            facecolor=bg, edgecolor=ac, linewidth=2.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.55, title, fontsize=13.5, fontweight="bold", color="#F8FAFC", ha="center", va="top")
        ax.text(x + w / 2, y + h - 1.45, stat, fontsize=18.5, fontweight="bold", color=ac, ha="center", va="top")
        ax.text(x + w / 2, y + 0.55, desc, fontsize=10.5, color="#CBD5E1", ha="center", va="bottom", linespacing=1.35)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(ASSETS / "slide11_novelty_pillars.png", dpi=300, facecolor="#0F172A")
    plt.close(fig)


if __name__ == "__main__":
    make_slide2_three_worlds()
    make_slide7_cross_domain_grid()
    make_slide11_pillars()
    print("Generated 3 custom conference infographics in", ASSETS)
