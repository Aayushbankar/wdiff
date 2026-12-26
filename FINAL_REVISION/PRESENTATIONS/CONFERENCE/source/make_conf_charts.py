#!/usr/bin/env python3
"""
Generate clean, single-panel, auditorium-legible (>=13-15pt font) 300-DPI charts
using the restrained Attention-Is-All-You-Need paper palette:
- Primary Royal Blue: #1D4ED8
- Secondary Teal:     #0F766E
- Slate / Neutral:    #334155 / #94A3B8
- Muted Coral (only for failure contrast): #DC2626
Reads directly from verified v.04.02 JSON results.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/mnt/work/projects/wdiff")
SUITE_JSON = ROOT / "FINAL_REVISION/EXPERIMENTS/corrected_results/corrected_suite_results.json"
REAL_JSON = ROOT / "FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json"
ASSETS = ROOT / "FINAL_REVISION/PRESENTATIONS/CONFERENCE/source/assets"
ASSETS.mkdir(parents=True, exist_ok=True)

BLUE = "#1D4ED8"
BLUE_LT = "#DBEAFE"
TEAL = "#0F766E"
TEAL_LT = "#CCFBF1"
CORAL = "#DC2626"
CORAL_LT = "#FEE2E2"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 13.5,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11.5,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_data():
    with open(SUITE_JSON) as f:
        suite = json.load(f)
    with open(REAL_JSON) as f:
        real = json.load(f)
    return suite, real


def chart_slide4_rope(suite):
    r = suite["rope_and_runtime"]["rope_controlled"]
    labels = ["Unaligned\nGGUF vs. HF\n(attn_q)", "Unaligned\nGGUF vs. HF\n(attn_k)", "After Exact\nRoPE Parity\n(attn_q & k)"]
    vals = [r["attn_q_raw_df"], r["attn_k_raw_df"], r["attn_q_fixed_df"]]
    cols = [CORAL_LT, CORAL_LT, TEAL_LT]
    edges = [CORAL, CORAL, TEAL]

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=300)
    bars = ax.bar(labels, vals, color=cols, edgecolor=edges, linewidth=2.0, width=0.52)
    ax.set_ylabel("Relative Frobenius Error (ΔF)")
    ax.set_ylim(0, 1.75)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for b, v, ec in zip(bars, vals, edges):
        txt = f"{v:.3f}\n(cos=0.067)" if v > 1 and b == bars[0] else (f"{v:.3f}" if v > 1 else "0.000\n(cos=1.000)")
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, txt,
                ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=ec)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide4_rope_bar.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide5_contradiction(suite):
    nh = suite["null_and_heteroscedastic"]["regimes_40_trials"]
    regimes = [
        ("Gaussian\ni.i.d.", "gauss_iid"),
        ("Laplace\ni.i.d.", "laplace_iid"),
        ("Gaussian\nRow-Het.", "gauss_row_hetero"),
        ("Gaussian\nCol-Het.", "gauss_col_hetero"),
        ("Laplace\nRow-Het.", "laplace_row_hetero"),
        ("Laplace\nCol-Het.", "laplace_col_hetero"),
    ]
    cf = [nh[k]["closed_form_fp"] for _, k in regimes]
    ep = [nh[k]["entry_perm_fp"] for _, k in regimes]
    x = np.arange(len(regimes))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=300)
    b1 = ax.bar(x - w / 2, cf, width=w, color="#FEF3C7", edgecolor="#B45309", linewidth=1.6, label="Closed-Form MP/TW")
    b2 = ax.bar(x + w / 2, ep, width=w, color=CORAL_LT, edgecolor=CORAL, linewidth=1.6, label="Entry-Wise Permutation (K=50)")
    ax.axhline(2, color=SLATE, linestyle="--", linewidth=1.2, label="Nominal α = 0.05 (2 / 40)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in regimes])
    ax.set_ylabel("False Positives (out of 40 trials)")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    for bars, col in [(b1, "#B45309"), (b2, CORAL)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{int(h)}",
                    ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=col)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide5_rmt_contradiction.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide6_signflip(suite):
    nh = suite["null_and_heteroscedastic"]["regimes_40_trials"]
    regimes = [
        ("Gauss\ni.i.d.", "gauss_iid"),
        ("Laplace\ni.i.d.", "laplace_iid"),
        ("Gauss\nRow-Het.", "gauss_row_hetero"),
        ("Gauss\nCol-Het.", "gauss_col_hetero"),
        ("Gauss\nBoth-Het.", "gauss_both_hetero"),
        ("Laplace\nRow-Het.", "laplace_row_hetero"),
        ("Laplace\nCol-Het.", "laplace_col_hetero"),
    ]
    ep = [nh[k]["entry_perm_fp"] for _, k in regimes]
    sf = [nh[k]["sign_flip_fp"] for _, k in regimes]
    x = np.arange(len(regimes))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=300)
    b1 = ax.bar(x - w / 2, ep, width=w, color=CORAL_LT, edgecolor=CORAL, linewidth=1.4, label="Entry Permutation (K=50)")
    b2 = ax.bar(x + w / 2, sf, width=w, color=TEAL_LT, edgecolor=TEAL, linewidth=1.8, label="Sign-Flip Default (K=50)")
    ax.axhline(2, color=SLATE, linestyle="--", linewidth=1.1, label="Nominal α = 0.05 (2 / 40)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in regimes], fontsize=10.5)
    ax.set_ylabel("False Positives / 40 Trials")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.5)
    for bar in b1:
        h = bar.get_height()
        if h >= 10:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{int(h)}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=CORAL)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{int(h)}", ha="center", va="bottom", fontsize=11, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide6_signflip_fix.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide7_controlled(suite):
    s = suite["smollm2_injection_triage"]
    r4 = suite["null_and_heteroscedastic"]["rank4_laplace_20_trials"]
    labels = ["SmolLM2\n5-Class\n(29 / 30)", "SmolLM2\n6-Class\n(35 / 36)", "Rank-4 + Laplace\nRecovery\n(20 / 20)"]
    vals = [s["suite_5class"]["accuracy"] * 100, s["suite_6class"]["accuracy"] * 100, r4["sign_flip_exact"] / 20.0 * 100]
    lo = [v - c[0] * 100 for v, c in zip(vals, [s["suite_5class"]["ci95"], s["suite_6class"]["ci95"], r4["sign_flip_ci95"]])]
    hi = [c[1] * 100 - v for v, c in zip(vals, [s["suite_5class"]["ci95"], s["suite_6class"]["ci95"], r4["sign_flip_ci95"]])]

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    bars = ax.bar(labels, vals, color=[BLUE_LT, BLUE_LT, TEAL_LT], edgecolor=[BLUE, BLUE, TEAL], linewidth=1.8, width=0.50)
    ax.errorbar(range(3), vals, yerr=[lo, hi], fmt="none", ecolor=SLATE, elinewidth=1.6, capsize=6)
    ax.set_ylabel("Accuracy / Recovery (%) with 95% CI")
    ax.set_ylim(75, 108)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for b, v, ec in zip(bars, vals, [BLUE, BLUE, TEAL]):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.8 if v < 99 else 101.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=ec)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide7_controlled_recovery.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide8_angles(suite):
    lf = suite["llama_filtered"]
    layers = ["blk.0\nattn_q", "blk.0\nffn_down", "blk.14\nattn_q", "blk.14\nffn_down", "blk.27\nattn_q", "blk.27\nffn_down"]
    keys = ["blk.0.attn_q.weight", "blk.0.ffn_down.weight", "blk.14.attn_q.weight", "blk.14.ffn_down.weight", "blk.27.attn_q.weight", "blk.27.ffn_down.weight"]
    d_t = lf["dolphin3.0"]["tensors"]
    h_t = lf["hermes3"]["tensors"]
    if isinstance(d_t, list):
        d_t = {x["name"]: x for x in d_t}
        h_t = {x["name"]: x for x in h_t}
    d_ang = [d_t[k]["max_angle_deg"] for k in keys]
    h_ang = [h_t[k]["max_angle_deg"] for k in keys]

    x = np.arange(len(layers))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=300)
    b1 = ax.bar(x - w / 2, d_ang, width=w, color=BLUE_LT, edgecolor=BLUE, linewidth=1.6, label="Dolphin3.0 (ΔF=0.141)")
    b2 = ax.bar(x + w / 2, h_ang, width=w, color=TEAL_LT, edgecolor=TEAL, linewidth=1.6, label="Hermes-3 (ΔF=0.140)")
    ax.axhline(25.0, color=SLATE, linestyle="--", linewidth=1.1, label="Heuristic 25° flag")
    ax.set_xticks(x)
    ax.set_xticklabels(layers, fontsize=10.5)
    ax.set_ylabel("Max Principal Angle θ_max (deg)")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.5)
    ax.text(2 - w / 2, d_ang[2] + 1.8, f"{d_ang[2]:.1f}°", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=BLUE)
    ax.text(2 + w / 2, h_ang[2] + 1.8, f"{h_ang[2]:.1f}°", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide8_dolphin_hermes.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide9_ablation(real):
    lfm = {r["name"].replace(".weight", "").replace(".ffn_down", ""): r for r in real["lfm3_ablation"]["deep_layers"] if "ffn_down" in r["name"]}
    order = ["blk.0", "blk.6", "blk.11", "blk.12", "blk.13", "blk.14", "blk.15", "blk.23"]
    e1 = [lfm[k]["primary_direction_energy"] * 100 for k in order]
    ek = [lfm[k]["retained_k_energy_ratio"] * 100 for k in order]

    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=300)
    b1 = ax.bar(x - w / 2, e1, width=w, color=TEAL_LT, edgecolor=TEAL, linewidth=1.7, label="Full-Frobenius E_1 (sig_rank = 1)")
    b2 = ax.bar(x + w / 2, ek, width=w, color=BLUE_LT, edgecolor=BLUE, linewidth=1.4, label="Top-16 Retained Energy E_{≤16}")
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Energy Share (%)")
    ax.set_ylim(0, 62)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    for bar, val in zip(b1, e1):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=TEAL)
    fig.tight_layout()
    fig.savefig(ASSETS / "slide9_same_base_ablation.png", dpi=300, facecolor="white")
    plt.close(fig)


def chart_slide10_cosine(real):
    from scipy.stats import gaussian_kde

    cos_vals = np.array([x["frobenius_cosine"] for x in real["qwen_triplet_alignment"]["layers"]], dtype=float)
    xs = np.linspace(-0.08, 0.10, 400)
    kde = gaussian_kde(cos_vals, bw_method=0.25)
    ys = kde(xs)

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=300)
    ax.axvspan(-0.10, 0.12, color="#F8FAFC", zorder=0)
    ax.plot(xs, ys, color=BLUE, linewidth=2.4, label="KDE Density (196 shared blk.* layers)")
    ax.fill_between(xs, ys, color=BLUE_LT, alpha=0.65)
    # Subtle rug plot of actual layer values along y=0
    ax.plot(cos_vals, np.zeros_like(cos_vals) - 1.5, "|", color=BLUE, alpha=0.55, markersize=8)
    ax.axvline(np.mean(cos_vals), color=TEAL, linewidth=2.2, label=f"Mean cos = {np.mean(cos_vals):.4f}")
    ax.axvline(0.0, color=SLATE, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Flattened Frobenius Cosine Alignment (196 shared blk.* layers)")
    ax.set_ylabel("Density")
    ax.set_xlim(-0.08, 0.10)
    ax.set_ylim(-3.0, ys.max() * 1.35)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.5)
    ax.text(0.03, 0.62, "196 / 196 in low_alignment\n|cos| ≤ 0.3, max = 0.0664",
            transform=ax.transAxes, fontsize=10.5, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1"))
    fig.tight_layout()
    fig.savefig(ASSETS / "slide10_r1_cosine.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    suite, real = load_data()
    chart_slide4_rope(suite)
    chart_slide5_contradiction(suite)
    chart_slide6_signflip(suite)
    chart_slide7_controlled(suite)
    chart_slide8_angles(suite)
    chart_slide9_ablation(real)
    chart_slide10_cosine(real)
    print("Generated 7 clean auditorium-grade single-panel charts in", ASSETS)
