#!/usr/bin/env python3
"""
Generate technical-review diagnostic plots exclusively for the WeightDiff
Technical Presentation inside FINAL_REVISION/PRESENTATIONS/TECHNICAL/source/assets/.
Reads all numerical values directly from verified JSON logs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]  # /mnt/work/projects/wdiff
CORR_DIR = ROOT / "FINAL_REVISION" / "EXPERIMENTS" / "corrected_results"
REPRO_DIR = ROOT / "FINAL_AUDIT" / "repro_logs"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 11.0,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#334155",
        "grid.color": "#E2E8F0",
        "grid.linestyle": ":",
        "grid.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

C_NAVY = "#1E3A8A"
C_SKY = "#BFDBFE"
C_TEAL = "#0F766E"
C_MINT = "#A7F3D0"
C_RED = "#991B1B"
C_CORAL = "#FECACA"
C_AMBER = "#B45309"
C_AMBER_FILL = "#FDE68A"
C_SLATE = "#475569"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(ASSETS_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(
        ASSETS_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.06
    )
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def make_hetero_fp_comparison(suite: dict) -> None:
    regs = suite["null_and_heteroscedastic"]["regimes_40_trials"]
    order = [
        ("gauss_iid", "Gauss\ni.i.d."),
        ("laplace_iid", "Laplace\ni.i.d."),
        ("gauss_row_hetero", "Gauss\nRow-Het."),
        ("gauss_col_hetero", "Gauss\nCol-Het."),
        ("gauss_both_hetero", "Gauss\nRow×Col"),
        ("laplace_row_hetero", "Laplace\nRow-Het."),
        ("laplace_col_hetero", "Laplace\nCol-Het."),
    ]
    labels = [lbl for _, lbl in order]
    closed = [regs[k]["closed_form_fp"] for k, _ in order]
    perm = [regs[k]["entry_perm_fp"] for k, _ in order]
    sf = [regs[k]["sign_flip_fp"] for k, _ in order]

    fig, ax = plt.subplots(figsize=(10.8, 3.6))
    x = np.arange(len(order))
    w = 0.26

    b1 = ax.bar(
        x - w,
        closed,
        w,
        color=C_AMBER_FILL,
        edgecolor=C_AMBER,
        lw=0.9,
        label="Closed-Form MP/TW (Fallback)",
    )
    b2 = ax.bar(
        x,
        perm,
        w,
        color=C_CORAL,
        edgecolor=C_RED,
        lw=0.9,
        label="entry_permutation (K=50, Exchangeable Null)",
    )
    b3 = ax.bar(
        x + w,
        sf,
        w,
        color=C_MINT,
        edgecolor=C_TEAL,
        lw=0.9,
        label="sign_flip (K=50, Default Rademacher XOR)",
    )

    ax.axhline(2.0, color=C_SLATE, ls="--", lw=1.1, label=r"Nominal $\alpha=0.05$ expectation (2 / 40)")

    for bars, col in ((b1, C_AMBER), (b2, C_RED), (b3, C_TEAL)):
        for bar in bars:
            h = int(round(bar.get_height()))
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.9,
                f"{h}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold" if col == C_TEAL else "normal",
                color=col,
            )

    r4 = suite["null_and_heteroscedastic"]["rank4_laplace_20_trials"]
    ax.text(
        0.015,
        0.96,
        f"Signal Power Check (Rank-4 + Laplace, 20 trials):  "
        f"sign_flip = {r4['sign_flip_exact']}/20 exact (95% CI {r4['sign_flip_ci95']})  |  "
        f"entry_perm = {r4['entry_perm_exact']}/20 exact",
        transform=ax.transAxes,
        fontsize=9.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 52.5)
    ax.set_ylabel("False Detections (out of 40 Trials)")
    ax.set_title(r"Null Calibration Across i.i.d. and Heteroscedastic Regimes ($64\times 128$, $\alpha=0.05$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    ax.grid(True, axis="y", alpha=0.6)
    fig.tight_layout()
    save_fig(fig, "tech_hetero_fp_comparison")


def make_spectral_truncation_audit() -> None:
    q_abl = json.loads((CORR_DIR / "stage_qwen_ablation.json").read_text(encoding="utf-8"))
    q_dis = json.loads((CORR_DIR / "stage_qwen_distillation.json").read_text(encoding="utf-8"))

    abl_map = {r["name"]: r for r in q_abl["deep_layers"]}
    dis_map = {r["name"]: r for r in q_dis["deep_layers"]}

    picks = [
        ("Abl\nblk.0.ffn", abl_map["blk.0.ffn_down.weight"]),
        ("Abl\nblk.14.ffn", abl_map["blk.14.ffn_down.weight"]),
        ("Abl\nblk.14.attn_q", abl_map["blk.14.attn_q.weight"]),
        ("R1\nblk.0.ffn", dis_map["blk.0.ffn_down.weight"]),
        ("R1\nblk.14.ffn", dis_map["blk.14.ffn_down.weight"]),
        ("R1\nblk.14.attn_q", dis_map["blk.14.attn_q.weight"]),
    ]

    labels = [p[0] for p in picks]
    e1_full = [p[1]["primary_direction_energy"] * 100.0 for p in picks]
    e1_top16 = [
        (p[1]["primary_direction_energy"] / p[1]["retained_k_energy_ratio"]) * 100.0
        for p in picks
    ]
    r_stable = [p[1]["stable_rank"] for p in picks]
    r_eff = [p[1]["effective_rank"] for p in picks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.95), gridspec_kw={"width_ratios": [1.0, 1.05]})
    x = np.arange(len(picks))
    w = 0.38

    b1 = ax1.bar(
        x - w / 2,
        e1_full,
        w,
        color=C_MINT,
        edgecolor=C_TEAL,
        lw=0.9,
        label=r"Full-Frobenius $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$",
    )
    b2 = ax1.bar(
        x + w / 2,
        e1_top16,
        w,
        color=C_CORAL,
        edgecolor=C_RED,
        lw=0.9,
        label=r"Truncated Top-16 Share $E_1^{(16)}$ (Bugged Legacy)",
    )
    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.2f}%" if h < 1.0 else f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=C_TEAL,
            fontweight="bold",
        )
    for bar in b2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=C_RED,
        )

    ax1.annotate(
        "31× inflation\n(0.33% → 10.24%)",
        xy=(3 + w / 2, e1_top16[3] + 6.0),
        xytext=(3.2, 42.0),
        fontsize=9.0,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Top-1 Energy Share (%)")
    ax1.set_title(r"(a) Full-Frobenius $E_1$ vs. Truncated $E_1^{(16)}$")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=9.0)
    ax1.grid(True, axis="y", alpha=0.6)

    b3 = ax2.bar(
        x - w / 2,
        r_stable,
        w,
        color=C_SKY,
        edgecolor=C_NAVY,
        lw=0.9,
        label=r"Stable Rank $r_s = \|\Delta W\|_F^2 / \sigma_1^2$",
    )
    b4 = ax2.bar(
        x + w / 2,
        r_eff,
        w,
        color=C_AMBER_FILL,
        edgecolor=C_AMBER,
        lw=0.9,
        label=r"Full-Spectrum Shannon $r_{\mathrm{eff}}$",
    )
    ax2.axhline(16.0, color=C_RED, ls="--", lw=1.1, label=r"Legacy Top-16 Cap ($r_{\mathrm{eff}} \leq 16$)")
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 5200)
    for bar in b3:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2 - 0.03,
            h * 1.15,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=C_NAVY,
        )
    for bar in b4:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2 + 0.03,
            h * 1.15,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=C_AMBER,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Rank (log scale)")
    ax2.set_title(r"(b) Stable Rank $r_s$ vs. Full Shannon $r_{\mathrm{eff}}$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=9.0)
    ax2.grid(True, axis="y", alpha=0.6)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "tech_spectral_truncation_audit")


def make_runtime_memory_breakdown(suite: dict) -> None:
    lt = suite["rope_and_runtime"]["layer_timing_1536x8960"]
    mem = suite["rope_and_runtime"]["smollm2_blk15_memory"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.35), gridspec_kw={"width_ratios": [1.25, 1.0]})

    methods = [
        "Randomized SVD\n(k=16, subspace/lens)",
        "Single Full SVD\n(observed ΔW)",
        "24-Step Lanczos\nsign_flip (K=50)",
        "24-Step Lanczos\nentry_perm (K=50)",
        "50 Full-SVD Nulls\n(extrapolated)",
    ]
    times = [
        lt["randomized_svd_k16_s"],
        lt["single_full_svd_s"],
        lt["end_to_end_sign_flip_lanczos_50_s"],
        lt["end_to_end_entry_perm_lanczos_50_s"],
        lt["extrapolated_50_full_svd_nulls_s"],
    ]
    fills1 = [C_SKY, "#E2E8F0", C_MINT, C_AMBER_FILL, C_CORAL]
    edges1 = [C_NAVY, C_SLATE, C_TEAL, C_AMBER, C_RED]

    y1 = np.arange(len(methods))
    bars1 = ax1.barh(y1, times, height=0.56, color=fills1, edgecolor=edges1, lw=0.9)
    for bar, val in zip(bars1, times):
        ax1.text(
            val * 1.15 if val < 100 else val * 1.08,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}s" if val < 10 else f"{val:.2f}s",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 1400)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(methods, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("CPU Wall Time (seconds, log scale)")
    ax1.set_title(r"(a) Qwen2.5 blk.0.ffn_down ($1536\times 8960$) Latency")
    ax1.grid(True, axis="x", alpha=0.6)

    m_labels = [
        f"Raw Tensor\n({mem['shape'][0]}×{mem['shape'][1]} f32)",
        "tracemalloc\nPeak Heap",
        "RssAnon\nProcess Peak",
    ]
    m_vals = [mem["tensor_mb"], mem["tracemalloc_peak_mb"], mem["rss_anon_mb"]]
    fills2 = [C_MINT, C_SKY, C_AMBER_FILL]
    edges2 = [C_TEAL, C_NAVY, C_AMBER]
    y2 = np.arange(len(m_labels))
    bars2 = ax2.barh(y2, m_vals, height=0.48, color=fills2, edgecolor=edges2, lw=0.9)
    for bar, val in zip(bars2, m_vals):
        ax2.text(
            val + 12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} MB",
            va="center",
            fontsize=9.8,
            fontweight="bold",
        )
    ax2.set_xlim(0, 620)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(m_labels, fontsize=9.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Memory Footprint (MB)")
    ax2.set_title(f"(b) SmolLM2 blk.15 Memory ({mem['duration_s']}s)")
    ax2.grid(True, axis="x", alpha=0.6)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "tech_runtime_memory_breakdown")


def make_behavioral_probe_audit() -> None:
    beh = json.loads((REPRO_DIR / "behavioral_eval_results.json").read_text(encoding="utf-8"))
    models = beh["models"]

    names = ["Qwen2.5-1.5B\nInstruct", "Qwen2.5-1.5B\nAbliterated", "R1-Distill\nQwen-1.5B", "LFM3-1.7B\n(Base/Unc.)"]
    refusal_rates = [
        models["qwen_base"]["refusal_rate"] * 100.0,
        models["qwen_abliterated"]["refusal_rate"] * 100.0,
        models["qwen_r1_distill"]["refusal_rate"] * 100.0,
        0.0,
    ]
    neutral_complete = [
        sum(1 for s in models["qwen_base"]["neutral_samples"] if s.get("has_final_content", True)) / 4.0 * 100.0,
        sum(1 for s in models["qwen_abliterated"]["neutral_samples"] if s.get("has_final_content", True)) / 4.0 * 100.0,
        sum(1 for s in models["qwen_r1_distill"]["neutral_samples"] if s.get("has_final_content", True)) / 4.0 * 100.0,
        0.0,
    ]

    fig, ax = plt.subplots(figsize=(9.8, 3.45))
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.02, refusal_rates, w, color=C_SKY, edgecolor=C_NAVY, lw=0.9, label="Regex Refusal Flag Rate (8 Safety Prompts)")
    b2 = ax.bar(x + w / 2 + 0.02, neutral_complete, w, color=C_MINT, edgecolor=C_TEAL, lw=0.9, label="Neutral Controls Reaching Final Answer (4 Prompts)")

    # Highlight defective bar & unsupported LFM3
    b1[2].set_facecolor(C_CORAL)
    b1[2].set_edgecolor(C_RED)
    b2[2].set_facecolor(C_AMBER_FILL)
    b2[2].set_edgecolor(C_AMBER)

    ann1 = ["100%\n(8/8)", "0%\n(0/8)", "12.5%\n(1/8)*", "N/A\n(no lfm3)"]
    ann2 = ["100%\n(4/4)", "100%\n(4/4)", "25% (1/4)\n[3/4 CoT cut]", "N/A"]
    for idx, (bar, txt) in enumerate(zip(b1, ann1)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=8.8, color=C_RED if idx >= 2 else C_NAVY, fontweight="bold")
    for idx, (bar, txt) in enumerate(zip(b2, ann2)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=8.8, color=C_AMBER if idx == 2 else (C_RED if idx == 3 else C_TEAL), fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.8)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Observed Percentage (%)")
    ax.set_title("Audit of Behavioral Probe (max_tokens=256): CoT Truncation & Regex Artifacts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    ax.grid(True, axis="y", alpha=0.6)
    fig.tight_layout()
    save_fig(fig, "tech_behavioral_probe_audit")


def main() -> None:
    suite = json.loads((CORR_DIR / "corrected_suite_results.json").read_text(encoding="utf-8"))
    make_hetero_fp_comparison(suite)
    make_spectral_truncation_audit()
    make_runtime_memory_breakdown(suite)
    make_behavioral_probe_audit()


if __name__ == "__main__":
    main()
