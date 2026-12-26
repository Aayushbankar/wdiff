#!/usr/bin/env python3
"""Vector & High-DPI Figure Generator for WeightDiff (wdiff) v.04.02.

Generates publication- and slide-ready PDF + 300-DPI PNG figures directly
from verified logs in FINAL_REVISION/EXPERIMENTS/corrected_results/,
FINAL_AUDIT/repro_logs/, and archived shallow raw_results/.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.8,
    "ytick.labelsize": 10.8,
    "legend.fontsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "grid.color": "#E5E7EB",
    "grid.linestyle": ":",
    "grid.linewidth": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

PAPER_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PAPER_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR = PAPER_DIR.parent / "raw_results"
REPO_ROOT = PAPER_DIR.parents[2]
CORR_DIR = REPO_ROOT / "FINAL_REVISION" / "EXPERIMENTS" / "corrected_results"
REPRO_DIR = REPO_ROOT / "FINAL_AUDIT" / "repro_logs"

# Restrained palette (pastel fills + crisp darker strokes)
C_BLUE = "#2563EB"
C_SKY_FILL = "#BFDBFE"
C_TEAL = "#0F766E"
C_MINT_FILL = "#A7F3D0"
C_RED = "#B91C1C"
C_CORAL_FILL = "#FECACA"
C_AMBER = "#B45309"
C_AMBER_FILL = "#FDE68A"
C_PURPLE = "#6D28D9"
C_LAV_FILL = "#DDD6FE"
C_GREY = "#475569"
C_GREY_FILL = "#E2E8F0"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUTPUT_DIR / f"{name}.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {name} (.pdf + .png)")


def fig2_rmt_bbp() -> None:
    phase_c = _load_json(REPRO_DIR / "phase_c_results.json")
    bbp = phase_c["exp_10_2_phase_transition"]
    null_total = sum(v["trials"] for v in phase_c["exp_10_1_synthetic_rmt"]["null_shapes"].values())
    null_fp = sum(v["fp_count"] for v in phase_c["exp_10_1_synthetic_rmt"]["null_shapes"].values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.85), gridspec_kw={"width_ratios": [1.12, 1.0]})

    gamma = 0.5
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    s_min, s_max = np.sqrt(lm), np.sqrt(lp)
    s = np.linspace(s_min + 1e-4, s_max - 1e-4, 400)
    lam = s ** 2
    mp_pdf = 2 * s * np.sqrt(np.maximum(0, (lp - lam) * (lam - lm))) / (2 * np.pi * gamma * lam)
    s = np.concatenate([[s_min], s, [s_max]])
    mp_pdf = np.concatenate([[0.0], mp_pdf, [0.0]])

    ax1.fill_between(s, mp_pdf, color=C_SKY_FILL, alpha=0.58, label=r"MP Singular Bulk ($\gamma=0.5$)")
    ax1.plot(s, mp_pdf, color=C_BLUE, lw=1.6)
    ax1.axvline(s_max, color=C_RED, ls="--", lw=1.5, label=r"Closed-Form Edge $s_+$")

    for sx, sy in [(2.05, 0.28), (2.40, 0.42)]:
        ax1.vlines(sx, 0, sy, color=C_TEAL, lw=2.3)
        ax1.plot(sx, sy, "o", color=C_TEAL, ms=6.0)
    ax1.annotate(
        "Outlier Spikes\n(Fallback Detector)",
        xy=(2.40, 0.42),
        xytext=(1.78, 0.63),
        fontsize=10.5,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
    )
    ax1.set_xlim(0.2, 2.65)
    ax1.set_ylim(0, 1.18)
    ax1.set_xlabel(r"Normalized Singular Value $s_i / (\hat{\sigma}\sqrt{\max(m,n)})$")
    ax1.set_ylabel("Spectral Density")
    ax1.set_title("(a) Marčenko–Pastur Bulk & Closed-Form Edge")
    ax1.legend(loc="upper right", frameon=False)
    ax1.grid(True, alpha=0.55)

    curves = bbp["curves"]
    styles = [("r=1", "-o", C_TEAL, "r = 1 (observed)"), ("r=4", "-s", C_BLUE, "r = 4 (observed)"), ("r=16", "-^", C_AMBER, "r = 16 (observed)")]
    for key, marker, col, lbl in styles:
        xs = [pt["scale"] for pt in curves[key]]
        ys = [pt["det_rate"] for pt in curves[key]]
        ax2.plot(xs, ys, marker, color=col, lw=1.7, ms=5.2, label=lbl)

    bbp_thr = float(bbp["bbp_unit_threshold"])
    ax2.axvline(bbp_thr, color=C_RED, ls=":", lw=1.6, label=rf"BBP $\sigma(mn)^{{1/4}}={bbp_thr:.3f}$")
    ax2.axvspan(0.03, bbp_thr, color=C_GREY_FILL, alpha=0.45)
    ax2.text(0.082, 0.54, f"Sub-BBP\n({null_fp}/{null_total} Null)", ha="center", fontsize=10.0, color=C_GREY)
    ax2.set_xlim(0.03, 0.53)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel("Unit-Norm Spike Scale")
    ax2.set_ylabel("Detection Rate (10 trials/point)")
    ax2.set_title(r"(b) Closed-Form BBP Onset ($128\times 256, \sigma=0.01$)")
    ax2.legend(loc="lower right", frameon=False)
    ax2.grid(True, alpha=0.55)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig2_rmt_bbp")


def fig_rmt_heteroscedastic() -> None:
    """Compare closed-form MP, entry_permutation, and sign_flip across 7 regimes + 50-null CPU latency."""
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")
    regimes = suite["null_and_heteroscedastic"]["regimes_40_trials"]
    timing = suite["rope_and_runtime"]["layer_timing_1536x8960"]

    order = [
        ("gauss_iid", "Gauss\ni.i.d."),
        ("laplace_iid", "Laplace\ni.i.d."),
        ("gauss_row_hetero", "Gauss\nRow-Het."),
        ("gauss_col_hetero", "Gauss\nCol-Het."),
        ("gauss_both_hetero", "Gauss\nBoth-Het."),
        ("laplace_row_hetero", "Laplace\nRow-Het."),
        ("laplace_col_hetero", "Laplace\nCol-Het."),
    ]
    labels = [lbl for _, lbl in order]
    cf = [regimes[k]["closed_form_fp"] for k, _ in order]
    ep = [regimes[k]["entry_perm_fp"] for k, _ in order]
    sf = [regimes[k]["sign_flip_fp"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(order))
    w = 0.26
    b1 = ax1.bar(x - w, cf, w, color=C_AMBER_FILL, edgecolor=C_AMBER, lw=0.9, label="Closed-Form MP/TW")
    b2 = ax1.bar(x, ep, w, color=C_CORAL_FILL, edgecolor=C_RED, lw=0.9, label="entry_permutation (K=50)")
    b3 = ax1.bar(x + w, sf, w, color=C_MINT_FILL, edgecolor=C_TEAL, lw=0.9, label="sign_flip default (K=50)")

    for bars, col in [(b1, C_AMBER), (b2, C_RED), (b3, C_TEAL)]:
        for bar in bars:
            h = int(round(bar.get_height()))
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.9,
                str(h),
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold" if col == C_TEAL or h == 40 else "normal",
                color=col,
            )

    ax1.axhline(2.0, color=C_GREY, ls="--", lw=1.1, label=r"Nominal $\alpha=0.05$ (2/40)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 56)
    ax1.set_ylabel("False Positives / 40 Null Trials")
    ax1.set_title(r"(a) Single-Step Max-SV Randomization ($64\times 128$, 7 Regimes)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.6)
    ax1.grid(True, axis="y", alpha=0.55)

    methods = [
        "50× Full SVD\n(Extrap.)",
        "Lanczos\nentry_perm",
        "Lanczos\nsign_flip",
    ]
    times = [
        float(timing["extrapolated_50_full_svd_nulls_s"]),
        float(timing["end_to_end_entry_perm_lanczos_50_s"]),
        float(timing["end_to_end_sign_flip_lanczos_50_s"]),
    ]
    fills = [C_CORAL_FILL, C_SKY_FILL, C_MINT_FILL]
    edges = [C_RED, C_BLUE, C_TEAL]
    bars2 = ax2.bar(methods, times, width=0.52, color=fills, edgecolor=edges, lw=1.0)
    for bar, t, col in zip(bars2, times, edges):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            t + 8.0,
            f"{t:.1f}s",
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=col,
        )
    speedup = times[0] / times[2]
    ax2.annotate(
        f"{speedup:.1f}× faster\n(1 SVD = {timing['single_full_svd_s']:.2f}s)",
        xy=(2, times[2] + 35),
        xytext=(1.05, 195),
        fontsize=10.5,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
    )
    ax2.set_ylim(0, 355)
    ax2.set_ylabel("CPU Wall Time (seconds)")
    ax2.set_title(r"(b) 50-Replicate Runtime ($1536\times 8960$ FFN)")
    ax2.grid(True, axis="y", alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_rmt_heteroscedastic")


def fig3_layerwise_sft() -> None:
    dolphin = _load_json(RAW_DIR / "diff_llama_dolphin_shallow.json")
    hermes = _load_json(RAW_DIR / "diff_llama_hermes_shallow.json")
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")

    def extract_series(data: dict, suffix: str) -> tuple[list[int], list[float]]:
        pts = {}
        pat = re.compile(rf"blk\.(\d+)\.{re.escape(suffix)}$")
        for t in data["tensors"]:
            m = pat.match(t["name"])
            if m:
                pts[int(m.group(1))] = t["metrics"]["relative_frobenius"]
        xs = sorted(pts.keys())
        return xs, [pts[k] for k in xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.7), gridspec_kw={"width_ratios": [1.18, 1.0]})

    x_dq, y_dq = extract_series(dolphin, "attn_q.weight")
    x_hq, y_hq = extract_series(hermes, "attn_q.weight")
    x_dd, y_dd = extract_series(dolphin, "ffn_down.weight")
    x_hd, y_hd = extract_series(hermes, "ffn_down.weight")

    ax1.plot(x_dq, y_dq, "-o", ms=3.5, lw=1.5, color=C_RED, label="Dolphin3.0 attn_q")
    ax1.plot(x_hq, y_hq, "--s", ms=3.2, lw=1.4, color=C_BLUE, label="Hermes-3 attn_q")
    ax1.plot(x_dd, y_dd, "-", lw=1.5, color=C_AMBER, alpha=0.9, label="Dolphin3.0 ffn_down")
    ax1.plot(x_hd, y_hd, ":", lw=1.6, color=C_TEAL, label="Hermes-3 ffn_down")
    ax1.set_xlabel("Transformer Block Index (Llama-3.2-3B)")
    ax1.set_ylabel(r"Relative Frobenius Delta $\Delta F$")
    ax1.set_title(r"(a) Archived Shallow $\Delta F$ Across Depth (Blocks 0–27)")
    ax1.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.8)
    ax1.grid(True, alpha=0.55)

    d_tensors = suite["llama_filtered"]["dolphin3.0"]["tensors"]
    h_tensors = suite["llama_filtered"]["hermes3"]["tensors"]
    labels = ["blk.0\nattn_q", "blk.0\nffn_down", "blk.14\nattn_q", "blk.14\nffn_down", "blk.27\nattn_q", "blk.27\nffn_down"]
    ang_d = [t["max_angle_deg"] for t in d_tensors]
    ang_h = [t["max_angle_deg"] for t in h_tensors]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, ang_d, w, color=C_CORAL_FILL, edgecolor=C_RED, lw=0.9, label="Dolphin3.0 (Uncensor SFT)")
    ax2.bar(x + w / 2, ang_h, w, color=C_SKY_FILL, edgecolor=C_BLUE, lw=0.9, label="Hermes-3 (Chat SFT)")
    ax2.axhline(25.0, color=C_GREY, ls="--", lw=1.2, label=r"Heuristic Cutoff ($25^\circ$)")
    ax2.text(2 - w / 2, ang_d[2] + 1.8, f"{ang_d[2]:.1f}°", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=C_RED)
    ax2.text(2 + w / 2, ang_h[2] + 1.8, f"{ang_h[2]:.1f}°", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10.0)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel(r"Max Principal Angle $\theta_{\max}$ (deg)")
    ax2.set_title("(b) Grassmannian Subspace Rotation (Reproduced)")
    ax2.legend(loc="upper right", frameon=False, fontsize=10.0)
    ax2.grid(True, axis="y", alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_layerwise_sft")


def fig4_ladder_taxonomy() -> None:
    cd = _load_json(CORR_DIR / "real_cross_domain_corrected.json")
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")
    dolphin_sh = _load_json(RAW_DIR / "diff_llama_dolphin_shallow.json")
    hermes_sh = _load_json(RAW_DIR / "diff_llama_hermes_shallow.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]})

    pairs = [
        "LFM3-1.7B\nSame-Base Abl.",
        "Qwen2.5-1.5B\nSame-Base Abl.",
        "Llama→Hermes\nChat SFT (Arch.)",
        "Llama→Dolphin\nUncensor (Arch.)",
        "Qwen2.5 vs. R1\nCross-Checkpoint",
    ]
    df = [
        cd["lfm3_ablation"]["shallow_summary"]["mean_relative_frobenius"],
        cd["qwen_ablation"]["shallow_summary"]["mean_relative_frobenius"],
        hermes_sh["summary"]["mean_frobenius"],
        dolphin_sh["summary"]["mean_frobenius"],
        cd["qwen_distillation"]["shallow_summary"]["mean_relative_frobenius"],
    ]
    cos = [
        cd["lfm3_ablation"]["shallow_summary"]["min_cosine_similarity"],
        cd["qwen_ablation"]["shallow_summary"]["min_cosine_similarity"],
        hermes_sh["summary"]["min_cosine"],
        dolphin_sh["summary"]["min_cosine"],
        cd["qwen_distillation"]["shallow_summary"]["min_cosine_similarity"],
    ]
    fills = [C_MINT_FILL, C_LAV_FILL, C_AMBER_FILL, C_CORAL_FILL, C_SKY_FILL]
    edges = [C_TEAL, C_PURPLE, C_AMBER, C_RED, C_BLUE]

    y = np.arange(len(pairs))
    ax1.barh(y, df, height=0.54, color=fills, edgecolor=edges, lw=0.95)
    for i, (v, c) in enumerate(zip(df, cos)):
        ax1.text(v * 1.15, i, f"ΔF={v:.3f} (cos={c:.3f})", va="center", fontsize=10.2)
    ratio = df[-1] / df[0]
    ax1.annotate(
        f"{ratio:.0f}× range",
        xy=(df[-1], 3.72),
        xytext=(3.4, 1.35),
        fontsize=10.8,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, connectionstyle="arc3,rad=0.22"),
    )
    ax1.set_xscale("log")
    ax1.set_xlim(0.02, 26.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Mean Relative Frobenius Delta $\Delta F$ (log scale)")
    ax1.set_title(rf"(a) Observed Weight-Delta Magnitude ({ratio:.0f}× Ladder)")
    ax1.grid(True, axis="x", alpha=0.55)

    # Corrected sign_flip structural taxonomy distributions from verified JSONs
    t_sources = [
        ("LFM3 Abl.\n(n=10 filt.)", Counter(cd["lfm3_ablation"]["deep_summary"]["taxonomy_distribution"]), 10),
        ("Qwen Abl.\n(n=10 filt.)", Counter(cd["qwen_ablation"]["deep_summary"]["taxonomy_distribution"]), 10),
        ("Qwen vs. R1\n(n=10 filt.)", Counter(cd["qwen_distillation"]["deep_summary"]["taxonomy_distribution"]), 10),
        ("Dolphin SFT\n(n=6 filt.)", Counter(t["badge"] for t in suite["llama_filtered"]["dolphin3.0"]["tensors"]), 6),
        ("Hermes SFT\n(n=6 filt.)", Counter(t["badge"] for t in suite["llama_filtered"]["hermes3"]["tensors"]), 6),
    ]
    badge_specs = [
        ("Rank-1-Dominant Update", "Rank-1-Dominant Update", C_MINT_FILL),
        ("Low-Rank-Dominant Update", "Low-Rank-Dominant Update", C_LAV_FILL),
        ("Distributed Spectral Update", "Distributed Spectral Update", C_SKY_FILL),
        ("No Detected Signal (Selected Null)", "No Detected Signal (Null)", C_AMBER_FILL),
    ]

    t_pairs = [lbl for lbl, _, _ in t_sources]
    pct = np.zeros((len(t_sources), len(badge_specs)), dtype=float)
    for r_idx, (_, cnt, tot) in enumerate(t_sources):
        for c_idx, (full_name, _, _) in enumerate(badge_specs):
            pct[r_idx, c_idx] = 100.0 * cnt.get(full_name, 0) / tot

    left = np.zeros(len(t_pairs))
    for i, (_, short_lbl, col) in enumerate(badge_specs):
        ax2.barh(t_pairs, pct[:, i], left=left, color=col, edgecolor="#333333", lw=0.65, height=0.54, label=short_lbl)
        for j, (v, l) in enumerate(zip(pct[:, i], left)):
            if v >= 9.0:
                ax2.text(l + v / 2, j, f"{v:.0f}%", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#111827")
        left += pct[:, i]
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.set_xlabel("Percentage of Evaluated Layers (%)")
    ax2.set_title("(b) Sign-Flip Randomization Taxonomy (K=50)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=2, frameon=False, fontsize=10.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_ladder_taxonomy")


def fig5_rope_resource() -> None:
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")
    rope = suite["rope_and_runtime"]["rope_controlled"]
    mem = suite["rope_and_runtime"]["smollm2_blk15_memory"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.75), gridspec_kw={"width_ratios": [1.0, 1.25]})

    cfgs = ["No RoPE Parity\n(attn_q)", "RoPE Parity\n(wdiff default)"]
    vals = [float(rope["attn_q_raw_df"]), float(rope["attn_q_fixed_df"])]
    ax1.bar(cfgs, vals, color=[C_CORAL_FILL, C_MINT_FILL], width=0.46, edgecolor=[C_RED, C_TEAL], lw=1.0)
    ax1.text(
        0,
        vals[0] + 0.04,
        f"ΔF = {vals[0]:.6f}\n(cos = {rope['attn_q_raw_cos']:.4f})",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=C_RED,
    )
    ax1.text(
        1,
        0.06,
        f"ΔF = {vals[1]:.1f}\n(cos = {rope['attn_q_fixed_cos']:.4f})",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=C_TEAL,
    )
    ax1.text(
        0.98,
        0.92,
        f"attn_k: {rope['attn_k_raw_df']:.6f} → {rope['attn_k_fixed_df']:.1f}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.7),
    )
    ax1.set_ylim(0, 1.92)
    ax1.set_ylabel(r"Relative Frobenius Delta $\Delta F$")
    ax1.set_title("(a) Controlled Cross-Format RoPE Parity")
    ax1.grid(True, axis="y", alpha=0.55)

    metrics = [
        f"Raw Tensor\n({mem['shape'][0]}×{mem['shape'][1]} f32)",
        "tracemalloc\nPeak Heap",
        "RssAnon\nProcess Peak",
    ]
    mbs = [float(mem["tensor_mb"]), float(mem["tracemalloc_peak_mb"]), float(mem["rss_anon_mb"])]
    m_fills = [C_MINT_FILL, C_SKY_FILL, C_AMBER_FILL]
    m_edges = [C_TEAL, C_BLUE, C_AMBER]
    bars = ax2.barh(metrics, mbs, height=0.48, color=m_fills, edgecolor=m_edges, lw=0.95)
    for bar, v in zip(bars, mbs):
        ax2.text(v + 9, bar.get_y() + bar.get_height() / 2, f"{v:.2f} MB", va="center", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 585)
    ax2.invert_yaxis()
    ax2.set_xlabel("Memory Footprint (MB)")
    ax2.set_title(f"(b) Single-Tensor Memory (SmolLM2-360M, {mem['duration_s']:.2f}s)")
    ax2.grid(True, axis="x", alpha=0.55)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig5_rope_resource")


def fig6_scale_runtime() -> None:
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")
    summary = _load_json(REPRO_DIR / "real_models_summary.json")

    inspect_specs = [
        ("SmolLM2-360M", "SmolLM2", False),
        ("Qwen2.5-1.5B", "Qwen", False),
        ("R1-Distill-1.5B", "Qwen", False),
        ("Qwen3.5-2B", "Qwen", False),
        ("Llama-3.2-3B", "Llama", False),
        ("Dolphin3.0-3B", "Llama", False),
        ("Hermes-3-3B", "Llama", False),
        ("Phi-4-mini", "Phi", False),
        ("Gemma-3-4B", "Gemma", False),
        ("Qwen3.5-4B", "Qwen", False),
        ("Qwen3.5-9B", "Qwen", False),
    ]
    pts = []
    for name, fam, is_arch in inspect_specs:
        d = _load_json(REPRO_DIR / f"inspect_{name}.json")["summary"]
        pts.append((name, fam, d["total_params"] / 1e6, 100.0 * d["outlier_risk_layer_count"] / d["tensor_count"], d["duration_seconds"], is_arch))
    # Archived Llama-3.2-1B (not on disk)
    pts.append(("Llama-3.2-1B*", "Llama", 1240.0, 100.0 * 122 / 147, 57.0, True))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.05), gridspec_kw={"width_ratios": [1.08, 1.0]})

    f_cols = {"SmolLM2": C_TEAL, "Llama": C_RED, "Qwen": C_BLUE, "Phi": C_AMBER, "Gemma": C_PURPLE}
    ax1.axhspan(60, 90, color=C_CORAL_FILL, alpha=0.18)
    for fam in ["SmolLM2", "Llama", "Qwen", "Phi", "Gemma"]:
        sub_r = [p for p in pts if p[1] == fam and not p[5]]
        if sub_r:
            ax1.scatter([p[2] for p in sub_r], [p[3] for p in sub_r], label=fam, color=f_cols[fam], s=64, edgecolors="#222222", lw=0.8, zorder=4)
        sub_a = [p for p in pts if p[1] == fam and p[5]]
        if sub_a:
            ax1.scatter([p[2] for p in sub_a], [p[3] for p in sub_a], label="Llama-1B (Arch.)", facecolors="white", edgecolors=f_cols[fam], s=68, lw=1.6, zorder=5)

    ax1.annotate("Phi-4-mini (83.2%)", (3836.0, 83.2), xytext=(3900, 86.2), fontsize=10.0)
    ax1.annotate("Qwen3.5-9B (70.8%)", (9197.1, 70.8), xytext=(4150, 74.6), fontsize=10.0)
    ax1.text(320, 87.6, "All 12 Q4_K_M models flag POOR (>3 outlier layers)", fontsize=9.9, fontstyle="italic", fontweight="bold", color=C_RED)
    ax1.set_xscale("log")
    ax1.set_xlim(280, 12500)
    ax1.set_ylim(54.0, 91.5)
    ax1.set_xlabel("Model Parameters (Millions, log scale)")
    ax1.set_ylabel("Outlier Layers (%)")
    ax1.set_title("(a) Outlier Layer Saturation (11/12 Reproduced)")
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.4)
    ax1.grid(True, alpha=0.55)

    t_360 = next(p[4] for p in pts if p[0] == "SmolLM2-360M")
    t_1_2b = float(np.mean([p[4] for p in pts if p[0] in ("Qwen2.5-1.5B", "R1-Distill-1.5B", "Qwen3.5-2B")]))
    t_3_4b = float(np.mean([p[4] for p in pts if p[0] in ("Llama-3.2-3B", "Dolphin3.0-3B", "Hermes-3-3B", "Phi-4-mini", "Gemma-3-4B", "Qwen3.5-4B")]))
    t_9b = next(p[4] for p in pts if p[0] == "Qwen3.5-9B")

    deep_1_5b = float(summary["diffs"]["Qwen2.5-1.5B_to_R1-Distill_filt"]["wall_s"])
    deep_3b_corr = float(np.mean([suite["llama_filtered"]["dolphin3.0"]["wall_s"], suite["llama_filtered"]["hermes3"]["wall_s"]]))

    scales = ["360M", "1.5–2B", "3–4B", "9B"]
    inspect = [t_360, t_1_2b, t_3_4b, t_9b]
    shallow = [0, 400.0, 284.0, 0]
    deep = [0, deep_1_5b, deep_3b_corr, 0]

    x = np.arange(len(scales))
    w = 0.26
    b1 = ax2.bar(x - w, inspect, w, label="Inspect (reproduced)", color=C_MINT_FILL, edgecolor=C_TEAL, lw=0.8)
    b2 = ax2.bar(x, shallow, w, label="Shallow Diff (archived)", color=C_CORAL_FILL, edgecolor=C_RED, lw=0.8)
    b3 = ax2.bar(x + w, deep, w, label="Deep+Lens (6 filt.)", color=C_SKY_FILL, edgecolor=C_BLUE, lw=0.8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{int(round(h))}s", ha="center", va="bottom", fontsize=9.8)

    ax2.text(
        0.97,
        0.95,
        "Full 339-tensor 1.5B Deep+Lens:\n>900s CPU timeout",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9.6,
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.7),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales)
    ax2.set_ylim(0, 560)
    ax2.set_xlabel("Model Scale")
    ax2.set_ylabel("Wall Time (seconds)")
    ax2.set_title("(b) CPU Runtime Scaling by Mode")
    ax2.legend(loc="upper left", frameon=False, fontsize=9.8)
    ax2.grid(True, axis="y", alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig6_scale_runtime")


def fig_taxonomy_heatmaps() -> None:
    """2D matrix magnitude heatmaps illustrating the 6 structural heuristic delta patterns."""
    rng = np.random.default_rng(42)
    n = 24
    u = rng.normal(size=(n, 1))
    v = rng.normal(size=(1, n))
    m_unmod = np.zeros((n, n))
    m_sparse = np.where(rng.random((n, n)) > 0.78, rng.normal(size=(n, n)), 0.0)
    m_rank1 = u @ v
    m_noise = 0.28 * rng.normal(size=(n, n))
    u_lr = rng.normal(size=(n, 4))
    v_lr = rng.normal(size=(4, n))
    m_lowrank = (u_lr @ v_lr) / 2.0
    m_dist = rng.normal(size=(n, n))

    mats = [
        ("1. No Sig. Change\n" + r"$(\Delta F < 10^{-6})$", m_unmod),
        ("2. Sparse Delta\n" + r"$(\mathrm{Zeros} \geq 35\%)$", m_sparse),
        ("3. Rank-1-Dom.\n" + r"$(r_{\mathrm{sig}} = 1)$", m_rank1),
        ("4. No Det. Signal\n" + r"$(r_{\mathrm{sig}} = 0,\ \mathrm{Null})$", m_noise),
        ("5. Low-Rank-Dom.\n" + r"$(2 \leq r_{\mathrm{sig}} \leq 64,\ r_s \leq 40)$", m_lowrank),
        ("6. Distributed\n" + r"$(r_{\mathrm{sig}} > 64\ \mathrm{or}\ r_s > 40)$", m_dist),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(12.8, 2.75))
    for ax, (title, mat) in zip(axes, mats):
        vmax = max(np.max(np.abs(mat)), 1.0)
        ax.imshow(np.abs(mat), cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=10.2, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.75)
            sp.set_edgecolor("#333333")
    fig.tight_layout(w_pad=0.9)
    save_fig(fig, "fig_taxonomy_heatmaps")


def fig7_triplet_crossdomain() -> None:
    """Corrected Qwen2.5-1.5B-Instruct vs Abliterated (same-base) & R1-Distill (cross-checkpoint)."""
    cd = _load_json(CORR_DIR / "real_cross_domain_corrected.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [1.10, 1.0]})

    blocks = ["blk.0", "blk.7", "blk.14", "blk.21", "blk.27"]
    abl_map = {r["name"]: r for r in cd["qwen_ablation"]["deep_layers"]}
    dis_map = {r["name"]: r for r in cd["qwen_distillation"]["deep_layers"]}

    abl_e1 = [abl_map[f"{b}.ffn_down.weight"]["primary_direction_energy"] * 100 for b in blocks]
    dis_e1 = [dis_map[f"{b}.ffn_down.weight"]["primary_direction_energy"] * 100 for b in blocks]
    abl_rk = [abl_map[f"{b}.ffn_down.weight"]["signal_rank"] for b in blocks]
    dis_rk = [dis_map[f"{b}.ffn_down.weight"]["signal_rank"] for b in blocks]

    x = np.arange(len(blocks))
    w = 0.37
    b1 = ax1.bar(
        x - w / 2,
        abl_e1,
        w,
        color=C_MINT_FILL,
        edgecolor=C_TEAL,
        lw=0.95,
        label="Same-Base Abliterated (sig_rank = 1)",
    )
    b2 = ax1.bar(
        x + w / 2,
        dis_e1,
        w,
        color=C_SKY_FILL,
        edgecolor=C_BLUE,
        lw=0.95,
        label="Cross-Ckpt. R1-Distill (vs. Instruct)",
    )
    for bar, val, rk in zip(b1, abl_e1, abl_rk):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%\n(r={rk})",
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=C_TEAL,
        )
    for bar, val, rk in zip(b2, dis_e1, dis_rk):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.2f}%\n(r={rk})",
            ha="center",
            va="bottom",
            fontsize=9.4,
            color=C_BLUE,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b}\nffn_down" for b in blocks])
    ax1.set_ylim(0, 74)
    ax1.set_ylabel(r"Full-Spectrum $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ (%)")
    ax1.set_title(r"(a) Full-Frobenius $E_1$ (Same-Base Abl. vs. Cross-Ckpt. R1)")
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.8)
    ax1.grid(True, axis="y", alpha=0.55)

    align = cd["qwen_triplet_alignment"]
    cos_vals = [row["frobenius_cosine"] for row in align["layers"]]
    mean_cos = float(align["mean_frobenius_cosine"])
    max_abs_cos = float(align["max_abs_frobenius_cosine"])
    n_low = align["alignment_quality_counts"].get("low_alignment", len(cos_vals))

    ax2.axvspan(-0.3, 0.3, color=C_MINT_FILL, alpha=0.22, label=r"Low-alignment band ($|\cos| \leq 0.3$)")
    ax2.hist(cos_vals, bins=18, color=C_LAV_FILL, edgecolor=C_PURPLE, lw=0.85, zorder=3)
    ax2.axvline(0.0, color=C_GREY, ls="--", lw=1.0)
    ax2.axvline(mean_cos, color=C_RED, ls="-", lw=1.4, label=f"Mean cos = {mean_cos:.4f}")
    ax2.text(
        0.03,
        0.96,
        f"{n_low}/{len(cos_vals)} blk.* layers: low_alignment\n"
        f"max |cos| = {max_abs_cos:.4f}\n"
        f"Pearson r = {align['mean_pearson_corr']:.4f}\n"
        "Flattened cosine ≠ subspace orthogonality",
        transform=ax2.transAxes,
        fontsize=9.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
    )
    ax2.set_xlim(-0.12, 0.13)
    ax2.set_ylim(0, 126)
    ax2.set_xlabel(r"Flattened Frobenius Cosine $\cos(\Delta W_{\mathrm{Ablit}}, \Delta W_{\mathrm{R1}})$")
    ax2.set_ylabel("Layer Count")
    ax2.set_title("(b) 196-Layer Cross-Checkpoint Cosine Alignment")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.65), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.3)
    ax2.grid(True, alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig7_triplet_crossdomain")


def fig_synthetic_recovery_and_ablation() -> None:
    """Controlled 5/6-class recovery on SmolLM2-360M + Full-Frobenius E1 & sign_flip ablation profile."""
    suite = _load_json(CORR_DIR / "corrected_suite_results.json")
    cd = _load_json(CORR_DIR / "real_cross_domain_corrected.json")

    sm = suite["smollm2_injection_triage"]
    s5 = sm["suite_5class"]
    s6 = sm["suite_6class"]
    r4 = suite["null_and_heteroscedastic"]["rank4_laplace_20_trials"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.25), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Panel (a): Controlled synthetic recovery with 95% exact binomial CI
    suites = ["5-Class\nSmolLM2\n(29/30)", "6-Class\nSmolLM2\n(35/36)", "Rank-4 +\nLaplace\n(20/20)"]
    accs = [s5["accuracy"] * 100.0, s6["accuracy"] * 100.0, 100.0 * r4["sign_flip_exact"] / 20.0]
    lo_errs = [
        accs[0] - s5["ci95"][0] * 100.0,
        accs[1] - s6["ci95"][0] * 100.0,
        accs[2] - r4["sign_flip_ci95"][0] * 100.0,
    ]
    hi_errs = [
        s5["ci95"][1] * 100.0 - accs[0],
        s6["ci95"][1] * 100.0 - accs[1],
        r4["sign_flip_ci95"][1] * 100.0 - accs[2],
    ]
    fills = [C_SKY_FILL, C_LAV_FILL, C_MINT_FILL]
    edges = [C_BLUE, C_PURPLE, C_TEAL]
    bars = ax1.bar(
        suites,
        accs,
        width=0.50,
        color=fills,
        edgecolor=edges,
        lw=1.0,
        yerr=[lo_errs, hi_errs],
        capsize=5,
        error_kw=dict(ecolor="#334155", lw=1.2, zorder=4),
    )
    for bar, acc, hi_e, col in zip(bars, accs, hi_errs, edges):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            acc + hi_e + 1.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.8,
            fontweight="bold",
            color=col,
        )
    ax1.text(
        0.50,
        0.06,
        f"1/6 noise → Rank-1 (mean rank err = {sm['mean_rank_error_5class']:.4f})  |  Triage Recall@3/6/12 = {sm['triage_recall']['recall@3']:.1f}",
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )
    ax1.set_ylim(60, 111)
    ax1.set_ylabel("Recovery Accuracy (%, 95% Clopper–Pearson CI)")
    ax1.set_title("(a) Controlled Synthetic Recovery (SmolLM2 & Laplace)")
    ax1.grid(True, axis="y", alpha=0.55)

    # Panel (b): Same-Base LFM3-1.7B Ablation ffn_down Full-Frobenius E1 & r_s (sign_flip r=1 across all 8)
    lfm3_ffn = [r for r in cd["lfm3_ablation"]["deep_layers"] if "ffn_down" in r["name"]]
    # Sort by block index
    lfm3_ffn.sort(key=lambda r: int(r["name"].split(".")[1]))
    x_lbls = [f"blk.{r['name'].split('.')[1]}" for r in lfm3_ffn]
    e1_full = [r["primary_direction_energy"] * 100.0 for r in lfm3_ffn]
    ret_k = [r["retained_k_energy_ratio"] * 100.0 for r in lfm3_ffn]
    rs_vals = [r["stable_rank"] for r in lfm3_ffn]

    x2 = np.arange(len(x_lbls))
    w2 = 0.37
    ax2.bar(x2 - w2 / 2, e1_full, w2, color=C_MINT_FILL, edgecolor=C_TEAL, lw=0.95, label=r"Full-Frobenius $E_1$ (sig_rank=1)")
    ax2.bar(x2 + w2 / 2, ret_k, w2, color=C_AMBER_FILL, edgecolor=C_AMBER, lw=0.95, label=r"Top-16 Retained Energy ($E_{\leq 16}$)")
    for xi, e1v, rkv, rsv in zip(x2, e1_full, ret_k, rs_vals):
        top_y = max(e1v, rkv) + 1.4
        ax2.text(xi, top_y, f"{e1v:.1f}%\n($r_s$={rsv:.1f})", ha="center", va="bottom", fontsize=9.2, color=C_TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(x_lbls)
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("Frobenius Energy Share (%)")
    ax2.set_title("(b) LFM3-1.7B Same-Base Ablation (ffn_down, sign_flip)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.8)
    ax2.grid(True, axis="y", alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_synthetic_recovery_and_ablation")


if __name__ == "__main__":
    fig2_rmt_bbp()
    fig_rmt_heteroscedastic()
    fig3_layerwise_sft()
    fig4_ladder_taxonomy()
    fig5_rope_resource()
    fig6_scale_runtime()
    fig7_triplet_crossdomain()
    fig_taxonomy_heatmaps()
    fig_synthetic_recovery_and_ablation()
    print("All corrected figures generated.")
