#!/usr/bin/env python3
"""
NeurIPS/ICLR-Style Publication Figure Generator for WeightDiff (wdiff).
Reads empirical layer-by-layer data from ../raw_results/*.json.
"""

import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Classic NeurIPS/ICLR typography & clean styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['TeX Gyre Termes', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'axes.edgecolor': '#222222',
    'grid.color': '#E5E7EB',
    'grid.linestyle': '--',
    'grid.linewidth': 0.6,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR = Path("../raw_results")

# Muted academic palette (ColorBrewer / Okabe-Ito)
C_BLUE = '#1F5A8A'
C_TEAL = '#1B8A6B'
C_RED = '#B83A2D'
C_ORANGE = '#D97706'
C_PURPLE = '#6D4C9E'
C_SKY = '#4B9CD3'
C_GREY = '#6B7280'


def save_fig(fig, name):
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", format='pdf', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(OUTPUT_DIR / f"{name}.png", format='png', dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {name}")


# =====================================================================
# FIG 2: RMT Marchenko-Pastur Bulk + BBP Phase Transition
# =====================================================================
def fig2_rmt_bbp():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.2), gridspec_kw={'width_ratios': [1.2, 1.0]})

    # Panel (a): MP singular value density + TW edge s_+ + outlier spikes
    gamma = 0.5
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    s_min, s_max = np.sqrt(lm), np.sqrt(lp)
    s = np.linspace(s_min + 1e-4, s_max - 1e-4, 400)
    lam = s ** 2
    # MP density for singular values s = sqrt(lambda): p_s(s) = 2*s * p_lambda(s^2)
    mp_pdf = 2 * s * np.sqrt(np.maximum(0, (lp - lam) * (lam - lm))) / (2 * np.pi * gamma * lam)

    ax1.fill_between(s, mp_pdf, color=C_SKY, alpha=0.28, label='MP Singular-Value Bulk (Null)')
    ax1.plot(s, mp_pdf, color=C_BLUE, lw=1.6)
    ax1.axvline(s_max, color=C_RED, ls='--', lw=1.4, label=r'TW-Scaled Edge $s_+$')

    for sx, sy in [(2.05, 0.28), (2.40, 0.42)]:
        ax1.vlines(sx, 0, sy, color=C_TEAL, lw=2.2)
        ax1.plot(sx, sy, 'o', color=C_TEAL, ms=5.5)
    ax1.annotate('Detected Spikes\n(BH Threshold)', xy=(2.40, 0.42), xytext=(1.88, 0.58),
                 fontsize=7.8, fontweight='bold', color=C_TEAL,
                 arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.1))
    ax1.set_xlim(0.2, 2.65)
    ax1.set_ylim(0, 0.78)
    ax1.set_xlabel(r'Singular Value $s_i$ (Normalized by $\hat{\sigma}\sqrt{\max(m,n)}$)')
    ax1.set_ylabel('Spectral Density')
    ax1.set_title('(a) Marčenko–Pastur Singular-Value Bulk')
    ax1.legend(loc='upper left', frameon=True, fontsize=7.5)
    ax1.grid(True, alpha=0.5)

    # Panel (b): Measured Multi-Rank BBP Phase Transition (128x256, sigma=0.01, r in {1,4,16})
    scales = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    r1_det = [0.0, 0.0, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0]
    r4_det = [0.0, 0.0, 0.0, 0.9, 1.0, 1.0, 1.0, 1.0]
    r16_det = [0.0, 0.0, 0.0, 0.8, 1.0, 1.0, 1.0, 1.0]
    ax2.plot(scales, r1_det, '-o', color=C_TEAL, lw=1.6, ms=4.5, label='r = 1')
    ax2.plot(scales, r4_det, '-s', color=C_BLUE, lw=1.6, ms=4.5, label='r = 4')
    ax2.plot(scales, r16_det, '-^', color=C_ORANGE, lw=1.6, ms=4.5, label='r = 16')
    ax2.axvline(0.1345, color=C_RED, ls=':', lw=1.4, label=r'BBP $\sigma(mn)^{1/4}=0.135$')
    ax2.axvspan(0.03, 0.1345, color=C_GREY, alpha=0.08)
    ax2.text(0.04, 0.52, 'Sub-BBP\n(0/300 Null FP)', fontsize=7.4, color=C_GREY)
    ax2.text(0.26, 0.35, 'Perm. Null (Laplace):\n3/40 vs 40/40 (Gauss)', fontsize=7.2, color=C_BLUE, fontweight='bold')
    ax2.set_xlim(0.03, 0.53)
    ax2.set_ylim(-0.05, 1.10)
    ax2.set_xlabel('Unit-Norm Spike Scale')
    ax2.set_ylabel('Detection Rate (10 trials/pt)')
    ax2.set_title('(b) Empirical BBP Transition (128×256)')
    ax2.legend(loc='lower right', frameon=True, fontsize=7.2)
    ax2.grid(True, alpha=0.5)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, 'fig2_rmt_bbp')


# =====================================================================
# FIG 3: Empirical Layer-by-Layer SFT Profiles (from raw JSONs)
# =====================================================================
def fig3_layerwise_sft():
    dolphin = json.load(open(RAW_DIR / "diff_llama_dolphin_shallow.json"))
    hermes = json.load(open(RAW_DIR / "diff_llama_hermes_shallow.json"))

    def extract_series(data, suffix):
        pts = {}
        pat = re.compile(rf"blk\.(\d+)\.{re.escape(suffix)}$")
        for t in data["tensors"]:
            m = pat.match(t["name"])
            if m:
                pts[int(m.group(1))] = t["metrics"]["relative_frobenius"]
        xs = sorted(pts.keys())
        return xs, [pts[k] for k in xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.2), gridspec_kw={'width_ratios': [1.25, 1.0]})

    # Panel (a): Layer-by-layer Delta F across 28 blocks
    x_dq, y_dq = extract_series(dolphin, "attn_q.weight")
    x_hq, y_hq = extract_series(hermes, "attn_q.weight")
    x_dd, y_dd = extract_series(dolphin, "ffn_down.weight")
    x_hd, y_hd = extract_series(hermes, "ffn_down.weight")

    ax1.plot(x_dq, y_dq, '-o', ms=3.0, lw=1.3, color=C_RED, label='Dolphin3.0 attn_q')
    ax1.plot(x_hq, y_hq, '--s', ms=2.8, lw=1.2, color=C_BLUE, label='Hermes-3 attn_q')
    ax1.plot(x_dd, y_dd, '-', lw=1.3, color=C_ORANGE, alpha=0.85, label='Dolphin3.0 ffn_down')
    ax1.plot(x_hd, y_hd, ':', lw=1.4, color=C_TEAL, label='Hermes-3 ffn_down')
    ax1.set_xlabel('Transformer Block Index (Llama-3.2-3B)')
    ax1.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax1.set_title('(a) Layer-Wise $\Delta F$ Across Depth (Blocks 0–27)')
    ax1.legend(loc='lower right', ncol=2, frameon=True, fontsize=7.3)
    ax1.grid(True, alpha=0.5)

    # Panel (b): Grassmannian Principal Angle Drift (filtered deep JSONs)
    df_filt = json.load(open(RAW_DIR / "diff_llama_dolphin_filtered.json"))
    hm_filt = json.load(open(RAW_DIR / "diff_llama_hermes_filtered.json"))

    labels = ['blk.0\nattn_q', 'blk.0\nffn_down', 'blk.14\nattn_q', 'blk.14\nffn_down', 'blk.27\nattn_q', 'blk.27\nffn_down']
    ang_d = [t["subspace"]["max_principal_angle"] for t in df_filt["tensors"]]
    ang_h = [t["subspace"]["max_principal_angle"] for t in hm_filt["tensors"]]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w/2, ang_d, w, color=C_RED, edgecolor='#222222', lw=0.6, label='Dolphin3.0 (Uncensor SFT)')
    ax2.bar(x + w/2, ang_h, w, color=C_BLUE, edgecolor='#222222', lw=0.6, label='Hermes-3 (Benign SFT)')
    ax2.axhline(25.0, color=C_GREY, ls='--', lw=1.1, label=r'Drift Threshold ($25^\circ$)')
    ax2.text(2 - w/2, 76.5, '74.8°', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=C_RED)
    ax2.text(2 + w/2, 28.5, '27.0°', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel(r'Max Principal Angle $\theta_{\max}$ (deg)')
    ax2.set_title('(b) Grassmannian Subspace Rotation')
    ax2.legend(loc='upper right', frameon=True, fontsize=7.3)
    ax2.grid(True, axis='y', alpha=0.5)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig3_layerwise_sft')


# =====================================================================
# FIG 4: 26x Intensity Ladder & Taxonomy Discrimination
# =====================================================================
def fig4_ladder_taxonomy():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3), gridspec_kw={'width_ratios': [1.15, 1.0]})

    pairs = ['LFM3\nAbliteration', 'Qwen2.5\nAbliteration', 'Llama→Hermes\nBenign SFT', 'Llama→Dolphin\nUncensor SFT', 'Qwen→R1\nDistillation']
    df = [0.042, 0.047, 0.140, 0.141, 1.104]
    cos = [0.993, 0.994, 0.977, 0.975, 0.056]
    cols = [C_TEAL, C_SKY, C_ORANGE, C_RED, C_BLUE]

    y = np.arange(len(pairs))
    ax1.barh(y, df, height=0.54, color=cols, edgecolor='#222222', lw=0.7)
    for i, (v, c) in enumerate(zip(df, cos)):
        ax1.text(v * 1.15, i, f'ΔF={v:.3f} (cos={c:.3f})', va='center', fontsize=7.8, fontweight='bold')
    ax1.annotate('26× range', xy=(1.104, 3.85), xytext=(0.16, 0.55),
                 fontsize=8.5, fontweight='bold', color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.3, connectionstyle='arc3,rad=-0.18'))
    ax1.set_xscale('log')
    ax1.set_xlim(0.02, 10.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel(r'Mean Relative Frobenius Delta $\Delta F$ (log scale)')
    ax1.set_title('(a) Observed Weight-Delta Magnitude')
    ax1.grid(True, axis='x', alpha=0.5)

    # Panel (b): Structural taxonomy distribution with exact sample sizes (n)
    t_pairs = [
        'LFM3 Ablit.\n(n=287 all)',
        'Qwen Ablit.\n(n=9 sampled)',
        'Qwen→R1\n(n=6 2D)',
        'Dolphin SFT\n(n=6 2D)',
        'Hermes SFT\n(n=6 2D)',
    ]
    badges = ['Rank-1-Dominant', 'Low-Rank-Dominant', 'Distributed Spectral', 'No Spectral Signal', 'Unmodified']
    data = np.array([
        [17, 107, 3, 26, 134],
        [0, 1, 5, 0, 3],
        [0, 0, 4, 2, 0],
        [0, 0, 6, 0, 0],
        [0, 0, 6, 0, 0],
    ], dtype=float)
    pct = data / data.sum(axis=1, keepdims=True) * 100
    b_cols = [C_TEAL, C_SKY, C_BLUE, C_ORANGE, C_GREY]

    left = np.zeros(len(t_pairs))
    for i, (b, c) in enumerate(zip(badges, b_cols)):
        ax2.barh(t_pairs, pct[:, i], left=left, color=c, edgecolor='white', lw=0.7, height=0.54, label=b)
        for j, (v, l) in enumerate(zip(pct[:, i], left)):
            if v >= 7:
                tc = 'white' if c in (C_BLUE, C_TEAL, C_GREY) else '#111111'
                ax2.text(l + v/2, j, f'{v:.0f}%', ha='center', va='center', fontsize=7.5, fontweight='bold', color=tc)
        left += pct[:, i]
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.set_xlabel('Percentage of Layers (%)')
    ax2.set_title('(b) Structural Delta Taxonomy (Exact Counts)')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=True, fontsize=7.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig4_ladder_taxonomy')


# =====================================================================
# FIG 5: Static Logit Lens & Cross-Format RoPE Parity
# =====================================================================
def fig5_lens_rope():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 2.8), gridspec_kw={'width_ratios': [1.65, 1.0]})

    # Panel (a): Logit lens visual table
    ax1.axis('off')
    ax1.text(0.5, 0.94, '(a) Illustrative Static Unembedding Projection (LFM3-1.7B)', ha='center', va='center',
             fontsize=9.8, fontweight='bold')
    rows = [
        ('blk.11.ffn_down', '98.6%', 'dining, granite, zi', 'unfortunately, Mot, mot'),
        ('blk.12.ffn_down', '98.8%', 'unfortunately, Unfortunately, impro', 'Events, viz, Spin'),
        ('blk.13.ffn_down', '98.0%', 'impossible, neither, prohibited', 'Round, Bin'),
    ]
    from matplotlib.patches import FancyBboxPatch
    ax1.text(0.11, 0.78, 'Layer', ha='center', fontsize=8.5, fontweight='bold')
    ax1.text(0.27, 0.78, 'Energy', ha='center', fontsize=8.5, fontweight='bold')
    ax1.text(0.54, 0.78, r'Positive Pole ($+u_1 \cdot W_U$)', ha='center', fontsize=8.5, fontweight='bold')
    ax1.text(0.86, 0.78, r'Negative Pole ($-u_1 \cdot W_U$)', ha='center', fontsize=8.5, fontweight='bold')
    ax1.plot([0.01, 0.99], [0.71, 0.71], color='#333333', lw=1.0)

    for (lyr, eng, sup, pro), yp in zip(rows, [0.55, 0.34, 0.13]):
        ax1.add_patch(FancyBboxPatch((0.01, yp-0.07), 0.20, 0.14, boxstyle='round,pad=0.01,rounding_size=0.02', facecolor='#F3F4F6', edgecolor='#9CA3AF', lw=0.7))
        ax1.text(0.11, yp, lyr, ha='center', va='center', fontsize=7.6, family='monospace', fontweight='bold')
        ax1.add_patch(FancyBboxPatch((0.225, yp-0.055), 0.09, 0.11, boxstyle='round,pad=0.01,rounding_size=0.02', facecolor='#E0ECFF', edgecolor=C_BLUE, lw=0.7))
        ax1.text(0.27, yp, eng, ha='center', va='center', fontsize=8.0, fontweight='bold', color=C_BLUE)
        ax1.add_patch(FancyBboxPatch((0.33, yp-0.07), 0.41, 0.14, boxstyle='round,pad=0.01,rounding_size=0.02', facecolor='#FEE2E2', edgecolor=C_RED, lw=0.8))
        ax1.text(0.535, yp, sup, ha='center', va='center', fontsize=7.8, fontweight='bold', color='#7F1D1D')
        ax1.add_patch(FancyBboxPatch((0.755, yp-0.07), 0.23, 0.14, boxstyle='round,pad=0.01,rounding_size=0.02', facecolor='#D1FAE5', edgecolor=C_TEAL, lw=0.8))
        ax1.text(0.87, yp, pro, ha='center', va='center', fontsize=7.8, fontweight='bold', color='#064E3B')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Panel (b): Controlled RoPE parity effect on identical weights (HF vs GGML-permuted)
    cfgs = ['No RoPE Parity\n(attn_q / attn_k)', 'RoPE Parity\n(wdiff default)']
    vals = [1.365, 0.000]
    ax2.bar(cfgs, vals, color=[C_RED, C_TEAL], width=0.5, edgecolor='#222222', lw=0.7)
    ax2.text(0, 1.40, 'ΔF = 1.365\n(cos = 0.068)', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_RED)
    ax2.text(1, 0.05, 'ΔF = 0.000\n(cos = 1.000)', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_TEAL)
    ax2.set_ylim(0, 1.78)
    ax2.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax2.set_title('(b) Controlled Cross-Format RoPE Parity')
    ax2.grid(True, axis='y', alpha=0.5)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, 'fig5_lens_rope')


# =====================================================================
# FIG 6: 12-Checkpoint Scale Sweep & CPU Runtime Scaling
# =====================================================================
def fig6_scale_runtime():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.1), gridspec_kw={'width_ratios': [1.1, 1.0]})

    params = [361.8, 1240, 986, 1780, 2020, 2020, 2020, 3840, 3880, 1940, 4330, 9200]
    outlier_pct = [75.5, 83.0, 76.0, 75.8, 63.9, 63.9, 63.9, 83.2, 72.7, 65.1, 68.7, 70.8]
    families = ['SmolLM2', 'Llama', 'Qwen', 'Qwen', 'Llama', 'Llama', 'Llama', 'Phi', 'Gemma', 'Qwen', 'Qwen', 'Qwen']
    f_cols = {'SmolLM2': C_TEAL, 'Llama': C_RED, 'Qwen': C_BLUE, 'Phi': C_ORANGE, 'Gemma': C_PURPLE}

    ax1.axhspan(60, 90, color=C_RED, alpha=0.05)
    for fam in ['SmolLM2', 'Llama', 'Qwen', 'Phi', 'Gemma']:
        idx = [i for i, f in enumerate(families) if f == fam]
        ax1.scatter([params[i] for i in idx], [outlier_pct[i] for i in idx],
                    label=fam, color=f_cols[fam], s=50, edgecolors='#222222', lw=0.7, zorder=4)
    ax1.annotate('Phi-4-mini (83.2%)', (3840, 83.2), xytext=(3950, 85.5), fontsize=7.5)
    ax1.annotate('Qwen3.5-9B (70.8%)', (9200, 70.8), xytext=(4700, 74.0), fontsize=7.5)
    ax1.text(1350, 57.2, 'All 12 models flag POOR (>3 outlier layers)', fontsize=7.6, fontstyle='italic', color=C_RED, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_xlim(280, 12500)
    ax1.set_ylim(55.5, 90)
    ax1.set_xlabel('Model Parameters (Millions, log scale)')
    ax1.set_ylabel('Outlier Layers (%)')
    ax1.set_title('(a) Outlier Layer % Across 12 Checkpoints')
    ax1.legend(loc='lower left', ncol=2, frameon=True, fontsize=7.3)
    ax1.grid(True, alpha=0.5)

    scales = ['360M', '1–2B', '3–4B', '9B']
    inspect = [16, 108, 175, 369]
    shallow = [0, 400, 284, 0]
    deep = [0, 163, 440, 0]
    x = np.arange(len(scales))
    w = 0.25
    b1 = ax2.bar(x - w, inspect, w, label='Inspect (20–25M/s)', color=C_TEAL, edgecolor='#222222', lw=0.6)
    b2 = ax2.bar(x, shallow, w, label='Shallow Diff', color=C_RED, edgecolor='#222222', lw=0.6)
    b3 = ax2.bar(x + w, deep, w, label='Deep+Lens (6 tensors)', color=C_BLUE, edgecolor='#222222', lw=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, h + 8, f'{int(h)}s', ha='center', va='bottom', fontsize=7.4, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales)
    ax2.set_ylim(0, 540)
    ax2.set_xlabel('Model Scale')
    ax2.set_ylabel('Wall Time (seconds)')
    ax2.set_title('(b) CPU Runtime Scaling by Mode')
    ax2.legend(loc='upper left', frameon=True, fontsize=7.3)
    ax2.grid(True, axis='y', alpha=0.5)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig6_scale_runtime')


if __name__ == '__main__':
    fig2_rmt_bbp()
    fig3_layerwise_sft()
    fig4_ladder_taxonomy()
    fig5_lens_rope()
    fig6_scale_runtime()
    print("All NeurIPS-style figures generated.")
