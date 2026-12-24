#!/usr/bin/env python3
"""
Publication-Grade Vector Figure Generator for WeightDiff (wdiff).
Restrained ML/systems aesthetic (vector PDF + 300 DPI PNG).
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['TeX Gyre Termes', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9.0,
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.0,
    'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2,
    'legend.fontsize': 7.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.75,
    'axes.edgecolor': '#222222',
    'grid.color': '#E5E7EB',
    'grid.linestyle': '--',
    'grid.linewidth': 0.55,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR = Path("../raw_results")

# Restrained Okabe-Ito / ColorBrewer palette
C_BLUE = '#1F5A8A'
C_TEAL = '#1B8A6B'
C_RED = '#B83A2D'
C_ORANGE = '#D97706'
C_PURPLE = '#6D4C9E'
C_SKY = '#4B9CD3'
C_GREY = '#6B7280'


def save_fig(fig, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", format='pdf', bbox_inches='tight', pad_inches=0.04)
    fig.savefig(OUTPUT_DIR / f"{name}.png", format='png', dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {name}")


def fig2_rmt_bbp() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.7), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # Panel (a): MP singular-value bulk + heuristic TW edge s_+
    gamma = 0.5
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    s_min, s_max = np.sqrt(lm), np.sqrt(lp)
    s = np.linspace(s_min + 1e-4, s_max - 1e-4, 400)
    lam = s ** 2
    mp_pdf = 2 * s * np.sqrt(np.maximum(0, (lp - lam) * (lam - lm))) / (2 * np.pi * gamma * lam)
    s = np.concatenate([[s_min], s, [s_max]])
    mp_pdf = np.concatenate([[0.0], mp_pdf, [0.0]])

    ax1.fill_between(s, mp_pdf, color=C_SKY, alpha=0.22, label=r'MP Singular-Value Bulk ($\gamma=0.5$)')
    ax1.plot(s, mp_pdf, color=C_BLUE, lw=1.5)
    ax1.axvline(s_max, color=C_RED, ls='--', lw=1.3, label=r'Heuristic Edge $s_+$')

    for sx, sy in [(2.05, 0.28), (2.40, 0.42)]:
        ax1.vlines(sx, 0, sy, color=C_TEAL, lw=2.0)
        ax1.plot(sx, sy, 'o', color=C_TEAL, ms=5.0)
    ax1.annotate('Detected Spikes\n(BH-Style Threshold)', xy=(2.40, 0.42), xytext=(1.82, 0.62),
                 fontsize=7.6, color=C_TEAL,
                 arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.0))
    ax1.set_xlim(0.2, 2.65)
    ax1.set_ylim(0, 1.15)
    ax1.set_xlabel(r'Normalized Singular Value $s_i / (\hat{\sigma}\sqrt{\max(m,n)})$')
    ax1.set_ylabel('Spectral Density')
    ax1.set_title('(a) Marčenko–Pastur Bulk and Outlier Spikes')
    ax1.legend(loc='upper right', frameon=False)
    ax1.grid(True, alpha=0.45)

    # Panel (b): Empirical BBP transition (128x256, sigma=0.01, r in {1,4,16})
    scales = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    r1_det = [0.0, 0.0, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0]
    r4_det = [0.0, 0.0, 0.0, 0.9, 1.0, 1.0, 1.0, 1.0]
    r16_det = [0.0, 0.0, 0.0, 0.8, 1.0, 1.0, 1.0, 1.0]
    ax2.plot(scales, r1_det, '-o', color=C_TEAL, lw=1.5, ms=4.2, label='r = 1 (observed)')
    ax2.plot(scales, r4_det, '-s', color=C_BLUE, lw=1.5, ms=4.2, label='r = 4 (observed)')
    ax2.plot(scales, r16_det, '-^', color=C_ORANGE, lw=1.5, ms=4.2, label='r = 16 (observed)')
    ax2.axvline(0.1345, color=C_RED, ls=':', lw=1.3, label=r'Theoretical BBP $\sigma(mn)^{1/4}=0.135$')
    ax2.axvspan(0.03, 0.1345, color=C_GREY, alpha=0.07)
    ax2.text(0.082, 0.52, 'Sub-BBP\n(0/300 Null)', ha='center', fontsize=6.9, color=C_GREY)
    ax2.set_xlim(0.03, 0.53)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel('Unit-Norm Spike Scale')
    ax2.set_ylabel('Detection Rate (10 trials/point)')
    ax2.set_title(r'(b) Empirical BBP Transition ($128\times 256, \sigma=0.01$)')
    ax2.legend(loc='lower right', frameon=False, fontsize=7.3)
    ax2.grid(True, alpha=0.45)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, 'fig2_rmt_bbp')


def fig3_layerwise_sft() -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), gridspec_kw={'width_ratios': [1.2, 1.0]})

    x_dq, y_dq = extract_series(dolphin, "attn_q.weight")
    x_hq, y_hq = extract_series(hermes, "attn_q.weight")
    x_dd, y_dd = extract_series(dolphin, "ffn_down.weight")
    x_hd, y_hd = extract_series(hermes, "ffn_down.weight")

    ax1.plot(x_dq, y_dq, '-o', ms=2.8, lw=1.2, color=C_RED, label='Dolphin3.0 attn_q')
    ax1.plot(x_hq, y_hq, '--s', ms=2.6, lw=1.1, color=C_BLUE, label='Hermes-3 attn_q')
    ax1.plot(x_dd, y_dd, '-', lw=1.2, color=C_ORANGE, alpha=0.85, label='Dolphin3.0 ffn_down')
    ax1.plot(x_hd, y_hd, ':', lw=1.3, color=C_TEAL, label='Hermes-3 ffn_down')
    ax1.set_xlabel('Transformer Block Index (Llama-3.2-3B)')
    ax1.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax1.set_title(r'(a) Layer-Wise $\Delta F$ Across Depth (Blocks 0–27)')
    ax1.legend(loc='lower right', ncol=2, frameon=False, fontsize=7.2)
    ax1.grid(True, alpha=0.45)

    df_filt = json.load(open(RAW_DIR / "diff_llama_dolphin_filtered.json"))
    hm_filt = json.load(open(RAW_DIR / "diff_llama_hermes_filtered.json"))

    labels = ['blk.0\nattn_q', 'blk.0\nffn_down', 'blk.14\nattn_q', 'blk.14\nffn_down', 'blk.27\nattn_q', 'blk.27\nffn_down']
    ang_d = [t["subspace"]["max_principal_angle"] for t in df_filt["tensors"]]
    ang_h = [t["subspace"]["max_principal_angle"] for t in hm_filt["tensors"]]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w/2, ang_d, w, color=C_RED, edgecolor='#222222', lw=0.5, label='Dolphin3.0 (Uncensor SFT)')
    ax2.bar(x + w/2, ang_h, w, color=C_BLUE, edgecolor='#222222', lw=0.5, label='Hermes-3 (Chat SFT)')
    ax2.axhline(25.0, color=C_GREY, ls='--', lw=1.0, label=r'Drift Threshold ($25^\circ$)')
    ax2.text(2 - w/2, 76.2, '74.8°', ha='center', va='bottom', fontsize=7.6, color=C_RED)
    ax2.text(2 + w/2, 28.2, '27.0°', ha='center', va='bottom', fontsize=7.6, color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel(r'Max Principal Angle $\theta_{\max}$ (deg)')
    ax2.set_title('(b) Grassmannian Subspace Rotation (Archived)')
    ax2.legend(loc='upper right', frameon=False, fontsize=7.2)
    ax2.grid(True, axis='y', alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig3_layerwise_sft')


def fig4_ladder_taxonomy() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.65), gridspec_kw={'width_ratios': [1.15, 1.0]})

    pairs = ['LFM3\nAbliteration', 'Qwen2.5\nAbliteration', 'Llama→Hermes\nChat SFT', 'Llama→Dolphin\nUncensor SFT', 'Qwen→R1\nDistillation']
    df = [0.042, 0.047, 0.140, 0.141, 1.104]
    cos = [0.993, 0.994, 0.977, 0.975, 0.056]
    cols = [C_TEAL, C_SKY, C_ORANGE, C_RED, C_BLUE]

    y = np.arange(len(pairs))
    ax1.barh(y, df, height=0.52, color=cols, edgecolor='#222222', lw=0.6)
    for i, (v, c) in enumerate(zip(df, cos)):
        ax1.text(v * 1.14, i, f'ΔF={v:.3f} (cos={c:.3f})', va='center', fontsize=7.6)
    ax1.annotate('26× range', xy=(1.104, 3.65), xytext=(0.45, 0.9),
                 fontsize=7.8, color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.0, connectionstyle='arc3,rad=-0.18'))
    ax1.set_xscale('log')
    ax1.set_xlim(0.02, 11.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r'Mean Relative Frobenius Delta $\Delta F$ (log scale)')
    ax1.set_title('(a) Observed Weight-Delta Magnitude (Archived)')
    ax1.grid(True, axis='x', alpha=0.45)

    t_pairs = [
        'LFM3 Ablit.\n(n=287 all)',
        'Qwen Ablit.\n(n=9 sampled)',
        'Qwen→R1\n(n=6 2D)',
        'Dolphin SFT\n(n=6 2D)',
        'Hermes SFT\n(n=6 2D)',
    ]
    badges = ['Rank-1-Dom.', 'Low-Rank-Dom.', 'Distributed', 'No Signal', 'Unmodified']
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
        ax2.barh(t_pairs, pct[:, i], left=left, color=c, edgecolor='white', lw=0.6, height=0.52, label=b)
        for j, (v, l) in enumerate(zip(pct[:, i], left)):
            if v >= 8:
                tc = 'white' if c in (C_BLUE, C_TEAL, C_GREY) else '#111111'
                ax2.text(l + v/2, j, f'{v:.0f}%', ha='center', va='center', fontsize=7.3, color=tc)
        left += pct[:, i]
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.set_xlabel('Percentage of Evaluated Layers (%)')
    ax2.set_title('(b) Structural Delta Taxonomy (Archived)')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False, fontsize=7.1)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig4_ladder_taxonomy')


def fig5_rope_resource() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.75), gridspec_kw={'width_ratios': [1.0, 1.2]})

    # Panel (a): Controlled RoPE parity (reproduced)
    cfgs = ['No RoPE Parity\n(attn_q / attn_k)', 'RoPE Parity\n(wdiff default)']
    vals = [1.3652, 0.000]
    ax1.bar(cfgs, vals, color=[C_RED, C_TEAL], width=0.48, edgecolor='#222222', lw=0.6)
    ax1.text(0, 1.40, r'$\Delta F = 1.365$' + '\n' + r'($\cos = 0.068$)', ha='center', va='bottom', fontsize=7.6, color=C_RED)
    ax1.text(1, 0.05, r'$\Delta F = 0.000$' + '\n' + r'($\cos = 1.000$)', ha='center', va='bottom', fontsize=7.6, color=C_TEAL)
    ax1.set_ylim(0, 1.82)
    ax1.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax1.set_title('(a) Controlled Cross-Format RoPE Parity')
    ax1.grid(True, axis='y', alpha=0.45)

    # Panel (b): Measured single-tensor memory breakdown (SmolLM2-360M blk.15.ffn_down, 9.38 MB)
    metrics = ['Raw Tensor\n(960×2560 f32)', 'tracemalloc\nPeak Heap', 'RssAnon\nProcess Peak']
    mbs = [9.38, 188.28, 441.56]
    m_cols = [C_SKY, C_BLUE, C_ORANGE]
    bars = ax2.barh(metrics, mbs, height=0.48, color=m_cols, edgecolor='#222222', lw=0.6)
    for bar, v in zip(bars, mbs):
        ax2.text(v + 8, bar.get_y() + bar.get_height()/2, f'{v:.2f} MB', va='center', fontsize=7.8)
    ax2.set_xlim(0, 535)
    ax2.invert_yaxis()
    ax2.set_xlabel('Memory Footprint (MB)')
    ax2.set_title('(b) Measured Single-Tensor Memory (SmolLM2-360M, 12.76s)')
    ax2.grid(True, axis='x', alpha=0.45)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, 'fig5_rope_resource')


def fig6_scale_runtime() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.85), gridspec_kw={'width_ratios': [1.05, 1.0]})

    # Fixed Qwen2.5-1.5B parameter count: 1540M (consistent with Table 4)
    params = [361.8, 1240, 1540, 1780, 2020, 2020, 2020, 3840, 3880, 1940, 4330, 9200]
    outlier_pct = [75.5, 83.0, 76.0, 75.8, 63.9, 63.9, 63.9, 83.2, 72.7, 65.1, 68.7, 70.8]
    families = ['SmolLM2', 'Llama', 'Qwen', 'Qwen', 'Llama', 'Llama', 'Llama', 'Phi', 'Gemma', 'Qwen', 'Qwen', 'Qwen']
    f_cols = {'SmolLM2': C_TEAL, 'Llama': C_RED, 'Qwen': C_BLUE, 'Phi': C_ORANGE, 'Gemma': C_PURPLE}

    ax1.axhspan(60, 90, color=C_RED, alpha=0.04)
    for fam in ['SmolLM2', 'Llama', 'Qwen', 'Phi', 'Gemma']:
        idx = [i for i, f in enumerate(families) if f == fam]
        ax1.scatter([params[i] for i in idx], [outlier_pct[i] for i in idx],
                    label=fam, color=f_cols[fam], s=42, edgecolors='#222222', lw=0.6, zorder=4)
    ax1.annotate('Phi-4-mini (83.2%)', (3840, 83.2), xytext=(3950, 85.8), fontsize=7.3)
    ax1.annotate('Qwen3.5-9B (70.8%)', (9200, 70.8), xytext=(4500, 74.2), fontsize=7.3)
    ax1.text(1100, 57.2, 'All 12 checkpoints trigger POOR (>3 outlier layers)', fontsize=7.4, fontstyle='italic', color=C_RED)
    ax1.set_xscale('log')
    ax1.set_xlim(280, 12500)
    ax1.set_ylim(55.5, 90)
    ax1.set_xlabel('Model Parameters (Millions, log scale)')
    ax1.set_ylabel('Outlier Layers (%)')
    ax1.set_title('(a) Archived 12-Model Outlier Layer %')
    ax1.legend(loc='lower left', ncol=2, frameon=False, fontsize=7.2)
    ax1.grid(True, alpha=0.45)

    scales = ['360M', '1–2B', '3–4B', '9B']
    inspect = [16, 108, 175, 369]
    shallow = [0, 400, 284, 0]
    deep = [0, 163, 440, 0]
    x = np.arange(len(scales))
    w = 0.25
    b1 = ax2.bar(x - w, inspect, w, label='Inspect', color=C_TEAL, edgecolor='#222222', lw=0.5)
    b2 = ax2.bar(x, shallow, w, label='Shallow Diff', color=C_RED, edgecolor='#222222', lw=0.5)
    b3 = ax2.bar(x + w, deep, w, label='Deep+Lens (6 tensors)', color=C_BLUE, edgecolor='#222222', lw=0.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, h + 8, f'{int(h)}s', ha='center', va='bottom', fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales)
    ax2.set_ylim(0, 520)
    ax2.set_xlabel('Model Scale')
    ax2.set_ylabel('Wall Time (seconds, archived)')
    ax2.set_title('(b) CPU Runtime Scaling by Mode (Archived)')
    ax2.legend(loc='upper left', frameon=False, fontsize=7.2)
    ax2.grid(True, axis='y', alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig6_scale_runtime')


if __name__ == '__main__':
    fig2_rmt_bbp()
    fig3_layerwise_sft()
    fig4_ladder_taxonomy()
    fig5_rope_resource()
    fig6_scale_runtime()
    print("All publication-grade figures generated.")
