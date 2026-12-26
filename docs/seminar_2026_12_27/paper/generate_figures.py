#!/usr/bin/env python3
"""
Attention Is All You Need (arXiv:1706.03762) Inspired Vector Figure Generator
for WeightDiff (wdiff). Soft pastel fills, crisp 0.6pt spines, direct labels.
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
    'legend.fontsize': 7.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.6,
    'axes.edgecolor': '#333333',
    'grid.color': '#E5E7EB',
    'grid.linestyle': ':',
    'grid.linewidth': 0.55,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR = Path("../raw_results")

# Restrained AIAYN-inspired palette (pastel fills + crisp darker strokes)
C_BLUE = '#2563EB'
C_SKY_FILL = '#BFDBFE'
C_TEAL = '#0F766E'
C_MINT_FILL = '#A7F3D0'
C_RED = '#B91C1C'
C_CORAL_FILL = '#FECACA'
C_AMBER = '#B45309'
C_AMBER_FILL = '#FDE68A'
C_PURPLE = '#6D28D9'
C_LAV_FILL = '#DDD6FE'
C_GREY = '#64748B'
C_GREY_FILL = '#E2E8F0'


def save_fig(fig, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", format='pdf', bbox_inches='tight', pad_inches=0.04)
    fig.savefig(OUTPUT_DIR / f"{name}.png", format='png', dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {name}")


def fig2_rmt_bbp() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), gridspec_kw={'width_ratios': [1.15, 1.0]})

    gamma = 0.5
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    s_min, s_max = np.sqrt(lm), np.sqrt(lp)
    s = np.linspace(s_min + 1e-4, s_max - 1e-4, 400)
    lam = s ** 2
    mp_pdf = 2 * s * np.sqrt(np.maximum(0, (lp - lam) * (lam - lm))) / (2 * np.pi * gamma * lam)
    s = np.concatenate([[s_min], s, [s_max]])
    mp_pdf = np.concatenate([[0.0], mp_pdf, [0.0]])

    ax1.fill_between(s, mp_pdf, color=C_SKY_FILL, alpha=0.55, label=r'MP Singular-Value Bulk ($\gamma=0.5$)')
    ax1.plot(s, mp_pdf, color=C_BLUE, lw=1.4)
    ax1.axvline(s_max, color=C_RED, ls='--', lw=1.2, label=r'Heuristic Edge $s_+$')

    for sx, sy in [(2.05, 0.28), (2.40, 0.42)]:
        ax1.vlines(sx, 0, sy, color=C_TEAL, lw=1.9)
        ax1.plot(sx, sy, 'o', color=C_TEAL, ms=4.8)
    ax1.annotate('Detected Spikes\n(BH-Style Threshold)', xy=(2.40, 0.42), xytext=(1.82, 0.62),
                 fontsize=7.6, color=C_TEAL,
                 arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=0.9))
    ax1.set_xlim(0.2, 2.65)
    ax1.set_ylim(0, 1.15)
    ax1.set_xlabel(r'Normalized Singular Value $s_i / (\hat{\sigma}\sqrt{\max(m,n)})$')
    ax1.set_ylabel('Spectral Density')
    ax1.set_title('(a) Marčenko–Pastur Bulk and Outlier Spikes')
    ax1.legend(loc='upper right', frameon=False)
    ax1.grid(True, alpha=0.55)

    scales = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    r1_det = [0.0, 0.0, 0.1, 0.2, 1.0, 1.0, 1.0, 1.0]
    r4_det = [0.0, 0.0, 0.0, 0.9, 1.0, 1.0, 1.0, 1.0]
    r16_det = [0.0, 0.0, 0.0, 0.8, 1.0, 1.0, 1.0, 1.0]
    ax2.plot(scales, r1_det, '-o', color=C_TEAL, lw=1.4, ms=4.0, label='r = 1 (observed)')
    ax2.plot(scales, r4_det, '-s', color=C_BLUE, lw=1.4, ms=4.0, label='r = 4 (observed)')
    ax2.plot(scales, r16_det, '-^', color=C_AMBER, lw=1.4, ms=4.0, label='r = 16 (observed)')
    ax2.axvline(0.1345, color=C_RED, ls=':', lw=1.2, label=r'Theoretical BBP $\sigma(mn)^{1/4}=0.135$')
    ax2.axvspan(0.03, 0.1345, color=C_GREY_FILL, alpha=0.45)
    ax2.text(0.082, 0.52, 'Sub-BBP\n(0/300 Null)', ha='center', fontsize=6.9, color=C_GREY)
    ax2.set_xlim(0.03, 0.53)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel('Unit-Norm Spike Scale')
    ax2.set_ylabel('Detection Rate (10 trials/point)')
    ax2.set_title(r'(b) Empirical BBP Transition ($128\times 256, \sigma=0.01$)')
    ax2.legend(loc='lower right', frameon=False, fontsize=7.2)
    ax2.grid(True, alpha=0.55)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.7), gridspec_kw={'width_ratios': [1.2, 1.0]})

    x_dq, y_dq = extract_series(dolphin, "attn_q.weight")
    x_hq, y_hq = extract_series(hermes, "attn_q.weight")
    x_dd, y_dd = extract_series(dolphin, "ffn_down.weight")
    x_hd, y_hd = extract_series(hermes, "ffn_down.weight")

    ax1.plot(x_dq, y_dq, '-o', ms=2.6, lw=1.2, color=C_RED, label='Dolphin3.0 attn_q')
    ax1.plot(x_hq, y_hq, '--s', ms=2.4, lw=1.1, color=C_BLUE, label='Hermes-3 attn_q')
    ax1.plot(x_dd, y_dd, '-', lw=1.2, color=C_AMBER, alpha=0.9, label='Dolphin3.0 ffn_down')
    ax1.plot(x_hd, y_hd, ':', lw=1.3, color=C_TEAL, label='Hermes-3 ffn_down')
    ax1.set_xlabel('Transformer Block Index (Llama-3.2-3B)')
    ax1.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax1.set_title(r'(a) Layer-Wise $\Delta F$ Across Depth (Blocks 0–27)')
    ax1.legend(loc='lower right', ncol=2, frameon=False, fontsize=7.2)
    ax1.grid(True, alpha=0.55)

    df_filt = json.load(open(RAW_DIR / "diff_llama_dolphin_filtered.json"))
    hm_filt = json.load(open(RAW_DIR / "diff_llama_hermes_filtered.json"))

    labels = ['blk.0\nattn_q', 'blk.0\nffn_down', 'blk.14\nattn_q', 'blk.14\nffn_down', 'blk.27\nattn_q', 'blk.27\nffn_down']
    ang_d = [t["subspace"]["max_principal_angle"] for t in df_filt["tensors"]]
    ang_h = [t["subspace"]["max_principal_angle"] for t in hm_filt["tensors"]]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w/2, ang_d, w, color=C_CORAL_FILL, edgecolor=C_RED, lw=0.8, label='Dolphin3.0 (Uncensor SFT)')
    ax2.bar(x + w/2, ang_h, w, color=C_SKY_FILL, edgecolor=C_BLUE, lw=0.8, label='Hermes-3 (Chat SFT)')
    ax2.axhline(25.0, color=C_GREY, ls='--', lw=1.0, label=r'Drift Threshold ($25^\circ$)')
    ax2.text(2 - w/2, 76.2, '74.8°', ha='center', va='bottom', fontsize=7.6, color=C_RED)
    ax2.text(2 + w/2, 28.2, '27.0°', ha='center', va='bottom', fontsize=7.6, color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel(r'Max Principal Angle $\theta_{\max}$ (deg)')
    ax2.set_title('(b) Grassmannian Subspace Rotation (Archived)')
    ax2.legend(loc='upper right', frameon=False, fontsize=7.2)
    ax2.grid(True, axis='y', alpha=0.55)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig3_layerwise_sft')


def fig4_ladder_taxonomy() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), gridspec_kw={'width_ratios': [1.15, 1.0]})

    pairs = ['LFM3\nAbliteration', 'Qwen2.5\nAbliteration', 'Llama→Hermes\nChat SFT', 'Llama→Dolphin\nUncensor SFT', 'Qwen→R1\nDistillation']
    df = [0.042, 0.047, 0.140, 0.141, 1.104]
    cos = [0.993, 0.994, 0.977, 0.975, 0.056]
    fills = [C_MINT_FILL, C_LAV_FILL, C_AMBER_FILL, C_CORAL_FILL, C_SKY_FILL]
    edges = [C_TEAL, C_PURPLE, C_AMBER, C_RED, C_BLUE]

    y = np.arange(len(pairs))
    ax1.barh(y, df, height=0.52, color=fills, edgecolor=edges, lw=0.8)
    for i, (v, c) in enumerate(zip(df, cos)):
        ax1.text(v * 1.14, i, f'ΔF={v:.3f} (cos={c:.3f})', va='center', fontsize=7.6)
    ax1.annotate('26× range', xy=(1.104, 3.65), xytext=(0.45, 0.9),
                 fontsize=7.8, color=C_BLUE,
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.95, connectionstyle='arc3,rad=-0.18'))
    ax1.set_xscale('log')
    ax1.set_xlim(0.02, 11.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pairs, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r'Mean Relative Frobenius Delta $\Delta F$ (log scale)')
    ax1.set_title(r'(a) Observed Weight-Delta Magnitude ($26\times$ Ladder)')
    ax1.grid(True, axis='x', alpha=0.55)

    t_pairs = [
        'LFM3 Ablit.\n(n=10 filt.)',
        'Qwen Ablit.\n(n=10 filt.)',
        'Qwen→R1\n(n=10 filt.)',
        'Dolphin SFT\n(n=6 filt.)',
        'Hermes SFT\n(n=6 filt.)',
    ]
    badges = ['Rank-1-Dom.', 'Low-Rank-Dom.', 'Distributed', 'No Signal', 'Unmodified']
    data = np.array([
        [0, 6, 4, 0, 0],
        [0, 6, 4, 0, 0],
        [0, 1, 9, 0, 0],
        [0, 0, 6, 0, 0],
        [0, 0, 6, 0, 0],
    ], dtype=float)
    pct = data / data.sum(axis=1, keepdims=True) * 100
    b_fills = [C_MINT_FILL, C_LAV_FILL, C_SKY_FILL, C_AMBER_FILL, C_GREY_FILL]

    left = np.zeros(len(t_pairs))
    for i, (b, c) in enumerate(zip(badges, b_fills)):
        ax2.barh(t_pairs, pct[:, i], left=left, color=c, edgecolor='#333333', lw=0.5, height=0.52, label=b)
        for j, (v, l) in enumerate(zip(pct[:, i], left)):
            if v >= 8:
                ax2.text(l + v/2, j, f'{v:.0f}%', ha='center', va='center', fontsize=7.2, color='#111827')
        left += pct[:, i]
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.set_xlabel('Percentage of Evaluated Layers (%)')
    ax2.set_title('(b) Permutation-Calibrated Taxonomy ($K=50$)')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False, fontsize=7.1)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig4_ladder_taxonomy')


def fig5_rope_resource() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), gridspec_kw={'width_ratios': [1.0, 1.2]})

    cfgs = ['No RoPE Parity\n(attn_q / attn_k)', 'RoPE Parity\n(wdiff default)']
    vals = [1.3652, 0.000]
    ax1.bar(cfgs, vals, color=[C_CORAL_FILL, C_MINT_FILL], width=0.48, edgecolor=[C_RED, C_TEAL], lw=0.9)
    ax1.text(0, 1.40, r'$\Delta F = 1.365$' + '\n' + r'($\cos = 0.068$)', ha='center', va='bottom', fontsize=7.6, color=C_RED)
    ax1.text(1, 0.05, r'$\Delta F = 0.000$' + '\n' + r'($\cos = 1.000$)', ha='center', va='bottom', fontsize=7.6, color=C_TEAL)
    ax1.set_ylim(0, 1.82)
    ax1.set_ylabel(r'Relative Frobenius Delta $\Delta F$')
    ax1.set_title('(a) Controlled Cross-Format RoPE Parity')
    ax1.grid(True, axis='y', alpha=0.55)

    metrics = ['Raw Tensor\n(960×2560 f32)', 'tracemalloc\nPeak Heap', 'RssAnon\nProcess Peak']
    mbs = [9.38, 188.28, 441.56]
    m_fills = [C_MINT_FILL, C_SKY_FILL, C_AMBER_FILL]
    m_edges = [C_TEAL, C_BLUE, C_AMBER]
    bars = ax2.barh(metrics, mbs, height=0.48, color=m_fills, edgecolor=m_edges, lw=0.8)
    for bar, v in zip(bars, mbs):
        ax2.text(v + 8, bar.get_y() + bar.get_height()/2, f'{v:.2f} MB', va='center', fontsize=7.8)
    ax2.set_xlim(0, 535)
    ax2.invert_yaxis()
    ax2.set_xlabel('Memory Footprint (MB)')
    ax2.set_title('(b) Measured Single-Tensor Memory (SmolLM2-360M, 12.76s)')
    ax2.grid(True, axis='x', alpha=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, 'fig5_rope_resource')


def fig6_scale_runtime() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.05), gridspec_kw={'width_ratios': [1.05, 1.0]})

    # Verified from reproduced inspect_*.json (11 reproduced + Llama-3.2-1B archived)
    params = [361.8, 1240, 1543.7, 1777.1, 3212.7, 3212.8, 3212.7, 3836.0, 3880.1, 1942.7, 4326.4, 9197.1]
    outlier_pct = [75.5, 83.0, 76.3, 75.8, 77.3, 77.3, 77.6, 83.2, 72.7, 65.1, 68.7, 70.8]
    families = ['SmolLM2', 'Llama', 'Qwen', 'Qwen', 'Llama', 'Llama', 'Llama', 'Phi', 'Gemma', 'Qwen', 'Qwen', 'Qwen']
    f_cols = {'SmolLM2': C_TEAL, 'Llama': C_RED, 'Qwen': C_BLUE, 'Phi': C_AMBER, 'Gemma': C_PURPLE}

    ax1.axhspan(60, 90, color=C_CORAL_FILL, alpha=0.18)
    for fam in ['SmolLM2', 'Llama', 'Qwen', 'Phi', 'Gemma']:
        idx = [i for i, f in enumerate(families) if f == fam]
        ax1.scatter([params[i] for i in idx], [outlier_pct[i] for i in idx],
                    label=fam, color=f_cols[fam], s=42, edgecolors='#333333', lw=0.6, zorder=4)
    ax1.annotate('Phi-4-mini (83.2%)', (3836.0, 83.2), xytext=(3950, 85.8), fontsize=7.3)
    ax1.annotate('Qwen3.5-9B (70.8%)', (9197.1, 70.8), xytext=(4500, 74.2), fontsize=7.3)
    ax1.text(1100, 57.2, 'All 12 checkpoints trigger POOR (>3 outlier layers)', fontsize=7.4, fontstyle='italic', color=C_RED)
    ax1.set_xscale('log')
    ax1.set_xlim(280, 12500)
    ax1.set_ylim(55.5, 90)
    ax1.set_xlabel('Model Parameters (Millions, log scale)')
    ax1.set_ylabel('Outlier Layers (%)')
    ax1.set_title('(a) Outlier Layer % (11/12 Reproduced)')
    ax1.legend(loc='lower left', ncol=2, frameon=False, fontsize=7.2)
    ax1.grid(True, alpha=0.55)

    scales = ['360M', '1.5–2B', '3–4B', '9B']
    inspect = [13.5, 81.9, 109.1, 206.9]
    shallow = [0, 400, 284, 0]
    deep = [0, 61.4, 175.5, 0]
    x = np.arange(len(scales))
    w = 0.25
    b1 = ax2.bar(x - w, inspect, w, label='Inspect (reproduced)', color=C_MINT_FILL, edgecolor=C_TEAL, lw=0.7)
    b2 = ax2.bar(x, shallow, w, label='Shallow Diff (archived)', color=C_CORAL_FILL, edgecolor=C_RED, lw=0.7)
    b3 = ax2.bar(x + w, deep, w, label='Deep+Lens (6 filt.)', color=C_SKY_FILL, edgecolor=C_BLUE, lw=0.7)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, h + 8, f'{int(round(h))}s', ha='center', va='bottom', fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scales)
    ax2.set_ylim(0, 550)
    ax2.set_xlabel('Model Scale')
    ax2.set_ylabel('Wall Time (seconds)')
    ax2.set_title('(b) CPU Runtime Scaling by Mode')
    ax2.legend(loc='upper left', frameon=False, fontsize=7.2)
    ax2.grid(True, axis='y', alpha=0.55)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig6_scale_runtime')


def fig_taxonomy_heatmaps() -> None:
    """AIAYN-style 2D matrix heatmaps illustrating the 6 structural delta patterns."""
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
        ('1. Unmodified\n' + r'$(\Delta F < 10^{-6})$', m_unmod),
        ('2. Sparse Delta\n' + r'$(\mathrm{Zeros} \geq 35\%)$', m_sparse),
        ('3. Rank-1-Dom.\n' + r'$(r_{\mathrm{sig}} = 1)$', m_rank1),
        ('4. No Signal\n' + r'$(r_{\mathrm{sig}} = 0)$', m_noise),
        ('5. Low-Rank-Dom.\n' + r'$(2 \leq r_{\mathrm{sig}} \leq 64,\ r_s \leq 40)$', m_lowrank),
        ('6. Distributed\n' + r'$(r_{\mathrm{sig}} > 64\ \mathrm{or}\ r_s > 40)$', m_dist),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(10.5, 2.22))
    for ax, (title, mat) in zip(axes, mats):
        vmax = max(np.max(np.abs(mat)), 1.0)
        ax.imshow(np.abs(mat), cmap='Blues', vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_title(title, fontsize=7.6, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
            sp.set_edgecolor('#333333')
    fig.tight_layout(w_pad=0.8)
    save_fig(fig, 'fig_taxonomy_heatmaps')


def fig7_triplet_crossdomain() -> None:
    """AIAYN-style visualization of Qwen2.5-1.5B Triplet & 196-layer alignment."""
    repro_dir = Path("../../../FINAL_AUDIT/repro_logs")
    cd = json.loads((repro_dir / "real_cross_domain_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), gridspec_kw={'width_ratios': [1.08, 1.0]})

    blocks = ['blk.0', 'blk.7', 'blk.14', 'blk.21', 'blk.27']
    abl_map = {r['name']: r for r in cd['qwen_ablation']['deep_layers']}
    dis_map = {r['name']: r for r in cd['qwen_distillation']['deep_layers']}

    abl_e1 = [abl_map[f'{b}.ffn_down.weight']['primary_direction_energy'] * 100 for b in blocks]
    dis_e1 = [dis_map[f'{b}.ffn_down.weight']['primary_direction_energy'] * 100 for b in blocks]
    abl_rk = [abl_map[f'{b}.ffn_down.weight']['signal_rank'] for b in blocks]
    dis_rk = [dis_map[f'{b}.ffn_down.weight']['signal_rank'] for b in blocks]

    x = np.arange(len(blocks))
    w = 0.36
    b1 = ax1.bar(x - w / 2, abl_e1, w, color=C_MINT_FILL, edgecolor=C_TEAL, lw=0.85,
                 label='Abliterated (rank 2–9)')
    b2 = ax1.bar(x + w / 2, dis_e1, w, color=C_SKY_FILL, edgecolor=C_BLUE, lw=0.85,
                 label='R1-Distill (rank 56–98)')
    for bar, rk in zip(b1, abl_rk):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f'r={rk}',
                 ha='center', va='bottom', fontsize=7.0, color=C_TEAL)
    for bar, rk in zip(b2, dis_rk):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f'r={rk}',
                 ha='center', va='bottom', fontsize=7.0, color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{b}\nffn_down' for b in blocks], fontsize=7.6)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel(r'Top-1 Energy $E_1$ (%)')
    ax1.set_title('(a) Same-Base Triplet Separation (Qwen2.5-1.5B)')
    ax1.legend(loc='upper center', ncol=2, frameon=False, fontsize=7.3)
    ax1.grid(True, axis='y', alpha=0.55)

    cos_vals = [x['frobenius_cosine'] for x in cd['qwen_triplet_alignment']['layers']]
    ax2.axvspan(-0.3, 0.3, color=C_MINT_FILL, alpha=0.22, label='Orthogonal band (|cos| < 0.3)')
    ax2.hist(cos_vals, bins=18, color=C_LAV_FILL, edgecolor=C_PURPLE, lw=0.75, zorder=3)
    ax2.axvline(0.0, color=C_GREY, ls='--', lw=0.9)
    ax2.axvline(np.mean(cos_vals), color=C_RED, ls='-', lw=1.1,
                label=f'Mean cos = {np.mean(cos_vals):.4f}')
    ax2.text(0.03, 0.94,
             '196/196 blk.* layers orthogonal\nmax |cos| = 0.0664\nRefusal: 8/8 → 0/8 (Abl.), 1/8 (R1)',
             transform=ax2.transAxes, fontsize=7.1, va='top',
             bbox=dict(boxstyle='round,pad=0.30', facecolor='white', edgecolor='#CBD5E1', lw=0.7))
    ax2.set_xlim(-0.12, 0.12)
    ax2.set_ylim(0, 98)
    ax2.set_xlabel(r'Frobenius Alignment $\cos(\Delta W_{\mathrm{Ablit}}, \Delta W_{\mathrm{R1}})$')
    ax2.set_ylabel('Layer Count')
    ax2.set_title('(b) 196-Layer Triplet Alignment & Refusal Shift')
    ax2.legend(loc='upper right', frameon=False, fontsize=7.0)
    ax2.grid(True, alpha=0.55)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, 'fig7_triplet_crossdomain')


if __name__ == '__main__':
    fig2_rmt_bbp()
    fig3_layerwise_sft()
    fig4_ladder_taxonomy()
    fig5_rope_resource()
    fig6_scale_runtime()
    fig7_triplet_crossdomain()
    fig_taxonomy_heatmaps()
    print("All AIAYN-style figures generated.")
