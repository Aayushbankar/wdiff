#!/usr/bin/env python3
"""
Generate a top-conference-grade, 16-slide editable PowerPoint deck
(12 assertion-evidence core slides + 4 quantitative backup slides)
mirroring wdiff_conference.tex and matching the 11-page A4 paper.pdf.
"""

from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT_DIR = Path(__file__).resolve().parent
ASSETS = OUT_DIR / "assets"
FIGS = OUT_DIR.parent / "paper" / "figures"

# Conference palette matching wdiff_conference.tex & paper.tex
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x64, 0x74, 0x8B)
HAIR = RGBColor(0xCB, 0xD5, 0xE1)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)

NAVY = RGBColor(0x1E, 0x3A, 0x8A)
SKY_BG = RGBColor(0xEF, 0xF6, 0xFF)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
MINT_BG = RGBColor(0xF0, 0xFD, 0xF4)
BRICK = RGBColor(0xB9, 0x1C, 0x1C)
ROSE_BG = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)

FONT_SANS = "DejaVu Sans"
FONT_SERIF = "TeX Gyre Termes"
FONT_MONO = "DejaVu Sans Mono"

SECTIONS = [
    (1, "01 MOTIVATION"),
    (2, "02 ENGINE & RMT"),
    (3, "03 VALIDATION"),
    (4, "04 DISCOVERIES & SCOPE"),
]


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_rect(slide, left, top, width, height, fill_rgb, border_rgb=None, border_pt=0.6):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    if fill_rgb is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_rgb
    else:
        shp.fill.background()
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, left, top, width, height, text="", size=12, color=INK, bold=False, italic=False,
                font=FONT_SANS, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.text = text
        p.font.name = font
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = color
    return tb, tf


def add_pic_fit(slide, path: Path, center_x: float, top: float, max_w: float, max_h: float):
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    left = center_x - w / 2.0
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))
    return top + h


def add_chrome(slide, sec_idx: int, title: str, subtitle: str, page_num: int):
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.045, NAVY)

    # Section breadcrumb strip
    x = 0.62
    for idx, label in SECTIONS:
        bw = 1.65 if idx < 4 else 2.25
        active = (sec_idx == idx)
        if active:
            box = add_rect(slide, x, 0.12, bw, 0.23, NAVY)
            _, tf = add_textbox(slide, x + 0.05, 0.135, bw - 0.10, 0.20, label, size=8.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        else:
            add_textbox(slide, x, 0.135, bw, 0.20, label, size=8.5, color=MUTED, bold=False, align=PP_ALIGN.CENTER)
        x += bw + 0.16

    if sec_idx == 5:
        add_rect(slide, 10.95, 0.12, 1.76, 0.23, AMBER_BG, border_rgb=AMBER, border_pt=0.5)
        add_textbox(slide, 10.98, 0.135, 1.70, 0.20, "BACKUP APPENDIX", size=8.5, color=AMBER, bold=True, align=PP_ALIGN.CENTER)

    # Title + Sub-claim + Hairline
    add_textbox(slide, 0.62, 0.42, 12.10, 0.44, title, size=20.5, color=INK, bold=True)
    add_textbox(slide, 0.62, 0.86, 12.10, 0.26, subtitle, size=11.5, color=NAVY, bold=False)
    add_rect(slide, 0.62, 1.15, 12.09, 0.012, HAIR)

    # Footer
    add_textbox(slide, 0.62, 7.16, 8.8, 0.22,
                "WeightDiff (wdiff)  |  CPU-Only Weight-Space Forensics  ·  Aayush Bankar",
                size=8.5, color=MUTED)
    pg_str = f"Backup {page_num - 12} / 4" if page_num > 12 else f"{page_num} / 12"
    add_textbox(slide, 10.9, 7.16, 1.81, 0.22, pg_str, size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)


def add_left_card(slide, left, top, width, height, heading, body_lines: list[str], accent=NAVY, bg=CARD_BG, font_size=11.0):
    add_rect(slide, left, top, width, height, bg, border_rgb=HAIR, border_pt=0.6)
    add_rect(slide, left, top, 0.055, height, accent)
    tb, tf = add_textbox(slide, left + 0.16, top + 0.10, width - 0.26, height - 0.18)
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = FONT_SANS
    p0.font.size = Pt(font_size + 1.2)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(5)
    for line in body_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.name = FONT_SANS
        p.font.size = Pt(font_size)
        p.font.color.rgb = INK
        p.space_after = Pt(4)


def add_kpi_card(slide, left, top, width, height, metric, caption, accent=NAVY, bg=SKY_BG, metric_size=19):
    add_rect(slide, left, top, width, height, bg, border_rgb=HAIR, border_pt=0.6)
    add_rect(slide, left, top, width, 0.05, accent)
    tb, tf = add_textbox(slide, left + 0.08, top + 0.12, width - 0.16, height - 0.18)
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = metric
    p0.font.name = FONT_SANS
    p0.font.size = Pt(metric_size)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(3)
    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = caption
    p1.font.name = FONT_SANS
    p1.font.size = Pt(10.0)
    p1.font.color.rgb = SLATE


def add_takeaway(slide, top, text, accent=TEAL, bg=MINT_BG):
    add_rect(slide, 0.62, top, 12.09, 0.44, bg, border_rgb=HAIR, border_pt=0.6)
    add_rect(slide, 0.62, top, 0.06, 0.44, accent)
    add_textbox(slide, 0.78, top + 0.10, 11.82, 0.26, text, size=11.0, color=INK, bold=True)


def add_styled_table(slide, left, top, width, height, headers, rows, font_size=10.0):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_SANS
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for ri, row in enumerate(rows, start=1):
        bg = WHITE if ri % 2 == 1 else CARD_BG
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_SANS
            p.font.size = Pt(font_size)
            p.font.color.rgb = INK


def slide_blank(prs, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def build():
    prs = new_prs()

    # 1. COVER
    s1 = slide_blank(prs, "Introduce WeightDiff (wdiff): CPU-only, inference-free auditing of LLM fine-tunes combining streaming alignment, Lanczos permutation RMT, Grassmannian geometry, and cross-domain matrix operators.")
    add_rect(s1, 0, 0, 13.333, 0.08, NAVY)
    add_rect(s1, 0.65, 0.68, 5.45, 0.30, SKY_BG)
    add_textbox(s1, 0.75, 0.72, 5.3, 0.22, "RESEARCH PRESENTATION  ·  SSCCS NATIONAL SEMINAR 2026", size=9.5, color=NAVY, bold=True)
    add_textbox(s1, 0.65, 1.32, 7.8, 0.75, "WeightDiff (weight-diff)", size=34, color=INK, bold=True)
    add_textbox(s1, 0.65, 2.15, 7.8, 0.95, "CPU-Only, Inference-Free Weight-Space Inspection\nfor Auditing LLM Fine-Tunes", size=20, color=NAVY)
    add_rect(s1, 0.65, 3.35, 7.5, 0.015, HAIR)
    add_textbox(s1, 0.65, 3.60, 7.6, 0.35, "Aayush Bankar", size=14.5, color=INK, bold=True)
    add_textbox(s1, 0.65, 3.96, 7.6, 0.28, "Independent Researcher  ·  aayushbankar42@gmail.com", size=11.5, color=SLATE)
    add_textbox(s1, 0.65, 4.26, 7.6, 0.28, "github.com/Aayushbankar/wdiff  ·  PyPI: pip install weight-diff", size=11.0, color=NAVY, font=FONT_MONO)
    add_textbox(s1, 0.65, 4.95, 7.55, 1.25,
                "Contribution: Unifies synchronous mmap streaming, exact RoPE parity, Lanczos-accelerated permutation RMT (K=50), Grassmannian geometry, static unembedding lens, and 5 cross-domain matrix operators on consumer CPU laptops.",
                size=11.0, color=SLATE, italic=True)

    add_kpi_card(s1, 8.75, 0.85, 3.95, 1.25, "5 GGUF Families", "9.10 GB hash-verified (4 architectures)", NAVY, SKY_BG)
    add_kpi_card(s1, 8.75, 2.30, 3.95, 1.25, "196 / 196", "Orthogonal Qwen2.5 layers (cos = 0.0180)", TEAL, MINT_BG)
    add_kpi_card(s1, 8.75, 3.75, 3.95, 1.25, "40/40 → 3/40 FP", "Permutation FWER (K=50) on Laplace", BRICK, ROSE_BG)
    add_kpi_card(s1, 8.75, 5.20, 3.95, 1.25, "30/30 & 284 Tests", "Controlled accuracy + full pytest suite", INK, CARD_BG)

    # 2. MOTIVATION
    s2 = slide_blank(prs, "Explain why aggregate benchmarks cannot verify weight mechanics; introduce ΔW and the 4 core differential metrics.")
    add_chrome(s2, 1, "Behavioral Scores Hide How Fine-Tuning Rewrites Weights",
               "Task benchmarks score outputs; matrix differencing isolates parameter mechanisms", 2)
    add_left_card(s2, 0.62, 1.38, 6.75, 1.75, "Weight-Space Structural Decomposition  (ΔW = W_A − W_B)",
                  ["Subtracted aligned layers map to distinct matrix regimes:",
                   "• Rank-1 / Low-Rank: Directional ablation & LoRA/DPO",
                   "• Sparse (≥35%) / Distributed: Pruning, TIES/DARE vs. SFT / R1-Distill"], NAVY, CARD_BG, font_size=11.0)
    add_pic_fit(s2, ASSETS / "eq_metrics.png", 3.98, 3.35, 6.55, 2.95)
    add_left_card(s2, 7.62, 1.38, 5.09, 2.25, "The Open-Weight Auditability Gap",
                  ["Model cards claim 'uncensored,' 'abliterated,' or 'distilled' without parameter proofs.",
                   "Downstream benchmarks (MMLU, GSM8K) cannot separate surgical direction removal [Arditi et al., 2024] from broad SFT or quantization drift."], BRICK, CARD_BG, font_size=11.0)
    add_left_card(s2, 7.62, 3.85, 5.09, 2.40, "Three Existing Utility Gaps",
                  ["• modeldelta: Top-k heuristics, no RMT test, no RoPE parity.",
                   "• mergekit-diff: KL only, no SVD or subspace geometry.",
                   "• WeightWatch / Forge NC: No diffing or closed-source."], NAVY, CARD_BG, font_size=11.0)
    add_takeaway(s2, 6.50, "Research Goal: Recover calibrated weight structure and subspace divergence on a standard CPU laptop with zero inference.")

    # 3. THREE FAILURE MODES
    s3 = slide_blank(prs, "Detail the 3 concrete engineering & statistical failures in naive CPU diffs plus the exact RoPE inverse permutation formula.")
    add_chrome(s3, 1, "Three Failure Modes Break Naive CPU Checkpoint Diffs",
               "Memory ceilings, RoPE coordinate permutation, and uncalibrated thresholding", 3)
    add_left_card(s3, 0.62, 1.38, 3.82, 3.65, "1. Host Memory Ceiling",
                  ["Two Multi-GB Checkpoints → OOM on 7.4 GiB workstation.",
                   "Loading base + tuned models together crashes consumer RAM.",
                   "Solution: Synchronous mmap loop with 1 matched pair in flight."], NAVY, CARD_BG, font_size=11.5)
    add_left_card(s3, 4.75, 1.38, 3.82, 3.65, "2. Cross-Format RoPE Mismatch",
                  ["HF: [-x_d/2:, x_:d/2] vs. GGML: [-x_1, x_0, ...]",
                   "Naive diffs inflate attention drift 3–5× on identical weights (fake ΔF = 1.365, cos = 0.068).",
                   "Solution: Exact inverse permutation P_RoPE^-1."], BRICK, CARD_BG, font_size=11.5)
    add_left_card(s3, 8.88, 1.38, 3.82, 3.65, "3. Uncalibrated Thresholds",
                  ["Dolphin ΔF = 0.141 ≈ Hermes ΔF = 0.140 despite 74.8° vs. 27.0° rotation.",
                   "Closed-form MP/TW fails 40/40 times on heavy-tailed Laplace noise.",
                   "Solution: Permutation RMT (K=50) + Gr(k, m)."], AMBER, CARD_BG, font_size=11.5)
    add_pic_fit(s3, ASSETS / "eq_rope.png", 6.66, 5.25, 11.8, 1.72)

    # 4. ARCHITECTURE
    s4 = slide_blank(prs, "Walk through the 6-stage synchronous wdiff architecture, explicit no-async disclosure, and 7.9x Lanczos speedup.")
    add_chrome(s4, 2, "wdiff Streams One Tensor Pair at a Time With Zero GPU",
               "Synchronous memory-mapped execution pairing spectral, geometric, and cross-domain stages", 4)
    add_pic_fit(s4, FIGS / "fig1_arch.png", 6.66, 1.28, 10.6, 3.95)
    add_kpi_card(s4, 0.62, 5.42, 3.82, 1.48, "Shallow vs. Deep", "Shallow: (W_A, W_B); Deep: + ΔW, float64 & SVD workspaces", NAVY, CARD_BG, metric_size=14)
    add_kpi_card(s4, 4.75, 5.42, 3.82, 1.48, "~282s → 35.6s", "20-step Lanczos (4 reusable thread buffers) on 1536×8960 FFN", TEAL, MINT_BG, metric_size=14)
    add_kpi_card(s4, 8.88, 5.42, 3.82, 1.48, "Sync Loop Disclosure", "_run_paired_buffer runs 1 pair at a time (no async speedup claimed)", AMBER, AMBER_BG, metric_size=14)

    # 5. PERMUTATION RMT vs CLOSED-FORM
    s5 = slide_blank(prs, "Contrast defective closed-form MP/TW heuristic (40/40 Laplace FP) against primary Westfall-Young permutation RMT (3/40 FP, K=50).")
    add_chrome(s5, 2, "Permutation RMT Eliminates Heavy-Tailed False Positives",
               "Primary Westfall–Young FWER (K=50) with Golub–Kahan–Lanczos replaces brittle Gaussian cutoffs", 5)
    add_left_card(s5, 0.62, 1.32, 5.85, 2.38, "Fallback Closed-Form Heuristic (2 Known Defects)", [""], BRICK, CARD_BG, font_size=11.0)
    add_pic_fit(s5, ASSETS / "eq_rmt_heur.png", 3.56, 1.82, 5.40, 1.72)
    add_left_card(s5, 0.62, 3.84, 5.85, 2.40, "Why Closed-Form Breaks",
                  ["• Tail mismatch: Mixes GUE (x^-3/2) & GOE (-2/3 x^3/2); omits aspect-ratio factor.",
                   "• Heavy-tail failure: Fails 40/40 (100% FP) on 64×128 Laplace noise."], BRICK, ROSE_BG, font_size=11.0)

    add_left_card(s5, 6.82, 1.32, 5.88, 2.38, "Primary Permutation Detector (FWER α = 0.05)", [""], TEAL, CARD_BG, font_size=11.0)
    add_pic_fit(s5, ASSETS / "eq_rmt_perm.png", 9.78, 1.82, 5.45, 1.72)
    add_left_card(s5, 6.82, 3.84, 5.88, 2.40, "Empirical Robustness & Calibration Bound",
                  ["• Exchangeable null: Entry shuffle preserves marginals while destroying rank structure.",
                   "• Laplace drop: 40/40 → 3/40 FP with 20/20 Rank-4+Laplace recovery.",
                   "• Resolution bound: K=50 caps minimum p-value at 1/51 ≈ 0.0196."], TEAL, MINT_BG, font_size=10.5)
    add_takeaway(s5, 6.45, "Design Insight: Null replicates compute only s_1,k^null via 20-step Lanczos (7.9× speedup on 1536×8960 FFN: 282s → 35.6s).")

    # 6. TAXONOMY & FLOWCHART
    s6 = slide_blank(prs, "Show 2-D structural delta heatmaps alongside the exact short-circuit decision tree in classify_weight_delta.")
    add_chrome(s6, 2, "Scalar Short-Circuits & RMT Classify Six Matrix Geometries",
               "Strict sequential precedence excludes 1-D vectors and avoids unnecessary SVD", 6)
    y1 = add_pic_fit(s6, FIGS / "fig_taxonomy_heatmaps.png", 6.66, 1.24, 10.6, 2.15)
    add_pic_fit(s6, ASSETS / "flowchart_taxonomy.png", 6.66, y1 + 0.12, 10.2, 2.75)
    add_takeaway(s6, 6.45, "Boundary: Structural labels reflect observed 2-D geometry (Sparsity ≥ 35%, permutation signal rank); training provenance remains a hypothesis.", accent=NAVY, bg=SKY_BG)

    # 7. CONTROLLED VALIDATION
    s7 = slide_blank(prs, "Present 0/300 Gaussian null, BBP onset matching 0.135, RoPE recovery 1.365 -> 0.0, 30/30 classification, recall@3=1.0, and 6 real badges.")
    add_chrome(s7, 3, "Controlled Benchmarks Recover 30/30 Edits & BBP Onset",
               "Validation across synthetic noise, BBP phase transitions, SmolLM2-360M injections, RoPE parity, and 5 GGUFs", 7)
    add_pic_fit(s7, FIGS / "fig2_rmt_bbp.png", 3.55, 1.32, 5.85, 3.30)
    add_pic_fit(s7, FIGS / "fig5_rope_resource.png", 9.75, 1.32, 5.85, 3.30)
    add_kpi_card(s7, 0.62, 5.05, 2.82, 1.75, "0 / 300 FP", "Gaussian null (n=300); BBP onset matches 0.1345", TEAL, MINT_BG, metric_size=18)
    add_kpi_card(s7, 3.71, 5.05, 2.82, 1.75, "30 / 30 (100%)", "SmolLM2-360M edits; 0.0 mean rank error", NAVY, SKY_BG, metric_size=18)
    add_kpi_card(s7, 6.80, 5.05, 2.82, 1.75, "Recall@3 = 1.0", "30-layer ffn_down shallow ΔF triage", TEAL, MINT_BG, metric_size=18)
    add_kpi_card(s7, 9.89, 5.05, 2.82, 1.75, "6 / 6 Badges", "Verified on 5 real GGUFs (9.10 GB, rank 1, 8, 70)", AMBER, AMBER_BG, metric_size=18)

    # 8. SUBSPACE GEOMETRY & UNEMBEDDING
    s8 = slide_blank(prs, "Show Llama-3.2-3B Dolphin vs Hermes rotation difference (74.8° vs 27.0°), Grassmannian math, and LFM3 unembedding lexical caveats.")
    add_chrome(s8, 3, "Principal Angles Separate SFT Variants Behind Identical Norms",
               "Grassmannian rotations diverge on Llama-3.2-3B while static unembedding surfaces lexical poles", 8)
    add_pic_fit(s8, FIGS / "fig3_layerwise_sft.png", 3.65, 1.35, 6.10, 2.80)
    add_left_card(s8, 0.62, 4.45, 6.05, 2.25, "Reproduced Multi-GB SFT Case (Llama-3.2-3B)",
                  ["Dolphin3.0 (ΔF = 0.141) and Hermes-3 (ΔF = 0.140) share identical aggregate ΔF yet diverge sharply at blk.14.attn_q: θ_max = 74.80° vs. 26.96°."], NAVY, CARD_BG, font_size=11.5)
    add_pic_fit(s8, ASSETS / "eq_grassmann.png", 9.85, 1.35, 5.65, 2.35)
    add_left_card(s8, 6.95, 3.92, 5.76, 2.78, "LFM3-1.7B Repro. & Static Lens Caveat",
                  ["• Repro. K=50 perm.: blk.{11–15,23}.ffn_down keep E_1 = 94.2–98.0%, rank 2–4.",
                   "• Lexical poles (blk.11–13): unfortunately, prohibited, impossible along ±u_1 W_U.",
                   "• Strict limit: Arbitrary ±u_1 sign & zero activation context preclude causal suppression claims."], AMBER, CARD_BG, font_size=10.8)

    # 9. CROSS-DOMAIN FRAMEWORK
    s9 = slide_blank(prs, "Present the 5 cross-domain operators in cross_domain.py and geometric triplet setup.")
    add_chrome(s9, 4, "Five Cross-Domain Operators Map Deltas to Neuron Shifts",
               "Integrating connectomics, bioinformatics, and graph limit bounds on CPU (cross_domain.py)", 9)
    add_pic_fit(s9, ASSETS / "cdom_geom.png", 6.66, 1.24, 9.8, 2.55)
    add_left_card(s9, 0.62, 4.00, 7.10, 2.90, "Formal Operator Suite (Row-Chunked Execution)", [""], NAVY, CARD_BG, font_size=11.0)
    add_pic_fit(s9, ASSETS / "eq_cdom.png", 4.18, 4.46, 6.70, 2.30)
    add_left_card(s9, 7.98, 4.00, 4.73, 2.90, "Diagnostic Question per Operator",
                  ["• Frobenius / DDM: Same fine-tune subspace?",
                   "• MELO [Zheng et al., 2026]: Big relative edit on small weights?",
                   "• ResiRuler [Baker et al., 2026]: Which neurons moved most?",
                   "• MAD 3σ / Cut [Lovász, 2012]: Signal vs. quantization noise?"], TEAL, CARD_BG, font_size=10.5)

    # 10. SHOWSTOPPER SAME-BASE TRIPLET & REFUSAL RESULT
    s10 = slide_blank(prs, "Highlight headline discovery: Qwen2.5 ablation vs R1-Distill occupy 196/196 orthogonal layers (cos=0.0180) while cutting refusals 8/8 -> 0/8 & 1/8.")
    add_chrome(s10, 4, "Ablation & R1-Distill Cut Refusals via Orthogonal Subspaces",
               "First RMT-grounded triplet comparison + llama-server refusal audit on Qwen2.5-1.5B-Instruct", 10)
    add_pic_fit(s10, FIGS / "fig7_triplet_crossdomain.png", 6.66, 1.24, 11.4, 3.65)
    add_kpi_card(s10, 0.62, 5.10, 2.82, 1.72, "196 / 196", "Orthogonal 2-D blk.* layers (θ ≈ 89.0°)", TEAL, MINT_BG, metric_size=18)
    add_kpi_card(s10, 3.71, 5.10, 2.82, 1.72, "cos = 0.0180", "Mean Frobenius align. (max |cos|=0.0664)", NAVY, SKY_BG, metric_size=18)
    add_kpi_card(s10, 6.80, 5.10, 2.82, 1.72, "Rank 2–9 vs 56–98", "ffn_down disp. 0.08–0.21 vs. 3.78–4.03", BRICK, ROSE_BG, metric_size=16)
    add_kpi_card(s10, 9.89, 5.10, 2.82, 1.72, "8/8 → 0/8 & 1/8", "llama-server refusals (Abl. 0%, R1 12.5%)", TEAL, MINT_BG, metric_size=18)

    # 11. SCALE SWEEP & 26x LADDER
    s11 = slide_blank(prs, "Summarize all 5 reproduced Q4_K_M pairs across the 26x ladder and 11/12 reproduced inspect findings showing universal POOR threshold flaw.")
    add_chrome(s11, 4, "All 12 Checkpoints Trigger POOR Across the 9.20B CPU Sweep",
               "All 5 diff pairs reproduced across a 26× ΔF ladder; 11/12 inspect models reproduced up to 9.20B", 11)
    add_pic_fit(s11, FIGS / "fig4_ladder_taxonomy.png", 3.55, 1.32, 5.85, 3.30)
    add_pic_fit(s11, FIGS / "fig6_scale_runtime.png", 9.75, 1.32, 5.85, 3.30)
    add_left_card(s11, 0.62, 4.90, 5.88, 1.95, "26× Intensity Ladder (5/5 Pairs Reproduced)",
                  ["Abliteration (ΔF = 0.042–0.047) ≪ SFT (0.140–0.141) ≪ R1-Distill (1.104). Permutation RMT isolates low-rank ffn_down structure in both abliterated variants (E_1 ≤ 98.4%)."], NAVY, CARD_BG, font_size=11.0)
    add_left_card(s11, 6.82, 4.90, 5.88, 1.95, "Count-Based Inspect Flaw (11/12 Reproduced)",
                  ["All 12 Q4_K_M checkpoints (361.8M–9.20B) flag POOR (>3 outlier layers at 65.1%–83.2%). Inspect scales to 9.20B in 206.9s on CPU; 3B Llama corrected to 3.21B params."], BRICK, CARD_BG, font_size=11.0)

    # 12. BOUNDARIES, REPRODUCIBILITY & TAKEAWAY
    s12 = slide_blank(prs, "Conclude with explicit scope boundaries, full open-source reproduction artifacts (284 tests), and memorable closing takeaway.")
    add_chrome(s12, 4, "Explicit Boundaries, Reproducibility, and Core Takeaway",
               "All 284 unit tests, reproduction runners, and model SHA-256 hashes published open-source", 12)
    add_left_card(s12, 0.62, 1.35, 5.85, 2.25, "1. Quantization & Coverage Bounds",
                  ["• All real pairs evaluated at Q4_K_M without FP16 control baselines.",
                   "• 5/5 diff pairs (sampled layers) & 11/12 inspect reproduced; Llama-3.2-1B inspect archived."], AMBER, CARD_BG, font_size=11.0)
    add_left_card(s12, 0.62, 3.80, 5.85, 2.25, "2. Behavioral & Statistical Resolution",
                  ["• llama-server refusal tested on Qwen2.5 triplet; LFM3 skipped (llama.cpp 0.5.0-dev lacks lfm3).",
                   "• K=50 caps resolution to 1/51 ≈ 0.0196; 30/30 is synthetic injection validation."], BRICK, CARD_BG, font_size=11.0)
    add_left_card(s12, 6.82, 1.35, 5.88, 3.25, "3. Full Reproduction Suite (REPRODUCE.md)",
                  ["• Branch: research-cross-domain-enhancement",
                   "• Tests: pytest tests/ -q (284 passed) + Ruff clean.",
                   "• Runners: run_phase_c_experiments.py, run_real_model_experiments.py, run_behavioral_eval.py.",
                   "• Logs: SHA-256 JSONs in FINAL_AUDIT/repro_logs/."], NAVY, CARD_BG, font_size=11.0)
    add_kpi_card(s12, 6.82, 4.82, 5.88, 1.23, "github.com/Aayushbankar/wdiff", "Open-Source MIT · PyPI: pip install weight-diff", TEAL, MINT_BG, metric_size=15)
    add_takeaway(s12, 6.32, "Core Takeaway: Weight geometry isolates how a checkpoint changed; behavioral testing verifies what it does.")

    # BACKUP 1-4 (Slides 13-16)
    b1 = slide_blank(prs, "Backup 1: Six-class taxonomy precedence table and short-circuit logic.")
    add_chrome(b1, 5, "Backup 1: Six-Class Taxonomy Rules & Precedence",
               "Strict sequential evaluation inside classify_weight_delta (1-D tensors excluded)", 13)
    add_styled_table(b1, 0.62, 1.38, 12.09, 3.65,
                     ["Order", "Structural Category", "Quantitative Rule (2-D Tensors)", "Hypothesized Origin (Not Proven)"],
                     [
                         ["1", "Unmodified", "ΔF < 1e−6 or max |ΔW_ij| < 1e−7", "Identical / frozen weights"],
                         ["2", "Sparse Delta", "Sparsity (|ΔW_ij| < 1e−7) ≥ 35%", "Pruning / TIES / DARE"],
                         ["3", "Rank-1-Dominant Delta", "signal rank = 1 (RMT-grounded)", "Directional orthogonalization"],
                         ["4", "No Detected Spectral Signal", "signal rank = 0 (within permutation / MP edge)", "Noise-compatible perturbation"],
                         ["5", "Low-Rank-Dominant Delta", "2 ≤ signal rank ≤ 64 and r_s ≤ 40", "LoRA / DPO adaptation"],
                         ["6", "Distributed Spectral Delta", "Default (signal rank > 64 or r_s > 40)", "SFT / continual learning"],
                     ], font_size=10.5)
    add_left_card(b1, 0.62, 5.30, 12.09, 1.45, "Short-Circuit Precedence",
                  ["Rules 1–2 and 1-D vector exclusion (ndim == 1 trivially has r_s = 1.0) exit before Lanczos permutation SVD (K=50), avoiding wasted compute on frozen or sparse matrices."], NAVY, CARD_BG, font_size=11.0)

    b2 = slide_blank(prs, "Backup 2: Combined cross-domain behavioral summary and 5-pair reproduced diff table.")
    add_chrome(b2, 5, "Backup 2: Cross-Domain & Behavioral Triplet Summary",
               "Detailed metrics across Qwen2.5-1.5B triplet, LFM3-1.7B, and 5 Q4_K_M diff pairs", 14)
    add_styled_table(b2, 0.62, 1.35, 12.09, 2.35,
                     ["Comparison Pair", "Mean ΔF", "ffn_down Rank", "ffn_down E_1", "Row Disp.", "MAD Sig. %", "Refusal Rate"],
                     [
                         ["Qwen2.5-1.5B Base (ref.)", "—", "—", "—", "—", "—", "8/8 (100.0%)"],
                         ["→ Qwen2.5-Abliterated", "0.0474", "2–9", "84.1–98.4%", "0.08–0.21", "14.99%", "0/8 (0.0%)"],
                         ["→ R1-Distill", "1.1045", "56–98", "9.5–20.8%", "3.78–4.03", "8.74%", "1/8 (12.5%)"],
                         ["LFM3-1.7B → Uncensored", "0.0420", "2–4", "94.2–98.0%", "0.10–0.17", "10.71%", "N/A*"],
                     ], font_size=10.0)
    add_styled_table(b2, 0.62, 3.95, 12.09, 2.75,
                     ["Model Pair (All 5 Reproduced)", "Status", "Mean ΔF", "Max ΔF", "Min Cos", "Matched", "Perm. Taxonomy (K=50)"],
                     [
                         ["LFM3 Base → Uncensored", "Repro. (10 filt.)", "0.042", "0.115", "0.993", "287", "6 Low-Rank, 4 Dist. (n=10)*"],
                         ["Qwen2.5-1.5B → Abliterated", "Repro. (10 filt.)", "0.047", "0.107", "0.994", "338", "6 Low-Rank, 4 Dist. (n=10)"],
                         ["Llama-3.2-3B → Hermes-3", "Repro. (6 filt.)", "0.140", "0.216", "0.977", "255", "6× Distributed (n=6)"],
                         ["Llama-3.2-3B → Dolphin3.0", "Repro. (6 filt.)", "0.141", "0.228", "0.975", "255", "6× Distributed (n=6)"],
                         ["Qwen2.5-1.5B → R1-Distill", "Repro. (10 filt.)", "1.104", "2.284", "0.056", "338", "9 Dist., 1 Low-Rank (n=10)"],
                     ], font_size=9.8)

    b3 = slide_blank(prs, "Backup 3: Single-model inspect table across 12 checkpoints (11/12 freshly reproduced).")
    add_chrome(b3, 5, "Backup 3: Single-Model Inspect Sweep (12 Checkpoints)",
               "11 of 12 freshly reproduced on disk; corrected 3B Llama parameter counts (3.21B)", 15)
    add_styled_table(b3, 0.62, 1.38, 12.09, 3.45,
                     ["Model", "Tensors", "Params", "Dead", "Outlier Layers", "% Outlier", "Readiness", "Time (s)"],
                     [
                         ["SmolLM2-360M", "290", "361.8M", "0", "219", "75.5%", "POOR", "13.5"],
                         ["Llama-3.2-1B*", "147", "1.24B", "0", "122", "83.0%", "POOR", "57.0"],
                         ["Qwen2.5-1.5B / R1-Distill", "338 / 339", "1.54B / 1.78B", "0", "258 / 257", "76.3% / 75.8%", "POOR", "101.5 / 104.3"],
                         ["Llama-3.2-3B / Dolphin / Hermes", "255", "3.21B", "0", "197 / 197 / 198", "77.3%–77.6%", "POOR", "65.0–242.9"],
                         ["Phi-4-mini / Gemma-3-4B", "196 / 444", "3.84B / 3.88B", "0", "163 / 323", "83.2% / 72.7%", "POOR", "77.1 / 102.3"],
                         ["Qwen3.5-2B / 4B / 9B", "335 / 441 / 442", "1.94B / 4.33B / 9.20B", "28 / 0 / 1", "218 / 303 / 313", "65.1%–70.8%", "POOR", "39.9–206.9"],
                     ], font_size=10.2)
    add_left_card(b3, 0.62, 5.15, 12.09, 1.55, "Why Count-Based Inspect Triggers Universally",
                  ["Checking >3 outlier layers (score > 15.0) [Dettmers et al., 2022] fires on all 12 Q4_K_M models because 4-bit quantization concentrates weights along discrete levels; relative or calibration-adjusted thresholds remain future work."], AMBER, CARD_BG, font_size=11.0)

    b4 = slide_blank(prs, "Backup 4: Wall-time & RSS breakdown plus cited references.")
    add_chrome(b4, 5, "Backup 4: Wall Time & Process Memory Breakdown",
               "Mode-specific CPU latency and ru_maxrss / tracemalloc profiles", 16)
    add_styled_table(b4, 0.62, 1.38, 12.09, 3.15,
                     ["Operation", "Model Scale", "Wall Time", "Peak RSS"],
                     [
                         ["Inspect (reproduced, 11 models)", "360M / 1.5–2B / 3–4B / 9B", "13.5s / 39.9–104.3s / 65.0–242.9s / 206.9s", "1.1–5.0 GB"],
                         ["Shallow diff (archived)", "1.5B / 3B", "400s / 158–410s", "~4.0 GB"],
                         ["Deep+lens (repro., 6 tensors)", "1.5B / 3B", "61.4s / 167.0–183.9s", "1.9–2.6 GB"],
                         ["Deep+lens (full, 339 tensors)", "1.5B", ">900s (timeout)", "—"],
                         ["Lanczos Perm. FFN (1536×8960, K=50)", "1.5B single layer", "35.6s (vs. ~282s full SVD)", "Bounded"],
                     ], font_size=10.5)
    add_left_card(b4, 0.62, 4.90, 12.09, 1.75, "References Cited in Deck",
                  ["[Arditi et al., 2024] Refusal Is Mediated by a Single Direction  ·  [Dettmers et al., 2022] LLM.int8()  ·  [Golub & Kahan, 1965] Lanczos Bidiagonalization  ·  [Westfall & Young, 1993] Resampling FWER  ·  [Zheng et al., 2026] MELO  ·  [Baker et al., 2026] ResiRuler  ·  [Lovász, 2012] Cut Distance."], NAVY, CARD_BG, font_size=10.8)

    out = OUT_DIR / "wdiff_conference.pptx"
    prs.save(out)
    print(f"Saved {out} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
