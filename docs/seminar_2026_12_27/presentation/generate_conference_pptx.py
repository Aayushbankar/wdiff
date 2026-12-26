#!/usr/bin/env python3
"""
Generate the 12-slide editable PowerPoint Conference Deck (PPTX)
matching the exact Attention-Is-All-You-Need editorial paper palette
(#FFFFFF canvas, #1D4ED8 Royal Blue, #0F766E Teal, #0F172A Ink, #94A3B8 borders)
and strictly synchronized with wdiff_conference.tex & SPEAKER_NOTES.md.
"""

from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").exists():
            return p
    return Path("/mnt/work/projects/wdiff")


REPO_ROOT = _find_repo_root()
OUT_DIR = Path(__file__).resolve().parent
FINAL_CONF = REPO_ROOT / "FINAL_REVISION" / "PRESENTATIONS" / "CONFERENCE"
CONF_ASSETS = FINAL_CONF / "source" / "assets"
FIGS = REPO_ROOT / "docs" / "seminar_2026_12_27" / "paper" / "figures"

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLATE_BG = RGBColor(0xF8, 0xFA, 0xFC)
INK = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
RULE = RGBColor(0xCB, 0xD5, 0xE1)
BORDER = RGBColor(0x94, 0xA3, 0xB8)

BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
MINT_BG = RGBColor(0xF0, 0xFD, 0xF4)
CORAL = RGBColor(0xDC, 0x26, 0x26)

FONT_SERIF = "TeX Gyre Termes"
FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"
TOTAL_SLIDES = 12


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def set_white_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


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


def add_textbox(
    slide, left, top, width, height, text="", size=13, color=INK, bold=False, italic=False,
    font=FONT_SANS, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.22
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_eqcard(slide, left, top, w, h, title, body, accent=BLUE, bg=SLATE_BG):
    add_rect(slide, left, top, w, h, bg, border_rgb=BORDER, border_pt=0.6)
    add_rect(slide, left, top, 0.055, h, accent)
    add_textbox(slide, left + 0.18, top + 0.12, w - 0.30, 0.25, title, size=10.5, color=accent, bold=True)
    add_textbox(slide, left + 0.18, top + 0.40, w - 0.30, h - 0.50, body, size=12, color=SLATE)


def add_header(slide, tag: str, title: str, idx: int):
    set_white_bg(slide)
    add_textbox(slide, 0.65, 0.30, 9.5, 0.25, f"WEIGHTDIFF (wdiff)   |   {tag}", size=10, color=MUTED, bold=True)
    add_textbox(slide, 11.4, 0.30, 1.28, 0.25, f"{idx} / {TOTAL_SLIDES}", size=10, color=MUTED, bold=True, align=PP_ALIGN.RIGHT)
    add_textbox(slide, 0.65, 0.58, 12.03, 0.55, title, size=22, color=INK, bold=True, font=FONT_SERIF)
    add_rect(slide, 0.65, 1.20, 12.03, 0.015, RULE)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def build_deck() -> Presentation:
    prs = new_prs()
    blank = prs.slide_layouts[6]

    # SLIDE 1: EDITORIAL TITLE
    s1 = prs.slides.add_slide(blank)
    set_white_bg(s1)
    add_rect(s1, 0.65, 0.85, 12.03, 0.04, BLUE)
    add_textbox(s1, 0.65, 1.25, 12.03, 0.30, "RESEARCH PAPER PRESENTATION   ·   weight-diff 0.4.4 (main)",
                size=11.5, color=BLUE, bold=True)
    add_textbox(s1, 0.65, 1.75, 12.03, 0.95, "git diff for Large Language Models",
                size=40, color=INK, bold=True, font=FONT_SERIF)
    add_textbox(s1, 0.65, 2.75, 11.8, 0.70,
                "WeightDiff (wdiff): A CPU-Oriented Weight-Space Auditing Workflow for Inspecting LLM Fine-Tunes",
                size=18, color=SLATE, font=FONT_SERIF)
    add_rect(s1, 0.65, 3.85, 12.03, 0.015, RULE)
    add_textbox(s1, 0.65, 4.25, 6.2, 0.35, "Aayush Bankar", size=16, color=INK, bold=True, font=FONT_SERIF)
    add_textbox(s1, 0.65, 4.65, 6.2, 0.65,
                "Independent Researcher · github.com/Aayushbankar/wdiff\nDecember 27, 2026",
                size=12, color=MUTED)
    add_eqcard(s1, 7.25, 4.20, 5.43, 1.35, "VERIFIED ARTIFACTS",
               "1.366 -> 0.000 RoPE Parity   ·   40/40 -> 0-1/40 Hetero. FPs\n290 pytest tests passing   ·   MIT License",
               accent=TEAL)
    set_notes(s1, "Slide 1: git diff for Large Language Models — introduce WeightDiff as CPU-oriented structural auditing.")

    # SLIDE 2: THE PROBLEM
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "01 PROBLEM", "Aggregate Norms Hide Structure: Same Distance (ΔF = 0.08), Different Worlds", 2)
    add_picture_fit(s2, CONF_ASSETS / "slide2_same_norm_three_worlds.png", 0.65, 1.35, 12.03, 4.20)
    add_eqcard(s2, 0.65, 5.75, 12.03, 1.25, "WHY RAW NORMS AND BENCHMARKS ARE INSUFFICIENT",
               "Black-box benchmarks miss silent parameter edits, while Frobenius distance (||ΔW||_F / ||W_A||_F) collapses rank-1 spikes, compact subspaces, and diffuse noise into an identical scalar.",
               accent=TEAL, bg=MINT_BG)
    set_notes(s2, "Slide 2: Same Frobenius norm (0.08) hides Rank-1 spike vs compact subspace vs diffuse noise.")

    # SLIDE 3: RELATED WORK
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "02 RELATED WORK", "WeightDiff Unifies Static Cross-Format Auditing Without GPU Inference", 3)
    headers = ["Tool / Paper", "Mode", "RoPE Parity", "RMT Null", "Geometry / Descriptors"]
    rows = [
        ("WeightWatch (ICLR 2026)", "Activation hooks", "Same-arch", "No", "Leading ΔW cosine"),
        ("DIT (ICLR 2026)", "Trained LoRA", "Same-arch", "No", "NL diff narration"),
        ("MergeKit (EMNLP 2024)", "Out-of-core merge", "No", "No", "SLERP / TIES / DARE"),
        ("deltaw", "Tensor VCS", "No", "No", "Optional leading SVD"),
        ("WeightWatcher (JMLR 2021)", "Single-model scan", "No", "Power-law ESD", "Layer quality only"),
        ("WeightDiff (wdiff, MIT)", "Sync mmap CPU", "Exact P_RoPE^-1", "sign_flip (K=50)", "Grassmann + 6 cross-domain"),
    ]
    tbl = s3.shapes.add_table(len(rows) + 1, 5, Inches(0.65), Inches(1.48), Inches(12.03), Inches(4.05)).table
    col_widths = [3.15, 2.15, 1.85, 2.05, 2.83]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ci, h in enumerate(headers):
        c = tbl.cell(0, ci)
        c.fill.solid()
        c.fill.fore_color.rgb = SLATE_BG
        p = c.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_SANS
        p.font.size = Pt(11.5)
        p.font.bold = True
        p.font.color.rgb = INK
    for ri, row in enumerate(rows, start=1):
        is_ours = ri == len(rows)
        for ci, val in enumerate(row):
            c = tbl.cell(ri, ci)
            c.fill.solid()
            c.fill.fore_color.rgb = MINT_BG if is_ours else WHITE
            p = c.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_SANS
            p.font.size = Pt(11.5)
            p.font.bold = is_ours
            p.font.color.rgb = TEAL if (is_ours and ci in (2, 3)) else (BLUE if is_ours else SLATE)
    add_eqcard(s3, 0.65, 5.75, 12.03, 1.25, "RESEARCH POSITIONING",
               "Rather than claiming new isolated primitives, wdiff integrates cross-format alignment, randomization RMT, subspace geometry, and cross-domain matrix operators into one reproducible CPU workflow.",
               accent=BLUE)
    set_notes(s3, "Slide 3: Positioning against WeightWatch (ICLR '26), DIT (ICLR '26), MergeKit, deltaw, WeightWatcher.")

    # SLIDE 4: ARCHITECTURE & ROPE COORDINATE DIAGRAM
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "03 ARCHITECTURE & COORDINATE PARITY", "Synchronous mmap Streaming & Exact RoPE Coordinate Alignment", 4)
    add_picture_fit(s4, FIGS / "fig1_arch.png", 0.65, 1.35, 12.03, 3.60)
    add_eqcard(s4, 0.65, 5.15, 5.85, 1.65, "COORDINATE INVARIANCE (P_RoPE^-1)",
               "1.366 -> 0.000 relative ΔF on identical float32 attn_q (cos: 0.067 -> 1.000; attn_k: 1.370 -> 0.000).",
               accent=CORAL)
    add_eqcard(s4, 6.83, 5.15, 5.85, 1.65, "BOUNDED CPU MEMORY FOOTPRINT",
               "168.47 MB peak Python heap (474.22 MB process RSS) on SmolLM2 blk.15 (960x2560, 13.69s).",
               accent=TEAL, bg=MINT_BG)
    set_notes(s4, "Slide 4: Synchronous mmap streaming architecture + RoPE deinterleaving 1.366 -> 0.000.")

    # SLIDE 5: THE CONTRADICTION
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "04 STATISTICAL CONTRADICTION", "Textbook Noise Detectors Failed 40/40 Times on Real Weight Noise", 5)
    add_picture_fit(s5, CONF_ASSETS / "slide5_rmt_contradiction.png", 0.65, 1.42, 7.75, 5.45)
    add_eqcard(s5, 8.65, 1.65, 4.03, 2.35, "1. HEAVY TAILS BREAK MP",
               "Closed-form Marchenko-Pastur assumes uniform Gaussian noise.\n\nOn heavy-tailed Laplace noise, it fires 40 / 40 false alarms.",
               accent=CORAL)
    add_eqcard(s5, 8.65, 4.25, 4.03, 2.35, "2. UNEVEN SCALES BREAK SHUFFLING",
               "Entry-wise permutation destroys row/column variance profiles -> 40 / 40 FPs and 66-67 fake ranks in real LFM3 attn_q.",
               accent=CORAL)
    set_notes(s5, "Slide 5: Closed-form MP fails 40/40 on Laplace; entry_permutation fails 40/40 on heteroscedastic noise.")

    # SLIDE 6: THE SIGN-FLIP SOLUTION (BALANCED TOP CURVES + BOTTOM CARDS)
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "05 CORE METHODOLOGICAL FIX", "Flip Signs, Not Positions: Spectral Bulk, BBP Transition & 0-1/40 FPs", 6)
    add_picture_fit(s6, FIGS / "fig2_rmt_bbp.png", 0.65, 1.35, 12.03, 3.60)
    add_eqcard(s6, 0.65, 5.15, 5.85, 1.65, "SINGLE-STEP MAX-SV TEST (K = 50)",
               "p_i = (1 + #{k : s_{1,k}^null >= s_i^obs}) / (1 + K)   [p_min = 1/51]\n"
               "Preserves row/col scale; cuts heteroscedastic FPs from 40/40 -> 0-1/40.",
               accent=BLUE)
    add_eqcard(s6, 6.83, 5.15, 5.85, 1.65, "CPU LANCZOS ACCELERATION",
               "20/20 exact Rank-4 + Laplace recovery. Solving only s_1^null via 24-step Lanczos runs 1536x8960 in 19.13s (vs. 302.2s full SVD).",
               accent=TEAL, bg=MINT_BG)
    set_notes(s6, "Slide 6: sign_flip drops heteroscedastic FPs 40/40 -> 0-1/40; 20/20 Rank-4 recovery; 19.13s Lanczos.")

    # SLIDE 7: TAXONOMY DECISION FLOWCHART & CONTROLLED VALIDATION
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "06 TAXONOMY FLOWCHART & CONTROLLED VALIDATION", "Short-Circuit Structural Classification Achieves 97.2% Controlled Recovery", 7)
    add_picture_fit(s7, CONF_ASSETS / "conf_flowchart_taxonomy.png", 0.65, 1.38, 12.03, 3.65)
    add_eqcard(s7, 0.65, 5.20, 5.85, 1.60, "CORRECTED ENERGY & RANK METRICS",
               "E_1 = sigma_1^2 / ||ΔW||_F^2 uses the full matrix norm (never top-16); separates r_s vs. Shannon r_eff.",
               accent=BLUE)
    add_eqcard(s7, 6.83, 5.20, 5.85, 1.60, "SMOLM2-360M INJECTION SUITE (NO PROVENANCE PROOF)",
               "29/30 (5-class, 96.7%), 35/36 (6-class, 97.2%), and 1.0 Recall@3/6/12 triage.",
               accent=TEAL, bg=MINT_BG)
    set_notes(s7, "Slide 7: Full-Frobenius E1, r_s vs r_eff, and 29/30 & 35/36 SmolLM2-360M recovery.")

    # SLIDE 8: NOVELTY — GEOMETRY & CROSS-DOMAIN
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "07 NOVELTY: GEOMETRY & CROSS-DOMAIN DESCRIPTORS", "Subspace Angles & Structural Bioinformatics Localize What Norms Miss", 8)
    add_picture_fit(s8, CONF_ASSETS / "slide8_dolphin_hermes.png", 0.65, 1.42, 6.75, 5.45)
    add_eqcard(s8, 7.65, 1.55, 5.03, 5.20, "SIX CROSS-DOMAIN & GEOMETRIC OPERATORS",
               "1. Grassmannian & Uhlmann: Isolates Dolphin3.0 (74.8 deg) vs. Hermes-3 (27.0 deg) at identical ΔF ≈ 0.14.\n\n"
               "2. MELO Relative Change: Median 0.016-0.097 avoids 1356x blowup on near-zero entries.\n\n"
               "3. ResiRuler Neuron L2: Ablation 0.07-0.21 vs. R1 3.78-4.03.\n\n"
               "4. PDBFlex / MAD / Row-Col L1 / Static Lens: Cosine alignment, MAD 3σ gating, induced L1 discrepancy (76-668), chunked W_U u_1 (<70 MB).",
               accent=BLUE)
    set_notes(s8, "Slide 8: Grassmannian angles (74.8 vs 27.0 deg) + MELO, ResiRuler, PDBFlex, MAD, L1, Static Lens.")

    # SLIDE 9: REAL MODELS I — SAME-BASE ABLATION
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "08 REAL MODELS I: SAME-BASE ABLATION", "Same-Base Abliteration Concentrates in ffn_down (Rank-1-Dominant)", 9)
    add_picture_fit(s9, CONF_ASSETS / "slide9_same_base_ablation.png", 0.65, 1.42, 7.65, 5.45)
    add_eqcard(s9, 8.55, 1.65, 4.13, 2.35, "LFM3 & QWEN ABLITERATED",
               "8/10 sampled LFM3 (E_1 = 22.4-50.4%) and 5/5 Qwen ffn_down layers (E_1 = 10.2-55.5%) trigger Rank-1-Dominant.",
               accent=TEAL, bg=MINT_BG)
    add_eqcard(s9, 8.55, 4.25, 4.13, 2.35, "ATTENTION FALSE RANKS CLEARED",
               "Under sign_flip, attn_q drops cleanly to sig_rank = 0 — removing 33-111 false ranks caused by entry_permutation.",
               accent=BLUE)
    set_notes(s9, "Slide 9: Same-base LFM3 and Qwen2.5-1.5B ablation concentrates in ffn_down while attn_q is sig_rank=0.")

    # SLIDE 10: REAL MODELS II — CROSS-CHECKPOINT CONTRAST
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "09 REAL MODELS II: CROSS-CHECKPOINT CONTRAST", "Qwen2.5-1.5B-Instruct (338) vs. R1-Distill (339): Unmatched Lineage", 10)
    add_picture_fit(s10, CONF_ASSETS / "slide10_r1_cosine.png", 0.65, 1.42, 7.35, 5.45)
    add_eqcard(s10, 8.25, 1.65, 4.43, 2.35, "CROSS-CHECKPOINT LINEAGE",
               "R1-Distill descends from Qwen2.5-Math-1.5B (+1 output.weight), yielding 8/10 Distributed updates (ΔF = 1.1045).",
               accent=BLUE)
    add_eqcard(s10, 8.25, 4.25, 4.43, 2.35, "LOW FLATTENED ALIGNMENT",
               "All 196/196 shared blk.* layers stay in low_alignment (mean cos = 0.0180, max = 0.0664) — distinct flattened directions, not proven subspace orthogonality.",
               accent=TEAL, bg=MINT_BG)
    set_notes(s10, "Slide 10: Cross-checkpoint Qwen2.5-1.5B-Instruct vs R1-Distill (from Qwen2.5-Math-1.5B); mean cos = 0.018.")

    # SLIDE 11: EXPLICIT BOUNDARIES
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10 METHODOLOGICAL BOUNDARIES", "Five Explicit Limits Surfaced by Our Integrity Audit", 11)
    add_eqcard(s11, 0.65, 1.55, 12.03, 1.60, "1. 4-BIT Q4_K_M CONFOUNDING  &  2. 12/12 POOR READINESS SATURATION",
               "All real diffs lack full-precision FP16 controls; single-model inspect flagged 12/12 Q4_K_M checkpoints POOR (65.1%-83.2% outlier layers), exposing saturation on 4-bit weights.",
               accent=CORAL)
    add_eqcard(s11, 0.65, 3.35, 12.03, 1.60, "3. BEHAVIORAL PROBE EXCLUDED (256-TOKEN TRUNCATION)",
               "An exploratory 8+4 prompt test cut off R1-Distill reasoning mid-thought on 3/4 controls (n=2, r=0.0, null PPL) and lacked lfm3 support; behavioral safety claims are removed.",
               accent=CORAL)
    add_eqcard(s11, 0.65, 5.15, 12.03, 1.60, "4. CONFIGURABLE HEURISTICS  &  5. CPU DEEP SWEEP COST (>900s)",
               "Thresholds (35% sparsity, r_s <= 40, 25 deg drift) await sensitivity sweeps; single layers run in 19.1s, while full 339-layer deep sweeps exceed 900s on CPU.",
               accent=BLUE)
    set_notes(s11, "Slide 11: Five explicit boundaries: Q4_K_M, 12/12 POOR, excluded 256-tok CoT probe, heuristics, >900s CPU.")

    # SLIDE 12: CONCLUSION
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11 CONCLUSION", "WeightDiff: git diff for LLMs — Built for CPU, Verified Honestly", 12)
    pillars = [
        ("1. ALIGN FIRST", "1.366 -> 0.000", "Exact RoPE deinterleaving and mmap 1-pair streaming prevent phantom layout errors."),
        ("2. FLIP SIGNS, NOT SEATS", "40/40 -> 0-1/40", "Single-step sign_flip (K=50) preserves row/col scale and runs in 19.1s via Lanczos."),
        ("3. AUDIT HONESTLY", "290 Tests Pass", "Unites geometry & cross-domain ops while bounding provenance & quantization limits."),
    ]
    for i, (t, m, d) in enumerate(pillars):
        px = 0.65 + i * 4.10
        add_eqcard(s12, px, 1.65, 3.83, 3.25, t, f"{m}\n\n{d}", accent=TEAL, bg=MINT_BG)
    add_eqcard(s12, 0.65, 5.20, 12.03, 1.65, "NEXT STEPS & REPRODUCIBILITY",
               "Roadmap: Matched-base FP16/BF16 pairs  ·  Threshold sensitivity analysis  ·  Un-truncated behavioral evals\n"
               "Code & Logs: github.com/Aayushbankar/wdiff  |  main (weight-diff 0.4.4)  |  REPRODUCE.md",
               accent=BLUE)
    set_notes(s12, "Slide 12: Align first, flip signs not seats, audit honestly. Roadmap + 290 tests.")

    return prs


def main() -> None:
    prs = build_deck()
    out_pres = OUT_DIR / "wdiff_conference.pptx"
    out_final = FINAL_CONF / "WeightDiff_Conference_Final.pptx"
    prs.save(out_pres)
    prs.save(out_final)
    print(f"Saved {len(prs.slides)}-slide Attention-paper-styled PPTX to:\n  {out_pres}\n  {out_final}")


if __name__ == "__main__":
    main()
