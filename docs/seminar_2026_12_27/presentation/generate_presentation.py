#!/usr/bin/env python3
"""
Generate the 17-slide conference presentation (PPTX) for WeightDiff (wdiff):
11 core slides (10-minute talk) + 6 technical backup slides, with full speaker notes.
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR.parent / "paper" / "figures"

# Restrained AIAYN-inspired palette
NAVY = RGBColor(0x1F, 0x5A, 0x8A)
CHARCOAL = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
TINT = RGBColor(0xF8, 0xFA, 0xFC)
WARN_RED = RGBColor(0x99, 0x1B, 0x1B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_MAIN = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank_slide(prs: Presentation, notes: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_header(slide, title: str, subtitle: str, page_num: int, backup: bool = False):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.24), Inches(12.0), Inches(0.46))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = CHARCOAL

    sb = slide.shapes.add_textbox(Inches(0.65), Inches(0.73), Inches(12.0), Inches(0.30))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = tf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_MAIN
    sp.font.size = Pt(12)
    sp.font.color.rgb = NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.07), Inches(12.033), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.14), Inches(9.5), Inches(0.24))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "WeightDiff (wdiff)  |  Weight-Space Forensics"
    fp.font.name = FONT_MAIN
    fp.font.size = Pt(9)
    fp.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.2), Inches(7.14), Inches(1.48), Inches(0.24))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"Backup {page_num - 11} / 6" if backup else f"{page_num} / 11"
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(9)
    pp.font.color.rgb = MUTED


def add_bullets(slide, left, top, width, height, items: list[str], font_size=13.5, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, text in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.color.rgb = CHARCOAL
        p.space_after = Pt(space_after)


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], font_size=10.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else TINT
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.color.rgb = CHARCOAL
    return tbl_shape


def add_panel(slide, left, top, width, height, heading: str, body: str, accent=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = TINT
    box.line.color.rgb = BORDER
    box.line.width = Pt(0.8)

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(4)

    p1 = tf.add_paragraph()
    p1.text = body
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(11.5)
    p1.font.color.rgb = CHARCOAL


def build_deck() -> None:
    prs = new_prs()

    # SLIDE 1 — Title
    s1 = blank_slide(
        prs,
        "MAIN POINT: Introduce wdiff as an inference-free, CPU-only weight inspection tool.\n"
        "SPOKEN (~45s): Open-weight fine-tuned LLMs often carry informal labels like 'abliterated' or 'distilled', yet we rarely inspect the weights themselves. WeightDiff (wdiff) brings structured weight-space inspection to standard CPU workstations without running inference.\n"
        "TRANSITION: Let's start with the auditability gap this addresses.\n"
        "Q&A: Q: Is wdiff a replacement for eval benchmarks? A: No—it complements behavioral evals by inspecting parameter structure.",
    )
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.95), Inches(11.4), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "WeightDiff (weight-diff)"
    p.font.name = FONT_MAIN
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    p2.text = "CPU-Only, Inference-Free Weight-Space Inspection\nfor Auditing LLM Fine-Tunes"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(24)
    p2.font.color.rgb = CHARCOAL
    p2.space_before = Pt(10)

    rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.95), Inches(4.55), Inches(7.8), Inches(0.015))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BORDER
    rule.line.fill.background()

    meta = s1.shapes.add_textbox(Inches(0.95), Inches(4.80), Inches(11.4), Inches(0.9))
    mtf = meta.text_frame
    mp1 = mtf.paragraphs[0]
    mp1.text = "Aayush Bankar"
    mp1.font.name = FONT_MAIN
    mp1.font.size = Pt(15)
    mp1.font.bold = True
    mp1.font.color.rgb = CHARCOAL
    mp2 = mtf.add_paragraph()
    mp2.text = "Independent Researcher  ·  aayushbankar42@gmail.com  ·  github.com/Aayushbankar/wdiff"
    mp2.font.name = FONT_MAIN
    mp2.font.size = Pt(12)
    mp2.font.color.rgb = MUTED
    mp2.space_before = Pt(4)

    # SLIDE 2 — The Problem
    s2 = blank_slide(
        prs,
        "MAIN POINT: Behavioral benchmarks cannot distinguish structural parameter edits.\n"
        "SPOKEN (~55s): When a model card says 'abliterated' or 'distilled', benchmarks like MMLU only test outputs. If we subtract Base from Fine-Tuned weights, fundamentally different edits—rank-1 orthogonalization, LoRA, or distillation—produce distinct matrix structures.\n"
        "TRANSITION: Why don't people already inspect weights this way? Three practical barriers stand in the way.\n"
        "Q&A: Q: Why not just run inference? A: Inference requires GPU memory and still cannot identify parameter rank or layout changes.",
    )
    add_header(s2, "The Auditability Gap in Open-Weight LLMs", "Behavioral benchmarks measure task outputs, not what changed inside the weights", 2)
    add_panel(s2, 0.65, 1.40, 2.3, 1.85, "Checkpoint A", "Base weights W_A^(ℓ)", CHARCOAL)
    add_panel(s2, 3.35, 1.40, 2.3, 1.85, "Checkpoint B", "Fine-tuned weights W_B^(ℓ)", CHARCOAL)
    add_panel(s2, 6.05, 1.40, 2.3, 1.85, "Weight Delta", "ΔW^(ℓ) = W_A^(ℓ) − W_B^(ℓ)", NAVY)
    add_panel(s2, 8.85, 1.30, 3.83, 0.62, "Rank-1 Dominant", "e.g., directional orthogonalization", NAVY)
    add_panel(s2, 8.85, 2.02, 3.83, 0.62, "Low-Rank", "e.g., adapter merge", NAVY)
    add_panel(s2, 8.85, 2.74, 3.83, 0.62, "Sparse / Distributed", "e.g., pruning / SFT / R1", NAVY)

    add_bullets(s2, 0.65, 3.85, 12.0, 1.7, [
        "Model cards claim 'abliterated,' 'uncensored,' or 'distilled' without verifiable weight-level evidence.",
        "Downstream scores (MMLU, GSM8K) cannot separate surgical rank-1 edits from broad SFT or distillation.",
    ], font_size=14, space_after=10)

    rq = s2.shapes.add_textbox(Inches(0.65), Inches(5.65), Inches(12.0), Inches(0.6))
    rqp = rq.text_frame.paragraphs[0]
    rqp.text = "Research Question: Can we isolate fine-tuning mechanisms in weight space without GPU inference?"
    rqp.font.name = FONT_MAIN
    rqp.font.size = Pt(15)
    rqp.font.bold = True
    rqp.font.color.rgb = NAVY

    # SLIDE 3 — Why Existing Inspection Is Insufficient
    s3 = blank_slide(
        prs,
        "MAIN POINT: Three concrete obstacles block naive weight diffing on CPU.\n"
        "SPOKEN (~50s): First, loading two multi-billion models into RAM crashes consumer machines. Second, SafeTensors and GGUF store RoPE query/key projections in incompatible layouts, causing 3-5x false divergence. Third, Frobenius norms alone hide rank structure.\n"
        "TRANSITION: Here is how wdiff addresses all three in one synchronous workflow.\n"
        "Q&A: Q: Does RoPE mismatch affect all layers? A: Only attention query and key projections, where RoPE rotations apply.",
    )
    add_header(s3, "Why Naive Weight Inspection Fails", "Three systems and statistical barriers on consumer CPU hardware", 3)
    add_panel(s3, 0.65, 1.55, 3.75, 4.7, "1. Host Memory Budgets", "Loading two multi-billion-parameter checkpoints simultaneously exhausts consumer RAM (~8 GiB).\n\nwdiff streams one matched tensor pair at a time from mmap-backed files.", NAVY)
    add_panel(s3, 4.79, 1.55, 3.75, 4.7, "2. RoPE Layout Mismatch", "HF SafeTensors: [-x_d/2:, x_:d/2]\nGGUF: [-x_1, x_0, -x_3, x_2, ...]\n\nIncompatible layouts create spurious 3–5× attention divergence in naive diffs.", WARN_RED)
    add_panel(s3, 8.93, 1.55, 3.75, 4.7, "3. Uncalibrated Metrics", "||ΔW_1||_F ≈ ||ΔW_2||_F does not imply equal rank structure.\n\nClosed-form Gaussian thresholds also fail under heavy-tailed or quantized deltas.", NAVY)

    # SLIDE 4 — The wdiff Approach
    s4 = blank_slide(
        prs,
        "MAIN POINT: wdiff pairs synchronous mmap streaming, Lanczos permutation RMT, and cross-domain descriptors.\n"
        "SPOKEN (~55s): Checkpoints stay memory-mapped. We align canonical tensor names, apply inverse RoPE permutation across formats, and pass one matched tensor pair at a time into a synchronous loop computing spectral, geometric, unembedding, and cross-domain descriptors.\n"
        "TRANSITION: What structural patterns does this pipeline classify?\n"
        "Q&A: Q: Why synchronous instead of multi-threaded ring buffering? A: v0.3.0 executes _run_paired_buffer synchronously to keep CPU memory predictable.",
    )
    add_header(s4, "The wdiff Architecture", "Synchronous mmap inspection, Lanczos RMT, and cross-domain descriptors", 4)
    s4.shapes.add_picture(str(FIG_DIR / "fig1_arch.png"), Inches(2.16), Inches(1.18), width=Inches(9.0))
    add_bullets(s4, 0.65, 5.02, 12.0, 1.85, [
        "Sequential execution: _run_paired_buffer processes one matched tensor pair at a time via mmap.",
        "RMT + Cross-Domain (--cross-domain): K=50 permutation FWER (20-step Lanczos, 4 threads) + Frobenius alignment, MELO, ResiRuler, and cut distance.",
        "Zero GPU requirement: Operates strictly on static weights using CPU-only NumPy/SciPy linear algebra.",
    ], font_size=11.5, space_after=5)

    # SLIDE 5 — What Does wdiff Detect?
    s5 = blank_slide(
        prs,
        "MAIN POINT: Six structural categories describe RMT-grounded 2-D matrix geometry, not proven training origin.\n"
        "SPOKEN (~50s): Each 2-D delta is classified sequentially into one of six structural categories—using 35% sparsity and permutation signal rank (signal rank = 1 vs 2-64 vs >64). Rules 1-2 and 1-D vectors short-circuit before SVD.\n"
        "TRANSITION: How well does the spectral detector behave in controlled experiments?\n"
        "Q&A: Q: What happens to 1-D bias tensors? A: They are excluded from 2-D rank rules because 1-D vectors trivially have stable rank 1.",
    )
    add_header(s5, "What Does wdiff Detect?", "Six RMT-grounded 2-D matrix categories (observed geometry, not proven origin)", 5)
    s5.shapes.add_picture(str(FIG_DIR / "fig_taxonomy_heatmaps.png"), Inches(0.65), Inches(1.45), width=Inches(12.0))
    add_bullets(s5, 0.65, 4.30, 12.0, 2.3, [
        "Observed Geometry vs. Origin: Categories reflect 2-D matrix structure (sparsity >= 35%, RMT signal rank, stable rank r_s), not proven training provenance.",
        "Strict Precedence: Evaluated sequentially 1 → 6 in classify_weight_delta; Rules 1–2 and 1-D exclusion short-circuit before SVD (exact rules in Backup 1).",
    ], font_size=13.5, space_after=10)

    # SLIDE 6 — Does the Method Work?
    s6 = blank_slide(
        prs,
        "MAIN POINT: Controlled tests verify RoPE parity, BBP onset, and Lanczos permutation on heavy tails.\n"
        "SPOKEN (~65s): RoPE parity drops divergence from 1.365 to 0.0. On Gaussian noise we see 0/300 false positives, whereas on heavy-tailed Laplace noise the closed-form detector fails 40/40 times. Our K=50 permutation test drops Laplace false positives to 3/40 with 20/20 Rank-4 recovery—and 20-step Lanczos cuts FFN layer runtime from 282s to 35.6s.\n"
        "TRANSITION: Next, we test the full classifier on real SmolLM2-360M weights with ground-truth injections.\n"
        "Q&A: Q: Why 3/40 on Laplace? A: With n=40 and K=50 permutations (min p = 1/51 ≈ 0.0196), 3/40 (CI [0.0157, 0.2039]) shows substantial robustness over 40/40.",
    )
    add_header(s6, "Does the Method Work? Controlled Verification", "RoPE parity, Gaussian null/BBP behavior, and Lanczos permutation on heavy tails", 6)
    s6.shapes.add_picture(str(FIG_DIR / "fig2_rmt_bbp.png"), Inches(0.85), Inches(1.22), width=Inches(11.6))
    add_bullets(s6, 0.65, 4.82, 5.8, 2.2, [
        "RoPE Parity: Float32 HF vs. GGUF drops ΔF from 1.365 to 0.0 (cos = 1.0).",
        "Gaussian Null & BBP: 0/300 detections (95% CI [0, 0.0122]) and BBP onset near 0.135 — not universal calibration.",
    ], font_size=11.8, space_after=6)
    add_bullets(s6, 6.75, 4.82, 5.9, 2.2, [
        "Heavy-Tailed Laplace: Closed-form fails 40/40; primary K=50 permutation cuts FP to 3/40 with 20/20 Rank-4 recovery.",
        "CPU Speedup: 20-step Lanczos (4 threads) cuts a 1536×8960 FFN layer from ~282s to 35.6s.",
    ], font_size=11.8, space_after=6)

    # SLIDE 7 — Controlled Validation
    s7 = blank_slide(
        prs,
        "MAIN POINT: 29/30 (5-class) & 35/36 (6-class) classification, recall@3=1.0 triage on SmolLM2-360M, plus 6-badge verification.\n"
        "SPOKEN (~55s): Injecting five known edit types across six real layers of SmolLM2-360M yields 29/30 (96.67%) accuracy—with one stochastic-noise false positive consistent with alpha=0.05—and 35/36 (97.22%) on the 6-class suite, plus recall@3/6/12 = 1.0 layer triage.\n"
        "TRANSITION: Beyond rank and sparsity, what can subspace geometry and unembedding projections show?\n"
        "Q&A: Q: Does 29/30 prove real-world fine-tune accuracy? A: No—it validates the rules on controlled synthetic injections in SmolLM2-360M.",
    )
    add_header(s7, "Controlled Validation on SmolLM2-360M-Instruct", "29/30 (5-class) & 35/36 (6-class) synthetic injection, triage, and badge checks", 7)
    add_table(
        s7, 0.65, 1.35, 12.03, 2.95,
        ["Injected Synthetic Edit (6 Layers × 5 Edits)", "Predicted Category", "Result", "Rank / Norm Accuracy"],
        [
            ["Rank-1 directional ablation", "Rank-1-Dominant", "6 / 6", "Signal rank = 1 exact"],
            ["Synthetic LoRA (r = 8)", "Low-Rank-Dominant", "6 / 6", "Signal rank = 8 (r_s = 8.0 ≤ 40)"],
            ["Magnitude pruning (35%–75% zeros)", "Sparse Delta", "6 / 6", "Rule 2 precedence (≥ 35%)"],
            ["Dense Gaussian perturbation", "No Detected Signal", "5 / 6", "1 FP -> Rank-1 (nominal α=0.05)"],
            ["Unmodified control", "Unmodified", "6 / 6", "max |ΔF̂ − ΔF| = 5.25e−7"],
        ],
        font_size=11.5,
    )
    add_bullets(s7, 0.65, 4.65, 12.0, 2.1, [
        "29/30 (96.67%, 95% CP CI [0.8278, 0.9992]) 5-class & 35/36 (97.22%, 95% CP CI [0.8547, 0.9993]) 6-class across blk.{1,15,28}.{attn_q,ffn_down}.",
        "Layer Triage: Ranking 30 ffn_down layers (3 rank-1 edits + 27 noise at ΔF=0.005) by shallow ΔF yields recall@3/6/12 = 1.0.",
        "Verified Badges on Real Models: All 6 badges verified across 5 GGUF models (SHA-256 verified).",
    ], font_size=12.5, space_after=8)

    # SLIDE 8 — Grassmannian & Unembedding
    s8 = blank_slide(
        prs,
        "MAIN POINT: Principal angles separate SFT variants at equal ΔF; static unembedding shows lexical associations only.\n"
        "SPOKEN (~55s): On Llama-3.2-3B, Dolphin3.0 and Hermes-3 have identical bulk ΔF (0.141 vs 0.140) yet diverge by 74.8° vs 27.0° rotation in blk.14.attn_q. On reproduced LFM3-1.7B, permutation RMT finds Low-Rank ffn_down energy (94-98%), while unembedding surfaces lexical associations—never causal suppression.\n"
        "TRANSITION: Now what happens when we compare two fundamentally different fine-tunes on the exact same base model?\n"
        "Q&A: Q: Why can't static unembedding prove refusal suppression? A: Singular vectors have ± sign ambiguity and lack forward-pass activation context.",
    )
    add_header(s8, "Subspace Geometry & Static Unembedding", "Principal angles separate SFT at equal ΔF; unembedding shows lexical associations only", 8)
    s8.shapes.add_picture(str(FIG_DIR / "fig3_layerwise_sft.png"), Inches(0.65), Inches(1.40), width=Inches(6.0))
    add_panel(
        s8, 0.65, 4.95, 6.0, 1.85,
        "Reproduced Case Study (Llama-3.2-3B)",
        "Dolphin3.0 vs. Hermes-3 share ΔF (0.141 vs. 0.140) yet diverge in leading subspace rotation at blk.14.attn_q: θ_max = 74.80° vs. 26.96°.",
        NAVY,
    )
    add_panel(
        s8, 6.90, 1.40, 5.78, 5.40,
        "Static Unembedding (ℓ = W_U u_1)",
        "• Projects leading left singular vector u_1 onto W_U in 4096-row chunks (<70 MB RAM).\n\n"
        "• Archived LFM3 blk.11–13 surfaces refusal-related poles (unfortunately, prohibited, impossible).\n\n"
        "• Corrected sign_flip RMT on LFM3 blk.{11–15,23}.ffn_down: sig_rank = 1, full E_1 = 22.4%–50.4%, r_s = 1.99–4.47 (attn_q false ranks 66–67 -> 0).\n\n"
        "• Critical limit: ±u_1 sign is arbitrary and lacks activation context — does NOT prove causal suppression.",
        NAVY,
    )

    # SLIDE 9 — Cross-Checkpoint Triplet & Low Alignment
    s9 = blank_slide(
        prs,
        "MAIN POINT: Same-base Qwen2.5 ablation (5/10 Rank-1 ffn_down, 5/10 null) vs. cross-checkpoint R1-Distill (8/10 Distributed, 196/196 low_alignment).\n"
        "SPOKEN (~65s): Comparing Qwen2.5-1.5B-Instruct against same-base Abliterated and cross-checkpoint R1-Distill (from Qwen2.5-Math-1.5B, 339 tensors): ablation isolates Rank-1 ffn_down updates (full E1 = 10.2–55.5%) with 5/10 attn/gate layers at null, while R1-Distill spreads across 8/10 Distributed layers. Across 196 blk.* layers, Frobenius cosine averages 0.018015 (low_alignment); the 8+4 behavioral probe is excluded due to 256-token CoT truncation.\n"
        "TRANSITION: Let's review explicit limitations and reproduction artifacts before concluding.\n"
        "Q&A: Q: Does low_alignment prove orthogonal subspaces? A: No—it measures flattened Euclidean entry inner products, not subspace orthogonality.",
    )
    add_header(s9, "Cross-Checkpoint Triplet & Low Alignment", "Same-base ablation (Rank-1 ffn_down) vs. R1-Distill (Distributed, 196/196 low_alignment)", 9)
    s9.shapes.add_picture(str(FIG_DIR / "fig7_triplet_crossdomain.png"), Inches(0.80), Inches(1.22), width=Inches(11.7))
    add_bullets(s9, 0.65, 4.92, 5.8, 2.0, [
        "Same-base Abliterated (338/338, ΔF=0.0474): 5/10 Rank-1 ffn_down (full E1=10.2–55.5%), 5/10 No Detected Signal.",
        "Cross-checkpoint R1-Distill (339 vs 338, ΔF=1.1045): 8/10 Distributed, 1 Low-Rank, 1 Rank-1.",
    ], font_size=11.8, space_after=6)
    add_bullets(s9, 6.75, 4.92, 5.9, 2.0, [
        "196/196 blk.* layers low_alignment: mean cos = 0.018015 (max |cos| = 0.066384, row_col_l1 76.0–668.3).",
        "Behavioral 8+4 probe excluded (inconclusive: 256-tok CoT truncation, n=2, r=0.0, ppl=null).",
    ], font_size=11.8, space_after=6)

    # SLIDE 10 — Limitations & Reproducibility
    s10 = blank_slide(
        prs,
        "MAIN POINT: Honest experimental boundaries and complete reproduction artifacts on branch v.04.02.\n"
        "SPOKEN (~50s): Four boundaries define our scope: all pairs are Q4_K_M without FP16 controls; 12/12 Q4_K_M inspect runs saturate at POOR (65.1%–83.2%); the 8+4 behavioral probe is excluded due to 256-tok CoT truncation; and K=50 bounds resolution to 1/51 with >900s full 339-tensor CPU timeout. All 290 tests pass and SHA-256 logs are in EXPERIMENT_VERIFICATION.md.\n"
        "TRANSITION: To close, here are our three core takeaways.\n"
        "Q&A: Q: How can others verify the experiments? A: Run pytest tests/ -v plus FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py and scripts/run_real_model_experiments.py.",
    )
    add_header(s10, "Limitations & Reproducibility", "Explicit experimental boundaries and verification artifacts", 10)
    add_bullets(s10, 0.65, 1.45, 7.1, 5.2, [
        "Quantization & POOR saturation: All pairs at Q4_K_M without FP16 controls; 12/12 inspect runs saturate at POOR (65.1%–83.2%).",
        "Scope & CPU timeout: 11/12 inspect reproduced (Llama-3.2-1B archived); >900s full 339-tensor CPU timeout.",
        "Behavioral probe excluded: 8+4 CoT 256-tok truncation (n=2, r=0.0, ppl=null) is inconclusive.",
        "Statistical resolution: K=50 sign_flip limits resolution to 1/51 ≈ 0.0196; closed-form MP/TW is heuristic fallback.",
    ], font_size=12.5, space_after=10)
    add_panel(
        s10, 8.05, 1.45, 4.63, 4.7,
        "Reproducibility",
        "• Branch: v.04.02\n\n"
        "• Tests: 290 passed, 0 failed, 0 skipped + Ruff clean.\n\n"
        "• Scripts: FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py, scripts/run_real_model_experiments.py.\n\n"
        "• Artifacts: SHA-256 JSON logs in FINAL_REVISION/EXPERIMENTS/corrected_results/ & EXPERIMENT_VERIFICATION.md.",
        NAVY,
    )

    # SLIDE 11 — Conclusion
    s11 = blank_slide(
        prs,
        "MAIN POINT: End with three crisp findings and the closing takeaway.\n"
        "SPOKEN (~45s): First, sign_flip RMT and Grassmannian/cross-domain metrics separate ablation, SFT rotation, and distillation. Second, same-base ablation isolates Rank-1 ffn_down updates while cross-checkpoint R1-Distill shows 8/10 Distributed and 196/196 low_alignment. Third, CPU streaming, RoPE parity, and 20-step Lanczos make this practical on laptops.\n"
        "Q&A: Invite technical questions (Backup Slides 1–6 ready).",
    )
    add_header(s11, "Conclusion", "Weight geometry isolates fine-tuning mechanisms without replacing behavioral evaluation", 11)
    add_bullets(s11, 0.65, 1.55, 12.0, 3.0, [
        "1. Structural separation: sign_flip RMT + Grassmannian/cross-domain descriptors distinguish rank-1 ablation, SFT rotation, and distillation.",
        "2. Cross-checkpoint geometry: Same-base ablation (5/10 Rank-1 ffn_down, 5/10 null) vs. R1-Distill (8/10 Distributed, 196/196 low_alignment).",
        "3. CPU-only workflow: Synchronous mmap streaming, RoPE parity (1.37 -> 0.0), and 20-step Lanczos (19.13s) run on standard laptops.",
    ], font_size=14, space_after=14)
    add_panel(
        s11, 0.65, 4.85, 12.03, 1.25,
        "Key Takeaway",
        "\"Weight geometry shows how a checkpoint changed; behavioral testing verifies what it does.\"",
        NAVY,
    )

    # BACKUP SLIDES (12-17 -> Backup 1 to 6)
    s12 = blank_slide(prs, "Backup 1: Exact sequential taxonomy thresholds (35% sparse, RMT signal_rank) and 1-D exclusion.")
    add_header(s12, "Backup 1: Taxonomy Thresholds & Precedence", "Exact sequential evaluation in classify_weight_delta (1-D tensors excluded)", 12, backup=True)
    add_table(
        s12, 0.65, 1.45, 12.03, 4.1,
        ["Order", "Structural Category", "Quantitative Rule (2-D Tensors)", "Hypothesized Origin (Not Proven)"],
        [
            ["1", "Unmodified", "ΔF < 1e−6 or max |ΔW_ij| < 1e−7", "Identical / frozen weights"],
            ["2", "Sparse Delta", "Sparsity (|ΔW_ij| < 1e−7) ≥ 35%", "Pruning / TIES / DARE"],
            ["3", "Rank-1-Dominant Delta", "signal rank = 1 (RMT-grounded)", "Directional orthogonalization"],
            ["4", "No Detected Spectral Signal", "signal rank = 0 (within MP/TW edge)", "Noise-compatible perturbation"],
            ["5", "Low-Rank-Dominant Delta", "2 ≤ signal rank ≤ 64 and r_s ≤ 40", "LoRA / DPO adaptation"],
            ["6", "Distributed Spectral Delta", "Default (signal rank > 64 or r_s > 40)", "SFT / continual learning"],
        ],
        font_size=11,
    )

    s13 = blank_slide(prs, "Backup 2: Primary permutation FWER test, 20-step Lanczos speedup, and closed-form defects.")
    add_header(s13, "Backup 2: Permutation RMT & Lanczos Acceleration", "Primary FWER test in rmt.py vs. closed-form fallback", 13, backup=True)
    add_bullets(s13, 0.65, 1.50, 12.0, 5.0, [
        "Primary Permutation FWER Test: p_i^perm = (1 + #{k : s_1,k^null ≥ s_i}) / (1 + K) ≤ α (K=50, α=0.05, min p = 1/51 ≈ 0.0196).",
        "Lanczos CPU Speedup: Null replicates evaluate only s_1,k^null via 20-step Golub-Kahan-Lanczos across 4 reusable thread-local buffers (1536×8960 FFN: ~282s → 35.6s).",
        "Heuristic Fallback Edge: s_+ = σ̂(√m + √n)(1 + τ_0.05 γ^(-1/6) (1 + √γ)^(1/3) min(m,n)^(-2/3)) with piecewise MAD/bulk noise σ̂.",
        "Fallback Defects: Mixes GUE (x^(-3/2)) tail and GOE (-2/3 x^(3/2)) exponent, uses non-uniform bulk scores, and fails 40/40 on Laplace noise (3/40 with permutation).",
    ], font_size=12.5, space_after=10)

    s14 = blank_slide(prs, "Backup 3: Cross-domain operators in cross_domain.py and truncated Grassmannian geometry.")
    add_header(s14, "Backup 3: Cross-Domain & Grassmannian Geometry", "Truncated subspaces (k ≤ 16) and five row-chunked descriptors", 14, backup=True)
    add_bullets(s14, 0.65, 1.50, 12.0, 5.0, [
        "Grassmannian Geometry: Chordal d_c = √(k − ||U_A^T U_B||_F²), geodesic d_g = √(Σ θ_i²), and truncated Uhlmann fidelity F(ρ_A, ρ_B) on top-k left states.",
        "Frobenius Alignment & DDM: cos(ΔW_A, ΔW_B) = <ΔW_A, ΔW_B>_F / (||ΔW_A||_F ||ΔW_B||_F); ρ_DDM = corr(vec(ΔW_A), vec(ΔW_B)).",
        "MELO & ResiRuler: Normalized shift Δ̃_ij = |ΔW_ij| / (|W_ij| + ε); per-neuron displacement d_i = ||ΔW_i,:||_2 and unit direction d̂_i.",
        "MAD 3σ Gate & Cut Distance: |ΔW_ij| > 3σ̂_MAD signal mask + row-permutation cut bound δ_□(A,B) = min_π ||A − B^π||_□.",
    ], font_size=12.5, space_after=10)

    s15 = blank_slide(prs, "Backup 4: RoPE parity and workload-specific single-tensor memory profile.")
    add_header(s15, "Backup 4: RoPE Parity & Workload Memory Profile", "Controlled float32 RoPE recovery and single-tensor tracemalloc/RssAnon breakdown", 15, backup=True)
    s15.shapes.add_picture(str(FIG_DIR / "fig5_rope_resource.png"), Inches(0.85), Inches(1.25), width=Inches(11.6))
    add_bullets(s15, 0.65, 5.00, 12.0, 1.8, [
        "RoPE Parity: Inverse permutation on model_a.safetensors vs. GGML-interleaved copy drops ΔF from 1.365 to 0.0.",
        "Workload-Specific Memory: SmolLM2-360M blk.15.ffn_down (9.38 MB) → 188.28 MB tracemalloc, 441.56 MB RssAnon (12.76 s).",
    ], font_size=12.5, space_after=8)

    s16 = blank_slide(prs, "Backup 5: 12-model inspect sweep (11/12 freshly reproduced on disk; Llama-3.2-1B archived).")
    add_header(s16, "Backup 5: 12-Model Inspect Sweep & Runtime", "11/12 checkpoints freshly reproduced on disk (Llama-3.2-1B archived)", 16, backup=True)
    s16.shapes.add_picture(str(FIG_DIR / "fig6_scale_runtime.png"), Inches(0.85), Inches(1.25), width=Inches(11.6))
    add_bullets(s16, 0.65, 5.00, 12.0, 1.8, [
        "Count-Based Threshold Flaw: All 12 Q4_K_M checkpoints (361.8M–9.20B) flag POOR (>3 outlier layers, 65.1%–83.2%).",
        "Verified Provenance: 11/12 reproduced with SHA-256 hashes (correcting 3B Llama models to 3.21B params, 197–198 outliers).",
    ], font_size=12.5, space_after=8)

    s17 = blank_slide(prs, "Backup 6: All 5 multi-GB Q4_K_M pairs reproduced on disk (sampled deep permutation runs) and commands.")
    add_header(s17, "Backup 6: 5-Pair Summary & Reproduction Commands", "All 5 multi-GB Q4_K_M pairs reproduced on disk via permutation RMT", 17, backup=True)
    add_table(
        s17, 0.65, 1.35, 12.03, 3.25,
        ["Model Pair", "Status", "Mean ΔF", "Max ΔF", "Min Cos", "Matched", "Dominant Taxonomy"],
        [
            ["LFM3 Base → Uncensored", "Repro. (10 filt.)", "0.042", "0.115", "0.993", "287", "6 Low-Rank, 4 Dist. (n=10)*"],
            ["Qwen2.5-1.5B → Abliterated", "Repro. (10 filt.)", "0.047", "0.107", "0.994", "338", "6 Low-Rank, 4 Dist. (n=10)"],
            ["Llama-3.2-3B → Hermes-3", "Repro. (6 filt.)", "0.140", "0.216", "0.977", "255", "6× Distributed (n=6)"],
            ["Llama-3.2-3B → Dolphin3.0", "Repro. (6 filt.)", "0.141", "0.228", "0.975", "255", "6× Distributed (n=6)"],
            ["Qwen2.5-1.5B → R1-Distill", "Repro. (10 filt.)", "1.104", "2.284", "0.056", "338", "9 Dist., 1 Low-Rank (n=10)"],
        ],
        font_size=10.5,
    )
    add_bullets(s17, 0.65, 4.95, 12.0, 1.9, [
        "*Archived 287-tensor LFM3 heuristic run yielded 17× Rank-1-Dom.; K=50 permutation recovers E_1 = 94.2%–98.0%, signal rank = 2–4.",
        "Verification: ruff check src/ tests/ scripts/ && pytest tests/ -q  |  python3 scripts/run_real_model_experiments.py",
    ], font_size=11.5, space_after=6)

    out_pptx = OUT_DIR / "wdiff_presentation.pptx"
    prs.save(out_pptx)
    print(f"Saved {out_pptx}")


if __name__ == "__main__":
    build_deck()
