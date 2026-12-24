#!/usr/bin/env python3
"""
Generate the 15-slide conference presentation (PPTX) for WeightDiff (wdiff):
10 core slides (10-minute talk) + 5 technical backup slides, with full speaker notes.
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

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.24), Inches(11.8), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = CHARCOAL

    sb = slide.shapes.add_textbox(Inches(0.65), Inches(0.74), Inches(11.8), Inches(0.30))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_MAIN
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.08), Inches(12.033), Inches(0.012))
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
    pp.text = f"Backup {page_num - 10} / 6" if backup else f"{page_num} / 10"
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
        "SPOKEN (~60s): When a model card says 'abliterated' or 'distilled', benchmarks like MMLU only test outputs. If we subtract Base from Fine-Tuned weights, fundamentally different edits—rank-1 orthogonalization, LoRA, or quantization noise—produce distinct matrix structures.\n"
        "TRANSITION: Why don't people already inspect weights this way? Three practical barriers stand in the way.\n"
        "Q&A: Q: Why not just run inference? A: Inference requires GPU memory and still cannot identify parameter rank or layout changes.",
    )
    add_header(s2, "The Auditability Gap in Open-Weight LLMs", "Behavioral benchmarks measure task outputs, not what changed inside the weights", 2)
    add_panel(s2, 0.65, 1.40, 2.3, 1.85, "Checkpoint A", "Base weights W_A^(ℓ)", CHARCOAL)
    add_panel(s2, 3.35, 1.40, 2.3, 1.85, "Checkpoint B", "Fine-tuned weights W_B^(ℓ)", CHARCOAL)
    add_panel(s2, 6.05, 1.40, 2.3, 1.85, "Weight Delta", "ΔW^(ℓ) = W_A^(ℓ) − W_B^(ℓ)", NAVY)
    add_panel(s2, 8.85, 1.30, 3.83, 0.62, "Rank-1 Dominant", "e.g., directional orthogonalization", NAVY)
    add_panel(s2, 8.85, 2.02, 3.83, 0.62, "Low-Rank", "e.g., adapter merge", NAVY)
    add_panel(s2, 8.85, 2.74, 3.83, 0.62, "Sparse / Noise", "e.g., pruning / quantization", NAVY)

    add_bullets(s2, 0.65, 3.85, 12.0, 2.0, [
        "Model cards claim 'abliterated,' 'uncensored,' or 'distilled' without verifiable weight-level evidence.",
        "Downstream scores (MMLU, GSM8K) cannot separate surgical rank-1 edits from broad SFT or quantization noise.",
    ], font_size=14, space_after=10)

    rq = s2.shapes.add_textbox(Inches(0.65), Inches(5.65), Inches(12.0), Inches(0.6))
    rqp = rq.text_frame.paragraphs[0]
    rqp.text = "Research Question: Can we inspect structural changes in LLM weights without running model inference?"
    rqp.font.name = FONT_MAIN
    rqp.font.size = Pt(15)
    rqp.font.bold = True
    rqp.font.color.rgb = NAVY

    # SLIDE 3 — Why Existing Inspection Is Insufficient
    s3 = blank_slide(
        prs,
        "MAIN POINT: Three concrete obstacles block naive weight diffing on CPU.\n"
        "SPOKEN (~55s): First, loading two multi-billion models into RAM crashes consumer machines. Second, SafeTensors and GGUF store RoPE query/key projections in incompatible layouts, causing 3-5x false divergence. Third, Frobenius norms alone hide rank structure.\n"
        "TRANSITION: Here is how wdiff addresses all three in a single synchronous workflow.\n"
        "Q&A: Q: Does RoPE mismatch affect all layers? A: Only attention query and key projections, where RoPE rotations apply.",
    )
    add_header(s3, "Why Naive Weight Inspection Fails", "Three systems and statistical barriers on consumer CPU hardware", 3)
    add_panel(s3, 0.65, 1.55, 3.75, 4.7, "1. Host Memory Budgets", "Loading two multi-billion-parameter checkpoints simultaneously exhausts consumer RAM.\n\nwdiff streams one matched tensor pair at a time from mmap-backed files.", NAVY)
    add_panel(s3, 4.79, 1.55, 3.75, 4.7, "2. RoPE Layout Mismatch", "HF SafeTensors: [-x_d/2:, x_:d/2]\nGGUF: [-x_1, x_0, -x_3, x_2, ...]\n\nIncompatible layouts create spurious 3–5× attention divergence in naive diffs.", WARN_RED)
    add_panel(s3, 8.93, 1.55, 3.75, 4.7, "3. Uncalibrated Metrics", "||ΔW_1||_F ≈ ||ΔW_2||_F does not imply equal rank structure.\n\nClosed-form Gaussian thresholds also fail under heavy-tailed or quantized deltas.", NAVY)

    # SLIDE 4 — The wdiff Approach
    s4 = blank_slide(
        prs,
        "MAIN POINT: wdiff is a synchronous, mmap-backed, CPU-only pairwise pipeline.\n"
        "SPOKEN (~65s): Checkpoints A and B remain memory-mapped. We align canonical tensor names, apply inverse RoPE permutation across formats, and pass one matched tensor pair at a time into a synchronous loop—no fake parallel speedup—computing spectral and structural metrics.\n"
        "TRANSITION: What structural patterns does this pipeline actually classify?\n"
        "Q&A: Q: Why synchronous instead of multi-threaded? A: v0.3.0 executes _run_paired_buffer synchronously to keep memory predictable on CPU.",
    )
    add_header(s4, "The wdiff Architecture", "Synchronous, memory-mapped, pairwise tensor inspection on CPU", 4)
    stages = [
        ("Checkpoints", "A + B\n(mmap-backed)", CHARCOAL),
        ("Tensor", "Alignment\n(Canonical IDs)", CHARCOAL),
        ("RoPE", "Parity\n(P_RoPE^-1)", CHARCOAL),
        ("Sync Loop", "1 tensor pair\nin flight (ΔW)", NAVY),
        ("Spectral &", "Structural\nAnalysis", CHARCOAL),
        ("Inspection", "Report\n(CLI / JSON)", CHARCOAL),
    ]
    x = 0.65
    for idx, (t1, t2, col) in enumerate(stages):
        box = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.55), Inches(1.78), Inches(1.35))
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE if col == NAVY else TINT
        box.line.color.rgb = col
        box.line.width = Pt(1.5 if col == NAVY else 0.9)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = t1
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(12)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = t2
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = CHARCOAL
        if idx < len(stages) - 1:
            arr = s4.shapes.add_textbox(Inches(x + 1.78), Inches(1.98), Inches(0.27), Inches(0.4))
            ap = arr.text_frame.paragraphs[0]
            ap.alignment = PP_ALIGN.CENTER
            ap.text = "→"
            ap.font.size = Pt(16)
            ap.font.bold = True
            ap.font.color.rgb = NAVY
        x += 2.05

    add_bullets(s4, 0.65, 3.45, 12.0, 3.0, [
        "Sequential execution: _run_paired_buffer processes one matched tensor pair at a time synchronously (no parallel producer-consumer speedup).",
        "Memory-conscious design: SafeTensors and GGUF stay memory-mapped; peak footprint scales with single-tensor workspaces rather than total model size.",
        "Zero inference: Operates strictly on static weights using CPU-only NumPy/SciPy linear algebra.",
    ], font_size=14, space_after=12)

    # SLIDE 5 — What Does wdiff Detect?
    s5 = blank_slide(
        prs,
        "MAIN POINT: Six structural categories describe observed matrix geometry, not proven training origin.\n"
        "SPOKEN (~60s): Each 2-D delta is grouped into one of six structural categories—from Unmodified and Sparse to Rank-1-Dominant, No Spectral Signal, Low-Rank-Dominant, and Distributed Spectral. Crucially, these are structural observations; training origins like LoRA or abliteration are hypotheses.\n"
        "TRANSITION: How well does this detector behave in controlled experiments?\n"
        "Q&A: Q: What happens to 1-D bias tensors? A: They are excluded from 2-D rank rules because 1-D vectors trivially have stable rank 1.",
    )
    add_header(s5, "What Does wdiff Detect?", "Six structural delta categories (observed geometry, not proven training origin)", 5)
    cats = [
        ("1. Unmodified", "Near-zero entries (ΔF < 1e-6).\nHypothesis: Frozen weights"),
        ("2. Sparse Delta", "≥65% near-zero entries.\nHypothesis: Pruning / TIES / DARE"),
        ("3. Rank-1-Dominant", "Single leading direction (>90% energy).\nHypothesis: Orthogonalization"),
        ("4. No Spectral Signal", "All singular values within noise edge.\nHypothesis: Noise-compatible delta"),
        ("5. Low-Rank-Dominant", "Moderate signal rank (2 ≤ r ≤ 64).\nHypothesis: LoRA / DPO"),
        ("6. Distributed Spectral", "Broad high-rank spectrum (r > 64).\nHypothesis: Full SFT / distillation"),
    ]
    for idx, (h, b) in enumerate(cats):
        row, col = divmod(idx, 3)
        add_panel(s5, 0.65 + col * 4.10, 1.45 + row * 2.25, 3.83, 1.95, h, b, NAVY)

    note5 = s5.shapes.add_textbox(Inches(0.65), Inches(6.15), Inches(12.0), Inches(0.5))
    np5 = note5.text_frame.paragraphs[0]
    np5.text = "Scope note: Categories describe 2-D matrix structure under sequential precedence (1-D biases excluded; exact thresholds in Backup Slide 11)."
    np5.font.name = FONT_MAIN
    np5.font.size = Pt(11.5)
    np5.font.color.rgb = MUTED

    # SLIDE 6 — Does the Method Work?
    s6 = blank_slide(
        prs,
        "MAIN POINT: Controlled tests verify RoPE parity, BBP onset, and why K=50 permutation is needed for heavy tails.\n"
        "SPOKEN (~75s): RoPE parity drops divergence from 1.365 to exact 0.0. On Gaussian noise we see 0/300 false positives (CI [0, 0.0122]), which is NOT universal calibration—in fact, on heavy-tailed Laplace noise, the closed-form detector fails 40/40 times. Our K=50 permutation fallback reduces that to 3/40 with 20/20 Rank-4 recovery.\n"
        "TRANSITION: Next, we test the full classifier on real SmolLM2-360M weights with ground-truth injections.\n"
        "Q&A: Q: Why 3/40 on Laplace? A: With n=40 and K=50 permutations (min p = 1/51 ≈ 0.0196), 3/40 (CI [0.0157, 0.2039]) shows robustness over 40/40, not exact 5% calibration.",
    )
    add_header(s6, "Does the Method Work? Controlled Verification", "Separating Gaussian null/BBP behavior from heavy-tailed permutation fallback", 6)
    s6.shapes.add_picture(str(FIG_DIR / "fig2_rmt_bbp.png"), Inches(0.85), Inches(1.22), width=Inches(11.6))
    add_bullets(s6, 0.65, 4.72, 5.8, 2.2, [
        "RoPE Parity: Float32 HF vs. GGUF drops ΔF from 1.365 to 0.0 (cos = 1.0).",
        "Gaussian Null & BBP: 0/300 detections (95% CI [0, 0.0122]) and BBP onset near 0.135 — not universal calibration.",
    ], font_size=12, space_after=6)
    add_bullets(s6, 6.75, 4.72, 5.9, 2.2, [
        "Closed-Form Failure: Heuristic MP/TW fails 40/40 on 64×128 Laplace noise.",
        "Permutation-Based Fallback (K=50): Drops Laplace FP to 3/40 (wide CI [0.0157, 0.2039]; min p = 1/51 ≈ 0.0196) with 20/20 Rank-4 recovery.",
    ], font_size=12, space_after=6)

    # SLIDE 7 — Controlled Validation
    s7 = blank_slide(
        prs,
        "MAIN POINT: 30/30 classification and recall@3=1.0 triage on SmolLM2-360M synthetic injections.\n"
        "SPOKEN (~60s): Injecting five known edit types across six real layers of SmolLM2-360M yields 30/30 classification accuracy and zero rank error. Ranking all 30 ffn_down layers by cheap shallow ΔF achieves recall@3 = 1.0. Again, this is one 360M model under synthetic edits.\n"
        "TRANSITION: Beyond rank and sparsity, what else can weight-space geometry reveal?\n"
        "Q&A: Q: Does 30/30 prove real-world fine-tune accuracy? A: No—it validates the rules on controlled synthetic injections in SmolLM2-360M.",
    )
    add_header(s7, "Controlled Validation on SmolLM2-360M-Instruct", "Synthetic edit injection (30 cases) and shallow-to-deep layer triage", 7)
    add_table(
        s7, 0.65, 1.35, 12.03, 2.95,
        ["Injected Synthetic Edit (6 Layers × 5 Edits)", "Predicted Category", "Result", "Rank / Norm Accuracy"],
        [
            ["Rank-1 directional orthogonalization", "Rank-1-Dominant", "6 / 6", "Exact rank match"],
            ["Synthetic LoRA (r = 8)", "Low-Rank-Dominant", "6 / 6", "Mean rank error = 0.0"],
            ["Magnitude pruning (75% sparsity)", "Sparse Delta", "6 / 6", "Rule 2 precedence"],
            ["Dense Gaussian perturbation", "No Spectral Signal", "6 / 6", "Within noise edge"],
            ["Unmodified control", "Unmodified", "6 / 6", "max |ΔF̂ − ΔF| = 3.79e−7"],
        ],
        font_size=11.5,
    )
    add_bullets(s7, 0.65, 4.65, 12.0, 2.1, [
        "30/30 (100%) classification accuracy (95% CI [0.8843, 1.0]) across blk.{1,15,28}.{attn_q,ffn_down}.",
        "Layer Triage: Ranking 30 ffn_down layers (3 rank-1 edits + 27 noise) by shallow ΔF yields recall@3 = 1.0.",
        "Scope: Controlled synthetic injections on one 360M model — not a general real-world accuracy guarantee.",
    ], font_size=13, space_after=8)

    # SLIDE 8 — Grassmannian & Unembedding
    s8 = blank_slide(
        prs,
        "MAIN POINT: Principal angles capture subspace rotation; static unembedding shows lexical associations only.\n"
        "SPOKEN (~60s): Grassmannian principal angles measure rotation between top-k left singular subspaces. In an archived, unreproduced Llama-3.2-3B comparison, Dolphin3.0 and Hermes-3 share identical ΔF yet diverge by 74.8° vs 27.0° in blk.14. Static unembedding surfaces lexical associations, never causal suppression.\n"
        "TRANSITION: Let's be explicit about limitations and reproducibility before concluding.\n"
        "Q&A: Q: Why can't static unembedding prove refusal suppression? A: Singular vectors have ± sign ambiguity and lack forward-pass activation context.",
    )
    add_header(s8, "Subspace Geometry & Static Unembedding Projections", "Principal angles capture leading weight-subspace rotation; unembedding shows lexical associations only", 8)
    add_panel(
        s8, 0.65, 1.45, 5.7, 4.9,
        "Grassmannian Principal Angles Gr(k, m)",
        "Measures angles θ_i between orthonormal top-k (k ≤ 16) left singular subspaces U_A and U_B.\n\nArchived Case Study (Unreproduced Multi-GB): On Llama-3.2-3B, Dolphin3.0 vs. Hermes-3 share ΔF (0.141 vs. 0.140) yet show θ_max = 74.8° vs. 26.96° leading weight-subspace rotation at blk.14.attn_q.",
        NAVY,
    )
    add_panel(
        s8, 6.68, 1.45, 6.0, 4.9,
        "Static Unembedding (ℓ = W_U u_1)",
        "• Projects leading left singular vector u_1 onto W_U in 4096-row chunks (<70 MB RAM).\n\n• Surfaces linear lexical associations (e.g., refusal-related tokens in archived LFM3-1.7B blk.11–13).\n\n• Critical limit: ±u_1 sign is arbitrary and lacks activation context — does NOT prove causal suppression.",
        NAVY,
    )

    # SLIDE 9 — Limitations & Reproducibility
    s9 = blank_slide(
        prs,
        "MAIN POINT: Honest experimental boundaries and full reproduction artifacts.\n"
        "SPOKEN (~55s): Five boundaries matter: we lack FP16-vs-Q4_K_M controls, multi-GB archived runs remain unreproduced on disk, synthetic edits do not establish behavioral causality, heuristic RMT has statistical limits, and memory was profiled on one workload. All verified code and 240 tests are in REPRODUCE.md.\n"
        "TRANSITION: To close, here are the three takeaways.\n"
        "Q&A: Q: How can others verify the controlled results? A: Run pytest and FINAL_AUDIT/run_phase_c_experiments.py per REPRODUCE.md.",
    )
    add_header(s9, "Limitations & Reproducibility", "Explicit experimental boundaries and verification artifacts", 9)
    add_bullets(s9, 0.65, 1.45, 7.1, 5.2, [
        "Quantization confound: No FP16 vs. Q4_K_M quantization-only control pairs.",
        "Archived multi-GB runs: 5 Q4_K_M pairs and 11/12 inspect logs remain unreproduced on disk.",
        "No behavioral causality: Synthetic validation does not measure perplexity or refusal rate.",
        "Statistical limits: Closed-form RMT is heuristic; K=50 limits resolution to 1/51 ≈ 0.0196.",
        "Workload-specific memory: Measured on one tensor shape, not a universal bound.",
    ], font_size=13, space_after=10)
    add_panel(
        s9, 8.05, 1.45, 4.63, 4.5,
        "Reproducibility",
        "• Branch: fix/audit-and-validation\n\n• Tests: 240 passing pytest tests + Ruff clean.\n\n• Scripts: Fixed-seed benchmarks in FINAL_AUDIT/run_phase_c_experiments.py.\n\n• Guide: Exact commands & SHA-256 hashes in REPRODUCE.md.",
        NAVY,
    )

    # SLIDE 10 — Conclusion
    s10 = blank_slide(
        prs,
        "MAIN POINT: End with three crisp statements and the closing takeaway.\n"
        "SPOKEN (~45s): Weight-space inspection reveals structure that norms miss; wdiff makes it practical on CPU; and structural evidence informs auditing without replacing behavioral testing. Remember: inspecting what changed in a model's weights is not the same as proving how its behavior changed.\n"
        "Q&A: Invite technical questions (backup slides 11-15 ready).",
    )
    add_header(s10, "Conclusion", "Weight geometry informs auditing without replacing behavioral testing", 10)
    add_bullets(s10, 0.65, 1.55, 12.0, 3.0, [
        "1. Weight-space inspection can reveal structural differences (rank-1 dominance, subspace rotation) that aggregate weight norms do not describe.",
        "2. wdiff provides a synchronous, CPU-only, memory-conscious inspection workflow across SafeTensors and GGUF checkpoints.",
        "3. Structural evidence is useful for auditing, but it does not replace behavioral evaluation.",
    ], font_size=14.5, space_after=14)
    add_panel(
        s10, 0.65, 4.85, 12.03, 1.25,
        "Key Takeaway",
        "\"Inspecting what changed in a model's weights is not the same as proving how its behavior changed.\"",
        NAVY,
    )

    # BACKUP SLIDES (11-15)
    s11 = blank_slide(prs, "Backup 1: Exact sequential taxonomy thresholds and 1-D bias exclusion.")
    add_header(s11, "Backup 1: Six-Class Taxonomy Thresholds & Precedence", "Exact sequential evaluation in classify_weight_delta (1-D tensors excluded)", 11, backup=True)
    add_table(
        s11, 0.65, 1.45, 12.03, 4.1,
        ["Order", "Structural Category", "Quantitative Rule (2-D Tensors)", "Hypothesized Origin (Not Proven)"],
        [
            ["1", "Unmodified", "ΔF < 1e−6 or max |ΔW_ij| < 1e−7", "Identical / frozen weights"],
            ["2", "Sparse Delta", "Sparsity (|ΔW_ij| < 1e−7) ≥ 65%", "Pruning / TIES / DARE"],
            ["3", "Rank-1-Dominant Delta", "Top-16 energy > 90% and r_s ≤ 1.35", "Directional orthogonalization"],
            ["4", "No Detected Spectral Signal", "r_signal = 0 (within MP/TW edge)", "Noise-compatible perturbation"],
            ["5", "Low-Rank-Dominant Delta", "2 ≤ r_signal ≤ 64 and r_s ≤ 40", "LoRA / DPO adaptation"],
            ["6", "Distributed Spectral Delta", "Default (r_signal > 64 or r_s > 40)", "SFT / continual learning"],
        ],
        font_size=11,
    )

    s12 = blank_slide(prs, "Backup 2: RMT equations, GUE/GOE tail mix, and K=50 permutation-based fallback.")
    add_header(s12, "Backup 2: RMT Implementation & Permutation-Based Fallback", "Exact equations in rmt.py (heuristic closed-form vs. permutation)", 12, backup=True)
    add_bullets(s12, 0.65, 1.50, 12.0, 5.0, [
        "MP/TW Singular-Value Edge: s_+ = σ̂ (√m + √n) (1 + τ_0.05 γ^(-1/6) (1 + √γ)^(1/3) min(m,n)^(-2/3)).",
        "Tail Score: p_i^tail = clip((1/(16√π)) x^(-3/2) exp(-2/3 x^(3/2)), 1e-15, 1), x = (s_i − s_+)/(σ̂ min(m,n)^(-1/6)).",
        "Verified closed-form defects: Mixes GUE (x^(-3/2)) power law with GOE (-2/3 x^(3/2)) exponent, omits aspect-ratio factor in x, uses non-uniform bulk scores, and applies BH-style thresholding to dependent singular values.",
        "Permutation-based fallback: p_i^perm = (1 + #{k : s_1,k^null ≥ s_i}) / (1 + K) ≤ α (K=50, min p = 1/51 ≈ 0.0196) under entry exchangeability.",
    ], font_size=12.5, space_after=10)

    s13 = blank_slide(prs, "Backup 3: Truncated Grassmannian geometry and chunked static unembedding.")
    add_header(s13, "Backup 3: Grassmannian Geometry & Static Unembedding", "Truncated rank-k subspaces (k = min(16, m, n)) and chunked projection", 13, backup=True)
    add_bullets(s13, 0.65, 1.50, 12.0, 5.0, [
        "Chordal distance: d_c = √(k − ||U_A^T U_B||_F²); geodesic distance: d_g = √(Σ θ_i²).",
        "Truncated Uhlmann fidelity: F(ρ_A, ρ_B) = (Σ σ_i(diag(s̃_A) U_A^T U_B diag(s̃_B)))² on PSD trace-1 top-k left states.",
        "Static unembedding: ℓ = W_U u_1 computed in 4096-row chunks (<70 MB); ±u_1 sign ambiguity precludes causal claims.",
    ], font_size=13.5, space_after=14)

    s14 = blank_slide(prs, "Backup 4: RoPE parity and workload-specific single-tensor memory profile.")
    add_header(s14, "Backup 4: RoPE Parity & Workload Memory Profile", "Controlled float32 RoPE recovery and single-tensor tracemalloc/RssAnon breakdown", 14, backup=True)
    s14.shapes.add_picture(str(FIG_DIR / "fig5_rope_resource.png"), Inches(0.85), Inches(1.25), width=Inches(11.6))
    add_bullets(s14, 0.65, 4.95, 12.0, 1.8, [
        "RoPE Parity: Inverse permutation on model_a.safetensors vs. GGML-interleaved copy drops ΔF from 1.365 to 0.0.",
        "Workload-Specific Memory: SmolLM2-360M blk.15.ffn_down (9.38 MB) → 188.28 MB tracemalloc, 441.56 MB RssAnon (12.76 s).",
    ], font_size=12.5, space_after=8)

    s15 = blank_slide(prs, "Backup 5: Archived 12-model inspect sweep (11/12 unreproduced; SmolLM2-360M reproduced).")
    add_header(s15, "Backup 5: Archived 12-Model Inspect Sweep & Runtime", "11/12 checkpoints archived/unreproduced; SmolLM2-360M reproduced at 23.03 s", 15, backup=True)
    s15.shapes.add_picture(str(FIG_DIR / "fig6_scale_runtime.png"), Inches(0.85), Inches(1.25), width=Inches(11.6))
    add_bullets(s15, 0.65, 4.95, 12.0, 1.8, [
        "Count-Based Threshold Flaw: All 12 Q4_K_M checkpoints (361.8M–9.20B) flag POOR (>3 outlier layers, 63.9%–83.2%).",
        "Provenance: SmolLM2-360M reproduced (290 tensors, 219 outliers, POOR, 23.03 s); 11/12 archived.",
    ], font_size=12.5, space_after=8)

    s16 = blank_slide(prs, "Backup 6: Archived 5-pair Q4_K_M table and exact reproduction commands.")
    add_header(s16, "Backup 6: Archived 5-Pair Summary & Reproduction Commands", "Unreproduced multi-GB Q4_K_M comparisons and exact local verification steps", 16, backup=True)
    add_table(
        s16, 0.65, 1.35, 12.03, 3.3,
        ["Archived Model Pair", "Mechanism", "Mean ΔF", "Max ΔF", "Min Cos", "Matched", "Dominant Taxonomy"],
        [
            ["LFM3 Base → Uncensored", "Archived ablit.", "0.042", "0.115", "0.993", "287", "17× Rank-1-Dom. (n=287)"],
            ["Qwen2.5-1.5B → Abliterated", "Archived ablit.", "0.047", "0.107", "0.994", "338", "5 Dist., 1 Low-Rank (n=9)"],
            ["Llama-3.2-3B → Hermes-3", "Chat SFT", "0.140", "0.216", "0.977", "255", "6× Distributed (n=6)"],
            ["Llama-3.2-3B → Dolphin3.0", "Uncensor SFT", "0.141", "0.228", "0.975", "255", "6× Distributed (n=6)"],
            ["Qwen2.5-1.5B → R1-Distill", "Distillation", "1.104", "2.284", "0.056", "338", "4 Dist., 2 No-Sig. (n=6 2-D)"],
        ],
        font_size=10.5,
    )
    add_bullets(s16, 0.65, 5.05, 12.0, 1.6, [
        "Tests & Lint: ruff check src/ tests/ && ruff format --check src/ tests/ && pytest tests/ -q",
        "Phase C Benchmarks: python3 FINAL_AUDIT/run_phase_c_experiments.py",
    ], font_size=12, space_after=6)

    out_pptx = OUT_DIR / "wdiff_presentation.pptx"
    prs.save(out_pptx)
    print(f"Saved {out_pptx}")


if __name__ == "__main__":
    build_deck()
