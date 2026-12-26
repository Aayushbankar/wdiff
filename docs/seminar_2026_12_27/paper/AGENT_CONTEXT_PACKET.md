> **Note (Historical Briefing Packet):** This Dec 25 handoff packet is superseded by [`paper.tex`](paper.tex) and [`paper.pdf`](paper.pdf) (11 pages, A4) on branch `research-cross-domain-enhancement`.

# AGENT CONTEXT PACKET — Paper PDF Generation for SSCCS Seminar Submission

## 🎯 MISSION
Generate a **submission-ready PDF** from the paper markdown that meets **exact SSCCS formatting requirements** (Doc-2 specification). The paper must be submitted by **EOD 25 Dec 2026** to `SSCCS.Conference@gmail.com`.

---

## 📄 SOURCE MATERIAL

### **Primary Paper Content**
**File:** `/mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper/paper.md`
- Full 6-page paper in Markdown
- Includes all sections: Title, Abstract, Introduction, Related Work, Methodology, Experiments, Runtime, Limitations, Conclusion, References

### **Abstract (Standalone)**
**File:** `/mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper/abstract.md`
- 200-word abstract + keywords

### **Complete Test Data (for figures)**
**Directory:** `/mnt/work/projects/wdiff/docs/seminar_2026_12_27/raw_results/`
- `diff_llama_dolphin_shallow.json` — Llama→Dolphin shallow diff
- `diff_llama_dolphin_filtered.json` — Llama→Dolphin filtered deep+lens
- `diff_llama_hermes_shallow.json` — Llama→Hermes shallow diff
- `diff_llama_hermes_filtered.json` — Llama→Hermes filtered deep+lens
- `diff_qwen_ablation_shallow.json` — Qwen abliteration shallow diff
- `diff_qwen_ablation_filtered.json` — Qwen abliteration filtered deep+lens
- `ms_dl.log` — Download log

### **Complete Test Report (all numbers)**
**File:** `/mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper/FINAL_REPORT.md`
- All tables, numbers, bug list, runtime profile

### **Slides (for figure inspiration)**
**File:** `/mnt/work/projects/wdiff/docs/seminar_2026_12_27/presentation/slides.md`
- 8 slides + 4 backup with figure descriptions

---

## 📐 FORMATTING REQUIREMENTS (Doc-2 Spec — EXACT)

| Element | Specification |
|---|---|
| **Paper Size** | A4 (210 × 297 mm) |
| **Font** | Times New Roman |
| **Title** | 14–16 pt, Bold, Center |
| **Author Name** | 11–12 pt, Center |
| **Institute/Affiliation** | 10–11 pt, Center |
| **Email** | 10–11 pt, Center |
| **Abstract** | 10–11 pt, Justified |
| **Main Headings** | 12 pt, Bold |
| **Subheadings** | 11–12 pt, Bold |
| **Body Text** | 12 pt, Justified |
| **Line Spacing** | 1.5 |
| **Alignment** | Justified |
| **Left/Right/Top/Bottom Margins** | 1 inch (2.54 cm) |
| **Paragraph Spacing** | 6 pt after |
| **Page Numbers** | Bottom right |
| **References** | 10–12 pt, prescribed style (IEEE/APA) |
| **Figures/Tables** | Centered, numbered, captioned |

### **Page Limit**
- **Target: 6 pages** (including references)
- **Max: 8 pages** (hard limit per typical seminar guidelines)

---

## 📊 FIGURES REQUIRED (Generate from JSON Data)

### **Figure 1: Finetune Intensity Ladder** (Bar Chart)
**Data:** Pair diff results (5 pairs)
| Mechanism | Pair | Mean ΔF | Min Cosine |
|---|---|---|---|
| Abliteration (LFM3) | LFM3 Base → Uncensored | 0.042 | 0.993 |
| Abliteration (Qwen2.5) | Qwen2.5-1.5B → Abliterated | 0.047 | 0.994 |
| Broad SFT | Llama-3B → Dolphin3.0 | 0.141 | 0.975 |
| Benign SFT | Llama-3B → Hermes-3 | 0.140 | 0.977 |
| Distillation | Qwen2.5-1.5B → R1-Distill | 1.104 | 0.056 |

**Style:** Horizontal bar chart, log scale for ΔF, color-code by mechanism.

---

### **Figure 2: Taxonomy Distribution** (Stacked Bar Chart)
**Data:** 5 pairs × 7 badges
| Pair | Surgical Rank-1 | Low-Rank Adapter | Full-Rank Continual | Stochastic SGD Noise | Sparse Update | Unmodified | Small-SV Signal |
|---|---|---|---|---|---|---|---|
| LFM3 | 17 | 107 | 3 | 26 | 0 | 134 | 0 |
| Qwen Ablation | 0 | 0 | 6 | 0 | 0 | 3 | 0 |
| Qwen→R1 | 3 (bias) | 0 | 4 | 2 | 0 | 0 | 0 |
| Llama→Dolphin | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Llama→Hermes | 0 | 0 | 6 | 0 | 0 | 0 | 0 |

**Style:** Stacked horizontal bars, color per badge, legend.

---

### **Figure 3: Outlier Layer % vs Model Scale** (Line/Bar Chart)
**Data:** 11 models from inspect
| Model | Params | Outlier Layers | Total Layers | % Outlier |
|---|---|---|---|---|
| SmolLM2-360M | 361.8M | 219 | 290 | 75.5% |
| Llama-3.2-1B | 1.24B | 122 | 147 | 83.0% |
| Qwen2.5-1.5B | 986M | 257 | 339 | 75.8% |
| R1-Distill-1.5B | 1.78B | 257 | 339 | 75.8% |
| Llama-3.2-3B | 2.02B | 163 | 255 | 63.9% |
| Dolphin3.0-3B | 2.02B | 163 | 255 | 63.9% |
| Hermes-3-3B | 2.02B | 163 | 255 | 63.9% |
| Phi-4-mini | 3.84B | 163 | 196 | 83.2% |
| Gemma-3-4B | 3.88B | 323 | 444 | 72.7% |
| Qwen3.5-2B | 1.94B | 218 | 335 | 65.1% |
| Qwen3.5-4B | 4.33B | 303 | 441 | 68.7% |
| Qwen3.5-9B | 9.20B | 313 | 442 | 70.8% |

**Style:** Scatter plot (params vs % outlier) + trend line, or grouped bars.

---

### **Figure 4: Runtime Scaling** (3 Lines)
**Data:** 
| Operation | 360M | 1-2B | 3-4B | 9B |
|---|---|---|---|---|
| Inspect | 16s | 57-160s | 158-191s | 369s |
| Shallow Diff | — | 400s | 158-410s | — |
| Deep+Lens (filtered) | — | 163s | 350-530s | — |

**Style:** Log-log plot, 3 series (inspect, shallow, deep), markers.

---

### **Figure 5: LFM3 Lens Tokens** (Table + Heatmap)
**Data:** From LFM3 case study (Nov benchmark)
| Layer | Promoted (top 3) | Suppressed (top 3) | Energy |
|---|---|---|---|
| blk.11.ffn_down | dining, granite, zi | unfortunately, Mot, mot | 98.6% |
| blk.12.ffn_down | unfortunately, Unfortunately, impro | Events, viz, Spin | 98.8% |
| blk.13.ffn_down | impossible, neither, prohibited, impossibility | various | 98.0% |

**Style:** Table with colored cells for promoted (green) / suppressed (red).

---

### **Figure 6: Qwen vs LFM3 Ablation Comparison** (Side-by-Side)
**Data:** 
| Metric | LFM3 Abliteration | Qwen Abliteration |
|---|---|---|
| Mean ΔF | 0.042 | 0.047 |
| Min Cosine | 0.993 | 0.994 |
| Surgical Rank-1 Layers | 17 | 0 |
| Dominant Taxonomy | Surgical Rank-1 | Full-Rank Continual |
| Lens Quality | Clean tokens | Mojibake (no tokenizer) |

**Style:** Two-column comparison table + radar chart.

---

### **Figure 7: Architecture Diagram** (Streaming Pipeline)
**Components:**
1. **Checkpoint Readers** (SafeTensors / GGUF / Sharded)
2. **Name Alignment** (Canonicalization + RoPE Parity)
3. **Ring Buffer** (2× largest tensor)
4. **Metrics Engine** (Frobenius, Cosine, Sparsity, MAD)
5. **Spectral Engine** (Randomized SVD → RMT p-values → FDR)
6. **Geometry Engine** (Grassmannian angles, Uhlmann fidelity)
7. **Lens Engine** (ΔW × W_U → tokens)
8. **Taxonomy Classifier** (7 badges)
9. **Output** (Terminal / HTML Report / JSON)

**Style:** Flow diagram, left-to-right, boxes + arrows.

---

## 📝 PAPER STRUCTURE CHECKLIST (Verify All Present)

| Section | Required | Status |
|---|---|---|
| Title + Authors + Affiliation + Email | ✅ | In paper.md |
| Abstract (200 words) + Keywords | ✅ | In abstract.md |
| 1. Introduction | ✅ | In paper.md |
| 2. Related Work (with table) | ✅ | In paper.md |
| 3. Methodology (3.1-3.5) | ✅ | In paper.md |
| 4. Experiments (4.1, 4.1.2, 4.2, 4.3, 4.4, 4.5) | ✅ | In paper.md |
| 5. Runtime & Resource Profile | ✅ | In paper.md |
| 6. Limitations (5 bullets) | ✅ | In paper.md |
| 7. Conclusion | ✅ | In paper.md |
| References | ✅ | In paper.md |
| All 7 Figures embedded | ⏳ | **YOUR TASK** |

---

## 🎨 IRIS SKILLS TO USE

Since you have **Iris** installed (`npx skills@latest add JLSteenwyk/iris`), use these skills:

| Skill | Purpose |
|---|---|
| **scientific-plotting** | Generate all 7 figures (matplotlib/seaborn → SVG/PNG) |
| **graphical-abstract** | Create visual abstract for paper |
| **cns-replot** | Match Cell/Nature/Science style if needed |
| **colorblind-friendly** | Ensure accessible color palettes |
| **scientific-figure-checklist** | Verify figure quality before embedding |

### **Quick Start with Iris**
```bash
# In the paper directory
cd /mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper

# Use iris skills for figure generation
# Example: generate Figure 1 (Finetune Ladder)
# Use the scientific-plotting skill with the data above
```

---

## 🔧 TECHNICAL REQUIREMENTS

### **Output Format**
- **Primary:** PDF (for submission)
- **Source:** LaTeX (preferred) or Word → PDF
- **Figures:** Embed as **vector (SVG/PDF)** or high-res PNG (300 DPI)
- **Fonts:** Times New Roman embedded

### **LaTeX Template (Recommended)**
```latex
\documentclass[a4paper,12pt]{article}
\usepackage{times}
\usepackage{geometry}
\geometry{margin=1in}
\usepackage{setspace}
\onehalfspacing
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{hyperref}
% ... rest of preamble
```

### **Figure Embedding**
```latex
\begin{figure}[htbp]
\centering
\includegraphics[width=0.9\textwidth]{fig1_ladder.pdf}
\caption{Finetune Intensity Ladder: 26$\times$ range across mechanisms.}
\label{fig:ladder}
\end{figure}
```

---

## 📧 SUBMISSION DETAILS

| Item | Detail |
|---|---|
| **Email** | `SSCCS.Conference@gmail.com` |
| **Subject** | `Paper & PPT Submission — WeightDiff — Aayush Bankar — Theme B` |
| **Attachments** | 1. Paper PDF, 2. PPTX + PDF |
| **Deadline** | **EOD 25 Dec 2026** (PPT), Paper was due 24 Dec (send ASAP) |
| **Registration** | Already submitted (Student, ₹200) |

---

## ✅ QUALITY CHECKLIST (Before Sending)

- [ ] PDF opens correctly, all pages render
- [ ] Page count ≤ 6 (ideally) / ≤ 8 (max)
- [ ] All 7 figures embedded, numbered, captioned
- [ ] All tables formatted with booktabs
- [ ] References complete, consistent style
- [ ] Fonts: Times New Roman throughout
- [ ] Margins: 1 inch all sides
- [ ] Line spacing: 1.5
- [ ] Page numbers bottom right
- [ ] Abstract ≤ 200 words + keywords line
- [ ] Author info correct (Aayush Bankar, aayushbankar42@gmail.com)
- [ ] PDF file size < 100 MB

---

## 🚀 HOW TO PROCEED

1. **Read** `paper.md` and `FINAL_REPORT.md` for all content/numbers
2. **Generate 7 figures** using Iris scientific-plotting skill (output SVG + PNG)
3. **Convert paper.md → LaTeX → PDF** (or Word → PDF) with exact Doc-2 formatting
4. **Embed all figures** as vector graphics
5. **Verify** against quality checklist
6. **Export final PDF** + build PPT from `slides.md`
7. **Email** both to `SSCCS.Conference@gmail.com`

---

## 📞 CONTACT / CONTEXT

- **Author:** Aayush Bankar (aayushbankar42@gmail.com)
- **Repo:** https://github.com/Aayushbankar/wdiff (commit `b44d9bb`)
- **PyPI:** `pip install weight-diff`
- **Seminar:** SSCCS Bhavnagar, 27 Dec 2026, Theme B
- **Mode:** Offline (Bhavnagar)

---

**You have everything needed. The paper content is complete and accurate. Your job is professional typesetting and figure generation to meet exact Doc-2 specs. Good luck!**