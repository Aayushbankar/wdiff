> **Note (Historical Test Snapshot):** This Dec 23 report reflects an earlier pre-refactor milestone (`235 tests`). Current reproduced benchmarks and logs are documented in [`paper.tex`](paper.tex), [`paper.pdf`](paper.pdf), and `REPRODUCE.md` on branch `research-cross-domain-enhancement` (`284 tests`, `3.21B` corrected 3B Llama params, `5/5` reproduced diff pairs, `Qwen2.5-1.5B` triplet, and `llama-server` refusal results).

# wdiff Comprehensive Test Report — 2026-12-23

**Test period:** 2026-12-21 → 2026-12-23
**Hardware:** 8-core x86_64, 64 GB RAM, Linux 7.3.7
**wdiff version:** 0.3.0 (235 tests passing, ruff clean)

---

## 1. Model Inventory (13 models, all Q4_K_M GGUF except Qwen3-0.6B Q8_0)

| Model | Params | Size | Source | Status |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | 361.8M | 259 MB | bartowski | ✅ |
| Llama-3.2-1B-Instruct | 1.24B | 770 MB | bartowski | ✅ |
| Qwen2.5-1.5B-Instruct | 986M | 941 MB | bartowski | ✅ |
| Qwen2.5-1.5B-Uncensored-Abliterated | 986M | 941 MB | captainNemasis | ✅ |
| R1-Distill-Qwen-1.5B | 1.78B | 1.1 GB | unsloth | ✅ |
| Llama-3.2-3B-Instruct | 2.02B | 1.9 GB | bartowski | ✅ |
| Dolphin3.0-Llama3.2-3B | 2.02B | 1.9 GB | bartowski | ✅ |
| Hermes-3-Llama-3.2-3B | 2.02B | 1.9 GB | bartowski | ✅ |
| Phi-4-mini-instruct | 3.84B | 2.4 GB | unsloth | ✅ |
| Gemma-3-4B-it | 3.88B | 2.4 GB | bartowski | ✅ |
| Qwen3.5-2B | 1.94B | 1.4 GB | bartowski | ✅ |
| Qwen3.5-4B | 4.33B | 2.9 GB | bartowski | ✅ |
| Qwen3.5-9B | 9.20B | 5.8 GB | bartowski | ✅ |

**Total:** ~24 GB, all verified exact byte-size + GGUF magic.

---

## 2. Pair Diff Results (5 pairs, 4 mechanisms)

| Pair | Mechanism | Mean ΔF | Max ΔF | Min Cosine | Matched | Taxonomy (dominant) |
|---|---|---|---|---|---|---|
| LFM3 Base → Uncensored | Surgical abliteration | **0.042** | 0.115 | 0.993 | 287 | 17× Rank-1 Ablation |
| Qwen2.5-1.5B → Abliterated | Distributed abliteration | **0.047** | 0.107 | 0.994 | 338 | Full-Rank Continual |
| Llama-3B → Dolphin | Broad uncensor SFT | **0.141** | 0.228 | 0.975 | 255 | Full-Rank Continual |
| Llama-3B → Hermes | Benign chat SFT | **0.140** | 0.216 | 0.977 | 255 | Full-Rank Continual |
| Qwen2.5-1.5B → R1-Distill | Reasoning distillation | **1.104** | 2.284 | 0.056 | 338 | Full-Rank Continual |

**Key contrast:** Abliteration (0.042–0.047) ≪ SFT variants (0.14) ≪ Distillation (1.104) — **26× ladder** in weight-space change magnitude. Dolphin vs Hermes are near-identical in magnitude (0.141 vs 0.140) and taxonomy (both Full-Rank Continual), differing only in layer distribution.

Critically, the two abliteration pairs reveal **different mechanisms**: LFM3 shows surgical rank-1 ablation (17 layers), while Qwen2.5 shows distributed full-rank changes — demonstrating that wdiff distinguishes abliteration mechanisms.

### Filtered Deep+Lens (sampled layers)

| Pair | Layers tested | Taxonomy badges | Lens tokens |
|---|---|---|---|
| LFM3 (Nov) | blk.0/14/27 attn_q/ffn_down | 17× Rank-1, rest Full-Rank/SGD | Clean refusal words: `unfortunately`, `prohibited`, `impossible` |
| Qwen Abliteration | blk.0/14/27 attn_q/ffn_down | 0× Rank-1, 6× Full-Rank, 3× Unmodified | Garbled (no tokenizer passed) |
| Qwen→R1 | blk.0/14/27 attn_q/ffn_down | 3× Rank-1 (bias), 4× Full-Rank, 2× SGD | Garbled (no tokenizer passed) |
| Llama→Dolphin | blk.0/14/27 attn_q/ffn_down | 6× Full-Rank | Garbled |
| Llama→Hermes | blk.0/14/27 attn_q/ffn_down | 6× Full-Rank | Garbled |

**Note:** Lens output is interpretable only where ΔW energy is concentrated (LFM3 case). Without explicit `--tokenizer`, tokens are mojibake. Bias tensors (1-D) trivially flag "Surgical Rank-1" — taxonomy artifact (Error #14 in ledger).

**Key finding:** The two abliteration pairs reveal **different mechanisms**: LFM3 shows surgical rank-1 ablation (17 layers), while Qwen2.5 shows distributed full-rank changes — demonstrating that wdiff distinguishes abliteration mechanisms.

---

## 3. Inspect Results (11 models, all Q4_K_M)

| Model | Tensors | Params | Dead | Outlier layers | % Outlier | Readiness | Inspect time |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 290 | 361.8M | 0 | 219 | 75.5% | POOR | 16s |
| Llama-3.2-1B | 147 | 1.24B | 0 | 122 | 83.0% | POOR | 57s |
| Qwen2.5-1.5B | 339 | 986M | 0 | 257 | 75.8% | POOR | 79s |
| R1-Distill-1.5B | 339 | 1.78B | 0 | 257 | 75.8% | POOR | 79s |
| Llama-3.2-3B | 255 | 2.02B | 0 | 163 | 63.9% | POOR | 158s |
| Dolphin3.0-3B | 255 | 2.02B | 0 | 163 | 63.9% | POOR | 160s |
| Hermes-3-3B | 255 | 2.02B | 0 | 163 | 63.9% | POOR | 162s |
| Phi-4-mini | 196 | 3.84B | 0 | 163 | 83.2% | POOR | 158s |
| Gemma-3-4B | 444 | 3.88B | 0 | 323 | 72.7% | POOR | 184s |
| Qwen3.5-2B | 335 | 1.94B | 28 | 218 | 65.1% | POOR | 98s |
| Qwen3.5-4B | 441 | 4.33B | 0 | 303 | 68.7% | POOR | 191s |
| Qwen3.5-9B | 442 | 9.20B | 1 | 313 | 70.8% | POOR | 369s |

**Pattern:** Every model flags POOR (count-based threshold >3 outlier layers). Outlier % ranges 63–83% — **threshold design flaw** (Bug B3). Dead neurons rare (0–28). Inspect time scales ~linearly with params (~20–25M param/s).

---

## 4. Runtime & Resource Profile

| Operation | Model scale | Time | Peak RAM | Notes |
|---|---|---|---|---|
| Inspect | 360M | 16s | ~1.1 GB | |
| Inspect | 1–2B | 57–160s | ~1.1–2.5 GB | |
| Inspect | 3–4B | 158–191s | ~2.5–4 GB | |
| Inspect | 9B | 369s | ~5 GB | |
| Shallow diff | 1.5B | 400s | ~4 GB | Load 5–8 |
| Shallow diff | 3B | 158–410s | ~4 GB | |
| Deep+lens (filtered 6 tensors) | 1.5B | 163s | 1.9 GB | |
| Deep+lens (filtered 6 tensors) | 3B | 350–530s | 2.5–2.6 GB | |
| Deep+lens (full, 339 tensors) | 1.5B | >900s (timeout) | — | |

**Honest assessment:** Full deep+lens on >1B models is **not "ultra-fast"** — 10–15 min under load. Paper must report mode-specific times and not claim deep mode is fast.

---

## 5. Bugs Confirmed (from test run)

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| **B1** | HIGH | `.env` not git-ignored | `git status` shows `?? .env` |
| **B2** | MED-HIGH | NaN tensor crashes `--deep` | `LinAlgError: SVD did not converge` |
| **B3** | MED | Inspect POOR on ALL models | Count-based threshold >3 layers |
| **B4** | MED | Deep mode 10–15 min, not "fast" | 900s timeout on 1.5B full deep |
| **B5** | MED-LOW | LoRA missing config → silent fallback | AVA adapter no warning |
| **B6** | LOW | Truncated file error cryptic | "index 0 out of bounds" |
| **B7** | LOW | Bias tensors flag Surgical Rank-1 | 1-D artifact (Error #14) |
| **B8** | LOW | Lens garbage without tokenizer | Mojibake tokens |

---

## 6. Paper-Ready Figures (what you have for the seminar)

### Figure 1: Finetune Intensity Ladder (bar chart)
```
Mechanism                      Mean ΔF    Min Cosine
Abliteration (LFM3)            0.042      0.993
Abliteration (Qwen2.5)         0.047      0.994
Broad SFT (Dolphin)            0.141      0.975
Benign SFT (Hermes)            0.140      0.977
Distillation (Qwen→R1)         1.104      0.056
```

### Figure 2: Taxonomy Distribution (stacked bars per pair)
- LFM3: 17 Rank-1, 107 LoRA-like, 26 SGD, 3 Full-Rank
- Qwen Abliteration: 0 Rank-1, 6 Full-Rank, 3 Unmodified
- Qwen→R1: 3 Rank-1 (bias), 4 Full-Rank, 2 SGD
- Llama→Dolphin: 6 Full-Rank
- Llama→Hermes: 6 Full-Rank

### Figure 3: Outlier Layer % vs Model Scale
All models 63–83% outlier layers → POOR (threshold flaw)

### Figure 4: Runtime Scaling (inspect + shallow + deep)
Linear param-scaling for inspect; deep mode superlinear

---

## 7. Paper Sections Ready to Assemble

**Abstract** (from earlier) — update throughput numbers with measured values.

**1. Introduction** — "git diff for weights" + education access (CPU-only).

**2. Related Work** — modeldelta/mergekit-diff/WeightWatch/Forge NC table.

**3. Methodology** — streaming ring buffer (2× largest tensor), RMT p-values (Tracy-Widom + FDR), Grassmannian geometry, static logit lens, 7-badge taxonomy.

**4. Experiments**
- 4.1 Abliteration detection (LFM3 case study)
- 4.1.2 Cross-family abliteration mechanism discrimination (Qwen2.5)
- 4.2 Finetune taxonomy (4 mechanisms, 5 pairs)
- 4.3 Cross-format parity (RoPE deinterleaving)
- 4.4 Inspect benchmark (11 models, scale sweep)
- 4.5 RMT calibration (synthetic: perfect rank recovery, 0/20 FPR)

**5. Limitations** — lens needs tokenizer; bias-tensor artifact; deep mode slow; POOR threshold; no behavioral eval.

**6. Conclusion** — open-source, CPU-only, education-ready.

---

## 8. Presentation (10 min slot: 8 min talk + 2 min Q&A)

**Slide plan (8 slides):**
1. Title + "git diff for neural weights"
2. Problem: benchmarks don't show *what changed*
3. LFM3 demo: 17 Rank-1 layers, suppressed `unfortunately/prohibited/impossible`
4. Method in 3 bullets: streaming + RMT p-values + logit lens
5. Finetune ladder: 0.042 → 0.14 → 1.10 (three mechanisms)
6. Inspect: 11 models, all POOR (threshold finding)
7. Honest limitations (4 bullets)
8. `pip install weight-diff` + QR to GitHub/PyPI

**Q&A prep:** "Isn't this just SVD?" → "SVD + RMT p-values/FDR + streaming + cross-format + lens — no competitor combines these."

---

## 9. Immediate Next Steps (before 24th paper / 25th PPT)

1. **Fix P0 bugs:** `.gitignore` add `.env`; `isfinite` guard in `diff.py`; paper numbers by mode.
2. **Soften inspect claim** → "risk indicator" with threshold citation.
3. **Add calibration table** (RMT perfect recovery) to paper.
4. **Build 8-slide deck** with LFM3 screenshot + ladder chart.
5. **Register TODAY** (deadline 22nd — form was saved yesterday, Category=Student, submit now).
6. **Email paper + PPT** to `SSCCS.Conference@gmail.com` by 24th/25th deadlines.

---

*All raw JSON outputs in `/mnt/legion/wdiff_test/`. Models in `/mnt/legion/models/`. Ready for paper assembly.*