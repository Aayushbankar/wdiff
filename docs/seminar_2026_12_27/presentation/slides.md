# Presentation Slides — "WeightDiff: git diff for Neural Weights"

**Event:** National Seminar on AI in Education, SSCCS Bhavnagar  
**Date:** 27 December 2026  
**Slot:** 3:00–5:00 PM (Paper Presentation)  
**Duration:** 8 min talk + 2 min Q&A  
**Presenter:** Aayush Bankar  

---

## Slide 1: Title Slide
**Title:** WeightDiff (wdiff): Memory-Bounded Weight-Space Forensics for Auditing LLM Fine-Tunes Without Inference  
**Subtitle:** git diff for neural weights — CPU-only, statistically rigorous, open-source  
**Presenter:** Aayush Bankar  
**Affiliation:** Independent Researcher  
**Contact:** aayushbankar42@gmail.com | github.com/Aayushbankar/wdiff  
**Event:** National Seminar on AI in Education, SSCCS Bhavnagar, 27 Dec 2026  
**QR Code:** → github.com/Aayushbankar/wdiff (PyPI: `pip install weight-diff`)

**Speaker Notes:** "Good afternoon. I'm Aayush Bankar. Today I'll present wdiff — a tool that does for neural network weights what git diff does for code. It's CPU-only, open-source, and brings statistical rigor to model auditing."

---

## Slide 2: The Problem
**Title:** Benchmarks Give Scores. We Need Mechanisms.

**Visual:** Two columns
- **Left (Current State):** MMLU 72%, GSM8K 85%, HumanEval 90% → "Model is good"
- **Right (What We Need):** "What *mechanically* changed?" → Surgical abliteration? Broad SFT? Distillation? Quantization noise?

**Bullet Points:**
- 500,000+ fine-tuned models on Hugging Face — no audit trail
- "Uncensored," "Distilled," "Merged" — marketing terms, not technical descriptions
- Benchmarks (MMLU, GSM8K) measure *behavior*, not *weight mechanics*
- Existing tools: heuristic thresholds, GPU-dependent, or closed-source ($3K–30K)

**Speaker Notes:** "When you download an 'uncensored' model from Hugging Face, how do you know what was actually done to it? Benchmarks give you a score. They don't tell you if a refusal direction was surgically removed, or if the whole model was broadly retrained. That's the gap wdiff fills."

---

## Slide 3: The Demo — LFM3 Abliteration Detection
**Title:** Live Forensics: LFM3-1.7B Base vs. Uncensored

**Visual:** Two-panel layout
- **Left:** Taxonomy distribution pie/bar chart
  - Unmodified: 134 (46.7%)
  - LoRA-like: 107 (37.3%)
  - **Surgical Rank-1 Ablation: 17 (5.9%)** ← **highlighted**
  - SGD Noise: 26 (9.1%)
  - Full-Rank: 3 (1.0%)
- **Right:** Logit Lens decoded tokens (blk.11–13)
  - **Suppressed:** `unfortunately`, `prohibited`, `impossible`, `neither`, `impossibility`
  - **Promoted:** `dining`, `granite`, `zi`, `target`, `invalid`

**Key Metrics:** 287/287 tensors matched | Mean ΔF = 0.042 | Min cosine = 0.993 | 17 Rank-1 layers

**Speaker Notes:** "This is our headline result. We diffed the LFM3-1.7B base model against its 'uncensored' variant. 17 layers show surgical rank-1 ablation — the refusal direction was precisely zeroed out. The logit lens, running with zero forward passes, decodes the exact suppressed concepts: unfortunately, prohibited, impossible. This is weight-space forensics: we read the surgery from the weights alone, no inference needed."

---

## Slide 4: Method — Three Core Innovations
**Title:** How It Works: Streaming + Statistics + Semantics

**Three Columns:**

| **Streaming** | **Statistics** | **Semantics** |
|---|---|---|
| Ring buffer bounds heap to 2× largest tensor (≈1.1 GB) | RMT signal detection: MP edge + Tracy–Widom + FDR (α=0.05) | Static logit lens: ΔW singular vectors × W_U → English concepts |
| Processes 9B params on consumer CPU | Per-singular-value p-values, BH-FDR control | Zero forward passes, <70 MB RAM |
| Cross-format: SafeTensors, GGUF, sharded | Grassmannian geometry: principal angles, Uhlmann fidelity | Interpretable where ΔW energy concentrates |

**Speaker Notes:** "Three innovations. First, streaming: we never load the full model. Heap scales with the largest tensor, not model size. Second, statistics: we use Random Matrix Theory — Marčenko–Pastur noise floor, Tracy–Widom corrections, FDR control. This gives us calibrated p-values, not heuristic thresholds. Third, semantics: the logit lens projects weight changes into vocabulary space, giving you English words for what changed."

---

## Slide 5: The Finetune Intensity Ladder
**Title:** Three Mechanisms, One Ladder — 26× Range

**Visual:** Horizontal bar chart (log scale)

| Mechanism | Pair | Mean ΔF | Min Cosine | Taxonomy |
|---|---|---|---|---|
| **Abliteration** | LFM3 Base → Uncensored | **0.042** | 0.993 | 17× Rank-1 |
| **Broad SFT** | Llama-3B → Dolphin3.0 | **0.141** | 0.975 | Full-Rank |
| **Benign SFT** | Llama-3B → Hermes-3 | **0.140** | 0.977 | Full-Rank |
| **Distillation** | Qwen2.5 → R1-Distill | **1.104** | 0.056 | Full-Rank |

**Key Insight:** Abliteration (0.042) ≪ SFT (0.14) ≪ Distillation (1.104) — **26× ladder** in weight-space change magnitude. Dolphin vs Hermes: near-identical magnitude (0.141 vs 0.140), both Full-Rank Continual — they differ in *which* layers, not *how much*.

**Speaker Notes:** "This is our central comparative result. Four pairs, three mechanisms. Abliteration changes weights by 0.042 Frobenius. Broad SFT (Dolphin) and benign SFT (Hermes) both around 0.14 — 3× more. But reasoning distillation (R1-Distill) is 1.104 — 26× the abliteration signal. The taxonomy tells the same story: abliteration is surgical rank-1; everything else is full-rank continual learning. Dolphin and Hermes are indistinguishable in magnitude — they're both broad SFT, just different layer distributions."

---

## Slide 6: Inspect at Scale — The Threshold Finding
**Title:** 11 Models, One Finding: Every Model Flags POOR

**Visual:** Table + bar chart

| Model | Params | Outlier Layers | % Outlier | Readiness |
|---|---|---|---|---|
| SmolLM2-360M | 361M | 219/290 | 75.5% | POOR |
| Llama-3.2-1B | 1.24B | 122/147 | 83.0% | POOR |
| Qwen2.5-1.5B | 986M | 257/339 | 75.8% | POOR |
| R1-Distill-1.5B | 1.78B | 257/339 | 75.8% | POOR |
| Llama-3.2-3B | 2.02B | 163/255 | 63.9% | POOR |
| Dolphin3.0-3B | 2.02B | 163/255 | 63.9% | POOR |
| Hermes-3-3B | 2.02B | 163/255 | 63.9% | POOR |
| Phi-4-mini | 3.84B | 163/196 | 83.2% | POOR |
| Gemma-3-4B | 3.88B | 323/444 | 72.7% | POOR |
| Qwen3.5-2B | 1.94B | 218/335 | 65.1% | POOR |
| Qwen3.5-4B | 4.33B | 303/441 | 68.7% | POOR |
| Qwen3.5-9B | 9.20B | 313/442 | 70.8% | POOR |

**Finding:** All 11 models flag POOR (threshold: >3 outlier layers). Outlier % ranges 63–83%. **This is a threshold design flaw, not a model property.** Dead neurons rare (0–28). Throughput: ~20–25M param/s.

**Speaker Notes:** "We inspected 11 models from 360M to 9.2B parameters. Every single one flags POOR quantization readiness. The threshold is count-based: more than 3 outlier layers = POOR. But outlier layers range from 63% to 83% across all models. This isn't telling you about the model — it's telling you the threshold is broken. This is an honest finding we're reporting."

---

## Slide 7: Honest Limitations
**Title:** What wdiff Does NOT Do (Yet)

**Four Bullets:**

1. **Logit lens needs explicit tokenizer** — without `--tokenizer`, tokens are mojibake. Interpretable only where ΔW energy concentrates (LFM3 case).
2. **Bias tensors (1-D) trivially flag "Surgical Rank-1"** — taxonomy artifact. 1-D tensors should be excluded from taxonomy claims.
3. **Deep mode is not "ultra-fast"** — full deep+lens on >1B models takes 10–15 min. We report mode-specific times.
4. **Inspect POOR threshold is count-based** (>3 outlier layers) → flags all models. Design flaw, not model property.
5. **No behavioral evaluation** — weights only; correlation with downstream tasks is future work.

**Speaker Notes:** "I want to be upfront about limitations. The logit lens is powerful but needs a tokenizer. Bias tensors trigger false surgical badges. Deep mode is slow — we don't claim it's fast. The POOR threshold is broken. And we only analyze weights, not behavior. These are in the paper's limitations section."

---

## Slide 8: Get Started + Links
**Title:** Open Source · CPU-Only · Education Ready

**Visual:** Three columns with large icons/QR codes

| **Install** | **Repository** | **Paper & Docs** |
|---|---|---|
| `pip install weight-diff` | github.com/Aayushbankar/wdiff | Paper: this presentation |
| `wdiff modelA.gguf modelB.gguf --deep --lens` | 235 tests passing | `docs/seminar_2026_12_27/` |
| `wdiff inspect model.gguf --deep` | MIT License | PyPI: weight-diff |

**Commands:**
```bash
# Abliteration detection
wdiff base.gguf uncensored.gguf --deep --lens --report report.html

# Single-model health audit
wdiff inspect model.gguf --deep

# Cross-format diff (SafeTensors vs GGUF)
wdiff model.safetensors model.gguf --deep
```

**Speaker Notes:** "wdiff is on PyPI right now. `pip install weight-diff`. It's MIT licensed, 235 tests passing, runs on any CPU. The paper, all raw data, and documentation are in the repo under docs/seminar_2026_12_27. Thank you — happy to take questions."

---

## Backup Slides (for Q&A)

### Backup 1: RMT Calibration
- Synthetic rank recovery: 0→0, 1→1, 4→4, 16→16 (perfect 20/20)
- BBP phase transition at signal scale ≈0.1
- Pure noise FPR: 0/20 at α=0.05

### Backup 2: Cross-Format Parity
- RoPE parity ablation: `--no-rope-parity` inflates ΔF 3–5× on attention tensors
- With parity: cross-format matches same-format baseline

### Backup 3: Runtime Honesty
- Inspect: 16s (360M) → 369s (9B), ~20M param/s
- Shallow diff: 158–410s (3B)
- Deep+lens (filtered): 163s (1.5B) → 530s (3B)
- Full deep: >900s (timeout) — not "fast"

### Backup 4: Competitor Table
| Feature | wdiff | modeldelta | mergekit-diff | WeightWatch | Forge NC |
|---|---|---|---|---|---|
| Streaming | ✅ | ✅ | ❌ | ❌ | ❌ |
| RMT p-values | ✅ | ❌ | ❌ | ❌ | ❌ |
| Taxonomy | 7 badges | 4 heuristic | ❌ | ❌ | 161 scenarios |
| Cross-format | ✅ RoPE | Partial | ❌ | ❌ | ✅ |
| Lens | ✅ static | ❌ | ❌ | Behavioral | ❌ |
| License | MIT | MIT | Apache 2 | AGPL | Proprietary |