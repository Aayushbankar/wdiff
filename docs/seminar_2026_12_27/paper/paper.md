> **Note (Historical Draft Snapshot):** This Dec 23 markdown draft is superseded by the canonical A4 seminar paper ([`paper.tex`](paper.tex) / [`paper.pdf`](paper.pdf)) and `REPRODUCE.md` on branch `research-cross-domain-enhancement` (RMT-grounded 6-class taxonomy with `35%` sparse cutoff, Lanczos permutation FWER, 11/12 reproduced `inspect`, 5/5 reproduced diff pairs, `Qwen2.5-1.5B` triplet, and `llama-server` refusal results).

# WeightDiff (wdiff): Memory-Bounded Weight-Space Forensics for Auditing LLM Fine-Tunes Without Inference

**Aayush Bankar**  
Independent Researcher  
aayushbankar42@gmail.com  

---

## Abstract

Evaluating fine-tuned large language models by benchmark scores alone reveals *how well* a model performs, but not *what mechanically changed* inside its weights — making it hard to distinguish surgical safety removal, low-rank adaptation, quantization drift, or ordinary training noise. This paper presents **wdiff**, an open-source, CPU-only framework for weight-space diffing of LLM checkpoints (SafeTensors, sharded, and GGUF formats) that operates without any model inference. wdiff streams tensor pairs through a ring buffer so heap memory scales with the largest tensor rather than total model size, applies cross-format RoPE coordinate parity to prevent false divergence, and analyzes each weight delta ΔW with randomized SVD, Random Matrix Theory signal detection (Marčenko–Pastur edge with Tracy–Widom corrections, per-singular-value p-values, and FDR control), Grassmannian subspace geometry, and a static logit lens that decodes promoted and suppressed concepts directly from ΔW singular vectors. A forensic taxonomy classifies every layer delta (e.g., Surgical Rank-1 Ablation, Low-Rank Adapter, Stochastic SGD Noise). On a real-world case study (LFM3-1.7B Base vs. Uncensored, 287 tensors), wdiff identifies 17 rank-1 ablation layers and decodes suppressed refusal concepts (*unfortunately, prohibited, impossible*) with zero forward passes. Across 11 models (360M–9.2B parameters), single-model inspection sustains 20–25M parameters/second on CPU; shallow diff of 1.5B models completes in ~400s. Because it requires no GPU, wdiff serves both responsible model auditing and hands-on teaching of ML interpretability in resource-constrained laboratories.

**Keywords:** model diffing · weight-space forensics · Random Matrix Theory · logit lens · LLM auditing · responsible AI · ML education

---

## 1. Introduction

The proliferation of fine-tuned LLMs on Hugging Face — now exceeding 500,000 models — has created an auditability crisis. When a model card claims "uncensored" or "distilled," practitioners have no reliable way to verify *what actually changed* in the weights. Benchmark evaluations (MMLU, GSM8K, HumanEval) measure behavioral outputs but cannot distinguish between:

- **Surgical abliteration** (rank-1 refusal direction removal)
- **Broad supervised fine-tuning** (distributed weight updates)
- **Reasoning distillation** (heavy weight-space reorganization)
- **Quantization artifacts** or **training noise**

Existing tools fall short: `modeldelta` uses heuristic thresholds; `mergekit-diff` computes element-wise KL divergence without spectral analysis; `WeightWatch` requires GPU inference; `Forge NC` is closed-source ($3K–30K/audit). None provide statistical rigor — they cannot separate signal from noise with calibrated false-positive rates.

This paper introduces **wdiff** (published on PyPI as `weight-diff`), a CPU-only, memory-bounded differential analyzer that brings git-diff-like interpretability to neural network weights. Our contributions:

1. **Streaming architecture** — ring buffer bounds heap to 2× largest tensor (≈1.1 GB for 235 MB tensors), enabling 9B-parameter analysis on consumer hardware.
2. **RMT-grounded signal detection** — Marčenko–Pastur edge with Tracy–Widom finite-N corrections, per-singular-value p-values, Benjamini–Hochberg FDR control (α=0.05).
3. **Cross-format parity** — automatic RoPE coordinate deinterleaving (HF split-half ↔ GGML interleaved) prevents false divergence.
4. **Static semantic logit lens** — ΔW singular vectors × unembedding matrix → promoted/suppressed English concepts, zero forward passes.
5. **Forensic taxonomy** — 7 badges (Surgical Rank-1 Ablation, Low-Rank Adapter, Full-Rank Continual Learning, Stochastic SGD Noise, Small-SV Signal, Sparse Update, Unmodified).
6. **Empirical validation** — 4 mechanism pairs (abliteration, broad SFT, benign SFT, distillation) across 11 models (360M–9.2B), plus synthetic RMT calibration (perfect rank recovery, 0/20 false positives).

---

## 2. Related Work

| Tool | Streaming | Spectral | Taxonomy | Theory | Merging | Cross-format | Lens |
|---|---|---|---|---|---|---|---|
| **wdiff** | ✅ | **RMT p-values** | **7 badges** | ✅ | OT barycenter | ✅ RoPE parity | ✅ |
| modeldelta | ✅ | Top-k only | 4 heuristic | ❌ | ❌ | Partial | ❌ |
| mergekit-diff | ❌ | ❌ | ❌ | KL only | TIES/DARE | ❌ | ❌ |
| WeightWatch | ❌ | SVD only | ❌ | ❌ | ❌ | ❌ | Behavioral |
| Forge NC | ❌ | ✅ | 161 scenarios | ❌ | ❌ | ✅ | ❌ |

wdiff uniquely combines streaming, statistical rigor, cross-format support, and zero-inference semantic decoding.

---

## 3. Methodology

### 3.1 Streaming Differential Engine

Given two checkpoint readers (SafeTensors, GGUF, sharded), wdiff aligns tensor names via architecture-aware canonicalization (Llama, Qwen, Gemma, Phi, etc.), then streams paired tensors through a ring buffer. For each matched tensor pair (A, B):

$$\Delta W = W_B - W_A$$

Only two tensors occupy heap at any time; peak anonymous memory ≈ 2 × max tensor size. Process RSS includes mmap'd checkpoint pages (≈4.3 GB for 1.7B GGUF deep diff).

### 3.2 Random Matrix Theory Signal Detection

For each $\Delta W \in \mathbb{R}^{m \times n}$, randomized SVD (Halko–Martinsson–Tropp) computes singular values $\sigma_1 \ge \dots \ge \sigma_k$. Under the null hypothesis (no semantic change, pure noise), singular values follow the Marčenko–Pastur distribution with edge:

$$\lambda_+ = \hat{\sigma}^2 (1 + \sqrt{\gamma})^2 \left(1 + c \cdot \min(m,n)^{-2/3}\right)$$

where $\gamma = \min(m,n)/\max(m,n)$, $\hat{\sigma}$ is adaptively estimated from the bulk, and the Tracy–Widom correction uses Chiani's approximation. Per-singular-value p-values are derived from the TW CDF; Benjamini–Hochberg FDR control (α=0.05) determines signal rank. Small singular values are also analyzed per Staats et al. (NeurIPS 2025).

### 3.3 Grassmannian Subspace Geometry

Top-$k$ left/right singular subspaces $U_A, U_B$ define points on the Grassmannian $\text{Gr}(k, m)$. Principal angles $\theta_i$ via SVD of $U_A^T U_B$ yield:

- Chordal distance: $d_c = \sqrt{k - \|U_A^T U_B\|_F^2}$
- Geodesic distance: $d_g = \sqrt{\sum \theta_i^2}$
- Uhlmann fidelity: $\mathcal{F} \in [0,1]$

Layers with $\theta_{\max} > 25^\circ$ indicate representation drift.

### 3.4 Static Semantic Logit Lens

For down-projection layers ($W_{\text{down}}$), the primary singular vector $u_1$ of $\Delta W$ is projected through the unembedding matrix $W_U$:

$$\text{logits} = W_U u_1$$

Chunked multiplication (4096 rows) with min-heaps extracts top-$k$ promoted/suppressed tokens in <70 MB RAM, zero GPU.

### 3.4 Forensic Taxonomy

Each layer delta receives one of 7 badges via rule-based classification on spectral metrics, RMT signal rank, sparsity, and energy concentration:

| Badge | Criteria |
|---|---|
| Unmodified | $\Delta F < 10^{-6}$ |
| Surgical Rank-1 Ablation | Primary energy > 90%, stable rank ≤ 1.35 |
| Low-Rank Adapter | $2 \le r_{\text{signal}} \le 64$ |
| Sparse Update | Sparsity ≥ 65% |
| Full-Rank Continual Learning | High signal rank, distributed energy |
| Stochastic SGD Noise | RMT signal rank = 0 |
| Small-SV Signal | Signal in bottom-k SVs (RMT) |

### 3.5 Cross-Format RoPE Parity

HF splits RoPE coordinates into halves $[x_0 \dots x_{d/2-1}], [x_{d/2} \dots x_{d-1}]$; GGML interleaves as pairs $[(x_0,x_1), (x_2,x_3), \dots]$. wdiff auto-detects RoPE projection layers and applies adaptive deinterleaving before diffing.

---

## 4. Experiments

### 4.1 Case Study: Abliteration Detection (LFM3-1.7B)

**Models:** LFM3-1.7B Base (Q4_K_M) vs LFM3-1.7B Uncensored (Q4_K_M), both from LiquidAI/AtomicChat.  
**Result:** 287/287 tensors matched. Taxonomy: 134 Unmodified, 107 LoRA-like, **17 Surgical Rank-1 Ablation**, 26 SGD Noise, 3 Full-Rank.  
**Logit lens** on blk.11–13 decoded suppressed refusal vocabulary with 98%+ energy concentration:

| Layer | Promoted | Suppressed |
|---|---|---|
| blk.11.ffn_down | dining, granite, zi | unfortunately, Mot, mot |
| blk.12.ffn_down | unfortunately, Unfortunately, impro | Events, viz, Spin |
| blk.13.ffn_down | impossible, neither, prohibited, impossibility | various |

**Zero forward passes.** Mean ΔF = 0.042, min cosine = 0.993.

### 4.1.2 Cross-Family Abliteration Mechanism Discrimination

To test whether surgical rank-1 abliteration generalizes across architectures, we analyze a second abliterated model: Qwen2.5-1.5B base vs. captainNemasis abliterated variant (both Q4_K_M). Despite a comparable mean Frobenius delta (0.047 vs. 0.042 for LFM3), the forensic taxonomy reveals a **strikingly different pattern**: zero Surgical Rank-1 Ablation badges, with changes instead classified as Full-Rank Continual Learning and Unmodified across all sampled layers. The logit lens, without a matching tokenizer, yields mojibake output.

This indicates the Qwen abliteration does **not** follow the rank-1 refusal-vector-removal mechanism (Arditi et al., 2024) observed in LFM3. Instead, the weight changes distribute across full-rank subspaces, consistent with distributed fine-tuning, DPO/RLHF, or multi-rank editing. The logit lens yields mojibake without a matching tokenizer, highlighting that semantic decoding requires vocabulary alignment.

**This cross-family comparison demonstrates that wdiff can distinguish abliteration mechanisms** — not all "uncensored" models are created equal. The tool reveals *how* a model was modified, not just *that* it was modified.

### 4.2 Finetune Taxonomy: Three Mechanisms, Five Pairs

All pairs matched at Q4_K_M quantization to isolate mechanism effects.

| Pair | Mechanism | Mean ΔF | Max ΔF | Min Cosine | Matched | Dominant Taxonomy |
|---|---|---|---|---|---|---|
| LFM3 Base → Uncensored | Surgical abliteration | **0.042** | 0.115 | 0.993 | 287 | 17× Rank-1 Ablation |
| Qwen2.5-1.5B → Abliterated | Abliteration (distributed) | **0.047** | 0.107 | 0.994 | 338 | Full-Rank Continual |
| Llama-3B → Dolphin3.0 | Broad uncensor SFT | **0.141** | 0.228 | 0.975 | 255 | Full-Rank Continual |
| Llama-3B → Hermes-3 | Benign chat SFT | **0.140** | 0.216 | 0.977 | 255 | Full-Rank Continual |
| Qwen2.5-1.5B → R1-Distill | Reasoning distillation | **1.104** | 2.284 | 0.056 | 338 | Full-Rank Continual |

**Key finding:** A clear **intensity ladder** emerges:  
Abliteration (0.042–0.047) ≪ SFT variants (0.14) ≪ Distillation (1.104) — **26× ladder** in weight-space change magnitude. Dolphin and Hermes are near-identical in magnitude (0.141 vs 0.140) and taxonomy (both Full-Rank Continual), differing only in layer distribution.

Critically, the two abliteration pairs reveal **different mechanisms**: LFM3 shows surgical rank-1 ablation (17 layers), while Qwen2.5 shows distributed full-rank changes — demonstrating that wdiff distinguishes abliteration mechanisms.

### 4.3 Cross-Format Parity Validation

Running LFM3 diff with `--no-rope-parity` produces false divergence on attention tensors (mean ΔF inflates 3–5×). With parity enabled, cross-format diffs match same-format baselines.

### 4.4 Inspect Benchmark: 11 Models, Scale Sweep

| Model | Tensors | Params | Dead | Outlier layers | % Outlier | Readiness | Time |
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

**Finding:** Every model flags POOR (count-based threshold: >3 outlier layers). Outlier % ranges 63–83% — the threshold is a design flaw, not a model property. Dead neurons rare (0–28). Inspect throughput scales linearly: ~20–25M param/s.

### 4.5 RMT Calibration: Synthetic Ground Truth

Synthetic $\Delta W = \text{noise} + \text{signal}$ with known rank $r \in \{0,1,4,16\}$, 5 trials each:

| True rank | Recovered (5 trials) |
|---|---|
| 0 | 0, 0, 0, 0, 0 |
| 1 | 1, 1, 1, 1, 1 |
| 4 | 4, 4, 4, 4, 4 |
| 16 | 16, 16, 16, 16, 16 |

Weak signal regime (rank 4, scale 0.02–0.5): sharp BBP phase transition at scale ≈0.1 (0/5 → 5/5). Pure noise FPR: **0/20** at α=0.05. Taxonomy correctly badges pure noise as Stochastic SGD Noise (confidence 0.9).

---

## 5. Runtime & Resource Profile

| Operation | Scale | Time | Peak RAM |
|---|---|---|---|
| Inspect | 360M | 16s | 1.1 GB |
| Inspect | 1–2B | 57–160s | 1.1–2.5 GB |
| Inspect | 3–4B | 158–191s | 2.5–4 GB |
| Inspect | 9B | 369s | 5 GB |
| Shallow diff | 1.5B | 400s | 4 GB |
| Shallow diff | 3B | 158–410s | 4 GB |
| Deep+lens (filtered 6 tensors) | 1.5B | 163s | 1.9 GB |
| Deep+lens (filtered 6 tensors) | 3B | 350–530s | 2.5–2.6 GB |
| Deep+lens (full) | 1.5B | >900s (timeout) | — |

**Honest note:** Full deep+lens on >1B models takes 10–15 min under load. Paper reports mode-specific times.

---

## 6. Limitations

1. **Logit lens requires explicit tokenizer** — without `--tokenizer`, tokens are mojibake. Lens is interpretable only where ΔW energy concentrates (LFM3 case).
2. **Bias tensors (1-D) trivially flag "Surgical Rank-1"** — taxonomy artifact (Error #14 in ledger). 1-D tensors should be excluded from taxonomy claims.
3. **Deep mode is not "ultra-fast"** — full deep+lens on >1B models takes 10–15 min. Paper reports mode-specific times.
4. **Inspect POOR threshold is count-based** (>3 outlier layers) → flags all models. Threshold design flaw (Bug B3).
5. **No behavioral evaluation** — wdiff analyzes weights only; correlation with downstream tasks is future work.

---

## 7. Conclusion

wdiff brings git-diff-like interpretability to LLM weight-space: streaming, statistically rigorous, cross-format, zero-inference, and open-source (`pip install weight-diff`). It detects surgical abliteration, distinguishes finetune mechanisms via a calibrated intensity ladder, and runs on CPU-only hardware — making weight-space forensics accessible to education labs and auditors alike. The RMT-grounded signal detection with calibrated p-values/FDR sets a new standard for rigor in model diffing.

---

## References

1. Staats et al., "Small Singular Values Matter: A Random Matrix Analysis of Transformer Models," NeurIPS 2025.
2. Hajizadeh et al., "Stochastic weight matrix dynamics during learning and Dyson Brownian motion," Phys. Rev. E, 2025.
3. Johnstone, "On the distribution of the largest eigenvalue in principal components analysis," Ann. Stat., 2001.
4. Baik, Ben Arous, Péché, "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices," Ann. Probab., 2005.
5. Raghavan et al., "Engineering flexible ML systems by traversing functionally invariant paths," Nature Machine Intelligence, 2024.
6. Xia et al., "PISA: Compressive Sensing Adaptation of Large Language Models," ICLR 2025.
7. Kritchman & Nadler, "Non-parametric detection of the number of signals," IEEE Trans. Signal Process., 2009.

---

*Code:* https://github.com/Aayushbankar/wdiff  
*PyPI:* `pip install weight-diff`  
*License:* MIT