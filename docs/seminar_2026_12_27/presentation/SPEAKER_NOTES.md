# Speaker Notes & Technical Q&A — WeightDiff (`wdiff`)

**Target Duration:** 10 minutes (Core Slides 1–10: ~45–75 seconds per slide).  
**Backup Slides:** Slides 11–15 (for technical Q&A).

---

## Core Presentation (Slides 1–10)

### Slide 1 — Title (~45s)
- **Main Point:** Introduce `wdiff` as an inference-free, CPU-only weight inspection tool.
- **Spoken Explanation:** Open-weight fine-tuned LLMs often carry informal labels like "abliterated" or "distilled," yet downstream users rarely inspect the weights themselves. WeightDiff (`wdiff`) brings structured weight-space inspection to standard CPU workstations without running model inference.
- **Transition:** Let's start with the auditability gap this addresses.
- **Likely Question:** *Is `wdiff` meant to replace evaluation benchmarks?*  
  **Answer:** No—it complements behavioral benchmarks by inspecting parameter structure rather than task outputs.

### Slide 2 — The Problem (~60s)
- **Main Point:** Behavioral benchmarks cannot distinguish structural parameter edits.
- **Spoken Explanation:** When a model card advertises an uncensored or distilled checkpoint, benchmarks like MMLU or GSM8K only measure aggregate output accuracy. If we subtract Base weights from Fine-Tuned weights ($\Delta W = W_A - W_B$), fundamentally different modifications—rank-1 orthogonalization, low-rank adapters, or sparse pruning—produce distinct matrix structures. Our research question is: *can we inspect structural changes in LLM weights without running model inference?*
- **Transition:** Why don't people already inspect weights this way? Three concrete barriers stand in the way.
- **Likely Question:** *Why not just run inference on a few prompts?*  
  **Answer:** Inference requires GPU memory for multi-billion-parameter models and still cannot reveal parameter rank, sparsity, or layout changes.

### Slide 3 — Why Existing Inspection Is Insufficient (~55s)
- **Main Point:** Three systems and statistical barriers block naive weight diffing on CPU.
- **Spoken Explanation:** First, loading two multi-billion-parameter checkpoints into RAM exhausts typical workstation memory. Second, SafeTensors and GGUF store Rotary Position Embedding (RoPE) query and key projections in incompatible coordinate layouts, causing naive diffs to report spurious $3$–$5\times$ attention divergence. Third, aggregate Frobenius norms hide rank structure, and Gaussian thresholds fail on heavy-tailed or quantized deltas.
- **Transition:** Here is how `wdiff` addresses all three in one synchronous workflow.
- **Likely Question:** *Does RoPE mismatch affect every tensor in a transformer?*  
  **Answer:** No—only attention query and key projections (`attn_q`, `attn_k`), where RoPE rotations are applied.

### Slide 4 — The `wdiff` Approach (~65s)
- **Main Point:** `wdiff` is a synchronous, `mmap`-backed, CPU-only pairwise pipeline.
- **Spoken Explanation:** Checkpoints A and B remain memory-mapped. We align canonical tensor names across architectures, apply exact inverse RoPE permutation when comparing across formats, and process one matched tensor pair at a time inside a synchronous loop (`_run_paired_buffer`). We explicitly do not claim parallel producer–consumer speedups; synchronous execution keeps CPU memory predictable while computing spectral and structural diagnostics.
- **Transition:** What structural patterns does this pipeline actually classify?
- **Likely Question:** *Why synchronous execution instead of multi-threading?*  
  **Answer:** `wdiff` v0.3.0 executes `_run_paired_buffer` synchronously so peak allocations stay bounded to single-tensor workspaces on CPU.

### Slide 5 — What Does `wdiff` Detect? (~60s)
- **Main Point:** Six structural categories describe observed 2-D matrix geometry, not proven training origin.
- **Spoken Explanation:** Each 2-D weight delta is assigned to one of six structural categories: Unmodified, Sparse Delta, Rank-1-Dominant, No Detected Spectral Signal, Low-Rank-Dominant, or Distributed Spectral. Crucially, we separate observed matrix structure from hypothesized training origins like LoRA or abliteration, which cannot be proven from geometry alone.
- **Transition:** How well does the spectral detector behave in controlled experiments?
- **Likely Question:** *How are 1-D bias or norm vectors handled?*  
  **Answer:** They trivially have stable rank $1.0$ and are explicitly excluded from 2-D matrix rank rules (exact thresholds are in Backup Slide 11).

### Slide 6 — Does the Method Work? (~75s)
- **Main Point:** Controlled tests separate Gaussian null/BBP behavior from the permutation-based fallback on heavy tails.
- **Spoken Explanation:** First, RoPE parity drops divergence on identical float32 weights from $\Delta F = 1.365$ to exact $0.0$. Second, on Gaussian noise we observe $0/300$ detections (95% CI $[0, 0.0122]$) and BBP transition onset near $\sigma(mn)^{1/4}=0.135$—we do *not* present this as universal statistical calibration. In fact, on heavy-tailed Laplace noise, the closed-form RMT detector fails $40/40$ times. Our $K=50$ permutation-based fallback reduces Laplace false positives to $3/40$ (wide CI $[0.0157, 0.2039]$, minimum $p$-value $1/51 \approx 0.0196$) while preserving $20/20$ Rank-4 recovery.
- **Transition:** Next, we test the full classifier on real `SmolLM2-360M` weights with known injected edits.
- **Likely Question:** *Does $3/40$ prove exact 5% FWER control on heavy-tailed noise?*  
  **Answer:** No—with $n=40$ trials and $K=50$ permutations, the confidence interval is wide ($[0.0157, 0.2039]$); it demonstrates substantial robustness improvement over $40/40$, not tight asymptotic calibration.

### Slide 7 — Controlled Validation (~60s)
- **Main Point:** `30/30` classification and `recall@3 = 1.0` triage on `SmolLM2-360M` synthetic injections.
- **Spoken Explanation:** Injecting five known edit types across six real layers of `SmolLM2-360M` yields `30/30` (`100%`, CI $[0.8843, 1.0]$) structural classification accuracy and $0.0$ mean rank error. Ranking all 30 `ffn_down` layers (3 rank-1 edits + 27 noise layers) by cheap shallow $\Delta F$ achieves `recall@3 = 1.0`. These are controlled synthetic injections on one 360M model, not a general real-world accuracy guarantee.
- **Transition:** Beyond rank and sparsity, what else can weight-space inspection reveal?
- **Likely Question:** *Why use shallow $\Delta F$ for layer triage?*  
  **Answer:** Full deep mode across hundreds of tensors on CPU is slow; shallow $\Delta F$ provides a fast, zero-SVD triage signal to prioritize layers for deep analysis.

### Slide 8 — Subspace Geometry & Static Unembedding (~60s)
- **Main Point:** Principal angles capture subspace rotation; static unembedding shows lexical associations only.
- **Spoken Explanation:** Grassmannian principal angles measure rotation between top-$k$ ($k \le 16$) left singular subspaces. In an archived, unreproduced `Llama-3.2-3B` comparison, `Dolphin3.0` and `Hermes-3` share identical aggregate $\Delta F$ ($0.141$ vs. $0.140$) yet diverge by $\theta_{\max} = 74.8^\circ$ vs. $26.96^\circ$ leading weight-subspace rotation at `blk.14.attn_q`. Separately, projecting $u_1$ through $W_U$ in 4096-row chunks surfaces lexical associations—never causal suppression.
- **Transition:** Before concluding, let's state the explicit limitations and reproducibility artifacts.
- **Likely Question:** *Why can't static unembedding prove refusal suppression?*  
  **Answer:** SVD singular vectors have arbitrary $\pm u_1$ sign and lack residual-stream activation context; they show linear vocabulary alignment, not causal behavior.

### Slide 9 — Limitations & Reproducibility (~55s)
- **Main Point:** Explicit experimental boundaries and full reproduction artifacts.
- **Spoken Explanation:** Five boundaries define our scope: no FP16-vs-Q4\_K\_M quantization-only controls, archived multi-GB runs remain unreproduced on disk, synthetic validation does not establish behavioral causality, heuristic RMT has statistical limits (and $K=50$ has $1/51$ resolution), and memory was measured on one workload. All verified code, 240 tests, and fixed-seed scripts are documented in `REPRODUCE.md`.
- **Transition:** To close, here are our three core takeaways.
- **Likely Question:** *What can an external reviewer reproduce right now?*  
  **Answer:** All 240 `pytest` tests, Ruff checks, and all Phase C benchmarks (`FINAL_AUDIT/run_phase_c_experiments.py`) including the `SmolLM2-360M` injection and memory profiling.

### Slide 10 — Conclusion (~45s)
- **Main Point:** Three core takeaways and closing message.
- **Spoken Explanation:** First, weight-space inspection reveals structural differences that aggregate norms miss. Second, `wdiff` provides a synchronous, CPU-only, memory-conscious workflow across SafeTensors and GGUF. Third, structural evidence informs auditing without replacing behavioral evaluation. Inspecting what changed in a model's weights is not the same as proving how its behavior changed.

---

## Difficult Audience Questions (Technical Q&A Reference)

1. **Tracy–Widom Assumptions:**  
   *Q: Does your closed-form detector compute an exact $\beta=1$ Tracy–Widom $p$-value?*  
   *A:* No. As documented in Section 4.2 and Backup Slide 12, `rmt.py` mixes the GUE ($x^{-3/2}$) power law with the GOE ($-\frac{2}{3}x^{3/2}$) exponent, omits the aspect-ratio fluctuation factor, and assigns non-uniform linear bulk scores to dependent singular values. It is strictly a heuristic spectral detector.

2. **Permutation Calibration:**  
   *Q: What does the permutation fallback assume, and why $K=50$?*  
   *A:* Entrywise permutation destroys low-rank structure while preserving the empirical marginal distribution under entry exchangeability. With $K=50$, the finest attainable $p$-value is $1/(K+1) = 1/51 \approx 0.0196$, which trades fine $p$-value granularity for interactive CPU runtime.

3. **Quantization Confounds:**  
   *Q: Could Q4\_K\_M block quantization cause the observed `POOR` flags in the 12-model sweep?*  
   *A:* Yes—all 12 checkpoints are Q4\_K\_M and trigger `POOR` ($>3$ outlier layers), showing the count-based threshold is miscalibrated for quantized weights. Separating quantization noise from fine-tuning requires FP16 vs. Q4\_K\_M control pairs (future work).

4. **RoPE Parity:**  
   *Q: Is RoPE parity verified across multiple head configurations?*  
   *A:* Yes—controlled float32 round-trip tests pass across multiple head configurations (`16/16` unit tests at `rtol=1e-6`), and `model_a.safetensors` ($n_h=8, d_h=32$) drops from $\Delta F = 1.365$ to exact $0.0$.

5. **Memory Complexity:**  
   *Q: Why is `RssAnon` `441.56 MB` for a `9.38 MB` tensor?*  
   *A:* `tracemalloc` (`188.28 MB`) and `RssAnon` (`441.56 MB`) include `float64` delta/SVD temporary buffers and Python/NumPy runtime overhead on that specific `960x2560` workload. We report it as a workload measurement, not a universal asymptotic bound.

6. **Synthetic Injection Validity:**  
   *Q: Doesn't `30/30` on synthetic edits overstate real-world accuracy?*  
   *A:* It would if claimed as real-world accuracy, which we explicitly avoid. It validates that the 6-class rules and rank recovery behave as specified on real `SmolLM2-360M` weight distributions under controlled edits.

7. **Behavioral Causality:**  
   *Q: Can `wdiff` tell me if a model's refusal behavior was actually removed?*  
   *A:* No. Weight geometry and static unembedding associations can flag rank-1 structural changes, but verifying behavioral refusal removal requires forward-pass evaluation.

8. **Reproducibility of Archived Checkpoints:**  
   *Q: Why aren't the 5 multi-billion-parameter pairs reproduced?*  
   *A:* The multi-GB GGUF binaries and raw per-layer JSON logs were not archived on disk. Rather than fabricating or silently re-running substitutes, we label them `ARCHIVED / UNREPRODUCED` and ground our primary validation in reproducible local experiments.
