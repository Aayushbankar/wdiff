# Conference Presentation Speaker Notes — WeightDiff (`wdiff`)
**Target Duration:** 12–13 minutes (11 visual-anchor slides) + Q&A Defense  
**Version:** `weight-diff 0.4.0` (`main`, MIT License)  
**Design Rule:** Slides act strictly as sparse visual anchors (1 headline + 1 chart/infographic + scannable metric cards). Deliver the narrative directly to the audience—never read from the screen.

---

## Psychological Arc & Stage Cues

- **Core Anchor (`git diff` for LLMs):** Open with it (Slide 1), rebuild it step by step (Slides 3–7), land it permanently (Slide 11).
- **Curiosity Loop / Contradiction (Slides 4–5):** Present textbook RMT & entry permutation, break both at `40/40` false positives, pause 1.5s, then resolve with `sign_flip`.
- **Costly Signaling (Slide 10):** Calmly present five boundaries—including throwing out the truncated `256`-token behavioral probe—to maximize reviewer trust in every positive claim.

---

## Slide-by-Slide Verbatim Script

### Slide 1 — Title Canvas: `git diff` for Large Language Models (0:00 – 0:45)
- **Stage Cue:** Walk center stage. Wait 2 full seconds of silence. Eye contact left, center, right.
- **Spoken:**
  > Every engineer in this room relies on **`git diff`**: when source code changes, you inspect exact lines added, deleted, or refactored.
  >
  > Yet when an open-weight model ships labeled "uncensored," "abliterated," or "reasoning-distilled," we have **no `git diff` for neural weights**. Teams either run expensive benchmarks on a graphics card—which only report aggregate task scores—or subtract two weight files into a single total distance number across billions of parameters.
  >
  > Today I present **WeightDiff**: an open-source, CPU-oriented workflow that brings **`git diff` for Large Language Models** to a standard laptop—and uncovers two statistical and geometric traps that break naive weight comparison.
- **Transition:** Let's see why a single total distance fails and where prior tools stop.

### Slide 2 — Aggregate Norms Hide Geometry & Prior Work (0:45 – 1:55)
- **Stage Cue:** Gesture once across the three heatmaps (`ΔF = 0.08`).
- **Spoken:**
  > Look at these three weight-change matrices. All three have the exact same **Frobenius norm**—meaning if you square every weight difference, sum them up, and take the square root, the total distance is identical: `0.08`. Yet geometrically, they are completely different worlds: a rank-1 spike, a compact subspace, and diffuse noise.
  >
  > Existing tools solve pieces of this puzzle: **MergeKit** merges models, **`deltaw`** versions tensors, **WeightWatcher** scans single checkpoints, and recent **ICLR 2026** works (**WeightWatch** and **Diff Interpretation Tuning**) rely on runtime activation hooks or trained LoRA diff adapters. None combine cross-format coordinate alignment, statistical signal testing, subspace geometry, and cross-domain descriptors in one static CPU diff.
- **Transition:** Before we even run linear algebra, cross-format files hit two immediate engineering barriers.

### Slide 3 — Align Coordinates Before You Subtract (1:55 – 2:55)
- **Stage Cue:** Point to the tall `1.366` bar on `fig5_rope_resource`, then to `0.000`.
- **Spoken:**
  > First, loading two multi-billion-parameter checkpoints into RAM overflows an 8-gigabyte laptop. WeightDiff keeps both files memory-mapped on disk (`mmap`) and streams **one matched layer pair at a time**.
  >
  > Second, **Rotary Position Embeddings**—the rotation coordinates attention layers use to encode word order—are stored interleaved in `GGUF` files and split-in-half in Hugging Face `safetensors`. Subtract identical float32 weights unaligned and you get a **`1.366` relative Frobenius error** on attention queries (`1.370` on keys, cosine `0.067`) when zero weights changed. Applying exact inverse RoPE coordinate alignment collapses phantom error to **`0.000`**.
- **Transition:** With coordinates aligned, we hit the statistical contradiction that reshaped our method.

### Slide 4 — Textbook Noise Detectors Lied `40/40` Times (2:55 – 4:25)
- **Stage Cue:** Pause 1.5s. Point to both red `40/40` failure bars on `fig_rmt_heteroscedastic`.
- **Spoken:**
  > To separate real learned edits from noise, we run **Singular Value Decomposition**—breaking a weight-change matrix into independent directions ranked from strongest to weakest. Textbook **Random Matrix Theory** (the Marchenko–Pastur law) predicts how large singular values can get under uniform bell-curve noise.
  >
  > Real weight deltas break that twice: they are **heavy-tailed** (outliers occur far more often than in a bell curve) and **heteroscedastic** (different rows and columns have different scales). On heavy-tailed Laplace noise, textbook RMT fired false positives **`40/40`** times. Entry-wise permutation fixed uniform noise, then exploded back to **`40/40`** under uneven row/column scales—hallucinating **`66–67` signal ranks** on real `LFM3` attention layers!
- **Transition:** Why did shuffling fail, and how do we fix it?

### Slide 5 — Flip Signs, Not Positions (4:25 – 5:45)
- **Stage Cue:** Step once forward. Point to the formula box, then to `40/40 -> 0–1/40`.
- **Spoken:**
  > Moving an entry changes which row and column variance it belongs to. So our primary detector is a **single-step max-singular-value sign-flip test**: leave every weight in its exact row and column, flip its plus/minus sign randomly fifty times (`K = 50`), and test observed singular values against each draw's maximum singular value (`p_min = 1/51 ≈ 0.0196`).
  >
  > Because sign flips preserve every row scale, column scale, and heavy-tailed magnitude under zero-mean symmetry, false positives across all five heteroscedastic regimes drop from **`40/40` to `0–1/40`** while retaining **`20/20`** exact Rank-4 recovery in Laplace noise.
- **Transition:** How do we make 50 randomization draws fast on a CPU?

### Slide 6 — CPU Speed & Controlled Validation (5:45 – 7:05)
- **Stage Cue:** Point left to `SmolLM2` recovery bars, then right to `19.13s` Lanczos runtime.
- **Spoken:**
  > Computing fifty full matrix factorizations per layer on CPU takes five minutes (`302` seconds) for one `1536 × 8960` layer. Because our test only needs the **leading** singular value per null draw, **24-step Golub–Kahan–Lanczos iteration** cuts that layer to **`19.13` seconds** inside **`168` megabytes** of Python memory (`474 MB` resident memory).
  >
  > We also compute **full-Frobenius leading energy ($E_1$)** over the entire matrix norm (never truncated top-16), and separate **stable rank ($r_s$)** from **variance-weighted Shannon effective rank ($r_{\mathrm{eff}}$)**. On controlled `SmolLM2-360M` injections, structural heuristics recover **`29/30`** (`5`-class) and **`35/36`** (`6`-class), with **`1.0` Recall@3**.
- **Transition:** Beyond rank and sparsity, WeightDiff integrates six cross-domain and geometric operators.

### Slide 7 — Novelty Spotlight: Cross-Domain & Geometric Toolkit (7:05 – 8:30)
- **Stage Cue:** Sweep across the 6-card grid on left, then point to `Dolphin3.0` (`74.8°`) vs `Hermes-3` (`27.0°`) on right.
- **Spoken:**
  > WeightDiff unites **differential geometry** with **structural bioinformatics** descriptors built to compare 3-D protein distance matrices:
  > - **Grassmannian principal angles & Uhlmann fidelity:** `Dolphin3.0` and `Hermes-3` share virtually identical bulk distance (`0.141` vs `0.140`), yet Grassmannian angles expose `74.8°` vs `27.0°` attention rotation!
  > - **MELO relative change** (`median 0.016–0.097` avoids `1,356+` arithmetic blowups on quantized near-zeros).
  > - **ResiRuler per-neuron displacement** (`||ΔW_i,:||_2`) localizes which neurons shifted.
  > - **PDBFlex alignment**, **MAD dispersion gating**, **row/column $L_1$ discrepancy** (renamed from mislabeled graphon cut norm), and **chunked static unembedding (`W_U u_1`)** (`<70 MB`).
- **Transition:** Now let's see what this pipeline reveals on real 4-bit quantized checkpoints.

### Slide 8 — Real Models I: Same-Base Ablation (8:30 – 9:45)
- **Stage Cue:** Point to `LFM3` and `Qwen` cards beside `fig4_ladder_taxonomy`.
- **Spoken:**
  > On real **4-bit quantized (`Q4_K_M`)** same-base refusal-ablated pairs (`LFM3-1.7B` with `287` layers; `Qwen2.5-1.5B` with `338` layers), `sign_flip` isolates the footprint cleanly: **`8/10`** sampled `LFM3` layers and **`5/5`** `Qwen` **feed-forward output layers (`ffn_down`)** classify as **`Rank-1-Dominant`**, carrying up to **`50.4%`** (`LFM3`) and **`55.5%`** (`Qwen`) of total layer energy in a single direction, while attention layers drop to **`0` signal rank** (clearing `33–111` false ranks from entry shuffling).
- **Transition:** Compare that against an unmatched-lineage distillation checkpoint.

### Slide 9 — Real Models II: Cross-Checkpoint Contrast (9:45 – 10:55)
- **Stage Cue:** Point to `fig7_triplet_crossdomain`.
- **Spoken:**
  > Comparing `Qwen2.5-1.5B-Instruct` (`338` tensors) against `DeepSeek-R1-Distill-Qwen-1.5B` (`339` tensors) surfaced an extra `output.weight` tensor—confirming `R1-Distill` stems from `Qwen2.5-Math-1.5B`, so this is strictly a **cross-checkpoint comparison**, not same-base.
  >
  > Here `8/10` sampled layers are **distributed spectral** (`mean ΔF = 1.104`, neuron displacement `3.78–4.03`), and across `196` shared block layers, flattened **Frobenius cosine alignment** averages **`0.018`** (`max 0.066`, `low_alignment`)—uncorrelated flattened directions without overclaiming orthogonal subspaces or causal independence.
- **Transition:** Let's state the five boundaries our audit surfaced openly.

### Slide 10 — Five Boundaries Audited Openly (10:55 – 12:10)
- **Stage Cue:** Direct eye contact; measured pace.
- **Spoken:**
  > Five explicit boundaries govern our findings:
  > 1. Real checkpoints here use **4-bit `Q4_K_M`** without `FP16` controls.
  > 2. Our single-model readiness heuristic flagged **`12/12` `Q4_K_M` checkpoints as `POOR`** (`65%–83%`), exposing 4-bit saturation.
  > 3. An exploratory `8+4` behavioral probe hit a `256`-token cap that truncated `R1-Distill`'s **multi-step reasoning** in `3/4` neutral controls (`n=2`, `r=0.0`), so we excluded behavioral safety claims completely.
  > 4. Taxonomy cutoffs (`35%` sparsity, `r_s <= 40`) remain uncalibrated engineering heuristics.
  > 5. Full `339`-layer deep sweeps exceed `900s` on CPU, keeping deep scans targeted.
- **Transition:** Let's wrap up with the core takeaway.

### Slide 11 — Conclusion: `git diff` for LLMs (12:10 – 12:55)
- **Stage Cue:** Slow down on the three pillars.
- **Spoken:**
  > Three takeaways: **align coordinates before you subtract** (`1.366 → 0.000`); **flip signs, not positions**, to preserve uneven scales (`40/40 → 0–1/40`); and **report what weights show—including Grassmannian geometry and cross-domain descriptors—while stating honestly where static weights stop**.
  >
  > All `290` tests pass on `main`, and next up are matched full-precision pairs and threshold sensitivity studies. Thank you—I welcome your questions.

---

## Jury Q&A Defense Reference

1. **Why not call it Westfall–Young step-down?** Because `rmt_signal_rank_permutation` compares every observed singular value $s_i$ against one empirical distribution of $s_{1,k}^{\mathrm{null}}$ (`p_min = 1/(K+1) = 1/51`), which is a **single-step max-singular-value randomization test**, not residual-peeling step-down.
2. **Why `row_col_l1_discrepancy` instead of graphon cut norm?** The implementation evaluates $\max(\|A-B\|_\infty, \|A-B\|_1)$ rather than maximizing $|\sum_{i\in S, j\in T} A_{ij}|$ over arbitrary subsets $(S, T)$, so we renamed it to match the exact mathematical statistic.
3. **Why did `12/12` models flag `POOR`?** Dettmers-style outlier thresholds (`outlier_score > 15.0`, `>3` layers) saturate under Q4\_K\_M block discretization (`65.1%–83.2%`), proving that fixed-count readiness rules require FP16 calibration baselines.
4. **Why exclude the behavioral probe?** A `256`-token generation limit truncated `R1-Distill` reasoning mid-thought on `3/4` neutral prompts (`n=2` pairs, `r=0.0`, `null` perplexities), making any correlation scientifically invalid.
