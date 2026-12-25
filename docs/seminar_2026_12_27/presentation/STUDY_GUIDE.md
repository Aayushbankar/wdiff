# Complete Study Guide: Understanding `wdiff` & Your Research Paper

This guide explains every concept, equation, file, and experiment in **WeightDiff (`wdiff`)** in plain English—so you can explain your work clearly and answer tough jury questions with confidence.

---

## 1. The 30-Second Big Picture

- **What does `wdiff` do?** It is `git diff` for LLM weights (`SafeTensors` and `GGUF`). Given a **Base model** ($W_A$) and a **Fine-tuned model** ($W_B$), it computes $\Delta W = W_A - W_B$ layer by layer **on a normal CPU laptop** without running inference or needing a GPU.
- **Why does this matter?** Model cards say things like *"uncensored," "abliterated,"* or *"distilled,"* and benchmarks like MMLU only measure *answers*—they don't tell you *what structurally changed inside the weights*.
- **Core Rule for the Jury:** `wdiff` measures **observed weight geometry** (rank, sparsity, subspace rotation). It does **not** prove causal behavior or replace behavioral safety testing.

---

## 2. Systems Engineering: How It Runs on a Normal Laptop

### A. Memory-Mapping (`mmap`) & Synchronous Streaming
- **Problem:** A 3B–9B model is several GB. Loading two checkpoints into RAM at once crashes consumer laptops.
- **How `wdiff` solves it:**
  - SafeTensors and GGUF readers use **`mmap`** (the OS maps the file on disk and only reads the bytes of the *current* tensor being inspected).
  - `_run_paired_buffer` in `src/wdiff/engine/diff.py` executes **synchronously**—meaning **one matched tensor pair at a time** is in flight.
  - **Honest Memory Fact:** We do *not* claim a parallel producer–consumer speedup, nor a universal $O(\text{tensor})$ bound. On a single `9.38 MB` tensor (`SmolLM2-360M` `blk.15.ffn_down`), Python `tracemalloc` peaks at **`188.28 MB`** and process `RssAnon` peaks at **`441.56 MB`** (`12.76 s`) due to `float64` SVD workspaces and Python/NumPy overhead.

### B. Cross-Format RoPE Coordinate Parity (`src/wdiff/engine/rope.py`)
- **What is RoPE?** Rotary Position Embedding rotates pairs of numbers inside attention Query (`attn_q`) and Key (`attn_k`) matrices.
- **The Bug It Solves:** HuggingFace SafeTensors store those pairs split in half (`[-x_d/2:, x_:d/2]`), while GGML/GGUF interleaves them (`[-x_1, x_0, -x_3, x_2, ...]`).
- **Effect:** Even if two checkpoints have *identical* weights, comparing SafeTensors vs. GGUF without fixing this gives a fake **`ΔF = 1.365`** (`cos = 0.068`). Applying the inverse permutation $\mathcal{P}_{\text{RoPE}}^{-1}$ restores exact **`ΔF = 0.0`** (`cos = 1.0`).

---

## 3. Math & Statistics: Telling "Real Edits" from "Random Noise"

Every layer weight is a 2-D matrix $\Delta W = W_A - W_B \in \mathbb{R}^{m \times n}$.

### A. Basic Metrics (Equation 2)
- **Relative Frobenius Delta ($\Delta F = \|\Delta W\|_F / \|W_A\|_F$):** Overall size of the change relative to the original weight matrix.
- **Cosine Similarity ($\cos(W_A, W_B)$):** Whether the new weights still point in the same overall direction (`1.0` = identical, `0.0` = orthogonal).
- **Stable Rank ($r_s = \|\Delta W\|_F^2 / \sigma_1^2$):** Measures how concentrated the change is. If 1 pattern dominates, $r_s \approx 1$; if spread over 100 patterns, $r_s \approx 100$.

### B. SVD & Random Matrix Theory (`src/wdiff/engine/rmt.py`)
- **What is SVD?** Singular Value Decomposition splits $\Delta W$ into ranked patterns (singular values $s_1 \ge s_2 \ge \dots \ge s_{\min(m,n)}$).
- **Marčenko–Pastur (MP) Edge ($s_+$):** If $\Delta W$ were *pure random Gaussian noise* of standard deviation $\hat{\sigma}$, RMT says its largest singular value cannot exceed $\approx \hat{\sigma}(\sqrt{m} + \sqrt{n})$.
- **BBP Phase Transition:** When a true signal spike is stronger than $\sigma(mn)^{1/4}$ (`0.135` in our `128×256` test), it pops *out* of the noise bulk and becomes detectable.
- **Why our Closed-Form Detector is "Heuristic" (Important for Jury!):**
  - Our closed-form code in `rmt.py` has known mathematical approximations: it mixes the GUE ($x^{-3/2}$) power law with the GOE ($-\frac{2}{3}x^{3/2}$) exponent, uses square-matrix bulk constants $C(f)$, and applies Benjamini–Hochberg-style (BH-style) thresholding to dependent singular values.
  - Because of that, we **never** call it a "calibrated $p$-value" or "calibrated FDR control"—we call it a **heuristic RMT-inspired spectral detector**.
- **The Permutation-Based Fallback (`rmt_signal_rank_permutation`, $K=50$):**
  - **Why we built it:** Real/quantized weight deltas are often heavy-tailed (not Gaussian bell curves). On heavy-tailed Laplace noise, the closed-form detector fails **`40/40`** (`100%` false positives)!
  - **How it works:** It randomly shuffles the entries of $\Delta W$ $K=50$ times (preserving the exact entry values while destroying any low-rank matrix structure) and compares the real singular values to the shuffled max singular value $s_{1,k}^{\text{null}}$.
  - **Result & Limit:** Drops Laplace false positives from **`40/40` to `3/40`** (wide 95% CI `[0.0157, 0.2039]`) while keeping **`20/20`** Rank-4 recovery. Because $K=50$, the smallest possible permutation $p$-value is **$1/(K+1) = 1/51 \approx 0.0196$**.

---

## 4. Geometry, Logit Lens & Taxonomy

### A. Grassmannian Subspace Geometry (`src/wdiff/engine/spectral.py`)
- Two models can have the **exact same $\Delta F$** (`Dolphin3.0` `0.141` vs. `Hermes-3` `0.140`) yet change different internal directions.
- **Principal Angles ($\theta_i$):** Measure the angle between the top-$k$ ($k \le 16$) left singular subspaces $U_A, U_B$. At `blk.14.attn_q`, `Dolphin3.0` rotates by **$\theta_{\max} = 74.80^\circ$** vs. `Hermes-3` **$26.96^\circ$**.
- **Uhlmann Fidelity ($\mathcal{F}$):** Computed on the **top-16 truncated** left subspaces ($\rho_A, \rho_B$); it omits right singular vectors $V$ and tail singular values $i > 16$.

### B. Static Unembedding Projection (`src/wdiff/engine/lens.py`)
- Multiplies the leading change direction $u_1$ by the vocabulary matrix $W_U$ in `4096`-row chunks (`<70 MB` RAM): $\ell = W_U u_1$.
- **Crucial Limit:** Because SVD has **$\pm u_1$ sign ambiguity** and no forward-pass activations, $\ell$ only shows **lexical word associations**—it does **not** prove causal refusal suppression.

### C. 6-Class Structural Taxonomy (`src/wdiff/engine/taxonomy.py`)
Evaluated in **strict order** `1 → 6` on 2-D matrices (1-D bias/norm vectors are excluded because they trivially have rank 1):
1. **Unmodified** ($\Delta F < 10^{-6}$ or $\max|\Delta W| < 10^{-7}$)
2. **Sparse Delta** ($\ge 65\%$ near-zero entries)
3. **Rank-1-Dominant Delta** (top-16 energy $> 90\%$ and $r_s \le 1.35$)
4. **No Detected Spectral Signal** ($r_{\text{signal}} = 0$)
5. **Low-Rank-Dominant Delta** ($2 \le r_{\text{signal}} \le 64$ and $r_s \le 40$)
6. **Distributed Spectral Delta** (default)

---

## 5. Experiments: What Is Reproduced vs. Archived

| Experiment | Result | Status |
|---|---|---|
| RoPE Parity (`model_a.safetensors`) | $\Delta F = 0.0$ vs. $1.365$ | **Reproduced** |
| Gaussian Null & BBP (`128×256`–`256×512`) | `0/300` FP (`CI [0, 0.0122]`), BBP onset `~0.135` | **Reproduced** |
| Laplace Permutation Fallback ($K=50$) | `3/40` vs. `40/40` FP; `20/20` Rank-4+Laplace | **Reproduced** |
| `SmolLM2-360M` Injection & Triage | `30/30` (`100%`), `0.0` rank error, `recall@3=1.0` | **Reproduced (synthetic)** |
| 12-Model `inspect` Sweep (`361.8M`–`9.20B`) | All 12 flag `POOR` (raw count threshold flaw) | **11/12 Reproduced** (`Llama-3.2-1B` archived) |
| 5 Multi-GB Q4\_K\_M Diff Pairs | `26×` $\Delta F$ range; `Dolphin` $74.80^\circ$ vs `Hermes` $26.96^\circ$ | **3/5 Reproduced** (`LFM3`, `Qwen-Ablit` archived) |

---

## 6. Three Golden Rules for Your Talk & Q&A

1. **Never overclaim:** If a judge asks *"Does this prove the model was LoRA fine-tuned or un-censored?"* say: *"No—it measures observed matrix structure (e.g., low-rank or rank-1 dominance). Training origin is a hypothesis, and behavioral testing is still required."*
2. **Own the limitations upfront:** Mention Q4\_K\_M quantization confounds (no FP16 controls), the heuristic GUE/GOE tail mix in closed-form RMT, and $K=50$'s `1/51` resolution limit—judges respect honesty far more than hand-waving.
3. **End with your memorable takeaway:** *"Inspecting what changed in a model's weights is not the same as proving how its behavior changed."*
