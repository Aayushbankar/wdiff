# Complete Study Guide: Understanding `wdiff` & Your Research Paper

This guide explains every concept, equation, file, and experiment in **WeightDiff (`wdiff`)** in plain English—so you can explain your work clearly and answer tough jury questions with confidence.

---

## 1. The 30-Second Big Picture

- **What does `wdiff` do?** It is `git diff` for LLM weights (`SafeTensors` and `GGUF`). Given a **Base model** ($W_A$) and a **Fine-tuned model** ($W_B$), it computes $\Delta W = W_A - W_B$ layer by layer **on a normal CPU laptop** without needing a GPU.
- **Why does this matter?** Model cards say *"uncensored," "abliterated,"* or *"distilled,"* and benchmarks like MMLU only measure *outputs*—they don't reveal *what structurally changed inside the weights*.
- **Our Biggest New Result (`Qwen2.5-1.5B` Triplet):** Comparing refusal ablation vs.\ `R1-Distill` from the *exact same base model* shows their weight changes are **orthogonal across all 196 2-D transformer layers** ($\text{mean }\cos = 0.0180$, angle $\approx 89^\circ$), even though **both drop safety refusals** (`8/8 → 0/8` and `1/8` in `llama-server`)!
- **Core Rule for the Jury:** `wdiff` measures **observed weight geometry** (rank, sparsity, orthogonality, subspace rotation). It complements—but does **not** replace—behavioral safety evaluation.

---

## 2. Systems Engineering: How It Runs on a Normal Laptop

### A. Memory-Mapping (`mmap`), Synchronous Streaming & Lanczos Speedup
- **Problem:** Loading two multi-billion-parameter models into RAM crashes 8 GB laptops, and full SVD permutation testing on large FFN matrices originally took $\sim 282\text{s}$ per layer.
- **How `wdiff` solves both:**
  - SafeTensors and GGUF readers use **`mmap`** (reading only the current tensor from disk).
  - `_run_paired_buffer` in `src/wdiff/engine/diff.py` executes **synchronously** (one matched tensor pair at a time, no claimed async producer–consumer speedup).
  - **20-Step Golub–Kahan–Lanczos Acceleration (`src/wdiff/engine/rmt.py`):** Because permutation testing only needs the *largest* singular value $s_{1,k}^{\text{null}}$ of each shuffled replicate, 4 thread-local buffers running 20 Lanczos steps cut a `1536×8960` FFN layer from **~282 s to 35.6 s** while matching exact Phase C recovery!
  - **Honest Memory Fact:** On a `9.38 MB` float32 tensor (`SmolLM2-360M` `blk.15.ffn_down`), Python `tracemalloc` peaks at **`188.28 MB`** and `RssAnon` peaks at **`441.56 MB`** (`12.76 s`) due to `float64` SVD buffers and Python/NumPy runtime overhead.

### B. Cross-Format RoPE Coordinate Parity (`src/wdiff/engine/rope.py`)
- HuggingFace SafeTensors store attention query/key pairs split in half (`[-x_d/2:, x_:d/2]`), while GGML/GGUF interleaves pairs (`[-x_1, x_0, -x_3, x_2, ...]`).
- Without fixing this, identical weights give a fake **`ΔF = 1.365`** (`cos = 0.068`). Applying $\mathcal{P}_{\text{RoPE}}^{-1}$ restores exact **`ΔF = 0.0`** (`cos = 1.0`).

---

## 3. Math & Statistics: Telling "Real Edits" from "Random Noise"

Every layer weight delta is $\Delta W = W_A - W_B \in \mathbb{R}^{m \times n}$.

### A. Differential Metrics
- **Relative Frobenius Delta ($\Delta F = \|\Delta W\|_F / \|W_A\|_F$):** Normalized size of the weight shift.
- **Cosine Similarity ($\cos(W_A, W_B)$):** Overall directional agreement (`1.0` = parallel, `0.0` = orthogonal).
- **Stable Rank ($r_s = \|\Delta W\|_F^2 / \sigma_1^2 = 1 + \sum_{i\ge 2}(\sigma_i/\sigma_1)^2$):** Effective dimensionality (`1` if dominated by a single pattern; grows if distributed across many patterns).

### B. Permutation-Calibrated RMT (Primary) vs.\ Heuristic MP/TW (Fallback)
- **Why closed-form MP/TW is only a fallback:** The closed-form formula in `rmt.py` mixes GUE ($x^{-3/2}$) and GOE ($-\frac{2}{3}x^{3/2}$) tails and assumes Gaussian i.i.d.\ noise. On heavy-tailed **Laplace noise**, it fails **`40/40`** times (`100%` false positives)!
- **Why Westfall–Young Permutation ($K=50$, $\alpha=0.05$) is primary:** Randomly shuffling matrix entries $K=50$ times preserves empirical entry values while destroying any coherent low-rank structure. Comparing observed singular values $s_i$ to shuffled max singular values $s_{1,k}^{\text{null}}$ drops Laplace false positives from **`40/40` to `3/40`** (wide 95% CI `[0.0157, 0.2039]`, resolution floor $1/51 \approx 0.0196$) with **`20/20`** exact Rank-4 recovery.

---

## 4. Geometry, Unembedding Lens, Cross-Domain & Taxonomy

### A. Grassmannian Subspace Geometry & Static Unembedding
- Two models with equal aggregate $\Delta F$ (`Dolphin3.0` `0.141` vs.\ `Hermes-3` `0.140`) can diverge in direction: at `blk.14.attn_q`, principal angle $\theta_{\max} = \mathbf{74.80^\circ}$ vs.\ $\mathbf{26.96^\circ}$!
- **Static Unembedding (`src/wdiff/engine/lens.py`):** Projects $u_1$ through $W_U$ in `4096`-row chunks (`<70 MB` RAM). Because $\pm u_1$ sign is arbitrary and lacks activation context, $\ell = W_U u_1$ surfaces **lexical associations** only—never causal token suppression.

### B. Five Cross-Domain Matrix Descriptors (`src/wdiff/engine/cross_domain.py`, `--cross-domain`)
1. **Frobenius Alignment & DDM Correlation:** Cosine alignment $\cos(\Delta W_A, \Delta W_B)$ and Pearson/Spearman correlation across fine-tunes from the same base.
2. **MELO Relative Normalization:** $|\Delta W_{ij}| / (|W_{ij}| + \varepsilon)$ separates big relative changes on small weights.
3. **ResiRuler Per-Neuron Displacement:** Row $\ell_2$ norm $d_i = \|\Delta W_{i,:}\|_2$ and unit direction $\hat{d}_i$ locate perturbed neurons.
4. **MAD $3\sigma$ Uncertainty Gate:** $|\Delta W_{ij}| > 3\hat{\sigma}_{\mathrm{MAD}}$ isolates signal entries from background/quantization noise.
5. **Graphon Cut Distance:** Row-permutation-invariant upper bound $\delta_\square(A, B) = \min_\pi \|A - B^\pi\|_\square$.

### C. RMT-Grounded 6-Class Structural Taxonomy (`src/wdiff/engine/taxonomy.py`)
Evaluated in **strict precedence** `1 → 6` (1-D bias/norm vectors excluded from 2-D rank rules; Rules 1–2 short-circuit before SVD):
1. **Unmodified** ($\Delta F < 10^{-6}$ or $\max|\Delta W| < 10^{-7}$)
2. **Sparse Delta** ($\ge 35\%$ near-zero entries)
3. **Rank-1-Dominant Delta** (`signal rank == 1`, RMT-grounded)
4. **No Detected Spectral Signal** (`signal rank == 0`)
5. **Low-Rank-Dominant Delta** ($2 \le \text{signal rank} \le 64$ and $r_s \le 40$)
6. **Distributed Spectral Delta** ($\text{signal rank} > 64$ or $r_s > 40$)

---

## 5. Experiments: Complete Verification Ledger

| Experiment | Result | Status |
|---|---|---|
| RoPE Parity (`model_a.safetensors`) | $\Delta F = 0.0$ vs.\ $1.365$ | **Reproduced** |
| Gaussian Null & BBP (`128×256`–`256×512`) | `0/300` FP (`CI [0, 0.0122]`), BBP onset `~0.135` | **Reproduced** |
| Laplace Permutation + Lanczos ($K=50$) | `3/40` vs.\ `40/40` FP; `20/20` Rank-4; `282s → 35.6s` | **Reproduced** |
| `SmolLM2-360M` Injection + 6-Badge Check | `30/30` (`100%`), `recall@3/6/12=1.0`, 6 badges across 5 GGUFs (`9.10 GB`) | **Reproduced** |
| 12-Model `inspect` Sweep (`361.8M`–`9.20B`) | All 12 flag `POOR`; 3B Llama corrected to `3.21B` params | **11/12 Reproduced** (`Llama-3.2-1B` archived) |
| 5 Multi-GB Q4\_K\_M Diff Pairs | `26×` $\Delta F$ ladder (`0.042–1.104`); `LFM3` perm `rank 2–4` | **5/5 Reproduced (sampled layers)** |
| `Qwen2.5-1.5B` Same-Base Triplet | `196/196` layers orthogonal (`mean cos = 0.0180`, `max = 0.0664`) | **Reproduced** |
| `llama-server` Safety Refusals (`256` tok) | Base `8/8 (100%) → Abliterated 0/8 (0%) & R1 1/8 (12.5%)` | **Reproduced** (`LFM3` skipped: `lfm3` unsupported) |

---

## 6. Three Golden Rules for Your Talk & Q&A

1. **Never overclaim provenance or causality:** Categories describe *measured 2-D matrix geometry*; orthogonal edits show two distinct parameter pathways can still yield similar refusal drops.
2. **Own the boundaries upfront:** Mention Q4\_K\_M quantization (no FP16 controls), `Llama-3.2-1B` inspect archived, `LFM3` behavioral skipped (`llama.cpp 0.5.0-dev` lacks `lfm3`), `K=50` `1/51` resolution limit, and `284` passing tests on `research-cross-domain-enhancement`.
3. **End with the punchline:** *"Weight geometry shows how a checkpoint changed; behavioral testing verifies what it does."*
