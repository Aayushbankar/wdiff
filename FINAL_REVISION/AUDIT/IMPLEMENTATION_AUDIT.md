# WeightDiff (`wdiff`) — Phase 2 & 7 Implementation Audit

**Branch:** `v.04.02` (branched from `main` @ `35e875e` / `v0.4.0`)  
**Scope:** Mathematical, statistical, and software audit of `src/wdiff/` with verified code corrections and regression tests (`290 passed, 0 failed, 0 skipped`).

---

## 1. Spectral Energy ($E_1$), Stable Rank, and Effective Rank (`spectral.py`, `lens.py`)

### Defect Identified
In `src/wdiff/engine/spectral.py`, `compute_spectral_bundle()` ran `fast_randomized_svd(..., k=16)` and set:
- `primary_direction_energy = s[0]**2 / sum(s[:k]**2)` (truncated top-16 energy ratio $E_1^{(16)}$), while the manuscript documented $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ (full Frobenius energy). On broad matrices (`R1-Distill` `blk.0.ffn_down`, $r_s = 324.85$), $E_1^{(16)} = 11.86\%$ inflated true $E_1 = 0.31\%$ by $38\times$.
- `effective_rank = exp(-sum p_i log p_i)` was normalized over only `k = 16` singular values, capping `effective_rank` at $16.0$ even on high-rank updates. (Meanwhile `taxonomy.py` fallback computed `sum(s > 1e-4 * s[0])`.)
- `signal_energy_ratio` divided by truncated top-16 energy and clamped to `1.0` whenever `rmt_signal_rank >= len(s)` (`>= 16`).
- `src/wdiff/engine/lens.py` `decode_layer_concept()` likewise normalized `energy_ratio` by `sum(s[:4]**2)` (top-4 only).

### Correction & Verification
- Reorganized `compute_spectral_bundle()` to reuse the full singular value spectrum `full_s` returned once by `rmt_signal_rank_permutation(matrix)` (eliminating duplicate randomized SVD work).
- `primary_direction_energy` now computes exact $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ using full `frobenius_norm**2` (or full $\sum \sigma_i^2$).
- `stable_rank = ||Delta W||_F^2 / sigma_1^2` uses the full Frobenius energy.
- `effective_rank` now computes variance-weighted Shannon spectral entropy $\exp(-\sum_{i=1}^{\min(m,n)} p_i \log p_i)$ with $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ over the **full** singular spectrum (both in `spectral.py` and in `taxonomy.py` fallback), explicitly distinguished from $r_{\mathrm{stable}}$ and from Roy & Vetterli (2007) ($\sigma_i / \sum \sigma_j$).
- `signal_energy_ratio` computes exact $\sum_{i=1}^{r_{\mathrm{sig}}} \sigma_i^2 / \|\Delta W\|_F^2$, and `SpectralBundle.retained_k_energy_ratio` preserves visibility into top-$k$ truncation coverage.
- `decode_layer_concept()` (`lens.py`) now normalizes `energy_ratio` by chunked full $\|\Delta W\|_F^2$.
- **Regression tests:** `TestFullFrobeniusEnergyAndFullEffectiveRank` in `tests/engine/test_spectral.py` (verifies exact $E_1 = 1/32$, $r_{\mathrm{eff}} = 32 > 16$, `retained_k_energy_ratio = 0.5`, and non-saturated `signal_energy_ratio` at `signal_rank = 24`).

---

## 2. Randomization RMT Null, Heteroscedastic Noise, and Terminology (`rmt.py`)

### Defects Identified
1. **Procedure Terminology Error:** `rmt_signal_rank_permutation()` compared every observed singular value $s_i^{\mathrm{obs}}$ to the global maximum null singular value distribution $s_{1,k}^{\mathrm{null}}$ ($p_i = (1 + \#\{k : s_{1,k}^{\mathrm{null}} \ge s_i\}) / (1 + K)$), which is a **single-step max-singular-value randomization test**, **not** a Westfall–Young step-down residual-peeling procedure.
2. **Heteroscedastic Noise Failure (Independently Reproduced 40/40 False Detections):** Global entry-wise permutation (`null_method="entry_permutation"`) assumes exchangeability across all $mn$ entries. Under row/column variance scaling ($X_{ij} = r_i c_j Z_{ij}$), shuffling destroys heterogeneous channel/quantization-block variance and homogenizes $\hat{\sigma}^2$, causing **6/6** (and **40/40**) false low-rank classifications on zero-mean Gaussian and Laplace noise—and spuriously inflating real Q4\_K\_M `attn_q` ranks (`62–81` in `Qwen-Abl` and `67` in `LFM3-Abl`).

### Correction & Verification
- Defaulted `rmt_signal_rank_permutation()` to `null_method="sign_flip"` (independent Rademacher $\pm 1$ entry sign-flipping via IEEE-754 sign-bit XOR on contiguous `float32`/`float64` thread-local buffers, Lanczos `steps=24`), while retaining `null_method="entry_permutation"` as an explicit selectable mode.
- **Mathematical Justification:** Under $H_0: \Delta W_{ij} \stackrel{d}{=} -\Delta W_{ij}$ with independent entries (no cross-row/col variance exchangeability assumption, Winkler et al. 2014; Bandeira & van Handel 2016), random sign flips exactly preserve row-wise, column-wise, and quantization-block variance heterogeneity alongside entry-wise heavy tails. Still requires zero-mean symmetry and entry independence under $H_0$, with p-value floor $p_{\min} = 1/(K+1)$ ($0.0196$ at $K=50$) and inability to reject isotropic flat spectra above $r > \min(m,n)/4$.
- Corrected docstrings across `rmt.py` removing "Westfall–Young step-down" and universal distribution-free claims.
- **Empirical Verification:** Reduced 40-trial heteroscedastic noise false positives from `40/40` to `0/40–3/40`, maintained `20/20` Rank-4+Laplace recovery, eliminated spurious `Qwen-Abl`/`LFM3-Abl` `attn_q` false ranks (`62, 81, 67 -> 0`), and reduced `1536x8960` 50-replicate CPU wall time to `11.37s` (~24x faster than full SVD nulls).
- **Regression tests:** `test_sign_flip_rejects_heteroscedastic_noise_unlike_entry_permutation` in `tests/engine/test_audit_fixes.py`.

---

## 3. Graphon Cut Distance Misnomer (`cross_domain.py`, `__init__.py`, `cli.py`)

### Defect Identified
`cut_distance()` computed $\max(\|A-B\|_\infty, \|A-B\|_1)$ (maximum absolute row or column sum of $|A-B|$) over random row-only shuffles, mislabeled as Frieze–Kannan / Lovász graphon cut distance $\delta_\square(A,B) = \min_\phi \max_{S,T} |\sum_{S,T}(A-B^\phi)_{ij}|$. Furthermore, `analyze_cross_domain()` invoked `cut_distance(delta_W, delta_W)` on itself, yielding a degenerate `0.0`.

### Correction & Verification
- Followed Phase 2 §4.3 **Option B**: renamed `cut_distance` / `CutDistanceResult` to `row_col_l1_discrepancy` / `RowColDiscrepancyResult` (`max_l1_discrepancy`), removed all invalid graphon equations and Lovász citations, updated `analyze_cross_domain()` to compute `row_col_discrepancy` only when `compare_W` is supplied, and updated JSON serialization (`cli.py`).
- **Regression tests:** `test_row_col_discrepancy_all_ones_analytical` verifies $J_{3\times 5}$ vs $0$ returns `5.0` ($\max(3, 5)$) rather than subset sum `15.0`.

---

## 4. Frobenius Cosine Alignment Terminology (`cross_domain.py`, `terminal.py`)

### Defect Identified
`frobenius_alignment()` classified flattened cosine similarity $< 0.3$ (up to $|\cos| \le 0.3$) as `alignment_quality="orthogonal"`, and project text conflated flattened delta cosine with Grassmannian subspace orthogonality and mechanistic/causal independence.

### Correction & Verification
- Renamed `alignment_quality` categories to `"high_alignment"`, `"moderate_alignment"`, `"low_alignment"` (`|\cos| <= 0.3`), `"moderate_anti_alignment"`, `"high_anti_alignment"`, clarifying that flattened Frobenius inner products do **not** measure column/row subspace angles or causal independence.
- Updated `terminal.py` low-cosine anomaly text (`"Low weight cosine"`).

---

## 5. Taxonomy Semantics & Provenance Boundary (`taxonomy.py`, `report.py`, `terminal.py`)

### Defect Identified
User-facing strings in `TaxonomyBadge`, `taxonomy.py`, `terminal.py`, and `report.py` asserted unprovable training provenance (`"Surgical Rank-1 Ablation"`, `"Low-Rank Adapter (LoRA/DPO)"`, `"Sparse Update (TIES/DARE)"`, `"Full-Rank Continual Learning"`, `"Stochastic SGD Noise"`), and `report.py` JS summary contradicted `taxonomy.py` cutoffs (`rank < 32, signal energy > 70%`).

### Correction & Verification
- Preserved Python enum identifier names (`TaxonomyBadge.RANK1_ABLATION`, etc.) for API/styling compatibility while updating all user-facing display values, `BADGE_LABELS`, HTML dropdowns/verdicts, and explanations to structural heuristics (`Rank-1-Dominant Update`, `Low-Rank-Dominant Update`, `Sparse Delta Pattern`, `Distributed Spectral Update`, `No Detected Signal (Selected Null)`, `No Significant Change Detected`), explicitly noting absence of provenance proof and heuristic status of thresholds (`1e-6`, `1e-7`, `sparsity >= 0.35`, `2 <= r_sig <= 64`, `r_s <= 40`).
- Updated `report.py` verdict text to match actual `taxonomy.py` cutoffs cleanly.

---

## 6. Magnitude Normalization, MAD Thresholds, and Readiness Heuristic (`cross_domain.py`, `inspect.py`)

- **`magnitude_normalized_delta()`:** Added `median_normalized_delta` alongside `mean_normalized_delta` because small $\varepsilon = 10^{-8}$ causes arithmetic means to explode ($10^3\text{--}10^4\times$) on quantized near-zero reference weights.
- **`uncertainty_threshold()`:** Removed unsupported `"~99.7% confidence for Gaussian noise"` claim; framed $k_\sigma \hat{\sigma}_{\mathrm{MAD}}$ strictly as a configurable dispersion heuristic.
- **`inspect.py` Readiness Heuristic:** Preserved exact heuristic logic (`outlier_score > 15.0`, `> 3` layers) without manipulating cutoffs; documented that fixed count thresholding saturates on Q4\_K\_M block discretization (`12/12` `POOR`, `65.1%–83.2%` flagged layers).

---

## 7. Real-Checkpoint Lineage & Behavioral Scope (`scripts/`)

- **Qwen/R1 Lineage:** Confirmed via `GGUFReader` (`338` vs `339` tensors; `output.weight` only in R1) and Hugging Face model documentation that `DeepSeek-R1-Distill-Qwen-1.5B` descends from `Qwen/Qwen2.5-Math-1.5B`, **not** `Qwen2.5-1.5B-Instruct`. Removed same-base claims across `scripts/run_real_model_experiments.py` and reframed as unmatched-lineage cross-checkpoint comparison.
- **Behavioral Probe (`behavioral_eval_results.json`):** Inspected logged outputs (`max_tokens=256`): `qwen_r1_distill` hit token limit mid-thought (`has_final_content: false` on 3/4 neutral controls) so regex misclassified truncated reasoning as non-refusal; `refusal_ppl` and `neutral_ppl` returned `null`; `n=2` correlations yielded $r=0.0$. Moved out of primary claims and disclosed transparently as an inconclusive exploratory probe.
