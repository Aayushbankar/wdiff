# Phase A — `01_MATHEMATICAL_AUDIT.md` (Priority 1)

## 1. Mathematical Model & Singular-Value Scale (`rmt.py`)
- Matrix $\Delta W \in \mathbb{R}^{m \times n}$, singular values $s_1 \ge \dots \ge s_{\min(m,n)} \ge 0$.
- `marcenko_pastur_edge_singular` (`rmt.py:165-179`) computes $s_+^{\text{asymp}} = \hat{\sigma}(\sqrt{m} + \sqrt{n})$ on the **singular-value scale** (consistent with Marčenko–Pastur 1967 for unnormalized $m\times n$ i.i.d. $\mathcal{N}(0,\hat{\sigma}^2)$ matrices, where $X^T X / n$ has eigenvalue edge $\hat{\sigma}^2(1+\sqrt{\gamma})^2$).
- `finite_n_edge_correction` (`rmt.py:182-211`) computes $s_+ = s_+^{\text{asymp}} (1 + c \min(m,n)^{-2/3})$ with $c = \tau_\alpha \gamma^{-1/6} (1+\sqrt{\gamma})^{1/3}$, $\tau_{0.05}=0.979$. **Finding**: $c$ is a heuristic prefactor (exact first-order singular-value expansion of Johnstone 2001 gives $\frac{1}{2}\gamma^{1/2}(1+\sqrt{\gamma})^{-2/3}$).

## 2. Right-Tail Expression & Bulk Scores (`rmt.py:274-319`)
- **GOE ($\beta=1$) Tracy–Widom Right Tail**: Literature (Tracy & Widom 1996) gives $\mathbb{P}(\mathrm{TW}_1 > x) \sim x^{-3/4} \exp(-\frac{2}{3} x^{3/2})$ as $x \to +\infty$, whereas `rmt.py:292` implements $\frac{1}{16\sqrt{\pi}} x^{-3/2} \exp(-\frac{2}{3} x^{3/2})$ (mixing GUE $x^{-3/2}$ power law with GOE exponent $-\frac{2}{3}x^{3/2}$), AND `rmt.py:318` clamps tail outputs to `[1e-15, alpha]`.
- **Bulk Scores**: `rmt.py:280` computes `1.0 - clip(s / s_+, 0, 1)`, which is linear in $s/s_+$, not uniform under $H_0$.
- **Noise Estimator**: `adaptive_noise_estimator` uses `MAD / 0.67448975` ($\Phi^{-1}(0.75) \approx 0.67448975$ for $\mathcal{N}(0,\sigma^2)$) when $s_1 / s_+^{\text{MAD}} < 2.0$, and `estimate_noise_std_bulk` (`f=0.8`, `cal_factor={0.5: 2.17, 0.6: 1.80, 0.7: 1.52, 0.8: 1.32, 0.9: 1.15}` empirically calibrated for $n\approx 256, \gamma=1$) otherwise.
- **BH Thresholding**: Because bulk scores are non-uniform and ordered singular values are dependent, BH at $\alpha=0.05$ is **BH-style thresholding of heuristic spectral scores**, NOT calibrated FDR control.

## 3. Verdict & Phase B Action (Section 3.9)
- **Closed-form detector verdict**: **HEURISTIC** (must rename `p_values` $\to$ `spectral_scores` in paper/docs; remove `alpha` clamping bug in `rmt.py`; cache SVD so `rmt_signal_rank` does not run 3 full SVDs).
- **Mandatory Fallback (Section 3.9)**: Implement `rmt_signal_rank_permutation(delta_W, n_permutations=50, alpha=0.05)` using entry permutation (destroys low-rank structure while preserving exact empirical entry distribution $\hat{F}$), compute empirical $p_i = (1 + \sum_{k=1}^K \mathbb{I}(s_{i,k}^{\text{null}} \ge s_i)) / (1 + K)$, apply BH, and evaluate in Phase C!
