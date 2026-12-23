# Phase 2 — Mathematical and Scientific Audit

1. **RMT Bulk & P-Value Calibration (`src/wdiff/engine/rmt.py`)**:
   - **MP Edge & TW Quantiles**: `finite_n_edge_correction` uses `tw_quantiles = {0.05: 0.979, 0.01: 2.023, 0.001: 3.273}` (accurate for $\beta=1$ $F_1$) and $\mathcal{O}(n^{-2/3})$ scaling.
   - **Chiani Approximation Claim**: **CONTRADICTED**. Chiani (2014) is **not** implemented in `rmt.py`. Instead, `rmt.py:292` uses an asymptotic tail `1/(16*sqrt(pi)) * x^{-1.5} * exp(-2/3 x^{1.5})`, and for `s <= finite_n_edge` (`rmt.py:279`) it uses `p = 1 - s / finite_n_edge` (a linear heuristic, **not** the Marčenko–Pastur CDF).
   - **Correlated / Quantized Weight Deltas**: Weight deltas between fine-tuned Q4_K_M checkpoints are **not** i.i.d. Gaussian noise; quantization error and correlated layer updates violate MP null assumptions, which is why empirical calibration (MAD/bulk) is required and causal interpretation ("SGD noise") is an heuristic label rather than a proof of training origin.
2. **Grassmannian & Uhlmann Fidelity (`src/wdiff/engine/spectral.py`)**:
   - `subspace_principal_angles` computes $\theta_i = \arccos(\text{clip}(s_i, 0, 1))$ on top-$k$ ($k=16$) left singular vectors $U_A, U_B$. Chordal distance $d_c = \sqrt{k - \|U_A^T U_B\|_F^2}$ and geodesic distance $d_g = \sqrt{\sum \theta_i^2}$ are mathematically sound for $\text{Gr}(k, m)$.
   - **Uhlmann Fidelity Bug/Approximation**: `paper.tex` Eq. (4) writes the density-matrix formula, whereas `spectral.py:217` computes $(\sum_i \sigma_i(\text{diag}(\tilde{s}_A) U_A^T U_B \text{diag}(\tilde{s}_B)))^2$ on truncated top-16 singular values normalized by $\|\tilde{s}_A\|_2$ (an L2-vector normalization rather than trace-1 density-matrix normalization $\text{Tr}(\rho)=1$, where $\rho \propto W W^T$ uses squared singular values!).
3. **Static Logit Lens (`src/wdiff/engine/lens.py`)**:
   - **SVD Sign Ambiguity**: For any rank-1 SVD $u_1 \sigma_1 v_1^T$, $(-u_1) \sigma_1 (-v_1)^T$ is identical. Therefore, positive vs. negative poles (`+u1 · W_U` vs `-u1 · W_U`) have **arbitrary sign** per layer unless anchored to the directional dot product or activation projections.
   - **Behavioral Link**: Vocabulary projection $\ell = W_U u_1$ measures linear alignment with the unembedding matrix, **not** actual output-logit changes during autoregressive generation (no LayerNorm, residual stream scaling, or behavioral refusal testing was performed).
4. **Memory Bound**:
   - Paper claims $2T$ ($\approx 1.1$~GB for 235~MB tensors). In reality, `tensor_a` + `tensor_b` + `diff_matrix` + `float64` casts + full `np.linalg.svd` workspaces exceed $2T$ during `--deep`, and process RSS on 1.5B–1.7B GGUFs reaches `1.9–4.3 GB` due to `mmap` pages.
