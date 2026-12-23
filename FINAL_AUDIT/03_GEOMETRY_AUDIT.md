# Phase A — `03_GEOMETRY_AUDIT.md`

- **Subspace Construction (`spectral.py:345-412`)**: `compute_subspace_geometry` computes top-$k$ ($k = \min(16, m, n)$) left singular subspaces $U_A, U_B \in \mathbb{R}^{m \times k}$ via `fast_randomized_svd` (`n_iter=2`, `random_state=42`). Right singular subspaces $V_A, V_B$ are not compared.
- **Principal Angles & Distances (`spectral.py:143-164`)**: `s_M = np.clip(svd(U_A^T U_B), 0.0, 1.0)`, $\theta_i = \arccos(s_{M,i})$, $d_c = \sqrt{k - \|U_A^T U_B\|_F^2}$, $d_g = \sqrt{\sum \theta_i^2}$. Note: for unequal numerical ranks $< k$, trailing noise/null directions enter $U_A, U_B$.
- **Uhlmann Fidelity (`spectral.py:166-201, 386-390`)**: Verified mathematically equivalent to standard Uhlmann fidelity $\mathcal{F}(\rho_A, \rho_B) = (\operatorname{Tr}\sqrt{\sqrt{\rho_A}\rho_B\sqrt{\rho_A}})^2$ of the two trace-1 truncated left-singular-space density matrices $\rho_A = U_A \operatorname{diag}(\tilde{s}_A^2) U_A^T$ and $\rho_B = U_B \operatorname{diag}(\tilde{s}_B^2) U_B^T$ ($\tilde{s}_A = s_A / \|s_A\|_2$), because `compute_subspace_geometry` passes `tr_A = ||s_A||_2` and `tr_B = ||s_B||_2`.
- **Archived Re-Verification (`raw_results/diff_llama_{dolphin,hermes}_filtered.json`)**:
  - `blk.14.attn_q.weight`: Dolphin3.0 $\theta_{\max} = 74.80^\circ, \mathcal{F} = 0.9344$; Hermes-3 $\theta_{\max} = 26.96^\circ, \mathcal{F} = 0.9798$.
