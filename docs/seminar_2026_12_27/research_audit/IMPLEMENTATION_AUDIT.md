# Phase 1 — Implementation Ground Truth Audit

1. **Streaming / Ring Buffer (`src/wdiff/engine/diff.py`, `ring_buffer.py`)**:
   - `PipelinedRingBuffer(max_depth=2)` implements a threaded producer/consumer `run()` method, **but `diff.py` (`_run_paired_buffer`) does NOT call `buffer.run()`**. It loads `(tensor_a, tensor_b)` synchronously in a loop and calls `buffer.compute_metrics(tensor_a, tensor_b)`.
   - When `deep=True` or `run_lens=True`, `diff.py` allocates `diff_matrix = tensor_a - tensor_b` while both `tensor_a` and `tensor_b` remain in scope, plus `float64` norm copies and full SVDs, so peak heap is $\ge 3T$ rather than $2T$.
2. **SVD & RMT Execution (`src/wdiff/engine/spectral.py`, `rmt.py`)**:
   - `compute_spectral_bundle` runs `fast_randomized_svd(matrix, k=16)` and then calls `rmt_signal_rank(matrix)`.
   - `rmt_signal_rank` (`rmt.py:251`) runs a **full exact `np.linalg.svd(delta_W, compute_uv=False)`**; `adaptive_noise_estimator` (`rmt.py:146`) runs a **second full SVD**; and `estimate_noise_std_bulk` (`rmt.py:87`) runs a **third full SVD** when `ratio >= 2.0`. This explains the `>900s` timeout on 1.5B `--deep` runs.
   - `analyze_small_singulars` (`rmt.py:520`) is **not called** by `compute_spectral_bundle` or `diff.py`.
3. **Taxonomy (`src/wdiff/engine/taxonomy.py`)**:
   - `TaxonomyBadge` has **6** enum values (`UNMODIFIED`, `RANK1_ABLATION`, `LOW_RANK_ADAPTER`, `SPARSE_UPDATE`, `FULL_RANK_CPT`, `STOCHASTIC_NOISE`). `Small-SV Signal` is **not** a badge in `TaxonomyBadge` (contradicts paper claim of 7 badges).
   - `signal_rank` used in `taxonomy.py` comes from `rmt_signal_rank` (full SVD, so values $>64$ are reachable), whereas `primary_direction_energy` uses truncated top-16 SVs.
4. **Sign Convention & Logit Lens (`src/wdiff/engine/diff.py:614`, `lens.py`)**:
   - `diff.py:614` computes `diff_matrix = tensor_a - tensor_b` ($W_A - W_B$), contradicting Equation (1) in `paper.tex` ($W_B - W_A$) and `lens.py:224` docstring.
   - `lens.py` projects $u_1$ from `fast_randomized_svd` without resolving SVD sign ambiguity ($\pm u_1$).
5. **Unwired Research Modules (`src/wdiff/engine/{optimal_transport,topology,information,geometry,compressed_sensing,changepoint}.py`)**:
   - Tested in `tests/` as standalone libraries, **not wired** into `cli.py` or `diff.py` (`--deep` / `--json` do not emit `merge_suggestion`, `topology`, or `changepoints`, contradicting `README.md`).
6. **Inspect Readiness (`src/wdiff/engine/inspect.py`)**:
   - `_compute_quantization_readiness` flags `POOR` whenever `outlier_risk_layer_count > 3` (`outlier_score > 15.0`). All 12 tested Q4_K_M models have 122–323 outlier layers (63.9%–83.2%) and thus all flag `POOR`.
