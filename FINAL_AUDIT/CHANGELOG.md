# Audit Changelog (`FINAL_AUDIT/CHANGELOG.md`)

- **Code Changes (`src/wdiff/engine/rmt.py`)**:
  - Added optional `svals` parameter to `estimate_noise_std_bulk` and `adaptive_noise_estimator` so `rmt_signal_rank` computes full `np.linalg.svd` once instead of 3 times.
  - Fixed tail clamping in `rmt_signal_rank` (`np.clip(tail, 1e-15, 1.0)` instead of `alpha`).
  - Added `PermutationRMTResult` and `rmt_signal_rank_permutation` (Westfall–Young max-singular-value FWER permutation fallback, $K \ge 50$).
- **Test Additions (`tests/engine/test_audit_fixes.py`)**:
  - Added 5 regression/math tests (permutation null on Laplace, rank-2 Laplace recovery, tail clamping, subspace geometry/Uhlmann identities, multi-head RoPE round-trip, taxonomy boundaries).
- **Documentation & Audit Artifacts**:
  - Created `FINAL_AUDIT/` (`00_INVENTORY.md` through `12_FINAL_REVIEW.md`, `VERSION_RECONCILIATION.md`, `run_phase_c_experiments.py`, `repro_logs/phase_c_results.json`, `archive/paper_v3_original.{pdf,tex}`) and `REPRODUCE.md`.
- **Manuscript & Figures (`docs/seminar_2026_12_27/paper/`)**:
  - Updated `generate_figures.py` (`fig2_rmt_bbp` with multi-rank BBP curves, `fig4_ladder_taxonomy` with `(n=6 2D)`, `fig6_scale_runtime` with `76.0%`).
  - Updated `paper.tex` → `paper.pdf` with Phase C experiments, Threats to Validity, Ethics/Dual-Use, Reproducibility Statement, and Claim-gated Abstract/Conclusion.
