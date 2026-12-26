# WeightDiff (`wdiff`) Audit & Revision Changelog (`35e875e5` $\to$ `v.04.02`)

**Baseline Commit:** `35e875e555baca1dfca8582166ad1eeed1e8ad15` (Merge PR #1, tag `v0.4.0`)  
**Revision Branch:** `v.04.02`  
**Package Metadata:** `weight-diff` `0.4.0` (`pyproject.toml`, `src/wdiff/__init__.py`; local `uv.lock` / `.venv` dist-info metadata retains `0.3.0`)  
**Audit Date:** 2026-12-26  
**Original Pre-Revision Artifacts Archived Under:** `FINAL_REVISION/ARCHIVE_ORIGINAL/`

---

## 1. Mathematical & Spectral Engine Fixes (`src/wdiff/engine/spectral.py`, `lens.py`)

- **Full-Frobenius $E_1$ (`primary_direction_energy`):**
  - *Before (`35e875e5`):* `compute_spectral_bundle()` computed `fast_randomized_svd(..., k=16)` and set `primary_direction_energy = s[0]**2 / sum(s[:k]**2)`, inflating top-1 energy on diffuse matrices (e.g. `11.86%` vs true `0.31%` on `R1-Distill` `blk.0.ffn_down`).
  - *After (`v.04.02`):* Reuses the full singular spectrum `full_s` returned once by `rmt_signal_rank_permutation(matrix)` (eliminating duplicate randomized SVD work) and computes exact $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ against `frobenius_norm**2` (or full $\sum \sigma_i^2$).
- **Full-Spectrum Variance-Weighted Effective Rank ($r_{\mathrm{eff}}$) & `signal_energy_ratio`:**
  - *Before:* `effective_rank` normalized Shannon entropy over only `k=16` singular values (capping `effective_rank <= 16.0`), while `taxonomy.py` fallback used `sum(s > 1e-4 * s[0])`; `signal_energy_ratio` divided by top-16 energy and clamped to `1.0` when `signal_rank >= 16`.
  - *After:* Computes full-spectrum variance-weighted Shannon spectral entropy $r_{\mathrm{eff}} = \exp(-\sum_{i=1}^{\min(m,n)} p_i \log p_i)$ with $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ consistently in both `spectral.py` and `taxonomy.py`, computes exact `signal_energy_ratio = sum_{i <= signal_rank} sigma_i^2 / ||Delta W||_F^2`, and adds `SpectralBundle.retained_k_energy_ratio` to expose top-$k$ truncation share separately.
- **Static Logit Lens Energy Ratio (`src/wdiff/engine/lens.py`):**
  - *Before:* `decode_layer_concept()` divided `s[0]**2` by `sum(s[:4]**2)`.
  - *After:* Normalizes `energy_ratio` by chunked full $\|\Delta W\|_F^2$ (4096-row chunking for tensors $>2\text{M}$ elements).

---

## 2. Statistical RMT & Randomization Null Fixes (`src/wdiff/engine/rmt.py`)

- **Heteroscedastic Noise Fix (`null_method="sign_flip"` default):**
  - *Before (`35e875e5`):* `rmt_signal_rank_permutation()` defaulted exclusively to uniform entry permutation, which assumes global entry exchangeability. On row/column heteroscedastic Gaussian or Laplace noise ($X_{ij} = r_i c_j Z_{ij}$), entry permutation destroyed variance heterogeneity and produced `40/40` false detections across all five heteroscedastic regimes (and spuriously inflated `attn_q` ranks `62–81` on `Qwen-Abl` and `67` on `LFM3-Abl`).
  - *After (`v.04.02`):* Added `null_method` (`"sign_flip"` default, `"entry_permutation"` optional) and `PermutationRMTResult.null_method`. `"sign_flip"` performs fast IEEE-754 sign-bit XOR Rademacher ($\pm 1$) flips over contiguous `float32`/`float64` thread-local buffers, preserving row, column, and quantization-block variance heterogeneity under zero-mean symmetric entry independence. Empirical heteroscedastic false detections drop from `40/40` to `0/40–1/40`, while maintaining `20/20` Rank-4+Laplace recovery (`K=50`, `alpha=0.05`).
- **Lanczos Step Count & Procedure Documentation:**
  - Raised `_lanczos_top_singular_value` default `steps` from `20` to `24`.
  - Replaced erroneous `"Westfall-Young step-down"` / `"FWER"` claims in `rmt.py` docstrings with an accurate specification: **single-step max-singular-value randomization test** with minimum p-value floor $p_{\min} = 1/(1+K)$ (`0.0196` at $K=50$), explicitly stating symmetric zero-mean independence assumptions for `sign_flip` and exchangeability assumptions for `entry_permutation`.

---

## 3. Cross-Domain Operators & Misnomer Fixes (`src/wdiff/engine/cross_domain.py`, `__init__.py`, `cli.py`, `display/`)

- **Renamed `cut_distance` $\to$ `row_col_l1_discrepancy`:**
  - *Before (`35e875e5`):* `cut_distance()` / `CutDistanceResult` computed $\max(\|A-B\|_\infty, \|A-B\|_1)$ (max absolute row or column $L_1$ sum) over random row permutations while mislabeling it as Frieze–Kannan / Lovász graphon cut distance $\delta_\square$; additionally, `analyze_cross_domain()` called `cut_distance(delta_W, delta_W)` on itself (yielding degenerate `0.0`).
  - *After (`v.04.02`):* Renamed to `row_col_l1_discrepancy()` / `RowColDiscrepancyResult` (`max_l1_discrepancy`), updated `CrossDomainAnalysis.row_col_discrepancy`, updated `src/wdiff/engine/__init__.py` exports and `cli.py` JSON key (`row_col_discrepancy`), removed Lovász/graphon references, and restricted `analyze_cross_domain()` to evaluate `row_col_l1_discrepancy` only when `compare_W` is supplied.
- **Flattened Frobenius Cosine Alignment Labels:**
  - Renamed `frobenius_alignment()` `alignment_quality` labels from `"aligned"` / `"orthogonal"` / `"anti_aligned"` to `"high_alignment"` ($>0.7$), `"moderate_alignment"` ($0.3\text{--}0.7$), `"low_alignment"` ($|\cos|\le 0.3$), `"moderate_anti_alignment"`, and `"high_anti_alignment"`, documenting that flattened inner products do not measure subspace angles or causal independence.
  - Updated `src/wdiff/display/terminal.py` low-cosine anomaly message (`"Low weight cosine"`).
- **Magnitude-Normalized Delta & MAD Thresholding:**
  - Added `MagnitudeNormalizedDelta.median_normalized_delta` (`cli.py` key `mag_norm_median`) alongside `mean_normalized_delta` because small $\varepsilon = 10^{-8}$ inflates arithmetic means ($10^3\text{--}10^4\times$) on near-zero quantized weights.
  - Removed unsupported `"~99.7% confidence for Gaussian noise"` claim from `uncertainty_threshold()`, documenting $k_\sigma \hat{\sigma}_{\mathrm{MAD}}$ strictly as an uncalibrated dispersion heuristic.

---

## 4. Taxonomy Provenance Boundary, Inspection Heuristic & CLI (`taxonomy.py`, `report.py`, `terminal.py`, `inspect.py`, `cli.py`)

- **Structural Heuristic Display Labels (`taxonomy.py`, `report.py`, `terminal.py`):**
  - Preserved Python enum identifiers (`TaxonomyBadge.{UNMODIFIED, RANK1_ABLATION, LOW_RANK_ADAPTER, SPARSE_UPDATE, FULL_RANK_CPT, STOCHASTIC_NOISE}`) for API/CSS compatibility while changing user-facing badge strings and HTML dropdown/verdict text to non-provenance structural descriptors:
    - `No Significant Change Detected` (was `Unmodified`)
    - `Sparse Delta Pattern` (was `Sparse Update (TIES/DARE)`)
    - `Rank-1-Dominant Update` (was `Surgical Rank-1 Ablation`)
    - `No Detected Signal (Selected Null)` (was `Stochastic SGD Noise`)
    - `Low-Rank-Dominant Update` (was `Low-Rank Adapter (LoRA/DPO)`)
    - `Distributed Spectral Update` (was `Full-Rank Continual Learning`)
  - Synchronized HTML JS verdict text in `report.py` with actual `taxonomy.py` cutoffs (`2 <= signal rank <= 64, stable rank <= 40` instead of stale `rank < 32, signal energy > 70%`).
- **Inspect Heuristic Documentation (`inspect.py`) & CLI Description (`cli.py`):**
  - Documented `_compute_quantization_readiness()` saturation on Q4\_K\_M checkpoints (`12/12` `POOR`, `65.1%–83.2%` flagged layers at score $>15.0$).
  - Replaced `"Ultra-fast, memory-bounded LLM differential analyzer."` in `cli.py` parser description with `"Memory-conscious CPU differential analyzer."`.

---

## 5. Test Suite Updates & Verification (`tests/`, `FINAL_REVISION/TESTS/`)

- Updated existing unit tests for corrected semantics and added regression tests in:
  - `tests/engine/test_spectral.py` (`TestFullFrobeniusEnergyAndFullEffectiveRank`: full-Frobenius $E_1$, $r_{\mathrm{eff}} > 16$, non-saturated `signal_energy_ratio`, `retained_k_energy_ratio`).
  - `tests/engine/test_audit_fixes.py` (`test_sign_flip_rejects_heteroscedastic_noise_unlike_entry_permutation`).
  - `tests/engine/test_taxonomy.py` (`test_classify_distributed_spectral_update`, `test_classify_1d_tensor_excluded_from_rank`).
  - `tests/engine/test_cross_domain.py` (`row_col_l1_discrepancy` analytical $J_{3\times 5}$ test, `median_normalized_delta` check, `low_alignment` / `high_alignment` / `high_anti_alignment` labels).
  - `tests/display/test_report.py` (structural taxonomy badge assertions).
- **Verified QA Gate (`FINAL_REVISION/TESTS/test_report.txt`):** `.venv/bin/ruff format --check src/ tests/` (`55 files already formatted`), `.venv/bin/ruff check src/ tests/` (`All checks passed!`), and `.venv/bin/pytest tests/ -v --tb=short` (**`290 passed, 0 failed, 0 skipped, 9 warnings`** in `89.17s`).

---

## 6. Experimental Script & Controlled Verification Fixes (`FINAL_REVISION/EXPERIMENTS/`, `scripts/`)

- **Lineage & Script Corrections (`scripts/run_real_model_experiments.py`):**
  - Corrected docstring/metadata to distinguish same-lineage `Qwen2.5-1.5B-Instruct -> Abliterated` (`338` matched tensors) and `LFM3-1.7B -> Uncensored-AD` (`287` matched tensors) from unmatched-lineage `Qwen2.5-1.5B-Instruct` (`338` tensors) vs `DeepSeek-R1-Distill-Qwen-1.5B` (`339` tensors, upstream base `Qwen/Qwen2.5-Math-1.5B` with explicit `output.weight`).
  - Switched `analyze_triplet_alignment()` from `cut_distance` to `row_col_l1_discrepancy`, added `retained_k_energy_ratio` and `mag_norm_median` logging, added `--out` and `--no-cache` CLI flags, and targeted `FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json`.
- **Controlled Verification Suite (`FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py` $\to$ `corrected_suite_results.json`, `805.46s`):**
  - Verified `sign_flip` vs `entry_permutation` vs closed-form RMT across 7 noise regimes (`0–1/40` heteroscedastic FPs vs `40/40`), `20/20` Rank-4+Laplace recovery, `SmolLM2-360M` 5-class (`29/30`) & 6-class (`35/36`) synthetic injection + `recall@{3,6,12} = 1.0` triage, RoPE parity (`1.366248 -> 0.0`), `1536x8960` CPU timing (`5.925s` single full SVD, `19.13s` Lanczos `sign_flip`, `31.58s` Lanczos `entry_permutation`), `SmolLM2` `blk.15.ffn_down` memory (`168.47 MB` `tracemalloc`, `474.22 MB` `RssAnon`), and reproduced 6-layer `Llama-3.2-3B` diffs (`Dolphin3.0`, `Hermes-3`).
- **Real Multi-Billion `Q4_K_M` Cross-Domain Suite (`scripts/run_real_model_experiments.py` $\to$ `real_cross_domain_corrected.json`, `1291.78s` compute across 4 stages):**
  - `LFM3-1.7B -> LFM3-1.7B-Uncensored-AD` (same-lineage, `287/287` matched, `563.83s`, `mean ΔF = 0.042027`, `min cos = 0.993328`): `8/10` `Rank-1-Dominant Update` (`ffn_down` `signal_rank=1`, `blk.{11..15,23}` full $E_1 = 22.37\%\text{--}50.35\%$, $r_s = 1.99\text{--}4.47$), `2/10` `No Detected Signal (Selected Null)` (`blk.{2,12}.attn_q` false ranks `66–67 -> 0`).
  - `Qwen2.5-1.5B-Instruct -> Qwen2.5-1.5B-Uncensored-Abliterated` (same-lineage, `338/338` matched, `350.92s`, `mean ΔF = 0.047353`, `min cos = 0.994291`): `5/10` `Rank-1-Dominant Update` (`ffn_down` `signal_rank=1`, full $E_1 = 10.25\%\text{--}55.54\%$), `5/10` `No Detected Signal (Selected Null)` (`attn/gate` false ranks `33–111 -> 0`).
  - `Qwen2.5-1.5B-Instruct` vs `DeepSeek-R1-Distill-Qwen-1.5B` (unmatched-lineage cross-checkpoint, `338` matched / `339` in R1 incl. `output.weight`, `203.03s`, `mean ΔF = 1.104453`, `min cos = 0.055566`): `8` `Distributed Spectral Update`, `1` `Low-Rank-Dominant Update`, `1` `Rank-1-Dominant Update`.
  - `qwen_triplet_alignment` (`174.00s`, `196` shared 2-D `blk.*` layers): `196/196` `low_alignment` ($\text{mean cos} = 0.018015$, $\max|\cos| = 0.066384$, `row_col_l1_discrepancy` `76.00–668.30`).
- **Experiment Verification Log & Regenerated Figures (`@experiments`):**
  - Created `FINAL_REVISION/AUDIT/EXPERIMENT_VERIFICATION.md` and `FINAL_REVISION/EXPERIMENTS/logs/verify_figures_and_results.log`.
  - Updated `docs/seminar_2026_12_27/paper/generate_figures.py` and regenerated PDF + 300 DPI PNG assets in `paper/figures/` (`fig2_rmt_bbp`, `fig3_layerwise_sft`, `fig4_ladder_taxonomy`, `fig5_rope_resource`, `fig6_scale_runtime`, `fig7_triplet_crossdomain`, `fig_taxonomy_heatmaps`, plus new `fig_rmt_heteroscedastic` and `fig_synthetic_recovery_and_ablation`).
- **Behavioral Probe Re-Assessment (`FINAL_AUDIT/repro_logs/behavioral_eval_results.json`):**
  - Documented as an inconclusive exploratory probe (`max_tokens=256` CoT truncation in `qwen_r1_distill`, regex misclassification, `null` perplexities, `llama.cpp 0.5.0-dev` lacking `lfm3`, $n=2$ correlations $r=0.0$) and excluded from primary claims.

---

## 7. Documentation, Citations, Paper, and Presentations *(In Progress — Pending Authors & QA)*

- **Documentation Updated (`@docs-audit`):**
  - `README.md`: Reconciled version metadata (`0.4.0` package vs `v.04.02` branch vs `.venv`/`uv.lock` `0.3.0`) and `290`-test badge, fixed workflow numbering and removed nonexistent `--json` `.merge_suggestion` example, replaced pre-audit claims with `sign_flip` RMT, full-Frobenius $E_1$, full-spectrum $r_{\mathrm{eff}}$, `row_col_l1_discrepancy`, structural heuristic taxonomy labels, reproduced `11`-model `inspect` sweep (`POOR` saturation caveat), `corrected_suite_results.json`, and `real_cross_domain_corrected.json` summaries.
  - `docs/seminar_2026_12_27/paper/FINAL_REPORT.md`: Replaced Dec 23 snapshot claims with verified `v.04.02` test (`290 passed`), `inspect` (`11/12` reproduced + `Llama-3.2-1B` archived), `corrected_suite_results.json`, and `real_cross_domain_corrected.json` findings plus explicit caveats.
  - `docs/seminar_2026_12_27/paper/COMPLETE_FIELD_MAP.md`: Removed duplicate rows/headings, replaced unverified positioning/terminology claims (`7-badge`, `cross-architecture`, `RMT p-values/FDR`, `Watch the Weights` venue conflation) with verified core vs experimental module boundaries and accurate literature mapping.
  - `docs/seminar_2026_12_27/paper/AGENT_CONTEXT_PACKET.md`: Replaced superseded Dec 25 instructions with accurate `v.04.02` artifact map, corrected parameter counts, regenerated figure list, and verified controlled/real numbers.
  - `REPRODUCE.md`: Reconciled version metadata, Python `3.11.16` environment, `290`-test verification commands, corrected suite/real-model scripts, and behavioral probe caveats.
- **Pending Final Synchronization Entries (to be appended upon `@paper-author`, `@conf-slides`, `@tech-slides`, and `@qa-verifier` completion):**
  - `paper.tex`, `abstract.md`, `build_pdf.sh`, `CLAIM_EVIDENCE_LEDGER.md`, citation fixes, and compiled `FINAL_REVISION/PAPER/WeightDiff_Final_Paper.pdf` (`@paper-author`).
  - Conference deck (`wdiff_conference.{tex,pdf,pptx}`, `generate_conference_pptx.py`, `FINAL_REVISION/PRESENTATIONS/CONFERENCE/`) (`@conf-slides`).
  - Technical deck (`wdiff_presentation.{tex,pdf,pptx}`, `generate_presentation.py`, `slides.md`, `STUDY_GUIDE.md`, `SPEAKER_NOTES.md`, `FINAL_REVISION/PRESENTATIONS/TECHNICAL/`) (`@tech-slides`).
  - Final updates to `GOOGLE_FORM_DATA.md`, `REPRODUCE.md` build commands, and final Phase 8 QA sign-off (`FINAL_REVISION/AUDIT/FINAL_QA_REPORT.md`).
