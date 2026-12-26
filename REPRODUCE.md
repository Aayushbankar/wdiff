# Reproducing `wdiff` Audit, Tests, and Experiments

## Version & Environment Metadata
- **Package Name & Source Version:** `weight-diff` `0.4.0` (`pyproject.toml`, `src/wdiff/__init__.py`)
- **Audit Revision Branch:** `v.04.02` (branched from `main` / tag `v0.4.0` at commit `35e875e555baca1dfca8582166ad1eeed1e8ad15`)
  - *Note on local `.venv` metadata:* `.venv` runs editable source (`wdiff.__version__ == "0.4.0"`), while `uv.lock` / installed dist-info metadata (`importlib.metadata`) still records `0.3.0` from the earlier lockfile.
- **Hardware Used in Verification:** Intel Core i5-8350U (8 logical CPUs), 7.4 GiB RAM, 8.0 GiB swap, Linux
- **Verified `.venv` Runtime:** Python `3.11.16`, `numpy 2.4.6`, `scipy 1.17.1`, `safetensors 0.8.0`, `gguf 0.19.0`, `rich 15.0.0`, `pytest 9.2.0`, `ruff 0.17.4`

---

## 1. Run Full Test Suite & Linting
```bash
.venv/bin/ruff format --check src/ tests/
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -v --tb=short
```
Verified baseline in [`FINAL_REVISION/TESTS/test_report.txt`](FINAL_REVISION/TESTS/test_report.txt): **290 passed, 0 failed, 0 skipped, 9 warnings** (`89.17s`), `ruff check` and `ruff format --check` clean (55 files).

---

## 2. Run Corrected Controlled & Synthetic Benchmark Suite
Requires `/mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf` (`sha256: 2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2`), `/mnt/legion/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf`, `Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf`, `Hermes-3-Llama3.2-3B-Q4_K_M.gguf`, `/mnt/legion/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`, and the local `Qwen2.5-1.5B-Uncensored-Abliterated-Q4_K_M.gguf` checkpoint:
```bash
.venv/bin/python FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py
```
Outputs are written to `FINAL_REVISION/EXPERIMENTS/corrected_results/corrected_suite_results.json` (`805.46s` wall time), covering:
- Closed-form RMT vs `entry_permutation` vs `sign_flip` (`K=50`, 40 trials/regime across Gaussian/Laplace i.i.d. and row/column heteroscedastic regimes, plus 20 Rank-4+Laplace trials and 3-shape 50-trial Gaussian null checks).
- Controlled `SmolLM2-360M` 5-class (`29/30`) and 6-class (`35/36`) synthetic injection + 30-layer shallow $\Delta F$ triage (`default_rng(2026)`).
- Controlled cross-format RoPE coordinate parity (`default_rng(42)`, `1.366248 -> 0.0`).
- Single-layer `1536x8960` CPU runtime comparison (single full SVD vs Lanczos `entry_permutation` vs Lanczos `sign_flip`) and `SmolLM2` `blk.15.ffn_down` `tracemalloc` / `RssAnon` memory profile.
- Reproduced 6-layer filtered `Llama-3.2-3B` SFT diffs (`Dolphin3.0`, `Hermes-3`) using full-Frobenius $E_1$, full-spectrum $r_{\mathrm{eff}}$, and `sign_flip` randomization RMT.

---

## 3. Run Real-Model Cross-Domain & Lineage Comparisons
Evaluates the same-lineage `Qwen2.5-1.5B-Instruct` $\to$ `Qwen2.5-1.5B-Uncensored-Abliterated` pair (338 matched tensors, Q4\_K\_M), the unmatched-lineage `Qwen2.5-1.5B-Instruct` (338 tensors) vs `DeepSeek-R1-Distill-Qwen-1.5B` (339 tensors; upstream base `Qwen/Qwen2.5-Math-1.5B`) cross-checkpoint comparison, the same-lineage `LFM3-1.7B` $\to$ `LFM3-1.7B-Uncensored-AD` pair (287 matched tensors, Q4\_K\_M), and 196-layer `frobenius_alignment` / `delta_matrix_correlation` / `row_col_l1_discrepancy` (all Q4\_K\_M without FP16/BF16 reference controls):
```bash
.venv/bin/python scripts/run_real_model_experiments.py --no-cache
```
Outputs are written to `FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json` (with per-stage JSON caches `stage_*.json`).
*(Note: `FINAL_AUDIT/repro_logs/real_cross_domain_results.json` and `FINAL_AUDIT/repro_logs/phase_c_results.json` preserve the pre-audit `35e875e5` baseline logs for historical comparison.)*

---

## 4. Exploratory Behavioral Probe (`llama-server`, Inconclusive)
```bash
.venv/bin/python scripts/run_behavioral_eval.py
```
Writes to `FINAL_AUDIT/repro_logs/behavioral_eval_results.json`.
> **Methodological Caveat:** Inspecting the logged completions confirms this 8+4 prompt probe (`max_tokens=256`) is **inconclusive** and excluded from primary claims: `qwen_r1_distill` hit the 256-token ceiling inside chain-of-thought reasoning on 3/4 neutral controls (`has_final_content: false`), regex matching misclassified truncated reasoning as non-refusal, perplexity fields returned `null`, `lfm3` checkpoints failed to load under `llama.cpp 0.5.0-dev`, and $n=2$ pair correlations yielded $r=0.0$.

---

## 5. Reproduce Single-Model Inspect Sweep & Filtered Diffs
```bash
.venv/bin/wdiff inspect /mnt/legion/models/SmolLM2-360M-Instruct-Q4_K_M.gguf --json > FINAL_AUDIT/repro_logs/smollm2_360m_inspect.json
.venv/bin/python FINAL_AUDIT/run_real_models.py
```
Reproduces single-model inspection on 11/12 local Q4\_K\_M checkpoints (`Llama-3.2-1B` is not present on disk). Note that fixed count thresholds (`>3` layers with Dettmers outlier score `>15.0`) trigger `POOR` across all 12/12 Q4\_K\_M checkpoints (`65.1%–83.2%` flagged layers) due to 4-bit block discretization.

---

## 6. Regenerate Paper Figures, Final A4 Paper PDF, and Presentation Decks
```bash
cd docs/seminar_2026_12_27/paper
/mnt/work/projects/wdiff/.venv/bin/python generate_figures.py
bash build_pdf.sh

cd ../presentation
xelatex -interaction=nonstopmode wdiff_conference.tex
xelatex -interaction=nonstopmode wdiff_conference.tex
/mnt/work/projects/wdiff/.venv/bin/python generate_conference_pptx.py

xelatex -interaction=nonstopmode wdiff_presentation.tex
xelatex -interaction=nonstopmode wdiff_presentation.tex
/mnt/work/projects/wdiff/.venv/bin/python generate_presentation.py
```
Final revision deliverables are staged under `FINAL_REVISION/PAPER/` and `FINAL_REVISION/PRESENTATIONS/{CONFERENCE,TECHNICAL}/`.
