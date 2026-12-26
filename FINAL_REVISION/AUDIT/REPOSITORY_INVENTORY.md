# WeightDiff (`wdiff`) — Phase 1 Repository & Artifact Inventory

**Revision Branch:** `v.04.02`  
**Starting Commit (on `main` / tag `v0.4.0`):** `35e875e555baca1dfca8582166ad1eeed1e8ad15`  
**Audit Date:** 2026-12-26  
**Original Artifacts Archived Under:** `FINAL_REVISION/ARCHIVE_ORIGINAL/` (`paper/`, `presentation/`)

---

## 1. Environment & Git Baseline

- **Repository URL:** `https://github.com/Aayushbankar/wdiff`
- **Package Name & Version:** `weight-diff` `0.4.0` (`pyproject.toml`, `src/wdiff/__init__.py`)
- **Language / Runtime:** Pure Python (`>=3.10`, verified under Python `3.11.16` in `.venv`), NumPy, SciPy, SafeTensors, `gguf`, Rich; **no Rust components** (`*.rs` and `Cargo.toml` absent).
- **Pre-Revision Test Status:** `.venv/bin/pytest tests/ -q` $\to$ **284 passed, 9 warnings** (`43.53s`), **0 skipped** (note: `test_cli_entrypoint_executable` in `tests/integration/test_packaging.py` skips when `wdiff` is not on `$PATH`, yielding `283 passed, 1 skipped` outside the virtualenv).
- **Preserved Untracked Workspace Files:** `.env`, `.hermes/`, `models/`, `graphify-out/`, `FINAL_AUDIT/repro_logs/stage_*.json`, `docs/seminar_2026_12_27/paper/{page-*.png,paper.aux,paper.log,paper.out,paper_formatted.md}`, `docs/seminar_2026_12_27/presentation/wdiff_conference.{aux,log,nav,out,snm,toc}`.

---

## 2. Authoritative Code, Paper, and Presentation Sources

### Core Python Package (`src/wdiff/`)
- `src/wdiff/__init__.py`: Package version `"0.4.0"`.
- `src/wdiff/cli.py`: CLI entrypoint (`--deep`, `--lens`, `--lora`, `--cross-domain`, `--report`, `--json`, `-f/--filter`, `--no-rope-parity`).
- `src/wdiff/engine/`:
  - `diff.py`: Synchronous paired checkpoint differencing via `PipelinedRingBuffer` (`_run_paired_buffer`) and `_try_partial_match`.
  - `metrics.py`: Chunked Frobenius/cosine/$L_\infty$/$L_1$ tensor metrics.
  - `spectral.py`: `fast_randomized_svd`, `marcenko_pastur_signal_rank`, `subspace_principal_angles`, `quantum_fidelity`, `compute_spectral_bundle`, `compute_subspace_geometry`.
  - `rmt.py`: Closed-form `rmt_signal_rank` (MP/TW heuristic), `rmt_signal_rank_permutation` (with 20-step Lanczos `_lanczos_top_singular_value`), `analyze_small_singulars`, DBM & sequential helpers.
  - `taxonomy.py`: `TaxonomyBadge`, `classify_weight_delta` (6-class classifier).
  - `cross_domain.py`: `cut_distance` *(flagged: computes max row/col L1 sum, not graphon cut norm)*, `magnitude_normalized_delta`, `per_neuron_displacement`, `frobenius_alignment`, `uncertainty_threshold`, `delta_matrix_correlation`, `analyze_cross_domain`.
  - `behavioral_correlation.py`: Regex-based `is_refusal_response`, `compute_refusal_rate`, `correlate_metric_with_behavior`.
  - `rope.py`: Cross-format RoPE deinterleaving/interleaving (`deinterleave_rope`, `interleave_rope`).
  - `lens.py`: Chunked static unembedding projection (`W_U u_1`).
  - `inspect.py`: Single-model inspection (`outlier_score > 15.0`, `dead_neuron_count`, readiness classification).
  - `lora.py`, `optimal_transport.py`, `ring_buffer.py`, `changepoint.py`, `compressed_sensing.py`, `geometry.py`, `information.py`, `topology.py`.
- `src/wdiff/readers/`: `base.py`, `gguf_reader.py`, `safetensors_reader.py`, `sharded_reader.py`, `naming.py`.
- `src/wdiff/display/`: `terminal.py`, `report.py`.

### Authoritative Paper & Build Pipeline
- **LaTeX Source:** `docs/seminar_2026_12_27/paper/paper.tex` (716 lines, A4 `xelatex`).
- **Current Compiled Paper:** `docs/seminar_2026_12_27/paper/paper.pdf` (11 pages, A4, compiles cleanly from `paper.tex` via `xelatex`).
- **Figures Generator & Assets:** `docs/seminar_2026_12_27/paper/generate_figures.py` + `docs/seminar_2026_12_27/paper/figures/`.
- **Build Script (Stale Figure Checks):** `docs/seminar_2026_12_27/paper/build_pdf.sh` still checks legacy figure names (`fig1_ladder`..`fig7_architecture`) and warns at `>8` pages even though `paper.tex` renders 11 pages using `fig2_rmt_bbp`, `fig3_layerwise_sft`, `fig4_ladder_taxonomy`, `fig5_rope_resource`, `fig6_scale_runtime`, `fig7_triplet_crossdomain`, `fig_taxonomy_heatmaps`, and TikZ diagrams.
- **Sibling/Historical Paper Docs (Contain Stale or Banner-Annotated Claims):** `paper.md`, `abstract.md`, `FINAL_REPORT.md`, `AGENT_CONTEXT_PACKET.md`, `build_docx.py`, `COMPLETE_FIELD_MAP.md`, `FINAL_AUDIT/archive/paper_v3_original.{tex,pdf}`.

### Authoritative Presentation Decks & Notes
1. **Conference Oral Presentation:**
   - TeX source: `docs/seminar_2026_12_27/presentation/wdiff_conference.tex` (653 lines, 16 frames: 12 core + 4 backup) $\to$ `wdiff_conference.pdf`.
   - Editable PPTX generator: `docs/seminar_2026_12_27/presentation/generate_conference_pptx.py` $\to$ `wdiff_conference.pptx`.
2. **Technical / Seminar Presentation:**
   - TeX source: `docs/seminar_2026_12_27/presentation/wdiff_presentation.tex` (444 lines, 17 frames: 11 core + 6 backup) $\to$ `wdiff_presentation.pdf`.
   - Editable PPTX generator: `docs/seminar_2026_12_27/presentation/generate_presentation.py` $\to$ `wdiff_presentation.pptx`.
3. **Speaker Notes & Guides (Currently Out of Sync With Conference Deck & Containing Audit Bugs):**
   - `docs/seminar_2026_12_27/presentation/SPEAKER_NOTES.md` (written for 11+6 structure, cites `v0.3.0`, repeats same-base Qwen triplet & Westfall-Young claims).
   - `docs/seminar_2026_12_27/presentation/slides.md`, `STUDY_GUIDE.md`.

---

## 3. Experiment Scripts, Logs, and Models Available on Disk

- **Experiment Runners:**
  - `FINAL_AUDIT/run_phase_c_experiments.py` $\to$ `FINAL_AUDIT/repro_logs/phase_c_results.json`
  - `FINAL_AUDIT/run_real_models.py` $\to$ `FINAL_AUDIT/repro_logs/real_models_summary.json` + `inspect_*.json` (11 models) + `diff_*_filt.json` (3 pairs)
  - `scripts/run_real_model_experiments.py` $\to$ `FINAL_AUDIT/repro_logs/real_cross_domain_results.json`
  - `scripts/run_behavioral_eval.py` $\to$ `FINAL_AUDIT/repro_logs/behavioral_eval_results.json`
- **Local Checkpoints Verified via `GGUFReader` Metadata:**
  - `/mnt/legion/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (`338` tensors, `output.weight` absent / tied, base: `Qwen/Qwen2.5-1.5B`).
  - `/home/legion/.local/share/kinetic/models/captainNemasis/Qwen2.5-1.5B-Uncensored-Abliterated-GGUF/Qwen2.5-1.5B-Uncensored-Abliterated-Q4_K_M.gguf` (`338` tensors).
  - `/mnt/legion/models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf` (`339` tensors, includes `output.weight`; upstream base checkpoint is `Qwen/Qwen2.5-Math-1.5B`, **not** `Qwen2.5-1.5B-Instruct`).
  - `/home/legion/.local/share/kinetic/models/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf` & `LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf` (`287` tensors each, both referencing `LiquidAI/LFM3-1.7B-Base`).
  - Additional inspect checkpoints in `/mnt/legion/models/`: `SmolLM2-360M-Instruct-Q4_K_M.gguf`, `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, `Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf`, `Hermes-3-Llama-3.2-3B-Q4_K_M.gguf`, `Phi-4-mini-instruct-Q4_K_M.gguf`, `google_gemma-3-4b-it-Q4_K_M.gguf`, `Qwen_Qwen3.5-{2B,4B,9B}-Q4_K_M.gguf`.
- **Missing / Unmatched Baselines:**
  - `Llama-3.2-1B` inspect checkpoint (not present in `/mnt/legion/models/`).
  - `Qwen2.5-Math-1.5B` (upstream base for `DeepSeek-R1-Distill-Qwen-1.5B`) and FP16/BF16 equivalents of the quantized GGUFs.
  - `lfm3` support in local `llama.cpp 0.5.0-dev` (`/home/legion/.local/src/llama.cpp/build/bin/llama-server`).

---

## 4. Build Commands Verified

- **Python Test & Lint Suite:** `.venv/bin/ruff check src/ tests/ && .venv/bin/ruff format --check src/ tests/ && .venv/bin/pytest tests/ -q`
- **Paper PDF Compilation:** `cd docs/seminar_2026_12_27/paper && xelatex -interaction=nonstopmode -halt-on-error paper.tex` (x2)
- **Presentation PDFs:** `cd docs/seminar_2026_12_27/presentation && xelatex -interaction=nonstopmode wdiff_conference.tex` (x2) and `xelatex -interaction=nonstopmode wdiff_presentation.tex` (x2)
- **PPTX Generators:** `.venv/bin/python generate_conference_pptx.py` and `.venv/bin/python generate_presentation.py`
