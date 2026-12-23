# Phase D — `11_REPRODUCIBILITY_REPORT.md`

- **Branch**: `fix/audit-and-validation` (branched from `main` @ `b44d9bb`).
- **Tests**: `pytest tests/ -q` (`240 passed` expected; running in final gate) + `ruff check src/ tests/` + `ruff format --check src/ tests/`.
- **Reproduced Artifacts**:
  - `FINAL_AUDIT/repro_logs/phase_c_results.json`: Synthetic RMT multi-shape (`0/300`), QQ quantiles, BBP phase transition ($r \in \{1,4,16\}$), Permutation calibration (`0/40` Gauss, `3/40` Laplace vs `40/40` closed-form, `20/20` Rank-4+Laplace), `SmolLM2-360M` injection (`30/30`), Triage (`recall@3=1.0`), `tracemalloc` (`188.28 MB`) & `RssAnon` (`441.56 MB`).
  - `FINAL_AUDIT/repro_smollm2_360m_inspect.json`: `SmolLM2-360M-Instruct-Q4_K_M.gguf` (`290` tensors, `361,821,120` params, `219` outliers, `POOR`, `23.03s`).
  - Controlled RoPE parity (`test_rope_parity.py`: `16 passed`, `model_a.safetensors` vs GGML-interleaved $\Delta F = 1.3652 \to 0.0$).
- **Archived / Unreproduced Artifacts (Explicitly Labeled in Paper)**:
  - LFM3-1.7B (`benchmarks/lfm3_base_vs_uncensored_diff.json`)
  - Qwen2.5-1.5B Abliterated (`/mnt/legion/wdiff_test/diff_qwen_ablation_*.json`)
  - Llama-3.2-3B Dolphin/Hermes (`docs/seminar_2026_12_27/raw_results/diff_llama_*.json`)
  - 12-checkpoint inspect sweep (`FINAL_REPORT.md`, except `SmolLM2-360M` reproduced).
