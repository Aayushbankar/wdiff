# Phase A — `00_INVENTORY.md`

- **Initial Commit (on `main`)**: `b44d9bb` (`docs(seminar): add complete field map and google form data reference`)
- **Audit Branch**: `fix/audit-and-validation`
- **Archived Original Paper**:
  - `FINAL_AUDIT/archive/paper_v3_original.pdf` (`sha256: 7ce4ca9aa3d8856a3501c826a76f68e8e6114d70a34bd9ad76a28db4634dc117`)
  - `FINAL_AUDIT/archive/paper_v3_original.tex` (`sha256: f8a87e004df0a099489a149909aca267e5b123fd4a086fbf0380a5d780e196bc`)
- **Environment**:
  - Host: Intel Core i5-8350U @ 1.70GHz (8 logical CPUs), 7.4 GiB physical RAM, 8.0 GiB swap, Linux
  - Python `3.11.14`, `numpy 2.4.0`, `scipy 1.17.1`, `safetensors 0.7.0`, `gguf 0.17.1`
- **Pre-Change Test Status**: `pytest tests/ -q` $\to$ `235 passed, 9 warnings in 85.64s`
- **Cached Checkpoints Verified (SHA-256)**:
  - `SmolLM2-360M-Instruct-Q4_K_M.gguf`: `2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2` (`361,821,120` params, `290` tensors)
  - `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`: `1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370` (`1,543,714,304` params, `338` tensors)
  - `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf`: `f3bdf9cf31dee4b57ae4e455a1cb0d01b5c2c1b50d72d3112141c195506c2840` (`1,777,088,000` params, `339` tensors)
- **Available Raw Diff JSONs**: `docs/seminar_2026_12_27/raw_results/diff_llama_{dolphin,hermes}_{shallow,filtered}.json`, `/mnt/legion/wdiff_test/diff_qwen_ablation_{shallow,filtered}.json`, `benchmarks/lfm3_base_vs_uncensored_diff.json`, `FINAL_AUDIT/repro_smollm2_360m_inspect.json`.
- **Missing Artifacts**: `LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf`, `Qwen2.5-1.5B-Uncensored-Abliterated.gguf`, raw per-layer inspect JSONs for the 12-model seminar sweep, and raw `Qwen2.5→R1` diff JSON.
