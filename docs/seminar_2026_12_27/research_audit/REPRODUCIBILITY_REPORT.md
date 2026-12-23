# Phase 8/9 — Reproducibility Report

| Artifact / Claim | Reproducibility Status | Notes |
|---|---|---|
| Unit & integration test suite (`pytest tests/ -q`) | **Reproduced** (`235 passed in 85.64s`) | Verified on local host `.venv`. |
| Synthetic RMT calibration ($N=100$ pure noise, $r\in\{0,1,4,16\}$, BBP sweep) | **Reproduced** (`0/100` FPR, 95% CI `[0, 0.0362]`; `10/10` above `0.0012`) | Executed directly via `wdiff.engine.rmt.rmt_signal_rank`. |
| Llama-3.2-3B → Dolphin3.0 & Hermes-3 (shallow + filtered) | **Reproduced / Verified** | Raw JSONs in `docs/seminar_2026_12_27/raw_results/` and checkpoints in `/mnt/legion/models/`. |
| Qwen2.5-1.5B → Abliterated (shallow + filtered) | **Archived Raw JSON Verified** | Raw JSONs in `/mnt/legion/wdiff_test/diff_qwen_ablation_*.json`; Abliterated GGUF not on disk. |
| LFM3-1.7B Base → Uncensored | **Archived Raw JSON Verified** | `benchmarks/lfm3_base_vs_uncensored_diff.json`; Uncensored GGUF not on disk. |
| 12-Model Inspect Sweep & Qwen2.5 → R1-Distill | **Historical Log Only** (`FINAL_REPORT.md`) | Raw per-run JSONs not archived on disk; explicitly disclosed in Section 4.5. |
