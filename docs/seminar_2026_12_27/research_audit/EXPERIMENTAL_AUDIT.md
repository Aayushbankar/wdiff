# Phase 3 — Experimental Verification Audit

| Experiment | Paper Claim | Script / Source | Raw Output | Reproducible? | Verdict |
|---|---|---|---|---|---|
| Unit Test Suite | 235 tests passing | `pytest tests/ -q` | Ran in audit: `235 passed in 85.64s` | Yes | **VERIFIED** |
| Synthetic RMT Calibration | 100% rank recovery ($r\in\{0,1,4,16\}$), 0/20 FPR | `rmt.py` (`rmt_signal_rank`) | Ran in audit: `0/20` FPR, `[0..0],[1..1],[4..4],[16..16]` | Yes (note 95% CI for 0/20 is $[0, 0.168]$) | **VERIFIED** (with CI caveat) |
| LFM3 Base vs Uncensored | 287 tensors, 17 Rank-1, `blk.11-13` suppressed refusal tokens | `benchmarks/BENCHMARK_REPORT.md` | `benchmarks/lfm3_base_vs_uncensored_diff.json` | Models not on disk (`/mnt/legion/experimental_stuff/idkv2/` missing); **sign flipped in `blk.12-13`** | **PARTIALLY VERIFIED / CONTRADICTED** (sign flip) |
| Qwen2.5 Abliteration | 338 tensors, $\Delta F=0.047$, 0 Rank-1, 6 Full-Rank & 3 Unmodified | `wdiff` Dec 23 run | `/mnt/legion/wdiff_test/diff_qwen_ablation_*.json` | Model B not in `/mnt/legion/models/`; **JSON has 5 Full-Rank, 1 LoRA, 3 Unmodified** | **CONTRADICTED** (badge count error) |
| Llama→Dolphin & Llama→Hermes | $\Delta F=0.141$ vs $0.140$, $\theta_{\max}=74.8^\circ$ vs $27.0^\circ$ at `blk.14.attn_q` | `wdiff` Dec 22–23 | `docs/seminar_2026_12_27/raw_results/diff_llama_*` | Models present in `/mnt/legion/models/` | **VERIFIED** |
| Qwen2.5→R1-Distill | $\Delta F=1.104$, min cos $0.056$, 3 Rank-1 (bias), 4 Full-Rank, 2 SGD | Reported in `FINAL_REPORT.md` | **No raw JSON found on disk** | Models present in `/mnt/legion/models/` | **UNVERIFIED** (missing raw JSON) |
| 12-Model Inspect Sweep | 360M–9.2B, 20–25M/s, all POOR (63.9–83.2%) | Reported in `FINAL_REPORT.md` | **No raw inspect JSONs found on disk** | 11 models in `/mnt/legion/models/` (SmolLM2-1B missing; Ministral failed) | **UNVERIFIED** (missing raw JSON) |
| Hardware Spec | 8-core x86_64, 64 GB RAM | `FINAL_REPORT.md:4` | `free -h` shows **7.4 GiB RAM** + 8 GiB swap | Contradicted by local host | **CONTRADICTED** |
| Behavioral Evaluation | None claimed; explicitly listed as Limitation | `paper.tex` §6 | N/A | N/A | **VERIFIED** (properly scoped) |
