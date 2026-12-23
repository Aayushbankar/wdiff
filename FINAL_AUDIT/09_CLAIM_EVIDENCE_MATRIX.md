# Phase D — `09_CLAIM_EVIDENCE_MATRIX.md`

| ID | Claim | Source / Evidence | Status |
|---|---|---|---|
| **C1** | CPU-only SafeTensors/GGUF weight inspection & diffing without inference (`235+` tests) | `src/wdiff/`, `pytest tests/ -q` | **VERIFIED** |
| **C2** | RoPE deinterleaving recovers $\Delta F = 0.0, \cos = 1.0$ vs $\Delta F = 1.365\text{–}1.367$ without parity | `rope.py`, `test_rope_parity.py` (16 passed), `test_audit_fixes.py` | **VERIFIED** |
| **C3** | Synchronous tensor-level processing bounds `tracemalloc` peak heap to `188.3 MB` (`RssAnon` `441.6 MB`) on a `9.38 MB` tensor | `diff.py`, `phase_c_results.json` (`exp_10_7`) | **VERIFIED** |
| **C4** | Closed-form `rmt_signal_rank` is a heuristic RMT detector (non-uniform bulk scores, `0/300` Gaussian null, `40/40` FP on Laplace) | `rmt.py`, `phase_c_results.json` (`exp_10_1`, `exp_10_3`) | **VERIFIED** |
| **C5** | Empirical permutation calibration (`rmt_signal_rank_permutation`, $K=50$) controls FWER (`0/40` Gauss, `3/40` Laplace) and recovers `20/20` Rank-4+Laplace | `rmt.py:754`, `phase_c_results.json` (`exp_10_3`) | **VERIFIED** |
| **C6** | Empirical BBP phase transition for $r \in \{1,4,16\}$ matches onset above theoretical `0.1345` threshold | `phase_c_results.json` (`exp_10_2`) | **VERIFIED** |
| **C7** | Structural taxonomy achieves `30/30` (`100%`) accuracy on controlled `SmolLM2-360M` injections; $\Delta F$ triage achieves `recall@3 = 1.0` | `phase_c_results.json` (`exp_8_1`, `exp_10_6`) | **VERIFIED** |
| **C8** | Archived LFM3 (`17` Rank-1-Dom.), Qwen-Ablation (`5/1/3` on `n=9`), and Llama SFT (`74.8°` vs `27.0°` at `blk.14.attn_q`) observations | `benchmarks/lfm3_*.json`, `raw_results/*.json`, `/mnt/legion/wdiff_test/` | **ARCHIVED / PARTIALLY VERIFIED** |
| **C9** | 12-checkpoint inspect sweep (`360M–9.2B`, `20–25M/s`, all `POOR`) | `FINAL_REPORT.md` (`SmolLM2-360M` reproduced at `23.03s`, `219` outliers) | **UNREPRODUCED (except SmolLM2-360M)** |
| **C10** | Static unembedding projection reveals lexical associations without causal behavioral claims | `lens.py`, `benchmarks/lfm3_*.json` | **PARTIALLY VERIFIED (no behavioral eval)** |
