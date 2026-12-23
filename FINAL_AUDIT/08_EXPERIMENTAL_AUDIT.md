# Phase C — `08_EXPERIMENTAL_AUDIT.md`

All Phase C experiments were executed via `FINAL_AUDIT/run_phase_c_experiments.py` on `fix/audit-and-validation` and saved to `FINAL_AUDIT/repro_logs/phase_c_results.json`.

1. **Exp 10.1 (Synthetic RMT Multi-Shape Null & QQ)**:
   - `128×256`, `256×256`, `256×512` ($\sigma=0.01$, 100 trials/shape): `0/100` each (`0/300` total, 95% CI `[0, 0.0362]` per shape).
   - Bulk score quantiles vs `Uniform(0, 1)`: `[0.1: 0.220, 0.25: 0.384, 0.5: 0.608, 0.75: 0.809, 0.9: 0.924]` (super-uniform / conservative under Gaussian null).
2. **Exp 10.2 (BBP Phase Transition, `128×256`, $\sigma=0.01$, unit-norm spikes, BBP $= 0.1345$)**:
   - $r=1$: `0.0` at `0.10`, `0.1` at `0.15`, `0.2` at `0.20`, `1.0` exact at `0.25+`.
   - $r=4$: `0.0` at `0.15`, `0.9` det at `0.20`, `1.0` det / `0.8` exact at `0.25`, `1.0` exact at `0.30+`.
   - $r=16$: `0.0` at `0.15`, `0.8` det at `0.20`, `1.0` det at `0.25+`, `1.0` exact at `0.40+`.
3. **Exp 10.3 (Permutation Calibration, $K=50$, `64×128`, $\alpha=0.05$)**:
   - Gaussian null: `0/40` FWER.
   - Laplace heavy-tailed null: closed-form `rmt_signal_rank` `40/40` FP (100% failure); `rmt_signal_rank_permutation` `3/40` FWER (`7.5%`).
   - Rank-4 + Laplace noise: `20/20` detection and `20/20` exact rank-4 recovery.
4. **Exp 8.1 & 10.6 (SmolLM2-360M Injection & Triage)**:
   - Injection: `30/30` (`100%`), `mean_rank_error = 0.0`, `max_df_error = 3.79e-7`.
   - Triage (`recall@k` over 30 `ffn_down` layers, 3 Rank-1 targets + 27 noise $\Delta F=0.005$): `recall@3 = 1.0`, `recall@6 = 1.0`, `recall@12 = 1.0`.
5. **Exp 10.7 (Memory Profile on `blk.15.ffn_down.weight`, `960×2560`, `9.38 MB`)**:
   - `tracemalloc` peak Python heap: `188.28 MB`; `RssAnon`: `441.56 MB`; duration: `12.76s`.
