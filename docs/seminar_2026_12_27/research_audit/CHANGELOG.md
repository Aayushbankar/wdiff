# Audit Changelog (Step 1: Paper & Figure Reconstruction)

- **Branch / Scope**: Executed on working tree without modifying `src/wdiff/` or original `paper.md` / raw JSONs (code refactoring deferred to Step 2 on a dedicated branch post-registration).
- **Updated `docs/seminar_2026_12_27/paper/generate_figures.py`**:
  - `fig2_rmt_bbp`: Replaced synthetic placeholder curve with measured `rmt_signal_rank` BBP transition (`0.0004–0.0050`, 10 trials/point) and $N=100$ pure-noise FPR (`0/100`, 95% Clopper–Pearson CI `[0, 0.0362]`).
  - `fig4_ladder_taxonomy`: Corrected Qwen Ablation filtered counts to `[0, 1, 5, 0, 3]` per `/mnt/legion/wdiff_test/diff_qwen_ablation_filtered.json`.
  - `fig5_lens_rope`: Corrected LFM3 `blk.11–13` token poles to match `benchmarks/lfm3_base_vs_uncensored_diff.json` (`+u1 · W_U` vs `-u1 · W_U`).
- **Reconstructed `docs/seminar_2026_12_27/paper/paper.tex` → `paper.pdf` (8 A4 pages)**:
  - Simplified Abstract (~160 words) + `Keywords:` line per faculty feedback.
  - Unified all equations (Eq. 1–5) into Section 3 (*Problem Description and Mathematical Formulations*), including $\Delta F$, cosine similarity, stable rank, RoPE permutation, MP+TW edge, Grassmannian/L2-normalized overlap fidelity, and logit lens.
  - Added explicit 5-point experimental roadmap in Section 4 (*Empirical Evaluation*).
  - Corrected all `ISS-01` through `ISS-09` discrepancies (6 taxonomy badges, synchronous `_run_paired_buffer` & full SVD in `rmt_signal_rank`, $\Delta W = W_A - W_B$ sign & SVD sign ambiguity, removal of unimplemented Chiani claim, `7.4 GiB RAM` hardware spec, quantized-checkpoint forensics framing, and all 13 references).
