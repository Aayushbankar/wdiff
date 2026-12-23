# Phase 7 — Correction Plan

**Selected Strategy:** Scientific & Paper Alignment + Targeted Reproducibility Additions (no risky core-engine refactor before seminar deadline; preserve `wdiff v0.3.0` behavior accurately, fix all mathematical/empirical/citation contradictions, and expand fast synthetic & cached-checkpoint verification on a dedicated Git branch).

## 1. Mandatory Scientific Corrections

| Issue ID | Current Problem | Proposed Action | Files Affected | Validation Method | Risk |
|---|---|---|---|---|---|
| **ISS-01** | Paper claims $2T$ heap via depth-2 `PipelinedRingBuffer` and randomized SVD ($k=16$) only. Code runs synchronously in `diff.py`, allocates `diff_matrix` + `float64` casts ($\ge 3T$), and runs full `np.linalg.svd` inside `rmt_signal_rank`. | **Claim reduction & exact specification**: Accurately describe `PipelinedRingBuffer` as defining the streaming abstraction while `_run_paired_buffer` executes synchronously with $\ge 3T$ deep-mode heap; explicitly state `rmt_signal_rank` computes full SVD for exact spectrum p-values while `fast_randomized_svd` ($k=16$) supplies top-$k$ vectors/energies. | `paper.tex` | Code inspection against `diff.py`, `spectral.py`, `rmt.py` | Low |
| **ISS-02** | Paper Eq. (1) states $\Delta W = W_B - W_A$, whereas `diff.py:614` computes `tensor_a - tensor_b` ($W_A - W_B$); `lfm3_base_vs_uncensored_diff.json` had `blk.12-13` refusal tokens in `positive_concepts` (+), flipped in `paper.md`/`fig5`. | Align Eq. (1) to $\Delta W = W_A - W_B$ (or document sign convention explicitly), state SVD sign ambiguity ($\pm u_1$) as a formal limitation/property, and report the exact `lfm3_base_vs_uncensored_diff.json` poles (`positive_concepts` vs `negative_concepts`) without silent flipping. | `paper.tex`, `generate_figures.py` | Cross-check against `diff.py:614` and `lfm3_base_vs_uncensored_diff.json` | Low |
| **ISS-03** | Paper claims Chiani (2014) TW approximation and small-SV testing (`Small-SV Signal`). Neither is called in `diff.py`/`rmt_signal_rank` (uses linear bulk `1-s/edge` + asymptotic tail). | **Mathematical correction**: Replace Chiani claim with the exact implemented bulk linear/asymptotic-tail $p$-value formulation; move `analyze_small_singulars` to *Implemented Library Extension / Future Pipeline Integration*. | `paper.tex` | Cross-check against `rmt.py:279,292,520` | Low |
| **ISS-04** | Paper Eq. (4) shows trace-1 density-matrix Uhlmann fidelity, whereas `quantum_fidelity` normalizes SVs by L2 norm. | Update Eq. (4) to match the exact L2-normalized singular-value overlap fidelity implemented in `spectral.py:217`. | `paper.tex` | Cross-check against `spectral.py:217` | Low |
| **ISS-05** | Paper claims 7 taxonomy badges (`Small-SV Signal`). `TaxonomyBadge` has 6 enums. | Update Table 2 and text to **6** forensic badges matching `taxonomy.py:12-18`. | `paper.tex`, `generate_figures.py` | Cross-check against `taxonomy.py` | Low |
| **ISS-06** | Paper/Fig 3b claims Qwen Ablation filtered has `6 Full-Rank, 3 Unmodified`. Raw JSON has `5 Full-Rank, 1 Low-Rank Adapter, 3 Unmodified`. | Fix numbers and `fig4_ladder_taxonomy` data array to `[0, 1, 5, 0, 3]`. | `paper.tex`, `generate_figures.py` | Verify against `/mnt/legion/wdiff_test/diff_qwen_ablation_filtered.json` | Low |
| **ISS-07** | Missing raw JSONs for 12-model inspect sweep & `Qwen→R1`; LFM3/Qwen-Abliterated checkpoints missing on disk. | Label LFM3 & Qwen-Abliterated as *archived historical runs*; re-run `Qwen→R1` shallow+filtered diff and `inspect` on cached `/mnt/legion/models/` to archive reproducible raw JSONs (or scope table to verified archived/reproduced runs). | `paper.tex`, `research_audit/REPRODUCIBILITY_REPORT.md` | Fresh JSON outputs + SHA-256 checksums | Low |
| **ISS-08** | `FINAL_REPORT.md` claims `64 GB RAM`; actual host has `7.4 GiB RAM`. | Correct hardware specification in `paper.tex` to `Intel Core i5-8350U (8 logical CPUs), 7.4 GiB RAM, 8.0 GiB swap, Linux`. | `paper.tex` | Verified via `lscpu` and `free -h` | Low |
| **ISS-09** | Wrong author initials for `[2]`, `[5]`, `[6]`; missing Halko et al. (2011), Marčenko–Pastur (1967), Benjamini–Hochberg (1995). | Fix author initials (`O. Hajizadeh`, `G. Raghavan`, `M. Xia`), add missing foundational references, and ensure 100% of `\bibitem` entries are cited in body text. | `paper.tex` | Literature audit & `xelatex` zero-warning check | Low |

## 2. Experimental Additions (Fast, High-Value, Zero Risk)

| Item | Action | Estimated Runtime | Purpose |
|---|---|---|---|
| **EXP-01** | Expand synthetic RMT calibration to $N=100$ pure-noise trials (compute exact 95% Clopper–Pearson CI) + BBP sweep. | `< 5 seconds` | Replaces weak $N=20$ CI (`[0, 0.168]`) with tight statistical bounds. |
| **EXP-02** | Re-run `wdiff inspect` on a representative subset of cached `/mnt/legion/models/` (or all 11 present) and save raw JSONs in `research_audit/repro_logs/`. | `~15–20 min` (optional; or 360M–3B subset in `~5 min`) | Provides archived raw JSON evidence for inspect throughput & `POOR` threshold finding. |
| **EXP-03** | Reframe Q4_K_M 5-pair comparison as *quantized-checkpoint forensics* (explicitly noting shared/independent quantization noise cannot be separated without FP16 baselines). | `0 seconds` (editorial) | Eliminates overclaim of "isolating fine-tuning from quantization". |

## 3. Editorial & Paper Reconstruction (Phase 9)

- Reconstruct `paper.tex` on a dedicated Git branch (`audit/scientific-corrections`), preserving original `paper.md` and original raw JSONs.
- Maintain clean NeurIPS-style 8-page layout, fixed figures, and candid Limitations.
- Follow with **Phase 10**: Independent blind jury review (`FINAL_REVIEW.md`).
