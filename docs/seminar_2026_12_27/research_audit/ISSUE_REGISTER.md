# Issue Register & Open Questions (Phase 6)

| ID | Category | Summary | Evidence |
|---|---|---|---|
| **ISS-01** | Implementation / Memory | `diff.py` does not call `PipelinedRingBuffer.run()`, allocates `diff_matrix` alongside `tensor_a, tensor_b`, and runs 2–3 full `np.linalg.svd` calls in `rmt_signal_rank`. | `diff.py:486,614`, `rmt.py:87,146,251` |
| **ISS-02** | Math / Sign | `diff.py:614` computes `tensor_a - tensor_b` ($W_A - W_B$), opposite to Eq. (1) ($W_B - W_A$); `lfm3_base_vs_uncensored_diff.json` had `blk.12-13` refusal tokens in `positive_concepts`, flipped in `paper.md`/`fig5`. | `diff.py:614`, `BENCHMARK_REPORT.md:48-50` |
| **ISS-03** | Math / RMT | `rmt.py` does not implement Chiani (2014) and uses linear `1 - s/edge` for bulk p-values; `analyze_small_singulars` is never called by `diff.py`. | `rmt.py:279,292,520` |
| **ISS-04** | Math / Geometry | `quantum_fidelity` normalizes SVs by L2 norm rather than trace-1 density matrices ($\sigma_i^2$). | `spectral.py:217` |
| **ISS-05** | Taxonomy | `TaxonomyBadge` has 6 badges, not 7 (`Small-SV Signal` is missing). | `taxonomy.py:12-18` |
| **ISS-06** | Data Integrity | `diff_qwen_ablation_filtered.json` has 5 Full-Rank, 1 LoRA, 3 Unmodified (not 6 Full-Rank, 3 Unmodified). | `/mnt/legion/wdiff_test/diff_qwen_ablation_filtered.json` |
| **ISS-07** | Reproducibility | Missing raw JSONs for 12-model inspect sweep, Qwen→R1 diff, and missing LFM3/Qwen-Abliterated checkpoints on disk. | `ls /mnt/legion/models/`, `/mnt/legion/wdiff_test/` |
| **ISS-08** | Hardware Claim | `FINAL_REPORT.md` claims `64 GB RAM`, while this machine has `7.4 GiB RAM`. | `free -h`, `FINAL_REPORT.md:4` |
| **ISS-09** | Citations | Wrong first-author initials for `[2]` (`S.` vs `O.`), `[5]` (`K.` vs `G.`), `[6]` (`X.` vs `M.`); missing Halko et al. (2011), Marčenko–Pastur (1967), Benjamini–Hochberg (1995). | `paper.tex`, `LITERATURE_AUDIT.md` |
