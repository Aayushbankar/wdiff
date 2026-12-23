# Phase A — `VERSION_RECONCILIATION.md`

| Discrepancy | Old Version (`paper.md` / `FINAL_REPORT.md`) | Newer Version (`paper(3).pdf`) | Status & Evidence |
|---|---|---|---|
| Synthetic RMT BBP transition scale | `≈ 0.10` with 5 trials/shape | `≈ 0.001` (`0.0008–0.0012`) with 10 trials/scale on `256×256` ($\sigma=0.01$) | **RESOLVED**: Old `0.10` was not traced to `rmt_signal_rank`; fresh `rmt_signal_rank` runs with `rng=42` (`A@B*sc`, `A,B~N(0,1)`) confirm transition between `0.0008` and `0.0012` (since $\sigma_1(AB)\approx 256$ so `0.0012*256 ≈ 0.31 ≈ s_+ = 0.32`). |
| Hardware RAM | `64 GB RAM` (`FINAL_REPORT.md:4`) | `7.4 GiB RAM` (`free -h`) | **RESOLVED**: User confirmed `64 GB` was a typo; host has `7.4 GiB` physical RAM + `8.0 GiB` swap. |
| `Qwen2.5-1.5B` parameter count | `986M` (`75.8%` outlier) | `1.54B` (`76.0%` outlier) | **RESOLVED**: `GGUFReader` verified `1,543,714,304` params across `338` tensors (`257/338 = 76.04%`). `986M` was file size in bytes (`986,048,768`). |
| `Llama-3.2-3B` / `Dolphin3.0` / `Hermes-3` identical `2.02B` & `163` (`63.9%`) outliers | Same across versions | Same | **UNRECONCILED (ARCHIVED LOG)**: All three share the exact Llama-3.2-3B architecture (`255` tensors); `FINAL_REPORT.md` is an archived log without raw inspect JSONs. |
| Taxonomy badge count | `7` badges (incl. `Small-SV Signal`) | `6` structural categories | **RESOLVED**: `TaxonomyBadge` (`taxonomy.py:12-18`) has 6 enum values; `Small-SV Signal` is not in `TaxonomyBadge`. |
| `Qwen` abliteration filtered split | `6 Full-Rank, 3 Unmodified` | `5 Distributed, 1 Low-Rank, 3 Unmodified` (`n=9`) | **RESOLVED**: Verified directly from `/mnt/legion/wdiff_test/diff_qwen_ablation_filtered.json`. |
