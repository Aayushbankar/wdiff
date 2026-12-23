# Phase 5 — Claim-to-Evidence Matrix

| Section | Exact Claim | Code Location | Experimental Evidence | Status | Required Correction |
|---|---|---|---|---|---|
| Abstract / §3.1 | Heap scales as $2\times$ largest tensor ($\approx 1.1$ GB) via depth-2 ring buffer | `diff.py:486`, `ring_buffer.py:29` | `diff.py` does not call `buffer.run()` and allocates `diff_matrix` + `float64` + full SVD | **CONTRADICTED** | Either wire streaming/avoid full SVD or state true $\ge 3T$ deep-mode heap |
| §3.1 | $\Delta W = W_B - W_A$ | `diff.py:614` | `diff.py:614` computes `tensor_a - tensor_b` ($W_A - W_B$) | **CONTRADICTED** | Fix sign in `diff.py` or state $W_A - W_B$ |
| §3.3 | Randomized SVD ($k=16$) + Chiani TW $p$-values + small-SV testing | `spectral.py:317`, `rmt.py:251,279,520` | `rmt_signal_rank` runs full `np.linalg.svd`; uses linear bulk $1-s/\lambda_+$; small-SV not called | **CONTRADICTED** | Document full SVD in RMT, remove Chiani/small-SV claims or implement them |
| §3.4 / Table 2 | 7 forensic badges including `Small-SV Signal` | `taxonomy.py:12-18` | `TaxonomyBadge` has only 6 enum values | **CONTRADICTED** | State 6 badges in `TaxonomyBadge` |
| §3.4 | Uhlmann fidelity $\mathcal{F}(\rho_A, \rho_B)$ | `spectral.py:217` | `quantum_fidelity` normalizes singular values by L2 norm, not trace-1 density matrices $\sigma_i^2$ | **PARTIALLY VERIFIED** | Clarify exact formula computed (`quantum_fidelity` on L2-normalized SVs) |
| §5.1 / Fig. 5a | LFM3 `blk.11-13` suppressed refusal tokens (`unfortunately, prohibited, impossible`) | `lens.py:224`, `diff.py:614` | `lfm3_base_vs_uncensored_diff.json` has those tokens in `positive_concepts` for `blk.12-13` | **CONTRADICTED** | Acknowledge SVD sign ambiguity & `W_A - W_B` convention; report raw poles accurately |
| §5.2 / Fig. 3b | Qwen Ablation filtered: 6 Full-Rank, 3 Unmodified | `diff_qwen_ablation_filtered.json` | Raw JSON shows **5 Full-Rank, 1 Low-Rank Adapter, 3 Unmodified** | **CONTRADICTED** | Fix counts to 5 Full-Rank, 1 Low-Rank, 3 Unmodified |
| §5.3 / Fig. 4 | Dolphin vs Hermes: $\Delta F=0.141$ vs $0.140$; $\theta_{\max}=74.8^\circ$ vs $27.0^\circ$ | `diff.py`, `spectral.py` | Verified in `raw_results/diff_llama_*` JSONs | **VERIFIED** | None |
| §5.5 / Table 4 | 12-checkpoint inspect sweep (20–25M/s, all POOR) | `inspect.py` | No raw inspect JSONs in repo; `FINAL_REPORT.md` only | **UNVERIFIED** | Re-run/archive raw inspect JSONs or mark as unarchived logs |
| §5.5 / Fig. 2b | Synthetic RMT: 100% recovery ($r\in\{0,1,4,16\}$), 0/20 FPR | `rmt.py:231` | Reproduced in audit (`0/20` FPR; exact recovery) | **VERIFIED** | Add Clopper–Pearson 95% CI $[0, 0.168]$ for $N=20$ |
| §5 | Hardware: 64 GB RAM | `FINAL_REPORT.md:4` | `free -h` on local host shows 7.4 GiB physical RAM | **CONTRADICTED** | Verify which host ran tests or correct to 7.4 GiB RAM |
