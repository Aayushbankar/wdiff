# `wdiff` Technical Verification & Benchmark Report (`v.04.02`)

> **Revision Notice:** This report supersedes the Dec 23 `v0.3.0` snapshot (`235 tests`, uncalibrated parameter counts, pre-audit RMT/taxonomy labels). All metrics below reflect package **`weight-diff` `0.4.0`** (`pyproject.toml`, `src/wdiff/__init__.py`) on revision branch **`v.04.02`** (branched from `main` @ `35e875e5`), verified against `FINAL_REVISION/TESTS/test_report.txt`, `FINAL_REVISION/EXPERIMENTS/corrected_results/corrected_suite_results.json`, `FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json`, and `FINAL_AUDIT/repro_logs/inspect_*.json`.

**Audit Date:** 2026-12-26  
**Host Hardware:** Intel Core i5-8350U (8 logical CPUs), 7.4 GiB RAM, 8.0 GiB swap, Linux  
**Runtime & Tests:** Python `3.11.16`, `numpy 2.4.6`, `scipy 1.17.1`, `safetensors 0.8.0`, `gguf 0.19.0` — **290 passed, 0 failed, 0 skipped, 9 warnings (`89.17s`)**; `ruff check` & `ruff format --check` clean (`FINAL_REVISION/TESTS/test_report.txt`).

---

## 1. Local Checkpoint Inventory (`Q4_K_M`, SHA-256 Verified)

Reproduced single-model `wdiff inspect --json` logs live in `FINAL_AUDIT/repro_logs/inspect_*.json` (`11/12` checkpoints on disk; `Llama-3.2-1B` absent from disk and retained only as an archived Dec 23 record). Earlier Dec 23 reports misstated `Llama-3.2-3B` parameters as `2.02B` (file size in GB) and `Qwen2.5-1.5B-Instruct` as `986M` / `339` tensors; exact reader counts are below:

| Model (`Q4_K_M`) | Status | Params | Tensors | Dead | Outlier Layers (>15.0) | % Outlier | Readiness Heuristic | Inspect Time |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `SmolLM2-360M-Instruct` | Reproduced | 361,821,120 | 290 | 0 | 219 | 75.5% | `POOR` (saturated)* | 13.49s |
| `Llama-3.2-1B-Instruct` | Archived | ~1.24B | 147 | 0 | 122 | 83.0% | `POOR` (saturated)* | 57.0s |
| `Qwen2.5-1.5B-Instruct` | Reproduced | 1,543,714,304 | 338 | 0 | 258 | 76.3% | `POOR` (saturated)* | 101.50s |
| `DeepSeek-R1-Distill-Qwen-1.5B` | Reproduced | 1,777,088,000 | 339 | 0 | 257 | 75.8% | `POOR` (saturated)* | 104.31s |
| `Qwen3.5-2B` | Reproduced | 1,942,653,248 | 335 | 28 | 218 | 65.1% | `POOR` (saturated)* | 39.85s |
| `Llama-3.2-3B-Instruct` | Reproduced | 3,212,749,888 | 255 | 0 | 197 | 77.3% | `POOR` (saturated)* | 242.92s |
| `Dolphin3.0-Llama3.2-3B` | Reproduced | 3,212,756,032 | 255 | 0 | 197 | 77.3% | `POOR` (saturated)* | 65.04s |
| `Hermes-3-Llama-3.2-3B` | Reproduced | 3,212,749,888 | 255 | 0 | 198 | 77.6% | `POOR` (saturated)* | 74.80s |
| `Phi-4-mini-instruct` | Reproduced | 3,836,021,856 | 196 | 0 | 163 | 83.2% | `POOR` (saturated)* | 77.13s |
| `Gemma-3-4B-it` | Reproduced | 3,880,099,328 | 444 | 0 | 323 | 72.7% | `POOR` (saturated)* | 102.27s |
| `Qwen3.5-4B` | Reproduced | 4,326,350,848 | 441 | 0 | 303 | 68.7% | `POOR` (saturated)* | 92.63s |
| `Qwen3.5-9B` | Reproduced | 9,197,093,888 | 442 | 1 | 313 | 70.8% | `POOR` (saturated)* | 206.90s |

*\*Heuristic Limitation:* Fixed count thresholding (`> 3` layers with Dettmers outlier score `> 15.0`) triggers `POOR` across **12/12** tested `Q4_K_M` checkpoints (`65.1%–83.2%` flagged layers) because 4-bit block discretization inflates MAD-normalized outlier scores. No `FP16`/`BF16` baseline runs were tested, so readiness labels are not calibrated for `Q4_K_M` checkpoints.

---

## 2. Real-Model Diffs & Cross-Checkpoint Alignment (`Q4_K_M`, No `FP16` Controls)

All five checkpoint pairs below are reproduced in `FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json` (`1291.78s` cumulative stage compute across 4 stages) and `corrected_suite_results.json` (`Llama-3.2-3B` 6-layer filtered runs):

| Pair | Lineage & Scope | Matched | Mean $\Delta F$ | Max $\Delta F$ | Min Cos | Structural Taxonomy (`sign_flip`, $K=50$, Sampled Layers) |
|---|---|---:|---:|---:|---:|---|
| `LFM3-1.7B` $\to$ `Uncensored-AD` | Same-lineage (`Q4_K_M`) | 287 | `0.042027` | `0.115392` | `0.993328` | `n=10`: `8` `Rank-1-Dominant Update` (`ffn_down`), `2` `No Detected Signal (Selected Null)` (`attn_q`) |
| `Qwen2.5-1.5B` $\to$ `Abliterated` | Same-lineage (`Q4_K_M`) | 338 | `0.047353` | `0.107289` | `0.994291` | `n=10`: `5` `Rank-1-Dominant Update` (`ffn_down`), `5` `No Detected Signal (Selected Null)` (`attn/gate`) |
| `Llama-3.2-3B` $\to$ `Dolphin3.0` | Same-lineage (`Q4_K_M`, 255 shallow archived; 6 filt. repro.) | 255 | `0.140937` *(filt. `0.158181`)* | `0.228`* | `0.974873` | `n=6`: `4` `Distributed Spectral Update`, `1` `Low-Rank-Dominant Update`, `1` `Rank-1-Dominant Update` |
| `Llama-3.2-3B` $\to$ `Hermes-3` | Same-lineage (`Q4_K_M`, 255 shallow archived; 6 filt. repro.) | 255 | `0.139867` *(filt. `0.155718`)* | `0.216`* | `0.977146` | `n=6`: `4` `Distributed Spectral Update`, `1` `Low-Rank-Dominant Update`, `1` `Rank-1-Dominant Update` |
| `Qwen2.5-1.5B-Instruct` vs. `R1-Distill` | **Unmatched-lineage cross-checkpoint** (`R1` from `Qwen2.5-Math-1.5B`, `339` tensors) | 338 | `1.104453` | `2.283956` | `0.055566` | `n=10`: `8` `Distributed Spectral Update`, `1` `Low-Rank-Dominant Update`, `1` `Rank-1-Dominant Update` |

*Notes:*
1. **Corrected Lineage & Metrics (`real_cross_domain_corrected.json`):** Switching from `entry_permutation` to `sign_flip` eliminated spurious `attn_q`/`attn_k`/`ffn_gate` ranks (`66–67 -> 0` in `LFM3`, `33–111 -> 0` in `Qwen2.5-Abl`). Using exact full-Frobenius $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ instead of top-16 truncated $E_1^{(16)}$ yields `E_1 = 22.37%–50.35%` ($r_s = 1.99\text{--}4.47$) on `LFM3` `blk.{11..15,23}.ffn_down` and `E_1 = 10.25%–55.54%` ($r_s = 1.80\text{--}9.76$) on `Qwen2.5-Abl` `ffn_down`.
2. **Unmatched Cross-Checkpoint Alignment (`qwen_triplet_alignment`):** Across `196` shared 2-D `blk.*` tensors between `Qwen2.5-1.5B-Instruct -> Abliterated` and `Qwen2.5-1.5B-Instruct -> R1-Distill`, all `196/196` layers report **`low_alignment`** ($\text{mean cos} = 0.018015$, $\max|\cos| = 0.066384$, `mean_pearson_corr = 0.018014`, `mean_spearman_corr = 0.012092`, `row_col_l1_discrepancy = 76.00–668.30`). Flattened Frobenius cosine does not measure subspace angles or establish causal independence, and `R1-Distill` is based on `Qwen/Qwen2.5-Math-1.5B` rather than `Qwen2.5-1.5B-Instruct`.
3. **`Llama-3.2-3B` Subspace Separation:** `Dolphin3.0` exhibits larger Grassmannian rotation at `blk.14.attn_q` ($\theta_{\max} = 74.80^\circ$, `sig_rank=56`, $E_1=0.0051$) than `Hermes-3` ($\theta_{\max} = 26.96^\circ$, `sig_rank=58`, $E_1=0.0066$).
4. **Static Logit Lens Caveat:** Static projections ($W_U u_1$) require explicit vocabulary alignment (`--tokenizer`) and carry $\pm u_1$ sign ambiguity; without a matching tokenizer or where energy is diffuse, token readouts are uninformative.

---

## 3. Controlled Synthetic Validation & Runtime Profile (`corrected_suite_results.json`)

- **Heteroscedastic & Heavy-Tailed Noise (`64x128`, 40 trials/regime, `K=50`, `alpha=0.05`):**
  - Closed-form `rmt_signal_rank`: `0/40` on `gauss_iid`, **`40/40`** false detections on `laplace_iid` and all 5 heteroscedastic regimes (`gauss_row_hetero`, `gauss_col_hetero`, `gauss_both_hetero`, `laplace_row_hetero`, `laplace_col_hetero`).
  - `entry_permutation`: `2/40` on `gauss_iid`, `0/40` on `laplace_iid`, and **`40/40`** false detections across all 5 heteroscedastic regimes.
  - Default **`sign_flip`**: `2/40` on `gauss_iid`, `1/40` on `laplace_iid`, and **`0/40–1/40`** across all 5 heteroscedastic regimes (`95% CP CI [0.0000, 0.0881]` to `[0.0006, 0.1316]`), while achieving `20/20` exact Rank-4+Laplace recovery (`95% CP CI [0.8316, 1.0]`).
- **`SmolLM2-360M` Controlled Injection & Triage (`default_rng(2026)`):**
  - 5-class synthetic suite: **`29/30`** (`96.67%`, `95% CP CI [0.8278, 0.9992]`; `1` `STOCHASTIC_NOISE` trial flagged `RANK1_ABLATION` at nominal $\alpha=0.05$), `mean_rank_error_5class = 0.0417`, $\max|\Delta\hat{F}-\Delta F| = 5.25\times 10^{-7}$.
  - 6-class synthetic suite (including `Distributed Spectral Update`): **`35/36`** (`97.22%`, `95% CP CI [0.8547, 0.9993]`).
  - 30-layer `ffn_down` shallow triage: `recall@3 = 1.0`, `recall@6 = 1.0`, `recall@12 = 1.0`.
- **RoPE Coordinate Parity (`default_rng(42)`):** Restores `attn_q` raw $\Delta F = 1.366248$ ($\cos = 0.066683$) to $\Delta F = 0.0$ ($\cos = 1.0$), and `attn_k` raw $\Delta F = 1.369732$ to $\Delta F = 0.0$.
- **Measured Runtime & Memory (`1536x8960` layer & `SmolLM2 blk.15.ffn_down`):**
  - `1536x8960` CPU timings: single full SVD `5.925s` (`302.2s` extrapolated for 51 full SVDs), `fast_randomized_svd(k=16)` `0.087s`, Lanczos `entry_permutation` ($K=50$) `31.58s`, Lanczos `sign_flip` ($K=50$) **`19.13s`**.
  - `SmolLM2` `blk.15.ffn_down` (`960x2560`, `9.38 MB` float32): `168.47 MB` `tracemalloc` peak heap, `474.22 MB` `RssAnon`, `13.69s`.
  - Filtered 6-tensor `Llama-3.2-3B` deep diffs: `268.37s` (`2590.43 MB` peak RAM) and `253.97s` (`2935.54 MB`). Full 339-tensor `1.5B` deep+lens CPU diff exceeds `>900s` (timeout).

---

## 4. Historical Bugs & Audit Corrections Ledger (Dec 23 $\to$ `v.04.02`)

| Historical Issue (Dec 23 / `35e875e5`) | Resolution Status (`v.04.02`) |
|---|---|
| `B1`: `.env` untracked | Preserved local secret file untouched outside package/git commits; excluded in `pyproject.toml` sdist. |
| `B3`: `inspect` `POOR` on all `Q4_K_M` models | Preserved heuristic logic without tuning cutoffs; documented universal `Q4_K_M` saturation defect (`12/12` `POOR`) in `inspect.py` & docs. |
| `B4`: Deep mode >900s timeout on full `1.5B` | Accelerated via 24-step Lanczos + 4-thread `sign_flip` (`19.13s` per `1536x8960` layer); explicitly disclose `>900s` full 339-tensor timeout & recommend `-f` filtering. |
| `B7`: 1-D bias tensors triggered Rank-1 badges | **Fixed** (`taxonomy.py` excludes `ndim == 1` from 2-D rank rules, verified by `test_classify_1d_tensor_excluded_from_rank`). |
| `E1` / `r_eff` top-16 truncation (`spectral.py`, `lens.py`) | **Fixed** — uses full Frobenius $\|\Delta W\|_F^2$ and full singular spectrum (`TestFullFrobeniusEnergyAndFullEffectiveRank`). |
| Heteroscedastic `entry_permutation` failure (`rmt.py`) | **Fixed** — default `null_method="sign_flip"` reduces `40/40` heteroscedastic FPs to `0–1/40`. |
| Misleading labels (`cut_distance`, `orthogonal`, provenance badges) | **Fixed** — renamed to `row_col_l1_discrepancy`, `low_alignment`, and structural heuristic labels. |
| Exploratory `8+4` behavioral probe (`behavioral_eval_results.json`) | **Excluded** — `qwen_r1_distill` CoT truncation at `256` tokens (`3/4` neutral prompts incomplete), `null` PPLs, `llama.cpp` lacking `lfm3`, `n=2` $r=0.0$. |

See [`FINAL_REVISION/AUDIT/IMPLEMENTATION_AUDIT.md`](../../FINAL_REVISION/AUDIT/IMPLEMENTATION_AUDIT.md), [`FINAL_REVISION/AUDIT/EXPERIMENT_VERIFICATION.md`](../../FINAL_REVISION/AUDIT/EXPERIMENT_VERIFICATION.md), and [`FINAL_REVISION/AUDIT/CHANGELOG.md`](../../FINAL_REVISION/AUDIT/CHANGELOG.md) for full details.
