# WeightDiff (`wdiff`) — Experiment Verification & Audit Log

**Branch:** `v.04.02` (revision from `main` @ `35e875e5`)  
**Verification Date:** 2026-12-26  
**Code & Test Gate:** `ruff format --check src/ tests/` (exit 0), `ruff check src/ tests/` (exit 0), `pytest tests/ -v --tb=short` -> **290 passed, 0 failed, 0 skipped, 9 warnings in 89.17s** (see `FINAL_REVISION/TESTS/test_report.txt`).

---

## 1. Hardware, Runtime Environment, and Checkpoints

- **Host Hardware (verified via `lscpu`, `free -h`):** Intel Core i5-8350U @ 1.70 GHz (8 logical CPUs, 2 threads/core), 7.4 GiB physical RAM + 8.0 GiB swap, Linux.
- **Python Environment (`.venv/bin/python`):** Python `3.11.16`, `numpy 2.4.6`, `scipy 1.17.1`, `safetensors 0.8.0`, `gguf` (installed in `.venv`), `matplotlib 3.11.2`.
- **SHA-256 Verified Checkpoints (`FINAL_REVISION/EXPERIMENTS/corrected_results/stage_sha256.json` & `FINAL_AUDIT/repro_logs/real_models_summary.json`):**

| Model Label | File | Size (Bytes) | Tensors | SHA-256 |
|---|---|---:|---:|---|
| `SmolLM2-360M` | `SmolLM2-360M-Instruct-Q4_K_M.gguf` | 270,590,880 | 290 | `2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2` |
| `Qwen2.5-1.5B` | `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` | 986,048,768 | 338 | `1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370` |
| `Qwen2.5-1.5B-Abl` | `Qwen2.5-1.5B-Uncensored-Abliterated-Q4_K_M.gguf` | 986,048,160 | 338 | `a06de3b86dfc8fba3e4d5bfa463bfbc3650a8893ad132f3504613c0d314877cd` |
| `R1-Distill-1.5B` | `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf` | 1,117,321,312 | 339 | `f3bdf9cf31dee4b57ae4e455a1cb0d01b5c2c1b50d72d3112141c195506c2840` |
| `LFM3-1.7B` | `LFM3-1.7B-Q4_K_M.gguf` | 1,099,627,808 | 287* | `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4` |
| `LFM3-1.7B-Unc` | `LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf` | 1,132,208,000 | 287* | `b22df65673b54ed326f18f74826d76f3b65dadc237ffd6306cd52be04544827d` |
| `Llama-3.2-3B` | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | 2,019,377,696 | 255 | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` |
| `Dolphin3.0-3B` | `Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf` | 2,019,382,400 | 255 | `5d6d02eeefa1ab5dbf23f97afdf5c2c95ad3d946dc3b6e9ab72e6c1637d54177` |
| `Hermes-3-3B` | `Hermes-3-Llama-3.2-3B-Q4_K_M.gguf` | 2,019,374,176 | 255 | `2e220a14ba4328fee38cf36c2c068261560f999fadb5725ce5c6d977cb5126b5` |
| `Qwen3.5-2B` | `Qwen_Qwen3.5-2B-Q4_K_M.gguf` | 1,396,198,496 | 335 | `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8` |
| `Phi-4-mini` | `Phi-4-mini-instruct-Q4_K_M.gguf` | 2,491,874,272 | 196 | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` |
| `Gemma-3-4B` | `google_gemma-3-4b-it-Q4_K_M.gguf` | 2,489,758,112 | 444 | `4996030242583a40aa151ff93f49ed787ac8c25e4120c3ae4588b2e2a7d1ae94` |
| `Qwen3.5-4B` | `Qwen_Qwen3.5-4B-Q4_K_M.gguf` | 3,013,027,808 | 441 | `13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983` |
| `Qwen3.5-9B` | `Qwen_Qwen3.5-9B-Q4_K_M.gguf` | 6,169,341,984 | 442 | `d784ce9eda1a5a7b51e8f705a9e6310844bf4f173654d115823c775fdea56d43` |

*\*287 matched tensor pairs verified in `real_cross_domain_corrected.json` (`only_in_a_count=0`, `only_in_b_count=0`). `Llama-3.2-1B` (`147` tensors, `1.24B` params) is absent from disk and remains historical/archived only.*

---

## 2. Script, Seed, and Configuration Matrix

| Suite / Artifact | Runner Script | Primary Seeds & Parameters | Output Log / JSON | Wall Time |
|---|---|---|---|---:|
| Corrected Verification Suite | `FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py` | Null/het: `default_rng(7)`, `40` trials/regime (`64x128`), `K=50`, `alpha=0.05`; Multi-shape Gauss: `default_rng(123)`, `50` trials/shape; SmolLM2 5/6-class + triage: `default_rng(2026)`; RoPE: `default_rng(42)` | `FINAL_REVISION/EXPERIMENTS/corrected_results/corrected_suite_results.json` (`corrected_suite.log`) | `805.46s` |
| Real-Model Cross-Domain Suite | `scripts/run_real_model_experiments.py` | `sign_flip` single-step max-SV test (`K=50`, `alpha=0.05`, `random_state=42`); 10 deep layers/pair; 196 `blk.*` 2-D layers (`row_col_l1_discrepancy`, `n_permutations=10` for `max(shape)<=1536`, `random_state=42`) | `FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json` (`real_cross_domain_corrected.log`) | `1291.78s` compute across 4 stages (`0.01s` cached merge) |
| Legacy Synthetic & BBP Suite | `FINAL_AUDIT/run_phase_c_experiments.py` | Closed-form Gaussian null: `default_rng(123)`, `100` trials/shape; BBP transition: `default_rng(42)`, `128x256`, `sigma=0.01`, `10` trials/scale (`r in {1,4,16}`) | `FINAL_AUDIT/repro_logs/phase_c_results.json` | — |
| Single-Model Q4\_K\_M Inspect | `FINAL_AUDIT/run_real_models.py` | `wdiff inspect --json` across 11 on-disk GGUFs (`outlier_score > 15.0`, `>3` layers $\to$ `POOR`) | `FINAL_AUDIT/repro_logs/inspect_*.json`, `real_models_summary.json` | `13.49s`–`242.92s`/model |
| Behavioral Exploratory Probe | `scripts/run_behavioral_eval.py` | `llama-server` (`max_tokens=256`, `temp=0.0`, `8` refusal + `4` neutral prompts); `llama-perplexity` (`-c 64`) | `FINAL_AUDIT/repro_logs/behavioral_eval_results.json` | `165.42s` (Inconclusive / Excluded) |
| Threshold & Config Reference | — | Exact source mapping of heuristic vs statistical thresholds | `FINAL_REVISION/EXPERIMENTS/configurations/thresholds_and_seeds.md` | — |

---

## 3. Controlled Verification Results (`corrected_suite_results.json`)

### 3.1 Single-Step Max-SV Randomization vs. `entry_permutation` vs. Closed-Form MP/TW
All 7 noise regimes (`64x128`, `40` trials/regime, `K=50`, `alpha=0.05`, `p_min = 1/51 ≈ 0.0196`, `default_rng(7)`):

| Noise Regime | Closed-Form MP/TW FP | `entry_permutation` FP | `entry_permutation` 95% CP CI | `entry_permutation` 95% Wilson CI | `sign_flip` (Default) FP | `sign_flip` 95% CP CI | `sign_flip` 95% Wilson CI |
|---|---:|---:|---|---|---:|---|---|
| `gauss_iid` | `0/40` | `2/40` | `[0.0061, 0.1692]` | `[0.0138, 0.1650]` | `2/40` | `[0.0061, 0.1692]` | `[0.0138, 0.1650]` |
| `laplace_iid` | **`40/40`** | `0/40` | `[0.0000, 0.0881]` | `[0.0000, 0.0876]` | `1/40` | `[0.0006, 0.1316]` | `[0.0044, 0.1288]` |
| `gauss_row_hetero` | **`40/40`** | **`40/40`** | `[0.9119, 1.0000]` | `[0.9124, 1.0000]` | `1/40` | `[0.0006, 0.1316]` | `[0.0044, 0.1288]` |
| `gauss_col_hetero` | **`40/40`** | **`40/40`** | `[0.9119, 1.0000]` | `[0.9124, 1.0000]` | `0/40` | `[0.0000, 0.0881]` | `[0.0000, 0.0876]` |
| `gauss_both_hetero` | **`40/40`** | **`40/40`** | `[0.9119, 1.0000]` | `[0.9124, 1.0000]` | `0/40` | `[0.0000, 0.0881]` | `[0.0000, 0.0876]` |
| `laplace_row_hetero` | **`40/40`** | **`40/40`** | `[0.9119, 1.0000]` | `[0.9124, 1.0000]` | `0/40` | `[0.0000, 0.0881]` | `[0.0000, 0.0876]` |
| `laplace_col_hetero` | **`40/40`** | **`40/40`** | `[0.9119, 1.0000]` | `[0.9124, 1.0000]` | `1/40` | `[0.0006, 0.1316]` | `[0.0044, 0.1288]` |

- **Rank-4 + Laplace Signal Recovery (`20` trials, `64x128`, `K=50`):** `entry_permutation = 20/20`, `sign_flip = 20/20` (95% CP CI `[0.8316, 1.0000]`, Wilson CI `[0.8389, 1.0000]`).
- **Multi-Shape i.i.d. Gaussian Null (`50` trials/shape at `128x256`, `256x256`, `256x512`, `default_rng(123)`):** Closed-form = `0/50` each (`0/150` pooled, CP `[0.0000, 0.0243]`, Wilson `[0.0000, 0.0250]`); `sign_flip` = `1/50` each (`3/150` pooled = `2.0%`, CP `[0.0041, 0.0573]`, Wilson `[0.0068, 0.0571]`).
- **Legacy Closed-Form Null & BBP Curve (`phase_c_results.json`):** Closed-form Gaussian i.i.d. `0/300` (`100` trials/shape, CP `[0.0000, 0.0122]`); BBP phase transition on `128x256` (`sigma=0.01`, `bbp_unit_threshold=0.1345`) initiates detection at `0.15` (`r=1`: `0.1`) and `0.20` (`r=4`: `0.9`, `r=16`: `0.8`), reaching `1.0` at `0.25` for all three ranks.

### 3.2 Controlled Synthetic Injection & Layer Triage on `SmolLM2-360M-Instruct-Q4_K_M`
Evaluated across 6 layers (`blk.{1,15,28}.{attn_q,ffn_down}`, `default_rng(2026)`):
- **5-Class Suite (`30` cases):** **`29/30` (`96.67%`, 95% CP CI `[0.8278, 0.9992]`, Wilson CI `[0.8333, 0.9941]`)** — **NOT `30/30`**. Confusion: `RANK1_ABLATION` `6/6`, `LOW_RANK_ADAPTER` `6/6`, `SPARSE_UPDATE` `6/6`, `UNMODIFIED` `6/6`, `STOCHASTIC_NOISE` `5/6` (`1` trial misclassified as `RANK1_ABLATION`, consistent with nominal $\alpha=0.05$ randomization false positive). `mean_rank_error_5class = 0.0417`, `max_df_error = 5.250e-7`.
- **6-Class Suite (`36` cases, adding `FULL_RANK_CPT` / `Distributed Spectral Update`):** **`35/36` (`97.22%`, 95% CP CI `[0.8547, 0.9993]`, Wilson CI `[0.8583, 0.9951]`)**, `FULL_RANK_CPT` `6/6`, with the same single `STOCHASTIC_NOISE->RANK1_ABLATION` error.
- **30-Layer `ffn_down` Shallow Triage (3 Rank-1 targets + 27 noise at $\Delta F = 0.005$):** `recall@3 = 1.0`, `recall@6 = 1.0`, `recall@12 = 1.0`.

### 3.3 RoPE Coordinate Parity, CPU Latency, and Memory Footprint
- **RoPE Parity (`default_rng(42)`):** `attn_q` raw $\Delta F = 1.366248$ ($\cos = 0.066683$) $\to$ fixed $\Delta F = 0.0$ ($\cos = 1.000000$); `attn_k` raw $\Delta F = 1.369732$ $\to$ fixed $\Delta F = 0.0$.
- **Single-Layer SVD vs. Lanczos Timing (`Qwen2.5 blk.0.ffn_down`, `1536x8960`):**
  - Single full `np.linalg.svd`: `5.925s` (extrapolated 50 nulls + 1 obs = `302.2s`).
  - `fast_randomized_svd(k=16)`: `0.087s`.
  - End-to-end Lanczos `entry_permutation` (`K=50`): `31.58s` (`signal_rank = 2`).
  - End-to-end Lanczos `sign_flip` (`K=50`): **`19.13s`** (`signal_rank = 1`; **`15.8×` faster** than extrapolated full-SVD nulls).
- **Single-Tensor Memory Profile (`SmolLM2 blk.15.ffn_down`, `960x2560`, `9.38 MB` float32):** `tracemalloc` peak heap = `168.47 MB`, `RssAnon` = `474.22 MB`, duration = `13.69s`.

### 3.4 `Llama-3.2-3B` Filtered 6-Layer Deep+Lens Diffs (`corrected_suite_results.json`)
Comparing `Llama-3.2-3B-Instruct` against `Dolphin3.0` (`wall_s = 268.37s`, `peak_ram_mb = 2590.43 MB`, filtered `mean_frobenius = 0.158181`) and `Hermes-3` (`wall_s = 253.97s`, `peak_ram_mb = 2935.54 MB`, filtered `mean_frobenius = 0.155718`):
- **Dolphin3.0 (`6` layers):** `blk.0.attn_q` (`sig_rank=7`, `r_s=20.69`, `r_eff=1015.86`, `E1=0.0483`, `θ_max=8.89°`, `Low-Rank-Dominant Update`), `blk.14.ffn_down` (`sig_rank=1`, `r_s=608.12`, `r_eff=2351.39`, `E1=0.0016`, `θ_max=23.85°`, `Rank-1-Dominant Update`), and 4 `Distributed Spectral Update` layers (`blk.14.attn_q` `θ_max = 74.80°`, `sig_rank=56`, `E1=0.0051`).
- **Hermes-3 (`6` layers):** `blk.0.attn_q` (`sig_rank=7`, `r_s=19.77`, `r_eff=988.83`, `E1=0.0506`, `θ_max=9.65°`, `Low-Rank-Dominant Update`), `blk.14.ffn_down` (`sig_rank=1`, `r_s=561.01`, `r_eff=2348.90`, `E1=0.0018`, `θ_max=25.47°`, `Rank-1-Dominant Update`), and 4 `Distributed Spectral Update` layers (`blk.14.attn_q` `θ_max = 26.96°`, `sig_rank=58`, `E1=0.0066`).
- **Archived 255-tensor shallow baselines (`raw_results/`):** `Dolphin3.0` mean $\Delta F = 0.140937$ (min cos `0.974873`), `Hermes-3` mean $\Delta F = 0.139867$ (min cos `0.977146`).

---

## 4. Real Multi-Billion Q4\_K\_M Cross-Domain Suite (`real_cross_domain_corrected.json`)

All 4 pipeline stages (`qwen_ablation`, `qwen_distillation`, `lfm3_ablation`, `triplet`) and final `merge` completed with exit code 0 (`FINAL_REVISION/EXPERIMENTS/logs/real_cross_domain_corrected.log`). Because `merge` loaded the 4 cached `stage_*.json` artifacts, JSON `total_wall_s = 0.01s` (`peak_ram_mb = 137.46 MB`), while actual stage wall times sum to **`1291.78s`** (`350.92 + 203.03 + 563.83 + 174.00`).

### 4.1 Pair Summaries & Pre-Fix vs. Post-Fix Comparison

| Comparison Pair | Lineage & Matched Tensors | Wall Time | Mean $\Delta F$ | Max $\Delta F$ | Min Cos | Pre-Fix Taxonomy (`entry_perm`) | Corrected Taxonomy (`sign_flip`, $K=50$) |
|---|---|---:|---:|---:|---:|---|---|
| `qwen_ablation` (`Qwen2.5-1.5B-Instruct -> Abliterated`) | **Same-base** (`338/338`) | `350.92s` | `0.047353` | `0.107289` | `0.994291` | `6` Low-Rank, `4` Full-Rank (false `attn` ranks `33–111`) | **`5` Rank-1-Dom. (`ffn_down`), `5` No Detected Signal (`attn/gate`)** |
| `qwen_distillation` (`Qwen2.5-1.5B-Instruct` vs `R1-Distill`) | **Cross-checkpoint** (`338` matched; `R1` has `339` incl. `output.weight`; distilled from `Qwen2.5-Math-1.5B`) | `203.03s` | `1.104453` | `2.283956` | `0.055566` | `9` Full-Rank, `1` Low-Rank | **`8` Distributed Spectral, `1` Low-Rank-Dom., `1` Rank-1-Dom.** |
| `lfm3_ablation` (`LFM3-1.7B -> Uncensored-AD`) | **Same-base** (`287/287`) | `563.83s` | `0.042027` | `0.115392` | `0.993328` | `6` Low-Rank, `4` Full-Rank (false `attn` ranks `66–67`) | **`8` Rank-1-Dom. (`ffn_down`), `2` No Detected Signal (`attn_q`)** |

### 4.2 Verified Corrected Per-Layer Metrics (Selected Key Layers)

- **`qwen_ablation` (`ffn_down` vs `attn/gate`):**
  - `blk.0.ffn_down`: $\Delta F = 0.0345$, `sig_rank=1`, $r_s = 1.80$, $r_{\mathrm{eff}} = 49.22$, full $E_1 = 55.54\%$ (vs pre-fix truncated $98.43\%$), `Rank-1-Dominant Update`.
  - `blk.27.ffn_down`: $\Delta F = 0.0368$, `sig_rank=1`, $r_s = 1.92$, $r_{\mathrm{eff}} = 61.79$, full $E_1 = 52.12\%$ (vs pre-fix $96.39\%$), `Rank-1-Dominant Update`.
  - `blk.{7,14,21}.ffn_down`: $\Delta F = 0.0802\text{--}0.0838$, `sig_rank=1`, $r_s = 7.35\text{--}9.76$, $r_{\mathrm{eff}} = 748.5\text{--}921.3$, full $E_1 = 10.25\%\text{--}13.60\%$ (vs pre-fix `sig_rank = 2–3`, $E_1^{(16)} = 84.06\%\text{--}85.85\%$), `Rank-1-Dominant Update`.
  - `blk.{0,14,27}.attn_q`, `blk.14.attn_k`, `blk.14.ffn_gate`: **all drop to `sig_rank = 0`** (`No Detected Signal (Selected Null)`), confirming that pre-fix ranks (`62, 81, 68, 33, 111`) were heteroscedastic `entry_permutation` artifacts.
- **`lfm3_ablation` (`8` `ffn_down` + `2` `attn_q`):**
  - `blk.{11,12,13,14,15,23}.ffn_down`: $\Delta F = 0.0616\text{--}0.1077$, `sig_rank=1`, $r_s = 1.99\text{--}4.47$, $r_{\mathrm{eff}} = 81.66\text{--}560.76$, full $E_1 = 22.37\%\text{--}50.35\%$ (vs pre-fix `sig_rank = 2–4`, $E_1^{(16)} = 94.17\%\text{--}97.96\%$), `Rank-1-Dominant Update`.
  - `blk.0.ffn_down` & `blk.6.ffn_down`: `sig_rank=1`, $r_s = 133.54, 138.55$, full $E_1 = 0.75\%, 0.72\%$, `Rank-1-Dominant Update`.
  - `blk.2.attn_q` & `blk.12.attn_q`: **both drop to `sig_rank = 0`** (`No Detected Signal (Selected Null)`), eliminating pre-fix false ranks `66` and `67`.
- **`qwen_distillation` (Cross-Checkpoint):**
  - `blk.0.attn_q`: `sig_rank=9`, $r_s=10.08$, $r_{\mathrm{eff}}=269.39$, $E_1 = 9.92\%$, `Low-Rank-Dominant Update`.
  - `blk.7.ffn_down`: `sig_rank=1`, $r_s=362.35$, $r_{\mathrm{eff}}=1352.67$, $E_1 = 0.28\%$, `Rank-1-Dominant Update`.
  - Remaining `8` layers: `sig_rank = 2–58`, $r_s = 57.67\text{--}409.92$, $r_{\mathrm{eff}} = 169.47\text{--}1350.50$, full $E_1 = 0.24\%\text{--}1.73\%$, `Distributed Spectral Update`.
- **196-Layer Cross-Checkpoint Frobenius Cosine Alignment (`qwen_triplet_alignment`, `174.00s`):**
  - `n_2d_layers = 196` shared `blk.*` tensors (`mean_frobenius_cosine = 0.018015`, `abs_mean = 0.019543`, `max_abs = 0.066384`, `mean_pearson_corr = 0.018014`, `mean_spearman_corr = 0.012092`).
  - All `196/196` layers classify as **`low_alignment`** (`|cos| <= 0.3`). This measures flattened Euclidean entry inner products, **not** subspace orthogonality or causal independence.
  - `row_col_l1_discrepancy` on the 10 deep layers ranges from `76.00` (`blk.14.attn_k`, `p = 0.0909` over 10 row perms) to `668.30` (`blk.14.ffn_down`, `n_permutations=0` for `max(shape) > 1536`).

---

## 5. Single-Model Q4\_K\_M Inspect Sweep (`11/12` Reproduced, `1` Archived)

From `FINAL_AUDIT/repro_logs/inspect_*.json` (exact `wdiff inspect --json` logs; `inspect.py` math unchanged since `35e875e`):

| Model | Status | Tensors | Params | Dead Neurons | Outlier Layers (>15.0) | % Outlier | Readiness | Wall Time (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `SmolLM2-360M` | Reproduced | 290 | 361,821,120 | 0 | 219 | 75.5% | `POOR` | 13.49 |
| `Llama-3.2-1B` | Archived (`FINAL_REPORT.md`) | 147 | ~1.24B | 0 | 122 | 83.0% | `POOR` | 57.0 |
| `Qwen2.5-1.5B` | Reproduced | 338 | 1,543,714,304 | 0 | 258 | 76.3% | `POOR` | 101.50 |
| `R1-Distill-1.5B` | Reproduced | 339 | 1,777,088,000 | 0 | 257 | 75.8% | `POOR` | 104.31 |
| `Qwen3.5-2B` | Reproduced | 335 | 1,942,653,248 | 28 | 218 | 65.1% | `POOR` | 39.85 |
| `Llama-3.2-3B` | Reproduced | 255 | 3,212,749,888 | 0 | 197 | 77.3% | `POOR` | 242.92 |
| `Dolphin3.0-3B` | Reproduced | 255 | 3,212,756,032 | 0 | 197 | 77.3% | `POOR` | 65.04 |
| `Hermes-3-3B` | Reproduced | 255 | 3,212,749,888 | 0 | 198 | 77.6% | `POOR` | 74.80 |
| `Phi-4-mini` | Reproduced | 196 | 3,836,021,856 | 0 | 163 | 83.2% | `POOR` | 77.13 |
| `Gemma-3-4B` | Reproduced | 444 | 3,880,099,328 | 0 | 323 | 72.7% | `POOR` | 102.27 |
| `Qwen3.5-4B` | Reproduced | 441 | 4,326,350,848 | 0 | 303 | 68.7% | `POOR` | 92.63 |
| `Qwen3.5-9B` | Reproduced | 442 | 9,197,093,888 | 1 | 313 | 70.8% | `POOR` | 206.90 |

---

## 6. Documented Caveats, Negative Findings, and Excluded Probes

1. **12/12 `POOR` Readiness Saturation on Q4\_K\_M (`inspect.py`):** Every tested 4-bit GGUF model flags `65.1%–83.2%` of tensors at `outlier_score > 15.0`, triggering the uncalibrated `>3 layers -> POOR` rule universally. Because no FP16/BF16 reference runs were inspected for comparison, the readiness label cannot discriminate healthy from collapsed Q4\_K\_M checkpoints.
2. **Inconclusive / Excluded Behavioral Probe (`behavioral_eval_results.json`, `165.42s`):**
   - `qwen_r1_distill` hit the `max_tokens=256` ceiling mid-reasoning (`has_final_content: false` on **3/4** neutral prompts and across refusal reasoning previews), causing the regex classifier (`is_refusal_response`) to score truncated chain-of-thought text as non-refusals (`1/8 = 12.5%` vs `qwen_base = 8/8`, `qwen_abliterated = 0/8`).
   - `llama-perplexity` returned `refusal_ppl = null` and `neutral_ppl = null` on all three Qwen checkpoints; `LFM3` failed to load (`llama.cpp 0.5.0-dev` lacks `lfm3`).
   - Cross-pair behavioral correlations evaluated only **`n = 2`** pairs (`pearson_r = 0.0`, `pearson_p = 1.0`, `spearman_rho = 0.0`, `spearman_p = 1.0`), and `qwen_r1_distill` is not same-base with `Qwen2.5-1.5B-Instruct`. **Excluded from primary paper/slide claims.**
3. **Full-Model Deep CPU Timeout:** Running `--deep --lens` across all `339` tensors of a `1.5B` checkpoint exceeds `>900s` on CPU (reported in `FINAL_REPORT.md` / `paper.tex`), necessitating regex layer filtering (`-f`) or shallow-first triage.
4. **`entry_permutation` Heteroscedastic Failure:** Under row/column variance heterogeneity (`64x128`), `entry_permutation` produced **`40/40` false detections** across all 5 heteroscedastic regimes (`95% CP CI [0.9119, 1.0]`), whereas default `sign_flip` yielded **`0/40`–`1/40`** (`CP [0.0, 0.0881]` to `[0.0006, 0.1316]`). Note that `sign_flip` still assumes zero-mean symmetric, independent noise entries under $H_0$, with p-value floor $p_{\min} = 1/(1+K) \approx 0.0196$ at $K=50$.
5. **Imperfect Controlled Synthetic Recovery (`29/30` / `35/36`):** Under `sign_flip` at $\alpha=0.05$, 1 of 6 `STOCHASTIC_NOISE` trials in `SmolLM2-360M` triggered a nominal Rank-1 false positive (`29/30 = 96.7%` 5-class, `35/36 = 97.2%` 6-class), replacing prior `30/30` claims.
6. **MELO Mean Explosion & Q4\_K\_M Quantization Confounding:** Small $\varepsilon = 10^{-8}$ over sparse/zero quantized entries inflates `mag_norm_mean` up to `75,242.7`–`80,456.2` (`qwen_distill` `ffn_down`) and `5,667.3` (`qwen_ablation`), requiring `median_normalized_delta` (`1.54–1.64` and `0.016–0.097`). All real-model diffs are evaluated at Q4\_K\_M without FP16 ground-truth baselines.

---

## 7. Regenerated Figures Verification (`docs/seminar_2026_12_27/paper/figures/`)

Regenerated via `docs/seminar_2026_12_27/paper/generate_figures.py` and verified at 300 DPI (`FINAL_REVISION/EXPERIMENTS/logs/verify_figures_and_results.log`):
- `fig1_arch.{pdf,png}` (`2262×917`, 300 DPI — existing verified synchronous architecture diagram)
- `fig2_rmt_bbp.{pdf,png}` (`3465×1084`, 300 DPI — MP bulk + closed-form BBP onset from `phase_c_results.json`)
- `fig_rmt_heteroscedastic.{pdf,png}` (`3588×1161`, 300 DPI — 7-regime `sign_flip` vs `entry_permutation` vs closed-form + `1536×8960` CPU runtime)
- `fig3_layerwise_sft.{pdf,png}` (`3465×1042`, 300 DPI — archived shallow depth profile + reproduced `Llama-3.2-3B` Grassmannian rotation)
- `fig4_ladder_taxonomy.{pdf,png}` (`3575×1131`, 300 DPI — `26×` $\Delta F$ ladder + `sign_flip` taxonomy distributions)
- `fig5_rope_resource.{pdf,png}` (`3465×1057`, 300 DPI — RoPE `1.366248 → 0.0` + `SmolLM2-360M` `168.47 / 474.22 MB` memory)
- `fig6_scale_runtime.{pdf,png}` (`3588×1144`, 300 DPI — 12-model `POOR` saturation + CPU mode scaling + `>900s` timeout disclosure)
- `fig7_triplet_crossdomain.{pdf,png}` (`3586×1132`, 300 DPI — full-Frobenius $E_1$ + `196/196 low_alignment` flattened cosine, zero behavioral chart)
- `fig_taxonomy_heatmaps.{pdf,png}` (`3772×723`, 300 DPI — 6 structural heuristic archetypes)
- `fig_synthetic_recovery_and_ablation.{pdf,png}` (`3706×1205`, 300 DPI — `29/30` / `35/36` / `20/20` recovery with 95% CIs + `LFM3-1.7B` `ffn_down` full $E_1$ vs $E_{\le 16}$)
