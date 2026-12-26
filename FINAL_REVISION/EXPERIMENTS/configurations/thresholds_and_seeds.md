# WeightDiff (`wdiff`) — Threshold Classification & Experimental Configurations

Every numerical threshold and configuration parameter in `src/wdiff/` is classified below by its mathematical/engineering origin per Phase 2 §4.6 and Phase 3.

---

## 1. Taxonomy & Spectral Classifier Thresholds (`src/wdiff/engine/taxonomy.py`, `spectral.py`)

| Parameter | Value | Module | Origin Classification | Evidence / Scope Note |
|---|---|---|---|---|
| Zero / Unmodified Frobenius floor | `ΔF < 1e-6` | `taxonomy.py:55` | Engineering heuristic | Numerical tolerance band separating bit-exact/dequantized zero from edits; uncalibrated sensitivity. |
| Element near-zero cutoff (`sparsity`) | `|ΔW_ij| < 1e-7` | `taxonomy.py:45,55,74` | Engineering heuristic | Float32 sub-quantization noise floor for exact sparsity; uncalibrated sensitivity. |
| Sparse update cutoff | `sparsity >= 0.35` (35%) | `taxonomy.py:74` | Engineering heuristic | Changed from `0.65` in `v0.4.0` to short-circuit sparse deltas prior to SVD; arbitrary default cutoff without sensitivity sweep. |
| Spectral energy truncation | `k = 16`, `n_iter = 2` | `spectral.py:52,208` | Engineering heuristic | Retains top-16 vectors for subspace overlap; full spectrum now used for $E_1$, $r_{\mathrm{eff}}$, $r_{\mathrm{stable}}$, and `signal_energy_ratio`. |
| Low-rank upper signal rank | `2 <= signal_rank <= 64` | `taxonomy.py:187` | Engineering heuristic | Encompasses common low-rank adapter ranks ($r \in \{4, 8, 16, 32, 64\}$); uncalibrated boundary against distributed FT. |
| Low-rank stable-rank gate | `stable_rank <= 40.0` | `taxonomy.py:187` | Engineering heuristic | Guards against heavy-tail diffuse matrices with few leading outliers; checked at $r=8$ ($r_s=8.0 \le 40$) in synthetic tests. |
| Rank-1-dominant gate | `signal_rank == 1` | `taxonomy.py:166` | Statistical test output + rule | Derived from randomization test rank = 1 on 2-D+ matrices (1-D tensors explicitly excluded at line 91). |

---

## 2. RMT & Randomization Parameters (`src/wdiff/engine/rmt.py`)

| Parameter | Value | Origin Classification | Evidence / Scope Note |
|---|---|---|---|
| Significance level (`alpha`) | `0.05` | Standard convention | Controls global single-step max-SV exceedance rate under stated null (`sign_flip` or `entry_permutation`), **not** general FWER under assumption violation. |
| Null replicates (`n_permutations`) | `50` | Engineering budget | Caps minimum resolvable empirical p-value at `p_min = 1 / (K + 1) = 1/51 ≈ 0.0196`. Higher precision trades linear runtime. |
| Lanczos bidiagonalization steps | `steps = 24` | Engineering heuristic | Approximates leading singular value $s_1$ in $O(\text{steps} \cdot mn)$; calibrated against exact SVD in `run_corrected_suite.py`. |
| Closed-form TW factor `tw_q` | `{0.05: 0.979, 0.01: 2.023, 0.001: 3.273}` | Literature-derived (approx.) | Tracy–Widom $\beta=1$ quantiles; surrounding finite-$N$ factor `c` and bulk calibration factors `{0.5: 2.17, ..., 0.9: 1.15}` are heuristic (`n ≈ 256, γ = 1`). Fallback only. |

---

## 3. Cross-Domain, Geometry, and Inspection Heuristics

| Parameter | Value | Module | Origin Classification | Scope Note |
|---|---|---|---|---|
| Principal angle drift cutoff | `θ_max > 25°` | `terminal.py:354`, `report.py:1491` | Arbitrary/engineering heuristic | Empirical alert flag in display modules; lacks systematic ROC calibration. |
| Frobenius alignment bands | `|cos| <= 0.3` (`low_alignment`), `0.3–0.7`, `> 0.7` | `cross_domain.py:478` | Engineering heuristic | Descriptive cosine bins for flattened matrix inner products; does **not** test statistical orthogonality or subspace angles. |
| MELO regularization denominator | `epsilon = 1e-8` | `cross_domain.py:310` | Numerical guard / heuristic | Small $\varepsilon$ prevents division by zero, but causes mean ratios ($10^3\text{--}10^4\times$) to explode on sparse/zero quantized weights; use `median_normalized_delta`. |
| MELO high-change cutoff | `> 0.1` (10%) | `cross_domain.py:311` | Arbitrary/default config | Configurable reporting threshold without empirical sensitivity sweep. |
| MAD dispersion multiplier | `k_sigma = 3.0` | `cross_domain.py:510` | Engineering heuristic | Heuristic multiple of MAD scale; **not** a calibrated 99.7% Gaussian confidence bound on quantized/heavy-tailed deltas. |
| Dettmers outlier spike & readiness | `score > 15.0`, count `0 / <=3 / >3` | `inspect.py:34,132` | Literature-inspired + heuristic | Saturates universally (`POOR`, `65.1%–83.2%` outlier layers) on 12/12 Q4\_K\_M models due to 4-bit discretization; needs FP16 control calibration. |

---

## 4. Reproducible Script Seeds & Determinism

- `FINAL_REVISION/EXPERIMENTS/run_corrected_suite.py`:
  - Null & heteroscedastic benchmark: master RNG `default_rng(7)`, trial seeds `i = 0..39`; multi-shape Gaussian RNG `default_rng(123)`.
  - `SmolLM2-360M` 5-class (`30`) and 6-class (`36`) injection + 30-layer triage: `default_rng(2026)`.
  - RoPE controlled identity benchmark: `default_rng(42)`.
- `scripts/run_real_model_experiments.py`:
  - Layer permutation RMT: default `random_state = 42`, `K = 50`, `alpha = 0.05`, `null_method = "sign_flip"`.
  - Checkpoints verified via SHA-256 on disk prior to computing per-layer metrics.
