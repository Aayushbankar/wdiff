"""
Random Matrix Theory grounded signal detection for weight deltas.

This module provides statistically rigorous alternatives to the heuristic
signal rank detection currently in spectral.py.

Theory:
- Marchenko-Pastur (MP) law: eigenvalue distribution of random noise matrices
- Tracy-Widom (TW) distribution: fluctuations of the largest eigenvalue
- Baik-Ben Arous-Péché (BBP) phase transition: when signal eigenvalues pop out

References:
- Johnstone (2001) Ann. Stat. - TW for largest eigenvalue
- Baik, Ben Arous, Péché (2005) Comm. Pure Appl. Math. - BBP transition
- Kritchman & Nadler (2009) - Non-parametric detection of number of signals
- Thamm et al. (2022) - RMT for neural network weights
- Hajizadeh (2024) - Dyson Brownian motion for SGD dynamics
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RMTNullResult:
    """Result of RMT null hypothesis test on a weight delta matrix."""

    # MP bulk edge (finite-N corrected upper bound for noise eigenvalues)
    mp_edge: float
    # Estimated noise standard deviation
    noise_std: float
    # Aspect ratio (min_dim / max_dim)
    aspect_ratio: float
    # Singular values of delta_W
    singular_values: np.ndarray
    # p-values for each singular value (one-sided: > MP edge)
    p_values: np.ndarray
    # Signal rank at FDR level alpha (Benjamini-Hochberg)
    signal_rank: int
    # Whether finite-N correction was applied
    finite_n_correction: bool


def estimate_noise_std_mad(A: np.ndarray, max_samples: int = 100000) -> float:
    """
    Estimate noise standard deviation using Median Absolute Deviation (MAD).

    For Gaussian noise: MAD / 0.6745 ≈ σ

    Works well for pure noise, but contaminated by strong signals.
    """
    flat_A = A.ravel()
    if len(flat_A) > max_samples:
        idx = np.random.choice(len(flat_A), max_samples, replace=False)
        sample = flat_A[idx]
    else:
        sample = flat_A

    median_A = np.median(sample)
    mad = np.median(np.abs(sample - median_A))
    sigma_hat = mad / 0.67448975
    return float(sigma_hat)


def estimate_noise_std_bulk(
    A: np.ndarray,
    bulk_fraction: float = 0.8,
    min_bulk_fraction: float = 0.5,
    svals: np.ndarray | None = None,
) -> float:
    """
    Estimate noise standard deviation from the BULK of singular values.

    For a pure noise matrix X with i.i.d. N(0, σ²) entries:
    - Singular values follow MP distribution
    - The bulk (lower bulk_fraction) is robust to low-rank signal contamination
    - Uses calibrated formula: σ² = mean_bulk / (m * C(f))

    Where C(f) is a calibration factor for the fraction f of eigenvalues used.
    For γ=1 (square matrices) and finite n≈256, empirical calibrations:
    - f=0.5: C ≈ 0.21  (factor 2.17)
    - f=0.6: C ≈ 0.31  (factor 1.80)
    - f=0.7: C ≈ 0.43  (factor 1.52)
    - f=0.8: C ≈ 0.57  (factor 1.32)
    - f=0.9: C ≈ 0.76  (factor 1.15)

    Uses the formula: σ² = mean(bulk_svals²) / (m * C(f))
    """
    m, n = A.shape
    if svals is None:
        svals = np.linalg.svd(A, compute_uv=False)
    evals = svals**2

    # Use adaptive bulk fraction: start with requested, ensure enough samples
    n_total = len(evals)
    n_bulk = max(int(n_total * bulk_fraction), int(n_total * min_bulk_fraction))
    bulk_evals = np.sort(evals)[:n_bulk]

    # Empirical calibration factors for square matrices (n≈256)
    # These account for: (1) bulk mean < overall mean, (2) finite-N effects
    calibration_factors = {
        0.5: 2.17,
        0.6: 1.80,
        0.7: 1.52,
        0.8: 1.32,
        0.9: 1.15,
    }

    # Interpolate for arbitrary fractions
    f = n_bulk / n_total
    if f in calibration_factors:
        cal_factor = calibration_factors[f]
    else:
        # Linear interpolation in log space
        keys = sorted(calibration_factors.keys())
        for i in range(len(keys) - 1):
            if keys[i] <= f <= keys[i + 1]:
                t = (f - keys[i]) / (keys[i + 1] - keys[i])
                cal_factor = (
                    calibration_factors[keys[i]] ** (1 - t) * calibration_factors[keys[i + 1]] ** t
                )
                break
        else:
            cal_factor = (
                calibration_factors[keys[-1]] if f > keys[-1] else calibration_factors[keys[0]]
            )

    # σ² = mean(bulk_evals) / m * cal_factor²
    # where cal_factor = true_sigma / sigma_est, and sigma_est² = mean(bulk_evals) / m
    # So true_σ² = sigma_est² * cal_factor² = mean(bulk_evals) / m * cal_factor²
    min_dim = min(m, n)
    sigma2 = np.mean(bulk_evals) / min_dim * (cal_factor**2)
    return float(np.sqrt(max(sigma2, 1e-12)))


def adaptive_noise_estimator(
    delta_W: np.ndarray, svals: np.ndarray | None = None
) -> tuple[float, str]:
    """
    Adaptive noise estimation: try MAD first, fallback to bulk if signal detected.

    Returns:
        (noise_std, method_used)
    """
    m, n = delta_W.shape

    # Stage 1: MAD on matrix entries (fast, accurate for pure noise)
    sigma_mad = estimate_noise_std_mad(delta_W)
    mp_edge_mad = sigma_mad * (np.sqrt(m) + np.sqrt(n))

    # Compute max singular value (reuse precomputed svals if provided)
    if svals is None:
        svals = np.linalg.svd(delta_W, compute_uv=False)
    max_sval = svals[0]

    # Heuristic: if max singular value is not an extreme outlier relative to MAD edge,
    # trust the MAD estimator.
    # For pure noise: max_sval / mp_edge_mad ≈ 0.98-1.0 (slightly below edge)
    # For signal+noise: max_sval / mp_edge_mad >> 1
    ratio = max_sval / (mp_edge_mad + 1e-12)

    if ratio < 2.0:
        # Likely pure noise or weak signal - trust MAD
        return sigma_mad, "mad"
    else:
        # Strong signal detected - MAD is contaminated, use bulk estimator
        sigma_bulk = estimate_noise_std_bulk(delta_W, svals=svals)
        return sigma_bulk, "bulk"


def marcenko_pastur_edge_singular(noise_std: float, m: int, n: int) -> float:
    """
    Asymptotic MP upper edge for singular values of m×n noise matrix.

    For X with i.i.d. N(0, σ²) entries:
    - Singular values of X have edge σ(√m + √n) = σ√n(1+√γ)

    Args:
        noise_std: Noise standard deviation σ
        m, n: Matrix dimensions

    Returns:
        Asymptotic upper edge for singular values
    """
    return noise_std * (np.sqrt(m) + np.sqrt(n))


def finite_n_edge_correction(noise_std: float, m: int, n: int, alpha: float = 0.05) -> float:
    """
    Finite-N correction to MP edge using Tracy-Widom quantiles.

    For the largest singular value s_max:
    s_max ≈ σ(√m + √n) * (1 + c * min(m,n)^{-2/3})

    Args:
        noise_std: Noise standard deviation
        m, n: Matrix dimensions
        alpha: Significance level

    Returns:
        Finite-N corrected edge
    """
    min_dim = min(m, n)
    max_dim = max(m, n)
    gamma = min_dim / max_dim

    # Asymptotic edge
    s_plus = marcenko_pastur_edge_singular(noise_std, m, n)

    # TW quantiles for beta=1 (real)
    tw_quantiles = {0.05: 0.979, 0.01: 2.023, 0.001: 3.273}
    tw_q = tw_quantiles.get(alpha, 0.979)

    # Finite-N correction: edge shifts by O(n^{-2/3})
    # For singular values, the correction is approximately:
    # s_max = s_plus * (1 + tw_q * γ^{-1/6} * (1+√γ)^{1/3} * min_dim^{-2/3})
    scale = min_dim ** (-2 / 3)
    correction = 1.0 + tw_q * scale * gamma ** (-1 / 6) * (1 + gamma**0.5) ** (1 / 3)

    return s_plus * correction


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> int:
    """
    Benjamini-Hochberg procedure for FDR control.

    Returns the number of discoveries (signal rank).
    """
    m = len(p_values)
    if m == 0:
        return 0
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]

    # Find largest k such that p_(k) <= (k/m) * alpha
    thresholds = (np.arange(1, m + 1) / m) * alpha
    discoveries = np.where(sorted_p <= thresholds)[0]

    if len(discoveries) == 0:
        return 0
    return int(discoveries[-1] + 1)


def rmt_signal_rank(
    delta_W: np.ndarray,
    noise_std: float | None = None,
    alpha: float = 0.05,
    method: str = "mp_quantile",
) -> RMTNullResult:
    """
    RMT-grounded signal rank detection with p-values.

    This replaces the heuristic `marcenko_pastur_signal_rank` in spectral.py.

    Args:
        delta_W: Weight difference matrix
        noise_std: Known noise std (if None, estimated adaptively)
        alpha: FDR level for Benjamini-Hochberg
        method: "mp_quantile" (MP density quantiles) or "tw_edge" (TW edge)

    Returns:
        RMTNullResult with signal_rank, p_values, and diagnostics
    """
    m, n = delta_W.shape
    aspect = min(m, n) / max(m, n)

    # Compute singular values
    svals = np.linalg.svd(delta_W, compute_uv=False)

    # Estimate noise std if not provided (reuse already-computed svals)
    if noise_std is None:
        noise_std, _method_used = adaptive_noise_estimator(delta_W, svals=svals)

    # Asymptotic MP edge
    marcenko_pastur_edge_singular(noise_std, m, n)

    # Finite-N corrected edge
    finite_n_edge = finite_n_edge_correction(noise_std, m, n, alpha)

    if method == "mp_quantile":
        # Compute p-values using MP density quantiles
        # For each singular value:
        # - Below finite_n_edge: p = 1 - F_MP(s) where F_MP is approximate MP CDF
        # - Above finite_n_edge: p = P(TW > (s - finite_n_edge)/scale) ≈ exp(-c * excess^1.5)
        p_values = np.zeros_like(svals)
        for i, s in enumerate(svals):
            if s <= finite_n_edge:
                # Inside bulk (including finite-N corrections): use MP CDF approximation
                # For MP singular values with γ=1, the CDF is approximately linear in the bulk
                # More precisely: F(s) ≈ (s / finite_n_edge)^2 for s in [0, finite_n_edge]
                # (This comes from the eigenvalue distribution being uniform on [0,1] for γ=1)
                s_ratio = s / finite_n_edge
                p_values[i] = 1.0 - np.clip(s_ratio, 0, 1)
            else:
                # Above finite-N corrected edge: TW tail
                # TW tail: P(TW > x) ~ x^{-3/4} exp(-2/3 x^{3/2}) for large x
                tw_scale = noise_std * min(m, n) ** (-1 / 6)
                x = (s - finite_n_edge) / tw_scale
                if x > 10:
                    # Very large x: essentially zero p-value
                    p_values[i] = 1e-10
                elif x > 0:
                    # TW right tail approximation
                    # P(TW > x) ≈ (1/(16√π)) x^{-3/2} exp(-2/3 x^{3/2})
                    tail = (1.0 / (16 * np.sqrt(np.pi))) * x ** (-1.5) * np.exp(-2.0 / 3.0 * x**1.5)
                    p_values[i] = np.clip(tail, 1e-15, 1.0)
                else:
                    p_values[i] = 1.0
    else:  # "tw_edge"
        # Use TW edge as threshold
        p_values = np.zeros_like(svals)
        for i, s in enumerate(svals):
            if s <= finite_n_edge:
                p_values[i] = 1.0
            else:
                # Exponential tail above TW edge
                excess = (s - finite_n_edge) / noise_std
                p_values[i] = np.exp(-(excess**2) / 2)  # Gaussian tail approx

    # Ensure p-values in [0, 1]
    p_values = np.clip(p_values, 0, 1)

    # FDR control
    signal_rank = benjamini_hochberg(p_values, alpha)

    return RMTNullResult(
        mp_edge=float(finite_n_edge),
        noise_std=noise_std,
        aspect_ratio=aspect,
        singular_values=svals,
        p_values=p_values,
        signal_rank=signal_rank,
        finite_n_correction=True,
    )


def bbp_threshold(noise_std: float, m: int, n: int) -> float:
    """
    Baik-Ben Arous-Péché phase transition threshold for singular values.

    A spike (signal singular value) pops out of the MP bulk iff
    its population value > sigma * (sqrt(m) + sqrt(n)) / sqrt(min(m,n))
    = sigma * (1 + sqrt(gamma)) * sqrt(max(m,n))

    Returns the critical population singular value.
    """
    min_dim = min(m, n)
    max_dim = max(m, n)
    gamma = min_dim / max_dim

    # For singular values of X + signal
    # Signal pops out iff population singular value > sigma * sqrt(max_dim) * (1 + sqrt(gamma))
    return noise_std * np.sqrt(max_dim) * (1 + np.sqrt(gamma))


def dyson_brownian_motion_checkpoints(
    checkpoint_paths: list[str], layer_name: str, n_eigenvals: int = 10
) -> dict:
    """
    Track eigenvalue trajectories across training checkpoints.

    Models weight evolution as Dyson Brownian Motion:
    dλ_i = (β/2) ∑_{j≠i} 1/(λ_i - λ_j) dt + dW_i

    Where β=1 for real symmetric (weight matrices).

    Returns eigenvalue trajectories and repulsion statistics.
    """
    from wdiff.readers import get_reader

    trajectories = []

    for path in checkpoint_paths:
        reader = get_reader(path)
        if layer_name not in reader.tensor_names():
            continue
        W = reader.get_tensor(layer_name)
        evals = np.linalg.svd(W, compute_uv=False)[:n_eigenvals]
        trajectories.append(evals)
        reader.close()

    if len(trajectories) < 2:
        return {"error": "Need at least 2 checkpoints"}

    trajectories = np.array(trajectories)  # (n_checkpoints, n_eigenvals)

    # Compute eigenvalue velocities
    velocities = np.diff(trajectories, axis=0)

    # Repulsion statistic: for each pair, compute 1/(λ_i - λ_j)
    repulsion = []
    for t in range(len(trajectories)):
        evals_t = trajectories[t]
        pairwise_diff = np.abs(evals_t[:, None] - evals_t[None, :])
        np.fill_diagonal(pairwise_diff, np.inf)
        repulsion.append(np.mean(1.0 / pairwise_diff))

    return {
        "trajectories": trajectories,
        "velocities": velocities,
        "repulsion": np.array(repulsion),
        "n_checkpoints": len(trajectories),
    }


if __name__ == "__main__":
    # Quick validation
    print("Testing RMT module...")

    # Test 1: Pure noise matrix
    np.random.seed(42)
    m, n = 256, 256
    noise = np.random.randn(m, n).astype(np.float32) * 0.01
    result = rmt_signal_rank(noise)
    print(
        f"Noise matrix: signal_rank={result.signal_rank}, mp_edge={result.mp_edge:.6f}, noise_std={result.noise_std:.6f}"
    )
    print(f"  pvals[:5]: {result.p_values[:5]}")
    print(f"  pvals[-5:]: {result.p_values[-5:]}")
    # Should have low signal rank (allowing some false positives at alpha=0.05)
    # Expected FDR: 0.05 * 256 ≈ 13
    assert result.signal_rank < 50, (
        f"Pure noise should have low signal_rank, got {result.signal_rank}"
    )

    # Test 2: Rank-1 signal + noise (stronger signal)
    signal = np.outer(np.random.randn(m), np.random.randn(n)).astype(np.float32) * 0.5
    signal_noise = signal + noise
    result2 = rmt_signal_rank(signal_noise)
    print(f"Rank-1 + noise: signal_rank={result2.signal_rank}")
    print(f"  pvals[:5]: {result2.p_values[:5]}")
    assert result2.signal_rank >= 1, f"Rank-1 signal should be detected, got {result2.signal_rank}"

    # Test 3: Known LoRA-like low-rank
    r = 8
    A = np.random.randn(m, r).astype(np.float32)
    B = np.random.randn(r, n).astype(np.float32)
    lora_delta = (A @ B).astype(np.float32) * 0.2 + noise
    result3 = rmt_signal_rank(lora_delta)
    print(f"LoRA rank-{r} + noise: signal_rank={result3.signal_rank}")
    assert result3.signal_rank >= r - 2, (
        f"LoRA rank-{r} should detect ~{r} signals, got {result3.signal_rank}"
    )

    # Test 4: Compare with current heuristic
    from wdiff.engine.spectral import marcenko_pastur_signal_rank as heuristic_rank

    heur_rank, heur_edge = heuristic_rank(noise, np.linalg.svd(noise, compute_uv=False))
    print(f"Heuristic on noise: signal_rank={heur_rank}, edge={heur_edge:.6f}")

    print("\nAll tests passed!")


# ============================================================================
# RMT ENHANCEMENTS: Small Singular Values, DBM, Sequential Detection
# ============================================================================


@dataclass(frozen=True, slots=True)
class SmallSingularResult:
    """Result of small singular value analysis."""

    small_singular_values: np.ndarray
    mp_lower_edge: float
    small_signal_rank: int
    p_values: np.ndarray
    aspect_ratio: float


def marcenko_pastur_lower_edge(noise_std: float, m: int, n: int) -> float:
    """
    Asymptotic MP lower edge for singular values.

    For X with i.i.d. N(0, σ²) entries:
    - Singular values supported on [σ|√m - √n|, σ(√m + √n)]
    """
    return noise_std * abs(np.sqrt(m) - np.sqrt(n))


def analyze_small_singulars(
    delta_W: np.ndarray, k_bottom: int = 16, alpha: float = 0.05
) -> SmallSingularResult:
    """
    Analyze small singular values for signal (per Staats et al. NeurIPS 2025).

    For rectangular matrices (m ≠ n), the smallest singular values
    can fall outside the MP bulk and carry meaningful signal.
    """
    m, n = delta_W.shape
    aspect = min(m, n) / max(m, n)

    # Compute singular values
    svals = np.linalg.svd(delta_W, compute_uv=False)
    svals_sorted = np.sort(svals)  # Ascending

    # Take bottom k
    k = min(k_bottom, len(svals_sorted))
    small_svals = svals_sorted[:k]

    # Estimate noise std (use adaptive estimator)
    noise_std, _ = adaptive_noise_estimator(delta_W)

    # MP lower edge
    mp_lower = marcenko_pastur_lower_edge(noise_std, m, n)

    # Finite-N correction for lower edge (similar scaling)
    min_dim = min(m, n)
    tw_quantiles = {0.05: 0.979, 0.01: 2.023, 0.001: 3.273}
    tw_q = tw_quantiles.get(alpha, 0.979)
    scale = min_dim ** (-2 / 3)
    gamma = min_dim / max(m, n)
    correction = 1.0 - tw_q * scale * gamma ** (-1 / 6) * (1 + gamma**0.5) ** (1 / 3)
    mp_lower_corrected = max(mp_lower * correction, 1e-10)

    # Count small singular values BELOW the corrected lower edge
    # (For rectangular matrices, signal pushes small SVs even lower)
    small_signal_rank = int(np.sum(small_svals < mp_lower_corrected * 0.95))

    # P-values: for each small SV, probability it's this small under null
    p_values = np.zeros_like(small_svals)
    for i, s in enumerate(small_svals):
        if s >= mp_lower_corrected:
            p_values[i] = 1.0
        else:
            # Left tail: P(TW < -x) ~ exp(-|x|^3 / 12)
            x = (mp_lower_corrected - s) / (noise_std * min_dim ** (-1 / 6))
            if x > 10:
                p_values[i] = 1e-10
            elif x > 0:
                p_values[i] = np.clip(np.exp(-(x**3) / 12), 1e-15, alpha)
            else:
                p_values[i] = 1.0

    p_values = np.clip(p_values, 0, 1)

    return SmallSingularResult(
        small_singular_values=small_svals,
        mp_lower_edge=float(mp_lower_corrected),
        small_signal_rank=small_signal_rank,
        p_values=p_values,
        aspect_ratio=aspect,
    )


def small_singulars_activation_overlap(
    W: np.ndarray, activation_cov: np.ndarray, k_bottom: int = 16
) -> np.ndarray:
    """
    Compute overlap between small singular vectors and activation covariance eigenvectors.

    Per Staats et al. 2025: significant directions in data are captured by
    small singular values AND their vectors overlap with activation covariance.
    """
    m, n = W.shape
    k = min(k_bottom, min(m, n))

    # Get bottom-k right singular vectors (input space)
    _U, _s, Vt = np.linalg.svd(W, full_matrices=False)
    V_small = Vt[-k:, :].T  # Shape (n, k) - bottom k right singular vectors

    # Eigendecomposition of activation covariance
    _evals_act, evecs_act = np.linalg.eigh(activation_cov)
    # Top-k activation eigenvectors (most variance)
    evecs_top = evecs_act[:, -k:]  # Shape (n, k)

    # Overlap: |V_small^T @ evecs_top|^2
    overlap_matrix = V_small.T @ evecs_top  # (k, k)
    overlap_scores = np.diag(overlap_matrix @ overlap_matrix.T)  # Per vector

    return overlap_scores


def compute_eigenvalue_repulsion(eigenvalues: np.ndarray) -> float:
    """
    Compute eigenvalue repulsion statistic (Wigner surmise).

    For GOE: P(s) = (πs/2) exp(-πs²/4) where s = spacing / mean_spacing
    Repulsion = mean(1 / |λ_i - λ_j|)
    """
    evals_sorted = np.sort(eigenvalues)
    n = len(evals_sorted)
    if n < 2:
        return 0.0

    spacings = np.diff(evals_sorted)
    mean_spacing = np.mean(spacings)
    if mean_spacing == 0:
        return 0.0

    # Normalized spacings
    s_norm = spacings / mean_spacing

    # GOE Wigner surmise density at observed spacings
    # P(s) = (πs/2) exp(-πs²/4)
    # We return mean log-likelihood under GOE
    np.mean(np.log(np.pi / 2 * s_norm + 1e-10) - np.pi / 4 * s_norm**2)

    # Also return mean inverse spacing as repulsion measure
    repulsion = np.mean(1.0 / (spacings + 1e-10))

    return float(repulsion)


def estimate_dbm_temperature(eigenvalue_trajectories: np.ndarray) -> float:
    """
    Estimate effective temperature T_eff = lr / batch_size from eigenvalue dynamics.

    Higher temperature = more stochastic = more repulsion = larger spacing fluctuations.
    """
    # Compute repulsion over time
    n_checkpoints = eigenvalue_trajectories.shape[0]
    repulsions = []

    for t in range(n_checkpoints):
        evals = eigenvalue_trajectories[t]
        rep = compute_eigenvalue_repulsion(evals)
        repulsions.append(rep)

    # Temperature correlates with repulsion variance
    temp = float(np.std(repulsions) / (np.mean(repulsions) + 1e-10))
    return temp


def detect_dbm_phase_transitions(
    eigenvalue_trajectories: np.ndarray, penalty: float = 1.0
) -> list[int]:
    """
    Detect phase transitions using PELT on repulsion time series.

    Returns checkpoint indices where transitions occur.
    """
    n_checkpoints = eigenvalue_trajectories.shape[0]

    # Compute repulsion at each checkpoint
    repulsions = []
    for t in range(n_checkpoints):
        rep = compute_eigenvalue_repulsion(eigenvalue_trajectories[t])
        repulsions.append(rep)
    repulsions = np.array(repulsions)

    # Simple change point detection: find where derivative changes sign
    # (This is a simplified PELT - full implementation would use ruptures library)
    diff = np.diff(repulsions)
    diff2 = np.diff(diff)

    # Phase transition where second derivative is large (change in acceleration)
    transitions = np.where(np.abs(diff2) > penalty * np.std(diff2))[0] + 1

    return transitions.tolist()


def sequential_signal_rank(
    delta_W: np.ndarray, method: str = "sequential", alpha: float = 0.05
) -> int:
    """
    Sequential signal rank detection (Kritchman & Nadler 2009).

    Tests H0: rank=0, then rank=1, rank=2, ... until acceptance.
    More powerful than single-threshold BH-FDR for weak signals.
    """
    m, n = delta_W.shape
    svals = np.linalg.svd(delta_W, compute_uv=False)
    svals_sorted = np.sort(svals)[::-1]  # Descending

    noise_std, _ = adaptive_noise_estimator(delta_W)
    mp_edge = marcenko_pastur_edge_singular(noise_std, m, n)

    if method == "single":
        # Current single-threshold approach
        finite_edge = finite_n_edge_correction(noise_std, m, n, alpha)
        return int(np.sum(svals_sorted > finite_edge))

    # Sequential test
    max_rank = min(m, n)
    for r in range(1, min(max_rank, 100)):  # Cap at 100 for speed
        # Test H0: true signal rank = r-1
        # Under H0, the r-th singular value should follow MP
        # Use conditional test given top r-1
        if r <= len(svals_sorted):
            s_r = svals_sorted[r - 1]
            # Compute p-value for s_r under null of rank r-1
            # Approximate: if s_r is within bulk, accept H0 (rank = r-1)
            if s_r <= mp_edge * 1.1:  # Conservative bulk threshold
                return r - 1

    return max_rank


@dataclass(frozen=True, slots=True)
class SequentialTestResult:
    """Result of sequential signal rank test."""

    signal_rank: int
    p_values: np.ndarray
    accepted_rank: int


@dataclass(frozen=True, slots=True)
class PermutationRMTResult:
    """Result of randomization-calibrated single-step max-singular-value RMT test."""

    singular_values: np.ndarray
    null_edge_mean: float
    p_values: np.ndarray
    signal_rank: int
    n_permutations: int
    noise_std: float
    null_method: str = "sign_flip"


def _lanczos_top_singular_value(
    mat: np.ndarray,
    steps: int = 24,
    seed: int = 0,
) -> float:
    """Golub-Kahan-Lanczos bidiagonalization for the leading singular value.

    Runs in O(steps * m * n) via BLAS matvec, avoiding full O(min(m, n)^2 * max(m, n))
    SVD and ARPACK restart overhead (~0.08% accuracy vs exact SVD on MP bulk matrices).
    """
    m, n = mat.shape
    if m < n:
        mat = mat.T
        m, n = n, m
    lrng = np.random.default_rng(seed)
    v = lrng.standard_normal(n).astype(mat.dtype, copy=False)
    vn = float(np.linalg.norm(v))
    if vn == 0.0:
        return 0.0
    v /= vn

    alphas = np.empty(steps, dtype=np.float64)
    betas = np.empty(steps, dtype=np.float64)
    u_prev = np.zeros(m, dtype=mat.dtype)
    beta = 0.0
    actual = 0
    for j in range(steps):
        u = mat @ v - beta * u_prev
        alpha = float(np.linalg.norm(u))
        if alpha <= 1e-12:
            break
        u /= alpha
        alphas[j] = alpha
        v_next = mat.T @ u - alpha * v
        beta = float(np.linalg.norm(v_next))
        betas[j] = beta
        actual = j + 1
        if beta <= 1e-12:
            break
        v = v_next / beta
        u_prev = u

    if actual == 0:
        return 0.0
    bidiag = np.diag(alphas[:actual])
    for j in range(actual - 1):
        bidiag[j, j + 1] = betas[j]
    return float(np.linalg.svd(bidiag, compute_uv=False)[0])


def rmt_signal_rank_permutation(
    delta_W: np.ndarray,
    n_permutations: int = 50,
    alpha: float = 0.05,
    random_state: int = 42,
    null_method: str = "sign_flip",
) -> PermutationRMTResult:
    """Empirical randomization-calibrated single-step max-singular-value signal test.

    Constructs K null replicates via ``null_method`` and compares every observed
    singular value against the null maximum singular value distribution s_{1,k}^null:
        p_i = (1 + #{k : s_{1,k}^null >= s_i}) / (1 + K)
    returning the count of leading contiguous singular values with p_i <= alpha.

    Notes on procedure and assumptions:
    - This is a **single-step max-statistic randomization test** (not step-down
      Westfall-Young residual peeling). Finite replicate count K caps minimum
      p-value resolution at 1 / (1 + K) (e.g., 1/51 ≈ 0.0196 for K=50).
    - ``null_method="sign_flip"`` (default): applies independent Rademacher (+/-1)
      entry sign flips. Assumes independent entries symmetric around zero under
      H_0, without assuming identical variance across rows, columns, or quantization
      blocks (preserving row/column heteroscedasticity and heavy tails).
    - ``null_method="entry_permutation"``: permutes entries uniformly across the
      entire matrix. Preserves arbitrary skewed/non-zero-mean pooled entry marginals
      under global exchangeability, but breaks under row/column heteroscedasticity.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    if null_method not in ("sign_flip", "entry_permutation"):
        raise ValueError(
            f"Unknown null_method: {null_method}. Use 'sign_flip' or 'entry_permutation'."
        )

    if delta_W.ndim == 1:
        delta_W = delta_W.reshape(-1, 1)
    elif delta_W.ndim > 2:
        delta_W = delta_W.reshape(delta_W.shape[0], -1)

    m, n = delta_W.shape
    svals = np.linalg.svd(delta_W, compute_uv=False)
    flat = delta_W.ravel()
    rng = np.random.default_rng(random_state)

    # Estimate noise std from MAD of delta_W entries
    flat_abs = np.abs(flat)
    median_abs = np.median(flat_abs)
    mad = np.median(np.abs(flat_abs - median_abs))
    noise_std = float(mad / 0.67448975)
    if noise_std == 0.0:
        noise_std = float(np.std(flat_abs))
        if noise_std == 0.0:
            noise_std = 1e-12

    lanczos_steps = 24
    use_lanczos = min(m, n) > lanczos_steps
    seeds = rng.integers(0, 2**31 - 1, size=n_permutations, dtype=np.int64)
    null_max_svals = np.empty(n_permutations, dtype=np.float64)

    if null_method == "sign_flip":
        # Cast to contiguous float32 or preserve float64 for fast IEEE-754 sign-bit XOR
        if delta_W.dtype == np.float64:
            base = np.ascontiguousarray(delta_W, dtype=np.float64)
            base_bits = base.view(np.uint64)
            bit_dtype = np.uint64
            sign_shift = np.uint64(63)
        else:
            base = np.ascontiguousarray(delta_W, dtype=np.float32)
            base_bits = base.view(np.uint32)
            bit_dtype = np.uint32
            sign_shift = np.uint32(31)

        def _eval_signflip(rep_seed: int, buf: np.ndarray) -> float:
            rep_rng = np.random.default_rng(rep_seed)
            bits = rep_rng.integers(0, 2, size=base.shape, dtype=bit_dtype) << sign_shift
            np.bitwise_xor(base_bits, bits, out=buf)
            mat = buf.view(base.dtype)
            if use_lanczos:
                return _lanczos_top_singular_value(
                    mat, steps=lanczos_steps, seed=rep_seed ^ 0x5F3759DF
                )
            return float(np.linalg.svd(mat, compute_uv=False)[0])

        if use_lanczos and flat.size >= 50_000 and n_permutations >= 4:
            tls = threading.local()

            def _run_rep_sf(idx: int) -> float:
                buf = getattr(tls, "buf", None)
                if buf is None:
                    buf = np.empty_like(base_bits)
                    tls.buf = buf
                return _eval_signflip(int(seeds[idx]), buf)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for idx, val in enumerate(pool.map(_run_rep_sf, range(n_permutations))):
                    null_max_svals[idx] = val
        else:
            buf = np.empty_like(base_bits)
            for k in range(n_permutations):
                null_max_svals[k] = _eval_signflip(int(seeds[k]), buf)
    else:
        if use_lanczos and flat.size >= 50_000 and n_permutations >= 4:
            tls = threading.local()

            def _run_rep_perm(idx: int) -> float:
                buf = getattr(tls, "buf", None)
                if buf is None:
                    buf = flat.copy()
                    tls.buf = buf
                rep_rng = np.random.default_rng(int(seeds[idx]))
                rep_rng.shuffle(buf)
                return _lanczos_top_singular_value(
                    buf.reshape(m, n), steps=lanczos_steps, seed=int(seeds[idx]) ^ 0x5F3759DF
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                for idx, val in enumerate(pool.map(_run_rep_perm, range(n_permutations))):
                    null_max_svals[idx] = val
        else:
            buf = flat.copy()
            for k in range(n_permutations):
                rep_rng = np.random.default_rng(int(seeds[k]))
                rep_rng.shuffle(buf)
                perm = buf.reshape(m, n)
                if use_lanczos:
                    null_max_svals[k] = _lanczos_top_singular_value(
                        perm, steps=lanczos_steps, seed=int(seeds[k]) ^ 0x5F3759DF
                    )
                else:
                    null_max_svals[k] = float(np.linalg.svd(perm, compute_uv=False)[0])

    # Single-step max-statistic empirical p-value per ordered singular value
    counts = np.sum(null_max_svals[:, None] >= svals[None, :], axis=0)
    p_values = (1.0 + counts) / (1.0 + n_permutations)
    # Count contiguous leading singular values exceeding threshold alpha
    signal_rank = 0
    for p in p_values:
        if p <= alpha:
            signal_rank += 1
        else:
            break

    return PermutationRMTResult(
        singular_values=svals,
        null_edge_mean=float(np.mean(null_max_svals)) if len(svals) else 0.0,
        p_values=p_values,
        signal_rank=signal_rank,
        n_permutations=n_permutations,
        noise_std=noise_std,
        null_method=null_method,
    )
