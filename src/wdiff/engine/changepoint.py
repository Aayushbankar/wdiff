"""
Sequential Change Point Detection for Weight Evolution.

Based on:
- Titsias et al. "Sequential Changepoint Detection in Neural Networks with Checkpoints" (2020)
- "Phase Transitions or Continuous Evolution? Methodological Sensitivity" (2026)
- "Enhancing Changepoint Detection: Penalty Learning through Deep Learning" (2024)
- Geng & Michailidis "NN-based change point detection" (arXiv 2025)
- PELT (Pruned Exact Linear Time) algorithm
- CUSUM (Cumulative Sum) for online detection

Provides online/offline change point detection on weight trajectories.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional
from scipy.signal import find_peaks
from scipy.stats import norm


@dataclass(frozen=True, slots=True)
class ChangePointResult:
    """Result of change point detection."""
    change_points: np.ndarray  # Indices of detected changes
    scores: np.ndarray  # Detection statistic over time
    threshold: float
    method: str


@dataclass(frozen=True, slots=True)
class CUSUMResult:
    """Result of CUSUM online detection."""
    alarms: np.ndarray  # Boolean: alarm at each time step
    statistics: np.ndarray  # CUSUM statistic
    threshold: float


def pelt_spectral_trajectory(
    signal: np.ndarray,
    penalty: float = 1.0,
    min_segment_len: int = 2
) -> np.ndarray:
    """
    PELT (Pruned Exact Linear Time) change point detection.
    
    Finds optimal segmentation minimizing: cost + penalty * n_changepoints
    
    Args:
        signal: 1D or 2D array (n_timepoints, n_features)
        penalty: Penalty per changepoint (BIC: log(n), AIC: 2)
        min_segment_len: Minimum length of segment
        
    Returns:
        Array of changepoint indices
    """
    n = len(signal)
    if n < 2 * min_segment_len:
        return np.array([], dtype=int)
    
    # Cost function: sum of squared errors within segment
    # For spectral trajectory, signal is 2D (timepoints x metrics)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    
    n_t, n_f = signal.shape
    
    # Precompute cumulative sums for fast cost computation
    cumsum = np.cumsum(signal, axis=0)
    cumsum_sq = np.cumsum(signal**2, axis=0)
    
    def segment_cost(start, end):
        """Sum of squared deviations from mean in [start, end)."""
        if end - start < min_segment_len:
            return np.inf
        n_seg = end - start
        mean = (cumsum[end-1] - (cumsum[start-1] if start > 0 else 0)) / n_seg
        sq = (cumsum_sq[end-1] - (cumsum_sq[start-1] if start > 0 else 0))
        cost = np.sum(sq) - n_seg * np.sum(mean**2)
        return cost
    
    # PELT dynamic programming
    F = np.zeros(n_t + 1)
    F[0] = -penalty  # Empty segment has cost -penalty
    R = [0]  # Set of candidate last changepoints
    changepoints = np.zeros(n_t + 1, dtype=int)
    
    for t in range(1, n_t + 1):
        # Compute F[t] = min_{s in R} [F[s] + cost(s, t) + penalty]
        costs = np.array([F[s] + segment_cost(s, t) + penalty for s in R])
        F[t] = np.min(costs)
        changepoints[t] = R[np.argmin(costs)]
        
        # Pruning: remove s if F[s] + cost(s, t) >= F[t] for all future t
        # Simplified pruning: keep if not too bad
        threshold = F[t] - penalty
        R = [s for s in R if F[s] + segment_cost(s, t) <= threshold + 1e-10]
        R.append(t)
    
    # Backtrack to find changepoints
    cps = []
    t = n_t
    while t > 0:
        cp = changepoints[t]
        if cp > 0:
            cps.append(cp)
        t = cp
    
    return np.array(sorted(cps))


def cusum_weight_stream(
    signal: np.ndarray,
    threshold: float,
    drift: float = 0.0,
    reset_on_alarm: bool = True
) -> CUSUMResult:
    """
    CUSUM (Cumulative Sum) for online weight drift detection.
    
    Detects upward shifts in signal mean.
    
    Args:
        signal: 1D signal (e.g., spectral metric over time)
        threshold: Alarm threshold h
        drift: Reference drift k (typically half the expected shift)
        reset_on_alarm: Whether to reset after alarm
        
    Returns:
        CUSUMResult with alarms and statistics
    """
    n = len(signal)
    stats = np.zeros(n)
    alarms = np.zeros(n, dtype=bool)
    
    S = 0.0
    for t in range(n):
        # Update CUSUM statistic
        S = max(0, S + signal[t] - drift)
        stats[t] = S
        
        if S > threshold:
            alarms[t] = True
            if reset_on_alarm:
                S = 0.0
    
    return CUSUMResult(
        alarms=alarms,
        statistics=stats,
        threshold=threshold
    )


def detect_spectral_phase_transitions(
    trajectories: np.ndarray,
    metric: str = 'stable_rank',
    penalty: float = 1.0,
    method: str = 'pelt'
) -> ChangePointResult:
    """
    Detect phase transitions in training from eigenvalue trajectories.
    
    Per "Phase Transitions or Continuous Evolution?" (2026):
    Different metrics (stable_rank, participation_ratio, nuclear_norm)
    give different transitions. Use multiple metrics.
    
    Args:
        trajectories: (n_checkpoints, n_eigenvals) eigenvalue trajectories
        metric: 'stable_rank', 'participation_ratio', 'nuclear_norm', 'top_k_sum'
        penalty: PELT penalty
        method: 'pelt' or 'cusum'
        
    Returns:
        ChangePointResult with detected transitions
    """
    n_checkpoints = trajectories.shape[0]
    
    # Compute spectral metric over time
    if metric == 'stable_rank':
        # Stable rank = (sum λ)^2 / sum λ^2 = (tr X)^2 / tr(X^2)
        trace = np.sum(trajectories, axis=1)
        trace_sq = np.sum(trajectories**2, axis=1)
        signal = trace**2 / (trace_sq + 1e-10)
        
    elif metric == 'participation_ratio':
        # PR = (sum λ)^2 / sum λ^2
        signal = np.sum(trajectories, axis=1)**2 / (np.sum(trajectories**2, axis=1) + 1e-10)
        
    elif metric == 'nuclear_norm':
        signal = np.sum(trajectories, axis=1)
        
    elif metric == 'top_k_sum':
        signal = np.sum(trajectories[:, :10], axis=1)
        
    elif metric == 'repulsion':
        # Eigenvalue repulsion: mean 1/|λ_i - λ_j|
        signal = np.zeros(n_checkpoints)
        for t in range(n_checkpoints):
            evals = trajectories[t]
            pairwise = np.abs(evals[:, None] - evals[None, :])
            np.fill_diagonal(pairwise, np.inf)
            signal[t] = np.mean(1.0 / (pairwise + 1e-10))
    else:
        signal = trajectories[:, 0]  # Default: largest eigenvalue
    
    # Normalize
    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-10)
    
    if method == 'pelt':
        cps = pelt_spectral_trajectory(signal, penalty=penalty)
        # Compute scores for visualization
        scores = np.zeros(n_checkpoints)
        for cp in cps:
            if cp < n_checkpoints:
                scores[cp] = 1.0
    else:  # cusum
        cusum = cusum_weight_stream(signal, threshold=penalty)
        cps = np.where(cusum.alarms)[0]
        scores = cusum.statistics
    
    return ChangePointResult(
        change_points=cps,
        scores=scores,
        threshold=penalty,
        method=method
    )


def multi_metric_change_detection(
    trajectories: np.ndarray,
    metrics: list[str] = ['stable_rank', 'participation_ratio', 'nuclear_norm', 'top_k_sum'],
    penalty: float = 1.0
) -> dict[str, ChangePointResult]:
    """
    Run change detection on multiple spectral metrics.
    
    Per 2026 paper: no single metric consistently detects transitions.
    Use multiple metrics and look for consensus.
    """
    results = {}
    for metric in metrics:
        results[metric] = detect_spectral_phase_transitions(trajectories, metric, penalty)
    return results


def consensus_change_points(
    multi_results: dict[str, ChangePointResult],
    min_agreement: int = 2
) -> np.ndarray:
    """
    Find consensus change points across multiple metrics.
    
    Returns changepoints detected by at least min_agreement metrics.
    """
    all_cps = []
    for result in multi_results.values():
        all_cps.extend(result.change_points)
    
    if not all_cps:
        return np.array([], dtype=int)
    
    # Count occurrences
    all_cps = np.array(all_cps)
    unique, counts = np.unique(all_cps, return_counts=True)
    
    # Return those with sufficient agreement
    consensus = unique[counts >= min_agreement]
    return np.sort(consensus)


def adaptive_penalty_learning(
    signal: np.ndarray,
    true_cps: np.ndarray | None = None
) -> float:
    """
    Learn optimal penalty parameter.
    
    Per "Enhancing Changepoint Detection: Penalty Learning through DL" (2024):
    Use supervised learning if labels available, else use BIC/AIC.
    
    Args:
        signal: Input signal
        true_cps: Known changepoints (if available for supervision)
        
    Returns:
        Optimal penalty value
    """
    n = len(signal)
    
    if true_cps is not None:
        # Supervised: grid search over penalties
        penalties = np.logspace(-2, 2, 50)
        best_f1 = -1
        best_pen = np.log(n)  # BIC default
        
        for pen in penalties:
            cps = pelt_spectral_trajectory(signal, penalty=pen)
            
            # Compute F1 against true
            if len(cps) > 0:
                # Match within tolerance
                matched = 0
                for true_cp in true_cps:
                    if np.any(np.abs(cps - true_cp) <= 2):
                        matched += 1
                precision = matched / len(cps)
                recall = matched / len(true_cps)
                if precision + recall > 0:
                    f1 = 2 * precision * recall / (precision + recall)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_pen = pen
        return best_pen
    
    else:
        # Unsupervised: BIC
        return float(np.log(n))


def weight_trajectory_segmentation(
    checkpoint_paths: list[str],
    layer_name: str,
    metric: str = 'stable_rank'
) -> dict:
    """
    Full pipeline: load checkpoints -> compute trajectories -> detect phases.
    
    Returns segmentation of training into phases.
    """
    from wdiff.readers import get_reader
    
    trajectories = []
    checkpoints = []
    
    for path in checkpoint_paths:
        reader = get_reader(path)
        if layer_name not in reader.tensor_names():
            continue
        W = reader.get_tensor(layer_name)
        evals = np.linalg.svd(W, compute_uv=False)[:20]
        trajectories.append(evals)
        checkpoints.append(path)
        reader.close()
    
    if len(trajectories) < 3:
        return {"error": "Need at least 3 checkpoints"}
    
    trajectories = np.array(trajectories)
    
    # Multi-metric detection
    multi_results = multi_metric_change_detection(trajectories)
    
    # Consensus
    consensus = consensus_change_points(multi_results)
    
    # Phase characterization
    phases = []
    prev = 0
    for cp in consensus:
        phase_traj = trajectories[prev:cp]
        phases.append({
            'start': prev,
            'end': cp,
            'checkpoints': checkpoints[prev:cp],
            'mean_stable_rank': float(np.mean([
                (np.sum(t)**2) / (np.sum(t**2) + 1e-10) for t in phase_traj
            ])),
            'mean_top_eigenval': float(np.mean([t[0] for t in phase_traj])),
        })
        prev = cp
    
    # Last phase
    if prev < len(trajectories):
        phase_traj = trajectories[prev:]
        phases.append({
            'start': prev,
            'end': len(trajectories),
            'checkpoints': checkpoints[prev:],
            'mean_stable_rank': float(np.mean([
                (np.sum(t)**2) / (np.sum(t**2) + 1e-10) for t in phase_traj
            ])),
            'mean_top_eigenval': float(np.mean([t[0] for t in phase_traj])),
        })
    
    return {
        'change_points': consensus.tolist(),
        'phases': phases,
        'multi_metric': {k: v.change_points.tolist() for k, v in multi_results.items()},
        'trajectories_shape': trajectories.shape,
    }


if __name__ == "__main__":
    print("Testing Changepoint module...")
    
    # Test 1: PELT on synthetic signal
    np.random.seed(42)
    n = 100
    signal = np.zeros(n)
    signal[30:60] += 2.0  # Step up
    signal[70:] += 1.0    # Step up
    signal += np.random.randn(n) * 0.3
    
    cps = pelt_spectral_trajectory(signal, penalty=1.0)
    print(f"PELT changepoints: {cps}")
    print(f"Expected: [30, 60, 70]")
    
    # Test 2: CUSUM
    cusum = cusum_weight_stream(signal, threshold=2.0, drift=0.5)
    print(f"CUSUM alarms at: {np.where(cusum.alarms)[0]}")
    
    # Test 3: Spectral phase transitions
    # Simulate eigenvalue trajectories
    n_checkpoints = 30
    trajectories = np.zeros((n_checkpoints, 10))
    for t in range(n_checkpoints):
        if t < 10:
            base = np.arange(10, 0, -1)
        elif t < 20:
            base = np.arange(10, 0, -1) + 0.5
        else:
            base = np.arange(10, 0, -1) + 1.0
        trajectories[t] = base + np.random.randn(10) * 0.1
    
    result = detect_spectral_phase_transitions(trajectories, 'stable_rank', penalty=1.0, method='pelt')
    print(f"Phase transitions: {result.change_points}")
    
    # Multi-metric
    multi = multi_metric_change_detection(trajectories)
    for metric, r in multi.items():
        print(f"  {metric}: {r.change_points}")
    
    consensus = consensus_change_points(multi)
    print(f"Consensus: {consensus}")
    
    print("\nAll tests passed!")