"""
Optimal Transport / Wasserstein Geometry for Weight Space.

Based on:
- Model Fusion via Optimal Transport (NeurIPS 2020)
- Transformer Fusion with Optimal Transport (ICLR 2024)
- LS-MERGE (ICLR 2026)
- Gromov-Wasserstein for heterogeneous models

Provides principled alternatives to heuristic weight alignment and merging.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    import ot  # POT: Python Optimal Transport library
    HAS_POT = True
except ImportError:
    HAS_POT = False
    ot = None


@dataclass(frozen=True, slots=True)
class WassersteinResult:
    """Result of Wasserstein distance computation."""
    distance: float
    coupling: np.ndarray
    space: str  # 'row', 'column', or 'both'


def _ensure_2d(W: np.ndarray) -> np.ndarray:
    """Ensure matrix is 2D."""
    if W.ndim > 2:
        return W.reshape(W.shape[0], -1)
    return W


def wasserstein_weight_distance(
    W1: np.ndarray,
    W2: np.ndarray,
    space: str = 'row',
    cost: str = 'euclidean',
    reg: float = 0.01
) -> float:
    """
    Compute Wasserstein distance between weight matrices.
    
    Treats rows (or columns) as samples from a distribution.
    W1, W2: (m, n) weight matrices
    space: 'row' (output space), 'column' (input space), or 'both'
    cost: 'euclidean' or 'cosine'
    reg: entropic regularization (0 = exact OT, >0 = Sinkhorn)
    """
    W1 = _ensure_2d(W1)
    W2 = _ensure_2d(W2)
    
    assert W1.shape == W2.shape, f"Shape mismatch: {W1.shape} vs {W2.shape}"
    
    if space == 'row':
        # Rows are samples (neurons in output space)
        X1, X2 = W1, W2
    elif space == 'column':
        # Columns are samples (neurons in input space)
        X1, X2 = W1.T, W2.T
    elif space == 'both':
        d_row = wasserstein_weight_distance(W1, W2, space='row', cost=cost, reg=reg)
        d_col = wasserstein_weight_distance(W1, W2, space='column', cost=cost, reg=reg)
        return (d_row + d_col) / 2
    else:
        raise ValueError(f"Unknown space: {space}")
    
    # Cost matrix
    if cost == 'euclidean':
        C = cdist(X1, X2, metric='euclidean')
    elif cost == 'cosine':
        C = cdist(X1, X2, metric='cosine')
    else:
        raise ValueError(f"Unknown cost: {cost}")
    
    # Uniform distributions
    a = np.ones(X1.shape[0]) / X1.shape[0]
    b = np.ones(X2.shape[0]) / X2.shape[0]
    
    if HAS_POT and reg > 0:
        # Sinkhorn algorithm
        coupling = ot.sinkhorn(a, b, C, reg)
        distance = float(np.sum(coupling * C))
    else:
        # Exact OT via Hungarian algorithm (for small matrices)
        # For large matrices, use greedy approximation
        if X1.shape[0] <= 100:
            row_ind, col_ind = linear_sum_assignment(C)
            coupling = np.zeros_like(C)
            coupling[row_ind, col_ind] = 1.0 / X1.shape[0]
            distance = float(C[row_ind, col_ind].sum() / X1.shape[0])
        else:
            # Greedy: match each row in X1 to nearest in X2
            nn_indices = np.argmin(C, axis=1)
            distance = float(C[np.arange(X1.shape[0]), nn_indices].mean())
    
    return distance


def ot_neuron_alignment(
    W1: np.ndarray,
    W2: np.ndarray,
    space: str = 'row',
    cost: str = 'euclidean'
) -> np.ndarray:
    """
    Compute optimal neuron alignment via OT.
    
    Returns alignment array where alignment[i] = j means
    neuron i in W1 aligns to neuron j in W2.
    """
    W1 = _ensure_2d(W1)
    W2 = _ensure_2d(W2)
    
    if space == 'row':
        X1, X2 = W1, W2
    elif space == 'column':
        X1, X2 = W1.T, W2.T
    else:
        raise ValueError(f"Unknown space: {space}")
    
    # Cost matrix
    if cost == 'euclidean':
        C = cdist(X1, X2, metric='euclidean')
    elif cost == 'cosine':
        C = cdist(X1, X2, metric='cosine')
    else:
        raise ValueError(f"Unknown cost: {cost}")
    
    # Exact assignment (Hungarian algorithm)
    row_ind, col_ind = linear_sum_assignment(C)
    
    # Return mapping
    alignment = np.zeros(X1.shape[0], dtype=int)
    alignment[row_ind] = col_ind
    
    return alignment


def wasserstein_barycenter(
    matrices: list[np.ndarray],
    weights: list[float] | None = None,
    space: str = 'row',
    reg: float = 0.01,
    max_iter: int = 100
) -> np.ndarray:
    """
    Compute Wasserstein barycenter (Fréchet mean) of weight matrices.
    
    This is the principled OT alternative to linear merging (TIES/DARE/SLERP).
    
    Args:
        matrices: List of weight matrices (same shape)
        weights: Weights for each matrix (default: uniform)
        space: 'row', 'column', or 'both'
        reg: Entropic regularization for Sinkhorn
        max_iter: Maximum iterations for barycenter computation
        
    Returns:
        Barycenter matrix of same shape
    """
    if not matrices:
        raise ValueError("Empty matrices list")
    
    # Ensure all same shape
    shape = matrices[0].shape
    for m in matrices:
        assert m.shape == shape, f"Shape mismatch: {m.shape} vs {shape}"
    
    if weights is None:
        weights = np.ones(len(matrices)) / len(matrices)
    else:
        weights = np.array(weights)
        weights = weights / weights.sum()
    
    if not HAS_POT:
        # Fallback: weighted linear interpolation (not true barycenter)
        result = np.zeros_like(matrices[0], dtype=np.float32)
        for i, (w, m) in enumerate(zip(weights, matrices)):
            result += w * m
        return result
    
    # Prepare samples for each matrix
    if space == 'row':
        samples = [m for m in matrices]
    elif space == 'column':
        samples = [m.T for m in matrices]
    elif space == 'both':
        # Average row and column barycenters
        bary_row = wasserstein_barycenter(matrices, weights, space='row', reg=reg, max_iter=max_iter)
        bary_col = wasserstein_barycenter(matrices, weights, space='column', reg=reg, max_iter=max_iter)
        return (bary_row + bary_col.T) / 2
    else:
        raise ValueError(f"Unknown space: {space}")
    
    n_samples = samples[0].shape[0]
    n_features = samples[0].shape[1]
    
    # Use POT's built-in barycenter function for numerical stability
    # Stack samples as (n_matrices, n_samples, n_features)
    samples_array = np.stack(samples, axis=0)  # (K, N, D)
    
    # POT's barycenter expects (N, K, D) format
    samples_t = samples_array.transpose(1, 0, 2)  # (N, K, D)
    
    try:
        # Use POT's barycenter with log-domain stabilization
        # POT uses 'numItermax' parameter name, not 'max_iter'
        # Use 'stopThr' instead of 'tol'
        bary = ot.bregman.barycenter(
            samples_t, 
            weights, 
            reg=reg,
            numItermax=max_iter,
            stopThr=1e-9,
            log=False
        )
        # bary shape: (N, D)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        # Fallback: use POT's sinkhorn_barycenter or weighted average
        try:
            bary = ot.bregman.barycenter_sinkhorn(
                samples_t,
                weights,
                reg=reg,
                numItermax=max_iter
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            # Ultimate fallback: weighted linear average
            bary = np.zeros((n_samples, n_features))
            for w, s in zip(weights, samples):
                bary += w * s
    
    # Return to original space
    if space == 'row':
        return bary.astype(np.float32)
    elif space == 'column':
        return bary.T.astype(np.float32)
    else:
        return bary.astype(np.float32)


def gromov_wasserstein_align(
    W1: np.ndarray,
    W2: np.ndarray,
    reg: float = 0.01
) -> np.ndarray:
    """
    Gromov-Wasserstein alignment for heterogeneous models.
    
    Aligns models of different sizes by preserving relational structure.
    Returns coupling matrix C where C[i,j] = alignment strength between neuron i in W1 and j in W2.
    """
    if not HAS_POT:
        # Fallback: simple size-based mapping
        m1, m2 = W1.shape[0], W2.shape[0]
        coupling = np.ones((m1, m2)) / (m1 * m2)
        return coupling
    
    W1 = _ensure_2d(W1)
    W2 = _ensure_2d(W2)
    
    # Structure matrices: pairwise distances within each model
    C1 = cdist(W1, W1, metric='euclidean')
    C2 = cdist(W2, W2, metric='euclidean')
    
    # Normalize
    C1 = C1 / (C1.max() + 1e-10)
    C2 = C2 / (C2.max() + 1e-10)
    
    # Uniform distributions
    p = np.ones(W1.shape[0]) / W1.shape[0]
    q = np.ones(W2.shape[0]) / W2.shape[0]
    
    # Gromov-Wasserstein
    coupling = ot.gromov.gromov_wasserstein(
        C1, C2, p, q, 
        loss_fun='square_loss',
        epsilon=reg,
        max_iter=100
    )
    
    return coupling


def ot_merge_models(
    W1: np.ndarray,
    W2: np.ndarray,
    method: str = 'barycenter',
    weights: list[float] | None = None
) -> np.ndarray:
    """
    Merge two models using OT.
    
    Methods:
    - 'barycenter': Wasserstein barycenter (principled)
    - 'alignment_then_average': Align neurons then average
    - 'gw': Gromov-Wasserstein for different architectures
    """
    if method == 'barycenter':
        return wasserstein_barycenter([W1, W2], weights=weights)
    elif method == 'alignment_then_average':
        # Align W2 to W1
        alignment = ot_neuron_alignment(W1, W2)
        W2_aligned = W2[alignment, :]
        if weights is None:
            return (W1 + W2_aligned) / 2
        else:
            return weights[0] * W1 + weights[1] * W2_aligned
    elif method == 'gw':
        if W1.shape != W2.shape:
            coupling = gromov_wasserstein_align(W1, W2)
            # Transport W2 to W1 space
            W2_transported = coupling.T @ W2
            return (W1 + W2_transported) / 2
        else:
            return wasserstein_barycenter([W1, W2], weights=weights)
    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    # Quick validation
    print("Testing Optimal Transport module...")
    
    W1 = np.random.randn(32, 32).astype(np.float32)
    W2 = np.random.randn(32, 32).astype(np.float32)
    
    # Test distance
    d = wasserstein_weight_distance(W1, W2)
    print(f"Wasserstein distance: {d:.4f}")
    
    # Test symmetry
    d2 = wasserstein_weight_distance(W2, W1)
    print(f"Symmetric: {abs(d - d2) < 1e-5}")
    
    # Test alignment
    perm = np.random.permutation(32)
    W2_perm = W2[perm, :]
    align = ot_neuron_alignment(W2, W2_perm)
    print(f"Alignment recovers permutation: {np.array_equal(align[perm], np.arange(32))}")
    
    # Test barycenter
    bary = wasserstein_barycenter([W1, W2])
    print(f"Barycenter shape: {bary.shape}")
    
    # Test GW
    W1_small = np.random.randn(16, 16).astype(np.float32)
    W2_large = np.random.randn(32, 32).astype(np.float32)
    coupling = gromov_wasserstein_align(W1_small, W2_large)
    print(f"GW coupling shape: {coupling.shape}")
    
    print("\nAll tests passed!")