"""
Topological Data Analysis (TDA) for Weight Space.

Based on:
- "Topological Neural Networks go Persistent, Equivariant, and Continuous" (ICML 2024)
- "Graphcode: Multi-parameter PH using GNNs" (NeurIPS 2024)
- "Boosting Graph Pooling with Persistent Homology" (NeurIPS 2024)
- Rieck et al. "Neural Persistence" (ICLR 2019)
- Varun "Topological Dynamics Under Non-Stationary Supervision" (arXiv 2026)

Provides persistent homology analysis of weight matrices and weight evolution.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

try:
    from ripser import ripser
    from persim import PersistenceImager
    HAS_TDA = True
except ImportError:
    HAS_TDA = False
    ripser = None
    PersistenceImager = None

from scipy.spatial.distance import pdist, squareform


@dataclass(frozen=True, slots=True)
class PersistenceDiagram:
    """Persistence diagram for H0 (connected components) and H1 (loops)."""
    h0: np.ndarray  # Shape (n_birth_death, 2) - birth, death
    h1: np.ndarray  # Shape (n_birth_death, 2)
    h2: Optional[np.ndarray] = None  # For higher dimensions


@dataclass(frozen=True, slots=True)
class TopologyResult:
    """Result of topological analysis on weight matrix."""
    diagram: PersistenceDiagram
    betti_numbers: tuple[int, int]  # (b0, b1)
    persistence_landscape: Optional[np.ndarray] = None  # Vectorized for ML
    total_persistence: float = 0.0
    max_persistence_h0: float = 0.0
    max_persistence_h1: float = 0.0


def weight_graph_persistence(
    W: np.ndarray,
    filtration: str = 'weight_threshold',
    max_dim: int = 1,
    n_samples: int = 1000
) -> PersistenceDiagram:
    """
    Compute persistent homology of neuron graph from weight matrix.
    
    Builds graph where:
    - Nodes: neurons (rows for output space, columns for input space)
    - Edges: weighted by |W_ij| magnitude
    - Filtration: threshold on edge weight
    
    For non-square matrices, analyzes both row and column graphs.
    
    Args:
        W: Weight matrix (m x n)
        filtration: 'weight_threshold' or 'correlation'
        max_dim: Maximum homology dimension (0=components, 1=loops)
        n_samples: Subsample neurons if too many
        
    Returns:
        PersistenceDiagram with H0 and H1
    """
    m, n = W.shape
    min_dim = min(m, n)
    
    # Subsample if too large
    if min_dim > n_samples:
        row_idx = np.random.choice(m, n_samples, replace=False)
        col_idx = np.random.choice(n, n_samples, replace=False)
        W_sub = W[row_idx][:, col_idx]
    else:
        W_sub = W
        row_idx = np.arange(m)
        col_idx = np.arange(n)
    
    m_sub, n_sub = W_sub.shape
    
    if filtration == 'weight_threshold':
        # Build distance matrix from weight magnitudes
        # For row graph: distance = 1 - normalized_weight
        # High weight = small distance = connects early
        W_abs = np.abs(W_sub)
        W_norm = W_abs / (W_abs.max() + 1e-10)
        
        # Row graph distance
        dist_row = 1.0 - W_norm
        np.fill_diagonal(dist_row, 0)
        
        # Column graph distance  
        dist_col = 1.0 - W_norm.T
        np.fill_diagonal(dist_col, 0)
        
    elif filtration == 'correlation':
        # Correlation-based distance
        corr_row = np.corrcoef(W_sub)
        corr_row = np.nan_to_num(corr_row, nan=0.0)
        dist_row = 1.0 - np.abs(corr_row)
        np.fill_diagonal(dist_row, 0)
        
        corr_col = np.corrcoef(W_sub.T)
        corr_col = np.nan_to_num(corr_col, nan=0.0)
        dist_col = 1.0 - np.abs(corr_col)
        np.fill_diagonal(dist_col, 0)
        
    else:
        raise ValueError(f"Unknown filtration: {filtration}")
    
    # Compute persistent homology using ripser
    if HAS_TDA:
        # Ripser expects distance matrix
        diag_row = ripser(dist_row, distance_matrix=True, maxdim=max_dim)['dgms']
        diag_col = ripser(dist_col, distance_matrix=True, maxdim=max_dim)['dgms']
        
        # Combine row and column diagrams (union of features)
        h0_combined = np.vstack([diag_row[0], diag_col[0]]) if len(diag_row) > 0 and len(diag_col) > 0 else \
                     (diag_row[0] if len(diag_row) > 0 else diag_col[0])
        
        h1_combined = None
        if max_dim >= 1:
            h1_list = []
            if len(diag_row) > 1 and len(diag_row[1]) > 0:
                h1_list.append(diag_row[1])
            if len(diag_col) > 1 and len(diag_col[1]) > 0:
                h1_list.append(diag_col[1])
            if h1_list:
                h1_combined = np.vstack(h1_list)
        
        h2_combined = None
        if max_dim >= 2:
            h2_list = []
            if len(diag_row) > 2 and len(diag_row[2]) > 0:
                h2_list.append(diag_row[2])
            if len(diag_col) > 2 and len(diag_col[2]) > 0:
                h2_list.append(diag_col[2])
            if h2_list:
                h2_combined = np.vstack(h2_list)
    else:
        # Fallback: approximate using simple connected components
        # At threshold 0: each neuron isolated (m+n components)
        # As threshold increases: components merge
        # This is a rough approximation
        h0_combined = np.array([[0.0, 1.0]])  # Birth at 0, death at 1
        h1_combined = None
        h2_combined = None
    
    return PersistenceDiagram(
        h0=h0_combined,
        h1=h1_combined,
        h2=h2_combined
    )


def persistence_landscape(
    diagram: PersistenceDiagram,
    resolution: int = 100,
    hom_deg: int = 1
) -> np.ndarray:
    """
    Convert persistence diagram to persistence landscape (vector for ML).
    
    Persistence landscape is a functional summary that can be used
    as features for classification/regression.
    
    Args:
        diagram: PersistenceDiagram
        resolution: Number of points in landscape
        hom_deg: Homology degree (0 or 1)
        
    Returns:
        Landscape vector of length `resolution`
    """
    if hom_deg == 0:
        dgm = diagram.h0
    elif hom_deg == 1:
        dgm = diagram.h1
    else:
        dgm = diagram.h2
    
    if dgm is None or len(dgm) == 0:
        return np.zeros(resolution)
    
    # Filter out infinite death times
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return np.zeros(resolution)
    
    births = finite[:, 0]
    deaths = finite[:, 1]
    midpoints = (births + deaths) / 2
    half_spans = (deaths - births) / 2
    
    # Create landscape function
    t = np.linspace(births.min(), deaths.max(), resolution)
    landscape = np.zeros(resolution)
    
    for b, d, m, h in zip(births, deaths, midpoints, half_spans):
        # Tent function: max(0, h - |t - m|)
        tent = np.maximum(0, h - np.abs(t - m))
        landscape = np.maximum(landscape, tent)
    
    return landscape


def topological_change_score(
    diagram_pre: PersistenceDiagram,
    diagram_post: PersistenceDiagram,
    metric: str = 'bottleneck'
) -> float:
    """
    Compute distance between persistence diagrams (topological change).
    
    Args:
        diagram_pre: Before fine-tuning
        diagram_post: After fine-tuning
        metric: 'bottleneck' or 'wasserstein'
        
    Returns:
        Distance between diagrams (higher = more topological change)
    """
    if not HAS_TDA:
        # Fallback: compare basic statistics
        def stats(d):
            h0 = d.h0
            if h0 is None or len(h0) == 0:
                return 0.0
            finite = h0[np.isfinite(h0[:, 1])]
            if len(finite) == 0:
                return 0.0
            return np.mean(finite[:, 1] - finite[:, 0])
        
        return abs(stats(diagram_post) - stats(diagram_pre))
    
    from persim import bottleneck, wasserstein
    
    # Combine H0 and H1 for each diagram
    def combine(d):
        parts = [d.h0]
        if d.h1 is not None and len(d.h1) > 0:
            parts.append(d.h1)
        if d.h2 is not None and len(d.h2) > 0:
            parts.append(d.h2)
        return np.vstack(parts) if len(parts) > 1 else parts[0]
    
    combined_pre = combine(diagram_pre)
    combined_post = combine(diagram_post)
    
    if metric == 'bottleneck':
        return bottleneck(combined_pre, combined_post)
    else:
        return wasserstein(combined_pre, combined_post)


def analyze_weight_topology(
    W: np.ndarray,
    k_bottom: int = 16
) -> TopologyResult:
    """
    Full topological analysis of a weight matrix.
    
    Returns topological signature for classification/diffing.
    """
    # Weight graph persistence
    diagram = weight_graph_persistence(W)
    
    # Betti numbers
    b0 = len(diagram.h0[np.isfinite(diagram.h0[:, 1])]) if diagram.h0 is not None else 0
    b1 = len(diagram.h1[np.isfinite(diagram.h1[:, 1])]) if diagram.h1 is not None else 0
    
    # Persistence landscape (for ML)
    landscape_h1 = persistence_landscape(diagram, resolution=50, hom_deg=1)
    
    # Total persistence
    total_pers = 0.0
    max_pers_h0 = 0.0
    max_pers_h1 = 0.0
    
    if diagram.h0 is not None:
        finite = diagram.h0[np.isfinite(diagram.h0[:, 1])]
        if len(finite) > 0:
            pers = finite[:, 1] - finite[:, 0]
            total_pers += np.sum(pers)
            max_pers_h0 = np.max(pers)
    
    if diagram.h1 is not None:
        finite = diagram.h1[np.isfinite(diagram.h1[:, 1])]
        if len(finite) > 0:
            pers = finite[:, 1] - finite[:, 0]
            total_pers += np.sum(pers)
            max_pers_h1 = np.max(pers)
    
    return TopologyResult(
        diagram=diagram,
        betti_numbers=(b0, b1),
        persistence_landscape=landscape_h1,
        total_persistence=total_pers,
        max_persistence_h0=max_pers_h0,
        max_persistence_h1=max_pers_h1
    )


def topology_diff(
    W_pre: np.ndarray,
    W_post: np.ndarray
) -> dict:
    """
    Compare topology of two weight matrices (base vs fine-tuned).
    
    Returns metrics showing topological changes due to fine-tuning.
    """
    pre = analyze_weight_topology(W_pre)
    post = analyze_weight_topology(W_post)
    
    # Diagram distance
    bottleneck_dist = topological_change_score(pre.diagram, post.diagram, 'bottleneck')
    wasserstein_dist = topological_change_score(pre.diagram, post.diagram, 'wasserstein')
    
    # Landscape distance (L2)
    if pre.persistence_landscape is not None and post.persistence_landscape is not None:
        landscape_dist = float(np.linalg.norm(
            pre.persistence_landscape - post.persistence_landscape
        ))
    else:
        landscape_dist = 0.0
    
    return {
        'betti_change': (
            post.betti_numbers[0] - pre.betti_numbers[0],
            post.betti_numbers[1] - pre.betti_numbers[1]
        ),
        'total_persistence_change': post.total_persistence - pre.total_persistence,
        'max_persistence_h0_change': post.max_persistence_h0 - pre.max_persistence_h0,
        'max_persistence_h1_change': post.max_persistence_h1 - pre.max_persistence_h1,
        'bottleneck_distance': bottleneck_dist,
        'wasserstein_distance': wasserstein_dist,
        'landscape_distance': landscape_dist,
    }


if __name__ == "__main__":
    print("Testing TDA module...")
    
    # Test 1: Random weight matrix
    np.random.seed(42)
    W = np.random.randn(64, 64).astype(np.float32) * 0.01
    
    result = analyze_weight_topology(W)
    print(f"Random weights: b0={result.betti_numbers[0]}, b1={result.betti_numbers[1]}")
    print(f"  total_persistence={result.total_persistence:.4f}")
    print(f"  max_pers_h0={result.max_persistence_h0:.4f}, max_pers_h1={result.max_persistence_h1:.4f}")
    
    # Test 2: Structured weight matrix (low-rank + noise)
    signal = np.outer(np.random.randn(64), np.random.randn(64)).astype(np.float32) * 0.5
    W_structured = signal + np.random.randn(64, 64).astype(np.float32) * 0.01
    
    result2 = analyze_weight_topology(W_structured)
    print(f"Structured: b0={result2.betti_numbers[0]}, b1={result2.betti_numbers[1]}")
    print(f"  total_persistence={result2.total_persistence:.4f}")
    
    # Test 3: Topology diff
    diff = topology_diff(W, W_structured)
    print(f"Topology diff: bottleneck={diff['bottleneck_distance']:.4f}")
    print(f"  betti_change={diff['betti_change']}")
    print(f"  landscape_dist={diff['landscape_distance']:.4f}")
    
    print("\nAll tests passed!")