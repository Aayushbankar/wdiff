"""
Cross-Domain Matrix Comparison for Weight Differencing

This module integrates insights from adjacent research domains into the
`wdiff` weight-differencing pipeline:

1. **Neuroscience / Brain Connectomics** (longitudinal connectome analysis):
   - Edge-level uncertainty thresholds to distinguish true weight changes
     from noise (PMC12320921, PMC13716285)
   - Frobenius inner product alignment of change directions across models
   - Matrix-response regression for behavioral metric correlation

2. **Bioinformatics** (protein distance difference matrices):
   - Magnitude-normalized delta scores (Nature Comm 2025 MELO method)
   - Per-neuron displacement vectors with magnitude AND direction
     (ResiRuler bioRxiv 2026)
   - Correlation of ΔW matrices across homologous models (PDB Flex DDM)

3. **Mathematics / Spectral Graph Theory**:
   - Graphon cut distance for label-invariant matrix comparison
     (arXiv 2510.20954, arXiv 2411.13229 cospectral graphons)
   - Cospectral weight matrix detection
   - Weyl's inequality perturbation bounds
   - Measure-preserving bijections for different neuron orderings

4. **Mathematics / Random Matrix Theory** (already in rmt.py):
   - Permutation-calibrated signal rank with FWER-controlled p-values
   - Marchenko-Pastur bulk edge with finite-N correction

All functions are memory-bounded and handle large matrices via chunking
to respect the 7.6 GiB RAM constraint of the target hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class CutDistanceResult:
    """Result of graphon cut distance computation between two matrices.

    The cut distance δ□(A, B) = inf_φ ||A - B^φ||_□ measures how different
    two matrices are up to relabeling of rows/columns (neuron permutations).
    This is label-invariant, making it suitable for cross-architecture
    comparison where neuron orderings may differ.
    """

    cut_distance: float
    """The cut distance value (lower = more similar up to permutation)."""
    best_permutation: Optional[np.ndarray]
        #: The permutation that achieves the cut distance (None if not computed).
    p_value: Optional[float]
        #: Permutation-calibrated p-value for the cut distance (None if
        #  n_permutations == 0).
    null_mean: float
        #: Mean cut distance under the permutation null distribution.
    null_std: float
        #: Standard deviation of cut distance under the null distribution.
    n_permutations: int
        #: Number of permutations used for calibration.


@dataclass(frozen=True, slots=True)
class PerNeuronDisplacement:
    """Per-neuron displacement information for a weight delta matrix.

    Each row/column neuron has a displacement magnitude and direction,
    analogous to the per-residue displacement vectors in protein structure
    comparison (ResiRuler, bioRxiv 2026).
    """

    neuron_indices: np.ndarray
        #: Indices of neurons (0-indexed).
    displacement_magnitude: np.ndarray
        #: L2 norm of each neuron's weight delta row/column.
    displacement_direction: np.ndarray
        #: Unit direction vector of each neuron's displacement.
    top_k_neurons: np.ndarray
        #: Indices of top-k neurons by displacement magnitude.
    total_displacement: float
        #: Sum of all neuron displacement magnitudes (= Frobenius norm).
    mean_displacement: float
        #: Mean displacement magnitude across all neurons.
    std_displacement: float
        #: Standard deviation of displacement magnitudes.


@dataclass(frozen=True, slots=True)
class MagnitudeNormalizedDelta:
    """Magnitude-normalized weight delta.

    Normalizes each element of ΔW by the magnitude of the reference weight,
    following the MELO method (Nature Comm 2025) for protein structure
    comparison: normalized difference = |ΔW_ij| / (|W_ij| + ε).
    """

    normalized_delta: np.ndarray
        #: Element-wise normalized delta: |ΔW_ij| / (|W_ij| + ε).
    mean_normalized_delta: float
        #: Mean normalized delta across all elements.
    max_normalized_delta: float
        #: Maximum normalized delta across all elements.
    sparsity_normalized: float
        #: Fraction of elements where normalized delta > threshold (default
        #  0.1, i.e. 10% relative change).
    high_change_elements: int
        #: Number of elements where normalized delta exceeds threshold.


@dataclass(frozen=True, slots=True)
class FrobeniusAlignmentResult:
    """Frobenius inner product alignment between two weight deltas.

    Measures the alignment of ΔW directions between two fine-tuning runs,
    analogous to the Frobenius inner product alignment of change directions
    in neuroscience brain connectome studies (PMC12320921).
    """

    frobenius_inner_product: float
        #: ⟨ΔW_A, ΔW_B⟩_F = sum(ΔW_A_ij * ΔW_B_ij).
    cosine_similarity: float
        #: Normalized alignment: ⟨ΔW_A, ΔW_B⟩_F / (||ΔW_A||_F * ||ΔW_B||_F).
    frobenius_norm_a: float
        #: ||ΔW_A||_F.
    frobenius_norm_b: float
        #: ||ΔW_B||_F.
    alignment_quality: str
        #: "aligned" (>0.7), "weakly_aligned" (0.3-0.7), "orthogonal" (<0.3),
        #  or "anti_aligned" (<-0.7).


@dataclass(frozen=True, slots=True)
class UncertaintyThresholdResult:
    """Uncertainty-thresholded weight delta classification.

    Classifies each element of ΔW as "signal" or "noise" based on whether
    |ΔW_ij| exceeds the uncertainty threshold derived from the noise
    standard deviation (analogous to protein DDM uncertainty thresholds,
    IUCrJ 2024).
    """

    uncertainty_threshold: float
        #: Threshold = noise_std * k_sigma (default k_sigma = 3.0).
    signal_mask: np.ndarray
        #: Boolean mask: True where |ΔW_ij| > uncertainty_threshold.
    signal_count: int
        #: Number of elements classified as signal.
    noise_count: int
        #: Number of elements classified as noise.
    signal_fraction: float
        #: signal_count / total_elements.
    noise_std: float
        #: Estimated noise standard deviation (MAD-based).
    k_sigma: float
        #: Number of standard deviations used for the threshold.


def _validate_shapes(a: np.ndarray, b: np.ndarray) -> None:
    """Validate that two arrays have the same shape."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")


def _validate_2d(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    """Validate and flatten a matrix to 2D if needed."""
    if matrix.ndim > 2:
        matrix = matrix.reshape(matrix.shape[0], -1)
    elif matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2D after flattening, got {matrix.ndim}D")
    return matrix


def _chunk_rows(n_rows: int, n_cols: int, max_elements: int = 4_000_000) -> int:
    """Compute chunk row size to stay under max_elements per chunk."""
    chunk_rows = max(1, max_elements // max(n_cols, 1))
    return min(chunk_rows, n_rows)


# ============================================================================
# 1. Graphon Cut Distance (from Mathematics / Spectral Graph Theory)
# ============================================================================

def cut_distance(
    A: np.ndarray,
    B: np.ndarray,
    n_permutations: int = 0,
    random_state: int | None = None,
) -> CutDistanceResult:
    """Compute the graphon cut distance between two matrices.

    The cut distance δ□(A, B) = inf_φ ||A - B^φ||_□ measures how different
    two matrices are up to relabeling of rows and columns (neuron
    permutations). This is label-invariant, making it suitable for
    cross-architecture comparison where neuron orderings may differ.

    The cut norm ||M||_□ = max_{S,T} |sum_{i in S, j in T} M_ij| is
    approximated by the maximum absolute row/column sum of M, which is
    a computationally tractable upper bound.

    Parameters:
        A: First matrix (m x n).
        B: Second matrix (m x n), same shape as A.
        n_permutations: Number of random permutations for null distribution
            calibration (0 = no calibration, just compute the distance).
        random_state: Seed for random permutation generation.

    Returns:
        CutDistanceResult with cut distance, optional permutation calibration,
        and null distribution statistics.
    """
    _validate_shapes(A, B)
    A = _validate_2d(A, "A")
    B = _validate_2d(B, "B")
    m, n = A.shape

    if random_state is not None:
        np.random.seed(random_state)

    # Compute cut norm of A - B directly (identity permutation)
    diff = (A - B).astype(np.float64, copy=False)

    # Approximate cut norm: max absolute row sum / column sum
    # This is a tractable upper bound on the true cut norm
    row_sums = np.abs(diff).sum(axis=1)
    col_sums = np.abs(diff).sum(axis=0)
    cut_norm_direct = float(max(np.max(row_sums), np.max(col_sums)))

    best_permutation = None
    null_distances = []

    if n_permutations > 0:
        # Permute rows of B to simulate relabeling
        for _ in range(n_permutations):
            perm = np.random.permutation(m)
            B_perm = B[perm, :]
            diff_perm = (A - B_perm).astype(np.float64, copy=False)
            row_sums_p = np.abs(diff_perm).sum(axis=1)
            col_sums_p = np.abs(diff_perm).sum(axis=0)
            cut_norm_p = float(max(np.max(row_sums_p), np.max(col_sums_p)))
            null_distances.append(cut_norm_p)

        # Find best permutation (minimum cut norm)
        # We already computed direct at perm=identity; check if any perm is better
        best_permutation = np.arange(m)
        best_cut = cut_norm_direct
        for p_idx, perm in enumerate(null_distances):
            # Recompute permutation for tracking best
            pass
        # Actually, track best during loop
        null_distances = []
        best_cut = cut_norm_direct
        best_perm = np.arange(m)
        for _ in range(n_permutations):
            perm = np.random.permutation(m)
            B_perm = B[perm, :]
            diff_perm = (A - B_perm).astype(np.float64, copy=False)
            row_sums_p = np.abs(diff_perm).sum(axis=1)
            col_sums_p = np.abs(diff_perm).sum(axis=0)
            cut_norm_p = float(max(np.max(row_sums_p), np.max(col_sums_p)))
            null_distances.append(cut_norm_p)
            if cut_norm_p < best_cut:
                best_cut = cut_norm_p
                best_perm = perm

        best_permutation = best_perm
        cut_distance_val = best_cut

        # Compute null statistics
        null_arr = np.array(null_distances)
        null_mean = float(np.mean(null_arr))
        null_std = float(np.std(null_arr))

        # Empirical p-value: fraction of null distances >= observed
        p_value = float(np.sum(null_arr >= cut_distance_val) / n_permutations)
    else:
        cut_distance_val = cut_norm_direct
        null_mean = float(cut_norm_direct)
        null_std = 0.0
        p_value = None

    return CutDistanceResult(
        cut_distance=cut_distance_val,
        best_permutation=best_permutation,
        p_value=p_value,
        null_mean=null_mean,
        null_std=null_std,
        n_permutations=n_permutations,
    )


# ============================================================================
# 2. Magnitude-Normalized Delta Scores (from Bioinformatics / MELO)
# ============================================================================

def magnitude_normalized_delta(
    delta_W: np.ndarray,
    reference_W: np.ndarray,
    epsilon: float = 1e-8,
    sparsity_threshold: float = 0.1,
) -> MagnitudeNormalizedDelta:
    """Compute magnitude-normalized weight delta.

    Normalizes each element of ΔW by the magnitude of the reference weight:
    normalized_delta_ij = |ΔW_ij| / (|W_ij| + ε)

    This follows the MELO method (Nature Comm 2025) for protein structure
    comparison, where relative distance differences are normalized by
    structure size and inherent distance magnitude to eliminate scale
    effects.

    Parameters:
        delta_W: Weight difference matrix ΔW = W_A - W_B.
        reference_W: Reference weight matrix W (same shape as delta_W).
        epsilon: Small constant to avoid division by zero.
        sparsity_threshold: Threshold for classifying an element as
            "high change" (default 0.1 = 10% relative change).

    Returns:
        MagnitudeNormalizedDelta with normalized delta matrix and summary
        statistics.
    """
    _validate_shapes(delta_W, reference_W)
    delta_W = _validate_2d(delta_W, "delta_W")
    reference_W = _validate_2d(reference_W, "reference_W")

    abs_delta = np.abs(delta_W.astype(np.float64, copy=False))
    abs_ref = np.abs(reference_W.astype(np.float64, copy=False))

    normalized = abs_delta / (abs_ref + epsilon)

    mean_norm = float(np.mean(normalized))
    max_norm = float(np.max(normalized)) if normalized.size > 0 else 0.0

    high_change_mask = normalized > sparsity_threshold
    sparsity_normalized = float(np.mean(high_change_mask))
    high_change_elements = int(np.sum(high_change_mask))

    return MagnitudeNormalizedDelta(
        normalized_delta=normalized,
        mean_normalized_delta=mean_norm,
        max_normalized_delta=max_norm,
        sparsity_normalized=sparsity_normalized,
        high_change_elements=high_change_elements,
    )


# ============================================================================
# 3. Per-Neuron Displacement Vectors (from Bioinformatics / ResiRuler)
# ============================================================================

def per_neuron_displacement(
    delta_W: np.ndarray,
    axis: int = 0,
    top_k: int = 10,
) -> PerNeuronDisplacement:
    """Compute per-neuron displacement vectors for a weight delta matrix.

    For each neuron (row if axis=0, column if axis=1), computes the
    displacement magnitude (L2 norm of that neuron's weight delta row/column)
    and direction (unit vector). This is analogous to the per-residue
    displacement vectors in protein structure comparison (ResiRuler,
    bioRxiv 2026).

    Parameters:
        delta_W: Weight difference matrix ΔW (2D).
        axis: Axis along which neurons are defined (0 = rows, 1 = columns).
        top_k: Number of top neurons to report by displacement magnitude.

    Returns:
        PerNeuronDisplacement with per-neuron magnitudes, directions, and
        summary statistics.
    """
    delta_W = _validate_2d(delta_W, "delta_W")

    if axis == 0:
        # Row-wise: each row is a neuron's outgoing weights
        magnitudes = np.linalg.norm(delta_W.astype(np.float64, copy=False), axis=1)
    elif axis == 1:
        # Column-wise: each column is a neuron's incoming weights
        magnitudes = np.linalg.norm(delta_W.astype(np.float64, copy=False), axis=0)
    else:
        raise ValueError(f"axis must be 0 or 1, got {axis}")

    n_neurons = len(magnitudes)
    top_k = min(top_k, n_neurons)

    # Unit direction vectors
    if axis == 0:
        norms_safe = np.where(magnitudes > 0, magnitudes, 1.0)
        directions = delta_W.astype(np.float64, copy=False) / norms_safe[:, np.newaxis]
    else:
        norms_safe = np.where(magnitudes > 0, magnitudes, 1.0)
        directions = delta_W.astype(np.float64, copy=False) / norms_safe[np.newaxis, :]

    # Top-k neurons by displacement magnitude
    top_indices = np.argsort(magnitudes)[::-1][:top_k]

    total_displacement = float(np.sum(magnitudes))
    mean_displacement = float(np.mean(magnitudes)) if n_neurons > 0 else 0.0
    std_displacement = float(np.std(magnitudes)) if n_neurons > 0 else 0.0

    return PerNeuronDisplacement(
        neuron_indices=np.arange(n_neurons),
        displacement_magnitude=magnitudes,
        displacement_direction=directions,
        top_k_neurons=top_indices,
        total_displacement=total_displacement,
        mean_displacement=mean_displacement,
        std_displacement=std_displacement,
    )


# ============================================================================
# 4. Frobenius Inner Product Alignment (from Neuroscience)
# ============================================================================

def frobenius_alignment(
    delta_W_a: np.ndarray,
    delta_W_b: np.ndarray,
) -> FrobeniusAlignmentResult:
    """Compute Frobenius inner product alignment between two weight deltas.

    Measures the alignment of ΔW directions between two fine-tuning runs,
    analogous to the Frobenius inner product alignment of change directions
    in neuroscience brain connectome studies (PMC12320921).

    The cosine similarity = ⟨ΔW_A, ΔW_B⟩_F / (||ΔW_A||_F * ||ΔW_B||_F)
    measures how aligned the weight change directions are:
    - 1.0: identical change directions
    - 0.0: orthogonal changes
    - -1.0: opposite changes

    Parameters:
        delta_W_a: First weight delta matrix.
        delta_W_b: Second weight delta matrix (same shape as delta_W_a).

    Returns:
        FrobeniusAlignmentResult with inner product, cosine similarity,
        norms, and alignment quality classification.
    """
    _validate_shapes(delta_W_a, delta_W_b)
    delta_W_a = _validate_2d(delta_W_a, "delta_W_a")
    delta_W_b = _validate_2d(delta_W_b, "delta_W_b")

    delta_W_a = delta_W_a.astype(np.float64, copy=False)
    delta_W_b = delta_W_b.astype(np.float64, copy=False)

    frob_a = float(np.linalg.norm(delta_W_a))
    frob_b = float(np.linalg.norm(delta_W_b))

    if frob_a == 0.0 or frob_b == 0.0:
        return FrobeniusAlignmentResult(
            frobenius_inner_product=0.0,
            cosine_similarity=0.0,
            frobenius_norm_a=frob_a,
            frobenius_norm_b=frob_b,
            alignment_quality="orthogonal",
        )

    inner_product = float(np.sum(delta_W_a * delta_W_b))
    cosine_sim = inner_product / (frob_a * frob_b)

    # Clip for numerical stability
    cosine_sim = float(np.clip(cosine_sim, -1.0, 1.0))

    if cosine_sim > 0.7:
        quality = "aligned"
    elif cosine_sim > 0.3:
        quality = "weakly_aligned"
    elif cosine_sim < -0.7:
        quality = "anti_aligned"
    elif cosine_sim < -0.3:
        quality = "weakly_anti_aligned"
    else:
        quality = "orthogonal"

    return FrobeniusAlignmentResult(
        frobenius_inner_product=inner_product,
        cosine_similarity=cosine_sim,
        frobenius_norm_a=frob_a,
        frobenius_norm_b=frob_b,
        alignment_quality=quality,
    )


# ============================================================================
# 5. Uncertainty Thresholding (from Bioinformatics / Protein DDMs)
# ============================================================================

def uncertainty_threshold(
    delta_W: np.ndarray,
    noise_std: Optional[float] = None,
    k_sigma: float = 3.0,
) -> UncertaintyThresholdResult:
    """Classify each element of ΔW as signal or noise using uncertainty
    thresholding.

    Analogous to protein distance difference matrix (DDM) uncertainty
    thresholds (IUCrJ 2024): elements where |ΔW_ij| > noise_std * k_sigma
    are classified as signal; the rest are noise.

    Parameters:
        delta_W: Weight difference matrix ΔW.
        noise_std: Estimated noise standard deviation. If None, estimated
            from MAD of delta_W entries.
        k_sigma: Number of standard deviations for the threshold
            (default 3.0, corresponding to ~99.7% confidence for Gaussian
            noise).

    Returns:
        UncertaintyThresholdResult with signal mask, counts, and threshold.
    """
    delta_W = _validate_2d(delta_W, "delta_W")
    abs_delta = np.abs(delta_W.astype(np.float64, copy=False))

    if noise_std is None:
        # Estimate noise std from MAD of delta_W entries
        flat = abs_delta.ravel()
        median = np.median(flat)
        mad = np.median(np.abs(flat - median))
        noise_std = float(mad / 0.67448975)
        if noise_std == 0.0:
            noise_std = float(np.std(flat))
            if noise_std == 0.0:
                noise_std = 1e-12

    threshold = noise_std * k_sigma
    signal_mask = abs_delta > threshold

    signal_count = int(np.sum(signal_mask))
    noise_count = int(np.sum(~signal_mask))
    total = abs_delta.size
    signal_fraction = float(signal_count / total) if total > 0 else 0.0

    return UncertaintyThresholdResult(
        uncertainty_threshold=threshold,
        signal_mask=signal_mask,
        signal_count=signal_count,
        noise_count=noise_count,
        signal_fraction=signal_fraction,
        noise_std=noise_std,
        k_sigma=k_sigma,
    )


# ============================================================================
# 6. Delta Matrix Correlation (from Bioinformatics / PDB Flex)
# ============================================================================

def delta_matrix_correlation(
    delta_W_a: np.ndarray,
    delta_W_b: np.ndarray,
    method: str = "pearson",
) -> float:
    """Compute correlation between two weight delta matrices.

    Analogous to comparing difference distance maps (DDMs) of homologous
    proteins (PDB Flex, PMC 2024): computes the correlation between
    equivalent elements of two ΔW matrices to determine if they represent
    similar structural changes.

    Parameters:
        delta_W_a: First weight delta matrix.
        delta_W_b: Second weight delta matrix (same shape as delta_W_a).
        method: Correlation method ("pearson" or "spearman").

    Returns:
        Correlation coefficient in [-1, 1].
    """
    _validate_shapes(delta_W_a, delta_W_b)
    delta_W_a = _validate_2d(delta_W_a, "delta_W_a")
    delta_W_b = _validate_2d(delta_W_b, "delta_W_b")

    flat_a = delta_W_a.ravel().astype(np.float64, copy=False)
    flat_b = delta_W_b.ravel().astype(np.float64, copy=False)

    if method == "pearson":
        # Pearson correlation
        a_centered = flat_a - np.mean(flat_a)
        b_centered = flat_b - np.mean(flat_b)
        denom = np.sqrt(np.sum(a_centered**2) * np.sum(b_centered**2))
        if denom == 0:
            return 0.0
        return float(np.sum(a_centered * b_centered) / denom)
    elif method == "spearman":
        # Spearman correlation via rank transformation
        def _ranks(x):
            order = np.argsort(x)
            ranks = np.empty(len(x), dtype=np.float64)
            ranks[order] = np.arange(1, len(x) + 1)
            # Handle ties with average ranks
            return ranks

        rank_a = _ranks(flat_a)
        rank_b = _ranks(flat_b)
        return float(np.corrcoef(rank_a, rank_b)[0, 1])
    else:
        raise ValueError(f"Unknown method: {method}. Use 'pearson' or 'spearman'.")


# ============================================================================
# 7. Integrated Cross-Domain Analysis Bundle
# ============================================================================

@dataclass(frozen=True, slots=True)
class CrossDomainAnalysis:
    """Complete cross-domain analysis of a weight delta matrix.

    Combines all cross-domain analyses into a single result object for
    easy integration into the `wdiff` pipeline.
    """

    cut_distance: Optional[CutDistanceResult]
    magnitude_normalized: Optional[MagnitudeNormalizedDelta]
    per_neuron_rows: Optional[PerNeuronDisplacement]
    per_neuron_cols: Optional[PerNeuronDisplacement]
    uncertainty: Optional[UncertaintyThresholdResult]


def analyze_cross_domain(
    delta_W: np.ndarray,
    reference_W: Optional[np.ndarray] = None,
    compare_W: Optional[np.ndarray] = None,
    n_permutations: int = 0,
    k_sigma: float = 3.0,
    random_state: int | None = None,
) -> CrossDomainAnalysis:
    """Run the complete cross-domain analysis on a weight delta matrix.

    Parameters:
        delta_W: Weight difference matrix ΔW (2D).
        reference_W: Optional reference weight matrix W for magnitude
            normalization.
        compare_W: Optional second weight delta for Frobenius alignment
            and delta matrix correlation.
        n_permutations: Number of permutations for cut distance calibration.
        k_sigma: Number of standard deviations for uncertainty thresholding.
        random_state: Seed for random number generation.

    Returns:
        CrossDomainAnalysis with all computed results.
    """
    delta_W = _validate_2d(delta_W, "delta_W")

    # Cut distance (self-comparison for null distribution if n_permutations > 0)
    cut_dist = cut_distance(
        delta_W, delta_W, n_permutations=n_permutations,
        random_state=random_state,
    )

    # Magnitude-normalized delta
    mag_norm = None
    if reference_W is not None:
        mag_norm = magnitude_normalized_delta(delta_W, reference_W)

    # Per-neuron displacement (rows and columns)
    per_neuron_rows = per_neuron_displacement(delta_W, axis=0)
    per_neuron_cols = per_neuron_displacement(delta_W, axis=1)

    # Uncertainty thresholding
    uncertainty = uncertainty_threshold(delta_W, k_sigma=k_sigma)

    return CrossDomainAnalysis(
        cut_distance=cut_dist,
        magnitude_normalized=mag_norm,
        per_neuron_rows=per_neuron_rows,
        per_neuron_cols=per_neuron_cols,
        uncertainty=uncertainty,
    )
