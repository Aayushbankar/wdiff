"""
Tests for cross-domain matrix comparison module.

Tests cover:
1. Graphon cut distance (from Mathematics / Spectral Graph Theory)
2. Magnitude-normalized delta scores (from Bioinformatics / MELO)
3. Per-neuron displacement vectors (from Bioinformatics / ResiRuler)
4. Frobenius inner product alignment (from Neuroscience)
5. Uncertainty thresholding (from Bioinformatics / Protein DDMs)
6. Delta matrix correlation (from Bioinformatics / PDB Flex)
7. Integrated cross-domain analysis bundle
"""

import numpy as np
import pytest

from wdiff.engine.cross_domain import (
    analyze_cross_domain,
    delta_matrix_correlation,
    frobenius_alignment,
    magnitude_normalized_delta,
    per_neuron_displacement,
    row_col_l1_discrepancy,
    uncertainty_threshold,
)

# ============================================================================
# 1. Row/Column L1 Discrepancy Tests
# ============================================================================


def test_row_col_discrepancy_identical_matrices():
    """Discrepancy between identical matrices should be 0."""
    A = np.random.randn(32, 32).astype(np.float32)
    result = row_col_l1_discrepancy(A, A.copy(), n_permutations=0)
    assert result.max_l1_discrepancy == 0.0
    assert result.p_value is None
    assert result.n_permutations == 0


def test_row_col_discrepancy_all_ones_analytical():
    """All-ones matrix J_{3x5} vs zeros gives max(row_sum=5, col_sum=3) == 5.0 (not 15.0)."""
    A = np.ones((3, 5), dtype=np.float32)
    B = np.zeros((3, 5), dtype=np.float32)
    result = row_col_l1_discrepancy(A, B, n_permutations=0)
    assert result.max_l1_discrepancy == pytest.approx(5.0)


def test_row_col_discrepancy_different_matrices():
    """Discrepancy between different matrices should be > 0."""
    A = np.random.randn(32, 32).astype(np.float32)
    B = np.random.randn(32, 32).astype(np.float32) + 5.0  # Large offset
    result = row_col_l1_discrepancy(A, B, n_permutations=0)
    assert result.max_l1_discrepancy > 0.0


def test_row_col_discrepancy_permutation_calibration():
    """Row permutation search should produce valid p-values."""
    np.random.seed(42)
    A = np.random.randn(16, 16).astype(np.float32)
    B = A.copy() + np.random.randn(16, 16).astype(np.float32) * 0.1
    result = row_col_l1_discrepancy(A, B, n_permutations=20, random_state=42)
    assert result.max_l1_discrepancy >= 0.0
    assert result.p_value is not None
    assert 0.0 <= result.p_value <= 1.0
    assert result.n_permutations == 20
    assert result.null_mean >= 0.0
    assert result.null_std >= 0.0


def test_row_col_discrepancy_permutation_better_than_identity():
    """With permutations, the minimum discrepancy should be <= direct discrepancy."""
    np.random.seed(42)
    A = np.random.randn(20, 20).astype(np.float32)
    perm = np.random.permutation(20)
    B = A[perm, :].copy() + np.random.randn(20, 20).astype(np.float32) * 0.05
    result_direct = row_col_l1_discrepancy(A, B, n_permutations=0)
    result_perm = row_col_l1_discrepancy(A, B, n_permutations=30, random_state=42)
    assert result_perm.max_l1_discrepancy <= result_direct.max_l1_discrepancy + 1.0


def test_row_col_discrepancy_shape_mismatch():
    """Discrepancy should raise ValueError for mismatched shapes."""
    A = np.random.randn(10, 10).astype(np.float32)
    B = np.random.randn(10, 5).astype(np.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        row_col_l1_discrepancy(A, B, n_permutations=0)


def test_row_col_discrepancy_1d_input():
    """Discrepancy should handle 1D input by reshaping to 2D."""
    A = np.random.randn(16).astype(np.float32)
    B = np.random.randn(16).astype(np.float32)
    result = row_col_l1_discrepancy(A, B, n_permutations=0)
    assert result.max_l1_discrepancy >= 0.0


# ============================================================================
# 2. Magnitude-Normalized Delta Tests
# ============================================================================


def test_magnitude_normalized_delta_identical():
    """Normalized delta between identical matrices should be near zero."""
    W = np.random.randn(16, 16).astype(np.float32)
    result = magnitude_normalized_delta(np.zeros((16, 16), dtype=np.float32), W)
    assert result.mean_normalized_delta < 1e-6
    assert result.max_normalized_delta < 1e-6
    assert result.high_change_elements == 0


def test_magnitude_normalized_delta_large_change():
    """Large delta should produce high normalized values."""
    W = np.ones((16, 16), dtype=np.float32)
    delta = np.ones((16, 16), dtype=np.float32) * 5.0  # 500% change
    result = magnitude_normalized_delta(delta, W, sparsity_threshold=0.1)
    assert result.mean_normalized_delta > 4.0
    assert result.high_change_elements == 256  # All elements > 10% change


def test_magnitude_normalized_delta_epsilon():
    """Epsilon prevents zero division; median remains robust when partial zero reference inflates mean."""
    W = np.zeros((8, 8), dtype=np.float32)
    delta = np.ones((8, 8), dtype=np.float32)
    result = magnitude_normalized_delta(delta, W, epsilon=1e-8)
    assert result.max_normalized_delta == 1.0 / 1e-8

    W_mix = np.ones((8, 8), dtype=np.float32) * 2.0
    W_mix[0, 0] = 0.0
    delta_mix = np.ones((8, 8), dtype=np.float32) * 0.2
    res_mix = magnitude_normalized_delta(delta_mix, W_mix, epsilon=1e-8)
    assert res_mix.median_normalized_delta == pytest.approx(0.1, rel=1e-4)
    assert res_mix.mean_normalized_delta > 1000.0


def test_magnitude_normalized_delta_shape_mismatch():
    """Should raise ValueError for mismatched shapes."""
    W = np.random.randn(10, 10).astype(np.float32)
    delta = np.random.randn(10, 5).astype(np.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        magnitude_normalized_delta(delta, W)


# ============================================================================
# 3. Per-Neuron Displacement Tests
# ============================================================================


def test_per_neuron_displacement_zeros():
    """Zero delta should produce zero displacements."""
    delta = np.zeros((16, 16), dtype=np.float32)
    result = per_neuron_displacement(delta, axis=0)
    assert result.total_displacement == 0.0
    assert result.mean_displacement == 0.0
    assert result.std_displacement == 0.0
    assert np.all(result.displacement_magnitude == 0.0)


def test_per_neuron_displacement_axis_0():
    """Row-wise displacement should sum rows correctly."""
    delta = np.ones((4, 4), dtype=np.float32) * 2.0
    result = per_neuron_displacement(delta, axis=0)
    assert np.allclose(result.displacement_magnitude, np.sqrt(4) * 2.0)
    assert result.total_displacement == 4.0 * np.sqrt(4) * 2.0


def test_per_neuron_displacement_axis_1():
    """Column-wise displacement should sum columns correctly."""
    delta = np.ones((4, 4), dtype=np.float32) * 2.0
    result = per_neuron_displacement(delta, axis=1)
    assert np.allclose(result.displacement_magnitude, np.sqrt(4) * 2.0)


def test_per_neuron_displacement_top_k():
    """Top-k neurons should be correctly identified."""
    delta = np.zeros((10, 10), dtype=np.float32)
    delta[3, :] = 10.0  # Row 3 has large displacement
    delta[7, :] = 5.0  # Row 7 has medium displacement
    result = per_neuron_displacement(delta, axis=0, top_k=2)
    assert result.top_k_neurons[0] == 3
    assert result.top_k_neurons[1] == 7


def test_per_neuron_displacement_invalid_axis():
    """Invalid axis should raise ValueError."""
    delta = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="axis must be 0 or 1"):
        per_neuron_displacement(delta, axis=2)


# ============================================================================
# 4. Frobenius Alignment Tests
# ============================================================================


def test_frobenius_alignment_identical():
    """Identical deltas should have cosine_similarity = 1.0."""
    delta = np.random.randn(16, 16).astype(np.float32)
    result = frobenius_alignment(delta, delta.copy())
    assert abs(result.cosine_similarity - 1.0) < 1e-6
    assert result.alignment_quality == "high_alignment"


def test_frobenius_alignment_orthogonal():
    """Disjoint-support deltas should have cosine_similarity near 0 and low_alignment."""
    delta_a = np.zeros((16, 16), dtype=np.float32)
    delta_a[:8, :] = 1.0
    delta_b = np.zeros((16, 16), dtype=np.float32)
    delta_b[8:, :] = 1.0
    result = frobenius_alignment(delta_a, delta_b)
    assert abs(result.cosine_similarity) < 1e-6
    assert result.alignment_quality == "low_alignment"


def test_frobenius_alignment_anti_aligned():
    """Opposite deltas should have cosine_similarity = -1.0."""
    delta = np.random.randn(16, 16).astype(np.float32)
    result = frobenius_alignment(delta, -delta)
    assert abs(result.cosine_similarity - (-1.0)) < 1e-6
    assert result.alignment_quality == "high_anti_alignment"


def test_frobenius_alignment_zero_delta():
    """Zero delta should return orthogonal alignment."""
    delta_a = np.random.randn(8, 8).astype(np.float32)
    delta_b = np.zeros((8, 8), dtype=np.float32)
    result = frobenius_alignment(delta_a, delta_b)
    assert result.cosine_similarity == 0.0
    assert result.frobenius_inner_product == 0.0


def test_frobenius_alignment_shape_mismatch():
    """Should raise ValueError for mismatched shapes."""
    delta_a = np.random.randn(10, 10).astype(np.float32)
    delta_b = np.random.randn(10, 5).astype(np.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        frobenius_alignment(delta_a, delta_b)


# ============================================================================
# 5. Uncertainty Thresholding Tests
# ============================================================================


def test_uncertainty_threshold_pure_noise():
    """Pure Gaussian noise should have signal_fraction near k_sigma tail prob."""
    np.random.seed(42)
    delta = np.random.randn(100, 100).astype(np.float32) * 0.01
    result = uncertainty_threshold(delta, k_sigma=3.0)
    # For pure Gaussian noise, P(|X| > 3σ) ≈ 0.0027, but MAD estimation
    # on finite samples can be slightly higher. Allow up to 10%.
    assert 0.0 <= result.signal_fraction < 0.10
    assert result.noise_std > 0.0


def test_uncertainty_threshold_signal_present():
    """Delta with large signal should have high signal_fraction."""
    delta = np.zeros((50, 50), dtype=np.float32)
    delta[:25, :] = 5.0  # Large signal in half the matrix
    # Provide noise_std explicitly since MAD estimation on mixed signal+noise
    # would overestimate noise
    result = uncertainty_threshold(delta, noise_std=0.1, k_sigma=3.0)
    assert result.signal_fraction > 0.4  # About half should be signal


def test_uncertainty_threshold_custom_k_sigma():
    """Custom k_sigma should affect threshold and signal count."""
    delta = np.random.randn(50, 50).astype(np.float32) * 2.0
    result_1 = uncertainty_threshold(delta, k_sigma=1.0)
    result_3 = uncertainty_threshold(delta, k_sigma=3.0)
    assert result_1.uncertainty_threshold < result_3.uncertainty_threshold
    assert result_1.signal_fraction >= result_3.signal_fraction


def test_uncertainty_threshold_provided_noise_std():
    """Provided noise_std should be used directly."""
    delta = np.random.randn(20, 20).astype(np.float32)
    result = uncertainty_threshold(delta, noise_std=1.0, k_sigma=2.0)
    assert result.uncertainty_threshold == 2.0
    assert result.noise_std == 1.0


# ============================================================================
# 6. Delta Matrix Correlation Tests
# ============================================================================


def test_delta_matrix_correlation_identical():
    """Identical deltas should have correlation = 1.0."""
    delta = np.random.randn(16, 16).astype(np.float32)
    result = delta_matrix_correlation(delta, delta.copy(), method="pearson")
    assert abs(result - 1.0) < 1e-6


def test_delta_matrix_correlation_anti_aligned():
    """Opposite deltas should have correlation = -1.0."""
    delta = np.random.randn(16, 16).astype(np.float32)
    result = delta_matrix_correlation(delta, -delta, method="pearson")
    assert abs(result - (-1.0)) < 1e-6


def test_delta_matrix_correlation_uncorrelated():
    """Uncorrelated deltas should have correlation near 0."""
    np.random.seed(42)
    delta_a = np.random.randn(100, 100).astype(np.float32)
    delta_b = np.random.randn(100, 100).astype(np.float32)
    result = delta_matrix_correlation(delta_a, delta_b, method="pearson")
    assert abs(result) < 0.1


def test_delta_matrix_correlation_spearman():
    """Spearman correlation should work for monotonic transforms."""
    np.random.seed(42)
    delta_a = np.random.randn(20, 20).astype(np.float32)
    # Use square which is monotonic for positive values
    delta_a_pos = np.abs(delta_a)
    delta_b_sq = delta_a_pos**2  # Strictly monotonic for positive values
    result_spearman = delta_matrix_correlation(delta_a_pos, delta_b_sq, method="spearman")
    # Spearman should be 1.0 for monotonic transform
    assert abs(result_spearman - 1.0) < 1e-6


def test_delta_matrix_correlation_invalid_method():
    """Invalid method should raise ValueError."""
    delta_a = np.random.randn(4, 4).astype(np.float32)
    delta_b = np.random.randn(4, 4).astype(np.float32)
    with pytest.raises(ValueError, match="Unknown method"):
        delta_matrix_correlation(delta_a, delta_b, method="kendall")


# ============================================================================
# 7. Integrated Cross-Domain Analysis Tests
# ============================================================================


def test_analyze_cross_domain_basic():
    """Basic cross-domain analysis without compare_W omits row/col discrepancy."""
    np.random.seed(42)
    delta_W = np.random.randn(32, 32).astype(np.float32)
    result = analyze_cross_domain(delta_W, n_permutations=0, random_state=42)
    assert result.uncertainty is not None
    assert result.per_neuron_rows is not None
    assert result.per_neuron_cols is not None
    assert result.magnitude_normalized is None
    assert result.row_col_discrepancy is None


def test_analyze_cross_domain_with_reference():
    """Cross-domain analysis with reference weight should compute magnitude norm."""
    np.random.seed(42)
    delta_W = np.random.randn(32, 32).astype(np.float32)
    ref_W = np.random.randn(32, 32).astype(np.float32)
    result = analyze_cross_domain(delta_W, reference_W=ref_W, n_permutations=0)
    assert result.magnitude_normalized is not None
    assert result.magnitude_normalized.mean_normalized_delta >= 0.0


def test_analyze_cross_domain_with_permutations():
    """Cross-domain analysis with compare_W and permutations should calibrate discrepancy."""
    np.random.seed(42)
    delta_W = np.random.randn(16, 16).astype(np.float32)
    compare_W = np.random.randn(16, 16).astype(np.float32)
    result = analyze_cross_domain(delta_W, compare_W=compare_W, n_permutations=10, random_state=42)
    assert result.row_col_discrepancy is not None
    assert result.row_col_discrepancy.p_value is not None
    assert result.row_col_discrepancy.n_permutations == 10


# ============================================================================
# 8. Edge Cases
# ============================================================================


def test_cross_domain_1d_input():
    """1D input should be reshaped to 2D and processed."""
    delta = np.random.randn(16).astype(np.float32)
    result = analyze_cross_domain(delta, n_permutations=0)
    assert result.uncertainty is not None
    assert result.per_neuron_rows is not None


def test_cross_domain_3d_input():
    """3D input should be reshaped to 2D."""
    delta = np.random.randn(4, 8, 8).astype(np.float32)
    result = analyze_cross_domain(delta, n_permutations=0)
    assert result.uncertainty is not None


def test_magnitude_normalized_1d_input():
    """Magnitude normalized delta should handle 1D input."""
    W = np.random.randn(16).astype(np.float32)
    delta = np.random.randn(16).astype(np.float32)
    result = magnitude_normalized_delta(delta, W)
    assert result.mean_normalized_delta >= 0.0


def test_per_neuron_1d_input():
    """Per-neuron displacement should handle 1D input."""
    delta = np.random.randn(16).astype(np.float32)
    result = per_neuron_displacement(delta, axis=0)
    assert len(result.displacement_magnitude) == 16


def test_uncertainty_1d_input():
    """Uncertainty thresholding should handle 1D input."""
    delta = np.random.randn(100).astype(np.float32)
    result = uncertainty_threshold(delta, k_sigma=3.0)
    assert 0.0 <= result.signal_fraction <= 1.0


def test_frobenius_1d_input():
    """Frobenius alignment should handle 1D input."""
    delta_a = np.random.randn(16).astype(np.float32)
    delta_b = np.random.randn(16).astype(np.float32)
    result = frobenius_alignment(delta_a, delta_b)
    assert -1.0 <= result.cosine_similarity <= 1.0


def test_delta_correlation_1d_input():
    """Delta matrix correlation should handle 1D input."""
    delta_a = np.random.randn(100).astype(np.float32)
    delta_b = np.random.randn(100).astype(np.float32)
    result = delta_matrix_correlation(delta_a, delta_b, method="pearson")
    assert -1.0 <= result <= 1.0
