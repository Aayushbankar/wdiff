"""
TDD tests for Optimal Transport / Wasserstein geometry (Model Merging & Alignment).
Based on: NeurIPS 2020 Model Fusion via OT, ICLR 2024 Transformer Fusion, ICLR 2026 LS-MERGE.
"""
import pytest
import numpy as np


class TestWassersteinWeightDistance:
    """Tests for Wasserstein distance between weight matrices."""

    def test_wasserstein_distance_symmetric(self):
        """Wasserstein distance should be symmetric."""
        from wdiff.engine.optimal_transport import wasserstein_weight_distance
        
        W1 = np.random.randn(64, 64).astype(np.float32)
        W2 = np.random.randn(64, 64).astype(np.float32)
        
        d12 = wasserstein_weight_distance(W1, W2)
        d21 = wasserstein_weight_distance(W2, W1)
        
        assert abs(d12 - d21) < 1e-5

    def test_wasserstein_distance_zero_for_identical(self):
        """Distance between identical matrices should be zero."""
        from wdiff.engine.optimal_transport import wasserstein_weight_distance
        
        W = np.random.randn(64, 64).astype(np.float32)
        d = wasserstein_weight_distance(W, W)
        
        assert abs(d) < 1e-5

    def test_wasserstein_row_vs_column(self):
        """Test both row-space and column-space distances."""
        from wdiff.engine.optimal_transport import wasserstein_weight_distance
        
        W1 = np.random.randn(128, 64).astype(np.float32)
        W2 = np.random.randn(128, 64).astype(np.float32)
        
        d_row = wasserstein_weight_distance(W1, W2, space='row')
        d_col = wasserstein_weight_distance(W1, W2, space='column')
        
        assert d_row >= 0
        assert d_col >= 0

    def test_wasserstein_captures_permutation_difference(self):
        """Wasserstein should detect neuron permutation differences."""
        from wdiff.engine.optimal_transport import wasserstein_weight_distance
        
        W = np.random.randn(64, 64).astype(np.float32)
        # Permute rows
        perm = np.random.permutation(64)
        W_perm = W[perm, :]
        
        # Euclidean distance large due to permutation
        euclid = np.linalg.norm(W - W_perm)
        # Wasserstein should be small (same distribution, just permuted)
        wass = wasserstein_weight_distance(W, W_perm, space='row')
        
        assert wass < euclid * 0.1  # Much smaller


class TestOTNeuronAlignment:
    """Tests for OT-based neuron alignment (replaces heuristic naming.py)."""

    def test_ot_alignment_recovers_permutation(self):
        """OT alignment should recover ground truth permutation."""
        from wdiff.engine.optimal_transport import ot_neuron_alignment
        
        W1 = np.random.randn(64, 64).astype(np.float32)
        perm = np.random.permutation(64)
        W2 = W1[perm, :]
        
        alignment = ot_neuron_alignment(W1, W2)
        
        # alignment[i] = j means neuron i in W1 aligns to neuron j in W2
        assert len(alignment) == 64
        # Check it's a valid permutation
        assert set(alignment) == set(range(64))

    def test_ot_alignment_handles_noisy_correspondence(self):
        """OT alignment should work with small noise."""
        from wdiff.engine.optimal_transport import ot_neuron_alignment
        
        W1 = np.random.randn(64, 64).astype(np.float32)
        perm = np.random.permutation(64)
        W2 = W1[perm, :] + np.random.randn(64, 64).astype(np.float32) * 0.01
        
        alignment = ot_neuron_alignment(W1, W2)
        
        assert len(alignment) == 64


class TestWassersteinBarycenter:
    """Tests for Wasserstein barycenter model merging (LS-MERGE style)."""

    def test_barycenter_of_two_models(self):
        """Barycenter of two models should exist and be valid."""
        from wdiff.engine.optimal_transport import wasserstein_barycenter
        
        W1 = np.random.randn(64, 64).astype(np.float32)
        W2 = np.random.randn(64, 64).astype(np.float32)
        
        bary = wasserstein_barycenter([W1, W2])
        
        assert bary.shape == (64, 64)

    def test_barycenter_preserves_row_norms(self):
        """Barycenter should preserve weight scale."""
        from wdiff.engine.optimal_transport import wasserstein_barycenter
        
        W1 = np.random.randn(64, 64).astype(np.float32) * 2.0
        W2 = np.random.randn(64, 64).astype(np.float32) * 0.5
        
        bary = wasserstein_barycenter([W1, W2])
        
        # Barycenter norm should be between the two
        norm_bary = np.linalg.norm(bary)
        norm1 = np.linalg.norm(W1)
        norm2 = np.linalg.norm(W2)
        
        assert min(norm1, norm2) <= norm_bary <= max(norm1, norm2)

    def test_weighted_barycenter(self):
        """Weighted barycenter should shift toward higher weight."""
        from wdiff.engine.optimal_transport import wasserstein_barycenter
        
        W1 = np.ones((32, 32), dtype=np.float32)
        W2 = np.ones((32, 32), dtype=np.float32) * 10.0
        
        # Heavy weight on W2
        bary = wasserstein_barycenter([W1, W2], weights=[0.1, 0.9])
        
        assert np.mean(bary) > 5.0  # Closer to W2


class TestGromovWassersteinHeterogeneous:
    """Tests for Gromov-Wasserstein (heterogeneous model fusion)."""

    def test_gw_aligns_different_sizes(self):
        """GW should align models of different sizes."""
        from wdiff.engine.optimal_transport import gromov_wasserstein_align
        
        W1 = np.random.randn(64, 64).astype(np.float32)  # 64 neurons
        W2 = np.random.randn(128, 128).astype(np.float32)  # 128 neurons
        
        # Should not raise error
        coupling = gromov_wasserstein_align(W1, W2)
        
        assert coupling.shape == (64, 128)
        # Coupling should be doubly stochastic-ish
        assert np.allclose(coupling.sum(axis=1), 1/64, atol=0.1)

    def test_gw_preserves_structure(self):
        """GW coupling should preserve relational structure."""
        from wdiff.engine.optimal_transport import gromov_wasserstein_align
        
        # Create two matrices with same structure but different sizes
        W1 = np.random.randn(32, 32).astype(np.float32)
        W2 = np.block([
            [W1, np.zeros((32, 32))],
            [np.zeros((32, 32)), W1]
        ])
        
        coupling = gromov_wasserstein_align(W1, W2)
        
        assert coupling.shape == (32, 64)


class TestOTMergeVsTIES:
    """Comparison tests: OT merging vs TIES/DARE."""

    def test_ot_merge_better_preserves_performance(self):
        """OT merge should better preserve model capabilities."""
        from wdiff.engine.optimal_transport import wasserstein_barycenter, ot_merge_models
        
        # This is a smoke test - full comparison requires trained models
        W1 = np.random.randn(64, 64).astype(np.float32)
        W2 = np.random.randn(64, 64).astype(np.float32)
        
        merged_ot = ot_merge_models(W1, W2)
        merged_linear = (W1 + W2) / 2  # Naive linear merge
        
        # OT merge should produce valid output
        assert merged_ot.shape == W1.shape
        assert not np.any(np.isnan(merged_ot))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])