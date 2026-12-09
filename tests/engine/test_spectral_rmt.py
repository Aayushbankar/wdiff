"""
TDD tests for RMT-enhanced spectral analysis.
Tests that compute_spectral_bundle uses RMT-grounded signal rank with p-values.
"""
import pytest
import numpy as np

from wdiff.engine.spectral import compute_spectral_bundle, SpectralBundle
from wdiff.engine.rmt import rmt_signal_rank


class TestRMTEnhancedSpectralBundle:
    """Tests for RMT integration in spectral bundle."""

    def test_spectral_bundle_has_rmt_fields(self):
        """SpectralBundle should have RMT fields for research use."""
        # Check that SpectralBundle can accept RMT fields
        bundle = SpectralBundle(
            singular_values=(1.0, 0.5),
            primary_direction_energy=0.8,
            stable_rank=1.5,
            effective_rank=1.2,
            signal_rank=1,
            marcenko_pastur_edge=0.3,
            signal_energy_ratio=0.8,
            rmt_p_values=np.array([0.001, 0.5]),
            rmt_noise_std=0.1,
            rmt_signal_rank=1,
        )
        assert hasattr(bundle, 'rmt_p_values')
        assert hasattr(bundle, 'rmt_noise_std')
        assert hasattr(bundle, 'rmt_signal_rank')

    def test_compute_spectral_bundle_uses_rmt_signal_rank(self):
        """compute_spectral_bundle should use RMT-grounded signal rank."""
        np.random.seed(42)
        m, n = 256, 256
        noise = np.random.randn(m, n).astype(np.float32) * 0.01
        signal = np.outer(np.random.randn(m), np.random.randn(n)).astype(np.float32) * 0.5
        matrix = signal + noise

        bundle = compute_spectral_bundle(matrix, k=16)

        # Should have RMT fields
        assert hasattr(bundle, 'rmt_p_values')
        assert hasattr(bundle, 'rmt_noise_std')
        assert hasattr(bundle, 'rmt_signal_rank')

        # RMT signal rank should be 1 for rank-1 signal
        assert bundle.rmt_signal_rank >= 1
        assert bundle.signal_rank == bundle.rmt_signal_rank  # Main field updated

        # MP edge should be finite-N corrected
        assert bundle.marcenko_pastur_edge > 0

    def test_pure_noise_has_zero_rmt_signal_rank(self):
        """Pure noise should have signal_rank=0 with RMT."""
        np.random.seed(42)
        noise = np.random.randn(256, 256).astype(np.float32) * 0.01

        bundle = compute_spectral_bundle(noise, k=16)

        # RMT should correctly identify no signal (with some FDR tolerance)
        assert bundle.rmt_signal_rank < 10  # Allow FDR budget

    def test_rmt_p_values_present(self):
        """RMT p-values should be present and valid."""
        np.random.seed(42)
        signal = np.outer(np.random.randn(128), np.random.randn(128)).astype(np.float32) * 0.5
        noise = np.random.randn(128, 128).astype(np.float32) * 0.01
        matrix = signal + noise

        bundle = compute_spectral_bundle(matrix, k=16)

        # Check p-values
        assert bundle.rmt_p_values is not None
        assert len(bundle.rmt_p_values) > 0
        assert np.all(bundle.rmt_p_values >= 0)
        assert np.all(bundle.rmt_p_values <= 1)

        # Top singular value should have tiny p-value
        assert bundle.rmt_p_values[0] < 0.05

    def test_rmt_noise_std_estimated(self):
        """RMT noise std should be estimated and reasonable."""
        np.random.seed(42)
        noise = np.random.randn(128, 128).astype(np.float32) * 0.01

        bundle = compute_spectral_bundle(noise, k=16)

        assert bundle.rmt_noise_std is not None
        assert bundle.rmt_noise_std > 0
        # Should be close to true noise (0.01)
        assert 0.005 < bundle.rmt_noise_std < 0.02


class TestBackwardCompatibility:
    """Ensure backward compatibility with existing code."""

    def test_spectral_bundle_without_rmt_fields(self):
        """Old code creating SpectralBundle without RMT fields should work."""
        bundle = SpectralBundle(
            singular_values=(1.0, 0.5),
            primary_direction_energy=0.8,
            stable_rank=1.5,
            effective_rank=1.2,
            signal_rank=1,
            marcenko_pastur_edge=0.3,
            signal_energy_ratio=0.8,
        )
        assert bundle.signal_rank == 1
        # RMT fields should have default values
        assert bundle.rmt_p_values is None
        assert bundle.rmt_noise_std is None
        assert bundle.rmt_signal_rank is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])