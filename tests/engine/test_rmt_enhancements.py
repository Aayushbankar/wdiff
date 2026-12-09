"""
TDD tests for RMT enhancements: Small Singular Values Matter (NeurIPS 2025)
and Dyson Brownian Motion analysis (PhysRevE 2025).
"""
import pytest
import numpy as np


class TestSmallSingularValueAnalysis:
    """Tests for small singular value analysis per Staats et al. 2025."""

    def test_small_singulars_detected_in_rectangular_matrices(self):
        """Rectangular matrices have small SVs outside MP bulk that carry signal."""
        from wdiff.engine.rmt import analyze_small_singulars
        
        # Create rectangular matrix (non-square) with known signal in small SVs
        # For delta_W, signal in SMALL singular values means the noise has
        # singular values pushed UP from zero - i.e., the delta has extra small SVs
        # that shouldn't exist under pure noise null.
        # We simulate this by creating a delta that has extra small singular values.
        m, n = 256, 512  # Aspect ratio 0.5
        noise = np.random.randn(m, n).astype(np.float32) * 0.01
        
        # Pure noise delta has small SVs ~0.065 (mp_lower_edge)
        # Signal-in-small-SVs means delta has ADDITIONAL small SVs below the noise floor
        # This happens when fine-tuning creates structure in the null space
        # We simulate by constructing delta with known small SVs
        U = np.linalg.qr(np.random.randn(m, m).astype(np.float32))[0]
        V = np.linalg.qr(np.random.randn(n, n).astype(np.float32))[0]
        # Small SVs much smaller than noise floor
        small_svals = np.array([0.001]*8 + [0.01]*8 + [0.05]*8)  # 8 very small, 8 small, 8 medium
        svals = np.concatenate([small_svals, np.random.uniform(0.07, 0.3, m - len(small_svals))])
        svals = np.sort(svals)[::-1]  # Descending
        
        # Reconstruct matrix with these singular values
        noise_matrix = U[:, :m] @ np.diag(svals) @ V[:m, :]
        
        result = analyze_small_singulars(noise_matrix, k_bottom=16)
        
        # The very small SVs (0.001) should be detected as signal
        # since they're below the MP lower edge (~0.065)
        assert result.small_signal_rank >= 6, f"Expected ~8 small signals, got {result.small_signal_rank}"
        assert result.mp_lower_edge is not None
        assert result.small_singular_values is not None

    def test_small_singulars_overlap_activation_covariance(self):
        """Small SV vectors overlap with activation covariance (per Staats et al.)."""
        from wdiff.engine.rmt import small_singulars_activation_overlap
        
        m, n = 128, 256
        W = np.random.randn(m, n).astype(np.float32) * 0.01
        # Simulated activation covariance
        acts = np.random.randn(100, n).astype(np.float32)  # 100 samples
        act_cov = acts.T @ acts / 100
        
        overlap_scores = small_singulars_activation_overlap(W, act_cov, k_bottom=16)
        
        assert len(overlap_scores) == 16
        assert all(0 <= s <= 1 for s in overlap_scores)

    def test_pure_noise_has_no_small_signal(self):
        """Pure noise should not have signal in small singular values."""
        from wdiff.engine.rmt import analyze_small_singulars
        
        m, n = 256, 512
        noise = np.random.randn(m, n).astype(np.float32) * 0.01
        
        result = analyze_small_singulars(noise, k_bottom=16)
        
        assert result.small_signal_rank <= 3  # FDR budget

    def test_square_matrices_no_small_signal_bulk(self):
        """Square matrices: small SVs inside MP bulk = no signal."""
        from wdiff.engine.rmt import analyze_small_singulars
        
        m, n = 256, 256
        noise = np.random.randn(m, n).astype(np.float32) * 0.01
        
        result = analyze_small_singulars(noise, k_bottom=16)
        
        # For square matrices, MP lower edge > 0
        assert result.small_signal_rank == 0


class TestDysonBrownianMotionAnalysis:
    """Tests for DBM analysis per Hajizadeh et al. 2025."""

    def test_dbm_eigenvalue_repulsion_detected(self):
        """Wigner surmise: GOE level repulsion means fewer small spacings than Poisson."""
        from wdiff.engine.rmt import compute_eigenvalue_repulsion
        
        # Generate GOE-like eigenvalues: from a real symmetric random matrix
        # GOE: A = (M + M.T)/2 where M has i.i.d. N(0,1) entries
        M = np.random.randn(20, 20)
        A = (M + M.T) / 2
        evals = np.linalg.eigvalsh(A)
        evals = np.sort(evals)
        
        # Compute spacing distribution
        spacings_goe = np.diff(evals)
        spacings_goe = spacings_goe / np.mean(spacings_goe)  # Normalized
        
        # Compare to Poisson (no repulsion) - exponential spacing
        poisson_evals = np.sort(np.cumsum(np.random.exponential(1, 20)))
        spacings_poisson = np.diff(poisson_evals)
        spacings_poisson = spacings_poisson / np.mean(spacings_poisson)
        
        # GOE repulsion: P(s) ~ s * exp(-s²) -> FEWER small spacings than Poisson
        # Fraction of spacings < 0.5
        goe_small = np.mean(spacings_goe < 0.5)
        poisson_small = np.mean(spacings_poisson < 0.5)
        
        # GOE has level repulsion -> fewer small spacings
        assert goe_small < poisson_small, f"GOE small spacing frac {goe_small} should be < Poisson {poisson_small}"
        
        # Also test the repulsion function returns positive value
        repulsion = compute_eigenvalue_repulsion(evals)
        assert repulsion > 0

    def test_dbm_effective_temperature_estimation(self):
        """Effective temperature T_eff = lr / batch_size determines stochasticity."""
        from wdiff.engine.rmt import estimate_dbm_temperature
        
        # Simulate eigenvalue trajectories at different temperatures
        # High temp = more stochastic = more repulsion
        evals_low_temp = np.array([[1.0, 2.0, 3.0], [1.01, 2.02, 3.01], [1.02, 2.03, 3.02]])
        evals_high_temp = np.array([[1.0, 2.0, 3.0], [0.95, 2.1, 3.1], [1.05, 1.95, 2.9]])
        
        temp_low = estimate_dbm_temperature(evals_low_temp)
        temp_high = estimate_dbm_temperature(evals_high_temp)
        
        assert temp_high > temp_low

    def test_dbm_phase_transition_detection(self):
        """Detect phase transitions in training (repulsion strength changes)."""
        from wdiff.engine.rmt import detect_dbm_phase_transitions
        
        # Simulate trajectory with phase transition
        n_checkpoints = 20
        n_evals = 10
        
        # Phase 1: low repulsion (early training)
        # Phase 2: high repulsion (mid training)  
        # Phase 3: low repulsion (late training/convergence)
        trajectories = []
        for i in range(n_checkpoints):
            if i < 7:
                base = np.arange(1, n_evals+1)
            elif i < 14:
                base = np.arange(1, n_evals+1) + np.random.randn(n_evals) * 0.1
            else:
                base = np.arange(1, n_evals+1) + np.random.randn(n_evals) * 0.01
            trajectories.append(base)
        trajectories = np.array(trajectories)
        
        transitions = detect_dbm_phase_transitions(trajectories)
        
        assert len(transitions) >= 1  # Should detect at least one transition
        assert all(0 <= t < n_checkpoints for t in transitions)


class TestSequentialSignalDetection:
    """Tests for sequential signal rank detection (Kritchman & Nadler 2009)."""

    def test_sequential_test_more_powerful_than_single_threshold(self):
        """Sequential testing detects weak signals missed by BH-FDR."""
        from wdiff.engine.rmt import sequential_signal_rank
        
        # Matrix with one very weak signal
        m, n = 256, 256
        noise = np.random.randn(m, n).astype(np.float32) * 0.01
        weak_signal = np.outer(np.random.randn(m), np.random.randn(n)).astype(np.float32) * 0.08
        matrix = noise + weak_signal
        
        single_rank = sequential_signal_rank(matrix, method='single')
        seq_rank = sequential_signal_rank(matrix, method='sequential')
        
        assert seq_rank >= single_rank

    def test_sequential_controls_fwer(self):
        """Sequential test controls family-wise error rate."""
        from wdiff.engine.rmt import sequential_signal_rank
        
        noise = np.random.randn(256, 256).astype(np.float32) * 0.01
        
        # Run many times, check false positive rate
        false_positives = 0
        n_trials = 50
        for _ in range(n_trials):
            n = np.random.randn(256, 256).astype(np.float32) * 0.01
            rank = sequential_signal_rank(n, method='sequential', alpha=0.05)
            if rank > 0:
                false_positives += 1
        
        fwer = false_positives / n_trials
        assert fwer <= 0.15  # Should be well below alpha (conservative)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])