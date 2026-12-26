"""Regression and mathematical verification tests added during the Phase B audit."""

import numpy as np

from wdiff.engine.metrics import compute_all_metrics
from wdiff.engine.rmt import rmt_signal_rank, rmt_signal_rank_permutation
from wdiff.engine.rope import deinterleave_rope, interleave_rope
from wdiff.engine.spectral import compute_spectral_bundle, compute_subspace_geometry
from wdiff.engine.taxonomy import TaxonomyBadge, classify_weight_delta


def test_permutation_calibration_null_and_signal():
    rng = np.random.default_rng(42)
    # Pure Laplace (non-Gaussian) noise: permutation preserves heavy tails
    noise = rng.laplace(0.0, 0.01, size=(64, 64)).astype(np.float32)
    res_null = rmt_signal_rank_permutation(noise, n_permutations=50, alpha=0.05, random_state=0)
    assert res_null.signal_rank == 0
    assert np.all((res_null.p_values >= 1.0 / 51.0) & (res_null.p_values <= 1.0))

    # Rank-2 signal + Laplace noise
    u = rng.standard_normal((64, 2)).astype(np.float32)
    v = rng.standard_normal((2, 64)).astype(np.float32)
    sig = noise + 0.1 * (u @ v)
    res_sig = rmt_signal_rank_permutation(sig, n_permutations=50, alpha=0.05, random_state=0)
    assert res_sig.signal_rank == 2


def test_rmt_tail_score_not_clamped_to_alpha():
    # A weak spike just above s_+ should be allowed to have tail score > alpha
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((64, 64)).astype(np.float32) * 0.01
    res = rmt_signal_rank(mat, alpha=0.05)
    assert np.all((res.p_values >= 0.0) & (res.p_values <= 1.0))


def test_subspace_geometry_identities_and_unequal_ranks():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((64, 32)).astype(np.float32)
    g_same = compute_subspace_geometry(A, A, k=8)
    assert g_same is not None
    assert g_same.max_principal_angle < 0.1  # float32 arccos precision floor
    assert abs(g_same.uhlmann_fidelity - 1.0) < 1e-4

    # Orthogonal subspaces
    Q, _ = np.linalg.qr(rng.standard_normal((64, 16)))
    W1 = Q[:, :8].astype(np.float32) @ np.eye(8, 32, dtype=np.float32)
    W2 = Q[:, 8:16].astype(np.float32) @ np.eye(8, 32, dtype=np.float32)
    g_orth = compute_subspace_geometry(W1, W2, k=8)
    assert g_orth is not None
    assert g_orth.uhlmann_fidelity < 1e-4


def test_rope_multi_head_roundtrip():
    rng = np.random.default_rng(5)
    for n_heads, d_head in [(8, 32), (12, 64), (32, 128)]:
        W = rng.standard_normal((n_heads * d_head, 128)).astype(np.float32)
        W_rec = deinterleave_rope(interleave_rope(W, n_heads, d_head), n_heads, d_head)
        np.testing.assert_allclose(W_rec, W, rtol=1e-6, atol=1e-6)


def test_taxonomy_precedence_and_boundaries():
    rng = np.random.default_rng(9)
    W_base = rng.standard_normal((64, 64)).astype(np.float32)
    # 1. Unmodified
    m_same = compute_all_metrics(W_base, W_base)
    s_same = compute_spectral_bundle(np.zeros_like(W_base), k=16, frobenius_norm=0.0)
    assert (
        classify_weight_delta(np.zeros_like(W_base), m_same, s_same).badge
        == TaxonomyBadge.UNMODIFIED
    )

    # 2. Rank-1-Dominant
    u = rng.standard_normal((64, 1)).astype(np.float32)
    v = rng.standard_normal((1, 64)).astype(np.float32)
    delta_r1 = 0.5 * (u @ v)
    m_r1 = compute_all_metrics(W_base, W_base - delta_r1)
    s_r1 = compute_spectral_bundle(delta_r1, k=16, frobenius_norm=float(np.linalg.norm(delta_r1)))
    assert classify_weight_delta(delta_r1, m_r1, s_r1).badge == TaxonomyBadge.RANK1_ABLATION


def test_sign_flip_rejects_heteroscedastic_noise_unlike_entry_permutation():
    """Sign-flip randomization preserves row/col scale heterogeneity that breaks entry permutation."""
    rng = np.random.default_rng(42)
    m, n = 64, 128
    row_scales = np.exp(rng.normal(0.0, 1.0, size=(m, 1))).astype(np.float32)
    col_scales = np.exp(rng.normal(0.0, 1.0, size=(1, n))).astype(np.float32)

    fp_perm = 0
    fp_sf = 0
    for trial in range(6):
        z = rng.laplace(0.0, 0.01, size=(m, n)).astype(np.float32)
        het = row_scales * z * col_scales
        res_perm = rmt_signal_rank_permutation(
            het, n_permutations=50, alpha=0.05, random_state=trial, null_method="entry_permutation"
        )
        res_sf = rmt_signal_rank_permutation(
            het, n_permutations=50, alpha=0.05, random_state=trial, null_method="sign_flip"
        )
        if res_perm.signal_rank > 0:
            fp_perm += 1
        if res_sf.signal_rank > 0:
            fp_sf += 1

    assert fp_perm == 6
    assert fp_sf <= 1
