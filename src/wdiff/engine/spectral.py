from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SpectralBundle:
    """Spectral summary of a weight or delta matrix.

    - ``singular_values``: Top-k singular values (truncated to ``min(k, m, n)``).
    - ``primary_direction_energy``: True full-energy share E_1 = sigma_1^2 / ||W||_F^2.
    - ``stable_rank``: r_stable = ||W||_F^2 / sigma_1^2.
    - ``effective_rank``: Full-spectrum Roy-Vetterli Shannon spectral entropy
      exp(-sum p_i log p_i) where p_i = sigma_i^2 / ||W||_F^2.
    - ``signal_energy_ratio``: Share of full Frobenius energy in the detected signal
      singular values (sum_{i <= r_sig} sigma_i^2 / ||W||_F^2).
    - ``retained_k_energy_ratio``: Share of total Frobenius energy retained by the top-k
      singular values (sum_{i <= k} sigma_i^2 / ||W||_F^2).
    """

    singular_values: tuple[float, ...]
    primary_direction_energy: float
    stable_rank: float
    effective_rank: float
    signal_rank: int
    marcenko_pastur_edge: float
    signal_energy_ratio: float
    # Randomization-calibrated RMT enhancements
    rmt_p_values: np.ndarray | None = None
    rmt_noise_std: float | None = None
    rmt_signal_rank: int | None = None
    retained_k_energy_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class SubspaceGeometry:
    """Grassmannian geometry between the top-k feature subspaces of two tensors.

    Attributes:
        principal_angles_deg: Principal angles (degrees, ascending) between
            the top-k left-singular-vector subspaces of W_A and W_B.
        mean_cosine: Mean cosine of the principal angles (mean subspace
            alignment; 1.0 = identical orientation, ~0.0 = orthogonal).
        chordal_distance: sqrt(k - ||U_A^T U_B||_F^2) — Euclidean distance
            between the subspace projection operators.
        geodesic_distance: sqrt(sum theta_i^2) — shortest path along the
            Grassmannian manifold Gr(k, m).
        max_principal_angle: Largest principal angle in degrees (the
            drift diagnostic: >25deg = representation drift).
        uhlmann_fidelity: Uhlmann fidelity between the two low-rank states
            in [0, 1] (1.0 = same state, 0.0 = orthogonal).
    """

    principal_angles_deg: tuple[float, ...]
    mean_cosine: float
    chordal_distance: float
    geodesic_distance: float
    max_principal_angle: float
    uhlmann_fidelity: float


def fast_randomized_svd(
    A: np.ndarray,
    k: int = 16,
    n_iter: int = 2,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast randomized SVD using Halko-Martinsson-Tropp algorithm.

    Parameters:
        A: Input matrix of shape (m, n)
        k: Number of singular vectors to compute
        n_iter: Number of power iterations (2-4 typically sufficient)
        random_state: Seed for reproducibility

    Returns:
        U: Left singular vectors, shape (m, k)
        s: Singular values, shape (k,)
        Vt: Right singular vectors, shape (k, n)
    """
    m, n = A.shape
    k = min(k, min(m, n))

    if random_state is not None:
        np.random.seed(random_state)

    # Oversampling parameter
    p = min(10, min(m, n) - k)
    l = k + p

    # Step 1: Generate random test matrix Omega
    Omega = np.random.randn(n, l).astype(A.dtype)

    # Step 2: Build orthonormal basis for range of A (HMT with intermediate QR)
    Y = A @ Omega
    for _ in range(n_iter):
        Y, _ = np.linalg.qr(Y, mode="reduced")
        Y = A @ (A.T @ Y)

    # Orthonormalize
    Q, _ = np.linalg.qr(Y, mode="reduced")

    # Step 3: Project A onto the subspace
    B = Q.T @ A  # shape (l, n)

    # Step 4: SVD on small matrix
    U_tilde, s, Vt = np.linalg.svd(B, full_matrices=False)

    # Step 4: Truncate to k
    U = Q @ U_tilde[:, :k]
    s = s[:k]
    Vt = Vt[:k, :]

    return U, s, Vt


def marcenko_pastur_signal_rank(
    A: np.ndarray,
    s: np.ndarray,
) -> tuple[int, float]:
    """
    Estimate signal rank using Marcenko-Pastur noise floor.

    Parameters:
        A: Original matrix
        s: Singular values from SVD

    Returns:
        signal_rank: Number of singular values beyond noise floor
        noise_edge: Theoretical noise edge s_+
    """
    if A.ndim > 2:
        A = A.reshape(A.shape[0], -1)
    m, n = A.shape

    # Estimate noise variance using robust median absolute deviation
    # Subsample for speed if matrix is large
    max_samples = 100000
    flat_A = A.ravel()
    if len(flat_A) > max_samples:
        idx = np.random.choice(len(flat_A), max_samples, replace=False)
        sample = flat_A[idx]
    else:
        sample = flat_A

    median_A = np.median(sample)
    mad = np.median(np.abs(sample - median_A))
    sigma_hat = mad / 0.67448975  # MAD to std conversion for Gaussian

    # Marcenko-Pastur upper edge for singular values of m×n noise matrix
    # s_+ = sigma * (sqrt(m) + sqrt(n))
    s_plus = sigma_hat * (np.sqrt(m) + np.sqrt(n))

    # Count singular values beyond noise edge (with small margin for numerical stability)
    signal_rank = int(np.sum(s > s_plus * 1.01))

    return signal_rank, float(s_plus)


def subspace_principal_angles(
    U_A: np.ndarray,
    U_B: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """
    Compute principal angles between two subspaces.

    Parameters:
        U_A: Orthonormal basis for subspace A, shape (m, k)
        U_B: Orthonormal basis for subspace B, shape (m, k)

    Returns:
        angles: Principal angles in degrees, sorted ascending
        mean_cos: Mean cosine of principal angles
        chordal_distance: sqrt(k - ||M||_F^2)
    """
    # Compute overlap matrix M = U_A^T U_B
    M = U_A.T @ U_B

    # SVD of M gives cosines of principal angles
    _, s_M, _ = np.linalg.svd(M, full_matrices=False)

    # Clip to [-1, 1] for numerical stability
    s_M = np.clip(s_M, 0.0, 1.0)

    # Principal angles in degrees
    angles = np.degrees(np.arccos(s_M))
    angles = np.sort(angles)

    mean_cos = float(np.mean(s_M))

    # Chordal distance
    chordal = float(np.sqrt(U_A.shape[1] - np.sum(s_M**2)))

    return angles, mean_cos, chordal


def quantum_fidelity(
    U_A: np.ndarray,
    s_A: np.ndarray,
    norm_A: float,
    U_B: np.ndarray,
    s_B: np.ndarray,
    norm_B: float,
) -> float:
    """
    Quantum fidelity between two low-rank matrices represented by SVD.

    F = (sum_i sigma_i(C))^2 where C = diag(s_A/norm_A) @ U_A^T @ U_B @ diag(s_B/norm_B)

    Parameters:
        U_A, U_B: Left singular vectors
        s_A, s_B: Singular values
        norm_A, norm_B: Frobenius norms of original matrices (or SVD-truncated norms)

    Returns:
        Quantum fidelity in [0, 1]
    """
    # Normalize singular values
    s_A_norm = s_A / norm_A if norm_A > 0 else s_A
    s_B_norm = s_B / norm_B if norm_B > 0 else s_B

    # Overlap matrix
    M = U_A.T @ U_B

    # Construct C = diag(s_A_norm) @ M @ diag(s_B_norm)
    C = np.diag(s_A_norm) @ M @ np.diag(s_B_norm)

    # Singular values of C
    _, s_C, _ = np.linalg.svd(C, full_matrices=False)

    fidelity = float(np.sum(s_C) ** 2)
    return np.clip(fidelity, 0.0, 1.0)


def compute_spectral_bundle(
    delta_W: np.ndarray,
    k: int = 16,
    frobenius_norm: float | None = None,
    alpha: float = 0.05,
) -> SpectralBundle:
    """
    Compute comprehensive spectral bundle from a weight (delta) matrix.

    Parameters:
        delta_W: Weight difference matrix (2D), vector (1D), or tensor (>2D)
        k: Number of singular vectors for randomized SVD
        frobenius_norm: Optional true Frobenius norm of the full matrix. When
            provided, stable rank uses ||W||_F^2 / sigma_1^2 over the full
            spectrum instead of the truncated k-singular-value energy.

    Returns:
        SpectralBundle with all spectral metrics including RMT enhancements
    """
    # Handle scalar (0D)
    if delta_W.ndim == 0:
        val = abs(float(delta_W))
        return SpectralBundle(
            singular_values=(val,),
            primary_direction_energy=1.0 if val > 0 else 0.0,
            stable_rank=1.0 if val > 0 else 0.0,
            effective_rank=1.0 if val > 0 else 0.0,
            signal_rank=1 if val > 0 else 0,
            marcenko_pastur_edge=0.0,
            signal_energy_ratio=1.0 if val > 0 else 0.0,
            rmt_p_values=None,
            rmt_noise_std=None,
            rmt_signal_rank=None,
        )

    # Handle 1D vectors (degenerate rank-1 case)
    if delta_W.ndim == 1:
        norm = float(np.linalg.norm(delta_W))
        if norm == 0:
            return SpectralBundle(
                singular_values=(0.0,),
                primary_direction_energy=0.0,
                stable_rank=0.0,
                effective_rank=0.0,
                signal_rank=0,
                marcenko_pastur_edge=0.0,
                signal_energy_ratio=0.0,
                rmt_p_values=None,
                rmt_noise_std=None,
                rmt_signal_rank=None,
            )
        return SpectralBundle(
            singular_values=(norm,),
            primary_direction_energy=1.0,
            stable_rank=1.0,
            effective_rank=1.0,
            signal_rank=1,
            marcenko_pastur_edge=0.0,
            signal_energy_ratio=1.0,
            rmt_p_values=None,
            rmt_noise_std=None,
            rmt_signal_rank=None,
        )

    # Flatten higher-dimensional tensors (e.g. 4D conv weights: (out, in, h, w) -> (out, -1))
    matrix = delta_W.reshape(delta_W.shape[0], -1) if delta_W.ndim > 2 else delta_W

    # Compute exact full singular spectrum + randomization-calibrated signal rank
    from wdiff.engine.rmt import rmt_signal_rank_permutation

    rmt_result = rmt_signal_rank_permutation(matrix, alpha=alpha)
    full_s = rmt_result.singular_values
    k_eff = min(k, len(full_s))
    s = full_s[:k_eff]

    full_s_sq = full_s.astype(np.float64) ** 2
    full_spec_energy = float(np.sum(full_s_sq))
    frob_energy = float(frobenius_norm) ** 2 if frobenius_norm is not None else full_spec_energy

    if frob_energy == 0.0 or full_spec_energy == 0.0:
        return SpectralBundle(
            singular_values=tuple(float(x) for x in s),
            primary_direction_energy=0.0,
            stable_rank=0.0,
            effective_rank=0.0,
            signal_rank=0,
            marcenko_pastur_edge=0.0,
            signal_energy_ratio=0.0,
            rmt_p_values=None,
            rmt_noise_std=None,
            rmt_signal_rank=None,
            retained_k_energy_ratio=0.0,
        )

    # True top-1 update energy ratio: E_1 = sigma_1^2 / ||W||_F^2
    primary_direction_energy = float(min(1.0, full_s_sq[0] / frob_energy))

    # Stable rank = ||W||_F^2 / sigma_1^2 (over full matrix norm)
    stable_rank = float(frob_energy / full_s_sq[0]) if full_s_sq[0] > 0 else 0.0

    # Entropy-based effective rank over full spectrum: exp(-sum p_i log p_i)
    p = full_s_sq / full_spec_energy
    p = p[p > 0]  # Avoid log(0)
    effective_rank = float(np.exp(-np.sum(p * np.log(p))))

    # Full-spectrum signal energy ratio: sum_{i <= signal_rank} sigma_i^2 / ||W||_F^2
    rmt_signal_rank_val = rmt_result.signal_rank
    if rmt_signal_rank_val > 0:
        signal_energy = float(np.sum(full_s_sq[:rmt_signal_rank_val]))
        signal_energy_ratio = float(min(1.0, signal_energy / frob_energy))
    else:
        signal_energy_ratio = 0.0

    retained_k_energy_ratio = float(min(1.0, np.sum(full_s_sq[:k_eff]) / frob_energy))

    return SpectralBundle(
        singular_values=tuple(float(x) for x in s),
        primary_direction_energy=primary_direction_energy,
        stable_rank=stable_rank,
        effective_rank=effective_rank,
        signal_rank=rmt_result.signal_rank,
        marcenko_pastur_edge=float(rmt_result.null_edge_mean),
        signal_energy_ratio=signal_energy_ratio,
        rmt_p_values=rmt_result.p_values,
        rmt_noise_std=rmt_result.noise_std,
        rmt_signal_rank=rmt_result.signal_rank,
        retained_k_energy_ratio=retained_k_energy_ratio,
    )


def compute_subspace_geometry(
    W_A: np.ndarray,
    W_B: np.ndarray,
    k: int = 16,
) -> SubspaceGeometry | None:
    """
    Compute Grassmannian subspace geometry between two tensors.

    Computes the top-k left-singular-vector subspaces U_A, U_B of each tensor
    (same randomized SVD used by compute_spectral_bundle) and derives:

    - principal angles between the feature subspaces (learning/04: pure gain
      keeps angles near 0 while representation drift pushes them above 25 deg),
    - mean cosine / chordal / geodesic geometric distances,
    - Uhlmann fidelity between the two low-rank states.

    Parameters:
        W_A, W_B: Corresponding weight tensors (same shape, ndim >= 2;
            ndim > 2 tensors are flattened to 2D like compute_spectral_bundle)
        k: Number of singular vectors per subspace

    Returns:
        SubspaceGeometry, or None when geometry is undefined: ndim < 2,
        mismatched shapes, or an identically-zero tensor on either side.
    """
    if W_A.ndim != W_B.ndim or W_A.ndim < 2:
        return None

    matrix_a = W_A.reshape(W_A.shape[0], -1) if W_A.ndim > 2 else W_A
    matrix_b = W_B.reshape(W_B.shape[0], -1) if W_B.ndim > 2 else W_B

    if matrix_a.shape != matrix_b.shape:
        return None

    norm_a = float(np.linalg.norm(matrix_a))
    norm_b = float(np.linalg.norm(matrix_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None

    U_A, s_A, _ = fast_randomized_svd(matrix_a, k=k, n_iter=2, random_state=42)
    U_B, s_B, _ = fast_randomized_svd(matrix_b, k=k, n_iter=2, random_state=42)

    angles, mean_cos, chordal = subspace_principal_angles(U_A, U_B)
    # Normalize by the SVD-truncated norms (per quantum_fidelity's contract) so
    # truncation does not leak into the metric: identical inputs must yield 1.0.
    tr_A = float(np.linalg.norm(s_A))
    tr_B = float(np.linalg.norm(s_B))
    if tr_A == 0.0 or tr_B == 0.0:
        return None
    fidelity = quantum_fidelity(U_A, s_A, tr_A, U_B, s_B, tr_B)

    geodesic = float(np.sqrt(np.sum(np.radians(angles) ** 2)))

    return SubspaceGeometry(
        principal_angles_deg=tuple(float(a) for a in angles),
        mean_cosine=mean_cos,
        chordal_distance=chordal,
        geodesic_distance=geodesic,
        max_principal_angle=float(angles[-1]) if len(angles) else 0.0,
        uhlmann_fidelity=fidelity,
    )
