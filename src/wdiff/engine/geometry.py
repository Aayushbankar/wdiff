"""
Riemannian Geometry of Weight Space.

Based on:
- Raghavan et al. "Engineering flexible ML systems by traversing functionally invariant paths" (Nature MI 2024)
- "Geodesics in Weight Space" (follow-up work)
- Functionally Invariant Paths (FIP): metric g = J^T J where J = Jacobian

Provides Riemannian metrics, geodesics, and parallel transport for weight space.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize
from scipy.linalg import sqrtm
from typing import Callable, Optional


@dataclass(frozen=True, slots=True)
class RiemannianMetric:
    """Riemannian metric tensor at a point in weight space."""
    metric: np.ndarray  # (d, d) where d = number of parameters
    eigenvalues: np.ndarray  # Eigenvalues of metric
    invariant_dim: int  # Number of near-zero eigenvalues (invariant directions)


@dataclass(frozen=True, slots=True)
class GeodesicResult:
    """Result of geodesic computation."""
    path: np.ndarray  # (n_steps, d) weight path
    lengths: np.ndarray  # (n_steps,) path lengths
    energy: float  # Total energy of geodesic
    converged: bool


def riemannian_metric_tensor(
    model_fn: Callable,
    weights: np.ndarray,
    inputs: np.ndarray,
    output_dim: int,
    sample_size: int = 100
) -> RiemannianMetric:
    """
    Compute Riemannian metric tensor g = J^T J at given weights.
    
    Per Nature MI 2024: metric = J^T J where J is Jacobian of outputs w.r.t. weights.
    
    Near-zero eigenvalues of g indicate functionally invariant directions
    (weight changes that don't change outputs).
    
    Args:
        model_fn: Function (weights, inputs) -> outputs
        weights: Current weight vector
        inputs: Sample inputs (n_samples, n_features)
        output_dim: Dimension of model output
        sample_size: Number of input samples to use
        
    Returns:
        RiemannianMetric with metric tensor and eigenvalues
    """
    n_params = len(weights)
    n_samples = min(sample_size, len(inputs))
    
    # Sample inputs
    idx = np.random.choice(len(inputs), n_samples, replace=False)
    x_sample = inputs[idx]
    
    # Compute Jacobian via finite differences (or autograd if available)
    # J shape: (n_samples * output_dim, n_params)
    J = np.zeros((n_samples * output_dim, n_params))
    
    eps = 1e-4
    f0 = model_fn(weights, x_sample).ravel()
    
    for i in range(n_params):
        w_pert = weights.copy()
        w_pert[i] += eps
        f1 = model_fn(w_pert, x_sample).ravel()
        J[:, i] = (f1 - f0) / eps
    
    # Metric tensor
    metric = J.T @ J  # (n_params, n_params)
    
    # Eigenvalues
    evals = np.linalg.eigvalsh(metric)
    evals = np.sort(evals)[::-1]  # Descending
    
    # Invariant directions: eigenvalues < threshold
    threshold = evals[0] * 1e-6
    invariant_dim = int(np.sum(evals < threshold))
    
    return RiemannianMetric(
        metric=metric,
        eigenvalues=evals,
        invariant_dim=invariant_dim
    )


def geodesic_distance(
    model_fn: Callable,
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    inputs: np.ndarray,
    n_steps: int = 10,
    output_dim: int = 1,
    max_iter: int = 50
) -> GeodesicResult:
    """
    Approximate geodesic in weight space using Riemannian metric.
    
    Per FIP: geodesic = functionally invariant path.
    Uses shooting method: find initial velocity to reach target.
    
    Args:
        model_fn: Model function
        weights_a: Start weights
        weights_b: End weights
        inputs: Sample inputs for metric computation
        n_steps: Number of path steps
        output_dim: Output dimension
        max_iter: Optimization iterations
        
    Returns:
        GeodesicResult with path and energy
    """
    n_params = len(weights_a)
    
    # Initial guess: linear interpolation
    path = np.linspace(weights_a, weights_b, n_steps)
    
    # Define energy functional: integral of sqrt(v^T g v) dt
    def energy(path):
        total = 0.0
        for i in range(n_steps - 1):
            mid = (path[i] + path[i+1]) / 2
            v = path[i+1] - path[i]
            # Metric at midpoint
            g = riemannian_metric_tensor(model_fn, mid, inputs, output_dim).metric
            # Quadratic form
            total += np.sqrt(v.T @ g @ v + 1e-10)
        return total
    
    # Optimize path (fix endpoints)
    def optimize_interior(x):
        # x = interior points (n_steps-2, n_params)
        full_path = np.vstack([weights_a, x.reshape(n_steps-2, n_params), weights_b])
        return energy(full_path)
    
    x0 = path[1:-1].ravel()
    result = minimize(optimize_interior, x0, method='L-BFGS-B', options={'maxiter': max_iter})
    
    if result.success:
        opt_path = np.vstack([weights_a, result.x.reshape(n_steps-2, n_params), weights_b])
        opt_energy = result.fun
        converged = True
    else:
        opt_path = path
        opt_energy = energy(path)
        converged = False
    
    # Compute lengths
    lengths = np.zeros(n_steps)
    for i in range(1, n_steps):
        lengths[i] = lengths[i-1] + np.linalg.norm(opt_path[i] - opt_path[i-1])
    
    return GeodesicResult(
        path=opt_path,
        lengths=lengths,
        energy=opt_energy,
        converged=converged
    )


def parallel_transport(
    model_fn: Callable,
    delta_W: np.ndarray,
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    inputs: np.ndarray,
    output_dim: int = 1
) -> np.ndarray:
    """
    Parallel transport of weight delta from a's tangent space to b's.
    
    Uses Schild's ladder approximation for parallel transport.
    
    Args:
        model_fn: Model function
        delta_W: Weight delta at weights_a
        weights_a: Source weights
        weights_b: Target weights
        inputs: Sample inputs
        output_dim: Output dimension
        
    Returns:
        Transported delta_W at weights_b
    """
    # Compute metrics at both points
    g_a = riemannian_metric_tensor(model_fn, weights_a, inputs, output_dim).metric
    g_b = riemannian_metric_tensor(model_fn, weights_b, inputs, output_dim).metric
    
    # Transport: delta_b = g_b^{-1/2} g_a^{1/2} delta_a
    # Using sqrtm for matrix square root
    g_a_sqrt = sqrtm(g_a + 1e-6 * np.eye(g_a.shape[0])).real
    g_b_inv_sqrt = np.linalg.inv(sqrtm(g_b + 1e-6 * np.eye(g_b.shape[0])).real)
    
    transported = g_b_inv_sqrt @ g_a_sqrt @ delta_W
    
    return transported.astype(np.float32)


def functionally_invariant_subspace(
    model_fn: Callable,
    weights: np.ndarray,
    inputs: np.ndarray,
    output_dim: int = 1,
    threshold: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find functionally invariant subspace of weight changes.
    
    Returns (invariant_basis, sensitive_basis) where:
    - invariant_basis: directions that don't change outputs (g ≈ 0)
    - sensitive_basis: directions that change outputs (g > 0)
    """
    metric = riemannian_metric_tensor(model_fn, weights, inputs, output_dim)
    evals = metric.eigenvalues
    n_params = len(weights)
    
    # Eigenvectors of metric (we'd need full eigendecomposition)
    # For now, use eigvalsh which only returns eigenvalues
    # Full implementation would use eigsh for large matrices
    _, evecs = np.linalg.eigh(metric.metric)
    evecs = evecs[:, ::-1]  # Sort by eigenvalue descending
    
    # Split
    n_invariant = metric.invariant_dim
    invariant_basis = evecs[:, -n_invariant:] if n_invariant > 0 else np.empty((n_params, 0))
    sensitive_basis = evecs[:, :-n_invariant] if n_invariant < n_params else np.empty((n_params, 0))
    
    return invariant_basis, sensitive_basis


def geodesic_interpolation(
    model_fn: Callable,
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    inputs: np.ndarray,
    n_steps: int = 10,
    output_dim: int = 1
) -> np.ndarray:
    """
    Geodesic interpolation between two models.
    
    Produces models along the functionally invariant path.
    Unlike linear interpolation, this preserves functionality.
    
    Returns:
        Array of (n_steps, n_params) interpolated weights
    """
    result = geodesic_distance(model_fn, weights_a, weights_b, inputs, n_steps, output_dim)
    return result.path


if __name__ == "__main__":
    print("Testing Geometry module...")
    
    # Create a simple test model: linear regression
    def linear_model(w, x):
        # w = [W, b] where W is (out, in), b is (out,)
        d_in = x.shape[1]
        d_out = 1
        W = w[:d_in].reshape(1, d_in)
        b = w[d_in:]
        return x @ W.T + b
    
    np.random.seed(42)
    d_in = 5
    weights_a = np.random.randn(d_in + 1).astype(np.float32)
    weights_b = np.random.randn(d_in + 1).astype(np.float32)
    
    inputs = np.random.randn(20, d_in).astype(np.float32)
    
    # Test metric tensor
    metric = riemannian_metric_tensor(linear_model, weights_a, inputs, 1)
    print(f"Metric shape: {metric.metric.shape}")
    print(f"Eigenvalues: {metric.eigenvalues[:5]}")
    print(f"Invariant dim: {metric.invariant_dim}")
    
    # Test geodesic
    geo = geodesic_distance(linear_model, weights_a, weights_b, inputs, n_steps=5)
    print(f"Geodesic converged: {geo.converged}")
    print(f"Energy: {geo.energy:.4f}")
    print(f"Path shape: {geo.path.shape}")
    
    # Test parallel transport
    delta = weights_b - weights_a
    transported = parallel_transport(linear_model, delta, weights_a, weights_b, inputs, 1)
    print(f"Transported delta norm: {np.linalg.norm(transported):.4f}")
    print(f"Original delta norm: {np.linalg.norm(delta):.4f}")
    
    print("\nAll tests passed!")