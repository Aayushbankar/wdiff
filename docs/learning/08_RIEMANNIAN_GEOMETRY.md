# Riemannian Geometry for Model Weight Spaces

## Overview
Weight matrices live on Riemannian manifolds. Geometric tools (geodesics, parallel transport, invariant paths) reveal functionally meaningful interpolations and merges.

## Mathematical Foundation

### Metric Tensor from Jacobian
For model $f_\theta: \mathcal{X} \to \mathcal{Y}$, the pullback metric:
$$g_{ij}(\theta) = J(\theta)^T J(\theta) = \sum_x \frac{\partial f}{\partial \theta_i} \frac{\partial f}{\partial \theta_j}$$

Captures functional sensitivity. Near-zero eigenvalues = functionally invariant directions.

### Geodesics (Shortest Paths)
Path $\gamma(t)$ minimizing energy:
$$E[\gamma] = \frac{1}{2} \int_0^1 \dot{\gamma}(t)^T g(\gamma(t)) \dot{\gamma}(t) dt$$

Solved via shooting method (L-BFGS-B) on boundary value problem.

### Parallel Transport
Transport vector $v$ along geodesic $\gamma$ preserving inner product:
$$\frac{D v}{dt} = 0 \quad \text{(covariant derivative)}$$

Approximated via **Schild's Ladder** (discrete, no connection needed):
1. $x_0 \to x_1$ geodesic step
2. Parallelogram construction: $x_2 = \text{Exp}_{x_1}(\text{Log}_{x_0}(v))$
3. Iterate

### Functionally Invariant Paths (FIP) - Raghavan et al. 2024
Directions where $g$ has near-zero eigenvalues preserve model behavior.
Enables **lossless interpolation** between models.

### Geodesic Interpolation
Instead of linear $W(t) = (1-t)W_A + t W_B$, use:
$$W(t) = \text{Exp}_{W_A}(t \cdot \text{Log}_{W_A}(W_B))$$

Preserves functional behavior along path.

## Implementation in wdiff

```python
from wdiff.engine.geometry import (
    metric_tensor,
    geodesic_interpolation,
    parallel_transport,
    invariant_directions,
    functionally_invariant_path
)

# Metric tensor g = J^T J
g = metric_tensor(model_fn, W, inputs, epsilon=1e-4)

# Geodesic interpolation
W_path = geodesic_interpolation(model_fn, W_A, W_B, n_steps=10, inputs=calibration_data)

# Parallel transport (Schild's ladder)
v_transported = parallel_transport(v, W_A, W_B, model_fn, inputs)

# Invariant directions (near-zero eigenvalues of g)
invariant = invariant_directions(g, threshold=1e-6)

# Functionally invariant path between models
fip_path = functionally_invariant_path(model_fn, W_A, W_B, inputs, n_steps=20)
```

## References
- Raghavan et al. "Engineering flexible ML systems by traversing functionally invariant paths" - Nature MI 2024
- Absil, Mahony, Sepulchre "Optimization Algorithms on Matrix Manifolds" - Foundational text
- "Functionally Invariant Paths (FIP): metric g = JᵀJ"