# Compressed Sensing for Sublinear Model Diffing

## Overview
Compressed sensing enables analyzing weight differences with sublinear measurements, critical for massive models where full SVD is infeasible.

## Mathematical Foundation

### Random Projections
For $\Delta W \in \mathbb{R}^{m \times n}$, sketch via:
$$Y = \Phi \Delta W \Psi^T \in \mathbb{R}^{k \times l}$$
where $\Phi \in \mathbb{R}^{k \times m}, \Psi \in \mathbb{R}^{l \times n}$ are random matrices.

**Measurement matrices**:
- **Gaussian**: $\Phi_{ij} \sim \mathcal{N}(0, 1/k)$
- **Sparse (Achlioptas)**: $\Phi_{ij} \in \{-\sqrt{3}, 0, +\sqrt{3}\}$ with prob $\{1/6, 2/3, 1/6\}$
- **Circulant**: $\Phi = \text{circulant}(v)$, $v \sim \mathcal{N}(0, 1)$ — FFT-based $O(m \log m)$
- **Subsampled DCT**: Rows of DCT matrix randomly sampled

### Block-Sparse Recovery (PISA-style)
LLM weights exhibit **block sparsity** (32×32 blocks per PISA):
$$\Delta W = \sum_{b \in \mathcal{B}} \Delta W_b \cdot \mathbb{1}_b$$

Recovery via **Block Orthogonal Matching Pursuit (BOMP)**:
1. Find block with max correlation to residual
2. Update support, solve least squares on selected blocks
3. Iterate until residual < threshold

### Measurement Complexity
For rank-$r$ matrix with $s$ non-zero blocks:
$$m \geq C (r + s) \log(d)$$
where $d = \max(m, n)$. Sublinear in $mn$.

### RIP (Restricted Isometry Property)
$\Phi$ satisfies RIP of order $k$ if:
$$(1-\delta) \|X\|_F^2 \leq \|\Phi X\|_F^2 \leq (1+\delta) \|X\|_F^2$$
for all rank-$k$ $X$. Gaussian/circulant matrices satisfy RIP with high probability.

## Implementation in wdiff

```python
from wdiff.engine.compressed_sensing import (
    random_projection,
    block_omp_recovery,
    measurement_complexity,
    pisa_block_structure
)

# Sketch weight difference
Y, Phi, Psi = random_projection(delta_W, k=64, l=64, matrix_type='circulant')

# Recover from sketches
delta_W_recovered = block_omp_recovery(Y, Phi, Psi, block_size=32, max_blocks=10)

# PISA-style block structure
blocks = pisa_block_structure(delta_W, block_size=32)

# Measurement bounds
m_min = measurement_complexity(rank=10, sparsity=5, dim=4096)
```

## References
- Xia et al. "PISA: Compressive Sensing Adaptation of LLMs" - ICLR 2025
- "Compressed-Sensing-Guided, Inference-Aware Structured Reduction for LLMs" - arXiv 2026
- Candès & Tao "Near-optimal signal recovery from random projections" - IEEE 2006
- Achlioptas "Database-friendly random projections" - J. Comput. Syst. Sci. 2003