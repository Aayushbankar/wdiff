# Topological Data Analysis (TDA) for Model Weights

## Overview
TDA studies the "shape" of data via persistent homology, capturing topological features (connected components, loops, voids) across multiple scales. Applied to weight matrices, it reveals structural invariants robust to noise and reparameterization.

## Mathematical Foundation

### Weight Graph Construction
For weight matrix $W \in \mathbb{R}^{m \times n}$:
- **Nodes**: Neurons (rows for down-projection, columns for up-projection)
- **Edges**: Weighted by absolute connection strength $|W_{ij}|$
- **Filtration**: Threshold $t \in [0, 1]$, keep edges with $|W_{ij}| \geq t \cdot \max|W|$

### Persistent Homology
For each filtration level $t$, compute homology groups $H_k$:
- $H_0$: Connected components (Betti number $\beta_0$)
- $H_1$: Loops/cycles (Betti number $\beta_1$)
- $H_2$: Voids (Betti number $\beta_2$)

**Persistence diagram**: Points $(b, d)$ where feature born at $b$, dies at $d$. Long persistence = robust feature.

### Persistence Images (Vectorization)
Convert diagram to fixed-size feature vector:
$$\Phi(D)(x, y) = \sum_{(b,d) \in D} w(d-b) \cdot \mathcal{N}((x,y); (b,d), \sigma)$$

Enables ML on topological features (classification, clustering).

### Bottleneck Distance
$$d_B(D_1, D_2) = \inf_{\gamma} \sup_{p \in D_1} \|p - \gamma(p)\|_\infty$$

Measures topological difference between models.

## Implementation in wdiff

### Persistent Homology (`persistent_homology`)
```python
from wdiff.engine.topology import persistent_homology
diagram = persistent_homology(W, max_dim=2, coeff=2)  # Returns dict dim -> [(birth, death)]
```

### Persistence Images (`persistence_image`)
```python
from wdiff.engine.topology import persistence_image
img = persistence_image(diagram, resolution=20, sigma=0.1)  # (resolution, resolution) array
```

### Bottleneck Distance (`bottleneck_distance`)
```python
from wdiff.engine.topology import bottleneck_distance
dist = bottleneck_distance(diag_A, diag_B, dim=1)  # H1 bottleneck distance
```

### TDA Classifier (`TDAClassifier`)
```python
from wdiff.engine.topology import TDAClassifier
clf = TDAClassifier(n_layers=50)
clf.fit(weight_trajectories, labels)
pred = clf.predict(new_model)
```

## References
- Rieck et al. "Neural Persistence" - ICLR 2019
- "Graphcode: Multi-parameter PH using GNNs" - NeurIPS 2024
- "Boosting Graph Pooling with Persistent Homology" - NeurIPS 2024
- Varun "Topological Dynamics Under Non-Stationary Supervision" - arXiv 2026
- Edelsbrunner & Harer "Computational Topology" - Foundational text