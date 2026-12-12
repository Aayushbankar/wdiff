# Changepoint Detection on Spectral Trajectories

## Overview
Detects structural changes in model weight evolution across training checkpoints or merge sequences using sequential changepoint algorithms.

## Mathematical Foundation

### Spectral Trajectories
For checkpoint sequence $W_1, \dots, W_T$, compute per-layer metrics:
- **Stable rank**: $r_s(W) = \|W\|_F^2 / \|W\|_2^2$
- **Participation ratio**: $PR(W) = (\sum \sigma_i)^2 / \sum \sigma_i^2$
- **Nuclear norm**: $\|W\|_* = \sum \sigma_i$
- **Top-k sum**: $\sum_{i=1}^k \sigma_i$

### PELT (Pruned Exact Linear Time) - Killick et al. 2012
Exact offline changepoint detection, $O(n)$ under mild conditions.
Minimizes: $\sum_{i=1}^{K+1} C(y_{\tau_{i-1}+1:\tau_i}) + \beta K$

- $C$: Cost function (e.g., negative log-likelihood, L2)
- $\beta$: Penalty (BIC: $\beta = \log n$, AIC: $\beta = 2$)
- Pruning: Discards candidates that can't be optimal

### CUSUM (Cumulative Sum) - Page 1954
Online streaming detection:
$$S_t = \max(0, S_{t-1} + (x_t - \mu_0) - \nu)$$
Alarm when $S_t > h$. Parameters: reference $\mu_0$, drift $\nu$, threshold $h$.

### Multi-Metric Consensus
Single metrics can give false positives. Require agreement:
$$\text{Changepoint at } t \iff \sum_{m=1}^M \mathbb{1}\{t \in \text{CP}_m\} \geq \text{min\_agreement}$$

### Adaptive Penalty Learning
When labels available (e.g., known phase transitions), learn $\beta$:
$$\hat{\beta} = \arg\min_\beta \text{F1}(\text{PELT}(y, \beta), \text{ground\_truth})$$

## Implementation in wdiff

```python
from wdiff.engine.changepoint import (
    pelt_changepoints,
    cusum_changepoints,
    multi_metric_consensus,
    adaptive_penalty_learning,
    spectral_trajectory_metrics
)

# Compute trajectory metrics
metrics = spectral_trajectory_metrics(checkpoint_weights, metrics=['stable_rank', 'participation_ratio', 'nuclear_norm'])

# PELT detection
cps = pelt_changepoints(metrics['stable_rank'], penalty='bic', min_size=5)

# CUSUM streaming
cps = cusum_changepoints(metrics['participation_ratio'], drift=0.01, threshold=5.0)

# Consensus across metrics
consensus_cps = multi_metric_consensus(metrics, min_agreement=2)

# Adaptive penalty (if ground truth available)
best_penalty = adaptive_penalty_learning(metrics['nuclear_norm'], ground_truth_cps)
```

## References
- Titsias et al. "Sequential Changepoint Detection in Neural Networks" - 2020
- "Phase Transitions or Continuous Evolution?" - 2026
- "Enhancing Changepoint Detection: Penalty Learning via DL" - 2024
- Geng & Michailidis "NN-based change point detection" - arXiv 2025
- Killick et al. "PELT algorithm" - JASA 2012