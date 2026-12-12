# Information Theory & Causal Inference for Weight Analysis

## Overview
Information-theoretic measures quantify distributional shifts in weights, while causal inference identifies which weight changes *cause* behavioral differences.

## Mathematical Foundation

### KL Divergence (Histogram)
For empirical distributions $P, Q$ from weight tensors:
$$D_{KL}(P \| Q) = \sum_i P(i) \log \frac{P(i)}{Q(i)}$$

Implemented with adaptive binning (Freedman-Diaconis rule) + Laplace smoothing.

### KL Divergence (Gaussian)
For $P = \mathcal{N}(\mu_1, \Sigma_1), Q = \mathcal{N}(\mu_2, \Sigma_2)$:
$$D_{KL}(P \| Q) = \frac{1}{2} \left[ \log \frac{|\Sigma_2|}{|\Sigma_1|} - d + \text{tr}(\Sigma_2^{-1} \Sigma_1) + (\mu_2 - \mu_1)^T \Sigma_2^{-1} (\mu_2 - \mu_1) \right]$$

Closed-form, no binning artifacts. Used in **Weight Scope Analysis**.

### Jensen-Shannon Divergence
$$\text{JS}(P, Q) = \frac{1}{2} D_{KL}(P \| M) + \frac{1}{2} D_{KL}(Q \| M), \quad M = \frac{P+Q}{2}$$

Symmetric, bounded $[0, \log 2]$, always finite.

### Weight Scope Analysis (Xu et al. 2024)
For each layer, compute $(\mu, \sigma)$ of weight distribution.
Reference scope: $(\mu_{\text{ref}}, \sigma_{\text{ref}})$ from pre-trained model.
KL divergence to reference predicts **merge compatibility**:
$$\text{barrier} = D_{KL}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(\mu_{\text{ref}}, \sigma_{\text{ref}}^2))$$

High KL = merge barrier (divergent training dynamics).

### Causal Mediation Analysis
Structural causal model for weight interventions:
```
W (weights) → H (hidden states) → Y (output)
```
**Total Effect** of $\Delta W$: $Y(W + \Delta W) - Y(W)$
**Direct Effect**: $Y(W + \Delta W, H(W)) - Y(W, H(W))$
**Indirect Effect**: $Y(W + \Delta W, H(W + \Delta W)) - Y(W + \Delta W, H(W))$

Approximated via do-calculus on linearized model around operating point.

## Implementation in wdiff

```python
from wdiff.engine.information import (
    kl_divergence_histogram,
    kl_divergence_gaussian,
    js_divergence,
    weight_scope_analysis,
    causal_mediation_analysis
)

# Histogram KL
kl = kl_divergence_histogram(W_A.ravel(), W_B.ravel(), bins=50)

# Gaussian KL (Weight Scope)
scope = weight_scope_analysis(W, reference_W)  # Returns KL, mu, sigma

# Causal mediation
direct, indirect = causal_mediation_analysis(model_fn, W_base, W_delta, inputs)
```

## References
- mergekit-diff histogram-based KL divergence
- Xu et al. "Weight Scope Alignment" - arXiv 2024
- Goel et al. "Learning to Interpret Weight Differences (DIT)" - ICLR 2026
- Fotouhi et al. "Removing Spurious Correlation" - arXiv 2024
- Pearl "Causality" - Foundational text