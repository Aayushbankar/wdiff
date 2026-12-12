# Optimal Transport for Model Merging

## Overview
Optimal Transport (OT) provides a principled geometric framework for merging neural network weights by treating them as probability distributions and finding the optimal coupling between them.

## Mathematical Foundation

### Wasserstein Distance
For two empirical distributions $\mu = \sum_{i=1}^n a_i \delta_{x_i}$ and $\nu = \sum_{j=1}^m b_j \delta_{y_j}$ with cost matrix $C_{ij} = \|x_i - y_j\|^2$:

$$W_2^2(\mu, \nu) = \min_{\pi \in \Pi(\mu, \nu)} \sum_{i,j} \pi_{ij} C_{ij}$$

where $\Pi(\mu, \nu)$ is the set of couplings with marginals $\mu, \nu$.

### Entropic Regularization (Sinkhorn)
$$\min_{\pi \geq 0} \langle \pi, C \rangle - \varepsilon H(\pi) \quad \text{s.t.} \quad \pi \mathbf{1} = a, \pi^T \mathbf{1} = b$$

Solved via Sinkhorn iterations: $K = \exp(-C/\varepsilon)$, $\pi = \text{diag}(u) K \text{diag}(v)$.

### Wasserstein Barycenter (Fréchet Mean)
For $K$ distributions with weights $\lambda_k$:

$$\bar{\mu} = \arg\min_{\mu} \sum_{k=1}^K \lambda_k W_2^2(\mu, \mu_k)$$

Computed via iterative Bregman projections (POT's `barycenter` function).

### Gromov-Wasserstein for Heterogeneous Models
When dimensions differ ($x_i \in \mathbb{R}^{d_1}, y_j \in \mathbb{R}^{d_2}$), use structural cost:

$$C_{ij, kl} = |C^X_{ik} - C^Y_{jl}|^2$$

Preserves relational structure across different architectures.

## Implementation in wdiff

### Neuron Alignment (`ot_neuron_alignment`)
1. Treat rows of weight matrix as empirical measures
2. Compute cost matrix $C_{ij} = \|W_A[i] - W_B[j]\|^2$
3. Solve OT (Hungarian for exact, Sinkhorn for large)
4. Return permutation matrix for alignment

### Wasserstein Barycenter (`wasserstein_barycenter`)
1. Stack weight matrices: shape $(N, K, D)$ for $N$ models, $K$ neurons, $D$ features
2. Call POT's `barycenter(A, weights, reg, numItermax, stopThr)`
3. Return Fréchet mean weight matrix

### Gromov-Wasserstein Alignment (`gromov_wasserstein_align`)
1. Compute intra-structure costs $C_A = \text{cdist}(W_A, W_A)^2$, $C_B = \text{cdist}(W_B, W_B)^2$
2. Solve GW using POT's `gromov_wasserstein`
3. Return coupling matrix for cross-architecture transfer

## References
- "Model Fusion via Optimal Transport" - NeurIPS 2020
- "Transformer Fusion with Optimal Transport" - ICLR 2024
- "LS-MERGE" - ICLR 2026
- OT-LoRA Merge - GitHub (Gromov-Wasserstein for heterogeneous models)
- Peyré & Cuturi "Computational Optimal Transport" (2019) - Foundational text