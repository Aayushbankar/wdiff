# Research Findings: Latest Papers & Techniques for wdiff Enhancement

**Date:** 2026-11-28
**Compiled from:** arXiv, NeurIPS 2024/2025, ICML 2024, ICLR 2025/2026, Nature MI 2024, PhysRevE 2025

---

## 1. Random Matrix Theory (RMT) — **HIGHEST PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding for wdiff |
|-------|-------|----------------------|
| Thamm et al. "Random matrix theory analysis of neural network weight matrices" | ICML 2024 / HiLD | Post-training weights follow MP law in bulk; only top singular values deviate → confirms our RMT null approach |
| **Staats et al. "Small Singular Values Matter: A Random Matrix Analysis of Transformer Models"** | **NeurIPS 2025** | **Small singular values ALSO carry signal** (not just top ones); for rectangular matrices, smallest SVs violate MP and are 2nd-3rd most important for performance |
| Hajizadeh et al. "Dyson Brownian motion and random matrix dynamics of weight matrices during learning" | **PhysRevE 2025** | SGD = Dyson Brownian Motion; eigenvalue repulsion (Wigner surmise); stochasticity ∝ lr/batch_size |
| Kritchman & Nadler (2009) "Non-parametric detection of the number of signals" | IEEE Trans. Signal Proc. | Sequential hypothesis testing for signal rank (more powerful than single-threshold) |

### Actionable Insights for wdiff

**1.1 Small Singular Values Matter (NeurIPS 2025)**
- **Current wdiff:** Only looks at top-k SVs (k=16 default), ignores bottom
- **Fix:** Analyze BOTH ends of spectrum
- **Implementation:** Add `small_singular_analysis` to `SpectralBundle`:
  ```python
  def analyze_small_singulars(delta_W, k_bottom=16):
      # For rectangular matrices: bottom SVs outside MP bulk = signal
      # Compute overlap with activation covariance (per Staats et al.)
      pass
  ```
- **Use case:** Detect "stealth" fine-tuning that hides in small SVs; improve pruning/compression decisions

**1.2 Dyson Brownian Motion (PhysRevE 2025)**
- **Current wdiff:** Static `dyson_brownian_motion_checkpoints` tracks trajectories
- **Enhancement:** Add analytical framework
  ```python
  def dyson_brownian_analysis(trajectories, lr, batch_size):
      # Fit Coulomb gas model
      # Estimate effective temperature = lr / batch_size
      # Test Wigner surmise (eigenvalue spacing → GOE/GUE)
      # Detect phase transitions in training (repulsion strength changes)
      pass
  ```
- **Paper finding:** "Larger stochasticity → better generalization, avoids overfitting"
- **Application:** Predict generalization from training dynamics; detect overfitting early

**1.3 Sequential Signal Detection (Kritchman & Nadler 2009)**
- **Current wdiff:** Single BH-FDR on all SVs
- **Better:** Sequential testing - test H0: rank=0, then rank=1, etc.
- **Power:** More sensitive for weak signals
- **Implementation:** Replace `benjamini_hochberg` with sequential test

---

## 2. Optimal Transport / Wasserstein Geometry — **HIGH PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| "Transformer Fusion with Optimal Transport" | ICLR 2024 | OT for soft-aligning Transformer components (attention, LN, residuals); enables heterogeneous fusion |
| "LS-MERGE" | ICLR 2026 | 2-Wasserstein barycenters for model merging |
| "Probabilistic Token Alignment for LLM Fusion" | NeurIPS 2025 | Distribution learning perspective on token alignment |
| "OT-LoRA Merge" (GitHub) | 2025 | **Gromov-Wasserstein** merges heterogeneous-rank adapters |

### Actionable Insights for wdiff

**2.1 Replace Heuristic Name Alignment with OT**
- **Current:** `naming.py` uses string matching + architecture rules
- **Better:** `ot_neuron_alignment(W1, W2)` using GW distance
- **Benefit:** Handles permutation ambiguity, different architectures

**2.2 Wasserstein Barycenter for Principled Merging**
- **Current:** LoRA-only merging
- **New:** `wasserstein_barycenter(models, weights)` → OT fusion
- **Theoretical grounding:** Fréchet mean in Wasserstein space

**2.3 Gromov-Wasserstein for Heterogeneous Models**
- **Use case:** Merge models of different sizes (e.g., 7B + 13B)
- **Implementation:** Use `ot.gromov.gromov_wasserstein` from POT library

---

## 3. Topological Data Analysis (TDA) — **MEDIUM PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| "Topological Neural Networks go Persistent, Equivariant, and Continuous" | ICML 2024 | PH enhances expressivity of simplicial message passing |
| "Graphcode: Multi-parameter PH using GNNs" | NeurIPS 2024 | Bifiltration summaries as graphs; efficient computation |
| "Boosting Graph Pooling with Persistent Homology" | NeurIPS 2024 | PH-guided pooling preserves global topology |
| Varun "Topological Dynamics Under Non-Stationary Supervision" | arXiv 2026 | PH tracks weight evolution under label noise |

### Actionable Insights for wdiff

**3.1 Persistent Homology of Weight Graphs**
```python
def weight_graph_persistence(W, filtration='weight_threshold'):
    """
    Build neuron graph: nodes=neurons, edges weighted by |W_ij|
    Filtration: threshold on weight magnitude
    Returns H0 (components), H1 (loops) persistence diagrams
    """
    # Use ripser / gudhi / dionysus
    pass

def topological_change_score(dgm_pre, dgm_post):
    """Wasserstein/Bottleneck distance between diagrams"""
    pass
```

**3.2 Topological Signatures as Diff Features**
- Convert persistence diagrams → persistence landscapes → vectors
- Use as features for taxonomy classification (replace/supplement spectral features)
- Detect structural reorganization invisible to spectra

**3.3 Multi-parameter Filtration (Graphcodes)**
- Filtration by (weight_magnitude, layer_depth) → bifiltration
- Graphcode = summary as embedded graph → feed to GNN
- Could classify fine-tuning type from topology alone

---

## 4. Causal Inference & Mediation Analysis — **HIGH PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| Ahmad et al. "Causal Analysis for Robust Interpretability" | WACV 2024 | Path interventions (do-calculus) on weight edges; causal graphs |
| Fotouhi et al. "Removing Spurious Correlation from NN Interpretations" | arXiv 2024 | Causal mediation with confounders (topic); entropy balancing |
| Goel et al. "Learning to Interpret Weight Differences (DIT)" | **ICLR 2026** | Train LoRA adapter to answer questions about weight diffs |
| Vig et al. (2020), Meng et al. (2022) | - | Causal mediation for neuron localization |

### Actionable Insights for wdiff

**4.1 Weight Intervention Framework**
```python
def causal_mediation_analysis(base_model, ft_model, layer, inputs, intervention='zero'):
    """
    Do-calculus on weight paths:
    1. Identify causal paths via interventions (zero/ablate edges)
    2. Measure treatment effect on outputs
    3. Build causal graph of weight → behavior
    """
    pass

def weight_diff_causal_effect(delta_W, base_model, test_inputs):
    """
    For each weight change in delta_W:
    - Compute mediated effect through activations
    - Return causal importance scores per weight
    """
    pass
```

**4.2 DIT-Inspired Natural Language Descriptions**
- Train small adapter on wdiff's structural outputs (taxonomy, spectral, topology)
- Generate human-readable explanations: "This LoRA added knowledge about X while suppressing Y"
- **Direct application:** Our existing taxonomy + spectral + logit lens = rich structured input for DIT

**4.3 Confounder-Adjusted Analysis (Fotouhi 2024)**
- When comparing models, adjust for "topic" confounder
- Use entropy balancing on sentence embeddings
- Prevents spurious attribution of weight changes

---

## 5. Compressed Sensing / Sublinear Diffing — **MEDIUM PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| **Xia et al. "PISA: Compressive Sensing Adaptation of LLMs"** | **ICLR 2025** | View ΔW as k-sparse (not low-rank); block-structured CS; 500 params competitive with LoRA |
| "Compressed-Sensing-Guided, Inference-Aware Structured Reduction for LLMs" | arXiv 2026 | Dynamic measurement operators for token-adaptive sparsity |

### Actionable Insights for wdiff

**5.1 Sublinear Weight Diffing**
```python
def random_projection_diff(reader_a, reader_b, proj_dim=64, n_probes=10):
    """
    Estimate ΔW metrics WITHOUT full SVD:
    1. Generate random projection matrices A_i ∈ R^{d×k}
    2. For each tensor: y_i = A_i^T @ (W_a - W_b) @ A_i
    3. Recover spectral metrics from y_i (CS theory)
    4. Complexity: O(d*k) not O(d^2)
    """
    pass

def block_sparse_recovery(delta_W, block_size=32, sparsity=0.1):
    """PISA-style block CS for structured sparsity"""
    pass
```

**5.2 Measurement Complexity Bounds**
- Theoretical min measurements for exact ΔW recovery
- Guide: how many random probes needed for ε-accurate Frobenius norm?

---

## 6. Information Theory & KL Divergence — **HIGH PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| Xu et al. "Weight Scope Alignment" | arXiv 2024 | KL divergence between Gaussian weight distributions predicts merge barriers |
| mergekit-diff | 2025 | Histogram-based KL divergence for weight distribution comparison |
| "Rethinking KL Divergence in Knowledge Distillation" | arXiv 2024 | KL issues in LLM distillation; alternatives |

### Actionable Insights for wdiff

**6.1 Distributional Weight Comparison**
```python
def kl_divergence_weights(W1, W2, bins=100):
    """Histogram-based KL between weight distributions"""
    pass

def weight_scope_alignment(W1, W2):
    """
    Fit Gaussian to each layer's weights
    Compute KL(N(μ1,σ1²) || N(μ2,σ2²))
    Predict merge barrier from KL
    """
    pass
```

**6.2 Mutual Information Between Weight Changes & Behavior**
```python
def mi_delta_activations(delta_W, acts_pre, acts_post):
    """MI between weight changes and activation changes"""
    pass
```

---

## 7. Riemannian Geometry of Weight Space — **LONG-TERM HIGH IMPACT**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| **Raghavan et al. "Engineering flexible ML systems by traversing functionally invariant paths"** | **Nature MI 2024** | Weight space = Riemannian manifold; metric g = J^T J; geodesics = functionally invariant paths |
| "Geodesics in Weight Space" (follow-up) | - | Constant-velocity paths for continual learning |

### Actionable Insights for wdiff

**7.1 Riemannian Metric Tensor**
```python
def riemannian_metric_tensor(model, inputs):
    """
    g = J^T J where J = Jacobian of outputs w.r.t. weights
    Returns eigenspectrum of g
    Small eigenvalues → functionally invariant directions
    """
    pass

def geodesic_distance(model_a, model_b, path_samples=10):
    """Approximate geodesic via FIP algorithm"""
    pass

def parallel_transport(delta_W, model_a, model_b):
    """Transport weight delta between tangent spaces"""
    pass
```

**7.2 Application to Model Diffing**
- Riemannian distance > Euclidean (Frobenius) for functional similarity
- Geodesic interpolation for merging (not linear)
- Identify "functionally equivalent" weight changes (small g-norm)

---

## 8. Change Point Detection / Sequential Analysis — **MEDIUM PRIORITY**

### Key Papers (2024-2025)

| Paper | Venue | Key Finding |
|-------|-------|-------------|
| Li et al. "Automatic changepoint detection via deep learning" | JRSS-B 2024 | NN can learn optimal detection; outperforms CUSUM for heavy-tailed noise |
| Geng & Michailidis "NN-based change point detection" | arXiv 2025 | Two-step: train NN on window, use test error as detector |
| "Enhancing Changepoint Detection: Penalty Learning via DL" | arXiv 2024 | Deep learning to predict penalty parameters |

### Actionable Insights for wdiff

**8.1 Sequential Fine-Tuning Monitoring**
```python
def sequential_finetuning_monitor(checkpoint_paths, alpha=0.05):
    """
    Online changepoint detection on spectral metrics:
    - Track svals, stable_rank, effective_rank over checkpoints
    - PELT / CUSUM / deep learning detector
    - Alert when behavior changes (not just weights)
    """
    pass
```

**8.2 Deep Learning Detector for Spectral Shifts**
- Train small NN to detect "phase transitions" in singular value trajectories
- Use synthetic data from Dyson Brownian Motion simulations
- More robust than threshold-based methods

---

## 9. WeightWatch & ModelDelta — **COMPETITIVE INTELLIGENCE**

### Key Tools (2024-2025)

| Tool | Approach | wdiff Advantage |
|------|----------|-----------------|
| **WeightWatch** (CMU 2025) | SVD on ΔW → behavioral vectors → cosine sim at inference | wdiff has richer spectral + taxonomy + topology |
| **modeldelta** (Yudin 2024) | Web-based diff; 4 categories (Surgical/Standard/Heavy/Extreme) | wdiff has RMT p-values, OT, TDA, causal |
| **mergekit-diff** (Arcee 2025) | Element-wise diff + KL divergence | wdiff has streaming, quantization support |

### wdiff Differentiation Strategy
| Feature | WeightWatch | modeldelta | mergekit-diff | **wdiff (target)** |
|---------|-------------|------------|---------------|-------------------|
| Streaming | ❌ | ✅ | ❌ | ✅ |
| RMT p-values | ❌ | ❌ | ❌ | ✅ |
| OT merging | ❌ | ❌ | ❌ | ✅ |
| TDA | ❌ | ❌ | ❌ | ✅ |
| Causal | ❌ | ❌ | ❌ | ✅ |
| Compressed sensing | ❌ | ❌ | ❌ | ✅ |
| Riemannian | ❌ | ❌ | ❌ | ✅ |

---

## 10. Implementation Priority Matrix

| Module | Effort | Impact | Dependencies | Paper Target |
|--------|--------|--------|--------------|--------------|
| **RMT enhancements (small SVs, DBM, sequential)** | Medium | ⭐⭐⭐ | scipy, existing rmt.py | ICML 2026 |
| **Wasserstein OT alignment/merging** | High | ⭐⭐⭐ | POT library | NeurIPS 2026 |
| **TDA (persistence homology)** | Medium | ⭐⭐ | gudhi/ripser | ICLR 2027 |
| **Causal mediation framework** | High | ⭐⭐⭐ | do-calculus impl | ICML 2027 |
| **Compressed sensing diffing** | Medium | ⭐⭐ | random projections | NeurIPS 2027 |
| **KL divergence weight distributions** | Low | ⭐⭐ | scipy.stats | ICML 2026 |
| **Riemannian geometry (metric, geodesics)** | Very High | ⭐⭐⭐ | autodiff (JAX/PyTorch) | Nature MI |
| **Sequential changepoint detection** | Medium | ⭐⭐ | ruptures / custom | AISTATS |

---

## 11. Immediate Next Steps (This Sprint)

1. **Integrate RMT into spectral.py**
   - Replace `marcenko_pastur_signal_rank` with `rmt_signal_rank`
   - Add small singular value analysis (NeurIPS 2025 finding)
   - Add Dyson Brownian Motion trajectory analysis

2. **Add KL divergence to readers/diff.py**
   - Per-layer weight distribution KL
   - Predict merge barriers (Weight Scope Alignment)

3. **Create `engine/optimal_transport.py`**
   - `wasserstein_weight_distance`, `ot_neuron_alignment`
   - `wasserstein_barycenter` for merging

4. **Write ICML 2026 abstract** (due ~Jan 2026)
   - Title: "Spectral Universality in LLM Fine-Tuning: A Random Matrix Theory Perspective"
   - Key claim: RMT-grounded signal detection with p-values reveals small SVs matter

5. **Benchmark suite expansion**
   - 100+ model pairs across 10 architectures
   - Include checkpoint trajectories for DBM
   - Quantized models (GPTQ, AWQ, GGUF Q4-Q8)

---

## 12. Key References to Implement

```bibtex
@article{staats2025small,
  title={Small Singular Values Matter: A Random Matrix Analysis of Transformer Models},
  author={Staats, Max and Thamm, Matthias and Rosenow, Bernd},
  journal={NeurIPS},
  year={2025}
}

@article{hajizadeh2025dyson,
  title={Stochastic weight matrix dynamics during learning and Dyson Brownian motion},
  author={Aarts, Gert and Hajizadeh, Ouraman and Lucini, Biagio and Park, Chanju},
  journal={Phys. Rev. E},
  year={2025}
}

@article{raghavan2024engineering,
  title={Engineering flexible machine learning systems by traversing functionally invariant paths},
  author={Raghavan, Guruprasad and Tharwat, Bahey and Hari, Surya Narayanan and Satani, Dhruvil and Liu, Rex},
  journal={Nature Machine Intelligence},
  year={2024}
}

@article{xia2025pisa,
  title={PISA: Compressive Sensing Adaptation of Large Language Models},
  author={Xia, Minxue and Zhu, Hao and Zhang, Yifei},
  journal={ICLR},
  year={2025}
}

@article{goel2026learning,
  title={Learning to Interpret Weight Differences in Language Models},
  author={Goel, Avichal and Kim, Yoon and Shavit, Nir and Wang, Tony},
  journal={ICLR},
  year={2026}
}

@article{xu2024weight,
  title={Weight Scope Alignment: A Frustratingly Easy Method for Model Merging},
  author={Xu, Yichu and Li, Xin-Chun and Gan, Le and Zhan, De-Chuan},
  journal={arXiv:2408.12237},
  year={2024}
}

@article{zhong2025watch,
  title={Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs},
  author={Zhong, Ziqian and Raghunathan, Aditi},
  journal={arXiv:2508.00161},
  year={2025}
}
```