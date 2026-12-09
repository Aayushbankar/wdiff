# wdiff Research Roadmap: From Tool to Publishable Research

**Date:** 2026-11-28
**Current Version:** 0.3.0
**Target:** ICML/NeurIPS/ICLR 2026-2027 submission

---

## Executive Summary

wdiff is already a **strong engineering artifact** (208 tests, memory-bounded streaming, spectral analysis, taxonomy). To become a **research contribution**, it needs:

1. **Novel algorithmic contributions** (not just engineering)
2. **Theoretical grounding** for existing heuristics
3. **Cross-field techniques** borrowed and adapted
4. **Empirical validation** at scale with statistical rigor
5. **A clear research narrative** (problem → insight → method → validation)

---

## 1. Current State Analysis

### What wdiff Does Well (Strengths)
| Capability | Status | Novelty |
|------------|--------|---------|
| Streaming weight diff (ring buffer, 2 tensors at a time) | ✅ Production | Engineering |
| Spectral analysis (randomized SVD, Marcenko-Pastur signal rank) | ✅ Production | Adapted from RMT |
| Taxonomy classification (6 categories, rule-based) | ✅ Production | Heuristic |
| Tensor name alignment (architecture-aware) | ✅ Production | Engineering |
| HTML report with interactive visualization | ✅ Production | Engineering |
| Logit lens / subspace analysis | ✅ Production | Adapted from interpretability |
| LoRA extraction & application | ✅ Production | Standard PEFT |
| GGUF + SafeTensors + Sharded readers | ✅ Production | Engineering |

### What's Missing for Research-Grade
| Gap | Severity | Effort |
|-----|----------|--------|
| No theoretical justification for taxonomy thresholds | High | Medium |
| Heuristic signal rank detection (MP edge fitting) | High | Medium |
| No statistical confidence intervals on metrics | High | Low |
| No cross-model generalization validation | Medium | High |
| Single-machine only (no distributed) | Low | High |
| No differentiable / optimizable components | Medium | High |

---

## 2. Cross-Field Techniques to Borrow & Adapt

### 2.1 Random Matrix Theory (RMT) — **HIGHEST IMPACT**
**Source:** Thamm et al. 2022, Hajizadeh 2024 (Dyson Brownian Motion), Olsen et al. 2025 (Spectral SGD dynamics)

**Current wdiff:** Uses Marcenko-Pastur (MP) for signal rank detection via heuristic edge fitting.

**Research Opportunity:** 
- **Theoretical grounding:** Derive *exact* null distribution for ΔW singular values under "no change" hypothesis
- **Dyson Brownian Motion:** Model weight evolution as stochastic process; detect *phase transitions* in fine-tuning
- **Spectral universality classes:** Classify fine-tuning types by eigenvalue spacing statistics (Wigner surmise vs Poisson)

**Implementation:**
```python
# New module: wdiff/engine/rmt.py
def marchenko_pastur_null(delta_W, aspect_ratio, noise_var):
    """Exact MP null for weight deltas. Returns p-values per singular value."""
    pass

def dyson_brownian_motion_checkpoints(checkpoint_paths):
    """Track eigenvalue trajectories across training checkpoints."""
    pass

def eigenvalue_spacing_statistics(singular_values):
    """Wigner surmise (GOE/GUE) vs Poisson test for universality class."""
    pass
```

**Paper Angle:** *"Spectral Universality in LLM Fine-Tuning: A Random Matrix Theory Perspective"*

---

### 2.2 Optimal Transport (OT) / Wasserstein Geometry
**Source:** Model Fusion via Optimal Transport (NeurIPS 2020), Wasserstein Barycenters (2022), LS-MERGE (ICLR 2026)

**Current wdiff:** Element-wise differences, cosine similarity, Frobenius norm.

**Research Opportunity:**
- **Wasserstein distance between weight distributions** — captures *geometry* of weight space, not just Euclidean distance
- **Wasserstein barycenters for model merging** — principled alternative to TIES/DARE
- **OT-based alignment** — solve permutation ambiguity in neuron matching (cf. OTFusion)

**Implementation:**
```python
# New module: wdiff/engine/optimal_transport.py
def wasserstein_weight_distance(W1, W2, cost='euclidean'):
    """2-Wasserstein between row/column distributions of weight matrices."""
    pass

def wasserstein_barycenter(models, weights=None):
    """Principled model merging via OT barycenter."""
    pass

def ot_neuron_alignment(W1, W2):
    """Solve permutation alignment via OT (replaces heuristic naming.py)."""
    pass
```

**Paper Angle:** *"Optimal Transport Geometry of LLM Weight Space: From Diffing to Merging"*

---

### 2.3 Topological Data Analysis (TDA) / Persistent Homology
**Source:** Neural Persistence (Rieck et al. 2018), Topological Dynamics (Varun 2026), Convolutional Persistence (Khramtsova 2023)

**Current wdiff:** No topological analysis.

**Research Opportunity:**
- **Persistence diagrams of weight graphs** — quantify structural changes beyond spectra
- **Layer-wise topology** — detect *qualitative* changes (new loops = new computational paths)
- **Topological summaries as diff features** — Betti numbers, persistence landscapes as vectors

**Implementation:**
```python
# New module: wdiff/engine/topology.py
def weight_graph_persistence(W, filtration='weight_threshold'):
    """Vietoris-Rips on neuron graph weighted by |W_ij|. Returns H0, H1 diagrams."""
    pass

def persistence_landscape(diagram, resolution=100):
    """Convert diagram to vector for ML/classification."""
    pass

def topological_change_score(diagram_pre, diagram_post):
    """Wasserstein/Bottleneck distance between persistence diagrams."""
    pass
```

**Paper Angle:** *"Topological Signatures of Fine-Tuning: Persistent Homology Reveals Structural Reorganization"*

---

### 2.4 Information Theory & Causal Inference
**Source:** KL divergence in mergekit-diff, Diff Interpretation Tuning (DIT, ICLR 2026), Causal attribution models

**Current wdiff:** Cosine similarity, Frobenius norm — no distributional or causal measures.

**Research Opportunity:**
- **KL/JS divergence between weight distributions** — per-layer, per-head
- **Causal mediation analysis** — which weight changes *cause* which behavior changes?
- **Information bottleneck** — quantify information compression in ΔW

**Implementation:**
```python
# New module: wdiff/engine/information.py
def kl_divergence_weights(W1, W2, bins=100):
    """Histogram-based KL between weight distributions."""
    pass

def mutual_information_delta_activations(delta_W, activations_pre, activations_post):
    """MI between weight changes and activation changes."""
    pass

def causal_mediation_analysis(base_model, ft_model, intervention_layer):
    """Do-calculus on weight interventions: which ΔW causes behavior Y?"""
    pass
```

**Paper Angle:** *"Causal Weight Diffing: Interventional Analysis of Fine-Tuning Effects"*

---

### 2.5 Differential Geometry of Weight Space
**Source:** Functionally Invariant Paths (Nature MI 2024), Riemannian metric = J^T J

**Current wdiff:** Euclidean metrics only.

**Research Opportunity:**
- **Riemannian distance** along weight manifold — geodesics between base and fine-tuned
- **Metric tensor spectrum** — identifies *functionally invariant* directions (near-zero eigenvalues)
- **Parallel transport** — move ΔW vectors between models coherently

**Implementation:**
```python
# New module: wdiff/engine/geometry.py
def riemannian_metric_tensor(model, inputs):
    """J^T J metric at current weights. Returns eigenspectrum."""
    pass

def geodesic_distance(model_a, model_b, path_samples=10):
    """Approximate geodesic in weight space via FIP algorithm."""
    pass

def parallel_transport(delta_W, model_a, model_b):
    """Transport weight delta from model_a's tangent space to model_b's."""
    pass
```

**Paper Angle:** *"Riemannian Geometry of LLM Adaptation: Geodesics, Invariance, and Transfer"*

---

### 2.6 Compressed Sensing / Sparse Recovery
**Source:** CS-guided LLM reduction (2026), TIES/DARE merging

**Current wdiff:** Detects sparsity in taxonomy but doesn't *exploit* it.

**Research Opportunity:**
- **Structured sparse recovery of ΔW** — recover low-rank + sparse decomposition with guarantees
- **Measurement-efficient diffing** — probe ΔW with random projections (sublinear tensor reads)
- **Hardware-aware sparsity patterns** — block-sparse, 2:4, etc.

**Implementation:**
```python
# New module: wdiff/engine/compressed_sensing.py
def random_projection_diff(reader_a, reader_b, proj_dim=64, n_probes=10):
    """Estimate ΔW metrics via random projections (O(d) not O(d^2))."""
    pass

def structured_sparse_recovery(delta_W, structure='block_2x4'):
    """LASSO/OMP with structured sparsity prior."""
    pass

def measurement_complexity_bound(rank, sparsity, dim):
    """Theoretical min measurements for exact ΔW recovery."""
    pass
```

**Paper Angle:** *"Sublinear Model Diffing: Compressed Sensing for Terascale Weight Analysis"*

---

### 2.7 Change Point Detection / Sequential Analysis
**Source:** Sequential Changepoint Detection (Titsias et al. 2020), PELT algorithm, Phase transition sensitivity (2026)

**Current wdiff:** Single-pair comparison only.

**Research Opportunity:**
- **Online monitoring** of fine-tuning checkpoints — detect *when* behavior changes
- **PELT for spectral metrics** — principled change points in singular value trajectories
- **Multi-scale analysis** — wavelet transform of weight evolution

**Implementation:**
```python
# New module: wdiff/engine/changepoint.py
def pelt_spectral_trajectory(singular_values_over_time, penalty='BIC'):
    """Pruned Exact Linear Time changepoints on spectral metrics."""
    pass

def cusum_weight_stream(reader_stream, threshold):
    """CUSUM for online weight drift detection."""
    pass

def wavelet_weight_evolution(checkpoint_paths):
    """Multi-resolution analysis of weight trajectories."""
    pass
```

**Paper Angle:** *"When Does Fine-Tuning Change Behavior? Sequential Change Point Detection in Weight Space"*

---

## 3. Proposed Research Contributions (Prioritized)

| # | Contribution | Field Borrowed From | Novelty | Effort | Target Venue |
|---|--------------|---------------------|---------|--------|--------------|
| 1 | **RMT-grounded signal rank with p-values** | Random Matrix Theory | High | Medium | ICML 2026 |
| 2 | **Wasserstein geometry for weight diffing/merging** | Optimal Transport | High | High | NeurIPS 2026 |
| 3 | **Topological signatures of fine-tuning** | TDA / Persistent Homology | Medium | Medium | ICLR 2027 |
| 4 | **Causal mediation via weight interventions** | Causal Inference | High | High | ICML 2027 |
| 5 | **Sublinear diffing via compressed sensing** | Compressed Sensing | Medium | Medium | NeurIPS 2027 |
| 6 | **Riemannian geodesics in weight space** | Differential Geometry | High | Very High | Nature MI / ICML |
| 7 | **Sequential changepoint detection in training** | Statistics / Sequential Analysis | Medium | Medium | AISTATS / ICML |

**Recommendation:** Start with **#1 (RMT grounding)** — it directly improves the core `taxonomy.py` and `spectral.py` with theoretical rigor, requires moderate effort, and yields immediate paper material.

---

## 4. Detailed Plan for Contribution #1: RMT-Grounded Taxonomy

### 4.1 Problem
Current taxonomy thresholds (e.g., `primary_energy > 0.90`, `stable_rank <= 1.35`) are **heuristic** with no statistical calibration. No confidence intervals. No false positive rate control.

### 4.2 Solution: RMT-Null Hypothesis Testing

**Theoretical Foundation:**
- Under H0: ΔW = noise (no semantic change), singular values follow **Marchenko-Pastur** with known edge
- Under H1: ΔW = signal + noise, top singular values **pop out** of MP bulk
- **Tracy-Widom distribution** gives exact p-values for largest eigenvalue
- **BBP phase transition** (Baik-Ben Arous-Péché): signal eigenvalue pops out iff signal strength > √(aspect_ratio)

**Algorithm:**
```python
def rmt_signal_rank(delta_W, noise_var=None, alpha=0.05):
    """
    Returns (signal_rank, p_values, confidence) with FWER control.
    
    Theory: Johnstone (2001) - Tracy-Widom for largest eigenvalue
            Baik et al. (2005) - BBP transition for spiked models
    """
    m, n = delta_W.shape
    aspect = min(m, n) / max(m, n)
    
    # Estimate noise variance from bulk (if not given)
    if noise_var is None:
        noise_var = estimate_noise_variance_marcenko_pastur(delta_W)
    
    # MP edge
    lambda_plus = noise_var * (1 + np.sqrt(aspect))**2
    
    # Tracy-Widom scaling for finite-N correction
    tw_scale = (noise_var**2 * aspect**(1/2) * (1 + np.sqrt(aspect))**(4/3)) / (max(m, n)**(2/3))
    
    # Compute p-values for each singular value
    svals = np.linalg.svd(delta_W, compute_uv=False)
    p_values = 1 - tracy_widom_cdf((svals**2 - lambda_plus) / tw_scale)
    
    # Benjamini-Hochberg FDR control
    signal_rank = benjamini_hochberg(p_values, alpha)
    
    return signal_rank, p_values, lambda_plus
```

### 4.3 Validation Protocol
| Experiment | Metric | Baseline |
|------------|--------|----------|
| Known LoRA rank-r injection | Recovery accuracy | Heuristic taxonomy |
| Random noise matrices | False positive rate | MP edge fitting |
| Checkpoint trajectories | Phase transition detection | Visual inspection |
| Cross-architecture (Llama, Qwen, Gemma) | Calibration | — |

### 4.4 Paper Outline
1. **Introduction** — Model diffing needs statistical rigor
2. **Background** — RMT, MP law, Tracy-Widom, BBP transition
3. **Method** — Exact null for weight deltas; FDR-controlled signal rank
4. **Theory** — Finite-sample corrections for transformer weight shapes
5. **Experiments** — Calibration on 50+ fine-tuned models; downstream task correlation
6. **Applications** — LoRA rank selection, merge planning, anomaly detection
7. **Discussion** — Limitations (non-i.i.d. weights, quantization effects)

---

## 5. Implementation Roadmap

### Phase 1: Theoretical Core (Weeks 1-4)
```
wdiff/
├── engine/
│   ├── rmt.py              # NEW: RMT null, Tracy-Widom, BBP
│   ├── spectral.py         # MODIFY: use RMT-grounded signal rank
│   ├── taxonomy.py         # MODIFY: p-value based classification
│   ├── metrics.py          # ADD: confidence intervals
│   └── validation.py       # NEW: calibration tests
```

### Phase 2: Cross-Field Modules (Weeks 5-12)
```
wdiff/
├── engine/
│   ├── optimal_transport.py    # OT distances, barycenters
│   ├── topology.py             # Persistent homology
│   ├── information.py          # KL, MI, causal
│   ├── geometry.py             # Riemannian metrics
│   ├── compressed_sensing.py   # Sublinear diffing
│   └── changepoint.py          # Sequential detection
```

### Phase 3: Integration & Scale (Weeks 13-20)
- Distributed execution (Ray/Dask) for 70B+ models
- Benchmark suite: 100+ model pairs across 10 architectures
- Statistical validation: bootstrap CIs, permutation tests
- Paper writing & submission

---

## 6. Experimental Infrastructure Needed

### 6.1 Model Zoo for Validation
| Category | Models | Source |
|----------|--------|--------|
| Base → SFT | Llama-3-8B → 20 variants | HF Hub |
| Base → DPO/RLHF | 10 pairs | HF Hub / UltraFeedback |
| Base → LoRA | 30 ranks (1-256) | Synthetic injection |
| Merged models | TIES, DARE, SLERP, OT | mergekit |
| Quantized | GPTQ, AWQ, GGUF (Q4-Q8) | HF Hub |
| Checkpoint trajectories | 5 runs × 10 checkpoints | Custom training |

### 6.2 Metrics for Paper
| Metric | Purpose |
|--------|---------|
| FDR / FPR at α=0.05 | Statistical calibration |
| LoRA rank recovery RMSE | Practical utility |
| Merge quality (OT vs TIES/DARE) | Downstream task perf |
| Runtime / memory vs model size | Scalability |
| Human eval of taxonomy labels | Interpretability |

---

## 7. Differentiation from Existing Tools

| Tool | Diffing | Spectral | Taxonomy | Theory | Merging | Topology | Causal |
|------|---------|----------|----------|--------|---------|----------|--------|
| **wdiff (current)** | ✅ | ✅ | Heuristic | ❌ | LoRA only | ❌ | ❌ |
| modeldelta | ✅ | ✅ | Heuristic | ❌ | ❌ | ❌ | ❌ |
| mergekit-diff | ✅ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| WeightWatch | SVD only | Top-k only | ❌ | ❌ | ❌ | ❌ | ❌ |
| **wdiff (target)** | ✅ | **RMT-grounded** | **p-values** | ✅ | **OT barycenter** | **TDA** | **Do-calculus** |

---

## 8. Paper Writing Strategy

### Target Venues & Deadlines (2026-2027)
| Venue | Deadline | Fit |
|-------|----------|-----|
| ICML 2026 | Jan 2026 | RMT taxonomy (ready first) |
| NeurIPS 2026 | May 2026 | OT geometry / TDA |
| ICLR 2027 | Sep 2026 | Causal / Geometry |
| ICML 2027 | Jan 2027 | Compressed sensing / Changepoint |

### Writing Process
1. **Week 1-2:** Complete RMT module + validation experiments
2. **Week 3:** Draft Methods + Theory sections
3. **Week 4:** Run full benchmark suite
4. **Week 5:** Results + Discussion + Abstract
5. **Week 6:** Internal review → Submit

---

## 9. Immediate Next Steps (This Week)

1. **Implement `rmt.py`** with Tracy-Widom CDF (use `scipy.stats.tracy_widom` or implement Johnstone's approximation)
2. **Replace heuristic signal rank** in `spectral.py:compute_spectral_bundle` with RMT version
3. **Add p-values to taxonomy** — each badge gets confidence = 1 - p_value
4. **Run calibration** on synthetic noise + known LoRA injections
5. **Write 2-page method sketch** for ICML submission decision

---

## 10. Key References to Read Deeply

| Paper | Why | Status |
|-------|-----|--------|
| Johnstone (2001) "On the distribution of the largest eigenvalue in principal components analysis" | Tracy-Widom foundation | 📖 Read |
| Baik, Ben Arous, Péché (2005) "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices" | BBP transition | 📖 Read |
| Thamm et al. (2022) "Random matrix analysis of deep neural network weight matrices" | RMT for NN weights | 📖 Read |
| Hajizadeh (2024) "Dyson Brownian motion and random matrix dynamics of weight matrices during learning" | SGD as DBM | 📖 Read |
| Raghavan et al. (2024) "Engineering flexible ML systems by traversing functionally invariant paths" | Riemannian geometry | 📖 Read |
| Model Fusion via Optimal Transport (NeurIPS 2020) | OT for merging | 📖 Read |
| Rieck et al. (2018) "Neural Persistence" | TDA for NN | 📖 Read |
| Zhong & Raghunathan (2026) "Watch the Weights" | SVD for behavior | 📖 Read |
| Goel et al. (2026) "Learning to Interpret Weight Differences" | DIT, LLM self-diff | 📖 Read |

---

## 11. Open Questions for Discussion

1. **Scope:** Single paper (RMT taxonomy) vs. tool paper (wdiff v1.0 with all modules)?
2. **Theory depth:** Prove finite-sample bounds for transformer weight shapes (non-i.i.d., structured)?
3. **Applications:** Focus on merging, auditing, or interpretability?
4. **Baselines:** Compare against WeightWatch, modeldelta, mergekit-diff quantitatively?
5. **Release strategy:** Open-source all modules vs. keep novel ones for paper?

---

*This roadmap is a living document. Update as experiments reveal what works.*