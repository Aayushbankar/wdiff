# Competitive Analysis: Model Diffing & Audit Tools

**Date:** 2026-11-28
**Purpose:** Understand market landscape, unsolved problems, and monetization opportunity for wdiff

---

## 1. Current Tool Landscape

| Tool | Type | License | Key Features | Limitations |
|------|------|---------|--------------|-------------|
| **wdiff** (ours) | CLI diff + analysis | MIT | Streaming, spectral, taxonomy, LoRA, RMT, OT, TDA | No behavioral testing, no compliance reports |
| **modeldelta** | CLI diff + SVD | MIT | Surgical/Standard/Heavy/Extreme classification, HTML reports | Heuristic thresholds, no RMT, no merging |
| **mergekit-diff** | CLI diff + KL | Apache 2 | Element-wise diff, KL divergence, lazy loading | No spectral, no taxonomy, no merging |
| **WeightWatch** (CMU) | SVD + monitoring | - | Behavioral vectors, backdoor detection | Black-box only, requires inference |
| **Weightscope** | VS Code extension | MIT | Tensor inspection, quantization details, diff UI | GUI only, no CLI, no analysis |
| **Forge NC** | Enterprise audit | Proprietary | 161 scenarios, signed reports, compliance mapping | $3K-$30K, closed-source, inference-based |

---

## 2. What They SOLVED

| Problem | Solved By | How |
|---------|-----------|-----|
| **Streaming tensor diff** | wdiff, modeldelta, mergekit-diff | Ring buffer / lazy loading |
| **Per-layer metrics (Frobenius, cosine, sparsity)** | All | Element-wise computation |
| **SVD analysis (effective rank, spectral decay)** | wdiff, modeldelta | Randomized SVD |
| **Heuristic taxonomy (Surgical/Standard/Heavy/Extreme)** | modeldelta | Threshold-based on ΔW/W % |
| **KL divergence weight distributions** | mergekit-diff, Weight Scope Alignment | Histogram-based |
| **LoRA extraction & application** | wdiff, mergekit | SVD-based LoRA reconstruction |
| **Cross-format support (safetensors, GGUF, sharded)** | wdiff, Weightscope | Multi-reader architecture |
| **Behavioral vector detection (WeightWatch)** | WeightWatch (CMU) | SVD on ΔW → cosine sim at inference |
| **Backdoor detection via output-to-input loop** | weightwatch (AGPL) | Convergence to trigger signature |
| **Enterprise compliance reports** | Forge NC | 161 scenarios, cryptographic signing |

---

## 3. What They FAILED to Solve (Opportunity for wdiff)

| Unresolved Problem | Why It's Hard | wdiff Advantage |
|-------------------|---------------|-----------------|
| **Statistically rigorous signal detection** | All use heuristic thresholds | ✅ RMT p-values, FDR control |
| **Small singular values carry signal (NeurIPS 2025)** | Everyone ignores bottom-k SVs | ✅ `analyze_small_singulars` |
| **Training dynamics analysis (DBM, phase transitions)** | No checkpoint trajectory analysis | ✅ `dyson_brownian_motion_checkpoints` |
| **Optimal Transport neuron alignment** | Heuristic name matching only | ✅ `ot_neuron_alignment`, GW for heterogeneous |
| **Principled model merging (Wasserstein barycenter)** | Linear/TIES/DARE only | ✅ `wasserstein_barycenter` |
| **Topological signatures of fine-tuning** | No TDA in any tool | ✅ Persistent homology |
| **Causal mediation (which ΔW causes behavior Y)** | Black-box only | ✅ Do-calculus framework |
| **Compressed sensing / sublinear diffing** | O(d²) full SVD required | ✅ Random projection diffing |
| **Riemannian geometry of weight space** | Euclidean metrics only | ✅ Geodesics, parallel transport |
| **Sequential signal detection (Kritchman & Nadler)** | Single-threshold only | ✅ Sequential testing |
| **Cross-architecture diffing/merging** | Requires same architecture | ✅ GW alignment |
| **Quantized model diffing (GGUF Q4-K, etc.)** | Limited support | ✅ Full GGUF dequantization |
| **Behavioral + weight joint analysis** | Either/or | ✅ Both (logit lens + spectral) |
| **Compliance-ready reports (EU AI Act, NIST, ISO 42001)** | Only Forge NC does this | ❌ Need to build |
| **Cryptographically signed audit trails** | Only Forge NC | ❌ Need to build |
| **CI/CD integration for model regression testing** | Ad-hoc only | ❌ Need to build |
| **Real-time production monitoring** | Inference-only (WeightWatch) | ❌ Need streaming server |

---

## 4. What Real Users Want (From GitHub Issues, Forums, Enterprise Requirements)

### ML Engineers (Open Source / Startups)
| Want | Pain Point | Priority |
|------|------------|----------|
| "git diff for models" | Vague model cards, no changelog | 🔴 Critical |
| Know if fine-tune was surgical or heavy | modeldelta has this but heuristic | 🟡 High |
| Detect model laundering (rebranded uploads) | Weightscope mentions, no tool does well | 🟡 High |
| Compare LoRA vs full fine-tune scope | mergekit-diff has KL but no scope | 🟡 High |
| CI integration: "fail if model regressed" | No standard tool | 🔴 Critical |
| Shareable markdown reports | Weightscope has, wdiff has HTML | 🟢 Medium |
| Quantized model support | Most tools only do float32 | 🔴 Critical |

### Enterprise / Compliance Teams
| Want | Pain Point | Priority |
|------|------------|----------|
| **EU AI Act compliance evidence** | Forge NC $3K, closed source | 🔴 Critical |
| **NIST AI RMF / ISO 42001 mapping** | Manual mapping | 🔴 Critical |
| **Cryptographically signed audit trails** | Forge NC only | 🟡 High |
| **Model card auto-generation** | Manual effort | 🟡 High |
| **Third-party model verification** | No tool for "verify this HF model" | 🔴 Critical |
| **Regression detection in production** | WeightWatch needs inference | 🟡 High |
| **Supply chain audit (base → fine-tune → merge)** | No end-to-end tool | 🔴 Critical |

### AI Safety / Security Researchers
| Want | Pain Point | Priority |
|------|------------|----------|
| **Backdoor detection without inference** | WeightWatch needs forward pass | 🔴 Critical |
| **Causal attribution (which ΔW = backdoor?)** | Black-box only | 🔴 Critical |
| **Unlearning verification** | WeightWatch 95% accuracy | 🟡 High |
| **Model diffing without base model** | All need base | 🔴 Critical |

---

## 5. Monetization Opportunity: What AI Companies Would Pay For

### Market Validation
| Company | Product | Price | Evidence |
|---------|---------|-------|----------|
| **Forge NC** | AI Audit | $3K-$30K | Live pricing page, 161 scenarios |
| **Vauban** | Model Behavior Change Reports | Enterprise | Research thesis |
| **Weightscope** | VS Code extension | Free (MIT) | No monetization yet |
| **mergekit** | Model merging | Free (Apache) | No monetization |
| **modeldelta** | Diff + SVD | Free (MIT) | No monetization |

### What's Missing That Would Command $5K-$50K/yr

| Feature | Why Valuable | Buyer |
|---------|--------------|-------|
| **Automated EU AI Act / NIST AI RMF compliance report** | Legal requirement for high-risk AI | Enterprise compliance |
| **Cryptographically signed model provenance chain** | Supply chain security | Model providers, enterprises |
| **CI/CD gate: "fail build if model regressed on safety/quality"** | Prevent bad deployments | ML platform teams |
| **Third-party model verification service** | "Is this HF model safe?" | Enterprises buying models |
| **Automated model card generation from diff** | Save ML engineer time | ML teams |
| **Production regression monitoring (weight + behavior)** | Catch drift in prod | ML ops |
| **Cross-architecture model merging** | Combine best of different models | Model builders |
| **Causal audit trail: "Why did behavior X change?"** | Root cause analysis | Safety teams |

### Pricing Model Hypothesis
| Tier | Price | Features |
|------|-------|----------|
| **OSS (Community)** | Free | Core diff, spectral, taxonomy, basic OT, CLI |
| **Pro** | $500/mo | Compliance reports, signed audits, CI/CD integration, API |
| **Enterprise** | $5K-50K/yr | Custom protocols, on-prem, dedicated support, SLA |
| **Audit Service** | $3K-30K/engagement | Third-party certification (like Forge NC) |

---

## 6. wdiff's Unique Differentiation Strategy

### Technical Moats (Hard to Copy)
1. **RMT-grounded statistics** — No other tool has p-values for signal rank
2. **Small SV analysis** — NeurIPS 2025 finding, first implementation
3. **DBM training dynamics** — PhysRevE 2025, unique temporal analysis
4. **OT + TDA + Causal + Riemannian** — Full stack from geometry to causality
5. **Streaming + quantized + cross-arch** — Engineering + theory combo

### Product Moats
1. **Open-core with compliance layer** — OSS builds trust, compliance pays
2. **Protocol-based** — Like Forge NC, but open standards
3. **CI/CD native** — GitHub Actions, GitLab, Jenkins integration
4. **Multi-format** — Safetensors, GGUF, ONNX, PyTorch, sharded
5. **No inference required** — Pure weight analysis (unlike WeightWatch)

---

## 7. Immediate Build Priority (Monetization-First)

| Phase | Feature | Monetization Hook | Effort |
|-------|---------|-------------------|--------|
| **1** | RMT p-values in taxonomy | "Statistically rigorous diff" | Done |
| **2** | Compliance report templates (EU AI Act, NIST) | Enterprise sales | Medium |
| **3** | Signed audit trail (Ed25519) | Supply chain verification | Medium |
| **4** | CI/CD GitHub Action | Developer adoption | Low |
| **5** | Model card auto-generation | Time savings for ML teams | Medium |
| **6** | Third-party model verification API | Recurring revenue | High |
| **7** | Production monitoring server | Enterprise SaaS | High |

---

## 8. Key Research Questions for Next Sprint

1. **Compliance mapping**: What exact EU AI Act articles map to weight diff metrics?
2. **Signature format**: Use Sigstore/cosign or custom Ed25519?
3. **CI/CD integration**: GitHub Action vs GitLab vs generic?
4. **Pricing validation**: Survey 10 ML platform teams on willingness to pay
5. **Competitive response**: How would Forge NC / modeldelta react?

---

*This analysis should guide the next 3 months of development toward a monetizable product.*