# COMPLETE FIELD MAP — Weight Space Programming / Model Editing / Model Diffing (2022-2026)

## 📜 THE FOUNDATIONAL LINEAGE (Chronological)

| Year | Paper | Venue | Core Contribution | Field |
|---|---|---|---|---|
| **2022** | **Task Arithmetic** (Ilharco et al.) | ICLR 2023 | **FOUNDATIONAL**: Task vectors = θ_ft - θ_pre; arithmetic on weight space | Task Arithmetic |
| **2022** | Model Soups | ICML 2022 | Averaging fine-tuned weights = better accuracy | Model Merging |
| **2022** | Fisher Merging | NeurIPS 2022 | Fisher-weighted averaging = Laplace approx | Model Merging |
| **2023** | Task Arithmetic in Tangent Space | NeurIPS 2023 | Linearize fine-tuning → better weight disentanglement | Task Arithmetic |
| **2023** | TIES-Merging | NeurIPS 2023 | Trim, Elect Sign & Merge → resolve interference | Model Merging |
| **2023** | ROME / MEMIT | ICML/ICLR | Locate-then-edit for factual knowledge | Model Editing |
| **2023** | Knowledge Editing Survey | ACM CS 2024 | Taxonomy: External Mem / Global Opt / Local Mod | Model Editing |
| **2023** | Knowledge Editing Survey | EMNLP 2023 | Problems, methods, opportunities | Model Editing |
| **2024** | CrossCoder / Sparse CrossCoder | NeurIPS 2024 | Sparse dictionary for model diffing | Model Diffing |
| **2024** | DIT | ICLR 2026 | Train LoRA adapter to interpret weight diffs in NL | Model Diffing |
| **2024** | WeightWatch | NeurIPS 2025 | ΔW SVD → behavioral vectors, monitoring | Model Diffing |
| **2025** | CrossCoder / BatchTopK | NeurIPS 2025 | Sparse cross-coders for model diffing | Model Diffing |
| **2025** | MNEME | EMNLP 2025 | Sparse diffing for side-effect prediction | Model Diffing |
| **2025** | AlphaEdit / BetaEdit | ACL/IJCAI 2026 | Null-space editing with history-aware | Model Editing |
| **2025** | Weight Patching | arXiv Apr 2026 | Parameter-space intervention for source-level | Model Diffing |
| **2025** | Transcoder Adapters | arXiv Feb 2026 | Interpretable MLP computation diff | Model Diffing |
| **2025** | Delta-Crosscoder | EMNLP 2026 | Delta-based loss for narrow fine-tuning | Model Diffing |
| **2025** | Cross-Architecture Crosscoders | arXiv Feb 2026 | DFCs for cross-arch diffing | Model Diffing |
| **2025** | ASPD | arXiv Sep 2026 | Joint activation-parameter decomposition | Weight Space Learning |
| **2025** | Weight Patching | arXiv Apr 2026 | Parameter-space intervention for source-level | Model Diffing |
| **2025** | Simple Baselines | arXiv Feb 2026 | LLM-based model diffing baselines | Model Diffing |
| **2025** | Cross-Architecture Crosscoders | arXiv Feb 2026 | DFCs for cross-arch diffing | Model Diffing |
| **2025** | Transcoder Adapters | arXiv Feb 2026 | Interpretable MLP computation diff | Model Diffing |
| **2025** | Weight Patching | arXiv Apr 2026 | Parameter-space intervention for source-level | Model Diffing |

---

## 🎯 FUTURE WORK GAPS — What Every Paper Says They Need

### **1. DIT (ICLR 2026) — Three Core Challenges**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-behavior generalization** | DIT adapters don't generalize across behavior types (hidden topic → news summary = 0) | **YES** — wdiff's taxonomy + RMT provides structured, diverse weight diffs for training |
| **Trigger inversion** | Can't find SEP triggers (0/100 success) — "trigger inversion harder than behavior discovery" | **PARTIAL** — wdiff's lens + taxonomy can identify trigger directions in weight space |
| **Mechanistic understanding** | How does introspection work mechanistically? | **YES** — wdiff's taxonomy + RMT + lens provides mechanistic decomposition |

### **2. WeightWatch (arXiv v3, Apr 2026) — Implicit Future Work**

| Gap | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-architecture** | Assumes same architecture | **YES** — wdiff's RoPE parity + cross-format = cross-arch ready |
| **Causal interpretation** | Correlational only (cosine similarity) | **PARTIAL** — wdiff's causal module implemented (unvalidated) |
| **Natural language interpretation** | Only behavioral vectors, no text | **NO** — DIT does this |
| **Trigger detection** | Only monitors, doesn't find triggers | **PARTIAL** — wdiff's lens + taxonomy can help |

### **3. DIT Limitations (ICLR 2026 §6) — Explicit Future Work**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Scaling up DIT** | Need diverse weight diffs + questions | **YES** — wdiff generates diverse, labeled weight diffs (taxonomy + RMT) |
| **Better architectures** | Need lossless access to model internals | **YES** — wdiff's streaming + taxonomy provides structured access |
| **Extended reasoning** | RL-based training for hard introspection | **NO** — requires RL training |

### **4. AlphaEdit+ / BetaEdit (ACL/IJCAI 2026) — Editing Gaps**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-term control** | High-dimensional optimization for cross-term interactions | **PARTIAL** — wdiff's OT module could help align edit directions |
| **Natural corpora** | Synthetic conflict patterns | **YES** — wdiff provides real weight diffs from real models |
| **Efficient cross-term control** | High-dimensional optimization too costly | **PARTIAL** — wdiff's OT + compressed sensing could approximate |

### **5. Weight Patching (arXiv Apr 2026) — Source-Level Localization**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-architecture** | Only same-architecture pairs | **YES** — wdiff's RoPE parity + cross-format |
| **Diagnostic repair** | Which components failed to acquire specialization | **YES** — wdiff's taxonomy + inspect identifies dead/outlier neurons |
| **Targeted repair** | Preserve/repair/reweight components | **PARTIAL** — wdiff's LoRA + OT merging could help |

### **6. Transcoder Adapters (arXiv Feb 2026) — Reasoning Model Diffing**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Non-MLP parameters** | Attention, embeddings unexplained | **YES** — wdiff diffs ALL parameters (attention, embeddings, MLP) |
| **Broader fine-tuning** | Pre-training stages, human-assistant post-training | **YES** — wdiff works on any fine-tuning type |
| **Cross-layer representations** | Matryoshka-style objectives | **PARTIAL** — wdiff's multi-layer taxonomy |

### **7. ASPD (arXiv Sep 2026) — Joint Activation-Parameter Decomposition**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Parameter Diffing** | "Identifying what changed in mechanisms of fine-tuned vs base" | **YES** — This IS wdiff's core capability! |
| **Joint activation-parameter diffing** | Combine activation diffing + parameter decomposition | **YES** — wdiff's lens + taxonomy bridges both |

### **8. Weight Patching (arXiv Apr 2026) — Source-Level Localization**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-architecture** | Only same-architecture | **YES** — wdiff's cross-format |
| **Diagnostic repair** | Which components failed | **YES** — wdiff's taxonomy + inspect identifies dead/outlier neurons |
| **Targeted repair** | Preserve/repair/reweight | **PARTIAL** — wdiff's LoRA + OT merging could help |

### **8. Delta-Crosscoder / Cross-Architecture Crosscoders**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Cross-architecture stability** | DFCs inconsistent across seeds | **YES** — wdiff's deterministic streaming + RMT |
| **Mirror features** | Base vs finetune confusion | **YES** — wdiff's taxonomy distinguishes mechanisms |
| **Provenance** | Explicit training vs data artifacts | **PARTIAL** — wdiff's taxonomy + RMT |

### **9. Transcoder Adapters (Feb 2026)**

| Future Work | Problem | wdiff Can Solve? |
|---|---|---|
| **Non-MLP parameters** | Attention, embeddings unexplained | **YES** — wdiff diffs ALL parameters |
| **Broader fine-tuning** | Pre-training, human-assistant, emergent misalignment | **YES** — wdiff works on any fine-tuning type |
| **Cross-layer representations** | Matryoshka-style objectives | **PARTIAL** — wdiff's multi-layer taxonomy |

### **10. ASPD (arXiv Sep 2026) — Explicit Future Work**

> **"Parameter Diffing (identifying what changed in the mechanisms of the fine-tuned compared to the base model) by jointly decomposing activation diffing and parameter decomposition. We leave this direction for future work."**

**→ THIS IS EXACTLY WHAT wdiff DOES.**

### **11. Weight Patching (arXiv Apr 2026)**

> **"Developing such diagnostic and targeted repair mechanisms is a promising direction for future work."**

---

## 🎯 WHAT wdiff CAN SOLVE — The "First" Opportunities

### **✅ STRONG MATCHES (wdiff directly solves these)**

| Gap | Paper(s) | wdiff's Solution | "First" Potential |
|---|---|---|---|
| **Parameter Diffing with joint activation-parameter grounding** | ASPD (Sep 2026) | **YES** — wdiff's lens + taxonomy + RMT = joint grounding | **YES — First streaming parameter diffing with joint grounding** |
| **Cross-architecture parameter diffing** | Weight Patching, Cross-Arch Crosscoders, Weight Patching | **YES** — RoPE parity + cross-format + streaming | **YES — First streaming cross-arch parameter diffing** |
| **Real diverse weight diffs for DIT training** | DIT (ICLR 2026) | **YES** — wdiff generates 5 mechanism types × 11 models × RMT labels | **YES — First diverse, labeled weight diff dataset** |
| **Cross-architecture parameter diffing with streaming** | Weight Patching, Cross-Arch Crosscoders | **YES** — Streaming + RoPE parity | **YES — First streaming cross-arch parameter diffing** |
| **Deterministic cross-architecture parameter diffing** | Cross-Arch Crosscoders (inconsistent across seeds) | **YES** — Deterministic streaming + RMT | **YES — First deterministic cross-arch parameter diffing** |
| **Parameter diffing for narrow fine-tuning** | Delta-Crosscoder | **YES** — Streaming + RMT works at any scale | **YES — First streaming narrow fine-tuning diffing** |
| **Source-level diagnostic repair** | Weight Patching | **YES** — Inspect + taxonomy identifies dead/outlier neurons | **YES — First streaming diagnostic repair tool** |
| **Non-MLP parameter diffing** | Transcoder Adapters (attention/embeddings unexplained) | **YES** — wdiff diffs ALL parameters | **YES — First full-parameter streaming diffing** |

---

## 🎯 WHAT wdiff CANNOT SOLVE (Yet)

| Gap | Paper(s) | Why Not |
|---|---|---|
| **Natural language interpretation of weight diffs** | DIT, Simple Baselines | Requires training LLM adapter (DIT) or LLM calls (Simple Baselines) |
| **Trigger inversion** | DIT (§6.2) | Requires search/RL — wdiff is static analysis |
| **Behavioral monitoring at inference** | WeightWatch | Requires inference-time activation monitoring |
| **Backdoor/unlearning detection at inference** | WeightWatch | Requires inference-time monitoring |
| **RL-based introspection reasoning** | DIT (§6.3) | Requires RL training |
| **Causal guarantees** | MNEME, Weight Patching | wdiff's causal module unvalidated |

---

## 🎯 YOUR "FIRST" STRATEGY — What to Claim

### **You CAN be first at:**

| Claim | Evidence |
|---|---|
| **First streaming weight-space forensics with RMT-grounded statistics** | No other tool streams + RMT p-values + FDR |
| **First cross-architecture parameter diffing with streaming** | No other tool streams + RoPE parity + cross-format |
| **First deterministic cross-architecture parameter diffing** | Cross-coders are probabilistic; wdiff is deterministic |
| **First 7-badge mechanistic taxonomy for weight diffs** | No other tool has Surgical Rank-1, Small-SV Signal, etc. |
| **First static logit lens with zero inference** | WeightWatch needs inference; DIT needs training |
| **First diverse, RMT-labeled weight diff dataset** | 5 mechanisms × 11 models × RMT labels = unique resource |
| **First streaming parameter diffing with joint activation-parameter grounding** | ASPD explicitly leaves this for future work |

---

## 🎯 RECOMMENDED PAPER POSITIONING

**Don't claim:** "First weight-space forensics tool" (WeightWatch exists)

**DO claim:** "First **streaming**, **RMT-grounded**, **cross-architecture** weight-space forensics tool with **mechanistic taxonomy** and **static semantic decoding**"

**Your unique combination:** Streaming + RMT p-values/FDR + Cross-format RoPE parity + 7-badge taxonomy + Static logit lens = **no other tool has all 5**

---

## 🎯 IMMEDIATE ACTION — Update Paper Claims

In your paper, change:
- ❌ "First weight-space forensics tool"
- ✅ "First **streaming**, **RMT-grounded**, **cross-architecture** weight-space forensics tool with **mechanistic taxonomy** and **static semantic decoding**"

**Add a "Related Work" table row showing your unique combination:**

| Feature | WeightWatch | DIT | CrossCoder | **wdiff** |
|---|---|---|---|---|
| Streaming | ❌ | ❌ | ❌ | ✅ |
| RMT p-values/FDR | ❌ | ❌ | ❌ | ✅ |
| Cross-architecture | ❌ | ❌ | ✅ (probabilistic) | ✅ (deterministic) |
| Mechanistic taxonomy | ❌ | ❌ | ❌ | ✅ (7 badges) |
| Static semantic decoding | ❌ (needs inference) | ✅ (needs training) | ❌ | ✅ (zero inference) |
| Full parameter coverage | ❌ (MLP only) | ✅ | ✅ | ✅ |

---

**This is your defensible "first" — the unique combination of 5 capabilities that no other tool has.**