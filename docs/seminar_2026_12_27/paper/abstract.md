# Abstract

**WeightDiff (wdiff): Memory-Bounded Weight-Space Forensics for Auditing LLM Fine-Tunes Without Inference**

**Aayush Bankar**  
Independent Researcher  
aayushbankar42@gmail.com  

---

Evaluating fine-tuned large language models by benchmark scores alone reveals *how well* a model performs, but not *what mechanically changed* inside its weights — making it hard to distinguish surgical safety removal, low-rank adaptation, quantization drift, or ordinary training noise. This paper presents **wdiff**, an open-source, CPU-only framework for weight-space diffing of LLM checkpoints (SafeTensors, sharded, and GGUF formats) that operates without any model inference. wdiff streams tensor pairs through a ring buffer so heap memory scales with the largest tensor rather than total model size, applies cross-format RoPE coordinate parity to prevent false divergence, and analyzes each weight delta ΔW with randomized SVD, Random Matrix Theory signal detection (Marčenko–Pastur edge with Tracy–Widom corrections, per-singular-value p-values, and FDR control), Grassmannian subspace geometry, and a static logit lens that decodes promoted and suppressed concepts directly from ΔW singular vectors. A forensic taxonomy classifies every layer delta (e.g., Surgical Rank-1 Ablation, Low-Rank Adapter, Stochastic SGD Noise). On a real-world case study (LFM3-1.7B Base vs. Uncensored, 287 tensors), wdiff identifies 17 rank-1 ablation layers and decodes suppressed refusal concepts (*unfortunately, prohibited, impossible*) with zero forward passes. Across 11 models (360M–9.2B parameters), single-model inspection sustains 20–25M parameters/second on CPU; shallow diff of 1.5B models completes in ~400s. Because it requires no GPU, wdiff serves both responsible model auditing and hands-on teaching of ML interpretability in resource-constrained laboratories.

**Keywords:** model diffing · weight-space forensics · Random Matrix Theory · logit lens · LLM auditing · responsible AI · ML education