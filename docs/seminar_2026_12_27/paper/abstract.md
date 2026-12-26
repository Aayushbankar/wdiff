# Abstract

**WeightDiff (`weight-diff`): CPU-Only, Inference-Free Weight-Space Inspection for Auditing LLM Fine-Tunes**

**Aayush Bankar**  
Independent Researcher  
aayushbankar42@gmail.com  

---

Behavioral benchmarks alone obscure what fine-tuning alters inside large language model (LLM) weights, while naive checkpoint diffs exhaust host RAM and conflate attention layouts. We introduce **WeightDiff** (`wdiff`), a CPU-only framework for auditing weight deltas across SafeTensors and GGUF checkpoints. `wdiff` streams matched tensor pairs synchronously, enforces exact Rotary Position Embedding (RoPE) parity, and combines Lanczos-accelerated permutation Random Matrix Theory ($K=50$) with Grassmannian geometry, static unembedding projections, and cross-domain matrix descriptors. In controlled validation, RoPE parity eliminates layout divergence ($\Delta F = 0.0$ vs. $1.365$), `wdiff` achieves $30/30$ structural taxonomy accuracy on `SmolLM2-360M`, and permutation calibration lowers Laplace null false positives from $40/40$ to $3/40$. On a reproduced `Qwen2.5-1.5B` triplet, ablation and `R1-Distill` occupy orthogonal subspaces across all 196 2-D layers ($\text{mean }\cos = 0.0180$) while dropping safety refusals from $8/8$ to $0/8$ and $1/8$.

**Keywords:** model diffing · weight-space forensics · Random Matrix Theory · logit lens · LLM auditing
