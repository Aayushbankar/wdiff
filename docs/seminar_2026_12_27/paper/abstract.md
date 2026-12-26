# Abstract

**WeightDiff (`weight-diff`): A CPU-Oriented Weight-Space Auditing Workflow for Inspecting LLM Fine-Tunes**

**Aayush Bankar**  
Independent Researcher  
aayushbankar42@gmail.com  

---

Behavioral benchmarks alone obscure what fine-tuning alters inside large language model (LLM) weights, while loading multiple checkpoints simultaneously can exceed consumer host memory and naive cross-format diffs conflate attention coordinate layouts. We present **WeightDiff** (`wdiff`), an integrated, memory-conscious, CPU-oriented workflow for auditing weight deltas across SafeTensors and GGUF checkpoints without inference. `wdiff` aligns and streams matched tensor pairs synchronously, enforces cross-format Rotary Position Embedding (RoPE) coordinate parity, and pairs a Golub–Kahan–Lanczos single-step max-singular-value randomization test (`sign_flip` default, $K=50$) with Grassmannian subspace geometry, chunked static unembedding projections, and cross-domain matrix descriptors. In controlled validation, RoPE parity restores exact coordinate identity ($\Delta F = 1.3662 \to 0.0$, $\cos = 1.0$) on identical float32 weights; `sign_flip` randomization reduces false detections under heteroscedastic Gaussian and Laplace noise from `40/40` (`entry_permutation`) to `0–1/40` while retaining `20/20` Rank-4+Laplace recovery; and structural taxonomy classification achieves `29/30` (`96.7%`) on a 5-class suite and `35/36` (`97.2%`) across all six structural categories in `SmolLM2-360M` (`recall@{3,6,12} = 1.0`). Real Q4\_K\_M case studies distinguish compact rank-1-dominant updates in shared-base abliteration pairs (`LFM3-1.7B` and `Qwen2.5-1.5B-Abliterated`) from high-rank distributed shifts across `Llama-3.2-3B` SFT checkpoints and an unmatched-lineage `DeepSeek-R1-Distill-Qwen-1.5B` cross-checkpoint comparison, while highlighting Q4\_K\_M discretization confounding and readiness-heuristic saturation (`12/12 POOR`).

**Keywords:** model diffing · weight-space auditing · Random Matrix Theory · RoPE parity · LLM checkpoints
