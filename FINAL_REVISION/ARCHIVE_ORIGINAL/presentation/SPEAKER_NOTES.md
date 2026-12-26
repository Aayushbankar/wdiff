# Speaker Notes & Technical Q&A — WeightDiff (`wdiff`)

**Target Duration:** 10 minutes (Core Slides 1–11: ~45–60 seconds per slide).  
**Backup Slides:** Backup 1–6 (Slides 12–17, for technical Q&A).

---

## Core Presentation (Slides 1–11)

### Slide 1 — Title (~45s)
- **Main Point:** Introduce `wdiff` as an inference-free, CPU-only weight inspection tool.
- **Spoken Explanation:** Open-weight fine-tuned LLMs often carry informal labels like "abliterated" or "distilled," yet downstream users rarely inspect the weights themselves. WeightDiff (`wdiff`) brings structured weight-space inspection to standard CPU workstations without running model inference.
- **Transition:** Let's start with the auditability gap this addresses.
- **Likely Question:** *Is `wdiff` meant to replace evaluation benchmarks?*  
  **Answer:** No—it complements behavioral benchmarks by inspecting parameter structure rather than task outputs.

### Slide 2 — The Auditability Gap (~55s)
- **Main Point:** Behavioral benchmarks cannot distinguish structural parameter edits.
- **Spoken Explanation:** When a model card advertises an uncensored or distilled checkpoint, benchmarks like MMLU or GSM8K only measure aggregate output accuracy. If we subtract Base weights from Fine-Tuned weights ($\Delta W = W_A - W_B$), fundamentally different modifications—rank-1 orthogonalization, low-rank adapters, or broad distillation—produce distinct matrix structures. Our research question is: *can we isolate fine-tuning mechanisms in weight space without GPU inference?*
- **Transition:** Why don't people already inspect weights this way? Three concrete barriers stand in the way.
- **Likely Question:** *Why not just run inference on a few prompts?*  
  **Answer:** Inference requires GPU memory for multi-billion-parameter models and still cannot reveal parameter rank, sparsity, or layout shifts.

### Slide 3 — Why Naive Weight Inspection Fails (~50s)
- **Main Point:** Three systems and statistical barriers block naive weight diffing on CPU.
- **Spoken Explanation:** First, loading two multi-billion-parameter checkpoints into RAM exhausts typical workstation memory ($\sim 8$~GiB). Second, SafeTensors and GGUF store Rotary Position Embedding (RoPE) query and key projections in incompatible coordinate layouts, causing naive diffs to report spurious $3$–$5\times$ attention divergence. Third, aggregate Frobenius norms hide rank structure, and closed-form Gaussian thresholds fail on heavy-tailed or quantized deltas.
- **Transition:** Here is how `wdiff` addresses all three in one synchronous workflow.
- **Likely Question:** *Does RoPE mismatch affect every tensor in a transformer?*  
  **Answer:** No—only attention query and key projections (`attn_q`, `attn_k`), where RoPE rotations are applied.

### Slide 4 — The `wdiff` Architecture (~55s)
- **Main Point:** `wdiff` pairs synchronous `mmap` streaming, Lanczos permutation RMT, and cross-domain descriptors.
- **Spoken Explanation:** Checkpoints A and B remain memory-mapped. We align canonical tensor names across architectures, apply exact inverse RoPE permutation when comparing across formats, and process one matched tensor pair at a time inside a synchronous loop (`_run_paired_buffer`). Alongside metrics, subspace geometry, and static unembedding projections, Stage 4e (`--cross-domain`) computes Frobenius alignment, DDM correlation, MELO normalization, ResiRuler displacement, MAD noise gating, and cut distance on CPU.
- **Transition:** What structural patterns does the taxonomy classify?
- **Likely Question:** *Why synchronous execution instead of multi-threaded prefetching?*  
  **Answer:** `wdiff` v0.3.0 executes `_run_paired_buffer` synchronously so peak allocations stay bounded to single-tensor workspaces on CPU.

### Slide 5 — What Does `wdiff` Detect? (~50s)
- **Main Point:** Six RMT-grounded categories describe observed 2-D matrix geometry, not proven training provenance.
- **Spoken Explanation:** Each 2-D weight delta is assigned in strict precedence inside `classify_weight_delta`: Unmodified, Sparse Delta ($\ge 35\%$ zeros), Rank-1-Dominant ($\textit{signal rank}=1$), No Detected Spectral Signal ($\textit{signal rank}=0$), Low-Rank-Dominant ($2 \le \textit{signal rank} \le 64, r_s \le 40$), and Distributed Spectral. Rules 1–2 and 1-D vector exclusion short-circuit before running SVD. Crucially, categories reflect observed matrix geometry, not proven training provenance.
- **Transition:** How well does the RMT detector behave in controlled experiments?
- **Likely Question:** *How are 1-D bias or norm vectors handled?*  
  **Answer:** They trivially have stable rank $1.0$ and are explicitly excluded from 2-D matrix rank rules (exact thresholds are in Backup 1).

### Slide 6 — Controlled Verification (~65s)
- **Main Point:** Controlled tests verify RoPE parity, Gaussian null/BBP behavior, and why Lanczos-accelerated $K=50$ permutation is primary for heavy tails.
- **Spoken Explanation:** First, RoPE parity drops divergence on identical float32 weights from $\Delta F = 1.365$ to exact $0.0$. Second, on Gaussian noise we observe $0/300$ detections (95% CI $[0, 0.0122]$) and BBP transition onset matching $\sigma(mn)^{1/4}=0.135$—we treat this as an empirical check, *not* universal calibration. On heavy-tailed Laplace noise, the closed-form heuristic fails $40/40$ times. Our primary Westfall–Young permutation test ($K=50, \alpha=0.05$) cuts Laplace false positives to $3/40$ (CI $[0.0157, 0.2039]$, min $p = 1/51 \approx 0.0196$) with $20/20$ Rank-4 recovery—and 20-step Lanczos across 4 threads cuts a $1536\times 8960$ FFN layer from $\sim 282\text{s}$ to $35.6\text{s}$.
- **Transition:** Next, we test the classifier on real `SmolLM2-360M` weights and check all 6 taxonomy badges across real GGUF models.
- **Likely Question:** *Does $3/40$ prove tight 5% FWER calibration on heavy-tailed noise?*  
  **Answer:** No—with $n=40$ trials and $K=50$ permutations, the confidence interval is wide ($[0.0157, 0.2039]$); it demonstrates substantial robustness improvement over $40/40$, not tight asymptotic calibration.

### Slide 7 — Controlled Validation & Real-Badge Checks (~55s)
- **Main Point:** `30/30` classification (`recall@3/6/12 = 1.0` triage) on `SmolLM2-360M` plus 6-badge verification across 5 GGUFs (`9.10` GB).
- **Spoken Explanation:** Injecting five known edit types across six real layers of `SmolLM2-360M` yields `30/30` (`100%`, CI $[0.8843, 1.0]$) accuracy and exact signal ranks (`1`, `8` for LoRA $r=8$ with $r_s=8.0\le 40$). Ranking all 30 `ffn_down` layers by cheap shallow $\Delta F$ hits `recall@3/6/12 = 1.0`. Across 5 real GGUF models (`9.10` GB, hash-verified), all 6 badges trigger cleanly with `FULL_RANK_CPT = 70` and `SPARSE_UPDATE = 35%`.
- **Transition:** Beyond rank and sparsity, how do subspace geometry and unembedding projections separate real fine-tunes?
- **Likely Question:** *Why use shallow $\Delta F$ for layer triage?*  
  **Answer:** Full permutation SVD across hundreds of tensors on CPU is slow; shallow $\Delta F$ provides a fast, zero-SVD triage ranking to prioritize layers for deep analysis.

### Slide 8 — Subspace Geometry & Static Unembedding (~55s)
- **Main Point:** Principal angles separate SFT variants at identical $\Delta F$; static unembedding captures lexical associations only.
- **Spoken Explanation:** On `Llama-3.2-3B`, `Dolphin3.0` and `Hermes-3` share virtually identical aggregate $\Delta F$ ($0.141$ vs.\ $0.140$) yet diverge by $\theta_{\max} = 74.80^\circ$ vs.\ $26.96^\circ$ subspace rotation at `blk.14.attn_q`. On reproduced `LFM3-1.7B`, $K=50$ permutation retains $E_1=94.2\%\text{--}98.0\%$ with $\text{signal rank}=2\text{--}4$ in `blk.{11--15,23}.ffn_down`, while projecting $u_1$ onto $W_U$ surfaces linear lexical poles—never causal suppression.
- **Transition:** Now let's look at our headline cross-domain finding: two completely different fine-tunes applied to the *exact same base model*.
- **Likely Question:** *Why can't static unembedding prove refusal suppression?*  
  **Answer:** SVD singular vectors have arbitrary $\pm u_1$ sign and lack forward-pass activation context; they reflect linear vocabulary alignment, not causal behavior.

### Slide 9 — Same-Base Triplet & Behavioral Refusal Evaluation (~65s)
- **Main Point:** Refusal ablation and `R1-Distill` on `Qwen2.5-1.5B` occupy orthogonal subspaces ($\cos = 0.0180$) while both collapse safety refusals.
- **Spoken Explanation:** Comparing two fine-tunes from the identical `Qwen2.5-1.5B-Instruct` checkpoint (338 matched tensors): `Abliterated` concentrates changes into low-rank `ffn_down` updates ($\Delta F=0.0474$, rank $2\text{--}9$, $E_1=84.1\%\text{--}98.4\%$, row displacement $0.08\text{--}0.21$), whereas `R1-Distill` reorganizes weights broadly ($\Delta F=1.1045$, rank $56\text{--}98$, $E_1=9.5\%\text{--}20.8\%$, row displacement $3.78\text{--}4.03$). Remarkably, across all 196 2-D `blk.*` layers, Frobenius cosine averages $0.0180$ ($\max|\cos|=0.0664$, $\theta \approx 89.0^\circ$), yet `llama-server` refusals fall from $8/8$ ($100\%$) to $0/8$ ($0\%$) and $1/8$ ($12.5\%$).
- **Transition:** Let's state our explicit methodological boundaries and reproduction artifacts before concluding.
- **Likely Question:** *If ablation and distillation are orthogonal in weight space, how did both drop refusals?*  
  **Answer:** Orthogonal parameter edits can still alter downstream activations or compliance behavior along different internal circuit mechanisms—which is why weight geometry must be paired with behavioral testing rather than replacing it.

### Slide 10 — Limitations & Reproducibility (~50s)
- **Main Point:** Explicit experimental boundaries and full verification on branch `research-cross-domain-enhancement`.
- **Spoken Explanation:** Four boundaries scope our work: all real pairs are evaluated at Q4\_K\_M without FP16 controls; all 5/5 diff pairs (on sampled filtered layers) and 11/12 inspect runs are reproduced while `Llama-3.2-1B` inspect remains archived; behavioral refusal was evaluated on the `Qwen2.5-1.5B` triplet (`LFM3` skipped because `llama.cpp 0.5.0-dev` lacks `lfm3`); and $K=50$ bounds $p$-value resolution to $1/51 \approx 0.0196$. All `284` passing tests, deterministic scripts, and SHA-256 logs are documented in `REPRODUCE.md`.
- **Transition:** To close, here are our three core takeaways.
- **Likely Question:** *What can an external reviewer reproduce right now?*  
  **Answer:** All 284 `pytest` tests, Ruff lint checks, `FINAL_AUDIT/run_phase_c_experiments.py`, `scripts/run_real_model_experiments.py`, and `scripts/run_behavioral_eval.py`.

### Slide 11 — Conclusion (~45s)
- **Main Point:** Three core conclusions and closing takeaway.
- **Spoken Explanation:** First, permutation RMT plus Grassmannian and cross-domain descriptors isolate ablation, SFT subspace rotation, and distillation ($26\times$ ladder). Second, same-base ablation and distillation occupy orthogonal subspaces across all 196 layers ($\cos=0.0180$) while dropping refusals. Third, `mmap` streaming, RoPE parity, and 20-step Lanczos make auditing practical on standard laptops. Remember: weight geometry shows *how* a checkpoint changed; behavioral testing verifies *what* it does.

---

## Difficult Audience Questions (Technical Q&A Reference)

1. **Permutation RMT vs.\ Closed-Form Heuristic:**  
   *Q: Why is the permutation test primary instead of the closed-form Tracy–Widom formula?*  
   *A:* Closed-form `rmt.py` mixes GUE ($x^{-3/2}$) and GOE ($-\frac{2}{3}x^{3/2}$) tails, uses non-uniform bulk scores, and fails $40/40$ under Laplace noise. Westfall–Young permutation (`K=50`, $p_{\min}=1/51\approx 0.0196$) preserves the empirical marginal and drops Laplace false positives to `3/40` while retaining `20/20` Rank-4 recovery.

2. **Lanczos Acceleration Equivalence:**  
   *Q: Does replacing full SVD with 20-step Golub–Kahan–Lanczos in permutation nulls change detection?*  
   *A:* No—Westfall–Young step-down testing only needs $s_{1,k}^{\text{null}}$ (the top singular value of each shuffled replicate). Computing only $s_1$ via 20-step Lanczos across 4 thread-local buffers cuts a $1536\times 8960$ layer from $\sim 282\text{s}$ to $35.6\text{s}$ while matching exact Phase C Laplace/Rank-4 results.

3. **Sparse Threshold Update ($65\% \to 35\%$):**  
   *Q: Why lower the Sparse Delta threshold from $65\%$ to $35\%$?*  
   *A:* Real sparse pruning/merging updates (and `SmolLM2-360M` controlled edits) can exhibit $\ge 35\%$ exact/near-zero entries before SVD, and Rule 2 short-circuiting avoids running costly permutation SVD on predominantly sparse tensors.

4. **Quantization Confounds & `POOR` Inspect Flags:**  
   *Q: Why do all 12 Q4\_K\_M models trigger `POOR` in single-model inspection?*  
   *A:* Raw count-based thresholding ($>3$ outlier layers above score `15.0`) saturates universally under 4-bit quantization (`65.1%`–`83.2%` outlier layers). Separating quantization from fine-tuning requires FP16 vs.\ Q4\_K\_M control pairs.

5. **RoPE Parity & Memory Profile:**  
   *Q: Is `tracemalloc` (`188.28 MB`) / `RssAnon` (`441.56 MB`) a universal memory limit?*  
   *A:* No—it is the measured footprint on one `960×2560` (`9.38 MB` float32) `ffn_down` deep run, reflecting `float64` SVD temporary buffers and Python/NumPy runtime overhead.

6. **Behavioral Evaluation Scope:**  
   *Q: Why weren't `LFM3-1.7B` behavioral refusal rates included alongside `Qwen2.5-1.5B`?*  
   *A:* The installed local `llama.cpp 0.5.0-dev` / `llama-server` build does not yet support the `lfm3` architecture, so we evaluated `Qwen2.5-1.5B-Instruct`, `Abliterated`, and `R1-Distill` (plus 4 neutral control prompts) cleanly and marked `LFM3` behavioral as skipped.
