# Phase 10 — Independent Jury Review (`FINAL_REVIEW.md`)

**Overall Verdict:** **Weak Accept / Borderline Accept (Workshop / Regional Seminar / Applied Systems Track)**; **Reject at Top-Tier Venue (NeurIPS/ICML)** without behavioral validation and FP16 quantization controls.
**Confidence:** 4/5

## Strengths
1. **Practical Systems Contribution**: CPU-only, zero-inference weight-space inspection with cross-format SafeTensors/GGUF support and exact RoPE coordinate deinterleaving (`head_count` / `head_count_kv`).
2. **Honest & Transparent Reporting**: The reconstructed paper accurately distinguishes implemented behavior (full SVD in `rmt_signal_rank`, $\ge 3T$ deep-mode heap, 6 taxonomy badges, SVD sign ambiguity) from standalone library extensions and explicitly discloses all 5 limitations.
3. **Empirically Grounded Subspace Finding**: The layer-wise Llama-3.2-3B analysis (`blk.14.attn_q` $\theta_{\max} = 74.8^\circ$ in Dolphin3.0 vs.\ $26.96^\circ$ in Hermes-3 despite identical $\Delta F \approx 0.14$) is a clear, reproducible demonstration of why Grassmannian geometry complements Frobenius norm.

## Major Concerns
1. **No Behavioral Validation**: Static weight-space metrics and logit-lens token associations are not correlated with downstream refusal rates, perplexity, or MMLU/GSM8K shifts.
2. **Quantization Confounding**: All 5 model pairs are compared at Q4_K_M; without an FP16-vs-Q4_K_M baseline on at least one pair, quantization error cannot be cleanly separated from fine-tuning deltas.
3. **RMT Null-Model & Runtime Bottleneck**: Linear bulk $p$-values (`1 - s/edge`) are heuristic rather than exact MP CDF, and calling full `np.linalg.svd` inside `rmt_signal_rank` causes `>900s` timeouts on full 1.5B `--deep` runs.

## Minor Concerns
- Raw JSON logs for the 12-checkpoint `inspect` sweep and `Qwen→R1` diff should be archived alongside the paper for full artifact reproducibility.
- `PipelinedRingBuffer.run()` should be wired into `diff.py` in the next engineering release.

## Reproducibility Assessment
- **Code & Unit Tests**: High (`235 passed`).
- **Synthetic & SFT Experiments**: High (directly reproducible from repo & raw JSONs).
- **LFM3 / Qwen-Ablation / 12-Model Inspect**: Moderate (archived JSONs/logs present, some checkpoints missing from disk).
