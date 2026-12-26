# Presentation Slides Outline — WeightDiff (`wdiff`)

**Event:** National Seminar on AI in Education, SSCCS Bhavnagar (27 December 2026)  
**Presenter:** Aayush Bankar  
**Deck Artifacts:** `wdiff_presentation.tex` → `wdiff_presentation.pdf` (Beamer 16:9, **11 core + 6 backup slides**) and `generate_presentation.py` → `wdiff_presentation.pptx`.  
**Branch:** `research-cross-domain-enhancement` (`284` passing tests, Ruff clean).

---

## Core Slides (1–11)

1. **Slide 1 — Title:** `WeightDiff (weight-diff)`: CPU-Only, Inference-Free Weight-Space Inspection for Auditing LLM Fine-Tunes.
2. **Slide 2 — The Auditability Gap:** Model cards vs.\ weight mechanics ($\Delta W^{(\ell)} = W_A^{(\ell)} - W_B^{(\ell)}$ separating rank-1, low-rank, sparse, and distributed updates).
3. **Slide 3 — Why Naive Weight Inspection Fails:** Host RAM limits ($\sim 8$~GiB), SafeTensors vs.\ GGUF RoPE coordinate mismatch ($3\text{--}5\times$ fake divergence), and uncalibrated Frobenius norms / Gaussian thresholds.
4. **Slide 4 — The `wdiff` Architecture:** Updated synchronous `mmap` pairwise loop (`fig1_arch`) with Stage `4a–4e`: Lanczos permutation RMT ($K=50$, 20-step, 4 threads) and `--cross-domain` operators (Frobenius alignment, DDM correlation, MELO, ResiRuler, cut distance).
5. **Slide 5 — What Does `wdiff` Detect?:** Six RMT-grounded 2-D structural delta categories (`fig_taxonomy_heatmaps`): strict precedence `1 → 6`, `35%` sparse cutoff, 1-D vector exclusion, and observed geometry vs.\ hypothesized provenance boundary.
6. **Slide 6 — Controlled Verification:** RoPE parity ($\Delta F: 1.365 \to 0.0$), Gaussian null (`0/300` FP), BBP transition ($\sigma(mn)^{1/4}=0.135$), and heavy-tailed Laplace permutation (`40/40 → 3/40` FP, `20/20` Rank-4 recovery, 20-step Lanczos cutting `1536×8960` FFN from `~282s` to `35.6s`).
7. **Slide 7 — Controlled Validation (`SmolLM2-360M`) & 6-Badge Checks:** `30/30` classification (`signal rank = 1`, `8`, `0`), `recall@3/6/12 = 1.0` triage, and all 6 badges verified across 5 real GGUF models (`9.10 GB`, SHA-256 verified).
8. **Slide 8 — Subspace Geometry & Static Unembedding:** Reproduced `Llama-3.2-3B` Grassmannian separation (`Dolphin3.0` $\theta_{\max}=74.80^\circ$ vs.\ `Hermes-3` $26.96^\circ$ at equal $\Delta F$), reproduced `LFM3` `K=50` low-rank `ffn_down` (`rank 2–4`, $E_1=94.2\text{--}98.0\%$), and static unembedding $\ell = W_U u_1$ lexical caveats.
9. **Slide 9 — Same-Base Triplet & Behavioral Refusal Evaluation:** `Qwen2.5-1.5B` triplet (`fig7_triplet_crossdomain`): `Abliterated` (`ffn_down` rank `2–9`, $E_1=84.1\text{--}98.4\%$) vs.\ `R1-Distill` (rank `56–98`, $E_1=9.5\text{--}20.8\%$) are orthogonal across all `196` 2-D `blk.*` layers (`mean cos = 0.0180`, `max |cos| = 0.0664`, $\theta \approx 89^\circ$) while `llama-server` refusals drop `8/8 (100%) → 0/8 (0%)` and `1/8 (12.5%)`.
10. **Slide 10 — Limitations & Reproducibility:** Q4\_K\_M confound, reproduction boundaries (`5/5` diff pairs on sampled layers, `11/12` inspect reproduced, `Llama-3.2-1B` inspect archived, `LFM3` behavior skipped in `llama.cpp 0.5.0-dev`), `K=50` `1/51` resolution limit, `284` passing tests, and `REPRODUCE.md`.
11. **Slide 11 — Conclusion:** Key takeaway — *"Weight geometry shows how a checkpoint changed; behavioral testing verifies what it does."*

---

## Backup Slides (Backup 1–6 / Slides 12–17)

- **Backup 1:** Six-class taxonomy thresholds & precedence (`sparsity >= 35%`, RMT `signal rank = 1`, `r_s <= 40`, 1-D exclusion).
- **Backup 2:** Permutation FWER math, 20-step Lanczos speedup (`282s → 35.6s`), and closed-form heuristic defects.
- **Backup 3:** Five cross-domain descriptors in `cross_domain.py` + Grassmannian chordal/geodesic/Uhlmann equations.
- **Backup 4:** Controlled float32 RoPE recovery & `SmolLM2-360M` `blk.15.ffn_down` memory profile (`188.28 MB` `tracemalloc`, `441.56 MB` `RssAnon`).
- **Backup 5:** 12-model inspect sweep (`11/12` reproduced, corrected `3.21B` Llama params, count-based `POOR` threshold defect).
- **Backup 6:** 5-pair reproduced permutation summary table & exact CLI reproduction commands.
