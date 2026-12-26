# COMPLETE FIELD MAP — Weight-Space Analysis, Model Editing, and Model Diffing (2021–2026)

> **Revision Status:** Updated for `wdiff` package `0.4.0` / revision branch `v.04.02` (branched from `main` @ `35e875e5`). All capability claims below are reconciled against verified `src/wdiff/` implementations and `FINAL_REVISION/AUDIT/IMPLEMENTATION_AUDIT.md`.

---

## 1. Foundational & Contemporary Literature Lineage

| Year | Work | Venue / Identifier | Core Contribution | Domain |
|---|---|---|---|---|
| **2021** | **WeightWatcher** (Martin & Mahoney) | JMLR 22(165):1–73 | Heavy-tailed ESD power-law metrics for single-checkpoint spectral diagnostics | Spectral Diagnostics |
| **2022** | **Model Soups** (Wortsman et al.) | ICML 2022 | Averaging fine-tuned checkpoints in weight space improves accuracy | Model Merging |
| **2022** | **Fisher Merging** (Matena & Raffel) | NeurIPS 2022 | Fisher-information-weighted parameter averaging | Model Merging |
| **2022** | **Task Arithmetic** (Ilharco et al.) | ICLR 2023 | Task vectors $\tau = \theta_{\mathrm{ft}} - \theta_{\mathrm{pre}}$ for linear editing | Task Arithmetic |
| **2023** | **Task Arithmetic in Tangent Space** | NeurIPS 2023 | Linearized fine-tuning improves task-vector disentanglement | Task Arithmetic |
| **2023** | **TIES-Merging** (Yadav et al.) | NeurIPS 2023 | Trim, elect sign, and disjoint merge to reduce parameter interference | Model Merging |
| **2023** | **ROME / MEMIT** (Meng et al.) | NeurIPS 2022 / ICLR 2023 | Locate-and-edit causal rank-one/multi-rank factual memory updates | Model Editing |
| **2023** | **Knowledge Editing Surveys** | EMNLP 2023 / ACM CS 2024 | Taxonomies across external memory, global optimization, and local edits | Model Editing |
| **2024** | **Arcee's MergeKit** (Goddard et al.) | EMNLP 2024 Industry (`10.18653/v1/2024.emnlp-industry.36`) | Open-source merging suite and lazy checkpoint differential utilities | Model Merging / Diffing |
| **2024** | **Sparse CrossCoders** | Anthropic / NeurIPS 2024–2025 | Joint sparse dictionary learning on paired model activations | Activation Diffing |
| **2024** | **Refusal in LLMs Is Mediated by a Single Direction** (Arditi et al.) | NeurIPS 2024 (`arXiv:2406.11717`) | Activation-space single-direction intervention study | Interpretability |
| **2025** | **Small Singular Values Matter** (Staats, Thamm, & Rosenow) | NeurIPS 2025 | Structured signal present in small singular values of transformer weights | RMT / Interpretability |
| **2025** | **Dyson Brownian Motion in Weights** (Hajizadeh et al.) | Phys. Rev. E 111:015303 | Random-matrix level repulsion and eigenvalue dynamics during SGD | RMT / Dynamics |
| **2026** | **Watch the Weights** (Zhong & Raghunathan) | ICLR 2026 (`arXiv:2508.00161`) | Unsupervised monitoring and spectral control of fine-tuned LLMs | Weight Monitoring |
| **2026** | **DIT (Weight Diff Introspection)** (Goel, Kim, Shavit, & Wang) | ICLR 2026 (`arXiv:2510.05092`) | Trains LoRA introspection adapters to verbalize weight differences | Weight Diffing |
| **2026** | **Delta-Crosscoder / Transcoder Adapters / Cross-Arch Crosscoders** | EMNLP / arXiv 2025–2026 | Delta-loss and cross-architecture dictionary learning for model diffing | Model Diffing |
| **2026** | **deltaw** (Martin) | GitHub (`tcmartin/deltaw`) | Open-source tensor-level checkpoint inspection utility | Weight Diffing |
| **2026** | **Cross-Domain Structural Baselines** | *Nat. Commun.* (`MELO`, Zheng et al. 2026); `bioRxiv` (`ResiRuler`, Baker et al. 2026); *NAR* (`PDBFlex`, Hrabe et al. 2016); *Acta Cryst. D* (Schneider 2000) | Magnitude-normalized delta, per-unit displacement norms, centered matrix correlation, and MAD error scaling adapted here to $\Delta W$ matrices | Bioinformatics / Structural Biology |

---

## 2. How `wdiff` Maps to Open Research & Tooling Gaps

### Implemented & Verified Core Workflow (`src/wdiff/`)

1. **Memory-Bounded Synchronous Streaming (`diff.py`, `ring_buffer.py`):** Opens `.safetensors`, sharded `.safetensors`, and `.gguf` checkpoints via `mmap` and executes pairwise comparisons one matched tensor pair at a time inside `_run_paired_buffer` (wrapping the `PipelinedRingBuffer` depth-2 interface), bounding active tensor heap to a single matched pair plus workspace buffers on CPU.
2. **Cross-Format Coordinate Parity & Partial Shape Slicing (`rope.py`, `readers/naming.py`, `diff.py`):** Automatically maps naming conventions across Hugging Face and GGUF architectures (LLaMA, Qwen2, Gemma/Gemma2, Phi-3), reverses GGML interleaved rotary coordinates (`deinterleave_rope`) to match split-half SafeTensors layouts within compatible topologies, and slices common prefixes on single-axis mismatches (e.g., vocabulary expansion).
3. **Randomization-Calibrated RMT & Full-Spectrum Energy (`rmt.py`, `spectral.py`):** Replaces uncalibrated closed-form MP/TW thresholds (retained only as `rmt_signal_rank` fallback) with `rmt_signal_rank_permutation`, a **single-step max-singular-value randomization test** (`null_method="sign_flip"` default, $K=50$ replicates, $p_{\min}=1/(K+1)\approx 0.0196$, accelerated via 24-step Golub–Kahan–Lanczos bidiagonalization). Computes exact full-Frobenius top-1 energy $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$, stable rank $r_s = \|\Delta W\|_F^2 / \sigma_1^2$, and full-spectrum variance-weighted Shannon effective rank $r_{\mathrm{eff}} = \exp(-\sum p_i \log p_i)$.
4. **Grassmannian Subspace Geometry (`spectral.py`):** Evaluates top-$k$ ($k=16$) left-singular-vector principal angles, chordal distance, geodesic distance, and Uhlmann low-rank state fidelity on $\mathrm{Gr}(k, m)$.
5. **Static Unembedding Projection (`lens.py`):** Projects the leading delta singular vector $u_1$ through chunked $W_U$ ($4096$ rows/chunk, $<70$~MB RAM) to surface lexical associations without forward passes (requires aligned vocabulary; subject to $\pm u_1$ sign ambiguity).
6. **Cross-Domain Matrix Descriptors (`cross_domain.py`):** Exposes `row_col_l1_discrepancy` ($\max(\|A-B\|_\infty, \|A-B\|_1)$), `magnitude_normalized_delta` (reporting both median and mean to mitigate near-zero quantized denominators), `per_neuron_displacement`, flattened `frobenius_alignment` (`high_alignment`, `moderate_alignment`, `low_alignment`, anti-alignment), MAD `uncertainty_threshold` heuristic, and `delta_matrix_correlation` (Pearson/Spearman).
7. **Six-Category Structural Heuristic Taxonomy (`taxonomy.py`):** Assigns deterministic structural badges (`No Significant Change Detected`, `Sparse Delta Pattern`, `Rank-1-Dominant Update`, `No Detected Signal (Selected Null)`, `Low-Rank-Dominant Update`, `Distributed Spectral Update`; 1-D tensors excluded from 2-D rank rules). These categories summarize measured matrix geometry under configured engineering cutoffs and **do not establish training provenance or causal mechanisms**.

### Experimental / Unvalidated Research Modules (`src/wdiff/engine/`)

Several exploratory modules exist in `src/wdiff/engine/` with unit tests, but are **not** integrated into CLI workflows and are **not** validated as empirical findings in the benchmark suite:
- `optimal_transport.py`: Hungarian/Sinkhorn neuron alignment, Wasserstein barycenter merging, and Gromov-Wasserstein heterogeneous alignment.
- `information.py`: Histogram KL divergence and causal mediation stubs.
- `geometry.py`, `topology.py`, `changepoint.py`, `compressed_sensing.py`: Riemannian FIP paths, persistent homology (`ripser`/`persim`), PELT/CUSUM checkpoint change points, and compressed-sensing sketches.
- Additional `rmt.py` helpers (`analyze_small_singulars`, `dyson_brownian_motion_checkpoints`, `sequential_signal_rank`): Standalone analytical helpers not wired into the default 6-category taxonomy.

---

## 3. Capability Boundaries — What `wdiff` Does vs. Does Not Solve

| Capability / Research Question | Related Literature | `wdiff` Status & Exact Scope |
|---|---|---|
| **CPU-only memory-bounded checkpoint diffing** | MergeKit, `deltaw`, WeightWatcher | **YES** — `mmap`-backed synchronous pair streaming across SafeTensors and GGUF with full parameter coverage (attention, MLP, embeddings, norms) |
| **Cross-format SafeTensors ↔ GGUF alignment** | Weight Patching, Cross-Arch Crosscoders | **PARTIAL (same topology)** — Exact RoPE deinterleaving + naming canonicalization align HF and GGUF of the same topology; does not compare arbitrary differing architectures (aside from unvalidated Gromov-Wasserstein helpers) |
| **Heteroscedastic & heavy-tailed rank testing** | Winkler et al. (2014), Bandeira & van Handel (2016) | **YES (under zero-mean symmetric independence)** — Default `sign_flip` single-step max-SV test preserves row/col/block scale heterogeneity; assumes independent zero-mean symmetric noise |
| **Subspace rotation vs. magnitude drift** | Watch the Weights (ICLR 2026) | **YES (top-$k$ left subspaces)** — $\mathrm{Gr}(k,m)$ principal angles and Uhlmann fidelity separate gain scaling from subspace rotation |
| **Inference-free lexical inspection** | DIT (ICLR 2026) | **PARTIAL** — Static $W_U u_1$ highlights token associations without GPU inference, but lacks activation context, depends on tokenizer availability, and carries $\pm u_1$ sign ambiguity |
| **Natural-language diff explanations & trigger inversion** | DIT (ICLR 2026) | **NO** — Static weight inspection does not synthesize natural-language behavioral descriptions or invert prompt triggers |
| **Causal circuit & downstream behavioral guarantees** | ROME/MEMIT, Arditi et al. (2024) | **NO** — Static weight descriptors cannot establish causal necessity/sufficiency or replace downstream behavioral evaluation |
| **4-bit quantization readiness scoring** | Dettmers et al. (2022) | **LIMITED** — `wdiff inspect` fixed count threshold (`>3` layers with outlier score `>15.0`) saturates universally (`POOR`, 65.1%–83.2% flagged layers) on Q4\_K\_M checkpoints; needs FP16 control calibration |

---

## 4. Accurate Positioning Summary

Rather than claiming generic priority over all weight-space analysis or claiming provenance proof, **`wdiff` is accurately positioned as an integrated, memory-conscious CPU-oriented structural checkpoint-auditing workflow** combining:

| Capability | Watch the Weights | DIT | Sparse CrossCoders | MergeKit | `deltaw` | **`wdiff`** |
|---|---|---|---|---|---|---|
| Synchronous CPU `mmap` streaming | ❌ | ❌ | ❌ | Lazy only | ✅ | ✅ |
| Randomization RMT rank test | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ (`sign_flip`, $K=50$) |
| Cross-format RoPE parity (HF ↔ GGUF) | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ (shared topology) |
| Structural heuristic taxonomy | ❌ | ❌ | ❌ | ❌ | Heuristic | ✅ (6 structural labels) |
| Static lexical unembedding (`W_U u_1`) | Behavioral | Trained NL adapter | Activation SAE | ❌ | ❌ | ✅ (zero inference) |
| Cross-domain matrix descriptors | ❌ | ❌ | ❌ | KL only | ❌ | ✅ (`--cross-domain`) |
