# `wdiff` (`weight-diff`) 🔬
### *git diff, but for neural network weights.*

[![PyPI Version](https://img.shields.io/pypi/v/weight-diff.svg?color=blue)](https://pypi.org/project/weight-diff/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 290 Passed](https://img.shields.io/badge/tests-290%20passed-success.svg)](FINAL_REVISION/TESTS/test_report.txt)
[![Streaming Mode](https://img.shields.io/badge/streaming-pairwise%20mmap-brightgreen.svg)](#-memory-model--resource-bounds)
[![Zero GPU](https://img.shields.io/badge/compute-CPU%20only-orange.svg)](#)

```bash
pip install weight-diff
wdiff modelA.safetensors modelB.gguf --deep --lens --report diff_report.html
```

> **Version & Revision Metadata:** Package `weight-diff` version **`0.4.0`** (`pyproject.toml`, `src/wdiff/__init__.py`) on audit revision branch **`v.04.02`** (branched from `main` / tag `v0.4.0` at commit `35e875e5`). Note: local `uv.lock` / installed `.venv` dist-info metadata retains `0.3.0`, whereas importing `wdiff.__version__` reports `"0.4.0"`.

**`wdiff`** is a CPU-only, memory-bounded CLI and visual inspection framework for Large Language Model checkpoints (`.safetensors`, sharded indices, and `.gguf` quantizations).

Standard task benchmarks score model outputs without explaining *what structurally changed inside the weight matrices*. `wdiff` streams matched checkpoint tensor pairs synchronously on CPU via `mmap`, combining:

- **Exact Weight Drift**: Relative Frobenius norm ($\Delta F$), cosine similarity, $L_\infty$ max delta, and $L_1$ mean delta.
- **Randomization-Calibrated RMT (`--deep`)**: Separates leading spectral spikes from noise via a single-step max-singular-value randomization test (`rmt_signal_rank_permutation`, $K=50$, default `null_method="sign_flip"` preserving row/column/block variance heterogeneity under zero-mean symmetric independence, accelerated by 24-step Golub–Kahan–Lanczos bidiagonalization; closed-form Marčenko–Pastur / Tracy–Widom heuristic retained as `rmt_signal_rank` fallback). Computes full-Frobenius top-1 energy $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$, stable rank $r_s = \|\Delta W\|_F^2 / \sigma_1^2$, and full-spectrum variance-weighted Shannon effective rank $r_{\mathrm{eff}} = \exp(-\sum p_i \log p_i)$.
- **Grassmannian Subspace Geometry**: Measures principal angles ($\theta_1 \dots \theta_k$), chordal distance, geodesic distance, and low-rank Uhlmann state fidelity between top-$k$ left singular subspaces $\mathrm{Gr}(k, m)$.
- **Static Semantic Unembedding Lens (`--lens`)**: Projects the leading delta singular vector ($u_1$) through chunked $W_U$ ($4096$ rows/chunk) to surface lexical token associations with zero forward passes (requires aligned vocabulary and carries $\pm u_1$ sign ambiguity).
- **Cross-Domain Matrix Descriptors (`--cross-domain`)**: Row/column $L_1$ discrepancy (`row_col_l1_discrepancy`), MELO-inspired magnitude-normalized delta (median and mean), per-neuron displacement (`per_neuron_displacement`), flattened Frobenius cosine alignment (`frobenius_alignment`), centered DDM correlation (`delta_matrix_correlation`), and MAD dispersion heuristic (`uncertainty_threshold`).
- **Cross-Format RoPE Parity**: Automatically deinterleaves GGML rotary coordinate pairs to match Hugging Face split-half RoPE layouts within matching topologies (`--no-rope-parity` to disable).
- **Standalone Interactive HTML Dashboards (`--report`)**: Generates self-contained single-file HTML reports with embedded SVG charts, live search, and zero external network dependencies.

---

## 🖥️ Visual Tour

> *Note:* The UI screenshots in `docs/images/` were captured during the `v0.3.0` release; `v0.4.0` / branch `v.04.02` updates report terminology to the six structural heuristic labels listed below.

### 1. Terminal Interface (Rich TUI)
Terminal output on `LFM3-1.7B` vs `LFM3-1.7B-Uncensored-AD`, featuring a transformer topology flow, relative delta heatbars, structural taxonomy badges, and static unembedding lexical projections:

![Terminal Diff Output](docs/images/terminal_diff.svg)

### 2. Standalone Interactive HTML Report (`--report`)
Self-contained single-file HTML reports featuring a transformer topology map, spectral landscape charts, live search & filtering, and a slide-over **Layer Inspector Drawer** with singular-value spectra, Grassmannian subspace angles, and lexical token cards:

![HTML Forensics Dashboard](docs/images/report_screenshot.png)

![Slide-over Layer Inspector Drawer](docs/images/report_drawer.png)

### 3. Single-Model Health & Outlier Inspection (`wdiff inspect`)
Single-checkpoint scan checking dead neurons ($L_2 < 10^{-7}$), Dettmers feature outlier scores, and structural diagnostics:

![Inspection Report](docs/images/inspect_screenshot.png)

---

## 🚀 Installation & Quickstart

The package is published on PyPI as **`weight-diff`** (the CLI command is **`wdiff`**):

### Using `pip` or `uv`
```bash
# Install into active Python environment
pip install weight-diff

# Or run transiently via uvx
uvx --from weight-diff wdiff modelA.safetensors modelB.safetensors

# Or install as an isolated CLI tool
uv tool install weight-diff
```

### Install from Source (`v.04.02`)
```bash
git clone https://github.com/Aayushbankar/wdiff.git
cd wdiff
uv sync --extra dev
.venv/bin/wdiff --help
```

---

## 💡 Practical Workflows & Examples

### 1. Differential Inspection (Base vs. Fine-Tuned Variant)
Inspect weight changes and structural taxonomy between two checkpoints:
```bash
wdiff model_a.safetensors model_b.safetensors --deep --lens --tokenizer tokenizer.json
```
*Flags layers exhibiting rank-1-dominant, low-rank-dominant, sparse, distributed, or null-compatible deltas, and projects down-projection $u_1$ vectors through $W_U$ when a vocabulary is available.*

### 2. Cross-Format Diffing (Hugging Face SafeTensors vs. Quantized GGUF)
Compare an unquantized checkpoint against a quantized `Q4_K_M` or `Q8_0` GGUF file:
```bash
wdiff model_fp16.safetensors model_q4_k_m.gguf --deep
```
*`wdiff` aligns layer names across naming conventions, reverses GGUF tensor ordering, dequantizes per tensor, and applies RoPE coordinate parity.*

### 3. Virtual LoRA Adapter Inspection (`--lora`)
Compare a base model against a LoRA adapter ($W_0 + \frac{\alpha}{r} B A$) without merging weights to disk:
```bash
wdiff base_model.safetensors --lora adapter.safetensors --deep --lens
```
*Reads `adapter_config.json` when present for rank $r$ and scaling $\alpha$, applying exact PEFT scaling.*

### 4. Single-Model Health Scan (`wdiff inspect`)
Inspect a single checkpoint for dead rows/columns ($L_2 < 10^{-7}$) and feature outlier scores:
```bash
wdiff inspect model.safetensors --deep
```
*Note: fixed count-based readiness heuristics (`> 3` layers with Dettmers outlier score `> 15.0`) trigger `POOR` universally on tested 4-bit `Q4_K_M` checkpoints (`65.1%–83.2%` flagged layers) due to quantization discretization; interpret readiness labels alongside raw outlier percentages.*

### 5. Cross-Domain Matrix Descriptors (`--cross-domain`)
Extract MELO-inspired magnitude-normalized deltas (both median and mean), per-neuron $L_2$ displacement, and MAD dispersion masks:
```bash
wdiff base_model.gguf fine_tuned.gguf --deep --cross-domain --json | jq '.tensors[].cross_domain'
```

### 6. Generate Shareable HTML Reports
```bash
wdiff modelA.safetensors modelB.safetensors --deep --lens --report report.html
```

### 7. Pipeline Automation via JSON Output
```bash
wdiff modelA.safetensors modelB.safetensors --deep --json | jq '.summary'
```

---

## 🔬 Core Methodology

### 1. Spectral Analysis & Randomization RMT
`wdiff` extracts full singular spectra and separates leading spikes from background noise via `rmt_signal_rank_permutation` — a **single-step max-singular-value randomization test** ($K=50$, $\alpha=0.05$, minimum empirical resolution $p_{\min} = 1/(1+K) \approx 0.0196$), accelerated via 24-step Golub–Kahan–Lanczos bidiagonalization across 4 reusable thread-local buffers.
- **Default `null_method="sign_flip"`**: Applies independent Rademacher ($\pm 1$) sign flips via IEEE-754 sign-bit XOR, preserving row-wise, column-wise, and quantization-block variance heterogeneity under independent zero-mean symmetric noise.
- **Optional `null_method="entry_permutation"`**: Assumes global exchangeability across all entries; fails under row/column heteroscedasticity (`40/40` false detections across 5 heteroscedastic regimes vs `0–1/40` for `sign_flip`).
- **Closed-Form Fallback (`rmt_signal_rank`)**: Retains the Marčenko–Pastur bulk edge with heuristic Tracy–Widom factor $s_+ = \hat{\sigma} (\sqrt{m} + \sqrt{n}) (1 + c \cdot \min(m,n)^{-2/3})$ as a fast heuristic helper (fails `40/40` on i.i.d. Laplace and heteroscedastic noise).

Full-spectrum spectral descriptors:
- **Full-Frobenius Top-1 Energy**: $E_1 = \sigma_1^2 / \|\Delta W\|_F^2$ (distinct from truncated top-$k$ `retained_k_energy_ratio` when $k=16$).
- **Stable Rank**: $r_s = \|\Delta W\|_F^2 / \sigma_1^2$.
- **Effective Rank**: Full-spectrum variance-weighted Shannon spectral entropy $r_{\mathrm{eff}} = \exp(-\sum_{i=1}^{\min(m,n)} p_i \log p_i)$ where $p_i = \sigma_i^2 / \sum_j \sigma_j^2$.

### 2. Grassmannian Subspace Geometry
Beyond scalar delta norms, `wdiff` compares the top-$k$ ($k=16$) left singular subspaces $U_A, U_B \in \mathrm{Gr}(k, m)$ of $W_A$ and $W_B$:
- **Principal Angles** ($\theta_1 \le \dots \le \theta_k$): Via SVD of $U_A^T U_B$.
- **Chordal Distance**: $d_{\text{chord}} = \sqrt{k - \|U_A^T U_B\|_F^2}$.
- **Geodesic Distance**: $d_{\text{geo}} = \sqrt{\sum_{i=1}^k \theta_i^2}$.
- **Uhlmann State Fidelity**: Transition fidelity $\mathcal{F}(\rho_A, \rho_B) \in [0, 1]$ between normalized top-$k$ spectral states.
- **Drift Heuristic**: Layers with $\theta_{\max} > 25^\circ$ trigger a representation-drift warning.

### 3. Static Unembedding Projection (`--lens`)
For down-projection layers, `wdiff` projects $u_1$ of $\Delta W$ through the unembedding matrix $W_U$ in 4096-row vocabulary chunks ($\ell = W_U u_1$) using min-heaps to stay under $70$~MB RAM. Because singular vectors carry arbitrary $\pm$ sign and no activation context is executed, `--lens` surfaces lexical associations rather than causal token behaviors.

### 4. RoPE Coordinate Parity
Hugging Face SafeTensors split rotary query/key coordinates into two halves $[x_0, \dots, x_{d/2-1}]$ and $[x_{d/2}, \dots, x_{d-1}]$, whereas GGML/GGUF checkpoints interleave pairs $[(x_0, x_1), (x_2, x_3), \dots]$. `wdiff` automatically detects RoPE projection layers and applies inverse deinterleaving across matching topologies (`attn_q`, `attn_k`). On controlled float32 parity tests (`corrected_suite_results.json`), parity correction restores raw layout divergence $\Delta F = 1.366248$ ($\cos = 0.066683$) to $\Delta F = 0.0$ ($\cos = 1.0$).

### 5. Structural Heuristic Taxonomy
Every 2-D tensor delta is assigned one of **six structural heuristic labels** in strict evaluation precedence inside `classify_weight_delta` (1-D bias/norm tensors are excluded from 2-D rank rules; Python enum names are preserved for backward API compatibility):

| Order | Display Label (Enum ID) | Quantitative Rule (2-D Tensors) | Structural Scope Note |
|---|---|---|---|
| 1 | `No Significant Change Detected` (`UNMODIFIED`) | $\Delta F < 10^{-6}$ or $\max\|\Delta W_{ij}\| < 10^{-7}$ | Numerical near-zero tolerance band. |
| 2 | `Sparse Delta Pattern` (`SPARSE_UPDATE`) | Sparsity ($\|\Delta W_{ij}\| < 10^{-7}$) $\ge 35\%$ | Engineering cutoff; short-circuits prior to SVD. |
| 3 | `Rank-1-Dominant Update` (`RANK1_ABLATION`) | `signal_rank == 1` (selected RMT null) | Single dominant spectral mode; does not prove training provenance. |
| 4 | `No Detected Signal (Selected Null)` (`STOCHASTIC_NOISE`) | `signal_rank == 0` (within null edge) | Spectrum indistinguishable from selected randomization null; does not identify noise origin. |
| 5 | `Low-Rank-Dominant Update` (`LOW_RANK_ADAPTER`) | $2 \le \text{signal\_rank} \le 64$ and $r_s \le 40.0$ | Heuristic low-rank region; does not prove LoRA/DPO provenance. |
| 6 | `Distributed Spectral Update` (`FULL_RANK_CPT`) | Default ($\text{signal\_rank} > 64$ or $r_s > 40.0$) | Broad multi-rank spectral spread; does not prove SFT/CPT provenance. |

---

## 📊 Verified Verification & Benchmark Results

### 1. Controlled Suite (`FINAL_REVISION/EXPERIMENTS/corrected_results/corrected_suite_results.json`)
- **Heteroscedastic & Heavy-Tailed Noise Suppression ($64\times 128$, 40 trials/regime, $K=50$, $\alpha=0.05$):** `entry_permutation` triggers `40/40` false detections across all five row/column heteroscedastic regimes (`gauss_row_hetero`, `gauss_col_hetero`, `gauss_both_hetero`, `laplace_row_hetero`, `laplace_col_hetero`); `sign_flip` reduces false detections to `0/40–1/40` across heteroscedastic regimes and `1/40` on `laplace_iid` (`2/40` on `gauss_iid`), while achieving `20/20` exact Rank-4+Laplace recovery (`95% CI [0.8316, 1.0]`).
- **`SmolLM2-360M` Controlled Injection & Triage (`default_rng(2026)`):** `29/30` (`96.67%`, CI `[0.8278, 0.9992]`) on the 5-class synthetic suite and `35/36` (`97.22%`, CI `[0.8547, 0.9993]`) on the complete 6-class suite (1 Gaussian noise trial classified as Rank-1-Dominant); `recall@{3, 6, 12} = 1.0` across 30 `ffn_down` layers.
- **CPU Runtime Breakdown (`Qwen2.5` `blk.0.ffn_down`, `1536x8960`):** `5.925s` single full SVD (`302.2s` extrapolated for 51 full SVDs), `0.087s` randomized SVD ($k=16$), `19.13s` end-to-end Lanczos `sign_flip` ($K=50$), `31.58s` Lanczos `entry_permutation` ($K=50$).
- **Reproduced `Llama-3.2-3B` Filtered 6-Layer Deep Diffs (`Q4_K_M`, no FP16 control):** `Dolphin3.0` (`268.37s`, `2590.43 MB` peak RAM, filtered mean $\Delta F = 0.158181$) vs `Hermes-3` (`253.97s`, `2935.54 MB` peak RAM, filtered mean $\Delta F = 0.155718$), isolating `blk.14.attn_q` rotation (`74.80°` vs `26.96°`).

### 2. Reproduced Single-Model `wdiff inspect` Sweep (`FINAL_AUDIT/repro_logs/inspect_*.json`)
Reproduced across 11 local `Q4_K_M` GGUF checkpoints on CPU (`Llama-3.2-1B` archived at `147` tensors, `1.24B` params, `122` outliers / `83.0%`, `57.0s`):

| Checkpoint (`Q4_K_M`) | Params | Tensors | Time | Dead Neurons | Outlier Layers (%) | Readiness Heuristic |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **SmolLM2-360M-Instruct** | 361,821,120 | 290 | 13.49s | 0 | 219 (75.5%) | `POOR` (saturation)* |
| **Qwen2.5-1.5B-Instruct** | 1,543,714,304 | 338 | 101.50s | 0 | 258 (76.3%) | `POOR` (saturation)* |
| **DeepSeek-R1-Distill-Qwen-1.5B** | 1,777,088,000 | 339 | 104.31s | 0 | 257 (75.8%) | `POOR` (saturation)* |
| **Qwen3.5-2B** | 1,942,653,248 | 335 | 39.85s | 28 | 218 (65.1%) | `POOR` (saturation)* |
| **Llama-3.2-3B-Instruct** | 3,212,749,888 | 255 | 242.92s | 0 | 197 (77.3%) | `POOR` (saturation)* |
| **Dolphin3.0-Llama3.2-3B** | 3,212,756,032 | 255 | 65.04s | 0 | 197 (77.3%) | `POOR` (saturation)* |
| **Hermes-3-Llama-3.2-3B** | 3,212,749,888 | 255 | 74.80s | 0 | 198 (77.6%) | `POOR` (saturation)* |
| **Phi-4-mini-instruct** | 3,836,021,856 | 196 | 77.13s | 0 | 163 (83.2%) | `POOR` (saturation)* |
| **Gemma-3-4B-it** | 3,880,099,328 | 444 | 102.27s | 0 | 323 (72.7%) | `POOR` (saturation)* |
| **Qwen3.5-4B** | 4,326,350,848 | 441 | 92.63s | 0 | 303 (68.7%) | `POOR` (saturation)* |
| **Qwen3.5-9B** | 9,197,093,888 | 442 | 206.90s | 1 | 313 (70.8%) | `POOR` (saturation)* |

*\*Fixed count threshold (`> 3` layers with Dettmers score `> 15.0`) triggers `POOR` across all 12/12 `Q4_K_M` checkpoints due to 4-bit block discretization. See [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) for the archived Nov 2026 (`v0.3.0`) run.*

### 3. Real-Model Cross-Checkpoint & Lineage Diffs (`FINAL_REVISION/EXPERIMENTS/corrected_results/real_cross_domain_corrected.json`)
Evaluated across local `Q4_K_M` checkpoints on CPU (`sign_flip`, $K=50$, $\alpha=0.05$; no `FP16`/`BF16` reference controls):

| Comparison Pair | Lineage & Scope | Matched | Mean $\Delta F$ | Min Cosine | Deep Sample (`n=10`) Structural Taxonomy (`sign_flip`) |
|---|---|---:|---:|---:|---|
| **`LFM3-1.7B` $\to$ `LFM3-1.7B-Uncensored-AD`** | Same-lineage (`Q4_K_M`) | 287 / 287 | `0.042027` | `0.993328` | `8` `Rank-1-Dominant Update` (`ffn_down`, `blk.{11..15,23}` full $E_1=22.4\%\text{--}50.4\%$, $r_s=1.99\text{--}4.47$), `2` `No Detected Signal` (`attn_q`) |
| **`Qwen2.5-1.5B-Instruct` $\to$ `Qwen2.5-1.5B-Uncensored-Abliterated`** | Same-lineage (`Q4_K_M`) | 338 / 338 | `0.047353` | `0.994291` | `5` `Rank-1-Dominant Update` (`ffn_down`, full $E_1=10.2\%\text{--}55.5\%$), `5` `No Detected Signal` (`attn/gate`) |
| **`Qwen2.5-1.5B-Instruct` vs. `DeepSeek-R1-Distill-Qwen-1.5B`** | **Unmatched-lineage cross-checkpoint** (`R1` from `Qwen2.5-Math-1.5B`, `339` tensors incl. `output.weight`) | 338 | `1.104453` | `0.055566` | `8` `Distributed Spectral Update`, `1` `Low-Rank-Dominant Update`, `1` `Rank-1-Dominant Update` |

- **196-Layer Cross-Checkpoint Frobenius Alignment (`qwen_triplet_alignment`):** Across `196` shared `blk.*` 2-D tensors comparing `Qwen2.5-1.5B-Instruct -> Abliterated` against `Qwen2.5-1.5B-Instruct -> R1-Distill`, all `196/196` layers fall in `low_alignment` ($\text{mean cos} = 0.018015$, $\max|\cos| = 0.066384$, `row_col_l1_discrepancy` $76.0\text{--}668.3$). This measures flattened entry inner products rather than subspace angles or causal independence.
- **Excluded Behavioral Probe:** An exploratory `8+4` prompt `llama-server` script (`FINAL_AUDIT/repro_logs/behavioral_eval_results.json`) hit its `256`-token ceiling mid-reasoning on `3/4` neutral controls in `DeepSeek-R1-Distill-Qwen-1.5B` (leaving perplexity `null` and $n=2$ correlations at $r=0.0$) and is excluded as inconclusive. See [`FINAL_REVISION/AUDIT/EXPERIMENT_VERIFICATION.md`](FINAL_REVISION/AUDIT/EXPERIMENT_VERIFICATION.md) for full per-layer tables and caveats.

---

## 🧠 Memory Model & Resource Bounds

`wdiff` processes checkpoints synchronously one matched tensor pair at a time via `_run_paired_buffer` (wrapping the `PipelinedRingBuffer` depth-2 interface), so active tensor memory scales with the largest single matched layer rather than full model file size.

- **Measured Single-Tensor Profile (`SmolLM2-360M` `blk.15.ffn_down.weight`, `960x2560`, `9.38 MB` float32):** `tracemalloc` peak heap `168.47 MB`, process `RssAnon` `474.22 MB`, duration `13.69s`.
- **Process RSS vs. Heap:** On full/filtered GGUF deep diffs, process-lifetime `ru_maxrss` also reflects OS `mmap` page caching (`2.59–2.94 GB` on 6-tensor `Llama-3.2-3B` filtered diffs), and full 339-tensor `1.5B` CPU deep+lens execution exceeds `900s` (use `-f/--filter` to target subsets on consumer CPUs).

---

## 📖 CLI Flag Reference

| Option | Flag | Description | Default |
|---|---|---|---|
| Filter | `-f`, `--filter REGEX` | Regex pattern matching tensor names (e.g. `blk\.0\.attn`) | `None` |
| Deep Spectral | `--deep` | Enables full-spectrum metrics, `sign_flip` RMT rank, Grassmannian geometry, and structural taxonomy | `False` |
| Concept Lens | `--lens` | Projects leading down-projection singular vector $u_1$ through $W_U$ | `False` |
| LoRA Adapter | `--lora PATH` | Path to LoRA adapter (`.safetensors`) to fold onto `model_a` | `None` |
| LoRA Scale | `--lora-scale FLOAT` | Global scaling factor multiplier for LoRA adapter | `1.0` |
| ReDoS Protection | Built-in | Rejects nested-quantifier regex patterns | Automatic |
| HTML Report | `--report PATH` | Path to export self-contained interactive HTML dashboard | `None` |
| JSON Output | `--json` | Stream machine-readable JSON metrics to stdout | `False` |
| Tokenizer Path | `--tokenizer PATH` | Path to `tokenizer.json`, `vocab.json`, or directory for vocabulary lookup | Auto-discovered |
| Lens Top-K | `--lens-top-k INT` | Number of positive/negative lexical tokens per layer | `5` |
| Cross-Domain | `--cross-domain` | Enable `row_col_l1_discrepancy`, MELO normalization, per-neuron displacement, MAD heuristic, and Frobenius alignment | `False` |
| RoPE Parity | `--no-rope-parity` | Disable automatic RoPE deinterleaving for cross-format diffs | `False` |
| Version | `-v`, `--version` | Display version (`wdiff 0.4.0`) and exit | — |

---

## 🐍 Python API

```python
from wdiff.engine.diff import diff_models
from wdiff.display.report import generate_html_report

result = diff_models(
    "model_a.safetensors",
    "model_b.safetensors",
    deep=True,
    lens=True,
)

print(f"Matched {result.summary.matched_count} layers")
print(f"Mean Frobenius Delta: {result.summary.mean_frobenius:.6f}")
print(f"Max Drift Layer: {result.summary.max_frobenius_tensor}")

generate_html_report(result, "audit_report.html")
```

---

## 📚 Technical Documentation & Audit Records

- [**Final Seminar Research Paper (PDF)**](FINAL_REVISION/PAPER/WeightDiff_Final_Paper.pdf) *(and [`docs/seminar_2026_12_27/paper/paper.tex`](docs/seminar_2026_12_27/paper/paper.tex))*: Full A4 paper covering single-step `sign_flip` randomization RMT, full-Frobenius $E_1$, Grassmannian geometry, cross-format RoPE parity, and Q4\_K\_M case studies.
- [**Reproduction Guide**](REPRODUCE.md): Exact commands, model SHA-256 hashes, and environment specifications (`v.04.02` revision branch, package `0.4.0`).
- [**Implementation Audit**](FINAL_REVISION/AUDIT/IMPLEMENTATION_AUDIT.md) & [**Changelog**](FINAL_REVISION/AUDIT/CHANGELOG.md): Complete record of code, math, statistical, experimental, and documentation corrections from `35e875e5` to `v.04.02`.
- [**Test Report**](FINAL_REVISION/TESTS/test_report.txt): Full `ruff` and `pytest` output (`290 passed`).
- [**Technical Architecture & Streaming Buffers**](docs/ARCHITECTURE.md): Memory maps, chunked accumulation, and reader protocol design.
- [**Tensor Naming & Canonicalization**](docs/learning/01_TENSOR_NAMING_CANONICALIZATION.md): Canonical mapping across LLaMA, Qwen2, Gemma, Gemma2, and Phi-3.
- [**Background Learning Primers (`v0.3.0`)**](docs/learning/README.md): Introductory educational notes on SVD, RMT, subspace geometry, and optimal transport *(historical `v0.3.0` conceptual notes; see the Implementation Audit for `v.04.02` metric and threshold corrections)*.
- [**Engineering Errors & Fixes Ledger**](docs/ERRORS_AND_FIXES.md) & [**Development Roadmap**](docs/ROADMAP.md).

---

## ⚖️ License

MIT License. See [LICENSE](LICENSE) for details.
