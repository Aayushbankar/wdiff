# Phase B — `06_TAXONOMY_AUDIT.md`

- **Code Traced (`src/wdiff/engine/taxonomy.py`)**:
  - 6 `TaxonomyBadge` enums evaluated in strict precedence order:
    1. `UNMODIFIED`: `max_element_delta < 1e-7` or `relative_frobenius < 1e-6`
    2. `SPARSE_UPDATE`: `sparsity >= 0.65` (`|delta_W| < 1e-7`)
    3. `RANK1_ABLATION`: `primary_direction_energy > 0.90` and `stable_rank <= 1.35` (note: `primary_direction_energy` is normalized by top-16 truncated singular values)
    4. `STOCHASTIC_NOISE`: `signal_rank == 0`
    5. `LOW_RANK_ADAPTER`: `2 <= signal_rank <= 64` and `stable_rank <= 40`
    6. `FULL_RANK_CPT`: fallback
  - **1-D Bias Exclusion**: 1-D vectors trivially have `stable_rank = 1.0` and `primary_direction_energy = 1.0` (`spectral.py:258`), so 1-D tensors must be excluded from 2-D matrix rank interpretations.
- **Ground-Truth Injection Benchmark (`SmolLM2-360M-Instruct-Q4_K_M.gguf`, 6 real layers × 5 edit types = 30 cases)**:
  - **Accuracy**: `30/30` (`100%`) across all 5 tested structural categories (`6/6` each).
  - **Mean Rank Error**: `0.0` across Rank-1, LoRA ($r=8$), and Dense Noise ($r=0$).
  - **Max $\Delta F$ Error**: `3.79e-7`.
