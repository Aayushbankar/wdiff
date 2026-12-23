# Phase B — `05_ROPE_AUDIT.md`

- **Code Traced (`src/wdiff/engine/rope.py`, `diff.py:553-586`)**:
  - `is_rope_tensor` matches `attn_q`/`q_proj` and `attn_k`/`k_proj`.
  - `_get_head_count_for_tensor` selects `gguf_reader.head_count` for Q and `gguf_reader.head_count_kv` for K (handling GQA).
  - `deinterleave_rope` reshapes `(n_heads, d_head, d_in)` $\to$ `(n_heads, d_head//2, 2, d_in)`, swaps axes `(1, 2)`, and reshapes back to `(n_heads * d_head, d_in)` in `float32`.
  - **Conditional Application**: `diff.py:563-568` applies `deinterleave_rope` only if `np.vdot(candidate, other) > np.vdot(original, other)` (maximizing inner product).
- **Reproduced Experiments**:
  - `pytest tests/engine/test_rope_parity.py -v`: `16 passed in 35.64s`.
  - Multi-head round-trip (`(8,32)`, `(12,64)`, `(32,128)`): exact within `rtol=1e-6, atol=1e-6` (`test_rope_multi_head_roundtrip`).
  - Controlled `model_a.safetensors` vs GGML-interleaved copy: parity off $\Delta F = 1.3652$ (`attn_q`) / `1.3667` (`attn_k`); parity on $\Delta F = 0.0$ ($\max|\Delta|=0.0, \cos=1.0$).
- **Scope Limitation**: Tested on standard split-half vs interleaved RoPE layouts; architectures with non-standard RoPE dimensions or partial rotary factors require explicit verification.
