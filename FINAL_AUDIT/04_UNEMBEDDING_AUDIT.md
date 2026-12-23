# Phase B — `04_UNEMBEDDING_AUDIT.md`

- **Code Traced (`src/wdiff/engine/lens.py`)**:
  - `is_down_proj_layer` (`lens.py:216-220`) matches `ffn_down`, `down_proj`, or `c_proj`.
  - `decode_layer_concept` (`lens.py:223-311`) runs `fast_randomized_svd(diff_matrix, k=min(4, min(shape)))`, extracts $u_1$ (`U[:, 0]` or `Vt[0, :]` matching `W_U.shape[1]`), and calls `project_vector_to_logits_chunked(W_U, vocab_size, u1, top_k, chunk_size=4096)`.
  - Uses size-$k$ min-heaps (`pos_heap`, `neg_heap`) so projection memory stays $<70$~MB without materializing the $|V|$-length logit vector.
  - `Vocabulary.auto_discover` checks GGUF `tokenizer.ggml.tokens` first, then `tokenizer.json`/`vocab.json`, else synthetic `[token_id]`.
- **Sign Ambiguity & Archived LFM3 Poles**:
  - `diff.py:614` computes `diff_matrix = tensor_a - tensor_b` ($W_A - W_B$), and SVD singular vectors are defined only up to $\pm 1$.
  - In `benchmarks/lfm3_base_vs_uncensored_diff.json`, `blk.11` has `unfortunately, Mot, mot` on `negative_concepts` and `dining, granite, zi` on `positive_concepts`, while `blk.12` and `blk.13` have `unfortunately, impossible, neither, prohibited` on `positive_concepts`.
- **Scientific Scope**: Lexical associations along $\pm u_1 \cdot W_U$ only; zero causal or behavioral claims without forward-pass/behavioral validation.
