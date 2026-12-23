# Phase B — `07_MEMORY_PERFORMANCE_AUDIT.md`

- **Synchronous Execution (`diff.py:486-653`)**: `PipelinedRingBuffer.run()` is not called by `diff.py`; `_run_paired_buffer` executes synchronously in a single loop. No concurrency speedup is claimed.
- **Mode-Specific Memory**:
  - Shallow: paired tensors $(W_A^{(\ell)}, W_B^{(\ell)})$.
  - Deep: paired tensors + `diff_matrix` + `float64` norm cast + full `np.linalg.svd` workspace.
  - Logit Lens: 4096-row chunks ($<70$~MB) + min-heaps.
- **RSS Measurement (`diff.py:248-257`)**: `_process_peak_ram_mb()` reads Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` (process-lifetime high-water mark including `mmap` checkpoint pages, Python runtime, and buffers).
- **Phase C Direct Heap Measurement**: `tracemalloc` peak Python heap and `/proc/self/status` `RssAnon` recorded in `phase_c_results.json`.
