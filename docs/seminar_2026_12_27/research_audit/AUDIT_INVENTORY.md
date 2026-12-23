# Phase 0 — Audit Inventory

**Repository:** `/mnt/work/projects/wdiff`
**Branch / HEAD:** `main` @ `b44d9bb` (`docs(seminar): add complete field map and google form data reference`)
**Working Tree:** Dirty (untracked `.env`, `.agent/worklog/wrk_20261223_145100_seminar_paper_pdf.yaml`, `graphify-out/`, `models/`, and seminar paper LaTeX/figure artifacts under `docs/seminar_2026_12_27/paper/`).
**Host Environment Discovered:**
- CPU: Intel Core i5-8350U @ 1.70GHz (8 logical CPUs / 4 cores)
- RAM: 7.4 GiB physical RAM + 8.0 GiB swap (contradicts `FINAL_REPORT.md` claim of `64 GB RAM`)
- Storage: `/mnt/work` (118G, 45G avail), `/mnt/legion` (120G, 37G avail)

## Complete Artifact Inventory

| Artifact | Location | Version / Hash | Status | Relevance |
|---|---|---|---|---|
| Package manifest | `pyproject.toml` | `weight-diff` `0.3.0` | Tracked | Dependencies, CLI entry point `wdiff.cli:main` |
| Core CLI | `src/wdiff/cli.py` | `b44d9bb` | Tracked | Entry point, flags, JSON/HTML export |
| Diff engine | `src/wdiff/engine/diff.py` | `b44d9bb` | Tracked | Orchestrates readers, ring buffer, spectral, geometry, lens, taxonomy |
| RMT engine | `src/wdiff/engine/rmt.py` | `b44d9bb` | Tracked | MP edge, TW finite-N, Chiani approx, BH-FDR, small-SV |
| Spectral & Geometry | `src/wdiff/engine/spectral.py` | `b44d9bb` | Tracked | HMT randomized SVD (`k=16`), MP edge, Grassmannian angles, Uhlmann fidelity |
| Taxonomy classifier | `src/wdiff/engine/taxonomy.py` | `b44d9bb` | Tracked | 6 `TaxonomyBadge` enums + rule hierarchy |
| Logit lens | `src/wdiff/engine/lens.py` | `b44d9bb` | Tracked | Chunked $W_U u_1$ projection, vocabulary auto-discovery |
| Ring buffer | `src/wdiff/engine/ring_buffer.py` | `b44d9bb` | Tracked | `PipelinedRingBuffer(max_depth=2)` |
| RoPE parity | `src/wdiff/engine/rope.py` | `b44d9bb` | Tracked | GGML ↔ HF Q/K coordinate deinterleaving |
| Inspect engine | `src/wdiff/engine/inspect.py` | `b44d9bb` | Tracked | Dead neurons, Dettmers outlier score, readiness heuristic |
| Metrics engine | `src/wdiff/engine/metrics.py` | `b44d9bb` | Tracked | Frobenius, cosine, L1, Linf |
| Readers | `src/wdiff/readers/*.py` | `b44d9bb` | Tracked | SafeTensors, sharded SafeTensors, GGUF, naming |
| Secondary research modules | `src/wdiff/engine/{optimal_transport,topology,information,geometry,compressed_sensing,changepoint,lora}.py` | `b44d9bb` | Tracked | Need Phase 1 check for CLI/diff wiring |
| Unit & integration tests | `tests/**/*.py` | `b44d9bb` | Tracked | `pytest tests/ -q` running |
| Primary paper (LaTeX) | `docs/seminar_2026_12_27/paper/paper.tex` & `paper.pdf` | Local | Untracked | Current 8-page NeurIPS-style draft under audit |
| Original paper (Markdown) | `docs/seminar_2026_12_27/paper/paper.md` | `6b71df9` | Tracked | Original 236-line seminar draft |
| Test report | `docs/seminar_2026_12_27/paper/FINAL_REPORT.md` | `6b71df9` | Tracked | Summary of Dec 21–23 tests (claims 64 GB RAM) |
| Nov benchmark report | `benchmarks/BENCHMARK_REPORT.md` | `b44d9bb` | Tracked | Nov 9 LFM3 & 9-model inspect benchmarks |
| Nov LFM3 diff JSON | `benchmarks/lfm3_base_vs_uncensored_diff.json` | `b44d9bb` | Tracked | Raw LFM3 Base vs Uncensored output |
| Dec raw diff JSONs | `docs/seminar_2026_12_27/raw_results/*.json` & `/mnt/legion/wdiff_test/*.json` | Local | Tracked / External | Dolphin, Hermes, Qwen ablation shallow & filtered JSONs |
| Cached GGUF models | `/mnt/legion/models/*.gguf` | External | 12 valid + 1 failed (145B) | `Ministral-3-3B` failed download (`size=145`) |
| Local `models/` dir | `models/*` | Local | Untracked | Contains 8 subdirs (AVA-v2, Llama, Qwen, Gemma) |
