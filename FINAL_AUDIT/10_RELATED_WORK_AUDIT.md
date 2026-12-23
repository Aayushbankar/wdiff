# Phase D — `10_RELATED_WORK_AUDIT.md`

| Tool | Source / Repo | Streaming | Spectral | Taxonomy | Theory | RoPE | Logit Lens | License |
|---|---|---|---|---|---|---|---|---|
| **wdiff** | `Aayushbankar/wdiff` (`v0.3.0`) | Synchronous tensor loop | HMT-SVD + heuristic RMT | 6 structural labels | RMT / $\text{Gr}(k,m)$ | Yes | Static ($W_U u_1$) | MIT |
| `modeldelta` | Open-source CLI | Yes (lazy/stream) | Top-$k$ SVD | 4 heuristic labels | None | UNKNOWN | No | MIT |
| `mergekit-diff` | `arcee-ai/mergekit` | Lazy loading | No | No | KL divergence | No | No | LGPL-3.0 / Apache-2.0 (`mergekit` repo) |
| `WeightWatch` | WeightWatcher / CMU | No | ESD / Power-law | No | Heavy-tail RMT | No | Behavioral (inference) | Apache-2.0 / AGPL (var.) |
| `Forge NC` | Commercial | UNKNOWN | SVD (claimed) | 161 scenarios | Proprietary | Yes (claimed) | No | Proprietary |

*Note*: Unverified competitor internals are explicitly marked `UNKNOWN` rather than asserting absence.
