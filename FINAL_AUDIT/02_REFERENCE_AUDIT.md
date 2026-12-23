# Phase A — `02_REFERENCE_AUDIT.md`

| Ref | Citation | Verification & Scope |
|---|---|---|
| `[1]` | Staats, Thamm, & Rosenow, NeurIPS 2025 | Verified. Supports small-SV signal in transformers; cited only as library extension (not in default `--deep`). |
| `[2]` | Hajizadeh, Aarts, Lucini, & Park, *Phys. Rev. E*, 2025 | Verified (`O. Hajizadeh`). Supports DBM weight dynamics (library extension only). |
| `[3]` | Johnstone, *Ann. Stat.* 29(2):295–327, 2001 (DOI: `10.1214/aos/1009210544`) | Verified. Establishes TW$_1$ limit for largest eigenvalue of real Wishart matrices; does not validate `rmt.py`'s heuristic $c$. |
| `[4]` | Baik, Ben Arous, & Péché, *Ann. Probab.* 33(5):1643–1697, 2005 | Verified. Establishes asymptotic spiked-covariance BBP phase transition; not a finite-sample detection guarantee. |
| `[5]` | Raghavan et al., *Nat. Mach. Intell.*, 2024 | Verified (`G. Raghavan`). Riemannian FIPs (library extension only). |
| `[6]` | Xia, Zhu, & Zhang, ICLR 2025 | Verified (`M. Xia`). PISA compressive sensing (library extension only). |
| `[7]` | Kritchman & Nadler, *IEEE Trans. SP* 57(10), 2009 | Verified. Sequential signal-rank test (library extension only). |
| `[8]` | Arditi et al., arXiv:2406.11717, 2024 | Verified. Establishes rank-1 refusal direction in activations/weights; does NOT validate static unembedding causal claims. |
| `[9]` | Dettmers et al., NeurIPS 2022 | Verified. LLM.int8() outlier features; does NOT justify `wdiff`'s `>3` outlier-layer `POOR` threshold. |
| `[10]` | Martin & Mahoney, *JMLR* 22(165):1–73, 2021 | Verified. WeightWatch ESD/power-law diagnostics. |
| `[11]` | Halko, Martinsson, & Tropp, *SIAM Rev.* 53(2):217–288, 2011 (DOI: `10.1137/090771806`) | Verified. Randomized range finder + power iterations ($q=2$). |
| `[12]` | Marčenko & Pastur, *Math. USSR-Sbornik* 1(4):457–483, 1967 | Verified. Limiting bulk eigenvalue distribution. |
| `[13]` | Benjamini & Hochberg, *JRSS-B* 57(1):289–300, 1995 (DOI: `10.1111/j.2517-6161.1995.tb02031.x`) | Verified. FDR control requires valid null p-values (uniform/super-uniform under $H_0$, independent or PRDS). |
| `[14]` | Uhlmann, *Rep. Math. Phys.* 9(2):273–279, 1976 | Added for Eq. (4) Uhlmann fidelity definition. |
