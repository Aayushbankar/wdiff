# Phase 4 — Literature and Citation Audit

| Ref | Paper Citation | Ground Truth Verification | Status |
|---|---|---|---|
| `[1]` | M. Staats et al., NeurIPS 2025 | Max Staats, Matthias Thamm, Bernd Rosenow (NeurIPS 2025). Supports small-SV signal claim, though small-SV analysis is not wired into `diff.py`. | **VERIFIED** (wiring gap) |
| `[2]` | S. Hajizadeh et al., Phys. Rev. E 2025 | **Wrong author initial**: **Ouraman Hajizadeh**, G. Aarts, B. Lucini, C. Park (`O. Hajizadeh`). | **INCORRECT AUTHOR** |
| `[3]` | I. M. Johnstone, Ann. Stat. 29(2), 2001 | Accurate. Supports TW fluctuation of largest eigenvalue. | **VERIFIED** |
| `[4]` | J. Baik, G. Ben Arous, S. Péché, Ann. Probab. 33(5), 2005 | Accurate. Supports BBP phase transition. | **VERIFIED** |
| `[5]` | K. Raghavan et al., Nat. Mach. Intell. 2024 | **Wrong author initial**: **Guruprasad Raghavan** (`G. Raghavan`). Uncited in body of `paper.tex`. | **INCORRECT AUTHOR / UNCITED** |
| `[6]` | X. Xia et al., ICLR 2025 | **Wrong author initial**: **Minxue Xia** (`M. Xia`). Uncited in body of `paper.tex`. | **INCORRECT AUTHOR / UNCITED** |
| `[7]` | S. Kritchman, B. Nadler, IEEE Trans. SP 57(10), 2009 | Accurate, but uncited in body of `paper.tex`. | **UNCITED** |
| `[8]` | A. Arditi et al., arXiv:2406.11717, 2024 | Accurate. Supports rank-1 refusal direction mediation. | **VERIFIED** |
| `[9]` | T. Dettmers et al., NeurIPS 2022 | Accurate. Supports outlier threshold (>15.0 MAD). | **VERIFIED** |
| `[10]` | C. H. Martin, M. W. Mahoney, JMLR 22(165), 2021 | Accurate. Supports WeightWatch ESD/power-law comparison. | **VERIFIED** |

**Missing Citations Required by Paper Text:**
- **Halko, Martinsson, & Tropp (2011)**, *SIAM Review* 53(2) — cited by name in Section 3.3 without `\cite{}`.
- **Marčenko & Pastur (1967)**, *Math. USSR-Sbornik* 1(4) — foundational law used in Eq. (3).
- **Benjamini & Hochberg (1995)**, *JRSS-B* 57(1) — FDR procedure used in Section 3.3.
- **Chiani (2014)**, *J. Multivariate Analysis* 129 — claimed in Section 3.3 (and should be removed from text if not implemented in `rmt.py`).
