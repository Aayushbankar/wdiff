#!/usr/bin/env python3
"""
Render crisp XeLaTeX math blocks and TikZ taxonomy flowchart to 300-DPI PNGs
inside FINAL_REVISION/PRESENTATIONS/TECHNICAL/source/assets/ for the Technical PPTX.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

PREAMBLE = r"""
\documentclass[11pt]{article}
\usepackage[paperwidth=18in,paperheight=10in,margin=0.25in]{geometry}
\usepackage{fontspec}
\setsansfont{DejaVu Sans}
\setmainfont{DejaVu Sans}
\setmonofont{DejaVu Sans Mono}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds}
\definecolor{Navy}{HTML}{1E3A8A}
\definecolor{Ink}{HTML}{0F172A}
\definecolor{Teal}{HTML}{0F766E}
\definecolor{Brick}{HTML}{991B1B}
\definecolor{Amber}{HTML}{B45309}
\pagestyle{empty}
\begin{document}
\color{Ink}
"""

SNIPPETS: dict[str, str] = {
    "pptx_eq_rope": r"""
\[
W_{\mathrm{HF}} = \mathcal{P}_{\mathrm{RoPE}}^{-1}(W_{\mathrm{GGML}}) :
\mathbb{R}^{(n_h d_h)\times d_{\mathrm{in}}}
\xrightarrow{\;\mathrm{reshape}\;}
\mathbb{R}^{n_h \times \frac{d_h}{2} \times 2 \times d_{\mathrm{in}}}
\xrightarrow{\;\mathrm{swap}(1,2)\;}
\mathbb{R}^{(n_h d_h)\times d_{\mathrm{in}}}
\]
\vspace{-4pt}
\begin{center}\small
GGML interleaved $[-x_1, x_0, -x_3, x_2, \dots] \;\longleftrightarrow\;$ HF split-half $[-x_{d_h/2:},\, x_{:d_h/2}]$
\end{center}
""",
    "pptx_eq_spectral": r"""
\begin{align*}
E_1 &= \frac{\sigma_1^2}{\|\Delta W\|_F^2}
\quad \text{vs.} \quad
E_1^{(16)} = \frac{\sigma_1^2}{\sum_{i=1}^{16}\sigma_i^2},
\qquad
\text{retained\_k\_energy\_ratio} = \frac{\sum_{i=1}^{k}\sigma_i^2}{\|\Delta W\|_F^2} \\
r_s &= \frac{\|\Delta W\|_F^2}{\sigma_1^2} = \frac{1}{E_1},
\qquad
r_{\mathrm{eff}} = \exp\!\left(-\sum_{i=1}^{\min(m,n)} p_i \log p_i\right),
\quad p_i = \frac{\sigma_i^2}{\sum_{j=1}^{\min(m,n)} \sigma_j^2}
\end{align*}
""",
    "pptx_eq_rmt": r"""
\begin{align*}
p_i^{\mathrm{rand}} &= \frac{1 + \#\{k \in \{1,\dots,K\} : s_{1,k}^{\mathrm{null}} \ge s_i\}}{1 + K} \le \alpha,
\qquad K=50 \implies p_{\min} = \frac{1}{51} \approx 0.0196 \\
r_{\mathrm{sig}} &= \max\{\,i : p_1 \le \alpha,\ \dots,\ p_i \le \alpha\,\} \quad (\text{single-step max-SV test; NOT Westfall--Young}) \\
s_+ &= \hat{\sigma}(\sqrt{m}+\sqrt{n})\!\left(1 + \tau_\alpha \gamma^{-1/6}(1+\sqrt{\gamma})^{1/3}\min(m,n)^{-2/3}\right) \quad (\text{heuristic fallback})
\end{align*}
""",
    "pptx_eq_crossdomain": r"""
\begin{align*}
D_{L_1}(A, B) &= \max\!\left(\|A - B\|_\infty,\; \|A - B\|_1\right)
= \max\!\left(\max_i \sum_j |A_{ij}-B_{ij}|,\; \max_j \sum_i |A_{ij}-B_{ij}|\right) \\
\cos_{\mathrm{flat}}(\Delta W_A, \Delta W_B) &= \frac{\langle \Delta W_A, \Delta W_B \rangle_F}{\|\Delta W_A\|_F \|\Delta W_B\|_F}
\quad (|\cos| \le 0.3 \Rightarrow \texttt{low\_alignment},\text{ NOT }\mathrm{Gr}(k,m)\text{ orthog.}) \\
\tilde{\Delta}_{ij} &= \frac{|\Delta W_{ij}|}{|W_{ij}| + \varepsilon}\; (\text{use median}),
\qquad d_i = \|\Delta W_{i,:}\|_2,
\qquad \mathrm{Mask}_{ij} = \mathbf{1}\!\left[|\Delta W_{ij}| > k_\sigma \hat{\sigma}_{\mathrm{MAD}}\right]
\end{align*}
""",
    "pptx_eq_grassmann": r"""
\begin{align*}
d_c &= \sqrt{k - \|U_A^T U_B\|_F^2},
\qquad d_g = \sqrt{\sum_{i=1}^k \theta_i^2},
\qquad \theta_i = \arccos\!\left(\mathrm{clip}(\sigma_i(U_A^T U_B), 0, 1)\right) \\
\mathcal{F}(\rho_A, \rho_B) &= \left(\sum_{i=1}^k \sigma_i\!\left(\mathrm{diag}(\tilde{s}_A) U_A^T U_B \mathrm{diag}(\tilde{s}_B)\right)\right)^2,
\qquad \tilde{s}_X = \frac{s_X}{\|s_X\|_2},
\qquad \ell = W_U u_1 \in \mathbb{R}^{|V|}
\end{align*}
""",
    "pptx_arch": r"""
\begin{center}
\hyphenpenalty=10000
\exhyphenpenalty=10000
\begin{tikzpicture}[
  node distance=0.45cm and 0.45cm,
  pbox/.style={draw=Ink!75, rounded corners=3.5pt, align=center, font=\scriptsize, minimum height=0.95cm, inner sep=5pt, line width=0.65pt},
  arr/.style={-{Stealth[length=2.0mm]}, line width=0.75pt, draw=Ink!80}
]
  \definecolor{pPeach}{HTML}{FCE4D6}
  \definecolor{pSky}{HTML}{DBEAFE}
  \definecolor{pLav}{HTML}{EDE9FE}
  \definecolor{pMint}{HTML}{DCFCE7}
  \definecolor{pAmber}{HTML}{FEF3C7}
  \definecolor{pGrey}{HTML}{F8FAFC}

  \node[pbox, fill=pPeach, text width=2.55cm] (read) {\textbf{1. Readers}\\SafeTensors / GGUF\\(\texttt{mmap}, \texttt{get\_reader})};
  \node[pbox, fill=pPeach, text width=2.95cm, right=0.42cm of read] (align) {\textbf{2. Alignment}\\Canonical Names +\\RoPE Parity ($\mathcal{P}_{\mathrm{RoPE}}^{-1}$)};

  \node[pbox, fill=white, text width=2.85cm, right=0.68cm of align] (delta) {\textbf{3. Tensor Pair}\\$\Delta W = W_A - W_B$\\(\texttt{\_try\_partial\_match})};

  \node[pbox, fill=pSky, text width=3.55cm, right=0.50cm of delta, yshift=1.65cm] (met) {\textbf{4a. Metrics} (\texttt{metrics.py})\\$\Delta F$, Cosine, Sparsity};
  \node[pbox, fill=pLav, text width=3.55cm, below=0.12cm of met] (rmt) {\textbf{4b. Spectral} (\texttt{spectral/rmt.py})\\Full SVD + 24-Step \texttt{sign\_flip}};
  \node[pbox, fill=pMint, text width=3.55cm, below=0.12cm of rmt] (geo) {\textbf{4c. Geometry} (\texttt{spectral.py})\\HMT $k=16$, $\mathrm{Gr}(k,m)$, Uhlmann $\mathcal{F}$};
  \node[pbox, fill=pAmber, text width=3.55cm, below=0.12cm of geo] (lens) {\textbf{4d. Lens} (\texttt{lens.py})\\$W_U u_1$ (4096-row chunks)};
  \node[pbox, fill=pLav, text width=3.55cm, below=0.12cm of lens] (cdom) {\textbf{4e. Cross-Domain} (\texttt{cross\_domain.py})\\MELO, ResiRuler, MAD, $D_{L_1}$};

  \node[pbox, fill=pSky, text width=2.45cm, right=0.55cm of geo] (tax) {\textbf{5. Taxonomy}\\6 Structural Rules\\(\texttt{taxonomy.py})};
  \node[pbox, fill=pAmber, text width=1.80cm, right=0.45cm of tax] (out) {\textbf{6. Output}\\CLI / JSON\\HTML};

  \begin{scope}[on background layer]
    \node[draw=Ink!45, fill=pGrey, rounded corners=6pt, line width=0.6pt, inner sep=10pt,
          fit=(delta)(met)(rmt)(geo)(lens)(cdom)(tax)] (loopbox) {};
  \end{scope}
  \node[anchor=south west, font=\scriptsize\bfseries, text=Ink!80] at ([xshift=4pt, yshift=3pt]loopbox.north west)
        {Synchronous \texttt{\_run\_paired\_buffer} Loop (1 matched tensor pair in flight)};

  \draw[arr] (read) -- (align);
  \draw[arr] (align) -- (delta);
  \draw[arr] (delta.east) -- ++(0.28,0) |- (met.west);
  \draw[arr] (delta.east) -- ++(0.28,0) |- (rmt.west);
  \draw[arr] (delta.east) -- ++(0.28,0) |- (geo.west);
  \draw[arr] (delta.east) -- ++(0.28,0) |- (lens.west);
  \draw[arr] (delta.east) -- ++(0.28,0) |- (cdom.west);
  \draw[arr] (met.east) -- ++(0.26,0) |- (tax.west);
  \draw[arr] (rmt.east) -- ++(0.26,0) |- (tax.west);
  \draw[arr] (geo.east) -- ++(0.26,0) |- (tax.west);
  \draw[arr] (lens.east) -- ++(0.26,0) |- (tax.west);
  \draw[arr] (cdom.east) -- ++(0.26,0) |- (tax.west);
  \draw[arr] (tax) -- (out);
\end{tikzpicture}
\end{center}
""",
    "pptx_flowchart_taxonomy": r"""
\begin{center}
\hyphenpenalty=10000
\exhyphenpenalty=10000
\begin{tikzpicture}[
  node distance=0.38cm and 0.48cm,
  dec/.style={draw=Ink!75, rounded corners=3pt, fill=yellow!10, align=center, font=\scriptsize, inner sep=4.5pt, minimum height=0.88cm, line width=0.65pt},
  leaf/.style={draw=Ink!75, rounded corners=4pt, align=center, font=\scriptsize\bfseries, inner sep=4.5pt, minimum height=0.88cm, line width=0.65pt},
  arr/.style={-{Stealth[length=2.0mm]}, line width=0.75pt, draw=Ink!80}
]
  \definecolor{pGrey}{HTML}{F1F5F9}
  \definecolor{pAmber}{HTML}{FEF3C7}
  \definecolor{pMint}{HTML}{DCFCE7}
  \definecolor{pRed}{HTML}{FEE2E2}
  \definecolor{pLav}{HTML}{EDE9FE}
  \definecolor{pSky}{HTML}{DBEAFE}

  \node[dec, fill=white, text width=2.25cm] (in) {\textbf{Input $\Delta W$}\\$\Delta F$, $\max|\Delta W|$,\\sparsity ($<10^{-7}$)};
  \node[dec, right=0.42cm of in, text width=2.55cm] (r1) {\textbf{Rule 1: Unchanged?}\\$\Delta F < 10^{-6}$ or\\$\max|\Delta W| < 10^{-7}$};
  \node[dec, right=0.42cm of r1, text width=2.25cm] (r2) {\textbf{Rule 2: Sparse?}\\Zeros $\ge 35\%$};
  \node[dec, right=0.42cm of r2, text width=2.20cm] (d1) {\textbf{1-D Tensor?}\\($\mathrm{ndim} = 1$)};
  \node[dec, fill=pLav, right=0.42cm of d1, text width=3.25cm] (rmt) {\textbf{24-Step Lanczos RMT}\\Default: \texttt{sign\_flip} ($K=50$,\\$\alpha=0.05$) $\to r_{\mathrm{sig}}, r_s$};

  \node[leaf, fill=pGrey, below=0.52cm of r1, text width=2.45cm] (b1) {No Significant\\Change Detected};
  \node[leaf, fill=pAmber, below=0.52cm of r2, text width=2.20cm] (b2) {Sparse Delta\\Pattern};
  \node[leaf, fill=pRed, below=0.52cm of d1, text width=2.35cm] (b0) {No Detected Signal\\(1-D excluded)};

  \node[leaf, fill=pSky, below=2.45cm of rmt, xshift=0.35cm, text width=2.75cm] (b6) {Distributed\\Spectral Update\\($r_{\mathrm{sig}}>64$ or $r_s>40$)};
  \node[leaf, fill=pLav, left=0.22cm of b6, text width=2.75cm] (b5) {Low-Rank-\\Dominant Update\\($2\le r_{\mathrm{sig}}\le 64, r_s\le 40$)};
  \node[leaf, fill=pRed, left=0.22cm of b5, text width=2.55cm] (b4) {No Detected Signal\\(Selected Null,\\$r_{\mathrm{sig}}=0$)};
  \node[leaf, fill=pMint, left=0.22cm of b4, text width=2.55cm] (b3) {Rank-1-\\Dominant Update\\($r_{\mathrm{sig}}=1$)};

  \draw[arr] (in) -- (r1);
  \draw[arr] (r1) -- node[above, font=\tiny] {No} (r2);
  \draw[arr] (r2) -- node[above, font=\tiny] {No} (d1);
  \draw[arr] (d1) -- node[above, font=\tiny] {No} (rmt);

  \draw[arr] (r1) -- node[right, font=\tiny] {Yes} (b1);
  \draw[arr] (r2) -- node[right, font=\tiny] {Yes} (b2);
  \draw[arr] (d1) -- node[right, font=\tiny] {Yes} (b0);

  \draw[arr] (rmt.south) -- ++(0,-1.95) -| (b3.north);
  \draw[arr] (rmt.south) -- ++(0,-1.95) -| (b4.north);
  \draw[arr] (rmt.south) -- ++(0,-1.95) -| (b5.north);
  \draw[arr] (rmt.south) -- ++(0,-1.95) -| (b6.north);
\end{tikzpicture}
\end{center}
""",
}


def trim_white(img: Image.Image, pad: int = 12) -> Image.Image:
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox is None:
        return img
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(img.width, bbox[2] + pad)
    y1 = min(img.height, bbox[3] + pad)
    return img.crop((x0, y0, x1, y1))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, body in SNIPPETS.items():
            tex_path = tmp_dir / f"{name}.tex"
            tex_path.write_text(PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")
            proc = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"xelatex failed for {name}:\n{proc.stdout}\n{proc.stderr}")
            pdf_path = tmp_dir / f"{name}.pdf"
            png_prefix = tmp_dir / name
            subprocess.run(
                ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_prefix)],
                check=True,
            )
            out_png = ASSETS_DIR / f"{name}.png"
            with Image.open(tmp_dir / f"{name}.png") as im:
                trimmed = trim_white(im.convert("RGB"), pad=14)
                trimmed.save(out_png)
            print(f"Rendered {out_png.name}")


if __name__ == "__main__":
    main()
