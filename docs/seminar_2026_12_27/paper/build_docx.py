#!/usr/bin/env python3
"""
Convert docs/seminar_2026_12_27/paper/paper.tex into a publication-formatted
Word document (paper.docx) using pandoc + python-docx post-processing.
"""

import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

PAPER_DIR = Path(__file__).resolve().parent
TEX_PATH = PAPER_DIR / "paper.tex"
DOCX_PATH = PAPER_DIR / "paper.docx"
TMP_TEX = Path("/tmp/paper_for_docx.tex")


def preprocess_latex(src: str) -> str:
    # 1. Replace custom title block + abstract with standard pandoc-friendly metadata
    title_block_re = re.compile(
        r"% --- Title Block ---.*?\\begin\{quote\}\s*\\small\s*(.*?)\\vspace\{4pt\}\s*\\noindent\\textbf\{Keywords:\}(.*?)\\end\{quote\}",
        re.DOTALL,
    )
    m = title_block_re.search(src)
    if m:
        abstract_body = m.group(1).strip()
        keywords_body = m.group(2).strip()
        replacement = (
            r"\title{\textbf{WeightDiff (\texttt{weight-diff}): CPU-Only, Inference-Free Weight-Space Inspection for Auditing LLM Fine-Tunes}}"
            + "\n"
            + r"\author{Aayush Bankar \\ Independent Researcher \\ \texttt{aayushbankar42@gmail.com} $\cdot$ \texttt{https://github.com/Aayushbankar/wdiff}}"
            + "\n"
            + r"\date{}"
            + "\n"
            + r"\maketitle"
            + "\n\n"
            + r"\begin{abstract}"
            + "\n"
            + abstract_body
            + "\n\n"
            + r"\noindent\textbf{Keywords:} "
            + keywords_body
            + "\n"
            + r"\end{abstract}"
        )
        src = src[: m.start()] + replacement + src[m.end() :]

    # 2. Replace TikZ Figure 1 with 300 DPI PNG
    tikz_re = re.compile(
        r"\\resizebox\{\\textwidth\}\{!\}\{%?\s*\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}%?\s*\}",
        re.DOTALL,
    )
    src = tikz_re.sub(r"\\includegraphics[width=\\textwidth]{fig1_arch.png}", src)

    # 3. Switch figure .pdf extensions to 300 DPI .png
    for fig_name in [
        "fig2_rmt_bbp",
        "fig3_layerwise_sft",
        "fig4_ladder_taxonomy",
        "fig5_rope_resource",
        "fig6_scale_runtime",
    ]:
        src = src.replace(f"{fig_name}.pdf", f"{fig_name}.png")

    # 4. Resolve \ref{...} to exact paper numbers
    ref_map = {
        "fig:arch": "1",
        "fig:rmt": "2",
        "fig:rope_res": "3",
        "fig:sft": "4",
        "fig:ladder": "5",
        "fig:scale": "6",
        "tab:related": "1",
        "tab:taxonomy": "2",
        "tab:pairs": "3",
        "tab:lens": "4",
        "tab:inspect": "5",
        "tab:runtime": "6",
    }
    for k, v in ref_map.items():
        src = src.replace(f"\\ref{{{k}}}", v)

    # 5. Resolve \cite{...} to exact numbered bibliography [1]-[11]
    bib_order = [
        "staats2025",
        "hajizadeh2025",
        "johnstone2001",
        "baik2005",
        "arditi2024",
        "dettmers2022",
        "martin2021",
        "halko2011",
        "mp1967",
        "benjamini1995",
        "uhlmann1976",
    ]
    bib_idx = {k: i + 1 for i, k in enumerate(bib_order)}

    def repl_cite(match: re.Match) -> str:
        keys = [k.strip() for k in match.group(1).split(",")]
        nums = [str(bib_idx[k]) for k in keys if k in bib_idx]
        return "[" + ", ".join(nums) + "]"

    src = re.sub(r"~?\\cite\{([^}]+)\}", repl_cite, src)

    # 6. Convert \begin{thebibliography}...\end{thebibliography} into numbered References section
    bib_re = re.compile(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", re.DOTALL)
    bm = bib_re.search(src)
    if bm:
        items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\Z)", bm.group(1), re.DOTALL)
        ref_lines = ["\\section*{References}\n\\begin{enumerate}"]
        for _, entry in items:
            ref_lines.append(f"\\item {entry.strip()}")
        ref_lines.append("\\end{enumerate}")
        src = src[: bm.start()] + "\n".join(ref_lines) + src[bm.end() :]

    # 7. Fix text-mode and inline-math <, >, and $*$ so both Word and LibreOffice render them cleanly
    src = src.replace("$<$70", "\\textless{}70")
    src = src.replace("$>$900s", "\\textgreater{}900s")
    src = src.replace("$>3$", "\\textgreater{}3")
    src = src.replace("$>15.0$", "\\textgreater{}15.0")
    src = src.replace("$> 90\\%$", "\\textgreater{} 90\\%")
    src = src.replace("$*$-algebra", "*-algebra")

    # 8. Strip LaTeX-only layout commands pandoc doesn't need
    src = src.replace("\\FloatBarrier", "")
    src = re.sub(r"\\setlength\{[^}]+\}\{[^}]+\}", "", src)
    src = re.sub(r"\\vspace\*?\{[^}]+\}", "", src)
    return src


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def style_booktabs_table(table) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    # Clear existing borders and apply clean horizontal-only booktabs rules
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        '<w:insideH w:val="none"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    tblPr.append(borders)

    if len(table.columns) == 8 and table.rows[0].cells[0].text.strip() == "Tool":
        table.autofit = False
        widths = [Inches(1.05), Inches(0.82), Inches(0.95), Inches(0.78), Inches(0.88), Inches(0.62), Inches(0.85), Inches(0.65)]
        for row in table.rows:
            for idx, w in enumerate(widths):
                row.cells[idx].width = w
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            set_cell_margins(cell, top=55, bottom=55, left=65, right=65)
            tcPr = cell._tc.get_or_add_tcPr()
            if r_idx == 0:
                shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
                tcPr.append(shd)
                b = parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
                    "</w:tcBorders>"
                )
                tcPr.append(b)
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(8.5)
                    if r_idx == 0:
                        run.font.bold = True


def postprocess_docx(docx_path: Path) -> None:
    doc = Document(str(docx_path))

    # A4 page geometry matching paper.pdf
    for section in doc.sections:
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Inches(0.80)
        section.bottom_margin = Inches(0.80)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    # Normal body typography
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(4)

    for style_name, sz in [("Heading 1", 12.5), ("Heading 2", 11.0), ("Heading 3", 10.5)]:
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(sz)
            st.font.bold = True
            st.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
            st.paragraph_format.space_before = Pt(10)
            st.paragraph_format.space_after = Pt(3)

    # Scale inline images cleanly to content width (6.5 in)
    for shape in doc.inline_shapes:
        if shape.width > Inches(6.5):
            ratio = Inches(6.5) / shape.width
            shape.width = Inches(6.5)
            shape.height = int(shape.height * ratio)

    # Center image paragraphs and style captions
    for p in doc.paragraphs:
        if p.runs and any(r._element.xpath(".//a:blip") for r in p.runs):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
        elif p.text.startswith("Figure ") or p.text.startswith("Table "):
            for run in p.runs:
                run.font.size = Pt(9.0)
                run.font.name = "Times New Roman"
            p.paragraph_format.space_after = Pt(6)

    for table in doc.tables:
        style_booktabs_table(table)

    doc.save(str(docx_path))


def main() -> None:
    raw = TEX_PATH.read_text(encoding="utf-8")
    cleaned = preprocess_latex(raw)
    TMP_TEX.write_text(cleaned, encoding="utf-8")

    subprocess.run(
        [
            "pandoc",
            str(TMP_TEX),
            "--from=latex",
            "--to=docx",
            f"--resource-path={PAPER_DIR}:{PAPER_DIR / 'figures'}",
            "-o",
            str(DOCX_PATH),
        ],
        check=True,
    )
    postprocess_docx(DOCX_PATH)
    print(f"Generated {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
