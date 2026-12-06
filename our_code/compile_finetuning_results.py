#!/usr/bin/env python3
"""Compile FINETUNING_RESULTS.md to PDF using markdown-it-py and Tectonic.

Run from any directory: python our_code/compile_finetuning_results.py
Dependencies: markdown-it-py (tested with 4.3.0), tectonic (tested with 0.17.0).
The Markdown is the only prose source. Unsupported Markdown raises an error.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "FINETUNING_RESULTS.md"
OUTPUT = ROOT / "report" / "finetuning_results.tex"


def escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "−": "-", "–": "--", "—": "---", "’": "'", "“": "``",
        "”": "''", "·": r"\textperiodcentered{}",
    }
    return "".join(replacements.get(c, c) for c in value)


def inline(tokens) -> str:
    output = []
    for token in tokens or []:
        if token.type == "text":
            output.append(escape(token.content))
        elif token.type == "code_inline":
            output.append(r"\texttt{" + escape(token.content) + "}")
        elif token.type in ("strong_open", "em_open"):
            output.append(r"\textbf{" if token.type == "strong_open" else r"\emph{")
        elif token.type in ("strong_close", "em_close", "link_close"):
            output.append("}")
        elif token.type == "link_open":
            target = token.attrGet("href")
            if not urlsplit(target).scheme and not target.startswith("#"):
                target = os.path.relpath(SOURCE.parent / target, OUTPUT.parent)
            if re.search(r"[{}\\\s]", target):
                raise ValueError(f"Unsupported link target: {target}")
            output.append(r"\href{" + target.replace("%", r"\%") + "}{")
        elif token.type == "softbreak":
            output.append(" ")
        elif token.type == "hardbreak":
            output.append(r"\\" + "\n")
        else:
            raise ValueError(f"Unsupported inline Markdown: {token.type}")
    return "".join(output)


def table(tokens) -> str:
    rows, cells = [], []
    for token in tokens:
        if token.type == "tr_open":
            cells = []
        elif token.type == "inline":
            cells.append(inline(token.children))
        elif token.type == "tr_close":
            rows.append(cells)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Inconsistent table width")
    # Widths accommodate the report's longer final column without small type.
    weights = {5: [1.42, .70, .70, .75, 1.43], 3: [1.35, .55, 1.10]}[width]
    columns = "".join(
        r">{\hsize=" + str(w) + r"\hsize\linewidth=\hsize"
        + (r"\raggedright" if n == 0 else r"\raggedleft")
        + r"\arraybackslash}X"
        for n, w in enumerate(weights)
    )
    out = [r"\par\smallskip\begingroup\small", r"\setlength{\tabcolsep}{5pt}",
           r"\renewcommand{\arraystretch}{1.18}",
           r"\begin{tabularx}{\linewidth}{@{}" + columns + r"@{}}\toprule"]
    for n, row in enumerate(rows):
        if n == 0:
            row = [r"\textbf{" + cell + "}" for cell in row]
        out.append(" & ".join(row) + r"\\")
        if n == 0:
            out.append(r"\midrule")
    out.extend([r"\bottomrule\end{tabularx}", r"\endgroup\par\smallskip"])
    return "\n".join(out)


def render(markdown: str) -> str:
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    out, i = [], 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            title = inline(tokens[i + 1].children)
            if tokens[i + 1].content == "Simple interpretation":
                out.append(r"\clearpage")
            if token.tag == "h1":
                out.append(r"{\LARGE\bfseries " + title + r"\par}\medskip")
            else:
                command = "section" if token.tag == "h2" else "subsection"
                out.append("\\" + command + "*{" + title + "}")
            i += 3
            continue
        if token.type == "table_open":
            end = i + 1
            while tokens[end].type != "table_close":
                end += 1
            out.append(table(tokens[i + 1:end]))
            i = end + 1
            continue
        if token.type == "inline":
            out.append(inline(token.children))
        elif token.type == "paragraph_open":
            pass
        elif token.type == "paragraph_close":
            out.append("\n" if token.hidden else "\n\\par\n")
        elif token.type in ("bullet_list_open", "ordered_list_open"):
            out.append(r"\begin{" + ("itemize" if token.type == "bullet_list_open" else "enumerate") + "}")
        elif token.type in ("bullet_list_close", "ordered_list_close"):
            out.append(r"\end{" + ("itemize" if token.type == "bullet_list_close" else "enumerate") + "}")
        elif token.type == "list_item_open":
            out.append(r"\item ")
        elif token.type != "list_item_close":
            raise ValueError(f"Unsupported block Markdown: {token.type}")
        i += 1
    return "\n".join(out)


def main() -> None:
    if not shutil.which("tectonic"):
        raise SystemExit("Install Tectonic and put it on PATH to compile the PDF.")
    preamble = r"""\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs,tabularx,enumitem,xcolor,hyperref}
\definecolor{linkblue}{HTML}{205781}
\hypersetup{colorlinks=true,urlcolor=linkblue,linkcolor=linkblue,filecolor=linkblue,
  pdftitle={Rotate the Answer: fine-tuning results}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{2em}
\setlist{leftmargin=1.5em,itemsep=2pt,topsep=3pt,parsep=0pt}
\makeatletter
\renewcommand{\section}{\@startsection{section}{1}{0pt}{-9pt}{3pt}{\large\bfseries}}
\makeatother
\raggedbottom
\begin{document}
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(preamble + render(SOURCE.read_text()) + "\n\\end{document}\n")
    subprocess.run(["tectonic", "--keep-logs", str(OUTPUT), "--outdir", str(OUTPUT.parent)], check=True)
    print(f"Compiled {SOURCE.name} -> {OUTPUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
