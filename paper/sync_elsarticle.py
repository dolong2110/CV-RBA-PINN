"""Synchronize paper/main_elsarticle.tex from the canonical paper/main.tex source."""

from __future__ import annotations

import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    main_tex = (root / "paper/main.tex").read_text(encoding="utf-8")

    abs_start = main_tex.index("\\begin{abstract}\n") + len("\\begin{abstract}\n")
    abs_end = main_tex.index("\n\\end{abstract}")
    abstract_body = main_tex[abs_start:abs_end]

    sec_start = main_tex.index("\\section{Introduction}")
    bib_start = main_tex.index("\\bibliographystyle{plainnat}")
    body_tex = main_tex[sec_start:bib_start].rstrip()

    # Deduplicate fig0_graphical_abstract.pdf in main_elsarticle.tex (where it already appears in \begin{graphicalabstract}):
    body_els = body_tex.replace(
        "Figure~\\ref{fig:arch} illustrates the overall CV-RBA-PINN workflow. Working on",
        "The Graphical Abstract illustrates the overall CV-RBA-PINN workflow. Working on",
    )
    body_els = re.sub(
        r"\n\\begin\{figure\}\[htbp\]\s*\n\s*\\centering\s*\n\s*\\includegraphics\[[^\]]*\]\{fig0_graphical_abstract\.pdf\}.*?\\label\{fig:arch\}\s*\n\\end\{figure\}\n",
        "\n",
        body_els,
        flags=re.S,
    )
    assert "fig0_graphical_abstract.pdf" not in body_els, "Duplicate fig0_graphical_abstract.pdf still in body_els!"

    highlights = [
        "Expected-variance carrier cancels payoff kink and drift down to degenerate $v=0$.",
        "Corner feature cuts 10-seed Gamma to 3.51\\% vs 6.44\\% (p=0.002); full reaches 1.66\\%.",
        "Extends to non-unit ATM SLV (3.64\\% Gamma), TD Heston, and 2D/13D Bates PIDEs.",
        "All 248 S\\&P 500 trading days (5.44M+ quotes, 2000--2026) violate Feller condition.",
        "10D/13D neural autograd speeds SPX calibration 9x--130x and verifies WRDS hedging.",
    ]
    for h in highlights:
        clean_len = len(h.replace("\\&", "&").replace("\\%", "%").replace("--", "-"))
        assert clean_len <= 85, f"Highlight too long ({clean_len}): {h}"

    els_tex = (
        f"""\\documentclass[preprint,12pt]{{elsarticle}}

\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\\usepackage{{booktabs,multirow,tabularx}}
\\usepackage{{graphicx}}
\\usepackage{{xcolor}}
\\usepackage{{microtype}}
\\emergencystretch=2em
\\usepackage[section]{{placeins}}
\\usepackage[hypertexnames=false,colorlinks=true,linkcolor=blue!65!black,citecolor=blue!65!black,urlcolor=blue!65!black]{{hyperref}}
\\hypersetup{{
  pdftitle={{Control-Variate Physics-Informed Neural Networks with Multi-Round Residual-Adaptive L-BFGS for Stochastic, Stochastic-Local, and Jump-Diffusion Volatility Greeks, Hedging, and Differentiable Calibration}},
  pdfauthor={{Long Chau Do, Chau Tuan Do}}
}}

\\newtheorem{{proposition}}{{Proposition}}
\\newtheorem{{remark}}{{Remark}}
\\newcounter{{algorithm}}

\\journal{{Mathematics and Computers in Simulation}}

\\begin{{document}}
\\begin{{frontmatter}}

\\title{{Control-Variate Physics-Informed Neural Networks with Multi-Round Residual-Adaptive L-BFGS for Stochastic, Stochastic-Local, and Jump-Diffusion Volatility Greeks, Hedging, and Differentiable Calibration}}

\\author[inst1,inst2]{{Long Chau Do\\corref{{cor1}}}}
\\ead{{dolong211098@gmail.com}}
\\cortext[cor1]{{Corresponding author.}}
\\author[inst3]{{Chau Tuan Do}}
\\address[inst1]{{Google}}
\\address[inst2]{{The University of Texas at Austin}}
\\address[inst3]{{Universit\\'e Paris-Dauphine--PSL}}

\\begin{{abstract}}
{abstract_body}
\\end{{abstract}}

\\begin{{graphicalabstract}}
\\centering
\\includegraphics[width=0.95\\textwidth]{{fig0_graphical_abstract.pdf}}
\\end{{graphicalabstract}}

\\begin{{highlights}}
"""
        + "\n".join(f"\\item {h}" for h in highlights)
        + f"""
\\end{{highlights}}

\\begin{{keyword}}
Physics-informed neural networks \\sep Heston stochastic volatility \\sep Stochastic-local volatility \\sep Bates jump-diffusion PIDE \\sep Greeks \\sep Control variates \\sep Dynamic hedging \\sep Differentiable calibration
\\JEL G12 \\sep G13 \\sep C45 \\sep C58 \\sep C63
\\end{{keyword}}

\\end{{frontmatter}}

{body_els}


\\subsection*{{Declaration of Competing Interest}}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\\subsection*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\\bibliographystyle{{elsarticle-num}}
\\bibliography{{references}}

\\end{{document}}
"""
    )

    (root / "paper/main_elsarticle.tex").write_text(els_tex, encoding="utf-8")
    print("Synced paper/main_elsarticle.tex cleanly! Length:", len(els_tex.splitlines()), "lines")


if __name__ == "__main__":
    main()
