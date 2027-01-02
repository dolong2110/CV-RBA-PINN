"""Synchronize Elsevier elsarticle versions for both standalone companion papers."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PaperSpec:
    stem: str
    journal: str
    keywords_els: str
    class_code_macro: str
    class_code_val: str
    bib_stem: str
    fig_subdir: str
    highlights: tuple[str, ...]


SPECS: tuple[PaperSpec, ...] = (
    PaperSpec(
        stem="paper1_pde_greeks",
        journal="Journal of Computational Physics",
        keywords_els=(
            "Physics-informed neural networks \\sep Option Greeks "
            "\\sep Control variates \\sep Degenerate parabolic PDEs "
            "\\sep Stochastic-local volatility \\sep Jump-diffusion PIDEs"
        ),
        class_code_macro="\\MSC[2020]",
        class_code_val="65M70 \\sep 35K65 \\sep 45K05 \\sep 68T07 \\sep 91G60",
        bib_stem="refs_paper1",
        fig_subdir="figs_p1/",
        highlights=(
            "Expected-variance Black--Scholes carrier removes the payoff kink analytically.",
            "Closed-form sources cancel diffusion, drift, and jumps for Heston, SLV, and Bates.",
            "Label-free Gamma drops from 26.2\\% (carrier) to 1.70\\% (Heston) and 1.60\\% (2D SLV).",
            "Parameter-free variance share cuts full-budget corner Gamma 2.1x (14.1\\% to 6.6\\%).",
            "Classical solvers win CPU affine tests; our carrier cuts Chebyshev price 31x--43x.",
        ),
    ),
    PaperSpec(
        stem="paper2_spx_calibration_hedging",
        journal="Journal of Empirical Finance",
        keywords_els=(
            "Differentiable option calibration \\sep Dynamic Delta--Gamma--Vega hedging "
            "\\sep Sticky-strike smile anchoring \\sep Amortized physics-informed neural networks "
            "\\sep S\\&P~500 options \\sep Heston and Bates SVJ "
            "\\sep Feller violation \\sep Empirical finance"
        ),
        class_code_macro="\\JEL",
        class_code_val="G12 \\sep G13 \\sep C45 \\sep C58",
        bib_stem="refs_paper2_empirical",
        fig_subdir="figs_p2_empirical/",
        highlights=(
            "Label-free 10D/13D CV-PINNs beat 50k-label MLPs 4.5x--16.9x on prices/Greeks.",
            "All 248 S\\&P 500 days (5.43M quotes, 2000--2026) violate the Feller condition.",
            "2x2 factorial isolates spread-tempered weighting; Hybrid cuts wall hits 4x.",
            "Sticky-Strike Smile-Anchored DGV prevents skew double-counting (p<=0.019).",
            "Ranks first in Mar 2020 (\\$8.07), 9 eras (\\$4.79), 5d/10d, and -50.7\\% OTC.",
        ),
    ),
)


def visible_highlight_len(text: str) -> int:
    cleaned = (
        text.replace("\\&", "&")
        .replace("\\%", "%")
        .replace("\\$", "$")
        .replace("--", "-")
        .replace("$", "")
    )
    return len(cleaned)


def sync_one(papers_dir: Path, spec: PaperSpec) -> None:
    src_path = papers_dir / f"{spec.stem}.tex"
    dst_path = papers_dir / f"{spec.stem}_elsarticle.tex"
    src_tex = src_path.read_text(encoding="utf-8")

    title_match = re.search(r"\\title\{\\textbf\{(.*?)\}\}", src_tex, re.S)
    assert title_match is not None, f"Could not extract title from {src_path.name}"
    title_text = title_match.group(1)

    abs_start = src_tex.index("\\begin{abstract}\n") + len("\\begin{abstract}\n")
    abs_end = src_tex.index("\n\\end{abstract}")
    abstract_body = src_tex[abs_start:abs_end]

    sec_start = src_tex.index("\\section{Introduction}")
    bib_start = src_tex.index("\\bibliographystyle{plainnat}")
    body_tex = src_tex[sec_start:bib_start].rstrip()

    for h in spec.highlights:
        n_vis = visible_highlight_len(h)
        assert n_vis <= 85, f"Highlight too long ({n_vis} > 85) in {spec.stem}: {h}"

    has_decl = (
        "\\subsection*{Declaration of Competing Interest}" in body_tex
        or "\\section*{Declaration of Competing Interest}" in body_tex
    )
    extra_decl = "" if has_decl else """

\\subsection*{Declaration of Competing Interest}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\\subsection*{Funding}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."""

    els_tex = (
        f"""\\documentclass[preprint,12pt,a4paper]{{elsarticle}}

\\newif\\ifanonymous
\\anonymousfalse % Set \\anonymoustrue for double-blind journal submission

\\ifdefined\\XeTeXrevision\\else\\usepackage[utf8]{{inputenc}}\\fi
\\usepackage[T1]{{fontenc}}
\\usepackage[margin=0.72in]{{geometry}}
\\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\\usepackage{{booktabs,multirow,tabularx}}
\\usepackage{{graphicx}}
\\graphicspath{{{{{spec.fig_subdir}}}}}
\\usepackage{{xcolor}}
\\usepackage{{microtype}}
\\usepackage[section]{{placeins}}
\\usepackage[hypertexnames=false,colorlinks=true,linkcolor=blue!65!black,citecolor=blue!65!black,urlcolor=blue!65!black]{{hyperref}}

\\fussy
\\tolerance=450
\\emergencystretch=1.2em
\\hfuzz=0.1pt
\\hbadness=300
\\binoppenalty=7000
\\relpenalty=7000
\\AtBeginDocument{{%
  \\thinmuskip=3mu
  \\medmuskip=3.5mu plus 1mu minus 1mu
  \\thickmuskip=4.5mu plus 1.5mu minus 1mu
}}
\\clubpenalty=10000
\\widowpenalty=10000
\\displaywidowpenalty=10000
\\raggedbottom

\\makeatletter
\\newcounter{{algorithm}}
\\renewcommand{{\\thealgorithm}}{{\\arabic{{algorithm}}}}
\\def\\fps@algorithm{{htbp}}
\\def\\ftype@algorithm{{4}}
\\def\\ext@algorithm{{loa}}
\\def\\fnum@algorithm{{\\textbf{{Algorithm~\\thealgorithm}}}}
\\newenvironment{{algorithm}}{{\\@float{{algorithm}}}}{{\\end@float}}
\\providecommand*{{\\toclevel@algorithm}}{{0}}
\\makeatother

\\ifanonymous
  \\hypersetup{{pdftitle={{{title_text}}}, pdfauthor={{Anonymous Author(s)}}}}
\\else
  \\hypersetup{{pdftitle={{{title_text}}}, pdfauthor={{Long Chau Do, Chau Tuan Do}}}}
\\fi

\\newtheorem{{theorem}}{{Theorem}}
\\newtheorem{{proposition}}{{Proposition}}
\\newtheorem{{lemma}}{{Lemma}}
\\newtheorem{{remark}}{{Remark}}

\\journal{{{spec.journal}}}

\\begin{{document}}
\\begin{{frontmatter}}

\\title{{{title_text}}}

\\ifanonymous
\\author{{Anonymous Author(s)}}
\\else
\\author[inst1,inst2]{{Long Chau Do\\corref{{cor1}}}}
\\ead{{dolong211098@gmail.com}}
\\cortext[cor1]{{Corresponding author.}}
\\author[inst3]{{Chau Tuan Do}}
\\address[inst1]{{Google}}
\\address[inst2]{{The University of Texas at Austin}}
\\address[inst3]{{Universit\\'e Paris-Dauphine--PSL}}
\\fi

\\begin{{abstract}}
{abstract_body}
\\end{{abstract}}

\\begin{{highlights}}
"""
        + "\n".join(f"\\item {h}" for h in spec.highlights)
        + f"""
\\end{{highlights}}

\\begin{{keyword}}
{spec.keywords_els}
{spec.class_code_macro} {spec.class_code_val}
\\end{{keyword}}

\\end{{frontmatter}}

{body_tex}{extra_decl}

\\bibliographystyle{{elsarticle-num}}
\\bibliography{{{spec.bib_stem}}}

\\end{{document}}
"""
    )

    dst_path.write_text(els_tex, encoding="utf-8")
    print(f"Synced {dst_path.name} ({len(els_tex.splitlines())} lines)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronize elsarticle versions for split papers.")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Optional paper stem(s) to sync (default: all).",
    )
    args = parser.parse_args()
    papers_dir = Path(__file__).resolve().parent
    selected = set(args.only)
    for spec in SPECS:
        if selected and spec.stem not in selected:
            continue
        sync_one(papers_dir, spec)


if __name__ == "__main__":
    main()
