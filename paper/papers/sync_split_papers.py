"""Synchronize Elsevier elsarticle versions for all 3 standalone companion papers."""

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
            "Physics-informed neural networks \\sep Option Greeks (Gamma, Vanna, Volga) "
            "\\sep Control variates \\sep Heston stochastic volatility "
            "\\sep Stochastic-local volatility \\sep Bates jump-diffusion PIDE "
            "\\sep Degenerate boundary conditions \\sep Residual-adaptive L-BFGS"
        ),
        class_code_macro="\\MSC[2020]",
        class_code_val="65M70 \\sep 65N35 \\sep 91G60",
        bib_stem="refs_paper1",
        fig_subdir="figs_p1/",
        highlights=(
            "Expected-variance carrier cancels payoff kink, drift, and jumps down to v=0.",
            "Smooth BS carrier cuts NTK cond 27x--56x; corner feature eta adds 2.1x relief.",
            "Corner feature cuts 10-seed Gamma to 3.51\\% vs 6.44\\% (Holm p=0.012; -48\\% low-v).",
            "Generalizes to non-unit ATM SLV (3.64\\%) and 2D Bates PIDEs (5.19\\% Gamma).",
            "Carrier-subtracted 4D Cheb (0.44\\%) beats 7D PINN on grid; PINN wins off-grid.",
        ),
    ),
    PaperSpec(
        stem="paper2_spx_calibration",
        journal="Journal of Empirical Finance",
        keywords_els=(
            "Differentiable option calibration \\sep Amortized physics-informed neural networks "
            "\\sep S\\&P~500 option chains \\sep Heston stochastic volatility "
            "\\sep Bates jump-diffusion PIDE \\sep Feller violation "
            "\\sep Two-stage hybrid calibration \\sep Empirical finance"
        ),
        class_code_macro="\\JEL",
        class_code_val="G12 \\sep G13 \\sep C45 \\sep C58",
        bib_stem="refs_paper2",
        fig_subdir="figs_p2/",
        highlights=(
            "Label-free 10D Heston and 13D Bates surrogates beat 50k-label MLPs 4.5x--17x.",
            "All 248 S\\&P 500 days (5.43M quotes, 2000--2026) violate the Feller condition.",
            "Clean 2x2 factorial separates spread-tempered weighting from surrogate speed.",
            "Hybrid 2-stage matches fast Fourier accuracy with 4x fewer box-wall hits.",
            "Hybrid 13D Bates cuts daily March 2020 COVID-19 IV RMSE by 29.4\\% (4.01 vp).",
        ),
    ),
    PaperSpec(
        stem="paper3_dynamic_hedging",
        journal="Journal of Banking \\& Finance",
        keywords_els=(
            "Dynamic option hedging \\sep Delta--Gamma--Vega hedging "
            "\\sep Sticky-strike smile anchoring \\sep Minimum-variance Delta "
            "\\sep Physics-informed neural networks \\sep Control variates "
            "\\sep Stochastic volatility \\sep S\\&P~500 options"
        ),
        class_code_macro="\\JEL",
        class_code_val="G12 \\sep G13 \\sep C45 \\sep C58",
        bib_stem="refs_paper3",
        fig_subdir="figs_p3/",
        highlights=(
            "Operator-subtracted PINNs eliminate neural DGV blowups across 6,720 SPX quotes.",
            "Sticky-Strike Smile-Anchored CV-RBA avoids skew double-counting inside DGV hedges.",
            "Beats Practitioner BS and Fourier DGV across all 21 March 2020 crash transitions.",
            "Ranks \\#1 across 5- and 10-day self-financing SPX rebalancing with zero weight caps.",
            "Cuts unlisted OTC strike hedging Std by 50.7\\% vs. flat-IV Black--Scholes DGV.",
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

    els_tex = (
        f"""\\documentclass[preprint,12pt]{{elsarticle}}

\\newif\\ifanonymous
\\anonymousfalse % Set \\anonymoustrue for double-blind journal submission

\\ifdefined\\XeTeXrevision\\else\\usepackage[utf8]{{inputenc}}\\fi
\\usepackage[T1]{{fontenc}}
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
\\emergencystretch=0.8em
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

\\ifanonymous
  \\hypersetup{{pdftitle={{{title_text}}}, pdfauthor={{Anonymous Author(s)}}}}
\\else
  \\hypersetup{{pdftitle={{{title_text}}}, pdfauthor={{Long Chau Do}}}}
\\fi

\\newtheorem{{theorem}}{{Theorem}}
\\newtheorem{{proposition}}{{Proposition}}
\\newtheorem{{remark}}{{Remark}}
\\newcounter{{algorithm}}

\\journal{{{spec.journal}}}

\\begin{{document}}
\\begin{{frontmatter}}

\\title{{{title_text}}}

\\ifanonymous
\\author{{Anonymous Author(s)}}
\\else
\\author[inst1]{{Long Chau Do\\corref{{cor1}}}}
\\ead{{dolong211098@gmail.com}}
\\cortext[cor1]{{Corresponding author.}}
\\address[inst1]{{Independent Researcher, United States}}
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

{body_tex}


\\subsection*{{Declaration of Competing Interest}}
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\\subsection*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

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
