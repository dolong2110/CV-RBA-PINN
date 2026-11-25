"""Synchronize Elsevier elsarticle versions for all 3 standalone companion papers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PaperSpec:
    stem: str
    journal: str
    keywords_els: str
    jel: str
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
        jel="C45 \\sep C63 \\sep G13",
        highlights=(
            "Expected-variance carrier cancels payoff kink and drift down to degenerate $v=0$.",
            "Label-free RAR-L-BFGS cuts Feller-violated Heston Gamma from 78.3\\% to 1.66\\%.",
            "Lee-moment sech wing decay yields zero core convexity violations on alpha 0.2--0.5.",
            "Extends exact cancellation to TD Heston (3.55\\%) and non-affine 2D SLV (2.01\\%).",
            "Merton carrier solves 2D Bates PIDE to 0.06\\% price and 1.62\\% active-var Gamma.",
        ),
    ),
    PaperSpec(
        stem="paper2_spx_calibration",
        journal="Journal of Empirical Finance",
        keywords_els=(
            "Differentiable option calibration \\sep Amortized physics-informed neural networks "
            "\\sep S\\&P~500 option chains \\sep Heston stochastic volatility "
            "\\sep Bates jump-diffusion PIDE \\sep Feller violation "
            "\\sep Multi-resolution surrogate routing \\sep Empirical finance"
        ),
        jel="G12 \\sep G13 \\sep C45 \\sep C58",
        highlights=(
            "Label-free 10D Heston and 13D Bates PDE/PIDE surrogates need zero offline labels.",
            "All 248 S\\&P 500 trading days (5.44M+ quotes, 2000--2026) violate Feller condition.",
            "Boundary-routed neural autograd calibrates SPX chains 9.3x--130.1x faster than DE.",
            "Amortized training breaks even in 6--16 trading days (27--58 days for full suite).",
            "Beats DE out-of-sample in 7/9 WRDS eras; 13D Bates cuts COVID RMSE to 43.72 bps.",
        ),
    ),
    PaperSpec(
        stem="paper3_dynamic_hedging",
        journal="Journal of Banking \\& Finance",
        keywords_els=(
            "Dynamic option hedging \\sep Delta--Gamma--Vega hedging "
            "\\sep Minimum-variance Delta \\sep Physics-informed neural networks "
            "\\sep Control variates \\sep Smile anchoring "
            "\\sep Stochastic volatility \\sep S\\&P~500 options"
        ),
        jel="G12 \\sep G13 \\sep C45 \\sep C58",
        highlights=(
            "Expected-variance PINN autograd eliminates multi-instrument neural DGV blowups.",
            "Smile-Anchored CV-RBA matches Day-t smiles while preserving PDE Vega and Vanna.",
            "Tracks exact Fourier DGV within 0.07 cents over 15,000 Feller-violated CIR paths.",
            "Matches Fourier within \\$0.13 RMSE on 800 August 2025 WRDS SPX contract-days.",
            "Cuts March 2020 crash single-instrument hedging RMSE 27.2\\% vs. Black--Scholes.",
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

\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\\usepackage{{booktabs,multirow,tabularx}}
\\usepackage{{graphicx}}
\\graphicspath{{{{../}}}}
\\usepackage{{xcolor}}
\\usepackage{{microtype}}
\\emergencystretch=2em
\\usepackage[section]{{placeins}}
\\usepackage[hypertexnames=false,colorlinks=true,linkcolor=blue!65!black,citecolor=blue!65!black,urlcolor=blue!65!black]{{hyperref}}

\\newtheorem{{proposition}}{{Proposition}}
\\newtheorem{{remark}}{{Remark}}
\\newcounter{{algorithm}}

\\journal{{{spec.journal}}}

\\begin{{document}}
\\begin{{frontmatter}}

\\title{{{title_text}}}

\\author[inst1]{{Long Chau Do\\corref{{cor1}}}}
\\ead{{dolong211098@gmail.com}}
\\cortext[cor1]{{Corresponding author.}}
\\address[inst1]{{Independent Researcher, United States}}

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
\\JEL {spec.jel}
\\end{{keyword}}

\\end{{frontmatter}}

{body_tex}


\\subsection*{{Declaration of Competing Interest}}
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\\subsection*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\\bibliographystyle{{elsarticle-num}}
\\bibliography{{../references}}

\\end{{document}}
"""
    )

    dst_path.write_text(els_tex, encoding="utf-8")
    print(f"Synced {dst_path.name} ({len(els_tex.splitlines())} lines)")


def main() -> None:
    papers_dir = Path(__file__).resolve().parent
    for spec in SPECS:
        sync_one(papers_dir, spec)


if __name__ == "__main__":
    main()
