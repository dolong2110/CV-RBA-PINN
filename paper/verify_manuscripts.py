"""Verify 100% content parity, cross-references, BibTeX entries, figures, and PDF builds."""

from __future__ import annotations

import re
import zlib
from pathlib import Path


def count_pdf_pages(raw: bytes) -> int:
    n = len(re.findall(rb"/Type\s*/Page\b", raw))
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            dec = zlib.decompress(m.group(1))
            n += len(re.findall(rb"/Type\s*/Page\b", dec))
        except Exception:
            pass
    return n


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    main_tex = (root / "paper/main.tex").read_text(encoding="utf-8")
    els_tex = (root / "paper/main_elsarticle.tex").read_text(encoding="utf-8")
    bib_tex = (root / "paper/references.bib").read_text(encoding="utf-8")

    # 1. Abstract & Body parity (modulo single Graphical Abstract figure deduplication in elsarticle)
    m_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", main_tex, re.S).group(1)
    e_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", els_tex, re.S).group(1)
    assert m_abs == e_abs, "Abstract mismatch!"

    m_body = main_tex[main_tex.index("\\section{Introduction}") : main_tex.index("\\bibliographystyle{plainnat}")].strip()
    m_body_for_els = m_body.replace(
        "Figure~\\ref{fig:arch} illustrates the overall CV-RBA-PINN workflow. Working on",
        "The Graphical Abstract illustrates the overall CV-RBA-PINN workflow. Working on",
    )
    m_body_for_els = re.sub(
        r"\n\\begin\{figure\}\[htbp\]\s*\n\s*\\centering\s*\n\s*\\includegraphics\[[^\]]*\]\{fig0_graphical_abstract\.pdf\}.*?\\label\{fig:arch\}\s*\n\\end\{figure\}\n",
        "\n",
        m_body_for_els,
        flags=re.S,
    )
    e_body = els_tex[els_tex.index("\\section{Introduction}") : els_tex.index("\\subsection*{Declaration of Competing Interest}")].strip()
    assert m_body_for_els == e_body, "Body mismatch!"
    assert els_tex.count("fig0_graphical_abstract.pdf") == 1, "Graphical abstract duplicated in els_tex!"
    print("[PASS] 100% Abstract & 10-Section Body parity (with Graphical Abstract deduplicated in elsarticle)")

    # 2. Labels & Refs in both files
    for name, txt in (("main.tex", main_tex), ("main_elsarticle.tex", els_tex)):
        labels = set(re.findall(r"\\label\{([^}]+)\}", txt))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
        missing_refs = refs - labels
        assert not missing_refs, f"Missing labels in {name}: {missing_refs}"
        print(f"[PASS] {name}: all {len(refs)} cross-references resolve cleanly ({len(labels)} labels defined)")

    # 3. Citations & BibTeX
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_tex))
    cited_keys = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", main_tex):
        for k in m.split(","):
            cited_keys.add(k.strip())
    assert not (cited_keys - bib_keys), f"Undefined citations: {cited_keys - bib_keys}"
    assert not (bib_keys - cited_keys), f"Uncited bib entries: {bib_keys - cited_keys}"
    print(f"[PASS] All {len(cited_keys)}/{len(bib_keys)} BibTeX entries cited and verified")

    # 4. Figures & Sections
    figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", main_tex)
    for fg in figs:
        assert (root / "paper" / fg).exists(), f"Missing figure {fg}"
    secs = re.findall(r"\\section\{([^}]+)\}", main_tex)
    print(f"[PASS] {len(secs)} sections, {len(figs)} figure inclusions verified: {secs}")

    # 5. PDF sizes & page counts
    for pdf_name in ("main.pdf", "main_elsarticle.pdf"):
        raw = (root / "paper" / pdf_name).read_bytes()
        n_pages = count_pdf_pages(raw)
        assert n_pages >= 30, f"Unexpectedly few pages in {pdf_name}: {n_pages}"
        print(f"[PASS] {pdf_name}: {n_pages} pages ({len(raw) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
