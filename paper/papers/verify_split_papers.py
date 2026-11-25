"""Verify parity, cross-references, citations, figures, highlights, prose, and PDFs for all 3 split papers."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

STEMS = (
    "paper1_pde_greeks",
    "paper2_spx_calibration",
    "paper3_dynamic_hedging",
)

BANNED_SLOP = (
    "delve",
    "tapestry",
    "testament",
    "pivotal",
    "realm",
    "foster",
    "underscore",
    "groundbreaking",
)


def count_pdf_pages(raw: bytes) -> int:
    n = len(re.findall(rb"/Type\s*/Page\b", raw))
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            dec = zlib.decompress(m.group(1))
            n += len(re.findall(rb"/Type\s*/Page\b", dec))
        except Exception:
            pass
    return n


def visible_highlight_len(text: str) -> int:
    return len(
        text.replace("\\&", "&")
        .replace("\\%", "%")
        .replace("\\$", "$")
        .replace("--", "-")
        .replace("$", "")
    )


def main() -> None:
    papers_dir = Path(__file__).resolve().parent
    paper_root = papers_dir.parent
    bib_tex = (paper_root / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_tex))

    union_cited: set[str] = set()

    for stem in STEMS:
        std_path = papers_dir / f"{stem}.tex"
        els_path = papers_dir / f"{stem}_elsarticle.tex"
        std_tex = std_path.read_text(encoding="utf-8")
        els_tex = els_path.read_text(encoding="utf-8")

        # 1. Exact Abstract & Body parity
        s_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", std_tex, re.S).group(1)
        e_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", els_tex, re.S).group(1)
        assert s_abs == e_abs, f"Abstract mismatch in {stem}"
        assert "\\cite{" not in s_abs, f"Citation found inside Abstract of {stem}"

        s_body = std_tex[
            std_tex.index("\\section{Introduction}") : std_tex.index("\\bibliographystyle{plainnat}")
        ].strip()
        e_body = els_tex[
            els_tex.index("\\section{Introduction}") : els_tex.index(
                "\\subsection*{Declaration of Competing Interest}"
            )
        ].strip()
        assert s_body == e_body, f"Body mismatch in {stem}"

        # 2. Highlights length audit (<= 85 visible chars each)
        hl_block = re.search(r"\\begin\{highlights\}\n(.*?)\n\\end\{highlights\}", els_tex, re.S)
        assert hl_block is not None, f"Missing highlights in {els_path.name}"
        hl_items = re.findall(r"^\\item\s+(.+)$", hl_block.group(1), re.M)
        assert len(hl_items) == 5, f"Expected 5 highlights in {els_path.name}, got {len(hl_items)}"
        for h in hl_items:
            vlen = visible_highlight_len(h)
            assert vlen <= 85, f"Highlight too long ({vlen}) in {els_path.name}: {h}"

        # 3. Labels & cross-references
        for name, txt in ((std_path.name, std_tex), (els_path.name, els_tex)):
            labels = set(re.findall(r"\\label\{([^}]+)\}", txt))
            refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
            missing = refs - labels
            assert not missing, f"Undefined refs in {name}: {missing}"
            assert not re.search(r"\*\*[A-Za-z]", txt), f"Raw Markdown bold '**' found in {name}"
            lower_txt = txt.lower()
            for word in BANNED_SLOP:
                assert not re.search(rf"\b{word}\w*\b", lower_txt), (
                    f"Banned prose word '{word}' found in {name}"
                )

        # 4. Citations
        cited = set()
        for m in re.findall(r"\\cite\{([^}]+)\}", std_tex):
            for k in m.split(","):
                cited.add(k.strip())
        missing_bib = cited - bib_keys
        assert not missing_bib, f"Undefined citations in {stem}: {missing_bib}"
        union_cited |= cited

        # 5. Figures
        figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", std_tex)
        for fg in figs:
            assert (paper_root / fg).exists(), f"Missing figure {fg} referenced by {stem}"

        # 6. Compiled PDFs
        page_summary = []
        for pdf_name in (f"{stem}.pdf", f"{stem}_elsarticle.pdf"):
            pdf_path = papers_dir / pdf_name
            assert pdf_path.exists(), f"Missing compiled PDF: {pdf_name}"
            raw = pdf_path.read_bytes()
            pages = count_pdf_pages(raw)
            assert pages >= 10, f"Unexpectedly few pages ({pages}) in {pdf_name}"
            page_summary.append(f"{pdf_name}: {pages}p ({len(raw) / 1e6:.2f} MB)")

        secs = re.findall(r"\\section\{([^}]+)\}", std_tex)
        print(
            f"[PASS] {stem}: parity OK | {len(secs)} secs | {len(figs)} figs | "
            f"{len(cited)} refs | {' | '.join(page_summary)}"
        )

    print(
        f"[PASS] Split suite verified: 6/6 PDFs, {len(union_cited)}/{len(bib_keys)} "
        f"unique BibTeX entries cited across companion papers"
    )


if __name__ == "__main__":
    main()
