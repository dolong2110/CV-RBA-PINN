"""Verify parity, cross-references, standalone bibs, vector figures, overlap, prose, and PDFs for the 2-paper flagship suite."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

PAPERS = (
    ("paper1_pde_greeks", "refs_paper1.bib", "figs_p1"),
    ("paper2_spx_calibration_hedging", "refs_paper2_empirical.bib", "figs_p2_empirical"),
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


def count_type3_fonts(raw: bytes) -> int:
    """Count PDF Type 3 bitmap font objects across raw and zlib-compressed streams."""
    count = len(re.findall(rb"/Subtype\s*/Type3\b", raw))
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            dec = zlib.decompress(m.group(1))
            count += len(re.findall(rb"/Subtype\s*/Type3\b", dec))
        except Exception:
            pass
    return count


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


def extract_citations(tex: str) -> set[str]:
    cited: set[str] = set()
    pattern = re.compile(r"\\cite(?:p|t|author|year|alp|alt)?\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}")
    for m in pattern.findall(tex):
        for k in m.split(","):
            k = k.strip()
            if k:
                cited.add(k)
    return cited


def prose_ngrams(body: str, n: int = 8) -> set[tuple[str, ...]]:
    """Strip LaTeX commands, equations, tables, and comments, returning lowercase word n-grams."""
    txt = re.sub(r"%.*", " ", body)
    for env in ("equation", "equation*", "align", "align*", "table", "table*", "tabular", "algorithm"):
        txt = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", txt, flags=re.S)
    txt = re.sub(r"\$\$.*?\$\$", " ", txt, flags=re.S)
    txt = re.sub(r"\$[^$]*\$", " ", txt)
    txt = re.sub(r"\\cite[a-zA-Z*]*(\[[^\]]*\])*\{[^}]*\}", " ", txt)
    txt = re.sub(r"\\(?:label|ref|eqref|includegraphics|caption|texttt|textbf|emph)\*?(?:\[[^\]]*\])?\{([^}]*)\}", r" \1 ", txt)
    txt = re.sub(r"\\[a-zA-Z]+\*?", " ", txt)
    words = re.findall(r"[a-z]+", txt.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def main() -> None:
    papers_dir = Path(__file__).resolve().parent

    all_fig_sets: dict[str, set[str]] = {}
    all_ngram_sets: dict[str, set[tuple[str, ...]]] = {}
    total_bib_entries = 0

    for stem, bib_file, fig_dir in PAPERS:
        std_path = papers_dir / f"{stem}.tex"
        els_path = papers_dir / f"{stem}_elsarticle.tex"
        bib_path = papers_dir / bib_file
        assert bib_path.exists(), f"Missing standalone bib file: {bib_file}"

        std_tex = std_path.read_text(encoding="utf-8")
        els_tex = els_path.read_text(encoding="utf-8")
        bib_tex = bib_path.read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_tex))
        total_bib_entries += len(bib_keys)

        # 1. Exact Abstract & Body parity + double-blind toggle
        s_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", std_tex, re.S).group(1)
        e_abs = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", els_tex, re.S).group(1)
        assert s_abs == e_abs, f"Abstract mismatch in {stem}"
        assert "\\cite" not in s_abs, f"Citation found inside Abstract of {stem}"
        assert "\\newif\\ifanonymous" in std_tex, f"Missing \\ifanonymous toggle in {std_path.name}"
        assert "\\newif\\ifanonymous" in els_tex, f"Missing \\ifanonymous toggle in {els_path.name}"

        s_body = std_tex[
            std_tex.index("\\section{Introduction}") : std_tex.index("\\bibliographystyle{")
        ].strip()
        if (
            "\\subsection*{Declaration of Competing Interest}" in s_body
            or "\\section*{Declaration of Competing Interest}" in s_body
        ):
            e_body = els_tex[
                els_tex.index("\\section{Introduction}") : els_tex.index("\\bibliographystyle{")
            ].strip()
        else:
            e_body = els_tex[
                els_tex.index("\\section{Introduction}") : els_tex.index(
                    "\\subsection*{Declaration of Competing Interest}"
                )
            ].strip()
        assert s_body == e_body, f"Body mismatch in {stem}"
        all_ngram_sets[stem] = prose_ngrams(s_body, n=8)

        # 2. Highlights length audit (<= 85 visible chars each)
        hl_block = re.search(r"\\begin\{highlights\}\n(.*?)\n\\end\{highlights\}", els_tex, re.S)
        assert hl_block is not None, f"Missing highlights in {els_path.name}"
        hl_items = re.findall(r"^\\item\s+(.+)$", hl_block.group(1), re.M)
        assert len(hl_items) == 5, f"Expected 5 highlights in {els_path.name}, got {len(hl_items)}"
        for h in hl_items:
            vlen = visible_highlight_len(h)
            assert vlen <= 85, f"Highlight too long ({vlen}) in {els_path.name}: {h}"

        # 3. Labels, cross-references, raw Markdown, and banned AI-slop
        for name, txt in ((std_path.name, std_tex), (els_path.name, els_tex)):
            labels = set(re.findall(r"\\label\{([^}]+)\}", txt))
            refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
            missing = refs - labels
            assert not missing, f"Undefined refs in {name}: {missing}"
            assert not re.search(r"\*\*[A-Za-z]", txt), f"Raw Markdown bold '**' found in {name}"
            assert not re.search(r"(?<![\\A-Za-z0-9])\*(?!\*)[A-Za-z][A-Za-z-]*\*", txt), (
                f"Raw Markdown italics '*word*' found in {name}"
            )
            assert not re.search(r"\\resizebox\b", txt), f"Forbidden \\resizebox macro found in {name}"
            lower_txt = txt.lower()
            for word in BANNED_SLOP:
                assert not re.search(rf"\b{word}\w*\b", lower_txt), (
                    f"Banned prose word '{word}' found in {name}"
                )

        # 4. Standalone bibliography coverage (100% cited, 0 missing, 0 uncited)
        bib_stem = bib_file.replace(".bib", "")
        assert f"\\bibliography{{{bib_stem}}}" in std_tex, f"{std_path.name} does not use {bib_stem}"
        assert f"\\bibliography{{{bib_stem}}}" in els_tex, f"{els_path.name} does not use {bib_stem}"
        cited = extract_citations(std_tex)
        missing_bib = cited - bib_keys
        uncited_bib = bib_keys - cited
        assert not missing_bib, f"Undefined citations in {stem}: {missing_bib}"
        assert not uncited_bib, f"Uncited entries in {bib_file}: {uncited_bib}"

        # 5. Dedicated vector PDF figures (0 shared figures across papers)
        assert f"\\graphicspath{{{{{fig_dir}/}}}}" in std_tex, f"Missing graphicspath {fig_dir}/ in {std_path.name}"
        figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", std_tex)
        assert len(figs) >= 3, f"Expected >= 3 dedicated figures in {stem}, got {len(figs)}"
        resolved_figs = set()
        for fg in figs:
            fg_path = papers_dir / fig_dir / fg
            assert fg_path.exists(), f"Missing figure {fg_path} referenced by {stem}"
            assert fg_path.suffix.lower() == ".pdf", f"Non-vector figure {fg_path} in {stem}"
            n_t3 = count_type3_fonts(fg_path.read_bytes())
            assert n_t3 == 0, f"Type 3 bitmap font detected ({n_t3}) in vector figure {fg_path}"
            resolved_figs.add(str(fg_path.relative_to(papers_dir)))
        all_fig_sets[stem] = resolved_figs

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
            f"[PASS] {stem}: parity OK | 0 \\resizebox | {len(secs)} secs | {len(figs)} TrueType PDF figs ({fig_dir}/, 0 Type3) | "
            f"{len(cited)}/{len(bib_keys)} {bib_file} | {' | '.join(page_summary)}"
        )

    # 7. Cross-paper independence checks (0% shared figures, <3% 8-gram textual overlap)
    stems = [p[0] for p in PAPERS]
    for i in range(len(stems)):
        for j in range(i + 1, len(stems)):
            a, b = stems[i], stems[j]
            shared_figs = all_fig_sets[a] & all_fig_sets[b]
            assert not shared_figs, f"Shared figures between {a} and {b}: {shared_figs}"
            ng_a, ng_b = all_ngram_sets[a], all_ngram_sets[b]
            overlap = len(ng_a & ng_b) / max(1, min(len(ng_a), len(ng_b)))
            assert overlap < 0.03, f"Excessive 8-gram overlap ({overlap:.2%}) between {a} and {b}"
            print(f"[PASS] Independence ({a} vs {b}): 0 shared figs | 8-gram overlap = {overlap:.3%}")

    n_pdfs = 2 * len(PAPERS)
    print(
        f"[PASS] Flagship 2-paper suite verified: {n_pdfs}/{n_pdfs} PDFs, 0% shared figures, <3% cross-paper overlap, "
        f"{total_bib_entries} standalone BibTeX entries (100% cited)"
    )


if __name__ == "__main__":
    main()
