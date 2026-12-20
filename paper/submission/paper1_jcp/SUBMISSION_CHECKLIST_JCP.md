# Elsevier Editorial Manager Submission Checklist — Paper 1 (*Journal of Computational Physics*)

**Target Venue:** *Journal of Computational Physics* (Elsevier)  
**Article Type:** Full-length Research Article  
**Peer Review Model:** Single-blind (default) or optional double-blind (both ready below)  
**MSC 2020:** `65M70; 65N35; 91G60`

---

## 1. Exact Editorial Manager Upload Map

| Editorial Manager File Type | Exact Local File to Upload | Notes |
| :--- | :--- | :--- |
| **Cover Letter** | `paper/submission/paper1_jcp/cover_letter_jcp.pdf` (or paste `cover_letter_jcp.md`) | Editor-only; includes companion-paper disclosure (`0%` shared figs, `0.449%` overlap). |
| **Highlights** | `paper/submission/paper1_jcp/highlights_jcp.txt` (or `highlights_jcp.pdf`) | 5 bullets; every bullet verified `<= 85` characters including spaces. |
| **Title Page** | `paper/submission/paper1_jcp/title_page_jcp.pdf` | Contains author metadata, MSC 2020, CRediT, COI, Funding, and Code URL. |
| **Manuscript (Single-Blind Elsevier Preprint)** | `paper/papers/paper1_pde_greeks_elsarticle.pdf` | `50p`, `elsarticle` `12pt` preprint with built-in Highlights, MSC, COI, and Funding. |
| **Manuscript (Optional Double-Blind w/ Line Numbers)** | `paper/submission/paper1_jcp/paper1_jcp_blind_manuscript.pdf` | Compiled with `\anonymoustrue` + `lineno`; programmatically verified 0 author/email/GitHub leaks. |
| **Graphical Abstract (Optional)** | `paper/fig0_graphical_abstract.png` | High-resolution architecture overview (optional for JCP initial submission). |
| **Local arXiv Source Tarball (Do NOT upload to arXiv unless desired)** | `paper/papers/arxiv_paper1_cv_pinn.tar.gz` | Comment-stripped `.tex` + compiled `.bbl` + 6 vector PDFs (`33p`, 0 warnings/overfulls). |

---

## 2. Pre-Submission Quality & Compliance Checks

- [x] **Abstract length**: ~255 words; Title, Author, Abstract, Keywords, and MSC fit cleanly on Page 1 of the standard preprint.
- [x] **Highlights character limit**: All 5 bullets programmatically verified `<= 85` characters (including spaces).
- [x] **Bibliography integrity**: `74/74` entries in `refs_paper1.bib` cited (`0` undefined, `0` uncited); all 2025–2026 citations verified online.
- [x] **Notation disambiguation**: Zero symbol collisions across PDE operators, proofs (`(\nu_x, \nu_v)` vs. vol-of-vol $\xi$), and tables.
- [x] **Double-blind hygiene**: `paper1_jcp_blind_manuscript.pdf` verified free of author names (`Long Chau Do`, `Chau Tuan Do`), affiliations (`Google`, `The University of Texas at Austin`, `Université Paris-Dauphine--PSL`), email, GitHub handle, and local paths.
- [x] **Classical baseline honesty**: Equal-hardware Apple M5 CPU comparison against converged 2D ADI + bicubic spline and carrier-subtracted 4D Chebyshev interpolation included in Section 7.
- [x] **Reproducibility**: All 23 frozen reference-grid / report checksums verified via `scripts/versioning.py verify-manifest` and `24/24` CPU unit tests passing.

---

## 3. Suggested Reviewer Expertise Profiles (For Editorial Manager)

When entering 3–5 suggested reviewers in Editorial Manager (without conflicts of interest), prioritize active researchers across these four complementary subfields:
1. **Physics-Informed Neural Networks & Conditioning / Singularity Subtraction** (e.g., researchers publishing in *JCP* / *SIAM J. Sci. Comput.* on NTK conditioning, adaptive collocation RAR/RBA, or singular PDE control variates).
2. **Computational Finance PDEs/PIDEs & ADI Methods** (e.g., researchers working on Heston/SLV/Bates ADI discretization, degenerate Feller boundaries, and Ekström--Tysk boundary regularity).
3. **Parametric Surrogates & Chebyshev Tensor Methods in Finance** (e.g., researchers publishing on parametric option pricing via Chebyshev interpolation, low-rank tensor completion, or Deep Galerkin / parametric PINNs).
4. **Automatic-Differentiation Option Sensitivities (Greeks)** (e.g., researchers publishing on Differential Machine Learning, pathwise adjoints, or neural second-order Greeks).
