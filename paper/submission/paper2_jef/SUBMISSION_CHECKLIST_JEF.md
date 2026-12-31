# Elsevier Editorial Manager Submission Checklist — Paper 2 (*Journal of Empirical Finance*)

**Target Venue:** *Journal of Empirical Finance* (Elsevier)  
**Article Type:** Full-length Research Article  
**Peer Review Model:** **Mandatory Double-Anonymized (Double-Blind)**  
**JEL Classification:** `G12; G13; C45; C58`

---

## 1. Exact Editorial Manager Upload Map (Double-Anonymized)

| Editorial Manager File Type | Exact Local File to Upload | Notes |
| :--- | :--- | :--- |
| **Cover Letter** | `paper/submission/paper2_jef/cover_letter_jef.pdf` (or paste `cover_letter_jef.md`) | Editor-only (never shown to reviewers); includes companion-paper disclosure & WRDS data statement. |
| **Title Page (with Author Details)** | `paper/submission/paper2_jef/title_page_jef.pdf` | Mandatory separate file containing author names, affiliations, email, JEL codes, CRediT, COI, Funding, and GitHub URL. |
| **Highlights** | `paper/submission/paper2_jef/highlights_jef.txt` (or `highlights_jef.pdf`) | 5 bullets; every bullet verified `<= 85` characters including spaces. |
| **AI Disclosure (Elsevier Form)** | `paper/submission/paper2_jef/ai_disclosure_jef.txt` | Ready-to-paste official Elsevier Generative AI disclosure wording (confirm before pasting). |
| **Manuscript (Double-Anonymized, No Author Details)** | `paper/submission/paper2_jef/paper2_jef_blind_manuscript.pdf` | `elsarticle` `12pt` preprint compiled with `\anonymoustrue` + continuous line numbers (`lineno`); verified **0 author/email/GitHub/host-path leaks** in text & PDF metadata. |
| **Local arXiv Source Tarball (Do NOT upload to arXiv unless desired)** | `paper/papers/arxiv_paper2_spx_empirical.tar.gz` | Comment-stripped `.tex` + compiled `.bbl` + 7 TrueType vector PDFs (`39p`, 0 `\resizebox`, 0 Type 3 fonts, 0 Overfull `\hbox`). |

> **Important JEF Portal Notes:**
> - Upload **`paper2_jef_blind_manuscript.pdf`** (NOT `paper2_spx_calibration_hedging_elsarticle.pdf`) in the main *Manuscript* slot so double-anonymized peer review is strictly preserved.
> - *Journal of Empirical Finance* charges a non-refundable submission fee on initial submission via Editorial Manager.
> - Enter JEL Classification Codes **`G12`**, **`G13`**, **`C45`**, **`C58`** in the Editorial Manager metadata form (matching both the Title Page and the Manuscript).

---

## 2. Pre-Submission Quality & Double-Blind Compliance Checks

- [x] **Double-anonymized manuscript audit**: `paper2_jef_blind_manuscript.pdf` verified programmatically via uncompressed PDF stream scan for zero occurrences of author names (`Long Chau Do`, `Chau Tuan Do`), affiliations (`Google`, `The University of Texas at Austin`, `Université Paris-Dauphine--PSL`), email (`gmail.com`), GitHub handle (`dolong2110`), first-person companion references (`our companion`), and host paths (`/Users/`).
- [x] **Line numbers enabled**: Continuous line numbering (`lineno`) active throughout `paper2_jef_blind_manuscript.pdf` for reviewer convenience.
- [x] **Abstract & Page 1**: Title, Abstract, Keywords, and JEL Classification fit cleanly on Page 1 of the standard preprint.
- [x] **Highlights character limit**: All 5 bullets programmatically verified `<= 85` characters (including spaces).
- [x] **Bibliography integrity**: `60/60` entries in `refs_paper2_empirical.bib` cited (`0` undefined, `0` uncited); all 2025–2026 citations verified online.
- [x] **Zero-collision notation**: Disambiguated `cond(A)`, $\nu_{\mathrm{jump}}$, $\epsilon_{\mathrm{reg}}$, $\omega_{\mathrm{tc}}$, $\chi_{\mathrm{skew}}$, and $U \sim \mathcal{U}(0,1)$ across text, equations, and tables.
- [x] **Table & Figure typography**: Zero `\resizebox` calls across all 17 tables, zero Overfull `\hbox`es, and zero Type 3 bitmap fonts across all 7 TrueType vector PDF figures (`scripts/experiments/generate_paper2_figures.py`).
- [x] **Econometric & reproducibility rigor**: All headline tables backed by Newey--West HAC DM, Wild Cluster Bootstrap, Giacomini--White, and Model Confidence Set tests, with `23/23` SHA-256 checksums and `27/27` unit tests passing.
- [ ] **Employer affiliation clearance (human-only)**: Obtain employer publication / open-source clearance if listing `Google` on the title page and manuscript.
- [ ] **Elsevier AI disclosure (confirm wording)**: Review `ai_disclosure_jef.txt` before pasting into Editorial Manager.

---

## 3. Suggested Reviewer Expertise Profiles (For Editorial Manager)

When entering 3–5 suggested reviewers in Editorial Manager (without conflicts of interest), prioritize active researchers across these four complementary empirical finance subfields:
1. **Empirical Option Pricing & Stochastic-Volatility / Jump-Diffusion Models** (e.g., researchers publishing in *JEF* / *JFE* / *RFS* on S&P 500 option cross-sections, Feller-violating Heston/Bates calibration, and crisis skew dynamics).
2. **Dynamic Option Hedging & Smile Conventions** (e.g., researchers publishing on sticky-strike vs. sticky-moneyness hedging, minimum-variance Delta, Hull--White / Ruf--Wang empirical hedging benchmarks, and transaction-cost frontiers).
3. **Machine Learning Surrogates & Deep Hedging in Derivatives Markets** (e.g., researchers working on neural calibration surrogates, Differential Machine Learning, or empirical comparisons of ML vs. parametric hedging on OptionMetrics data).
4. **Financial Econometrics & Forecast Evaluation** (e.g., researchers applying HAC Diebold--Mariano, Wild Cluster Bootstrap, Giacomini--White conditional predictive ability, and Model Confidence Sets to option pricing panels).
