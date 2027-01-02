# Elsevier Editorial Manager Submission Checklist — Paper 1 (*Journal of Computational Physics*)

**Target Venue:** *Journal of Computational Physics* (Elsevier)  
**Title:** *Expected-Variance Control Variates for Physics-Informed Computation of Second-Order Option Greeks under Stochastic Volatility*  
**Article Type:** Full-length Research Article  
**Peer Review Model:** Single-blind (default) or optional double-blind (both ready below)  
**MSC 2020:** `65M70; 35K65; 45K05; 68T07; 91G60`

---

## 1. Exact Editorial Manager Upload Map

| Editorial Manager File Type | Exact Local File to Upload | Notes |
| :--- | :--- | :--- |
| **Cover Letter** | `paper/submission/paper1_jcp/cover_letter_jcp.pdf` (or paste `cover_letter_jcp.md`) | Editor-only; includes `FI-DeepONet`/proxy distinction and companion-paper disclosure (`0%` shared figs, `0.000%` 8-gram overlap). |
| **Highlights** | `paper/submission/paper1_jcp/highlights_jcp.txt` (or `highlights_jcp.pdf`) | 5 bullets; every bullet verified `<= 85` characters including spaces. |
| **Title Page** | `paper/submission/paper1_jcp/title_page_jcp.pdf` | Contains author metadata, 6 keywords, MSC 2020, CRediT, COI, Funding, and Code URL. |
| **Manuscript (Single-Blind Elsevier Preprint)** | `paper/papers/paper1_pde_greeks_elsarticle.pdf` | `elsarticle` `12pt` preprint with built-in Highlights, 6 keywords, MSC 2020, COI, and Funding. |
| **Manuscript (Optional Double-Blind)** | `paper/submission/paper1_jcp/paper1_jcp_blind_manuscript.pdf` | Compiled with `\anonymoustrue`; programmatically verified 0 author/email/GitHub leaks. |
| **AI Disclosure (Elsevier Form)** | `paper/submission/paper1_jcp/ai_disclosure_jcp.txt` | Ready-to-paste official Elsevier Generative AI disclosure wording (confirm before pasting). |
| **Graphical Abstract (Optional)** | `paper/fig0_graphical_abstract.png` | High-resolution architecture overview (optional for JCP initial submission). |
| **Local arXiv Source Tarball (Do NOT upload unless desired)** | `paper/papers/arxiv_paper1_cv_pinn.tar.gz` | Comment-stripped `.tex` + compiled `.bbl` + 6 TrueType vector PDFs (0 Type 3 fonts, 0 Overfull `\hbox`). |

---

## 2. Pre-Submission Quality & Compliance Checks

- [x] **Abstract length**: `<= 250` words; Title, Author, Abstract, 6 Keywords, and MSC 2020 fit cleanly on Page 1 of the standard preprint.
- [x] **Highlights character limit**: All 5 bullets programmatically verified `<= 85` characters (including spaces).
- [x] **Table & Figure typography**: Zero `\resizebox` calls across all 16 tables, zero body/table Overfull `\hbox`es, zero hyphenated section headings, and zero Type 3 bitmap fonts across all 6 vector PDF figures.
- [x] **Bibliography integrity**: `81/81` entries in `refs_paper1.bib` cited (`0` undefined, `0` uncited); all primary prior-art citations verified against local PDFs and online records.
- [x] **Controlled scientific rigor**: Includes zero-training $u_\phi \equiv 0$ carrier baselines in every table, 2$\times$2 carrier-vs.-feature controls, paired NTK invariance dissection, verified 2D corner-layer PDE, paired 10-seed core benchmark across all 4 matched arms (incl. `CV+Share` with explicit `s0–4` vs. fresh `s5–9` cohort reporting), five-arm $\eta$-vs.-$s$ mechanism factorial (`NoEps`, `HalfDenom`, `Cor-Cent`, `Share-SmallTau`, `Share-Uncent`), P1/Feller `CV+Share` transfers, six-seed full-budget `CV-Full` vs. `CV-Full+Share` (`1.84%` vs. `1.70%` Gamma, `8.22%` vs. `14.41%` Volga, `6.63%` vs. `14.07%` corner, `6/6` seeds), `CV-SLV+Share` (`1.60%` Gamma, `7.44%` Volga, `3/3` over `CV-SLV`), true $L_0(0) = 1.25 \neq 1$ SLV ODE ablation + `[-6,6]` ADI boundary-leakage audit, independent Bates Gate G1 verification, isolated 6-thread timings + M5 P/E-core thread scaling, and equal-batch Apple M5 CPU classical comparisons (COS-128/256/512 with IQRs, cached 2D ADI, 6-worker parallel ADI projections, raw vs. carrier-subtracted 4D Chebyshev on 20t and 100t interior/full boxes noting the Volga trade-off and hybrid remedy).
- [x] **Double-blind hygiene**: `paper1_jcp_blind_manuscript.pdf` verified free of author names (`Long Chau Do`, `Chau Tuan Do`), affiliations (`Google`, `The University of Texas at Austin`, `Université Paris-Dauphine--PSL`), email, GitHub handle, and local paths.
- [x] **Public repository & release tag**: `https://github.com/dolong2110/CV-RBA-PINN` is **PUBLIC**, purged of private course and third-party PDFs, and tagged at **`v1.0.0`** (`https://github.com/dolong2110/CV-RBA-PINN/releases/tag/v1.0.0`).
- [ ] **Employer affiliation clearance (human-only)**: Obtain employer publication / open-source clearance if listing `Google` on the title page and manuscript.
- [ ] **Elsevier AI disclosure (confirm wording)**: Review `ai_disclosure_jcp.txt` before pasting into Editorial Manager.

---

## 3. Suggested Reviewer Expertise Profiles (For Editorial Manager)

When entering 3–5 suggested reviewers in Editorial Manager (without conflicts of interest), prioritize active researchers across these four complementary subfields:
1. **Physics-Informed Neural Networks & Conditioning / Singularity Subtraction** (e.g., researchers publishing in *JCP* / *SIAM J. Sci. Comput.* on NTK conditioning, adaptive collocation RAR/RBA, or singular PDE control variates).
2. **Computational Finance PDEs/PIDEs & ADI Methods** (e.g., researchers working on Heston/SLV/Bates ADI discretization, degenerate Feller boundaries, and Ekström--Tysk boundary regularity).
3. **Parametric Surrogates & Chebyshev Tensor Methods in Finance** (e.g., researchers publishing on parametric option pricing via Chebyshev interpolation, low-rank tensor completion, or Deep Galerkin / parametric PINNs).
4. **Automatic-Differentiation Option Sensitivities (Greeks)** (e.g., researchers publishing on Differential Machine Learning, pathwise adjoints, or neural second-order Greeks).
