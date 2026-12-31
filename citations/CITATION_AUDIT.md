# CV-RBA-PINN Scholarly Citation & Bibliography Audit

Automated integrity report covering all manuscripts in the repository (`paper/main.tex` plus the two flagship standalone journal papers targeting *Journal of Computational Physics* and *Journal of Empirical Finance*). Every BibTeX file is verified programmatically on every run of `bash scripts/verify_all.sh`.

---

## 1. Bibliography Coverage Summary

| Manuscript | BibTeX File | Entries | Cited | Undefined | Uncited | Entry Types | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Main Monograph** | `paper/references.bib` | `64` | `64` | `0` | `0` | `@article`: 55, `@book`: 5, `@inproceedings`: 3, `@misc`: 1 | PASS (100%) |
| **Paper 1 (JCP)** | `paper/papers/refs_paper1.bib` | `81` | `81` | `0` | `0` | `@article`: 64, `@book`: 9, `@inproceedings`: 8 | PASS (100%) |
| **Paper 2 (JEF)** | `paper/papers/refs_paper2_empirical.bib` | `60` | `60` | `0` | `0` | `@article`: 56, `@inproceedings`: 2, `@book`: 1, `@misc`: 1 | PASS (100%) |

- **Total unique BibTeX keys across entire repository**: `107` (`107` unique keys across the 2 flagship standalone `.bib` files; `141` total standalone entries across `refs_paper1.bib` and `refs_paper2_empirical.bib`, with `34` shared foundational references).
- **Zero Hallucinated / Orphaned Keys**: Every cited key resolves cleanly with zero BibTeX warnings under `tectonic`, every `.bib` file contains `0` uncited entries, and all 2025–2026 citations have been independently verified against primary bibliographic sources.

## 2. Cross-Paper Independence Audit (Papers 1–2)

| Paper Pair | Shared Figures | 8-Gram Prose Overlap | Verdict |
| :--- | ---: | ---: | :--- |
| Paper 1 (JCP) vs. Paper 2 (JEF) | `0` (`figs_p1/` vs. `figs_p2_empirical/`) | `0.136%` | PASS (`< 3%`) |

## 3. Verification Commands

```bash
.venv/bin/python paper/verify_manuscripts.py
.venv/bin/python paper/papers/verify_split_papers.py
bash scripts/check_anonymity.sh --build-blind
```
