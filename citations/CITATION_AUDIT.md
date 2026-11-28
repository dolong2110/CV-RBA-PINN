# CV-RBA-PINN Scholarly Citation & Bibliography Audit

Automated integrity report covering all four manuscripts in the repository (`paper/main.tex` plus the three standalone companion papers targeting JCP, JEF, and JBF). Every BibTeX file is verified programmatically on every run of `bash scripts/verify_all.sh`.

---

## 1. Bibliography Coverage Summary

| Manuscript | BibTeX File | Entries | Cited | Undefined | Uncited | Entry Types | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Main Monograph** | `paper/references.bib` | `55` | `55` | `0` | `0` | `@article`: 48, `@book`: 3, `@inproceedings`: 3, `@misc`: 1 | PASS (100%) |
| **Paper 1 (JCP)** | `paper/papers/refs_paper1.bib` | `46` | `46` | `0` | `0` | `@article`: 39, `@book`: 4, `@inproceedings`: 3 | PASS (100%) |
| **Paper 2 (JEF)** | `paper/papers/refs_paper2.bib` | `46` | `46` | `0` | `0` | `@article`: 42, `@book`: 1, `@inproceedings`: 2, `@misc`: 1 | PASS (100%) |
| **Paper 3 (JBF)** | `paper/papers/refs_paper3.bib` | `37` | `37` | `0` | `0` | `@article`: 34, `@book`: 1, `@inproceedings`: 1, `@misc`: 1 | PASS (100%) |

- **Total unique BibTeX keys across entire repository**: `73` (`73` unique keys across the 3 standalone journal `.bib` files; `129` total standalone entries across `refs_paper1.bib`, `refs_paper2.bib`, and `refs_paper3.bib`).
- **Zero Hallucinated / Orphaned Keys**: Every cited key resolves cleanly with zero BibTeX warnings under `tectonic -X compile`, and every `.bib` file contains `0` uncited entries.

## 2. Cross-Paper Independence Audit (Papers 1–3)

| Paper Pair | Shared Figures | 8-Gram Prose Overlap | Verdict |
| :--- | ---: | ---: | :--- |
| Paper 1 (JCP) vs. Paper 2 (JEF) | `0` (`figs_p1/` vs. `figs_p2/`) | `2.711%` | PASS (`< 3%`) |
| Paper 1 (JCP) vs. Paper 3 (JBF) | `0` (`figs_p1/` vs. `figs_p3/`) | `0.364%` | PASS (`< 3%`) |
| Paper 2 (JEF) vs. Paper 3 (JBF) | `0` (`figs_p2/` vs. `figs_p3/`) | `0.472%` | PASS (`< 3%`) |

## 3. Verification Commands

```bash
python paper/verify_manuscripts.py
python paper/papers/verify_split_papers.py
bash scripts/check_anonymity.sh --build-blind
```
