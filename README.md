# CV-RBA-PINN: Control-Variate & Boundary-Layer Physics-Informed Neural Networks for Stochastic, Stochastic-Local, and Jump-Diffusion Volatility Greeks, Calibration, and Dynamic Hedging

[![Unit Tests](https://img.shields.io/badge/tests-27%2F27%20passing-brightgreen)](https://github.com/dolong2110/CV-RBA-PINN/tree/master/tests)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-blue)](https://github.com/dolong2110/CV-RBA-PINN/releases/tag/v1.0.0)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)](https://github.com/dolong2110/CV-RBA-PINN/blob/master/pyproject.toml)
[![PyTorch float64](https://img.shields.io/badge/PyTorch-float64-EE4C2C)](https://github.com/dolong2110/CV-RBA-PINN/blob/master/src/cvpinn.py)
[![Manuscript Suite](https://img.shields.io/badge/manuscripts-Monograph%20%2B%202%20Journal%20Papers-success)](https://github.com/dolong2110/CV-RBA-PINN/tree/master/paper)

This repository contains the modular double-precision (`torch.float64`) PyTorch library (`src/`), reproducible verification & study drivers (`scripts/`), SHA-256-verified reference oracles and telemetry logs (`runs/`), citation & anonymity audits (`citations/`, `scripts/check_anonymity.sh`), and compiled standard + Elsevier `elsarticle` LaTeX manuscripts (`paper/main.pdf` plus two standalone flagship journal manuscripts in `paper/papers/`) for **CV-RBA-PINN**.

![CV-RBA-PINN Graphical Abstract & Multi-Resolution Architecture](paper/fig0_graphical_abstract.png)

---

## Core Architectural Idea

Standard Physics-Informed Neural Networks (`B0`) fail to recover second-order option sensitivities (**Gamma**, **Vanna**, **Volga**) under realistic Feller-violating stochastic volatility ($2\kappa\theta < \xi^2$) because of two compounding singularities:
1. **The $\tau \to 0^+$ payoff corner** $(e^x - 1)^+$, whose Dirac delta curvature limit $\delta(x)$ creates an $O(\tau^{-1/2})$ boundary layer around at-the-money log-moneyness $x = 0$.
2. **The $v \to 0^+$ degenerate drift boundary** $\kappa(\theta - v)c_v$ and joint **$(v,\tau)\to(0,0)$ corner ridge** along $v \propto \kappa\theta\tau$, where parabolic variance diffusion vanishes.

**CV-RBA-PINN** decomposes the normalized option price directly inside the PDE/PIDE operator as:

$$c(x, v, \tau) = b\big(x, w_{\mathrm{exp}}(v, \tau)\big) + \tau\,\operatorname{sech}(\alpha z)\,N_\phi(x, v, \tau, \tanh(v/0.02), \tanh(\tau/0.05), \tanh(z/2)[, \eta(v,\tau)]), \qquad z = \frac{x}{\sqrt{w_{\mathrm{exp}}(v, \tau)}}$$

where $b(x, w_{\mathrm{exp}})$ is the exact Black–Scholes (or Merton jump-diffusion) call evaluated at expected integrated variance $w_{\mathrm{exp}}(v, \tau) = \theta(\tau - \beta(\tau)) + v\beta(\tau)$, and $\eta(v,\tau) = \tanh(v/(\kappa\theta\tau + 10^{-4}))$ resolves the joint corner ridge. Because $b(x, w_{\mathrm{exp}})$ cancels the $\tau = 0$ kink, spatial diffusion, and mean-reversion drift identically, the source term $F_{\mathrm{exp}} = \rho\xi v \beta b_{xw} + \frac{1}{2}\xi^2 v \beta^2 b_{ww}$ vanishes cleanly as $v \to 0^+$ and $\xi \to 0^+$ (`Gate G2 <= 1.10e-13`, `Gate G3 == 0.0`).

---

## Repository Architecture

| Path | Role | Key Modules & Responsibilities |
| :--- | :--- | :--- |
| `VERSION`, `pyproject.toml`, `requirements.txt`, `CITATION.cff`, `MODEL_CARD.md`, `reproduce.sh` | Packaging, citation & artifact release | Canonical SemVer (`1.0.0`), PEP 621 editable package (`pip install -e .`), GitHub citation metadata (`CITATION.cff`), model/data provenance card (`MODEL_CARD.md`), and one-command table-to-CLI entrypoint (`reproduce.sh`). |
| `src/cvpinn*.py` (`8` modules) | Core PDE/PIDE neural solvers | `cvpinn.py` (`B0`, `A0_intr`, `A1`, `M1`), `cvpinn_tier2.py` (`M2_zv_lw`), `cvpinn_m3.py` (`M3_rar_80`, `M3_sech_80`), `cvpinn_td.py` (65-node Chebyshev TD Heston), `cvpinn_slv.py` (non-affine 2D Heston-SLV), `cvpinn_bates.py` (Merton-carrier 2D Bates SVJ PIDE), `cvpinn_param.py` & `cvpinn_param_bates.py` (amortized 7D/10D Heston & 13D Bates manifolds). |
| `src/heston_*.py` (`3` modules) | Analytical & FD reference oracles | `heston_ref.py` (adaptive scalar Lewis–Albrecher), `heston_grid_vec.py` (vectorized 16-GL Fourier, `Gate G1 <= 2.44e-12`), and `heston_adi_2d.py` (6-output `800×400` Hundsdorfer–Verwer 2D ADI solver). |
| `src/spx_w8.py`, `src/diff_calibrate.py`, `src/hedging_backtest.py`, `src/empirical_spx_hedging.py` | Market calibration & hedging engines | Put–call parity OLS & Cboe/WRDS option chain loader (`spx_w8.py`), batched autograd + Strong-Wolfe L-BFGS calibrator (`diff_calibrate.py`), exact Broadie–Kaya CIR simulator (`hedging_backtest.py`), and market-marked WRDS `optionid` hedging evaluator (`empirical_spx_hedging.py`). |
| `src/training_logger.py` & `EXPERIMENT_LOG.md` | Telemetry & provenance ledger | Appends structured run records to `runs/training_history_log.jsonl` / `paper/training_log.md`; root `EXPERIMENT_LOG.md` summarizes hardware, pre-training gates, journal studies, and resolved engineering fixes. |
| `scripts/studies/` (`3` drivers) | Standalone journal study pipelines | `paper1_jcp_pde_study.py` (JCP 6-stage PDE/PIDE + NTK + Pareto study), `paper2_jef_calibration_study.py` (JEF 248-day SPX calibration & econometric study), and `paper3_jbf_hedging_study.py` (JBF synthetic + WRDS hedging & transaction-cost study). |
| `scripts/experiments/` (`22` scripts) | Batch training, figures & empirical pipelines | Historical multi-seed runners (`run_*.py`), manifold trainers (`train_wide_spx_surrogate.py`, `upgrade_param_rar.py`), publication figure generators (`generate_paper2_figures.py`), and market studies (`real_spx_study.py`, `wrds_optionmetrics_study.py`, `unpack_and_eval_historical_spx.py`, `verify_expansion.py`). |
| `scripts/verify_all.sh`, `scripts/run_smoke_test.py`, `scripts/check_anonymity.sh`, `scripts/versioning.py`, `scripts/setup_env.sh` | Reproducibility, CI & submission gates | Single-command 6-stage verification gate (`verify_all.sh`), `<5s` Gate G2/G3 smoke test, double-blind `.tex`/`.bib`/PDF anonymity linter (`--build-blind` compiles `\anonymoustrue` checks), SemVer & SHA-256 manifest manager, and venv bootstrap. |
| `runs/manifest_sha256.json` & `runs/results_manifest.json` | Frozen artifact checksums & index | Cryptographic SHA-256 hashes covering all `runs/ref_grids/*.npz` oracles and headline JSON reports (`runs/paper{1,2,3}_*_report.json`, `runs/final_report_log.json`, etc.) plus manuscript-to-artifact provenance map. |
| `paper/` *(untouched monograph)* | Comprehensive monograph | `paper/main.tex`, `paper/main_elsarticle.tex`, `paper/main.pdf` (`43p`), `paper/main_elsarticle.pdf` (`63p`), `paper/references.bib` (`64/64` cited), `paper/fig0..fig21*.png`, `paper/sync_elsarticle.py`, and `paper/verify_manuscripts.py`. |
| `paper/papers/` *(2 flagship papers)* | Standalone companion manuscripts | **Paper 1 (JCP — Methods & PDE Greeks)**: `paper1_pde_greeks{,_elsarticle}.pdf` (`51p`/`52p`, `81/81` `refs_paper1.bib`, `6` TrueType PDFs in `figs_p1/`, `arxiv_paper1_cv_pinn.tar.gz`); **Paper 2 (JEF — Empirical S&P 500 Calibration & Hedging)**: `paper2_spx_calibration_hedging{,_elsarticle}.pdf` (`39p`/`39p`, `60/60` `refs_paper2_empirical.bib`, `7` TrueType PDFs in `figs_p2_empirical/`, `arxiv_paper2_spx_empirical.tar.gz`); automated via `sync_split_papers.py` & `verify_split_papers.py` (`0` `\resizebox`, `0` Type 3 fonts, `0%` shared figures, `0.082%` 8-gram overlap). |
| `paper/submission/` *(JCP & JEF kits)* | Turnkey Elsevier submission packages | Ready-to-upload `paper1_jcp/` and `paper2_jef/` Editorial Manager kits: 1-page Cover Letters, standalone Title Pages (MSC/JEL, CRediT, COI, Funding), `<=85`-char Highlights, double-blind PDFs (`0` leaks), ready-to-paste Elsevier AI disclosure text, and step-by-step upload checklists. |
| `citations/CITATION_AUDIT.md` | Cross-manuscript BibTeX audit | Automated audit of all `64` monograph and `141` standalone BibTeX entries (`107` unique keys; `100%` cited, `0` undefined, `0` uncited). |
| `tests/` & `.github/workflows/ci.yml` | Deterministic offline verification | `27/27` CPU unit tests covering analytic PDE/PIDE gates, Paper 1 `CV+Share` & Paper 2 spread-tempering/smile-anchoring propositions, ADI/Fourier parity, CIR martingales, Cboe/WRDS parsing, and CLI calibration, runnable locally via `bash scripts/verify_all.sh` or manually on Python 3.10 & 3.11 via `workflow_dispatch`. |

---

## Headline Results Summary

| Benchmark / Domain | Standard PINN (`B0`) | Championship **CV-RBA-PINN** | Key Gain / Takeaway |
| :--- | :--- | :--- | :--- |
| **Feller-Violated Heston (`P2`)** (`875`-pt Fourier oracle) | `5`-seed: Gamma `78.3% ± 2.0%`, Vanna `99.5%`, Vega `69.6%`; `B0-rar80`: `80.22%`; `u_phi ≡ 0`: `26.23%` | **`CV-Full+Share`** (`+2s-1`, `6` seeds `0–2, 5–7`): Price `0.023%`, **Gamma `1.70% ± 0.40%`**, **Vanna `3.95%`**, **Vega `0.98%`**, **Volga `8.22%`**, **Corner `6.63%`** (`7.15%` on `v=0`), `0.3/595` core neg. $\Gamma$; **`CV-Full`** (`n=6`): `1.84%` $\Gamma$, `14.07%` corner; matched 10-seed **`CV+Share`**: `3.78%` $\Gamma$, `10.97%` corner ($10/10$ vs. `CV-Base`, $p=0.002$) | **`46×` lower Gamma than `B0` (`15×` vs. `u_phi ≡ 0`)**; parameter-free `2s-1` cuts full-budget corner error **`2.1×`** (`14.07% → 6.63%`, `6/6`) & Volga **`43%`** (`14.41% → 8.22%`, `6/6`) |
| **Time-Dependent Heston (`TD`, 6-output `800×400` ADI)** | `5`-seed: Gamma `78.5% ± 2.0%`, Vanna `99.6%`, Vega `71.5%` | **`M3_rar_80`** (`3.55% ± 1.32%` $\Gamma$, `2.97%` Vega) & **`M3_sech_80`** (`3.81% ± 1.06%` $\Gamma$, `3.61%` Vega, `0.3` core cal. viol.) | **`22×–38×` lower Gamma error** via 65-node Chebyshev $w_{\mathrm{td}}$ |
| **Non-Affine 2D `Heston-SLV`** (`800×400` ADI, 3 seeds) | `B0_slv`: `76.8%` ($L_0=1$); `B0_slv_gen`: `79.9%` ($n=3$) | **`CV-SLV+Share`** (`+2s-1`): Price `0.022%`, **Gamma `1.60% ± 0.24%`**, **Vanna `3.50%`**, **Vega `0.84%`**, **Volga `7.44%`** (`3/3` over `CV-SLV` across all 6 outputs); **`CV-SLV`**: `2.01%` $\Gamma$, `4.27%` Vanna; **`CV-SLV-Gen`** ($L_0(0)=1$): `3.64%` $\Gamma$; **`CV-SLV-1.25`** ($L_0(0)=1.25$): **`3.36%` vs. `6.86%`** unmatched ODE ($3/3$, $p=0.0325$) | **`48×` lower Gamma than `B0_slv`**, `-44%` Volga over `CV-SLV`, and matched ODE halves Gamma when $L_0(0) \neq 1$ |
| **Nonlocal 2D `Bates SVJ` PIDE** | `B0_bates` (`3` seeds): Gamma `82.6% ± 3.1%`, Vega `76.7%` | **`CV-Bates`** (`3` seeds): Price `0.060%`, **Gamma `5.19% ± 0.69%`** (**`1.62% ± 0.38%`** active short-mat.), Vega `3.30%`, `0` core neg. $\Gamma$; `Split-GL-32` cuts raw aliasing **`285×`** | **`15.9×` lower Gamma than `B0_bates` (`6.0×` vs. Merton carrier)**; classical ADI/4D Chebyshev (`0.44%` $\Gamma$, `0.006%` price w/ CV) win fixed/affine CPU tasks |
| **Dynamic SPX Hedging (Paper 2 — JEF)** (`45k` CIR/Bates paths + `6,720` contract-days + `960` multi-day) | `B0` diverges (`$5.52` Aug-25, `$51.28` COVID-20, `26.1%` clipped) | **March 2020 (21/21)**: **`$8.07`** Std (MCS $p = 1.000$); **9 WRDS Eras**: **`$4.79`** (MCS $p = 1.000$); **Persistent Semi-Static 10d**: **`$18.47`** Net-100% CVaR (`-83.2%` turnover, `#1` overall); **Unlisted OTC**: `-50.7%` vs. flat BS | Resolves Practitioner BS paradox & beats Sticky-Moneyness in every regime ($p_{\mathrm{WCB}} \le 0.0185$) |
| **248-Day S&P 500 Calibration (Paper 2 — JEF)** (`5.43M` quotes, 2000–2026) | Legacy DE: up to `343.4 s`/day; Fast-FL: `12.2–30.3 s` (Heston), `36.5–126.8 s` (Bates) | **Label-Free 10D Heston + 13D Bates Hybrid**: matches fast exact Fourier ($p_{\mathrm{HAC}} = 0.51\text{--}0.62$) at **`4.7×–11.3×`** speedup on non-promoted dense Heston (`3.2×–16.5×` dense Bates), cuts `168`-day wall hits **`4×`** (`1.79%` vs. `7.14%`), and lowers March 2020 IV RMSE **`29.4%`** | **`248/248` (`100%`) real SPX days violate Feller**; beats `50k`-label MLPs **`4.5×–16.9×`** |

---

## Execution Playbook

### 1. Environment Setup & Full One-Command Verification
```bash
# Provision virtual environment, editable `src/` install, and verify SHA-256 manifests:
bash scripts/setup_env.sh

# Run the complete 6-stage verification gate (smoke test, SHA-256 manifest, 27/27 unit tests,
# main monograph audit, 2-paper flagship suite audit, and double-blind anonymity check):
bash scripts/verify_all.sh

# Optional: compile both flagship papers with \anonymoustrue in /tmp/ and verify zero PDF leaks:
bash scripts/check_anonymity.sh --build-blind
```

### 2. Reproducing Standalone Journal Studies & Market Calibration
```bash
# Differentiable SPX calibration on Cboe SPX/SPXW chain:
.venv/bin/python src/spx_w8.py --t1 docs/market_data/spx_cboe_2026_11_19.csv \
                               --t2 docs/market_data/spx_cboe_all20months_2026_11_19.csv --diff-cal

# Standalone journal study drivers (generate verified JSON reports & vector PDF figures):
.venv/bin/python scripts/studies/paper1_jcp_pde_study.py
.venv/bin/python scripts/studies/paper2_jef_calibration_study.py
.venv/bin/python scripts/studies/paper3_jbf_hedging_study.py
```

### 3. Syncing & Compiling Manuscripts (Monograph + 2 Flagship Papers)
```bash
# Main comprehensive monograph (kept 100% intact):
.venv/bin/python paper/sync_elsarticle.py
tectonic -X compile paper/main.tex && tectonic -X compile paper/main_elsarticle.tex
.venv/bin/python paper/verify_manuscripts.py

# Two standalone flagship papers (4 PDFs: standard + Elsevier elsarticle):
.venv/bin/python paper/papers/sync_split_papers.py
for f in paper/papers/paper*.tex; do tectonic -X compile "$f"; done
.venv/bin/python paper/papers/verify_split_papers.py
```
