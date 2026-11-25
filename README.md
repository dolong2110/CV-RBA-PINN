# CV-RBA-PINN: Control-Variate & Boundary-Layer Physics-Informed Neural Networks for Stochastic, Stochastic-Local, and Jump-Diffusion Volatility Greeks, Hedging, and Fast SPX Calibration

[![Unit Tests](https://img.shields.io/badge/tests-24%2F24%20passing-brightgreen)](https://github.com/dolong2110/CV-RBA-PINN/tree/master/tests)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)](https://github.com/dolong2110/CV-RBA-PINN/blob/master/requirements.txt)
[![PyTorch float64](https://img.shields.io/badge/PyTorch-float64-EE4C2C)](https://github.com/dolong2110/CV-RBA-PINN/blob/master/cvpinn.py)
[![Manuscript PDFs](https://img.shields.io/badge/manuscript-PDF%20%26%20elsarticle-success)](https://github.com/dolong2110/CV-RBA-PINN/blob/master/paper/main.pdf)

This repository contains the complete PyTorch (`float64`) implementation, numerical PDE/PIDE/Fourier reference oracles, trained checkpoints (`48` logged runs), empirical calibration & hedging pipelines, and compiled Overleaf / Elsevier LaTeX manuscripts (`paper/main.pdf`, `paper/main_elsarticle.pdf`, `paper/main.tex`, `paper/main_elsarticle.tex`) for **CV-RBA-PINN**.

![CV-RBA-PINN Graphical Abstract & Multi-Resolution Architecture](paper/fig0_graphical_abstract.png)

---

## Core Architectural Idea

Standard Physics-Informed Neural Networks (`B0`) fail to recover second-order option sensitivities (**Gamma**, **Vanna**, **Volga**) under realistic Feller-violating stochastic volatility ($2\kappa\theta < \xi^2$) because of two compounding singularities:
1. **The $\tau \to 0^+$ payoff corner** $(e^x - 1)^+$, whose Dirac delta second derivative $\delta(x)$ dominates collocation gradients.
2. **The $v \to 0^+$ degenerate drift boundary** $\kappa(\theta - v)c_v$, where parabolic diffusion vanishes.

**CV-RBA-PINN** decomposes the normalized option price as:

$$c(x, v, \tau) = b\big(x, w_{\mathrm{exp}}(v, \tau)\big) + \operatorname{sech}(\alpha z)\,\tilde{u}_\theta(x, v, \tau, z), \qquad z = \frac{x}{\sqrt{w_{\mathrm{exp}}(v, \tau)}}$$

where $b(x, w_{\mathrm{exp}})$ is the analytic Black–Scholes call evaluated at exact expected integrated variance $w_{\mathrm{exp}}(v, \tau) = \theta(\tau - \beta(\tau)) + v\beta(\tau)$. Because $b(x, w_{\mathrm{exp}})$ satisfies the $\tau = 0$ kink and mean-reversion drift identically, the PDE source term $F_{\mathrm{exp}} = \rho\xi v \beta b_{xw} + \frac{1}{2}\xi^2 v \beta^2 b_{ww}$ vanishes cleanly as $v \to 0^+$ and $\xi \to 0^+$ (`Gate G2 <= 1.19e-12`, `Gate G3 == 0.0`).

---

## Headline Results Summary

| Benchmark / Domain | Standard PINN (`B0`) | Championship **CV-RBA-PINN** | Key Gain / Takeaway |
| :--- | :--- | :--- | :--- |
| **Feller-Violated Heston (`P2`)** (`875`-pt Fourier oracle) | `5`-seed: Gamma `78.3% ± 2.0%`, Vanna `99.5%`, Vega `69.6%` | **`M3_sech_80`** (`3` seeds): Price `0.03%`, **Gamma `1.66% ± 0.10%`**, **Vega `1.49% ± 0.09%`**, **Vanna `4.46% ± 0.55%`**, `0/875` core neg. $\Gamma$ on all seeds (broad plateau across $\alpha \in [0.20, 0.50]$; `M3_rar_80` 3s: `2.73% ± 0.52%`) | **`47×` lower Gamma error**, **`5.1×` lower seed SD**, **`47×` lower Vega error** |
| **Time-Dependent Heston (`T15`)** (`800×400` ADI oracle) | `5`-seed: Gamma `78.5% ± 2.0%`, Vanna `99.6%` | **`M3_rar_80`** (`3` seeds): Price `0.05%`, **Gamma `3.55% ± 1.32%`** (best `2.04%`), **Vanna `9.99% ± 2.98%`** (best `6.55%`) | **`22×–38×` lower Gamma error** via spectral Chebyshev $w_{\mathrm{exp}}$ |
| **Non-Affine 2D `Heston-SLV`** (3 seeds, `800×400` ADI oracle) | Gamma `76.8% ± 3.1%`, Vanna `99.1% ± 0.7%`, Vega `68.2% ± 8.0%` | **`M3_slv`**: Price `0.03% ± 0.01%`, **Gamma `2.01% ± 0.41%`** (best `1.63%`), **Vega `1.48% ± 0.21%`**, **Vanna `4.27% ± 1.00%`** | **`38.2×` lower 3-seed Gamma error** where no Fourier solver exists |
| **Nonlocal 2D & 13D `Bates SVJ` PIDE** (Merton carrier + 16-pt GH integral) | `B0_bates`: Gamma `79.9%` (`55.8%` `short_mod`), Vega `68.6%` | **`M3_bates`** (`3` seeds) & **`M3_param_bates_13d`**: Price **`0.06% ± 0.00%`**, **Gamma `5.19% ± 0.69%`** (**`1.62% ± 0.38%` `short_mod_var`**), **Vega `3.30% ± 0.13%`**, `0/875` core neg. $\Gamma$; `43.72 bps` COVID week OOS | **`15.4×–34.5×` lower 3-seed Greek error** + amortized 13D PIDE calibration |
| **Synthetic & Real-Market SPX Hedging** (`15k` CIR paths + `1,200` WRDS contract-days) | `B0` blows up (`$5.18` Aug-25, `$24.30` COVID-20, $p < 10^{-20}$) | **Synthetic**: `M3` `$0.0515` vs. Exact `$0.0509`; **Real WRDS**: `CV-RBA` matches Exact Fourier within `$0.13` RMSE (`$0.64` pathwise PnL tracking; `$1.74` vs `$1.61` Aug-25, $p = 0.11$) & cuts COVID RMSE to **`$9.46` (Skew MV-$\Delta$, $-27.2\%$ vs BS $\Delta$)** / **`$10.22` (Smile `CV-RBA` vs Exact `$10.97`)** | Statistically verified parity or superiority vs. Exact Fourier & `B0` on **market-marked SPX options** |
| **Live Cboe SPX / SPXW** (`2026-11-19`, `2,533` quotes, $\xi^*=1.50$) | `108.38 bps` vs. Fourier (`82.0%` $\Gamma$) | **`M3_sech_80`**: **`1.58 bps` vs. Fourier** (`7.62 bps` vs. Cboe mid, `2.01%` $\Gamma_{\text{short,mod}}$) | **`68.8×` more accurate** on `4.9×` Feller-violated SPX |
| **168-Day Rolling SPX Archive** (`4.12M` quotes, `2024–2025`) | DE+Fourier: `~6.8 hours` (`111–208 s`/day) | **`M3_param_wide`**: **`486.5 s` total (`1.49 s`/day)**, **`9.86 bps`** med IS, **`10.10 bps`** med OOS; Yen-Carry OOS **`33.16 bps`** (`17.31 bps` w/ 13D Bates vs DE `34.17 bps`) | **`57×–119×` faster**; **`168/168` days violate Feller** |
| **Quarter-Century Wharton WRDS OptionMetrics** (`2000–2025`, `9` eras, `78` days, `1.28M` rows, `113,063` OOS quotes) | DE+Fourier: up to `343.4 s`/day; `B0` `71–316 bps` on crashes | **Multi-Res `5×192` 10D Heston + 13D Bates**: **`9.3×–130.1×` faster** & **beats DE+Fourier OOS on `7/9` eras** (`31.57` vs `38.63` GFC, `19.71` vs `26.17` Volmageddon, `43.72` vs `53.46` COVID, `8.29` vs `9.04 bps` 2025) | **`248/248` (`100%`) real SPX trading days (`2000–2026`, `5.44M+` quotes) violate Feller** |

---

## Repository Structure

- **Core PDE, PIDE & Neural Solvers**:
  - `cvpinn.py`, `cvpinn_tier2.py`, `cvpinn_m3.py` — Baseline `B0`, paper base `M1`, boundary-layer `M2_zv_lw`, and multi-round `RAR-L-BFGS` + `sech` wing envelope `M3_rar_80` / `M3_sech_80`.
  - `cvpinn_td.py`, `heston_adi_2d.py` — Spectral Chebyshev time-dependent Heston solver & `800×400` Hundsdorfer–Verwer 2D ADI finite-difference oracle.
  - `cvpinn_slv.py` — Non-affine 2D Heston Stochastic-Local Volatility (`Heston-SLV`) CV-PINN & ADI oracle (`3` random seeds).
  - `cvpinn_bates.py`, `cvpinn_param_bates.py` — Nonlocal 2D and amortized `13D` Bates SVJ jump-diffusion PIDE solvers (`M3_bates`, `M3_param_bates_13d`) with Merton carrier & 16-node Gauss–Hermite integral.
  - `cvpinn_param.py`, `train_wide_spx_surrogate.py`, `run_real_data_accuracy_upgrades.py` — 8D/10D amortized & `5×192` empirical SPX manifold-guided Heston surrogates (`M3_param_plus`, `M3_param_wide`, `M3_param_crisis_v2`, `M3_param_wide_m192`, `M3_param_crisis_m192`).
- **Hedging, Calibration & Empirical SPX Pipelines**:
  - `hedging_backtest.py`, `empirical_spx_hedging.py` — Exact Broadie–Kaya CIR simulation & market-marked WRDS OptionMetrics `optionid` $\Delta$–$\Gamma$–Vega hedging backtest (including Day-$t$ Smile-Anchored `CV-RBA`).
  - `diff_calibrate.py`, `spx_w8.py` — Millisecond batched PyTorch autograd + Strong-Wolfe `L-BFGS` Heston calibrator (spread-tempered liquidity weights & $\text{bps}^2$-scaled $v_0(t)$ polishing) and Cboe / WRDS OptionMetrics chain processor.
  - `real_spx_study.py`, `wrds_optionmetrics_study.py`, `run_wrds_option2_training.py` — Live Cboe `2026-11-19` study and quarter-century (`2000–2025`, `9` eras, `78` days) Wharton WRDS OptionMetrics IvyDB US crisis/bull/bear study.
- **Manuscript, Standalone Companion Papers, Figures & Telemetry Logs**:
  - **Main Comprehensive Monograph (`paper/`)** *(kept 100% intact)*: `paper/main.tex`, `paper/main_elsarticle.tex`, `paper/main.pdf` (`38p`), `paper/main_elsarticle.pdf` (`56p`), `paper/references.bib` (`55` verified entries), `paper/sync_elsarticle.py`, `paper/verify_manuscripts.py`, and `paper/fig0..fig21*.png` (`22` publication figures).
  - **Three Standalone Companion Papers (`paper/papers/`)** *(one focused paper per core problem, each in standard LaTeX + Elsevier `elsarticle`)*:
    - **Paper 1 — PDE/PIDE Second-Order Option Greeks** (*Journal of Computational Physics* format): `paper/papers/paper1_pde_greeks.pdf` (`22p`) & `paper/papers/paper1_pde_greeks_elsarticle.pdf` (`30p`) — Operator-level expected-variance Black–Scholes & Merton carrier cancellation across constant Heston, spectral TD Heston, non-affine 2D Heston-SLV, and nonlocal 2D Bates SVJ PIDEs, Lee-moment $\operatorname{sech}(\alpha z)$ $\alpha$-sweep, multi-round RAR-L-BFGS, and classical-vs.-neural Pareto frontier.
    - **Paper 2 — Label-Free Amortized S&P 500 Calibration** (*Journal of Empirical Finance* format): `paper/papers/paper2_spx_calibration.pdf` (`18p`) & `paper/papers/paper2_spx_calibration_elsarticle.pdf` (`28p`) — 10D Heston ($4\times 128$ + $5\times 192$ Feller-violating ridge manifolds) & 13D Bates SVJ surrogates, spread-tempered $\mathrm{bps}^2$-scaled L-BFGS, boundary-triggered routing across `248` SPX trading days (`5.44M+` quotes, 2000–2026), and `6–16`-day amortization break-even economics.
    - **Paper 3 — Smile-Anchored Dynamic Option Hedging** (*Journal of Banking & Finance* format): `paper/papers/paper3_dynamic_hedging.pdf` (`14p`) & `paper/papers/paper3_dynamic_hedging_elsarticle.pdf` (`23p`) — Operator-subtracted neural `autograd` sensitivities, Smile-Anchored CV-RBA theory, `15,000`-path exact Broadie–Kaya CIR verification, and `1,200` unfiltered market-marked WRDS OptionMetrics contract-days (August 2025 calm + March 2020 COVID-19 crash) with contract-day DM, Wilcoxon, and trading-day-clustered inference.
    - Automated sync & verification: `paper/papers/sync_split_papers.py` and `paper/papers/verify_split_papers.py` (6/6 PDFs, 100% parity, 55/55 union BibTeX coverage).
  - `training_logger.py`, `paper/training_log.md`, `runs/training_history_log.jsonl` — Append-only master training telemetry registry (`48` logged checkpoints with loss trajectories, 6-Greek RMSEs, and market `bps` fit).
  - `paper/final_report_data.md`, `runs/final_report_log.json`, `runs/priority4_multiseed_and_alpha_report.json`, `runs/real_data_accuracy_upgrade_summary.json` — Master aggregated tables and JSON experiment logs (including 3-seed `M3_sech_80`, 3-seed `M3_bates`, and $\alpha \in \{0.0, 0.20, 0.35, 0.50\}$ wing-envelope sensitivity).
  - `tests/` — `24` automated unit tests covering analytic PDE/PIDE gates, 10D/13D manifold surrogate gates, Fourier/ADI parity, CIR martingale checks, and CLI calibration.

---

## Quickstart

```bash
# 1. Run the full verification & unit test suite (Gates G1-G3, ADI/Fourier parity, CLI):
.venv/bin/python -m unittest discover -s tests -v

# 2. Millisecond differentiable calibration on Cboe SPX/SPXW data:
.venv/bin/python spx_w8.py --t1 docs/market_data/spx_cboe_2026_11_19.csv \
                           --t2 docs/market_data/spx_cboe_all20months_2026_11_19.csv --diff-cal

# 3. Rebuild all master paper tables and summary logs:
.venv/bin/python paper/build_final_report_pack.py

# 4. Sync Elsevier manuscript, compile both main PDFs, and verify 100% parity & references:
.venv/bin/python paper/sync_elsarticle.py
tectonic -X compile paper/main.tex
tectonic -X compile paper/main_elsarticle.tex
.venv/bin/python paper/verify_manuscripts.py

# 5. Sync, compile, and verify all 3 standalone companion papers (6 PDFs: standard + elsarticle):
.venv/bin/python paper/papers/sync_split_papers.py
for f in paper/papers/paper*.tex; do tectonic -X compile "$f"; done
.venv/bin/python paper/papers/verify_split_papers.py
```
