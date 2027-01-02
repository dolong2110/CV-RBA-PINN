# Model & Artifact Card — CV-RBA-PINN (`v1.0.0`)

## 1. Overview
**CV-RBA-PINN** is a double-precision (`torch.float64`) PyTorch library and suite of label-free physics-informed neural PDE/PIDE solvers and amortized parametric option-pricing surrogates developed across two standalone manuscripts:
1. **Paper 1 (*Journal of Computational Physics*, target manuscript)**: Single-surface and parametric operator-level expected-variance control-variate PINNs across constant-parameter Heston, Chebyshev time-dependent Heston, non-affine 2D Heston-SLV, and nonlocal 2D Bates SVJ PIDEs.
2. **Paper 2 (*Journal of Empirical Finance*, target manuscript)**: Label-free amortized 10D Heston and 13D Bates SVJ neural calibration surrogates paired with spread-tempered two-stage hybrid calibration and *Sticky-Strike Smile-Anchored* dynamic Delta--Gamma--Vega (DGV) hedging across 25 years of S&P 500 option regimes.

---

## 2. Core Model Inventory

| Model Family | Module | Domain / Dimensions | Architecture | Training Objective | Verified Benchmark Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CV-PINN` (`CV-Full` / `CV-Full+Share` / `CV+Share`)** | `src/cvpinn_m3.py` | 3D $(x, v, \tau)$ Heston ($v \in [0, 0.5]$) | $4\times 80$ `tanh` MLP + $\tau\,\operatorname{sech}(\omega_z z)$ carrier residual ($+2s-1$ or $+\eta$) | Label-free PDE residual + RAR-L-BFGS | Single-surface Feller-violated Greeks (`CV-Full+Share` $n=6$: $1.70\%$ $\Gamma$, $3.95\%$ Vanna, $0.98\%$ Vega, $8.22\%$ Volga, $6.63\%$ corner; `CV-Full` $n=6$: $1.84\%$ $\Gamma$, $14.07\%$ corner; matched 10-seed `CV+Share`: $3.78\%$ $\Gamma$, $10.97\%$ corner; `CV+Corner`: $3.51\%$ $\Gamma$) |
| **`CV-TD` (`M3_td`)** | `src/cvpinn_td.py` | 3D $(x, v, \tau)$ Time-Dependent Heston | $4\times 80$ MLP + 65-node Chebyshev $w_{\mathrm{td}}(v,\tau)$ | Label-free TD-Heston PDE residual | Time-dependent stochastic volatility Greeks ($3.55\%$–$3.81\%$ $\Gamma$ vs. 2D ADI) |
| **`CV-SLV` (`CV-SLV` / `+Share` / `+Corner` / `-Gen` / `-1.25`)** | `src/cvpinn_slv.py` | 3D $(x, v, \tau)$ Non-Affine Heston-SLV | $4\times 80$ MLP + ATM-matched ODE leverage carrier ($+2s-1$ or $+\eta$) | Label-free non-affine 2D SLV PDE residual | Unit and non-unit ATM leverage SLV (`CV-SLV+Share`: $1.60\%$ $\Gamma$ / $3.50\%$ Vanna / $0.84\%$ Vega / $7.44\%$ Volga; $2.01\%$ / $3.64\%$ / $3.36\%$ for $L_0(0)=1.25$ vs. $800\times 400$ 2D ADI) |
| **`CV-Bates` (`M3_bates`)** | `src/cvpinn_bates.py` | 3D $(x, v, \tau)$ Nonlocal Bates SVJ | $4\times 80$ MLP + truncated Merton jump carrier + 16-GH / Split-GL-32 | Label-free nonlocal Bates PIDE residual | Nonlocal jump-diffusion Greeks ($5.19\%$ overall / $1.62\%$ active short-$\tau$ $\Gamma$) |
| **`Neural-10D` Heston Manifold** | `src/cvpinn_param.py` | 7D/10D $(x, v, \tau; \kappa, \theta, \xi, \rho)$ | Multi-resolution $4\times 128$ interior + $5\times 192$ equity-index ridge | Label-free amortized PDE residual | Differentiable SPX calibration ($1.47$–$2.68\,\mathrm{s}$/day) & Sticky-Strike Smile-Anchored DGV hedging |
| **`Bates-13D` SVJ Manifold** | `src/cvpinn_param_bates.py` | 10D/13D $(x, v, \tau; \kappa, \theta, \xi, \rho, \lambda, \mu_J, \sigma_J)$ | $5\times 160$ `tanh` MLP + Merton carrier ($N=14$) | Label-free amortized PIDE residual | Crisis jump calibration ($-29.4\%$ March 2020 IV RMSE via organic jump activation) |

---

## 3. Data Provenance & Licensing
- **Code & Synthetic Oracles**: MIT License (`LICENSE`). Reference grids (`runs/ref_grids/*.npz`) and headline JSON reports are cryptographically verified via `runs/manifest_sha256.json` (`23/23` SHA-256 checksums checked by `.venv/bin/python scripts/versioning.py verify-manifest`).
- **Empirical Market Data (Paper 2)**: Historical S&P 500 index option chains (`2000–2025`, 9 market regimes) were obtained from **Wharton Research Data Services (WRDS) OptionMetrics IvyDB US** under institutional license and are **not redistributed** in this repository. Publicly accessible Cboe quote snapshots and exact filter/cleaning definitions are documented in `src/spx_w8.py` and `scripts/studies/` to enable full replication by licensed WRDS subscribers.

---

## 4. Intended Use vs. Out-of-Scope Regimes
### Intended Use
- Academic research and benchmarking of label-free PDE/PIDE neural solvers for second-order option sensitivities.
- Amortized multi-book or intraday Heston/Bates calibration (amortization break-even: `226–243` calibrations vs. fast vectorized Fourier) and smile-anchored DGV sensitivity export on European equity-index options ($\tau \ge 5$ calendar days).

### Out-of-Scope / Known Limitations
1. **Single Fixed-Parameter Affine or 2D SLV Surfaces**: Classical Fourier quadrature (affine Heston/Bates), cached 2D ADI + bicubic spline (`35.9 s`, `~0.13%` Gamma), and equal-box carrier-subtracted 4D Chebyshev interpolation (`156 s`, `0.44%` Gamma) dominate single-instance or fixed-grid affine solves (documented transparently in Paper 1 Section 7).
2. **Ultra-Short 0DTE Contracts ($\tau < 0.02$) and Extreme Degenerate Corner $(v = 0, \tau = 0.005)$**: Empirical panels exclude $\tau < 5$ calendar days, and corner Gamma errors remain `6.63%` (`CV-Full+Share` $n=6$, `7.15%` on $v=0$), `10.97%` (matched 10-seed `CV+Share`, `11.97%` on $v=0$), and `14.07%` (`CV-Full` $n=6$, `15.51%` on $v=0$).
3. **American Early-Exercise & Multi-Factor Rough Volatility**: Forward-normalized $(K, r, q)$-free carriers and linear put--call parity apply strictly to European options under single-factor CIR variance (plus Merton jumps).
4. **Live Trading Disclaimer**: This software is provided strictly for scientific research and education; it is not financial advice or a production execution system.

---

## 5. Hardware & Reproducibility Verification
- **Reference Hardware**: Apple Silicon (Apple M5 CPU, `torch.float64`, deterministic seeding).
- **One-Command Verification**:
  ```bash
  ./reproduce.sh --quick
  ```
  Verifies all 17 `src/` modules, analytic Gates `G2`/`G3`, `23/23` SHA-256 frozen artifact checksums, `27/27` offline CPU unit tests, manuscript parity (`4/4` flagship PDFs + monograph, `0` `\resizebox`, `0` Type 3 bitmap fonts), and double-blind hygiene.
