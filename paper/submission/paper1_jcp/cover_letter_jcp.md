# Cover Letter — *Journal of Computational Physics*

**Date:** December 2026  
**To:** Editor-in-Chief, *Journal of Computational Physics*  
**From:** Long Chau Do (Google; The University of Texas at Austin; `dolong211098@gmail.com`) and Chau Tuan Do (Université Paris-Dauphine--PSL)  
**Manuscript Title:** *Expected-Variance Control Variates for Physics-Informed Computation of Second-Order Option Greeks under Stochastic Volatility*  
**Article Type:** Full-length Research Article  
**MSC 2020:** 65M70; 35K65; 45K05; 68T07; 91G60  

---

Dear Editor-in-Chief,

We submit the original research article *"Expected-Variance Control Variates for Physics-Informed Computation of Second-Order Option Greeks under Stochastic Volatility"* for consideration in the *Journal of Computational Physics*.

**Analytical Carrier Construction and Diagnosis.** Label-free physics-informed neural networks (PINNs) for option pricing often attain small price residuals while failing severely on second-order sensitivities: Gamma ($c_{xx} - c_x$), Vanna ($c_{xv}$), and Volga ($c_{vv}$). We diagnose the two geometric causes behind this failure and derive an exact operator-level remedy across four stochastic-volatility families. First, the expiry payoff kink $(e^x - 1)^+$ creates a singular $O(\tau^{-1/2})$ diffusive curvature spike that drives carrier-free baseline failure (`42.7%–100%` Gamma error). Second, once the kink is removed analytically, remaining error concentrates in a degenerate-variance corner layer of width $O(\kappa\theta\tau)$ and slope $O(\tau^{-1})$ along $v = 0$, governed by a universal two-group 2D boundary-layer PDE $V(z,\zeta; g_1, g_2)$ derived and verified numerically in Section 3. Subtracting the Black--Scholes price at expected integrated variance (or a truncated Merton mixture for jump-diffusions) inside the operator cancels the payoff kink, at-the-money (ATM) diffusion, mean-reversion drift, and nonlocal jump integral in closed form across constant and spectral time-dependent Heston, non-affine 2D stochastic-local volatility (SLV) with arbitrary ATM expiry leverage $L_0(\tau) > 0$, and nonlocal 2D Bates jump-diffusion PIDEs.

**Controlled Empirical Evidence and Classical Benchmarking.** Our study pairs these exact carrier constructions with multi-seed ablations, spectral diagnostics, and an equal-hardware CPU benchmark:
1. *Spectral disentangling and SLV ODE matching.* Paired Gauss--Newton / Neural Tangent Kernel spectra confirm that pure additive carrier subtraction leaves the Gram matrix identical at fixed ansatz; the `27×–56×` conditioning compression beyond the carrier-free PDE-only baseline and jump in top-50 alignment (`29.1% -> 82.4%`) come from the maturity-gated self-similar feature map enabled by smooth subtraction. On non-affine SLV with $L_0(0) = 1.25 \neq 1$, matching $L_0(0)^2$ via our auxiliary ODE cuts Gamma error in half vs. an unmatched unit-ATM carrier (`3.36%` vs. `6.86%`, `3/3` seeds, $p = 0.0325$).
2. *Variance-share coordinate across six regimes and five-arm factorial.* Because the Heston residual source carries an exact factor of $s = v\beta(\tau)/w_{\mathrm{exp}}(v,\tau)$, adding $2s - 1$ beats the no-corner baseline on `10/10` reduced-budget seeds across the corner suite (`20.3% -> 11.0%`, $r = +0.89$ interior--corner alignment), while a five-arm factorial isolates algebraic tail decay and centering from the drift-scale ray $\eta = \tanh(v/(\kappa\theta\tau + 10^{-4}))$ (its edge over $\eta$ is concentrated on seeds `0–4` and unconfirmed on fresh seeds `5–9` and matched Feller-satisfied grids). At full Residual-Adaptive Refinement (RAR)-L-BFGS budget across six paired seeds (`0–2, 5–7`), $2s - 1$ matches validation Gamma (`1.70%` vs. `1.84%`) while lowering price, Vega, Volga (`8.22%` vs. `14.41%`, `-43%`), and corner Gamma (`6.63%` vs. `14.07%`, `2.1×`) on `6/6` seeds. On 2D SLV ($L_0 \equiv 1$), adding $2s - 1$ (`CV-SLV+Share`) beats the base SLV solver (`CV-SLV`) across all six outputs on `3/3` seeds (`1.60%` Gamma, `7.44%` Volga) and removes $\eta$'s Vanna regression; 2D Bates PIDEs reach `5.19%` Gamma with zero core convexity violations.
3. *Transparent CPU classical comparison and Chebyshev gain.* On identical Apple M5 CPU hardware, Fourier-cosine (COS), cached 2D alternating-direction-implicit (ADI), and 4D Chebyshev interpolation remain more accurate and cheaper on every fixed-surface and affine parametric test. Subtracting our carrier cuts classical 4D Chebyshev median price error `31×–43×` across 20- and 100-tuple tests (leaving Gamma nearly unchanged and raising 100-tuple Volga `1.5×–2.6×`, avoidable by keeping raw Volga), delimiting high-dimensional non-affine PDE/PIDE families as the candidate regime for neural amortization.

This manuscript is original, unpublished, not under consideration elsewhere, and approved by all co-authors. A separate companion empirical manuscript on 25 years of S&P 500 calibration and dynamic hedging (WRDS OptionMetrics) is prepared independently for the *Journal of Empirical Finance* (`0%` shared figures; `0.000%` 8-gram overlap). All double-precision PyTorch solvers, reference oracles, checkpoints, and tests are archived at `https://github.com/dolong2110/CV-RBA-PINN`. The authors declare no competing interests.

Thank you for your consideration.

Sincerely,  
**Long Chau Do** (Corresponding Author), Google; The University of Texas at Austin (`dolong211098@gmail.com`)  
**Chau Tuan Do**, Université Paris-Dauphine--PSL
