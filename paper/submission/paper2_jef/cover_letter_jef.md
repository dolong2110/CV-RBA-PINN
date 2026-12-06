# Cover Letter — *Journal of Empirical Finance*

**Date:** December 2026  
**To:** Editors, *Journal of Empirical Finance*  
**From:** Long Chau Do (Independent Researcher, United States; `dolong211098@gmail.com`)  
**Manuscript Title:** *Label-Free Amortized Control-Variate Neural Calibration and Sticky-Strike Smile-Anchored Dynamic Hedging Across Twenty-Five Years of S&P 500 Option Regimes*  
**Article Type:** Full-length Research Article  
**JEL Classification:** G12; G13; C45; C58  

---

Dear Editors,

I am pleased to submit the original empirical research article entitled *"Label-Free Amortized Control-Variate Neural Calibration and Sticky-Strike Smile-Anchored Dynamic Hedging Across Twenty-Five Years of S&P 500 Option Regimes"* for consideration for publication in the *Journal of Empirical Finance*.

**Empirical Motivation and Unified Contribution.** Institutional equity-index derivatives desks face two tightly coupled empirical challenges: calibrating stochastic-volatility (Heston) and jump-diffusion (Bates SVJ) models rapidly across dense S&P 500 option chains over changing market regimes, and exporting smooth, sign-accurate second-order sensitivities (Gamma, Vega, Vanna) for multi-instrument Delta--Gamma--Vega (DGV) hedging without weight explosions or static-smile mismatch. Across 248 S&P 500 trading days spanning 2000--2026 ($5{,}426{,}707$ raw WRDS OptionMetrics IvyDB US and Cboe quotes), we find that $248/248$ ($100\%$) of real S&P 500 surfaces violate the Feller boundary ($2\kappa\theta < \xi^2$), typically by factors of $4\times$--$7\times$. We develop a unified empirical framework pairing label-free amortized Control-Variate PINN (`CV-PINN`) surrogates (10D Heston and 13D Bates SVJ) with spread-tempered two-stage hybrid calibration and *Sticky-Strike Smile-Anchored* dynamic DGV hedging.

**Key Empirical Findings.**
1. *Calibration Conditioning and Confound-Free Attribution:* Against matched $50{,}000$-label supervised MLPs of identical parameter count ($51{,}073$), label-free PDE training cuts zero-shot price error $4.5\times$--$10.2\times$ and Vega error $5.0\times$--$16.9\times$ using zero offline labels. Across nine WRDS historical eras ($113{,}063$ OOS quotes) plus August 2024 Yen-carry unwind, a confound-free $2\times 2$ factorial evaluated with Newey--West HAC Diebold--Mariano, Rademacher Wild Cluster Bootstrap, and Giacomini--White tests isolates weighting from optimization: spread-tempered liquidity weighting drives the primary OOS lift ($t_{\mathrm{HAC}} = -2.34$, $p_{\mathrm{WCB}} = 0.001$, $p_{\mathrm{GW}} = 0.00015$), while neural autograd and two-stage hybrid polishing match fast precomputed-phase exact Fourier accuracy ($p_{\mathrm{HAC}} = 0.51\text{--}0.62$) at $2.6\times$--$11.3\times$ higher speed on dense Heston chains ($1.47\text{--}2.68\,\mathrm{s}$/day), cut box-wall hits $4\times$ over a continuous $168$-day panel, and reduce March 2020 COVID-19 implied-volatility RMSE by $29.4\%$ ($5.68 \to 4.01$ vol pts) via organic 13D Bates jump activation.
2. *Local-PnL Decomposition and Multi-Regime Dynamic Hedging:* We prove a local-PnL variance decomposition explaining why *Sticky-Strike* carrier anchoring eliminates static smile bias without *Sticky-Moneyness* skew double-counting ($\psi = 0$) while preserving PDE-learned stochastic-volatility Vega and Vanna. Across $30{,}000$ controlled CIR/Bates paths and $6{,}720$ unified-forward S&P 500 contract-days—spanning all $21/21$ March 2020 crash transitions, all nine WRDS eras, $960$ multi-day ($5$-day and $10$-day) self-financing cumulative trajectories, transaction-cost frontiers, and held-out unlisted OTC strikes—Sticky-Strike Smile-Anchored `CV-PINN` outperforms Sticky-Moneyness in every regime ($p_{\mathrm{WCB}} \le 0.0185$) with $0.0\%$ weight clipping, ranks first in March 2020 (\$8.07 Std, MCS $p = 1.000$), across nine WRDS eras (\$4.79, MCS $p = 1.000$), and over $5$-day (\$4.57) and $10$-day (\$6.70) cumulative rebalancing, and lowers unlisted OTC strike hedging Std by $50.7\%$ relative to flat-IV Black--Scholes.

**Fit, Double-Anonymized Compliance, and Companion Disclosure.** Because this study delivers a 25-year empirical asset-pricing and risk-management investigation on WRDS OptionMetrics S&P 500 chains with rigorous econometric testing (HAC DM, WCB, Giacomini--White, Model Confidence Sets), transaction-cost break-evens, and an actionable practitioner selection guide, it fits squarely within the scope of the *Journal of Empirical Finance*. I confirm that the manuscript is original, has not been published previously, and is not under consideration elsewhere. In full compliance with the journal's double-anonymized review policy, all author details, acknowledgments, and repository URLs have been separated onto the dedicated Title Page and scrubbed from the anonymized manuscript PDF and metadata. For editorial transparency, a separate companion methods paper addressing single-surface PDE/PIDE regularity, NTK conditioning, and classical ADI/Chebyshev benchmarks is being prepared for the *Journal of Computational Physics*; the two manuscripts share zero figures (`0%`) and have programmatically audited 8-gram prose overlap of `0.451%`. Historical S&P 500 option panels were accessed from WRDS OptionMetrics IvyDB US under institutional license, and all double-precision code and verification scripts are archived at `https://github.com/dolong2110/CV-RBA-PINN` (redacted in the anonymized manuscript). The author declares no competing financial or personal interests.

Thank you for your time and consideration.

Sincerely,  
**Long Chau Do**  
Independent Researcher, United States  
Email: `dolong211098@gmail.com`
