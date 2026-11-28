# CV-RBA-PINN Experiment & Provenance Log

Tracks pre-training analytical gates, training checkpoints (`48` logged core runs in `runs/training_history_log.jsonl`), empirical market benchmarks, and the three standalone companion journal studies (Papers 1–3) with cryptographic SHA-256 provenance (`runs/manifest_sha256.json`).

- **Execution Hardware**: Apple Silicon macOS CPU (`torch.float64`, deterministic 6-thread CPU profiling for Pareto parity; independent subprocess pools with `OMP_NUM_THREADS=2` for multi-seed sweeps).
- **Artifact Provenance**: Every frozen 2D ADI / Fourier reference grid (`runs/ref_grids/*.npz`) and headline study report (`runs/*.json`) is SHA-256-locked in [`runs/manifest_sha256.json`](runs/manifest_sha256.json) and indexed in [`runs/results_manifest.json`](runs/results_manifest.json). Verify locally via `bash scripts/verify_all.sh`.

---

## 1. Pre-Training Verification Gates (`runs/gates_report.json` & `runs/paper1_jcp_pde_report.json`)

| Gate / Oracle Check | Operator Family | Measured Discrepancy | Status |
| :--- | :--- | :--- | :--- |
| **Gate G1** (16-GL Vectorized vs. Adaptive Scalar Fourier) | Constant Heston (`P1` / `P2`, 6 outputs) | `1.14e-12` / `2.44e-12` | PASS (`<= 1e-11`) |
| **Gate G2** (Exact Expected-Variance Cancellation) | Constant (`exp` / `v=0` / `spot`) | `3.37e-15` / `4.16e-17` / `9.84e-15` | PASS (`<= 1e-6`) |
| **Gate G2** (Spectral TD / Unit-ATM SLV / Gen-ATM SLV) | `TD` / `SLV` / `Gen-SLV (L0!=1)` | `1.43e-13` / `3.32e-15` / `1.10e-13` | PASS (`<= 1e-6`) |
| **Gate G2_bates** (Analytical Merton Carrier, `N=28`) | Nonlocal 2D Bates SVJ PIDE | `5.70e-15` (`v=0` source `= 0.0`) | PASS (`<= 1e-12`) |
| **Gate G3** (Deterministic Variance Limit `xi = 0`) | All 4 operator families | Exact `0.00e+00` | PASS (`= 0.0`) |
| **Independent Put-PDE Parity** (`M3_sech_80_put` vs. Call seeds) | Feller-violated `P2` (875 nodes) | `2.49e-4` RMSE / `1.42e-3` max | PASS (Non-tautological) |
| **6-Output 2D ADI Refinement** (`600x300` vs. `800x400`) | `TD` (`c / Gam / Vega / Vanna / Volga`) | `3.63e-6 / 5.26e-4 / 8.60e-5 / 1.21e-3 / 1.59e-3` | PASS (Converged) |

---

## 2. Standalone Journal Study Milestones

### Study 3 — Dynamic Option Hedging (*Journal of Banking & Finance*, Commit `83908b8`)
- **Script / Log**: `scripts/studies/paper3_jbf_hedging_study.py` -> `runs/paper3_jbf_hedging_report.json`
- **Scope**: `15,000`-path exact Broadie–Kaya CIR simulation + `1,200` unfiltered market-marked WRDS OptionMetrics SPX contract-days (August 2025 calm + March 2020 COVID-19 crash).
- **Key Verified Outcomes**:
  - Exact synthetic parity (`M3` `\$0.0515` vs. Exact Fourier `\$0.0509` RMSE) while standard PINN `B0` blows up (`\$5.18` Aug-25, `\$24.30` COVID-20, $p < 10^{-20}$).
  - Real-market WRDS COVID-19 crash RMSE drops to **`\$9.46`** (Skew Minimum-Variance Delta, `-27.2%` vs. Practitioner BS Delta) and **`\$10.22`** (Day-$t$ Smile-Anchored `CV-RBA` vs. Exact Fourier `\$10.97`), audited across realistic bid-ask transaction costs, multi-frequency rebalancing, CVaR/ES95 tail risk, and trading-day-clustered / block-bootstrap inference.
- **Deliverables**: `paper/papers/paper3_dynamic_hedging.{tex,pdf}`, `_elsarticle.{tex,pdf}`, `refs_paper3.bib` (`37/37`), `3` vector PDFs in `paper/papers/figs_p3/`.

### Study 2 — Amortized S&P 500 Calibration (*Journal of Empirical Finance*, Commit `8373ddc`)
- **Script / Log**: `scripts/studies/paper2_jef_calibration_study.py` -> `runs/paper2_jef_calibration_report.json`
- **Scope**: `248` real SPX trading days (`5.44M+` option quotes, 2000–2026: `78` WRDS OptionMetrics days across `9` market eras + `168`-day rolling 2024–2025 archive + live Cboe `2026-11-19` chain).
- **Key Verified Outcomes**:
  - `248/248` (`100%`) real SPX trading days violate the Feller condition ($2\kappa\theta < \xi^2$).
  - Clean `2x2` calibration shootout comparing DE+Fourier, Levenberg–Marquardt, warm-started L-BFGS, Horvath-style supervised Deep Pricing NN, and label-free 10D Heston / 13D Bates CV-RBA-PINN (`9.3x–130.1x` faster than DE+Fourier; outperforms DE+Fourier OOS on `7/9` WRDS eras including `31.57` vs. `38.63 bps` GFC and `43.72` vs. `53.46 bps` COVID), paired with Diebold–Mariano / Wilcoxon / era-clustered inference and honest `6–16`-day break-even amortization.
- **Deliverables**: `paper/papers/paper2_spx_calibration.{tex,pdf}`, `_elsarticle.{tex,pdf}`, `refs_paper2.bib` (`46/46`), `4` vector PDFs in `paper/papers/figs_p2/`.

### Study 1 — PDE/PIDE Second-Order Option Greeks (*Journal of Computational Physics*, Commit `548f16f`)
- **Script / Log**: `scripts/studies/paper1_jcp_pde_study.py` -> `runs/paper1_jcp_pde_report.json` (+ checkpoints in `runs/paper1_extra/`)
- **Scope**: Exact `256x256` Gauss–Newton / NTK conditioning, `8`-arm `x 3`-seed compute- & width-matched `4x80` shootout, `P1`/`P2`/`TD` multi-seed benchmarks, generalized non-unit-ATM 2D SLV ($L_0(\tau) \neq 1$), nonlocal 2D Bates SVJ PIDE quadrature refinement (`16-GH` / `32-GH` / `64-GH` / `Split-GL-32`), static + calendar no-arbitrage audits, and 6-thread CPU Pareto frontier ($d_{\mathrm{param}} \in \{0, \dots, 7\}$).
- **Key Verified Outcomes**:
  - Operator subtraction reduces initial residual `434x` and improves $\kappa_{1:100}$ by `336x` (init) and `119x` (trained); empirical Theorem 1 Gamma residual slope = `1.11` ($R^2 = 0.94$).
  - Adding the analytical corner-ratio coordinate $\eta = \tanh(v/(\kappa\theta\tau + 10^{-4}))$ (`M3_corner_m`, `+80` params) halves matched `4x80` Gamma error to **`2.80% ± 0.39%`** (`5.7x` smaller seed SD, `0.0` core violations, `271 s`), outperforming RBA (`5.28%`), RAD (`6.44%`), gPINN (`6.53%`), and Fourier-feature Modified-MLP (`6.93%`).
  - Full-schedule `M3_sech_80` achieves **`1.66% ± 0.10%`** Gamma on `P2`, `2.44% ± 0.27%` on `P1`, `3.81% ± 1.06%` on 6-output `TD`, `2.01% ± 0.41%` (`3.64% ± 0.96%` for $L_0(\tau) \neq 1$) on 2D SLV, and `5.19% ± 0.69%` (`1.62% ± 0.38%` active-variance short maturity) on 2D Bates PIDE with `285x` lower raw-carrier aliasing via `Split-GL-32`.
  - Honest 6-thread Pareto: cached 2D ADI + bicubic spline (`35.9 s`, `0.054%` Gamma) dominates single fixed-parameter 2D SLV ($d_{\mathrm{param}} = 0$), while amortized 7D Heston (`1,746 s`, `2.98%` OOS median Gamma) and 10D Bates (`1,591 s`, `0.38%` price) manifolds defeat exponential $8^d$ tensor-grid ADI for $d_{\mathrm{param}} \ge 2$.
- **Deliverables**: `paper/papers/paper1_pde_greeks.{tex,pdf}`, `_elsarticle.{tex,pdf}`, `refs_paper1.bib` (`46/46`), `6` vector PDFs in `paper/papers/figs_p1/`.

---

## 3. Master Training Telemetry Registry

All `48` historical single-surface and parametric training runs (exact timestamps, wall-clock seconds, post-L-BFGS weighted loss, 6-Greek RMSEs, and market `bps` fit) are logged losslessly in:
- Machine-readable JSONL: [`runs/training_history_log.jsonl`](runs/training_history_log.jsonl)
- Formatted table archive: [`paper/training_log.md`](paper/training_log.md)

---

## 4. Known Issues Resolved

| Date / Commit | Component | Diagnosis & Resolution |
| :--- | :--- | :--- |
| `2026-11-28` (`548f16f`) | `paper1_jcp_pde_study.py` | Replaced `ProcessPoolExecutor` with independent `subprocess.Popen` workers (`OMP_NUM_THREADS=2`) to avoid macOS Apple OpenMP fork deadlocks after PyTorch import. |
| `2026-11-28` (`548f16f`) | `paper1_pde_greeks.tex` | Replaced tautological algebraic put–call identity with independent Put-PDE CV-PINN solver (`M3_sech_80_put`, `2.49e-4` RMSE parity) and upgraded `TD` 2D ADI to export Vega/Volga. |
| `2026-11-28` (`v1.0.0`) | `src/spx_w8.py` | Added `"%B %d %Y"` to `_parse_dt` so comma-stripped Cboe preamble dates (e.g., `"November 18 2026"`) parse deterministically rather than falling back to file `mtime`, restoring `24/24` passing unit tests. |
