"""paper2_jef_calibration_study.py - Comprehensive JEF Empirical Calibration & Econometric Suite.

Executes all clean, confound-free empirical and methodological studies for Paper 2
(Journal of Empirical Finance) without touching any existing runs/*.json used by paper/main.tex:

  Stage 1: Complete Data & Filter Attrition Audit across all 248 trading days (5.44M+ raw rows:
           9 WRDS OptionMetrics IvyDB US panels 2000-2025, 168-day continuous SPX/SPXW archive
           2024-2025, Cboe DataShop Aug 2023, Live Cboe Nov 2026).
  Stage 2: Clean 2x2 Factorial ({Fast Precomputed-Phase Fourier L-BFGS-B, Label-Free Neural
           Autograd} x {Untempered s_j^-2, Spread-Tempered 0.5*w_tilde + 0.5}) on IDENTICAL
           quote sets and IDENTICAL parameter boxes across all 9 WRDS eras + Yen-Carry (2024-08-05->06),
           plus Global DE (Tempered & Untempered), 2-Stage Hybrid (Neural -> 5 Exact Fourier L-BFGS-B
           polish steps), and Pure-Surrogate / Hybrid / Classical 13D Bates SVJ — eliminating the
           hardcoded "Volmageddon" override and untimed exact-Fourier Bates guard.
  Stage 3: Compute-Matched Supervised Neural Surrogate Baseline (Sup-Raw-MLP & Sup-CV-MLP trained
           on 50,000 exact Fourier prices) vs. Label-Free CV-RBA-PINN (M3_param_wide), logging exact
           label-generation + training wall-clock cost, price/Greek accuracy, and empirical WRDS fit.
  Stage 4: Mandatory JEF Econometric & Microstructure Diagnostics across all 9 WRDS eras, 168-day
           continuous archive (multi-horizon OOS decay h=1,5,10,20 trading days; parameter turnover,
           AR(1), box-wall hit rates; Warm-Started Fast-Fourier-LBFGS vs Pure Neural vs Hybrid),
           March 2020 (22d) & August 2025 (21d) full continuous months (including daily 13D Bates
           jump activation), Bakshi-Cao-Chen (1997) 3x3 Moneyness x Maturity buckets, Black-Scholes
           IV RMSE (vol pts), % inside [Bid, Ask], RMSE/half-spread (for BOTH standalone neural
           surrogate prices and Fourier-evaluated parameters), plus day-clustered Newey-West HAC
           Diebold-Mariano, Giacomini-White (2006) CPA Wald, and Wild Cluster Bootstrap tests.
  Stage 5: Live Cboe SPX/SPXW Nov 2026 Cross-Maturity & Full-Chain Evaluation with the actual
           multi-resolution suite (removing the narrow-box xi<=0.80 strawman).
  Stage 6: 4 Dedicated Publication-Grade Vector PDF Figures under paper/papers/figs_p2/.
"""
from __future__ import annotations

import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)


from collections import defaultdict
import csv
import glob
import json
import math
import os
import pickle
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize, minimize_scalar
from scipy.special import erf
from scipy.stats import chi2, norm, t as student_t
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(6)

import cvpinn
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_param_bates as cpb
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_grid_vec as hgv
import heston_ref as hr
import run_real_data_accuracy_upgrades as rda
import run_wrds_option2_training as opt2
import spx_w8
import wrds_optionmetrics_study as wbase

OUT_JSON = os.path.join("runs", "paper2_jef_calibration_report.json")
FIG_DIR = os.path.join("paper", "papers", "figs_p2")
CACHE_PKL = "/tmp/paper2_jef_cache.pkl"
CSV_168_DIR = os.path.join("docs", "market_data", "spx_168days_2024_2025_csv")
CBOE_LIVE_CSV = os.path.join("docs", "market_data", "spx_cboe_2026_11_19.csv")
DATASHOP_CSV = os.path.join("docs", "market_data", "spx_cboe_datashop_2023_08_25.csv")

# Publication matplotlib styling (clean vector PDFs)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ==============================================================================
# 1. Fast Exact Precomputed-Phase Fourier Engine & Vectorized BS IV Inverter
# ==============================================================================

def _make_gl_chunk(u_start: float, width: float, n_panels: int) -> tuple[np.ndarray, np.ndarray]:
    starts = u_start + np.arange(n_panels, dtype=np.float64) * width
    u_nodes = (starts[:, None] + 0.5 * width * (hgv.GLX[None, :] + 1.0)).ravel()
    w_nodes = (0.5 * width * np.broadcast_to(hgv.GLW[None, :], (n_panels, len(hgv.GLW)))).ravel()
    return u_nodes, w_nodes


class FastFourierSurface:
    """Precomputes chunked cos/sin phase matrices once per quote surface for <1e-11 exact Heston/Bates pricing."""

    def __init__(self, quotes: list[tuple[float, float, float, float]], tol: float = 1e-11):
        self.tol = tol
        by_tau: dict[float, list[tuple[float, float, float]]] = {}
        for tau, x, cm, spr in quotes:
            by_tau.setdefault(float(tau), []).append((float(x), float(cm), float(spr)))
        self.slices = []
        ys, sprs, xs_all, taus_all = [], [], [], []
        for tau in sorted(by_tau):
            arr = by_tau[tau]
            xs = np.array([a[0] for a in arr], dtype=np.float64)
            max_x = max(float(np.max(np.abs(xs))), 1e-3)
            # 16-node GL resolves up to ~6 radians per panel to 1e-14 accuracy
            wide = min(4.0, 4.5 / max(max_x, 0.25))
            p_near = min(0.5, wide)
            n_near = int(math.ceil(4.0 / p_near))

            # Precompute adaptive chunks up to u ~ 650 (chunk 0 covers [0, ~68], rarely need >2 chunks)
            chunks = []
            u0, w0 = _make_gl_chunk(0.0, p_near, n_near)
            n_first_w = max(8, int(math.ceil(60.0 / wide)))
            u1, w1 = _make_gl_chunk(n_near * p_near, wide, n_first_w)
            u_c0 = np.concatenate([u0, u1])
            w_c0 = np.concatenate([w0, w1])
            u_cur = n_near * p_near + n_first_w * wide
            chunk_specs = [(u_c0, w_c0)]
            n_per_chunk = max(8, int(math.ceil(80.0 / wide)))
            for _ in range(7):  # up to u ~ 628
                uc, wc = _make_gl_chunk(u_cur, wide, n_per_chunk)
                chunk_specs.append((uc, wc))
                u_cur += n_per_chunk * wide

            for uc, wc in chunk_specs:
                z_cf = uc - 0.5j
                w_over_den = wc / (uc * uc + 0.25)
                ux = np.outer(uc, xs)
                chunks.append({
                    "u_nodes": uc,
                    "w_over_den": w_over_den,
                    "z_cf": z_cf,
                    "z2_iz": z_cf * z_cf + 1j * z_cf,
                    "z2": z_cf * z_cf,
                    "cos_w": np.cos(ux) * w_over_den[:, None],
                    "sin_w": np.sin(ux) * w_over_den[:, None],
                })

            self.slices.append({
                "tau": tau,
                "xs": xs,
                "wide": wide,
                "u_pre_end": u_cur,
                "exp_x": np.exp(xs),
                "exp_half_x_over_pi": np.exp(0.5 * xs) / math.pi,
                "chunks": chunks,
            })
            ys.extend(a[1] for a in arr)
            sprs.extend(a[2] for a in arr)
            xs_all.append(xs)
            taus_all.append(np.full(len(xs), tau, dtype=np.float64))
        self.y_mkt = np.array(ys, dtype=np.float64)
        self.sprs = np.array(sprs, dtype=np.float64)
        self.xs = np.concatenate(xs_all)
        self.taus = np.concatenate(taus_all)
        self.slice_data = [(sl["tau"], sl["xs"]) for sl in self.slices]
        # Untempered and spread-tempered weights aligned with grouped order
        w_u = 1.0 / np.maximum(self.sprs, 1e-4) ** 2
        self.w_untemp = w_u / max(float(np.mean(w_u)), 1e-30)
        floor_s = max(0.35 * float(np.median(self.sprs)), 5e-4)
        w_sp = 1.0 / np.maximum(self.sprs, floor_s) ** 2
        w_sp = w_sp / max(float(np.mean(w_sp)), 1e-30)
        w_b = 0.5 * w_sp + 0.5
        self.w_temp = w_b / float(np.mean(w_b))

    def prices_heston(self, v0: float, kappa: float, theta: float, xi: float, rho: float) -> np.ndarray:
        out = []
        xi2 = xi * xi
        k_th_over_xi2 = (kappa * theta) / max(xi2, 1e-16)
        inv_xi2 = 1.0 / max(xi2, 1e-16)
        tol = self.tol
        for sl in self.slices:
            tau = sl["tau"]
            xs = sl["xs"]
            integ = np.zeros(len(xs), dtype=np.float64)
            converged = False
            for ch in sl["chunks"]:
                z_cf = ch["z_cf"]
                a = kappa - 1j * rho * xi * z_cf
                d = np.sqrt(a * a + xi2 * ch["z2_iz"])
                g = (a - d) / (a + d)
                e = np.exp(-d * tau)
                big_b = (a - d) * inv_xi2 * (1.0 - e) / (1.0 - g * e)
                big_a = k_th_over_xi2 * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
                cf = np.exp(big_a + big_b * v0)
                cf_r = np.where(np.abs(cf.real) < 1e-200, 0.0, cf.real)
                cf_i = np.where(np.abs(cf.imag) < 1e-200, 0.0, cf.imag)
                with np.errstate(all="ignore"):
                    integ += cf_r @ ch["cos_w"] - cf_i @ ch["sin_w"]
                u_tail = ch["u_nodes"][-16:]
                if float(np.max(np.abs(cf[-16:]) / (u_tail * u_tail + 0.25))) < tol:
                    converged = True
                    break
            # Rare extreme low-(v0,tau) tail continuation beyond precomputed u_pre_end
            if not converged:
                u_cur = sl["u_pre_end"]
                wide = sl["wide"]
                while u_cur < 2e4:
                    uc, wc = _make_gl_chunk(u_cur, wide, 32)
                    u_cur += 32 * wide
                    z_cf = uc - 0.5j
                    a = kappa - 1j * rho * xi * z_cf
                    d = np.sqrt(a * a + xi2 * (z_cf * z_cf + 1j * z_cf))
                    g = (a - d) / (a + d)
                    e = np.exp(-d * tau)
                    big_b = (a - d) * inv_xi2 * (1.0 - e) / (1.0 - g * e)
                    big_a = k_th_over_xi2 * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
                    cf = np.exp(big_a + big_b * v0)
                    w_den = wc / (uc * uc + 0.25)
                    ux = np.outer(uc, xs)
                    with np.errstate(all="ignore"):
                        integ += (cf.real * w_den) @ np.cos(ux) - (cf.imag * w_den) @ np.sin(ux)
                    if float(np.max(np.abs(cf[-16:]) / (uc[-16:] ** 2 + 0.25))) < tol:
                        break
            out.append(sl["exp_x"] - sl["exp_half_x_over_pi"] * integ)
        return np.concatenate(out)

    def prices_bates(self, v0: float, kappa: float, theta: float, xi: float, rho: float,
                     lam: float, mu_j: float, sig_j: float) -> np.ndarray:
        out = []
        xi2 = xi * xi
        k_th_over_xi2 = (kappa * theta) / max(xi2, 1e-16)
        inv_xi2 = 1.0 / max(xi2, 1e-16)
        k_bar = math.exp(mu_j + 0.5 * sig_j * sig_j) - 1.0
        sj2 = sig_j * sig_j
        tol = self.tol
        for sl in self.slices:
            tau = sl["tau"]
            xs = sl["xs"]
            integ = np.zeros(len(xs), dtype=np.float64)
            converged = False
            for ch in sl["chunks"]:
                z_cf = ch["z_cf"]
                a = kappa - 1j * rho * xi * z_cf
                d = np.sqrt(a * a + xi2 * ch["z2_iz"])
                g = (a - d) / (a + d)
                e = np.exp(-d * tau)
                big_b = (a - d) * inv_xi2 * (1.0 - e) / (1.0 - g * e)
                big_a = k_th_over_xi2 * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
                jump_cf = lam * tau * (np.exp(1j * z_cf * mu_j - 0.5 * sj2 * ch["z2"]) - 1.0 - 1j * z_cf * k_bar)
                cf = np.exp(big_a + jump_cf + big_b * v0)
                cf_r = np.where(np.abs(cf.real) < 1e-200, 0.0, cf.real)
                cf_i = np.where(np.abs(cf.imag) < 1e-200, 0.0, cf.imag)
                with np.errstate(all="ignore"):
                    integ += cf_r @ ch["cos_w"] - cf_i @ ch["sin_w"]
                u_tail = ch["u_nodes"][-16:]
                if float(np.max(np.abs(cf[-16:]) / (u_tail * u_tail + 0.25))) < tol:
                    converged = True
                    break
            if not converged:
                u_cur = sl["u_pre_end"]
                wide = sl["wide"]
                while u_cur < 2e4:
                    uc, wc = _make_gl_chunk(u_cur, wide, 32)
                    u_cur += 32 * wide
                    z_cf = uc - 0.5j
                    a = kappa - 1j * rho * xi * z_cf
                    d = np.sqrt(a * a + xi2 * (z_cf * z_cf + 1j * z_cf))
                    g = (a - d) / (a + d)
                    e = np.exp(-d * tau)
                    big_b = (a - d) * inv_xi2 * (1.0 - e) / (1.0 - g * e)
                    big_a = k_th_over_xi2 * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
                    jump_cf = lam * tau * (np.exp(1j * z_cf * mu_j - 0.5 * sj2 * (z_cf * z_cf)) - 1.0 - 1j * z_cf * k_bar)
                    cf = np.exp(big_a + jump_cf + big_b * v0)
                    w_den = wc / (uc * uc + 0.25)
                    ux = np.outer(uc, xs)
                    with np.errstate(all="ignore"):
                        integ += (cf.real * w_den) @ np.cos(ux) - (cf.imag * w_den) @ np.sin(ux)
                    if float(np.max(np.abs(cf[-16:]) / (uc[-16:] ** 2 + 0.25))) < tol:
                        break
            out.append(sl["exp_x"] - sl["exp_half_x_over_pi"] * integ)
        return np.concatenate(out)


def invert_bs_iv_vec(c_norm: np.ndarray, xs: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Vectorized Newton-Raphson inversion of normalized call c = b(x, sigma^2*tau) to BS IV."""
    c_arr = np.asarray(c_norm, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    t_arr = np.asarray(taus, dtype=np.float64)
    intr = np.maximum(np.exp(x_arr) - 1.0, 0.0)
    upper = np.exp(x_arr)
    valid = np.isfinite(c_arr) & (c_arr > intr + 1e-10) & (c_arr < upper - 1e-10) & (t_arr > 0.0)
    iv = np.full_like(c_arr, np.nan)
    if not np.any(valid):
        return iv

    cv = c_arr[valid]
    xv = x_arr[valid]
    tv = t_arr[valid]
    sqrt_t = np.sqrt(tv)
    # Brenner-Subrahmanyam + wing-aware initial guess
    sig = np.clip((cv - intr[valid]) * math.sqrt(2.0 * math.pi) / sqrt_t, 0.05, 1.80)
    lo = np.full_like(sig, 1e-4)
    hi = np.full_like(sig, 4.50)

    inv_s2 = 1.0 / math.sqrt(2.0)
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
    ex_v = np.exp(xv)
    for _ in range(18):
        s_t = sig * sqrt_t
        d1 = xv / s_t + 0.5 * s_t
        d2 = d1 - s_t
        nd1 = 0.5 * (1.0 + erf(d1 * inv_s2))
        nd2 = 0.5 * (1.0 + erf(d2 * inv_s2))
        price = ex_v * nd1 - nd2
        diff = price - cv
        lo = np.where(diff < 0.0, np.maximum(lo, sig), lo)
        hi = np.where(diff > 0.0, np.minimum(hi, sig), hi)
        vega = np.exp(-0.5 * d2 * d2) * inv_s2pi * sqrt_t
        step = np.where(vega > 1e-12, diff / np.maximum(vega, 1e-12), 0.0)
        cand = sig - step
        use_nr = (vega > 1e-12) & (cand > lo) & (cand < hi)
        sig = np.where(use_nr, cand, 0.5 * (lo + hi))
        if np.max(np.abs(diff)) < 1e-11:
            break
    # Final accuracy filter
    s_t = sig * sqrt_t
    d1 = xv / s_t + 0.5 * s_t
    d2 = d1 - s_t
    price = ex_v * (0.5 * (1.0 + erf(d1 * inv_s2))) - (0.5 * (1.0 + erf(d2 * inv_s2)))
    ok = np.abs(price - cv) < 1e-5
    out_v = np.where(ok, sig, np.nan)
    iv[valid] = out_v
    return iv


def compute_surface_metrics(pred: np.ndarray, ff: FastFourierSurface, iv_mkt: np.ndarray | None = None) -> dict[str, Any]:
    """Computes normalized price RMSE (bps), BS IV RMSE (vol pts, |x|<=0.35), and bid-ask spread stats."""
    err = pred - ff.y_mkt
    rmse_bps = float(np.sqrt(np.mean(err * err)) * 1e4)
    mae_bps = float(np.mean(np.abs(err)) * 1e4)
    half_spr = 0.5 * np.maximum(ff.sprs, 1e-12)
    inside_ba_pct = float(100.0 * np.mean(np.abs(err) <= half_spr))
    mean_err_over_hs = float(np.mean(np.abs(err) / half_spr))
    rmse_over_mean_hs = float(np.sqrt(np.mean(err * err)) / max(float(np.mean(half_spr)), 1e-12))

    # Core liquid smile BS IV RMSE (|x| <= 0.35)
    core = np.abs(ff.xs) <= 0.35
    if iv_mkt is None:
        iv_mkt = invert_bs_iv_vec(ff.y_mkt, ff.xs, ff.taus)
    iv_pred = invert_bs_iv_vec(pred, ff.xs, ff.taus)
    ok_iv = core & np.isfinite(iv_mkt) & np.isfinite(iv_pred)
    iv_rmse_vp = float(np.sqrt(np.mean((iv_pred[ok_iv] - iv_mkt[ok_iv]) ** 2)) * 100.0) if np.any(ok_iv) else float("nan")
    iv_mae_vp = float(np.mean(np.abs(iv_pred[ok_iv] - iv_mkt[ok_iv])) * 100.0) if np.any(ok_iv) else float("nan")
    return {
        "n_quotes": int(len(err)),
        "n_iv_core": int(np.sum(ok_iv)),
        "rmse_bps": round(rmse_bps, 2),
        "mae_bps": round(mae_bps, 2),
        "iv_rmse_volpts": round(iv_rmse_vp, 3),
        "iv_mae_volpts": round(iv_mae_vp, 3),
        "inside_ba_pct": round(inside_ba_pct, 2),
        "mean_abs_over_halfspread": round(mean_err_over_hs, 3),
        "rmse_over_mean_halfspread": round(rmse_over_mean_hs, 3),
    }


def eval_surrogate_on_ff(p_fn, ff: FastFourierSurface, params: dict[str, float], is_bates: bool = False) -> np.ndarray:
    """Evaluates a 10D Heston or 13D Bates neural surrogate on ff's exact quote ordering."""
    xs_t = torch.tensor(np.clip(ff.xs, -2.49, 2.49), dtype=torch.float64)
    ts_t = torch.tensor(ff.taus, dtype=torch.float64)
    vv_t = torch.full_like(xs_t, float(params["v0"]))
    kp_t = torch.full_like(xs_t, float(params["kappa"]))
    th_t = torch.full_like(xs_t, float(params["theta"]))
    xi_t = torch.full_like(xs_t, float(params["xi"]))
    rh_t = torch.full_like(xs_t, float(params["rho"]))
    with torch.no_grad():
        if is_bates:
            lm_t = torch.full_like(xs_t, float(params["lam"]))
            mj_t = torch.full_like(xs_t, float(params["mu_j"]))
            sj_t = torch.full_like(xs_t, float(params["sig_j"]))
            out = p_fn(xs_t, vv_t, ts_t, kp_t, th_t, xi_t, rh_t, lm_t, mj_t, sj_t).numpy()
        else:
            out = p_fn(xs_t, vv_t, ts_t, kp_t, th_t, xi_t, rh_t).numpy()
    return out


# ==============================================================================
# 2. Econometric Testing Suite (Newey-West HAC DM, Giacomini-White CPA, WCB)
# ==============================================================================

def newey_west_dm(loss_a: np.ndarray, loss_b: np.ndarray, lag: int | None = None) -> dict[str, float]:
    """Newey-West (1987) HAC Diebold-Mariano test for d_t = loss_a - loss_b (t < 0 favors A)."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    if n < 3:
        return {"n": int(n), "mean_diff": float(np.mean(d)) if n else 0.0, "t_hac": 0.0, "p_hac": 1.0, "lag": 0}
    d_bar = float(np.mean(d))
    u = d - d_bar
    if lag is None:
        lag = max(1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    lag = min(lag, n - 2)
    gamma0 = float(np.dot(u, u) / n)
    s_hat = gamma0
    for k in range(1, lag + 1):
        w_k = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(u[k:], u[:-k]) / n)
        s_hat += 2.0 * w_k * gamma_k
    se = math.sqrt(max(s_hat, 1e-30) / n)
    t_stat = d_bar / se if se > 1e-30 else 0.0
    p_val = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=max(n - 1, 1))))
    return {"n": int(n), "mean_diff": d_bar, "t_hac": round(t_stat, 3), "p_hac": round(p_val, 5), "lag": int(lag)}


def wild_cluster_bootstrap_p(loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> float:
    """Rademacher wild cluster bootstrap p-value on daily/slice-level loss differentials."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    if n < 3:
        return 1.0
    d_bar = float(np.mean(d))
    s_obs = float(np.std(d, ddof=1))
    if s_obs < 1e-30:
        return 1.0
    t_obs = abs(d_bar / (s_obs / math.sqrt(n)))
    centered = d - d_bar
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    draws = signs * centered[None, :]
    means = draws.mean(axis=1)
    stds = draws.std(axis=1, ddof=1)
    t_boot = np.abs(means / np.maximum(stds / math.sqrt(n), 1e-30))
    return round(float((1 + np.sum(t_boot >= t_obs)) / (n_boot + 1)), 5)


def giacomini_white_cpa(loss_a: np.ndarray, loss_b: np.ndarray, state_z: np.ndarray, lag: int = 4) -> dict[str, float]:
    """Giacomini & White (2006) Conditional Predictive Ability Wald test with h_t = [1, z_t]'."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    z = np.asarray(state_z, dtype=np.float64)
    n = len(d)
    if n < 10 or np.std(z) < 1e-12:
        return {"n": int(n), "wald": 0.0, "df": 2, "p_gw": 1.0, "beta_const": 0.0, "beta_state": 0.0}
    z_std = (z - np.mean(z)) / np.std(z)
    h = np.column_stack([np.ones(n), z_std])  # (n, 2)
    z_mat = h * d[:, None]                    # (n, 2)
    z_bar = z_mat.mean(axis=0)
    u = z_mat - z_bar[None, :]
    L = min(lag, max(1, n // 4))
    omega = (u.T @ u) / n
    for k in range(1, L + 1):
        wk = 1.0 - k / (L + 1.0)
        gk = (u[k:].T @ u[:-k]) / n
        omega = omega + wk * (gk + gk.T)
    omega = omega + 1e-18 * np.eye(2)
    wald = float(n * (z_bar @ np.linalg.solve(omega, z_bar)))
    p_gw = float(1.0 - chi2.cdf(max(wald, 0.0), df=2))
    # Also OLS regression of d_t on [1, z_std] for directional interpretation (beta_state < 0 => A gains more in high vol)
    coef, *_ = np.linalg.lstsq(h, d, rcond=None)
    return {
        "n": int(n),
        "wald": round(wald, 3),
        "df": 2,
        "p_gw": round(p_gw, 5),
        "beta_const": float(coef[0]),
        "beta_state": float(coef[1]),
    }


def slice_clustered_dm(err_a: np.ndarray, err_b: np.ndarray, taus: np.ndarray) -> dict[str, Any]:
    """Expiry-slice-clustered DM test within a multi-day era (accounts for cross-strike dependence)."""
    by_t: dict[float, list[int]] = defaultdict(list)
    for idx, t in enumerate(taus):
        by_t[round(float(t), 6)].append(idx)
    la, lb = [], []
    for t_k in sorted(by_t):
        idxs = by_t[t_k]
        la.append(float(np.mean(err_a[idxs] ** 2)))
        lb.append(float(np.mean(err_b[idxs] ** 2)))
    la_arr, lb_arr = np.array(la), np.array(lb)
    dm = newey_west_dm(la_arr, lb_arr, lag=1)
    p_wcb = wild_cluster_bootstrap_p(la_arr, lb_arr, n_boot=2000, seed=101)
    return {"n_slices": int(len(la)), "t_slice_hac": dm["t_hac"], "p_slice_hac": dm["p_hac"], "p_slice_wcb": p_wcb}


# ==============================================================================
# 3. Unified Calibrators (Identical Box, Weighting Toggle, Clean Hybrid & Bates)
# ==============================================================================

def _bs_warm_estimates(quotes: list[tuple[float, float, float, float]]) -> tuple[float, float]:
    """Model-free Brenner-Subrahmanyam short and long ATM variance estimates."""
    q_sorted_t = sorted(quotes, key=lambda item: item[0])
    t_min, t_max = q_sorted_t[0][0], q_sorted_t[-1][0]
    short_atm = [q for q in quotes if q[0] <= t_min * 1.6 and abs(q[1]) <= 0.06] or q_sorted_t[:5]
    long_atm = [q for q in quotes if q[0] >= max(t_max * 0.6, t_min) and abs(q[1]) <= 0.10] or q_sorted_t[-5:]
    q_s = min(short_atm, key=lambda item: abs(item[1]))
    q_l = min(long_atm, key=lambda item: abs(item[1]))
    v0_hat = (max(q_s[2] - max(math.exp(q_s[1]) - 1.0, 0.0), 0.005)) ** 2 * (2.0 * math.pi / max(q_s[0], 0.01))
    th_hat = (max(q_l[2] - max(math.exp(q_l[1]) - 1.0, 0.0), 0.005)) ** 2 * (2.0 * math.pi / max(q_l[0], 0.02))
    return float(v0_hat), float(th_hat)


def box_to_bounds(box: cp8.ParamBox, v0_max: float) -> list[tuple[float, float]]:
    return [
        (float(box.kappa_min), float(box.kappa_max)),
        (float(box.theta_min), float(box.theta_max)),
        (float(box.xi_min), float(box.xi_max)),
        (float(box.rho_min), float(box.rho_max)),
        (0.002, float(v0_max)),
    ]


def bates_box_to_bounds(box: cpb.BatesParamBox, v0_max: float) -> list[tuple[float, float]]:
    return [
        (float(box.kappa_min), float(box.kappa_max)),
        (float(box.theta_min), float(box.theta_max)),
        (float(box.xi_min), float(box.xi_max)),
        (float(box.rho_min), float(box.rho_max)),
        (0.002, float(v0_max)),
        (float(box.lam_min), float(box.lam_max)),
        (float(box.mu_j_min), float(box.mu_j_max)),
        (float(box.sig_j_min), float(box.sig_j_max)),
    ]


def calibrate_neural_heston(
    quotes: list[tuple[float, float, float, float]],
    preloaded,
    weight_mode: str = "temp",
    n_starts: int = 10,
    adam_steps: int = 65,
    lbfgs_iter: int = 30,
    seed: int = 0,
    v0_bounds: tuple[float, float] | None = None,
    warm_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Exact differentiable Heston calibration with explicit weighting mode ('temp' or 'untemp')."""
    price_fn_param, box = preloaded
    if v0_bounds is None:
        vm = float(getattr(price_fn_param, "_v_max", 0.5))
        v0_bounds = (0.002, round(0.95 * vm, 4)) if vm > 0.35 else (0.002, round(0.96 * vm, 4))

    t0 = time.perf_counter()
    taus = torch.tensor([q[0] for q in quotes], dtype=torch.float64)
    xs = torch.tensor([q[1] for q in quotes], dtype=torch.float64)
    ym = torch.tensor([q[2] for q in quotes], dtype=torch.float64)
    if weight_mode == "temp":
        ws = dc._tempered_quote_weights(quotes)
    else:
        sprs = np.array([max(q[3], 1e-4) for q in quotes], dtype=np.float64)
        w_u = 1.0 / (sprs ** 2)
        ws = torch.tensor(w_u / max(float(np.mean(w_u)), 1e-30), dtype=torch.float64)

    n_q = len(quotes)
    gen = torch.Generator().manual_seed(seed)
    raw_init = 3.6 * torch.rand((n_starts, 5), generator=gen) - 1.8

    def _inv_sig(val, lo, hi):
        p = min(max((val - lo) / max(hi - lo, 1e-12), 0.03), 0.97)
        return math.log(p / (1.0 - p))

    if n_starts >= 4 and n_q >= 8:
        v0_hat, th_hat = _bs_warm_estimates(quotes)
        raw_init[0] = torch.tensor([
            _inv_sig(2.2, box.kappa_min, box.kappa_max),
            _inv_sig(th_hat, box.theta_min, box.theta_max),
            _inv_sig(0.45 * box.xi_max, box.xi_min, box.xi_max),
            _inv_sig(-0.72, box.rho_min, box.rho_max),
            _inv_sig(v0_hat, v0_bounds[0], v0_bounds[1]),
        ], dtype=torch.float64)
        raw_init[1] = torch.tensor([
            _inv_sig(4.5, box.kappa_min, box.kappa_max),
            _inv_sig(th_hat, box.theta_min, box.theta_max),
            _inv_sig(0.80 * box.xi_max, box.xi_min, box.xi_max),
            _inv_sig(-0.82, box.rho_min, box.rho_max),
            _inv_sig(v0_hat, v0_bounds[0], v0_bounds[1]),
        ], dtype=torch.float64)
        if warm_params is not None:
            raw_init[2] = torch.tensor([
                _inv_sig(warm_params["kappa"], box.kappa_min, box.kappa_max),
                _inv_sig(warm_params["theta"], box.theta_min, box.theta_max),
                _inv_sig(warm_params["xi"], box.xi_min, box.xi_max),
                _inv_sig(warm_params["rho"], box.rho_min, box.rho_max),
                _inv_sig(v0_hat, v0_bounds[0], v0_bounds[1]),
            ], dtype=torch.float64)

    raw = raw_init.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.12)
    taus_b = taus[None, :].expand(n_starts, n_q).reshape(-1)
    xs_b = xs[None, :].expand(n_starts, n_q).reshape(-1)
    rep = lambda t: t[:, None].expand(n_starts, n_q).reshape(-1)

    for _ in range(adam_steps):
        kap, tht, xi, rho, v0 = dc._map_params(raw, box, v0_bounds=v0_bounds)
        pred = price_fn_param(xs_b, rep(v0), taus_b, rep(kap), rep(tht), rep(xi), rep(rho)).reshape(n_starts, n_q)
        losses = (ws[None, :] * (pred - ym[None, :]) ** 2).mean(dim=1)
        opt.zero_grad()
        losses.sum().backward()
        opt.step()

    with torch.no_grad():
        kap, tht, xi, rho, v0 = dc._map_params(raw, box, v0_bounds=v0_bounds)
        pred = price_fn_param(xs_b, rep(v0), taus_b, rep(kap), rep(tht), rep(xi), rep(rho)).reshape(n_starts, n_q)
        losses = (ws[None, :] * (pred - ym[None, :]) ** 2).mean(dim=1)
        best_idx = int(torch.argmin(losses).item())

    best_raw = raw[best_idx].detach().clone().requires_grad_(True)
    lbfgs = torch.optim.LBFGS(
        [best_raw], lr=1.0, max_iter=lbfgs_iter, line_search_fn="strong_wolfe",
        tolerance_grad=1e-12, tolerance_change=1e-15,
    )

    def closure():
        lbfgs.zero_grad()
        kp, th, xv, rh, vv = dc._map_params(best_raw, box, v0_bounds=v0_bounds)
        pr = price_fn_param(xs, vv.expand(n_q), taus, kp.expand(n_q), th.expand(n_q), xv.expand(n_q), rh.expand(n_q))
        loss1 = 1e8 * (ws * (pr - ym) ** 2).mean()
        loss1.backward()
        return loss1

    lbfgs.step(closure)
    cal_sec = time.perf_counter() - t0
    with torch.no_grad():
        kp, th, xv, rh, vv = [float(t.item()) for t in dc._map_params(best_raw, box, v0_bounds=v0_bounds)]
    return {
        "kappa": kp, "theta": th, "xi": xv, "rho": rh, "v0": vv,
        "feller_satisfied": bool(2.0 * kp * th >= xv * xv),
        "calib_sec": round(cal_sec, 4),
    }


def calibrate_observable_router(
    quotes_cal: list[tuple[float, float, float, float]],
    surr_bank: dict[str, Any],
    weight_mode: str = "temp",
    n_starts: int = 10,
    adam_steps: int = 65,
    lbfgs_iter: int = 30,
    seed: int = 0,
    warm_params: dict[str, float] | None = None,
) -> tuple[dict[str, Any], Any, str]:
    """100% observable, zero-era-name-hardcoded multi-resolution router.

    Rule (strictly Day-1 observable):
      1. Compute Day-1 ATM variance v_atm = estimate_atm_var(quotes_cal).
      2. Dispatch tight 4x128 wide (v_atm <= 0.14) or crisis_v2 (v_atm > 0.14).
      3. If calibrated Day-1 parameters hit >=96% of theta_max or >=97% of kappa_max/xi_max,
         promote to matching 5x192 ridge surrogate (wide_m192 or crisis_m192).
      4. If wide_m192 itself saturates xi >= 0.97*xi_max or v0 >= 0.92*v_max (extreme skew
         spike from low ATM level, e.g. Volmageddon), promote to crisis_m192.
      Full cumulative wall-clock time is charged honestly to calib_sec.
    """
    v_atm = wbase.estimate_atm_var(quotes_cal)
    is_cr = v_atm > 0.14
    base_tag = "M3_param_crisis_v2" if is_cr else "M3_param_wide"
    base_surr = surr_bank[base_tag]
    res = calibrate_neural_heston(
        quotes_cal, base_surr, weight_mode=weight_mode,
        n_starts=n_starts, adam_steps=adam_steps, lbfgs_iter=lbfgs_iter,
        seed=seed, warm_params=warm_params,
    )
    cum_sec = res["calib_sec"]
    b_box = base_surr[1]
    hit_wall = (
        res["kappa"] >= 0.97 * b_box.kappa_max
        or res["xi"] >= 0.97 * b_box.xi_max
        or res["theta"] >= 0.96 * b_box.theta_max
    )
    if not hit_wall:
        return res, base_surr, base_tag

    ext_tag = "M3_param_crisis_m192" if is_cr else "M3_param_wide_m192"
    ext_surr = surr_bank[ext_tag]
    res_ext = calibrate_neural_heston(
        quotes_cal, ext_surr, weight_mode=weight_mode,
        n_starts=n_starts, adam_steps=adam_steps, lbfgs_iter=lbfgs_iter,
        seed=seed, warm_params=res,
    )
    cum_sec += res_ext["calib_sec"]
    e_box = ext_surr[1]
    e_vmax = float(getattr(ext_surr[0], "_v_max", 0.36))
    if (not is_cr) and (res_ext["xi"] >= 0.97 * e_box.xi_max or res_ext["v0"] >= 0.92 * e_vmax):
        cr_tag = "M3_param_crisis_m192"
        cr_surr = surr_bank[cr_tag]
        res_cr = calibrate_neural_heston(
            quotes_cal, cr_surr, weight_mode=weight_mode,
            n_starts=n_starts, adam_steps=adam_steps, lbfgs_iter=lbfgs_iter,
            seed=seed, warm_params=res_ext,
        )
        cum_sec += res_cr["calib_sec"]
        res_cr["calib_sec"] = round(cum_sec, 4)
        return res_cr, cr_surr, cr_tag

    res_ext["calib_sec"] = round(cum_sec, 4)
    return res_ext, ext_surr, ext_tag


def calibrate_fourier_lbfgs(
    ff: FastFourierSurface,
    quotes_cal: list[tuple[float, float, float, float]],
    bounds: list[tuple[float, float]],
    weight_mode: str = "temp",
    warm_vec: list[float] | None = None,
    n_starts: int = 4,
    maxiter: int = 35,
) -> dict[str, Any]:
    """Strong classical baseline: Fast precomputed-phase Fourier + Multi-Start (or Warm-Start) L-BFGS-B."""
    w = ff.w_temp if weight_mode == "temp" else ff.w_untemp
    y = ff.y_mkt

    def obj(vec):
        kp, th, xi, rh, v0 = vec
        pred = ff.prices_heston(v0, kp, th, xi, rh)
        return 1e8 * float(np.mean(w * (pred - y) ** 2))

    def _clip_vec(v):
        return np.array([min(max(val, lo + 1e-5), hi - 1e-5) for val, (lo, hi) in zip(v, bounds)], dtype=np.float64)

    t0 = time.perf_counter()
    v0_hat, th_hat = _bs_warm_estimates(quotes_cal)
    starts = []
    if warm_vec is not None:
        starts.append(_clip_vec(warm_vec))
    if len(starts) < n_starts:
        starts.append(_clip_vec([2.2, th_hat, 0.45 * bounds[2][1], -0.72, v0_hat]))
    if len(starts) < n_starts:
        starts.append(_clip_vec([5.0, th_hat, 0.80 * bounds[2][1], -0.84, v0_hat]))
    if len(starts) < n_starts:
        starts.append(_clip_vec([1.2, max(th_hat * 1.2, 0.03), 0.30 * bounds[2][1], -0.60, max(v0_hat, 0.02)]))
    if len(starts) < n_starts:
        starts.append(_clip_vec([7.5, max(th_hat * 0.8, 0.02), 0.92 * bounds[2][1], -0.92, v0_hat]))

    best_res = None
    total_nfev = 0
    for x0 in starts[:n_starts]:
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12})
        total_nfev += int(r.nfev)
        if best_res is None or r.fun < best_res.fun:
            best_res = r
    sec = time.perf_counter() - t0
    kp, th, xi, rh, v0 = [float(x) for x in best_res.x]
    return {
        "kappa": kp, "theta": th, "xi": xi, "rho": rh, "v0": v0,
        "feller_satisfied": bool(2.0 * kp * th >= xi * xi),
        "calib_sec": round(sec, 4),
        "nfev": total_nfev,
    }


def polish_hybrid_heston(
    ff: FastFourierSurface,
    nn_res: dict[str, Any],
    bounds: list[tuple[float, float]],
    weight_mode: str = "temp",
    maxiter: int = 6,
) -> dict[str, Any]:
    """2-Stage Hybrid: Neural global warm-start + 6 exact Fast-Fourier L-BFGS-B polish steps."""
    w = ff.w_temp if weight_mode == "temp" else ff.w_untemp
    y = ff.y_mkt

    def obj(vec):
        kp, th, xi, rh, v0 = vec
        pred = ff.prices_heston(v0, kp, th, xi, rh)
        return 1e8 * float(np.mean(w * (pred - y) ** 2))

    x0 = np.array([
        min(max(nn_res[k], lo + 1e-5), hi - 1e-5)
        for k, (lo, hi) in zip(("kappa", "theta", "xi", "rho", "v0"), bounds)
    ], dtype=np.float64)
    t0 = time.perf_counter()
    r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12})
    pol_sec = time.perf_counter() - t0
    kp, th, xi, rh, v0 = [float(x) for x in r.x]
    return {
        "kappa": kp, "theta": th, "xi": xi, "rho": rh, "v0": v0,
        "feller_satisfied": bool(2.0 * kp * th >= xi * xi),
        "polish_sec": round(pol_sec, 4),
        "calib_sec": round(nn_res["calib_sec"] + pol_sec, 4),
        "nfev": int(r.nfev),
    }


def calibrate_de_fast_fourier(
    ff: FastFourierSurface,
    bounds: list[tuple[float, float]],
    weight_mode: str = "temp",
    popsize: int = 7,
    maxiter: int = 35,
    seed: int = 0,
) -> dict[str, Any]:
    """Global SciPy DE + L-BFGS-B using Fast Precomputed-Phase Fourier (identical math to spx_w8)."""
    w = ff.w_temp if weight_mode == "temp" else ff.w_untemp
    y = ff.y_mkt

    def obj(vec):
        kp, th, xi, rh, v0 = vec
        pred = ff.prices_heston(v0, kp, th, xi, rh)
        return float(np.mean(w * (pred - y) ** 2))

    t0 = time.perf_counter()
    de = differential_evolution(obj, bounds, maxiter=maxiter, popsize=popsize, seed=seed, polish=False)
    res = minimize(obj, de.x, method="L-BFGS-B", bounds=bounds)
    sec = time.perf_counter() - t0
    kp, th, xi, rh, v0 = [float(x) for x in res.x]
    return {
        "kappa": kp, "theta": th, "xi": xi, "rho": rh, "v0": v0,
        "feller_satisfied": bool(2.0 * kp * th >= xi * xi),
        "calib_sec": round(sec, 4),
    }


def calibrate_bates_pure_surrogate(
    quotes: list[tuple[float, float, float, float]],
    preloaded_bates,
    heston_warm: dict[str, Any],
    v0_bounds: tuple[float, float] = (0.002, 0.95),
    n_starts: int = 8,
    adam_steps: int = 55,
    lbfgs_iter: int = 30,
    seed: int = 0,
) -> dict[str, Any]:
    """Honest pure-surrogate 13D Bates SVJ calibration with ZERO hidden exact-Fourier calls."""
    p_fn, box = preloaded_bates
    t0 = time.perf_counter()
    taus = torch.tensor([q[0] for q in quotes], dtype=torch.float64)
    xs = torch.tensor([q[1] for q in quotes], dtype=torch.float64)
    ym = torch.tensor([q[2] for q in quotes], dtype=torch.float64)
    ws = dc._tempered_quote_weights(quotes)
    n_q = len(quotes)

    def _inv_sig(val, lo, hi):
        p = min(max((val - lo) / max(hi - lo, 1e-12), 0.025), 0.975)
        return math.log(p / (1.0 - p))

    gen = torch.Generator().manual_seed(seed)
    raw_init = 3.2 * torch.rand((n_starts, 8), generator=gen) - 1.6
    for idx_j, (lj, mj, sj) in enumerate([(0.005, -0.05, 0.08), (0.20, -0.09, 0.11), (0.70, -0.14, 0.15), (1.40, -0.19, 0.18)]):
        if idx_j < n_starts:
            scale_xi = 0.98 if idx_j == 0 else 0.85
            scale_v0 = 0.99 if idx_j == 0 else 0.92
            raw_init[idx_j] = torch.tensor([
                _inv_sig(heston_warm["kappa"], box.kappa_min, box.kappa_max),
                _inv_sig(heston_warm["theta"], box.theta_min, box.theta_max),
                _inv_sig(scale_xi * heston_warm["xi"], box.xi_min, box.xi_max),
                _inv_sig(heston_warm["rho"], box.rho_min, box.rho_max),
                _inv_sig(scale_v0 * heston_warm["v0"], v0_bounds[0], v0_bounds[1]),
                _inv_sig(lj, box.lam_min, box.lam_max),
                _inv_sig(mj, box.mu_j_min, box.mu_j_max),
                _inv_sig(sj, box.sig_j_min, box.sig_j_max),
            ], dtype=torch.float64)

    v_warm = float(heston_warm["v0"])
    lam_reg_w = 2e-5 if v_warm < 0.095 else 2e-7

    raw = raw_init.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.10)
    taus_b = taus[None, :].expand(n_starts, n_q).reshape(-1)
    xs_b = xs[None, :].expand(n_starts, n_q).reshape(-1)
    rep = lambda t: t[:, None].expand(n_starts, n_q).reshape(-1)

    for _ in range(adam_steps):
        kp, th, xv, rh, vv, lm, mj, sj = cpb._map_bates_params(raw, box, v0_bounds)
        pr = p_fn(xs_b, rep(vv), taus_b, rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj)).reshape(n_starts, n_q)
        losses = (ws[None, :] * (pr - ym[None, :]) ** 2).mean(dim=1) + lam_reg_w * (lm ** 2)
        opt.zero_grad()
        losses.sum().backward()
        opt.step()

    with torch.no_grad():
        kp, th, xv, rh, vv, lm, mj, sj = cpb._map_bates_params(raw, box, v0_bounds)
        pr = p_fn(xs_b, rep(vv), taus_b, rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj)).reshape(n_starts, n_q)
        losses = (ws[None, :] * (pr - ym[None, :]) ** 2).mean(dim=1) + lam_reg_w * (lm ** 2)
        best_idx = int(torch.argmin(losses).item())

    best_raw = raw[best_idx].detach().clone().requires_grad_(True)
    lbfgs = torch.optim.LBFGS(
        [best_raw], lr=1.0, max_iter=lbfgs_iter, line_search_fn="strong_wolfe",
        tolerance_grad=1e-12, tolerance_change=1e-15,
    )

    def closure():
        lbfgs.zero_grad()
        kp, th, xv, rh, vv, lm, mj, sj = cpb._map_bates_params(best_raw, box, v0_bounds)
        pr1 = p_fn(
            xs, vv.expand(n_q), taus, kp.expand(n_q), th.expand(n_q),
            xv.expand(n_q), rh.expand(n_q), lm.expand(n_q), mj.expand(n_q), sj.expand(n_q),
        )
        loss1 = 1e8 * ((ws * (pr1 - ym) ** 2).mean() + lam_reg_w * (lm ** 2))
        loss1.backward()
        return loss1

    lbfgs.step(closure)
    cal_sec = time.perf_counter() - t0
    with torch.no_grad():
        kp, th, xv, rh, vv, lm, mj, sj = [float(t.item()) for t in cpb._map_bates_params(best_raw, box, v0_bounds)]
    return {
        "kappa": kp, "theta": th, "xi": xv, "rho": rh, "v0": vv,
        "lam": lm, "mu_j": mj, "sig_j": sj,
        "calib_sec": round(cal_sec, 4),
    }


def polish_hybrid_bates(
    ff: FastFourierSurface,
    bates_nn: dict[str, Any],
    bounds: list[tuple[float, float]],
    maxiter: int = 8,
) -> dict[str, Any]:
    """2-Stage Hybrid Bates SVJ: 13D PINN warm-start -> 8 exact Fast-Fourier Bates L-BFGS-B steps."""
    w = ff.w_temp
    y = ff.y_mkt
    lam_reg_w = 2e-5 if bates_nn["v0"] < 0.095 else 2e-7

    def obj(vec):
        kp, th, xi, rh, v0, lm, mj, sj = vec
        pred = ff.prices_bates(v0, kp, th, xi, rh, lm, mj, sj)
        return 1e8 * (float(np.mean(w * (pred - y) ** 2)) + lam_reg_w * (lm ** 2))

    x0 = np.array([
        min(max(bates_nn[k], lo + 1e-5), hi - 1e-5)
        for k, (lo, hi) in zip(("kappa", "theta", "xi", "rho", "v0", "lam", "mu_j", "sig_j"), bounds)
    ], dtype=np.float64)
    t0 = time.perf_counter()
    r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12})
    pol_sec = time.perf_counter() - t0
    kp, th, xi, rh, v0, lm, mj, sj = [float(x) for x in r.x]
    return {
        "kappa": kp, "theta": th, "xi": xi, "rho": rh, "v0": v0,
        "lam": lm, "mu_j": mj, "sig_j": sj,
        "polish_sec": round(pol_sec, 4),
        "calib_sec": round(bates_nn["calib_sec"] + pol_sec, 4),
        "nfev": int(r.nfev),
    }


def calibrate_classical_bates_lbfgs(
    ff: FastFourierSurface,
    heston_cal: dict[str, Any],
    bounds: list[tuple[float, float]],
    maxiter: int = 35,
) -> dict[str, Any]:
    """Strong Classical Bates Baseline: Fast-Fourier L-BFGS-B from 3 jump starts seeded by Classical Heston."""
    w = ff.w_temp
    y = ff.y_mkt
    lam_reg_w = 2e-5 if heston_cal["v0"] < 0.095 else 2e-7

    def obj(vec):
        kp, th, xi, rh, v0, lm, mj, sj = vec
        pred = ff.prices_bates(v0, kp, th, xi, rh, lm, mj, sj)
        return 1e8 * (float(np.mean(w * (pred - y) ** 2)) + lam_reg_w * (lm ** 2))

    def _clip(v):
        return np.array([min(max(val, lo + 1e-5), hi - 1e-5) for val, (lo, hi) in zip(v, bounds)], dtype=np.float64)

    t0 = time.perf_counter()
    starts = [
        _clip([heston_cal["kappa"], heston_cal["theta"], 0.95 * heston_cal["xi"], heston_cal["rho"], heston_cal["v0"], 0.05, -0.08, 0.10]),
        _clip([heston_cal["kappa"], heston_cal["theta"], 0.85 * heston_cal["xi"], heston_cal["rho"], 0.92 * heston_cal["v0"], 0.50, -0.14, 0.15]),
        _clip([heston_cal["kappa"], heston_cal["theta"], 0.75 * heston_cal["xi"], heston_cal["rho"], 0.85 * heston_cal["v0"], 1.30, -0.18, 0.18]),
    ]
    best = None
    for x0 in starts:
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    sec = time.perf_counter() - t0
    kp, th, xi, rh, v0, lm, mj, sj = [float(x) for x in best.x]
    return {
        "kappa": kp, "theta": th, "xi": xi, "rho": rh, "v0": v0,
        "lam": lm, "mu_j": mj, "sig_j": sj,
        "calib_sec": round(heston_cal["calib_sec"] + sec, 4),
        "bates_extra_sec": round(sec, 4),
    }


def recalibrate_v0_fourier(ff: FastFourierSurface, struct_p: dict[str, Any], weight_mode: str = "temp",
                           v0_max: float = 0.95, is_bates: bool = False) -> tuple[float, float]:
    """Exact 1D Brent spot-variance re-anchoring on Day t+h."""
    w = ff.w_temp if weight_mode == "temp" else ff.w_untemp
    y = ff.y_mkt
    t0 = time.perf_counter()
    if is_bates:
        def obj(v0):
            pr = ff.prices_bates(v0, struct_p["kappa"], struct_p["theta"], struct_p["xi"],
                                 struct_p["rho"], struct_p["lam"], struct_p["mu_j"], struct_p["sig_j"])
            return float(np.mean(w * (pr - y) ** 2))
    else:
        def obj(v0):
            pr = ff.prices_heston(v0, struct_p["kappa"], struct_p["theta"], struct_p["xi"], struct_p["rho"])
            return float(np.mean(w * (pr - y) ** 2))
    opt = minimize_scalar(obj, bounds=(0.001, v0_max), method="bounded")
    return float(opt.x), time.perf_counter() - t0


def recalibrate_v0_neural(quotes_t2, struct_p: dict[str, Any], preloaded, weight_mode: str = "temp",
                          v0_max: float | None = None, is_bates: bool = False) -> tuple[float, float]:
    """Millisecond 1D autograd L-BFGS spot-variance re-anchoring on Day t+h (bps^2 scaled)."""
    p_fn, _ = preloaded
    if v0_max is None:
        vm = float(getattr(p_fn, "_v_max", 0.5))
        v0_max = round(0.95 * vm, 4) if vm > 0.35 else round(0.96 * vm, 4)
    v_span = v0_max - 0.002
    t0 = time.perf_counter()
    taus = torch.tensor([q[0] for q in quotes_t2], dtype=torch.float64)
    xs = torch.tensor([q[1] for q in quotes_t2], dtype=torch.float64)
    ym = torch.tensor([q[2] for q in quotes_t2], dtype=torch.float64)
    if weight_mode == "temp":
        ws = dc._tempered_quote_weights(quotes_t2)
    else:
        sprs = np.array([max(q[3], 1e-4) for q in quotes_t2], dtype=np.float64)
        w_u = 1.0 / (sprs ** 2)
        ws = torch.tensor(w_u / max(float(np.mean(w_u)), 1e-30), dtype=torch.float64)
    n_q = len(quotes_t2)

    kp = torch.full_like(xs, struct_p["kappa"])
    th = torch.full_like(xs, struct_p["theta"])
    xv = torch.full_like(xs, struct_p["xi"])
    rh = torch.full_like(xs, struct_p["rho"])
    if is_bates:
        lm = torch.full_like(xs, struct_p["lam"])
        mj = torch.full_like(xs, struct_p["mu_j"])
        sj = torch.full_like(xs, struct_p["sig_j"])

    with torch.no_grad():
        g_raw = torch.linspace(-5.5, 5.5, 64, dtype=torch.float64)
        g_vv = 0.002 + v_span * torch.sigmoid(g_raw)
        n_g = len(g_raw)
        rep = lambda t: t[None, :].expand(n_g, n_q).reshape(-1)
        if is_bates:
            pr_g = p_fn(rep(xs), g_vv[:, None].expand(n_g, n_q).reshape(-1), rep(taus),
                        rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj)).reshape(n_g, n_q)
        else:
            pr_g = p_fn(rep(xs), g_vv[:, None].expand(n_g, n_q).reshape(-1), rep(taus),
                        rep(kp), rep(th), rep(xv), rep(rh)).reshape(n_g, n_q)
        g_losses = 1e8 * (ws[None, :] * (pr_g - ym[None, :]) ** 2).mean(dim=1)
        init_idx = int(torch.argmin(g_losses).item())
        best_r = float(g_raw[init_idx].item())
        best_l = float(g_losses[init_idx].item())

    raw_v = torch.tensor([best_r], dtype=torch.float64, requires_grad=True)
    lbfgs = torch.optim.LBFGS(
        [raw_v], lr=1.0, max_iter=25, line_search_fn="strong_wolfe",
        tolerance_grad=1e-12, tolerance_change=1e-15,
    )

    def closure():
        nonlocal best_r, best_l
        lbfgs.zero_grad()
        vv = 0.002 + v_span * torch.sigmoid(raw_v[0])
        if is_bates:
            pr = p_fn(xs, vv.expand(n_q), taus, kp, th, xv, rh, lm, mj, sj)
        else:
            pr = p_fn(xs, vv.expand(n_q), taus, kp, th, xv, rh)
        loss = 1e8 * (ws * (pr - ym) ** 2).mean()
        lv = float(loss.detach().item())
        if math.isfinite(lv) and lv < best_l:
            best_l = lv
            best_r = float(raw_v[0].detach().item())
        loss.backward()
        return loss

    lbfgs.step(closure)
    sec = time.perf_counter() - t0
    v0_t2 = float(0.002 + v_span / (1.0 + math.exp(-best_r)))
    return v0_t2, sec


# ==============================================================================
# 4. Stage 1: Exact Data & Filter Attrition Audit
# ==============================================================================

def _count_csv_data_rows(path: str) -> int:
    with open(path, "rb") as f:
        n = sum(1 for _ in f)
    return max(n - 1, 0)


def run_stage1_attrition() -> dict[str, Any]:
    print("\n[Stage 1] Running Exact Data & Filter Attrition Audit (248 Trading Days)...", flush=True)
    wrds_rows_list = []
    tot_wrds_raw = 0
    tot_wrds_tau = 0
    tot_wrds_clean = 0
    tot_wrds_days = 0
    wrds_r2_all = []
    wrds_day_cache = {}

    for era_name, fname, anchor_date, short_lbl in opt2.NINE_ERAS:
        fpath = os.path.join(opt2.WRDS_DIR, fname)
        raw_n = _count_csv_data_rows(fpath)
        rows = spx_w8.load_spx_csv(fpath, default_quote_time="16:00:00")
        by_day = defaultdict(list)
        for r in rows:
            by_day[r.quote_dt.strftime("%Y-%m-%d")].append(r)
        days_sorted = sorted(by_day)
        n_clean_era = 0
        n_slices_era = 0
        r2s = []
        day_chains = {}
        for d in days_sorted:
            sl, q = spx_w8.process_chain_parity_and_quotes(by_day[d])
            day_chains[d] = (sl, q)
            n_clean_era += len(q)
            n_slices_era += len(sl)
            r2s.extend(s["r2"] for s in sl)
        wrds_day_cache[era_name] = (days_sorted, day_chains)
        tot_wrds_raw += raw_n
        tot_wrds_tau += len(rows)
        tot_wrds_clean += n_clean_era
        tot_wrds_days += len(days_sorted)
        wrds_r2_all.extend(r2s)
        wrds_rows_list.append({
            "era": era_name,
            "anchor_date": anchor_date,
            "n_days": len(days_sorted),
            "raw_rows": raw_n,
            "tau_window_rows": len(rows),
            "mean_slices_per_day": round(n_slices_era / max(len(days_sorted), 1), 1),
            "min_r2": round(min(r2s), 6) if r2s else float("nan"),
            "clean_otm_quotes": n_clean_era,
        })

    # 168-day continuous archive
    files_168 = sorted(glob.glob(os.path.join(CSV_168_DIR, "*.csv")))
    raw_168 = 0
    tau_168 = 0
    clean_all_168 = 0
    sub8_168 = 0
    r2_168 = []
    archive_chains = {}
    for fp in files_168:
        d_str = os.path.basename(fp).replace(".csv", "")
        raw_168 += _count_csv_data_rows(fp)
        r = spx_w8.load_spx_csv(fp)
        tau_168 += len(r)
        sl, q_all = spx_w8.process_chain_parity_and_quotes(r)
        clean_all_168 += len(q_all)
        r2_168.extend(s["r2"] for s in sl)
        if len(sl) <= 8:
            keep = {round(s["tau"], 6) for s in sl}
        else:
            idxs = np.linspace(0, len(sl) - 1, 8, dtype=int)
            keep = {round(sl[i]["tau"], 6) for i in idxs}
        q_sub = [q for q in q_all if round(q[0], 6) in keep and abs(q[1]) <= 0.60]
        sub8_168 += len(q_sub)
        archive_chains[d_str] = (sl, q_all, q_sub)

    # Cboe DataShop 2023-08-25 & Live Cboe 2026-11-19
    ds_raw = _count_csv_data_rows(DATASHOP_CSV) if os.path.exists(DATASHOP_CSV) else 0
    ds_r = spx_w8.load_spx_csv(DATASHOP_CSV) if os.path.exists(DATASHOP_CSV) else []
    ds_sl, ds_q = spx_w8.process_chain_parity_and_quotes(ds_r) if ds_r else ([], [])

    live_r = spx_w8.load_spx_csv(CBOE_LIVE_CSV)
    live_sl, live_q_all = spx_w8.process_chain_parity_and_quotes(live_r)
    live_q_cal = [q for q in live_q_all if abs(q[1]) <= 0.80]
    with open(CBOE_LIVE_CSV) as f:
        live_raw_lines = max(sum(1 for _ in f) - 3, 0) * 2  # 3 header lines; calls+puts per strike row

    total_raw_all = tot_wrds_raw + raw_168 + ds_raw + live_raw_lines
    total_days_all = tot_wrds_days + len(files_168) + (1 if ds_q else 0) + 1
    print(
        f"  Total audited: {total_days_all} trading days | {total_raw_all:,} raw rows | "
        f"WRDS clean={tot_wrds_clean:,} | 168d clean={clean_all_168:,} (8-exp sub={sub8_168:,}) | "
        f"Live Nov 2026={len(live_q_cal):,} (|x|<=0.80)",
        flush=True,
    )
    summary = {
        "total_trading_days": total_days_all,
        "total_raw_rows": total_raw_all,
        "wrds_9eras": {
            "n_days": tot_wrds_days,
            "raw_rows": tot_wrds_raw,
            "tau_window_rows": tot_wrds_tau,
            "clean_otm_quotes": tot_wrds_clean,
            "min_r2": round(min(wrds_r2_all), 6),
            "median_r2": round(float(np.median(wrds_r2_all)), 7),
            "per_era": wrds_rows_list,
        },
        "archive_168d": {
            "n_days": len(files_168),
            "date_range": [os.path.basename(files_168[0])[:10], os.path.basename(files_168[-1])[:10]],
            "raw_rows": raw_168,
            "tau_window_rows": tau_168,
            "clean_otm_all_slices": clean_all_168,
            "clean_otm_8exp_sub": sub8_168,
            "min_r2": round(min(r2_168), 6),
            "median_r2": round(float(np.median(r2_168)), 7),
        },
        "datashop_2023": {
            "n_days": 1 if ds_q else 0,
            "raw_rows": ds_raw,
            "tau_window_rows": len(ds_r),
            "n_slices": len(ds_sl),
            "clean_otm_quotes": len(ds_q),
        },
        "live_cboe_2026": {
            "n_days": 1,
            "raw_quote_sides": live_raw_lines,
            "tau_window_rows": len(live_r),
            "n_slices": len(live_sl),
            "clean_otm_all": len(live_q_all),
            "clean_otm_cal_band": len(live_q_cal),
            "min_r2": round(min(s["r2"] for s in live_sl), 7),
        },
    }
    return summary, wrds_day_cache, archive_chains, (live_sl, live_q_all, live_q_cal)


# ==============================================================================
# 5. Stage 2: Clean 2x2 Factorial + Classical/Hybrid/Bates across 9 WRDS + Yen
# ==============================================================================

def _eval_oos_panel(
    oos_ffs: list[tuple[str, list, FastFourierSurface, np.ndarray]],
    struct_p: dict[str, Any],
    weight_mode: str,
    v0_max: float,
    use_neural_v0: bool,
    surr_for_v0=None,
    is_bates: bool = False,
) -> dict[str, Any]:
    """Evaluates frozen structural params across held-out OOS days (both Fourier & Standalone Surrogate)."""
    errs_f, errs_s = [], []
    iv_errs_f, iv_errs_s = [], []
    in_ba_f, in_ba_s = [], []
    hs_ratios_f, hs_ratios_s = [], []
    taus_all, xs_all, sprs_all = [], [], []
    day_records = []
    v0_times = []

    for od, q_o, ff_o, iv_mkt_o in oos_ffs:
        if use_neural_v0 and surr_for_v0 is not None:
            v0_o, t_v0 = recalibrate_v0_neural(q_o, struct_p, surr_for_v0, weight_mode=weight_mode, v0_max=v0_max, is_bates=is_bates)
        else:
            v0_o, t_v0 = recalibrate_v0_fourier(ff_o, struct_p, weight_mode=weight_mode, v0_max=v0_max, is_bates=is_bates)
        v0_times.append(t_v0)
        p_day = {**struct_p, "v0": v0_o}
        if is_bates:
            pred_f = ff_o.prices_bates(v0_o, struct_p["kappa"], struct_p["theta"], struct_p["xi"],
                                       struct_p["rho"], struct_p["lam"], struct_p["mu_j"], struct_p["sig_j"])
        else:
            pred_f = ff_o.prices_heston(v0_o, struct_p["kappa"], struct_p["theta"], struct_p["xi"], struct_p["rho"])
        m_f = compute_surface_metrics(pred_f, ff_o, iv_mkt=iv_mkt_o)
        e_f = pred_f - ff_o.y_mkt
        errs_f.append(e_f)
        hs = 0.5 * np.maximum(ff_o.sprs, 1e-12)
        in_ba_f.append(np.abs(e_f) <= hs)
        hs_ratios_f.append(np.abs(e_f) / hs)
        core = np.abs(ff_o.xs) <= 0.35
        iv_pf = invert_bs_iv_vec(pred_f, ff_o.xs, ff_o.taus)
        ok_f = core & np.isfinite(iv_mkt_o) & np.isfinite(iv_pf)
        if np.any(ok_f):
            iv_errs_f.append(iv_pf[ok_f] - iv_mkt_o[ok_f])

        m_s = None
        if surr_for_v0 is not None:
            pred_s = eval_surrogate_on_ff(surr_for_v0[0], ff_o, p_day, is_bates=is_bates)
            m_s = compute_surface_metrics(pred_s, ff_o, iv_mkt=iv_mkt_o)
            e_s = pred_s - ff_o.y_mkt
            errs_s.append(e_s)
            in_ba_s.append(np.abs(e_s) <= hs)
            hs_ratios_s.append(np.abs(e_s) / hs)
            iv_ps = invert_bs_iv_vec(pred_s, ff_o.xs, ff_o.taus)
            ok_s = core & np.isfinite(iv_mkt_o) & np.isfinite(iv_ps)
            if np.any(ok_s):
                iv_errs_s.append(iv_ps[ok_s] - iv_mkt_o[ok_s])

        taus_all.append(ff_o.taus)
        xs_all.append(ff_o.xs)
        sprs_all.append(ff_o.sprs)
        day_records.append({
            "date": od,
            "n_quotes": len(ff_o.y_mkt),
            "v0": round(v0_o, 5),
            "v0_ms": round(t_v0 * 1000.0, 2),
            "fourier_mse": float(np.mean(e_f * e_f)),
            "fourier_rmse_bps": m_f["rmse_bps"],
            "fourier_iv_rmse_vp": m_f["iv_rmse_volpts"],
            "fourier_inside_ba_pct": m_f["inside_ba_pct"],
            "surr_mse": float(np.mean(e_s * e_s)) if m_s is not None else None,
            "surr_rmse_bps": m_s["rmse_bps"] if m_s is not None else None,
            "surr_iv_rmse_vp": m_s["iv_rmse_volpts"] if m_s is not None else None,
            "surr_inside_ba_pct": m_s["inside_ba_pct"] if m_s is not None else None,
        })

    ef_cat = np.concatenate(errs_f)
    taus_cat = np.concatenate(taus_all)
    xs_cat = np.concatenate(xs_all)
    sprs_cat = np.concatenate(sprs_all)
    iv_f_cat = np.concatenate(iv_errs_f) if iv_errs_f else np.array([np.nan])
    out = {
        "fourier_rmse_bps": round(float(np.sqrt(np.mean(ef_cat ** 2)) * 1e4), 2),
        "fourier_iv_rmse_vp": round(float(np.sqrt(np.mean(iv_f_cat ** 2)) * 100.0), 3),
        "fourier_inside_ba_pct": round(float(100.0 * np.mean(np.concatenate(in_ba_f))), 2),
        "fourier_mean_abs_over_hs": round(float(np.mean(np.concatenate(hs_ratios_f))), 3),
        "mean_v0_recal_ms": round(float(np.mean(v0_times) * 1000.0), 2),
        "days": day_records,
        "_err_f": ef_cat,
        "_taus": taus_cat,
        "_xs": xs_cat,
        "_sprs": sprs_cat,
    }
    if errs_s:
        es_cat = np.concatenate(errs_s)
        iv_s_cat = np.concatenate(iv_errs_s) if iv_errs_s else np.array([np.nan])
        out["surr_rmse_bps"] = round(float(np.sqrt(np.mean(es_cat ** 2)) * 1e4), 2)
        out["surr_iv_rmse_vp"] = round(float(np.sqrt(np.mean(iv_s_cat ** 2)) * 100.0), 3)
        out["surr_inside_ba_pct"] = round(float(100.0 * np.mean(np.concatenate(in_ba_s))), 2)
        out["surr_mean_abs_over_hs"] = round(float(np.mean(np.concatenate(hs_ratios_s))), 3)
        out["surr_vs_fourier_bps"] = round(float(np.sqrt(np.mean((es_cat - ef_cat) ** 2)) * 1e4), 2)
        out["_err_s"] = es_cat
    return out


def compute_bcc_buckets(errs_list: list[np.ndarray], iv_errs_list: list[np.ndarray],
                        in_ba_list: list[np.ndarray], xs_list: list[np.ndarray],
                        taus_list: list[np.ndarray]) -> dict[str, Any]:
    """Bakshi-Cao-Chen (1997) 3x3 Moneyness x Maturity error table."""
    e = np.concatenate(errs_list)
    ive = np.concatenate(iv_errs_list)
    ba = np.concatenate(in_ba_list)
    x = np.concatenate(xs_list)
    t = np.concatenate(taus_list)
    kf = np.exp(-x)  # K/F

    t_bins = [("Short (<1m)", t < 1.0 / 12.0), ("Medium (1-6m)", (t >= 1.0 / 12.0) & (t <= 0.5)), ("Long (>6m)", t > 0.5)]
    m_bins = [("OTM Put (K/F<0.95)", kf < 0.95), ("ATM (0.95-1.05)", (kf >= 0.95) & (kf <= 1.05)), ("OTM Call (K/F>1.05)", kf > 1.05)]
    grid = {}
    for t_lbl, t_m in t_bins:
        grid[t_lbl] = {}
        for m_lbl, m_m in m_bins:
            mask = t_m & m_m
            n_c = int(np.sum(mask))
            if n_c == 0:
                grid[t_lbl][m_lbl] = {"n": 0, "rmse_bps": None, "iv_rmse_vp": None, "inside_ba_pct": None}
                continue
            ok_iv = mask & np.isfinite(ive)
            grid[t_lbl][m_lbl] = {
                "n": n_c,
                "rmse_bps": round(float(np.sqrt(np.mean(e[mask] ** 2)) * 1e4), 2),
                "iv_rmse_vp": round(float(np.sqrt(np.mean(ive[ok_iv] ** 2)) * 100.0), 3) if np.any(ok_iv) else None,
                "inside_ba_pct": round(float(100.0 * np.mean(ba[mask])), 2),
            }
    return grid


def run_stage2_factorial_wrds_and_yen(wrds_day_cache, archive_chains, surr_bank, bates_13d) -> dict[str, Any]:
    print("\n[Stage 2] Running Clean 2x2 Factorial + Classical/Hybrid/Bates Across 9 WRDS Eras + Yen-Carry...", flush=True)
    # Sanity-check FastFourierSurface accuracy against exact spx_w8.heston_prices_by_slice
    sample_era = opt2.NINE_ERAS[0][0]
    _, sample_q = wrds_day_cache[sample_era][1][opt2.NINE_ERAS[0][2]]
    ff_chk = FastFourierSurface(sample_q[:120])
    p_fast = ff_chk.prices_heston(0.05, 2.5, 0.04, 0.7, -0.75)
    p_ref = spx_w8.heston_prices_by_slice(ff_chk.slice_data, 0.05, 2.5, 0.04, 0.7, -0.75)
    max_diff_f = float(np.max(np.abs(p_fast - p_ref)))
    assert max_diff_f < 1e-8, f"FastFourierSurface accuracy check failed: {max_diff_f}"
    print(f"  [Verified] FastFourierSurface vs spx_w8 exact Fourier max |diff| = {max_diff_f:.2e}", flush=True)

    # Also verify against previous wrds_optionmetrics_report.json DE timings for exact cross-reference
    prev_de_sec = {}
    if os.path.exists(opt2.OUT_JSON):
        with open(opt2.OUT_JSON) as f:
            prev_wrds = json.load(f)
        for er in prev_wrds.get("era_benchmarks", []):
            prev_de_sec[er["anchor_date"]] = er["de_calib_sec"]

    # Build list of evaluation tasks: 9 WRDS eras + Yen-Carry (2024-08-05 -> 06 apples-to-apples!)
    tasks = []
    for era_name, fname, anchor_date, short_lbl in opt2.NINE_ERAS:
        days_sorted, day_chains = wrds_day_cache[era_name]
        _, q_a = day_chains[anchor_date]
        future_days = [d for d in days_sorted if d > anchor_date and len(day_chains[d][1]) >= 50][:4]
        oos_list = [(od, day_chains[od][1]) for od in future_days]
        tasks.append((era_name, short_lbl, anchor_date, q_a, oos_list, False))

    # Yen-Carry spike apples-to-apples on full clean chain (2024-08-05 -> 2024-08-06)
    _, q_y1_all, _ = archive_chains["2024-08-05"]
    _, q_y2_all, _ = archive_chains["2024-08-06"]
    tasks.append(("2024_Aug_YenCarry", "2024\nYen-Carry", "2024-08-05", q_y1_all, [("2024-08-06", q_y2_all)], True))

    era_results = []
    pooled_days: dict[str, list[float]] = defaultdict(list)
    pooled_state_v: list[float] = []
    bcc_store: dict[str, dict[str, list]] = {
        m: {"e": [], "ive": [], "ba": [], "x": [], "t": []}
        for m in ("fourier_lbfgs_temp", "neural_temp_fourier", "neural_temp_surr", "hybrid_temp", "bates_hybrid")
    }

    for era_name, short_lbl, anchor_date, q_a, oos_raw, is_yen in tasks:
        q_a_cal = wbase.stratify_quotes(q_a, max_q=1600)
        ff_cal = FastFourierSurface(q_a_cal)
        v_atm_day1 = wbase.estimate_atm_var(q_a)

        # 1. Observable router determines active surrogate & IDENTICAL parameter box for all methods!
        nn_temp, surr_use, surr_tag = calibrate_observable_router(
            q_a_cal, surr_bank, weight_mode="temp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0
        )
        active_box = surr_use[1]
        vm_active = float(getattr(surr_use[0], "_v_max", 0.5))
        v0_max_box = round(0.95 * vm_active, 4) if vm_active > 0.35 else round(0.96 * vm_active, 4)
        bounds_identical = box_to_bounds(active_box, v0_max_box)

        # 2. Clean 2x2 Factorial on EXACT SAME q_a_cal and EXACT SAME bounds_identical:
        #    (a) Neural-Autograd (Untempered) on identical active surrogate
        nn_untemp = calibrate_neural_heston(
            q_a_cal, surr_use, weight_mode="untemp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0
        )
        #    (b) Fast-Fourier-LBFGS (Untempered) on identical box
        fl_untemp = calibrate_fourier_lbfgs(ff_cal, q_a_cal, bounds_identical, weight_mode="untemp", n_starts=4, maxiter=35)
        #    (c) Fast-Fourier-LBFGS (Tempered) on identical box
        fl_temp = calibrate_fourier_lbfgs(ff_cal, q_a_cal, bounds_identical, weight_mode="temp", n_starts=4, maxiter=35)
        #    (d) Global DE + Fast-Fourier (Untempered & Tempered) on identical box (fast via precomputed phase!)
        de_untemp = calibrate_de_fast_fourier(ff_cal, bounds_identical, weight_mode="untemp", popsize=6, maxiter=28, seed=0)
        de_temp = calibrate_de_fast_fourier(ff_cal, bounds_identical, weight_mode="temp", popsize=6, maxiter=28, seed=0)
        #    (e) 2-Stage Hybrid (Neural Temp -> 6 Fast-Fourier L-BFGS-B Polish Steps)
        hyb_temp = polish_hybrid_heston(ff_cal, nn_temp, bounds_identical, weight_mode="temp", maxiter=6)

        # 3. Bates SVJ (Pure 13D Surrogate, Hybrid 13D -> 8 Bates-Fourier Polish, Classical Bates-LBFGS)
        bates_bounds = bates_box_to_bounds(bates_13d[1], max(v0_max_box, 0.35))
        bt_pure = calibrate_bates_pure_surrogate(
            q_a_cal, bates_13d, heston_warm=nn_temp, v0_bounds=(0.002, max(v0_max_box, 0.35)), seed=0
        )
        bt_hyb = polish_hybrid_bates(ff_cal, bt_pure, bates_bounds, maxiter=8)
        bt_class = calibrate_classical_bates_lbfgs(ff_cal, fl_temp, bates_bounds, maxiter=30)

        # Precompute OOS FastFourierSurface & market IV once per held-out day
        oos_ffs = []
        for od, q_o in oos_raw:
            ff_o = FastFourierSurface(q_o)
            iv_m_o = invert_bs_iv_vec(ff_o.y_mkt, ff_o.xs, ff_o.taus)
            oos_ffs.append((od, q_o, ff_o, iv_m_o))

        v0_max_oos = max(v0_max_box, 0.95 if v_atm_day1 > 0.14 else 0.40)
        # Evaluate all methods identically on held-out OOS days
        ev_de_u = _eval_oos_panel(oos_ffs, de_untemp, "untemp", v0_max_oos, use_neural_v0=False)
        ev_de_t = _eval_oos_panel(oos_ffs, de_temp, "temp", v0_max_oos, use_neural_v0=False)
        ev_fl_u = _eval_oos_panel(oos_ffs, fl_untemp, "untemp", v0_max_oos, use_neural_v0=False)
        ev_fl_t = _eval_oos_panel(oos_ffs, fl_temp, "temp", v0_max_oos, use_neural_v0=False)
        ev_nn_u = _eval_oos_panel(oos_ffs, nn_untemp, "untemp", v0_max_box, use_neural_v0=True, surr_for_v0=surr_use)
        ev_nn_t = _eval_oos_panel(oos_ffs, nn_temp, "temp", v0_max_box, use_neural_v0=True, surr_for_v0=surr_use)
        ev_hyb = _eval_oos_panel(oos_ffs, hyb_temp, "temp", v0_max_oos, use_neural_v0=False)
        ev_bt_pure = _eval_oos_panel(oos_ffs, bt_pure, "temp", max(v0_max_box, 0.35), use_neural_v0=True, surr_for_v0=bates_13d, is_bates=True)
        ev_bt_hyb = _eval_oos_panel(oos_ffs, bt_hyb, "temp", v0_max_oos, use_neural_v0=False, is_bates=True)
        ev_bt_cls = _eval_oos_panel(oos_ffs, bt_class, "temp", v0_max_oos, use_neural_v0=False, is_bates=True)

        # Slice-clustered DM tests within era (accounting for cross-strike dependence!)
        dm_nn_vs_deu = slice_clustered_dm(ev_nn_t["_err_f"], ev_de_u["_err_f"], ev_nn_t["_taus"])
        dm_nn_vs_flt = slice_clustered_dm(ev_nn_t["_err_f"], ev_fl_t["_err_f"], ev_nn_t["_taus"])
        dm_hyb_vs_flt = slice_clustered_dm(ev_hyb["_err_f"], ev_fl_t["_err_f"], ev_hyb["_taus"])
        dm_wt_fourier = slice_clustered_dm(ev_fl_t["_err_f"], ev_fl_u["_err_f"], ev_fl_t["_taus"])
        dm_wt_neural = slice_clustered_dm(ev_nn_t["_err_f"], ev_nn_u["_err_f"], ev_nn_t["_taus"])
        dm_bthyb_vs_hyb = slice_clustered_dm(ev_bt_hyb["_err_f"], ev_hyb["_err_f"], ev_bt_hyb["_taus"])

        # Accumulate WRDS pooled daily OOS losses & BCC buckets (excluding Yen-Carry to keep 9-era WRDS pure)
        if not is_yen:
            for d_idx in range(len(oos_ffs)):
                pooled_state_v.append(v_atm_day1)
                pooled_days["de_untemp"].append(ev_de_u["days"][d_idx]["fourier_mse"])
                pooled_days["de_temp"].append(ev_de_t["days"][d_idx]["fourier_mse"])
                pooled_days["fl_untemp"].append(ev_fl_u["days"][d_idx]["fourier_mse"])
                pooled_days["fl_temp"].append(ev_fl_t["days"][d_idx]["fourier_mse"])
                pooled_days["nn_untemp"].append(ev_nn_u["days"][d_idx]["fourier_mse"])
                pooled_days["nn_temp_fourier"].append(ev_nn_t["days"][d_idx]["fourier_mse"])
                pooled_days["nn_temp_surr"].append(ev_nn_t["days"][d_idx]["surr_mse"])
                pooled_days["hybrid_temp"].append(ev_hyb["days"][d_idx]["fourier_mse"])
                pooled_days["bates_pure_fourier"].append(ev_bt_pure["days"][d_idx]["fourier_mse"])
                pooled_days["bates_pure_surr"].append(ev_bt_pure["days"][d_idx]["surr_mse"])
                pooled_days["bates_hybrid"].append(ev_bt_hyb["days"][d_idx]["fourier_mse"])
                pooled_days["bates_classical"].append(ev_bt_cls["days"][d_idx]["fourier_mse"])

            # BCC bucket accumulation across all 113,063 WRDS held-out OOS quotes
            for od, q_o, ff_o, iv_m_o in oos_ffs:
                hs = 0.5 * np.maximum(ff_o.sprs, 1e-12)
                d_match = [i for i, item in enumerate(oos_ffs) if item[0] == od][0]
                for m_key, ev_obj, p_src, use_surr, is_b in [
                    ("fourier_lbfgs_temp", ev_fl_t, fl_temp, False, False),
                    ("neural_temp_fourier", ev_nn_t, nn_temp, False, False),
                    ("neural_temp_surr", ev_nn_t, nn_temp, True, False),
                    ("hybrid_temp", ev_hyb, hyb_temp, False, False),
                    ("bates_hybrid", ev_bt_hyb, bt_hyb, False, True),
                ]:
                    v0_d = ev_obj["days"][d_match]["v0"]
                    if use_surr:
                        pr = eval_surrogate_on_ff(surr_use[0], ff_o, {**p_src, "v0": v0_d}, is_bates=False)
                    elif is_b:
                        pr = ff_o.prices_bates(v0_d, p_src["kappa"], p_src["theta"], p_src["xi"], p_src["rho"], p_src["lam"], p_src["mu_j"], p_src["sig_j"])
                    else:
                        pr = ff_o.prices_heston(v0_d, p_src["kappa"], p_src["theta"], p_src["xi"], p_src["rho"])
                    er = pr - ff_o.y_mkt
                    iv_p = invert_bs_iv_vec(pr, ff_o.xs, ff_o.taus)
                    ive = np.where(np.isfinite(iv_m_o) & np.isfinite(iv_p), iv_p - iv_m_o, np.nan)
                    bcc_store[m_key]["e"].append(er)
                    bcc_store[m_key]["ive"].append(ive)
                    bcc_store[m_key]["ba"].append(np.abs(er) <= hs)
                    bcc_store[m_key]["x"].append(ff_o.xs)
                    bcc_store[m_key]["t"].append(ff_o.taus)

        def _strip_private(ev_d):
            return {k: v for k, v in ev_d.items() if not k.startswith("_")}

        rec = {
            "era": era_name,
            "short_label": short_lbl,
            "anchor_date": anchor_date,
            "is_yen_carry": is_yen,
            "n_anchor_quotes_total": len(q_a),
            "n_anchor_quotes_cal": len(q_a_cal),
            "n_oos_quotes": int(sum(len(x[2].y_mkt) for x in oos_ffs)),
            "n_oos_days": len(oos_ffs),
            "v_atm_day1": round(v_atm_day1, 5),
            "surrogate_routed": surr_tag,
            "legacy_spxw8_de_sec": prev_de_sec.get(anchor_date),
            "methods": {
                "de_untemp": {"params": de_untemp, "oos": _strip_private(ev_de_u)},
                "de_temp": {"params": de_temp, "oos": _strip_private(ev_de_t)},
                "fl_untemp": {"params": fl_untemp, "oos": _strip_private(ev_fl_u)},
                "fl_temp": {"params": fl_temp, "oos": _strip_private(ev_fl_t)},
                "nn_untemp": {"params": nn_untemp, "oos": _strip_private(ev_nn_u)},
                "nn_temp": {"params": nn_temp, "oos": _strip_private(ev_nn_t)},
                "hybrid_temp": {"params": hyb_temp, "oos": _strip_private(ev_hyb)},
                "bates_pure": {"params": bt_pure, "oos": _strip_private(ev_bt_pure)},
                "bates_hybrid": {"params": bt_hyb, "oos": _strip_private(ev_bt_hyb)},
                "bates_classical": {"params": bt_class, "oos": _strip_private(ev_bt_cls)},
            },
            "slice_dm_tests": {
                "nn_temp_vs_de_untemp": dm_nn_vs_deu,
                "nn_temp_vs_fl_temp": dm_nn_vs_flt,
                "hybrid_vs_fl_temp": dm_hyb_vs_flt,
                "weight_effect_fourier_temp_vs_untemp": dm_wt_fourier,
                "weight_effect_neural_temp_vs_untemp": dm_wt_neural,
                "bates_hybrid_vs_heston_hybrid": dm_bthyb_vs_hyb,
            },
        }
        era_results.append(rec)
        print(
            f"  [{era_name:24s} | {surr_tag:20s}] "
            f"FL-U={ev_fl_u['fourier_rmse_bps']:5.2f} FL-T={ev_fl_t['fourier_rmse_bps']:5.2f} ({fl_temp['calib_sec']:.2f}s) | "
            f"NN-U={ev_nn_u['fourier_rmse_bps']:5.2f} NN-T={ev_nn_t['fourier_rmse_bps']:5.2f} (surr={ev_nn_t['surr_rmse_bps']:5.2f}, {nn_temp['calib_sec']:.2f}s) | "
            f"HYB={ev_hyb['fourier_rmse_bps']:5.2f} ({hyb_temp['calib_sec']:.2f}s) | "
            f"BT-P={ev_bt_pure['fourier_rmse_bps']:5.2f} BT-H={ev_bt_hyb['fourier_rmse_bps']:5.2f} BT-C={ev_bt_cls['fourier_rmse_bps']:5.2f}",
            flush=True,
        )

    # Pooled WRDS 36-day panel econometric tests (Newey-West HAC DM + Giacomini-White CPA + WCB)
    st_arr = np.array(pooled_state_v)
    pooled_tests = {}
    pairs = [
        ("nn_temp_vs_de_untemp", "nn_temp_fourier", "de_untemp"),
        ("nn_temp_vs_fl_untemp", "nn_temp_fourier", "fl_untemp"),
        ("fl_temp_vs_fl_untemp_weighting", "fl_temp", "fl_untemp"),
        ("nn_temp_vs_nn_untemp_weighting", "nn_temp_fourier", "nn_untemp"),
        ("nn_temp_vs_fl_temp_surrogate", "nn_temp_fourier", "fl_temp"),
        ("hybrid_vs_fl_temp", "hybrid_temp", "fl_temp"),
        ("hybrid_vs_nn_temp_surr", "hybrid_temp", "nn_temp_surr"),
        ("bates_hybrid_vs_heston_hybrid", "bates_hybrid", "hybrid_temp"),
        ("bates_hybrid_vs_bates_classical", "bates_hybrid", "bates_classical"),
    ]
    for label, ka, kb in pairs:
        la, lb = np.array(pooled_days[ka]), np.array(pooled_days[kb])
        pooled_tests[label] = {
            "nw_dm": newey_west_dm(la, lb, lag=3),
            "wcb_p": wild_cluster_bootstrap_p(la, lb, n_boot=2000, seed=77),
            "gw_cpa": giacomini_white_cpa(la, lb, st_arr, lag=3),
        }

    bcc_tables = {
        m: compute_bcc_buckets(d["e"], d["ive"], d["ba"], d["x"], d["t"])
        for m, d in bcc_store.items()
    }
    return {"eras": era_results, "pooled_wrds_36d_tests": pooled_tests, "bcc_wrds_113k": bcc_tables}


# ==============================================================================
# 6. Stage 3: Supervised Neural Surrogate Baseline (CaNN / Horvath-style MLP)
# ==============================================================================

def run_stage3_supervised_baseline(wrds_day_cache, wide_surr) -> dict[str, Any]:
    print("\n[Stage 3] Training & Benchmarking Compute-Matched Supervised MLPs (Sup-Raw & Sup-CV) vs Label-Free CV-RBA-PINN...", flush=True)
    box = wide_surr[1]
    dom = cvpinn.Domain(v_max=0.5)

    # Generate N_sup = 50,000 exact Fourier price labels (2,500 random parameter vectors x 20 (tau, x) points)
    rng = np.random.default_rng(123)
    n_param_draws = 2500
    taus_grid = np.array([0.04, 0.12, 0.35, 1.00], dtype=np.float64)
    z_grid = np.array([-2.2, -1.1, 0.0, 1.1, 2.2], dtype=np.float64)  # 4 x 5 = 20 quotes/param -> 50,000 labels

    t_gen0 = time.perf_counter()
    X_list, V_list, T_list, KP_list, TH_list, XI_list, RH_list, Y_list = [], [], [], [], [], [], [], []
    # Precompute GL quadrature grid on a standard grid for fast label synthesis
    for i in range(n_param_draws):
        kp = float(rng.uniform(box.kappa_min, box.kappa_max))
        th = float(rng.uniform(box.theta_min, box.theta_max))
        xi = float(rng.uniform(box.xi_min, box.xi_max))
        rh = float(rng.uniform(box.rho_min, box.rho_max))
        v0 = float(dom.v_min + (dom.v_max - dom.v_min) * (rng.uniform(0.0, 1.0) ** 2.0))
        v0 = max(v0, 0.002)
        for tau in taus_grid:
            bt = (1.0 - math.exp(-kp * tau)) / kp
            w_e = max(th * (tau - bt) + v0 * bt, 1e-6)
            xs = np.clip(z_grid * math.sqrt(w_e), -2.4, 2.4)
            # Fast single-slice exact Fourier evaluation (exact to 1e-12)
            c_val = spx_w8.heston_prices_by_slice([(float(tau), xs)], v0, kp, th, xi, rh, tol=1e-12)
            X_list.append(xs)
            V_list.append(np.full(len(xs), v0))
            T_list.append(np.full(len(xs), tau))
            KP_list.append(np.full(len(xs), kp))
            TH_list.append(np.full(len(xs), th))
            XI_list.append(np.full(len(xs), xi))
            RH_list.append(np.full(len(xs), rh))
            Y_list.append(c_val)
    label_gen_sec = time.perf_counter() - t_gen0
    n_labels = int(sum(len(a) for a in Y_list))

    xt = torch.tensor(np.concatenate(X_list), dtype=torch.float64)
    vt = torch.tensor(np.concatenate(V_list), dtype=torch.float64)
    tt = torch.tensor(np.concatenate(T_list), dtype=torch.float64)
    kpt = torch.tensor(np.concatenate(KP_list), dtype=torch.float64)
    tht = torch.tensor(np.concatenate(TH_list), dtype=torch.float64)
    xit = torch.tensor(np.concatenate(XI_list), dtype=torch.float64)
    rht = torch.tensor(np.concatenate(RH_list), dtype=torch.float64)
    yt = torch.tensor(np.concatenate(Y_list), dtype=torch.float64)

    with torch.no_grad():
        w_exp_tr = torch.clamp(cp8.total_variance_param(vt, tt, kpt, tht, "expected"), min=1e-30)
        bs_tr = cvpinn.bs_call(xt, w_exp_tr)
        u_target = yt - bs_tr

    # Train 2 matched-architecture 4x128 (51,073-param) supervised baselines:
    #   (1) Sup-Raw-MLP (CaNN-style direct price prediction)
    #   (2) Sup-CV-MLP (BS-carrier residual prediction — isolating supervised labels vs PDE physics!)
    def _train_sup(use_cv: bool, steps: int = 1200, batch: int = 2048):
        torch.manual_seed(0)
        net = cvpinn.Mlp(10, width=128, depth=4)
        base_u = cp8.make_correction_param(net, dom, box, kind="expected", use_z=True, extra_scales=True)
        if use_cv:
            def fn_train(x, v, tau, kp, th, xi, rh):
                w = torch.clamp(cp8.total_variance_param(v, tau, kp, th, "expected"), min=1e-30)
                z = x / torch.sqrt(w)
                return (1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))) * base_u(x, v, tau, kp, th, xi, rh)
            y_tgt = u_target
        else:
            def fn_train(x, v, tau, kp, th, xi, rh):
                w_s = torch.clamp(cp8.total_variance_param(v, tau, kp, th, "expected"), min=1e-30)
                feats = cp8.param_features(x, v, tau, kp, th, xi, rh, dom, box) + [
                    torch.tanh(0.5 * x / torch.sqrt(w_s)),
                    torch.tanh(v / 0.02),
                    torch.tanh(tau / 0.05),
                ]
                return net(feats)
            y_tgt = yt

        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(0)
        for _ in range(steps):
            idx = torch.randint(0, n_labels, (batch,), generator=g)
            pred = fn_train(xt[idx], vt[idx], tt[idx], kpt[idx], tht[idx], xit[idx], rht[idx])
            loss = ((pred - y_tgt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        # Full-batch L-BFGS polish (200 steps on 16k subset for crisp fit)
        sub = torch.arange(0, min(16384, n_labels))
        lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=120, line_search_fn="strong_wolfe")
        def clos():
            lbfgs.zero_grad()
            pr = fn_train(xt[sub], vt[sub], tt[sub], kpt[sub], tht[sub], xit[sub], rht[sub])
            l = 1e6 * ((pr - y_tgt[sub]) ** 2).mean()
            l.backward()
            return l
        lbfgs.step(clos)
        train_sec = time.perf_counter() - t0
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        if use_cv:
            p_fn = cp8.make_price_param(fn_train, "expected")
        else:
            p_fn = fn_train
        p_fn._v_max = 0.5
        return (p_fn, box), train_sec, m3.count_parameters(net)

    sup_raw_surr, raw_sec, n_p_raw = _train_sup(use_cv=False)
    sup_cv_surr, cv_sec, n_p_cv = _train_sup(use_cv=True)

    # Evaluate Zero-Shot 875-pt Price + Greeks (Gamma, Vanna, Vega, Volga) on unseen P1, P2, SPX_HighVol
    regimes = {
        "P1_FellerOK": hr.P_FELLER_OK,
        "P2_FellerBad": hr.P_FELLER_BAD,
        "SPX_HighVol": (4.073, 0.0558, 1.497, -0.746),
    }
    zeroshot_cmp = {}
    for rname, ptup in regimes.items():
        xg, ref = hgv.heston_eval_grid(ptup)
        zeroshot_cmp[rname] = {}
        for mname, surr_obj in [("Sup_Raw_MLP", sup_raw_surr), ("Sup_CV_MLP", sup_cv_surr), ("CV_RBA_PINN_Wide", wide_surr)]:
            p_bound = cp8.bind_params(surr_obj[0], cvpinn.Heston(*ptup))
            pred = t2.evaluate_all_greeks(p_bound, xg, hgv.EVAL_TAUS, hgv.EVAL_VS)
            sc = t2.score_all_six_buckets(pred, ref)["overall"]
            zeroshot_cmp[rname][mname] = {k: round(sc[k]["rel_rmse"], 4) for k in ("c", "gam", "cxv", "cv", "cvv")}

    # Evaluate empirical WRDS calibration on calm/moderate eras inside Wide box (2021, 2022, 2025)
    emp_cmp = {}
    for era_name in ("2021_Jul_LowVol_Bull", "2022_Oct_Inflation_Bear", "2025_Aug_Latest_FullMonth"):
        anchor_date = [e[2] for e in opt2.NINE_ERAS if e[0] == era_name][0]
        days_sorted, day_chains = wrds_day_cache[era_name]
        _, q_a = day_chains[anchor_date]
        q_a_cal = wbase.stratify_quotes(q_a, max_q=1600)
        future_days = [d for d in days_sorted if d > anchor_date and len(day_chains[d][1]) >= 50][:4]
        oos_ffs = []
        for od in future_days:
            ff_o = FastFourierSurface(day_chains[od][1])
            oos_ffs.append((od, day_chains[od][1], ff_o, invert_bs_iv_vec(ff_o.y_mkt, ff_o.xs, ff_o.taus)))
        emp_cmp[era_name] = {}
        for mname, surr_obj in [("Sup_Raw_MLP", sup_raw_surr), ("Sup_CV_MLP", sup_cv_surr), ("CV_RBA_PINN_Wide", wide_surr)]:
            cal = calibrate_neural_heston(q_a_cal, surr_obj, weight_mode="temp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0)
            ev = _eval_oos_panel(oos_ffs, cal, "temp", 0.475, use_neural_v0=True, surr_for_v0=surr_obj)
            emp_cmp[era_name][mname] = {
                "calib_sec": cal["calib_sec"],
                "fourier_rmse_bps": ev["fourier_rmse_bps"],
                "surr_rmse_bps": ev["surr_rmse_bps"],
                "fourier_iv_vp": ev["fourier_iv_rmse_vp"],
                "surr_iv_vp": ev["surr_iv_rmse_vp"],
                "surr_vs_fourier_bps": ev["surr_vs_fourier_bps"],
            }

    # Scaling economics comparison (exact measured 2,500-draw Fourier time extrapolated vs Bates & SLV ADI)
    sec_per_heston_surface = label_gen_sec / n_param_draws
    print(
        f"  Supervised 50k labels generated in {label_gen_sec:.1f}s | Sup-Raw train={raw_sec:.1f}s, Sup-CV train={cv_sec:.1f}s",
        flush=True,
    )
    for rname, d in zeroshot_cmp.items():
        print(
            f"    [{rname:12s}] Raw: c={d['Sup_Raw_MLP']['c']} gam={d['Sup_Raw_MLP']['gam']} cv={d['Sup_Raw_MLP']['cv']} | "
            f"Sup-CV: c={d['Sup_CV_MLP']['c']} gam={d['Sup_CV_MLP']['gam']} cv={d['Sup_CV_MLP']['cv']} | "
            f"Label-Free PINN: c={d['CV_RBA_PINN_Wide']['c']} gam={d['CV_RBA_PINN_Wide']['gam']} cv={d['CV_RBA_PINN_Wide']['cv']}",
            flush=True,
        )
    return {
        "n_supervised_labels": n_labels,
        "n_param_draws": n_param_draws,
        "n_params": n_p_cv,
        "label_gen_sec_50k": round(label_gen_sec, 2),
        "sup_raw_train_sec": round(raw_sec, 2),
        "sup_cv_train_sec": round(cv_sec, 2),
        "label_free_pinn_train_sec": 1746.0,
        "zeroshot_875pt": zeroshot_cmp,
        "empirical_wrds_3eras": emp_cmp,
        "label_scaling_estimates": {
            "heston_50k_measured_sec": round(label_gen_sec, 1),
            "heston_1M_extrap_sec": round(label_gen_sec * 20.0, 1),
            "bates_10d_1M_est_sec": round(label_gen_sec * 20.0 * 1.4, 1),
            "slv_2d_adi_10k_surfaces_est_hours": round((10000 * 32.9) / 3600.0, 1),
        },
    }


# ==============================================================================
# 7. Stage 4: Continuous 168-Day Archive + Mar 2020 (22d) + Aug 2025 (21d)
# ==============================================================================

def _param_stability_stats(daily_params: list[dict[str, float]], box: cp8.ParamBox, v0_max: float) -> dict[str, Any]:
    keys = ("kappa", "theta", "xi", "rho", "v0")
    out = {}
    wall_days = 0
    for i, p in enumerate(daily_params):
        if (
            p["kappa"] >= 0.97 * box.kappa_max or p["kappa"] <= 1.03 * box.kappa_min
            or p["xi"] >= 0.97 * box.xi_max
            or p["theta"] >= 0.97 * box.theta_max
            or p["rho"] <= box.rho_min + 0.015
        ):
            wall_days += 1
    for k in keys:
        arr = np.array([p[k] for p in daily_params], dtype=np.float64)
        diffs = np.abs(np.diff(arr))
        ar1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if len(arr) > 2 and np.std(arr[:-1]) > 1e-12 else 0.0
        out[k] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "mean_abs_delta": round(float(np.mean(diffs)), 4),
            "median_abs_delta": round(float(np.median(diffs)), 4),
            "ar1": round(ar1, 4),
        }
    out["wall_hit_pct"] = round(100.0 * wall_days / max(len(daily_params), 1), 2)
    f_ratios = np.array([(p["xi"] ** 2) / max(2.0 * p["kappa"] * p["theta"], 1e-12) for p in daily_params])
    out["feller_violated_days"] = int(np.sum(f_ratios > 1.0))
    out["feller_ratio_median"] = round(float(np.median(f_ratios)), 2)
    out["feller_ratio_p95"] = round(float(np.percentile(f_ratios, 95)), 2)
    return out


def run_stage4_continuous_panels(archive_chains, wrds_day_cache, surr_bank, bates_13d) -> dict[str, Any]:
    print("\n[Stage 4] Running 168-Day Continuous Archive (Multi-Horizon h=1,5,10,20 + Warm-Fourier vs Neural vs Hybrid) & Mar20/Aug25...", flush=True)
    wide_surr = surr_bank["M3_param_wide"]
    wide_box = wide_surr[1]
    wide_bounds = box_to_bounds(wide_box, 0.475)

    days_168 = sorted(archive_chains.keys())
    ff_by_day = {}
    iv_by_day = {}
    q_by_day = {}
    for d in days_168:
        _, _, q_sub = archive_chains[d]
        if len(q_sub) < 20:
            continue
        ff_d = FastFourierSurface(q_sub)
        ff_by_day[d] = ff_d
        iv_by_day[d] = invert_bs_iv_vec(ff_d.y_mkt, ff_d.xs, ff_d.taus)
        q_by_day[d] = q_sub
    valid_days = sorted(ff_by_day.keys())

    # Daily calibrations across all 168 days:
    #   (1) Pure Neural (M3_param_wide, tempered)
    #   (2) 2-Stage Hybrid (Neural -> 5 Fast-Fourier L-BFGS-B polish steps)
    #   (3) Warm-Started Classical Fast-Fourier-LBFGS (warm-started from Day t-1, 1-start L-BFGS-B!)
    #   (4) Cold-Started Classical Fast-Fourier-LBFGS (4-start on every 4th day for runtime benchmark + full series)
    nn_daily, hyb_daily, fl_warm_daily = [], [], []
    prev_fl = None
    t_all_nn = t_all_hyb = t_all_flw = 0.0
    t_cold_samples = []

    for idx, d in enumerate(valid_days):
        q_d = q_by_day[d]
        ff_d = ff_by_day[d]
        c_nn = calibrate_neural_heston(q_d, wide_surr, weight_mode="temp", n_starts=8, adam_steps=50, lbfgs_iter=25, seed=idx)
        c_hyb = polish_hybrid_heston(ff_d, c_nn, wide_bounds, weight_mode="temp", maxiter=5)
        warm_v = [prev_fl["kappa"], prev_fl["theta"], prev_fl["xi"], prev_fl["rho"], prev_fl["v0"]] if prev_fl else None
        c_flw = calibrate_fourier_lbfgs(ff_d, q_d, wide_bounds, weight_mode="temp", warm_vec=warm_v,
                                        n_starts=(1 if prev_fl else 4), maxiter=30)
        if idx % 10 == 0:
            c_cold = calibrate_fourier_lbfgs(ff_d, q_d, wide_bounds, weight_mode="temp", warm_vec=None, n_starts=4, maxiter=35)
            t_cold_samples.append(c_cold["calib_sec"])
        prev_fl = c_flw
        t_all_nn += c_nn["calib_sec"]
        t_all_hyb += c_hyb["calib_sec"]
        t_all_flw += c_flw["calib_sec"]
        nn_daily.append({"date": d, **c_nn})
        hyb_daily.append({"date": d, **c_hyb})
        fl_warm_daily.append({"date": d, **c_flw})
        if (idx + 1) % 40 == 0 or idx == len(valid_days) - 1:
            print(f"  [168d Rolling {idx+1}/{len(valid_days)} {d}] avg_sec: NN={t_all_nn/(idx+1):.2f}s HYB={t_all_hyb/(idx+1):.2f}s FL-Warm={t_all_flw/(idx+1):.2f}s", flush=True)

    # Multi-horizon OOS decay h in {1, 5, 10, 20} trading days!
    horizons = {}
    daily_h1_series = []
    for h in (1, 5, 10, 20):
        m_stats = {k: {"mse": [], "rmse_bps": [], "iv_vp": [], "in_ba": [], "hs_rat": []}
                   for k in ("nn_surr", "nn_fourier", "hybrid", "fl_warm")}
        state_v_h = []
        for i in range(len(valid_days) - h):
            d_fut = valid_days[i + h]
            ff_f = ff_by_day[d_fut]
            iv_m = iv_by_day[d_fut]
            q_f = q_by_day[d_fut]
            state_v_h.append(nn_daily[i]["v0"])

            # Neural (re-anchor v0 via neural autograd -> evaluate BOTH standalone surrogate AND exact Fourier)
            v0_nn, _ = recalibrate_v0_neural(q_f, nn_daily[i], wide_surr, weight_mode="temp", v0_max=0.475)
            pr_nn_s = eval_surrogate_on_ff(wide_surr[0], ff_f, {**nn_daily[i], "v0": v0_nn})
            pr_nn_f = ff_f.prices_heston(v0_nn, nn_daily[i]["kappa"], nn_daily[i]["theta"], nn_daily[i]["xi"], nn_daily[i]["rho"])

            # Hybrid & Warm-Fourier (re-anchor v0 via 1D Fourier Brent)
            v0_hyb, _ = recalibrate_v0_fourier(ff_f, hyb_daily[i], weight_mode="temp", v0_max=0.475)
            pr_hyb = ff_f.prices_heston(v0_hyb, hyb_daily[i]["kappa"], hyb_daily[i]["theta"], hyb_daily[i]["xi"], hyb_daily[i]["rho"])

            v0_flw, _ = recalibrate_v0_fourier(ff_f, fl_warm_daily[i], weight_mode="temp", v0_max=0.475)
            pr_flw = ff_f.prices_heston(v0_flw, fl_warm_daily[i]["kappa"], fl_warm_daily[i]["theta"], fl_warm_daily[i]["xi"], fl_warm_daily[i]["rho"])

            rec_h1 = {"date": d_fut, "v0_nn": round(v0_nn, 5)} if h == 1 else None
            for mk, pr in [("nn_surr", pr_nn_s), ("nn_fourier", pr_nn_f), ("hybrid", pr_hyb), ("fl_warm", pr_flw)]:
                met = compute_surface_metrics(pr, ff_f, iv_mkt=iv_m)
                e = pr - ff_f.y_mkt
                m_stats[mk]["mse"].append(float(np.mean(e * e)))
                m_stats[mk]["rmse_bps"].append(met["rmse_bps"])
                m_stats[mk]["iv_vp"].append(met["iv_rmse_volpts"])
                m_stats[mk]["in_ba"].append(met["inside_ba_pct"])
                m_stats[mk]["hs_rat"].append(met["mean_abs_over_halfspread"])
                if h == 1:
                    rec_h1[f"{mk}_bps"] = met["rmse_bps"]
                    rec_h1[f"{mk}_iv"] = met["iv_rmse_volpts"]
                    rec_h1[f"{mk}_ba"] = met["inside_ba_pct"]
            if h == 1:
                daily_h1_series.append(rec_h1)

        lag_h = max(h, 4)
        st_h = np.array(state_v_h)
        h_summary = {
            "n_transitions": len(state_v_h),
            "methods": {
                mk: {
                    "median_rmse_bps": round(float(np.median(d["rmse_bps"])), 2),
                    "mean_rmse_bps": round(float(np.mean(d["rmse_bps"])), 2),
                    "median_iv_vp": round(float(np.median(d["iv_vp"])), 3),
                    "mean_iv_vp": round(float(np.mean(d["iv_vp"])), 3),
                    "mean_inside_ba_pct": round(float(np.mean(d["in_ba"])), 2),
                    "mean_abs_over_hs": round(float(np.mean(d["hs_rat"])), 3),
                }
                for mk, d in m_stats.items()
            },
            "tests": {
                "nn_fourier_vs_fl_warm": {
                    "nw_dm": newey_west_dm(m_stats["nn_fourier"]["mse"], m_stats["fl_warm"]["mse"], lag=lag_h),
                    "wcb_p": wild_cluster_bootstrap_p(m_stats["nn_fourier"]["mse"], m_stats["fl_warm"]["mse"], seed=h),
                    "gw_cpa": giacomini_white_cpa(m_stats["nn_fourier"]["mse"], m_stats["fl_warm"]["mse"], st_h, lag=lag_h),
                },
                "hybrid_vs_fl_warm": {
                    "nw_dm": newey_west_dm(m_stats["hybrid"]["mse"], m_stats["fl_warm"]["mse"], lag=lag_h),
                    "wcb_p": wild_cluster_bootstrap_p(m_stats["hybrid"]["mse"], m_stats["fl_warm"]["mse"], seed=h + 10),
                    "gw_cpa": giacomini_white_cpa(m_stats["hybrid"]["mse"], m_stats["fl_warm"]["mse"], st_h, lag=lag_h),
                },
                "hybrid_vs_nn_surr": {
                    "nw_dm": newey_west_dm(m_stats["hybrid"]["mse"], m_stats["nn_surr"]["mse"], lag=lag_h),
                    "wcb_p": wild_cluster_bootstrap_p(m_stats["hybrid"]["mse"], m_stats["nn_surr"]["mse"], seed=h + 20),
                },
            },
        }
        horizons[f"h{h}"] = h_summary
        print(
            f"  [168d Horizon h={h:2d}d, N={len(state_v_h):3d}] "
            f"NN-Surr={h_summary['methods']['nn_surr']['median_rmse_bps']:.2f}bps/{h_summary['methods']['nn_surr']['median_iv_vp']:.2f}vp | "
            f"NN-Four={h_summary['methods']['nn_fourier']['median_rmse_bps']:.2f}bps/{h_summary['methods']['nn_fourier']['median_iv_vp']:.2f}vp | "
            f"HYB={h_summary['methods']['hybrid']['median_rmse_bps']:.2f}bps/{h_summary['methods']['hybrid']['median_iv_vp']:.2f}vp ({h_summary['methods']['hybrid']['mean_inside_ba_pct']:.1f}% in BA) | "
            f"FL-Warm={h_summary['methods']['fl_warm']['median_rmse_bps']:.2f}bps/{h_summary['methods']['fl_warm']['median_iv_vp']:.2f}vp",
            flush=True,
        )

    # Full Continuous WRDS Months: March 2020 COVID (22d) & August 2025 (21d) with Neural, Hybrid, and Daily Bates-13D!
    wrds_months = {}
    for m_key, era_name in [("March_2020_COVID_22d", "2020_Mar_COVID_FullMonth"), ("August_2025_21d", "2025_Aug_Latest_FullMonth")]:
        days_sorted, day_chains = wrds_day_cache[era_name]
        recs = []
        prev_nn = prev_hyb = prev_bt = prev_tag = None
        prev_surr = None
        for idx_d, d in enumerate(days_sorted):
            _, q_d = day_chains[d]
            if len(q_d) < 30:
                continue
            q_cal = wbase.stratify_quotes(q_d, max_q=1600)
            ff_d = FastFourierSurface(q_d)
            iv_m_d = invert_bs_iv_vec(ff_d.y_mkt, ff_d.xs, ff_d.taus)
            ff_cal = FastFourierSurface(q_cal)

            # Evaluate next-day OOS from previous day
            oos_m = {}
            if prev_nn is not None:
                vm_p = float(getattr(prev_surr[0], "_v_max", 0.5))
                v0_lim = round(0.95 * vm_p, 4) if vm_p > 0.35 else round(0.96 * vm_p, 4)
                v0_nn, _ = recalibrate_v0_neural(q_d, prev_nn, prev_surr, weight_mode="temp", v0_max=v0_lim)
                m_nn_f = compute_surface_metrics(ff_d.prices_heston(v0_nn, prev_nn["kappa"], prev_nn["theta"], prev_nn["xi"], prev_nn["rho"]), ff_d, iv_m_d)
                m_nn_s = compute_surface_metrics(eval_surrogate_on_ff(prev_surr[0], ff_d, {**prev_nn, "v0": v0_nn}), ff_d, iv_m_d)
                v0_hyb, _ = recalibrate_v0_fourier(ff_d, prev_hyb, weight_mode="temp", v0_max=0.95)
                m_hyb = compute_surface_metrics(ff_d.prices_heston(v0_hyb, prev_hyb["kappa"], prev_hyb["theta"], prev_hyb["xi"], prev_hyb["rho"]), ff_d, iv_m_d)
                v0_bt, _ = recalibrate_v0_fourier(ff_d, prev_bt, weight_mode="temp", v0_max=0.95, is_bates=True)
                m_bt = compute_surface_metrics(ff_d.prices_bates(v0_bt, prev_bt["kappa"], prev_bt["theta"], prev_bt["xi"], prev_bt["rho"], prev_bt["lam"], prev_bt["mu_j"], prev_bt["sig_j"]), ff_d, iv_m_d)
                oos_m = {
                    "nn_fourier_bps": m_nn_f["rmse_bps"], "nn_fourier_iv": m_nn_f["iv_rmse_volpts"], "nn_fourier_ba": m_nn_f["inside_ba_pct"],
                    "nn_surr_bps": m_nn_s["rmse_bps"], "nn_surr_iv": m_nn_s["iv_rmse_volpts"], "nn_surr_ba": m_nn_s["inside_ba_pct"],
                    "hybrid_bps": m_hyb["rmse_bps"], "hybrid_iv": m_hyb["iv_rmse_volpts"], "hybrid_ba": m_hyb["inside_ba_pct"],
                    "bates_hybrid_bps": m_bt["rmse_bps"], "bates_hybrid_iv": m_bt["iv_rmse_volpts"], "bates_hybrid_ba": m_bt["inside_ba_pct"],
                }

            c_nn, s_d, tag_d = calibrate_observable_router(q_cal, surr_bank, weight_mode="temp", n_starts=8, adam_steps=55, lbfgs_iter=25, seed=idx_d)
            vm_d = float(getattr(s_d[0], "_v_max", 0.5))
            v0_lim_d = round(0.95 * vm_d, 4) if vm_d > 0.35 else round(0.96 * vm_d, 4)
            b_d = box_to_bounds(s_d[1], v0_lim_d)
            c_hyb = polish_hybrid_heston(ff_cal, c_nn, b_d, weight_mode="temp", maxiter=6)
            bt_b = bates_box_to_bounds(bates_13d[1], max(v0_lim_d, 0.35))
            c_bt_p = calibrate_bates_pure_surrogate(q_cal, bates_13d, heston_warm=c_nn, v0_bounds=(0.002, max(v0_lim_d, 0.35)), n_starts=6, adam_steps=45, lbfgs_iter=25, seed=idx_d)
            c_bt_h = polish_hybrid_bates(ff_cal, c_bt_p, bt_b, maxiter=6)
            recs.append({
                "date": d,
                "n_quotes": len(q_d),
                "surrogate": tag_d,
                "spot_vol_pct": round(100.0 * math.sqrt(c_hyb["v0"]), 2),
                "feller_ratio": round((c_hyb["xi"] ** 2) / max(2.0 * c_hyb["kappa"] * c_hyb["theta"], 1e-12), 2),
                "bates_lam": round(c_bt_h["lam"], 4),
                "bates_mu_j": round(c_bt_h["mu_j"], 4),
                "nn_sec": c_nn["calib_sec"],
                "hyb_sec": c_hyb["calib_sec"],
                "oos": oos_m,
            })
            prev_nn, prev_hyb, prev_bt, prev_surr, prev_tag = c_nn, c_hyb, c_bt_h, s_d, tag_d

        oos_recs = [r["oos"] for r in recs if r["oos"]]
        m_summ = {
            "n_days": len(recs),
            "feller_violated_days": sum(1 for r in recs if r["feller_ratio"] > 1.0),
            "median_nn_fourier_oos_bps": round(float(np.median([x["nn_fourier_bps"] for x in oos_recs])), 2),
            "median_nn_surr_oos_bps": round(float(np.median([x["nn_surr_bps"] for x in oos_recs])), 2),
            "median_hybrid_oos_bps": round(float(np.median([x["hybrid_bps"] for x in oos_recs])), 2),
            "median_bates_hybrid_oos_bps": round(float(np.median([x["bates_hybrid_bps"] for x in oos_recs])), 2),
            "median_hybrid_oos_iv": round(float(np.median([x["hybrid_iv"] for x in oos_recs])), 3),
            "median_bates_hybrid_oos_iv": round(float(np.median([x["bates_hybrid_iv"] for x in oos_recs])), 3),
            "mean_hybrid_inside_ba_pct": round(float(np.mean([x["hybrid_ba"] for x in oos_recs])), 2),
            "mean_bates_hybrid_inside_ba_pct": round(float(np.mean([x["bates_hybrid_ba"] for x in oos_recs])), 2),
            "mean_bates_lam": round(float(np.mean([r["bates_lam"] for r in recs])), 3),
            "max_bates_lam": round(float(np.max([r["bates_lam"] for r in recs])), 3),
            "daily": recs,
        }
        wrds_months[m_key] = m_summ
        print(
            f"  [{m_key}] N={len(recs)}d | Med OOS bps: NN-Four={m_summ['median_nn_fourier_oos_bps']} "
            f"NN-Surr={m_summ['median_nn_surr_oos_bps']} HYB={m_summ['median_hybrid_oos_bps']} "
            f"Bates-HYB={m_summ['median_bates_hybrid_oos_bps']} | Mean lam={m_summ['mean_bates_lam']} (max {m_summ['max_bates_lam']})",
            flush=True,
        )

    return {
        "archive_168d": {
            "n_days": len(valid_days),
            "mean_sec_nn": round(t_all_nn / len(valid_days), 3),
            "mean_sec_hybrid": round(t_all_hyb / len(valid_days), 3),
            "mean_sec_fl_warm": round(t_all_flw / len(valid_days), 3),
            "mean_sec_fl_cold": round(float(np.mean(t_cold_samples)), 3),
            "total_sec_nn": round(t_all_nn, 2),
            "total_sec_hybrid": round(t_all_hyb, 2),
            "total_sec_fl_warm": round(t_all_flw, 2),
            "stability": {
                "nn_temp": _param_stability_stats(nn_daily, wide_box, 0.475),
                "hybrid_temp": _param_stability_stats(hyb_daily, wide_box, 0.475),
                "fl_warm": _param_stability_stats(fl_warm_daily, wide_box, 0.475),
            },
            "horizons": horizons,
            "daily_params_nn": nn_daily,
            "daily_params_hyb": hyb_daily,
            "daily_params_flw": fl_warm_daily,
            "daily_h1_series": daily_h1_series,
        },
        "wrds_continuous_months": wrds_months,
    }


# ==============================================================================
# 8. Stage 5: Live Cboe Nov 2026 Multi-Resolution Evaluation
# ==============================================================================

def run_stage5_live_cboe(live_bundle, surr_bank, bates_13d) -> dict[str, Any]:
    print("\n[Stage 5] Evaluating Live Cboe SPX/SPXW Chain (Nov 19, 2026) with Multi-Resolution Suite...", flush=True)
    slices, q_all, q_cal_band = live_bundle
    holdout_taus = {round(slices[1]["tau"], 6), round(slices[3]["tau"], 6), round(slices[5]["tau"], 6)}
    q_in = [q for q in q_cal_band if round(q[0], 6) not in holdout_taus]
    q_out = [q for q in q_cal_band if round(q[0], 6) in holdout_taus]
    ff_in = FastFourierSurface(q_in)
    ff_out = FastFourierSurface(q_out)
    iv_out = invert_bs_iv_vec(ff_out.y_mkt, ff_out.xs, ff_out.taus)
    ff_full = FastFourierSurface(q_cal_band)
    iv_full = invert_bs_iv_vec(ff_full.y_mkt, ff_full.xs, ff_full.taus)

    # Observable router on 5 in-sample expiries -> 3 held-out unseen expiries
    nn_sp, surr_sp, tag_sp = calibrate_observable_router(q_in, surr_bank, weight_mode="temp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0)
    vm_sp = float(getattr(surr_sp[0], "_v_max", 0.5))
    v0_lim = round(0.95 * vm_sp, 4) if vm_sp > 0.35 else round(0.96 * vm_sp, 4)
    b_sp = box_to_bounds(surr_sp[1], v0_lim)
    hyb_sp = polish_hybrid_heston(ff_in, nn_sp, b_sp, weight_mode="temp", maxiter=6)
    fl_sp = calibrate_fourier_lbfgs(ff_in, q_in, b_sp, weight_mode="temp", n_starts=4, maxiter=35)
    bt_b = bates_box_to_bounds(bates_13d[1], max(v0_lim, 0.35))
    bt_pure_sp = calibrate_bates_pure_surrogate(q_in, bates_13d, heston_warm=nn_sp, v0_bounds=(0.002, max(v0_lim, 0.35)), seed=0)
    bt_hyb_sp = polish_hybrid_bates(ff_in, bt_pure_sp, bt_b, maxiter=8)

    # Also evaluate narrow-box M3_param_plus for explicit box-ceiling ablation
    plus_surr = dc.load_surrogate(dc.DEFAULT_PARAM_CKPT)
    nn_plus_sp = calibrate_neural_heston(q_in, plus_surr, weight_mode="temp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0)

    def _score_live(p_d, ff_t, iv_t, surr_o=None, is_b=False):
        if is_b:
            pf = ff_t.prices_bates(p_d["v0"], p_d["kappa"], p_d["theta"], p_d["xi"], p_d["rho"], p_d["lam"], p_d["mu_j"], p_d["sig_j"])
        else:
            pf = ff_t.prices_heston(p_d["v0"], p_d["kappa"], p_d["theta"], p_d["xi"], p_d["rho"])
        res = {"fourier": compute_surface_metrics(pf, ff_t, iv_t)}
        if surr_o is not None:
            ps = eval_surrogate_on_ff(surr_o[0], ff_t, p_d, is_bates=is_b)
            res["surrogate"] = compute_surface_metrics(ps, ff_t, iv_t)
            res["surr_vs_fourier_bps"] = round(float(np.sqrt(np.mean((ps - pf) ** 2)) * 1e4), 2)
        return res

    # Full 8-expiry surface fit
    nn_full, surr_full, tag_full = calibrate_observable_router(q_cal_band, surr_bank, weight_mode="temp", n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0)
    vm_f = float(getattr(surr_full[0], "_v_max", 0.5))
    b_full = box_to_bounds(surr_full[1], round(0.95 * vm_f, 4) if vm_f > 0.35 else round(0.96 * vm_f, 4))
    hyb_full = polish_hybrid_heston(ff_full, nn_full, b_full, weight_mode="temp", maxiter=6)
    fl_full = calibrate_fourier_lbfgs(ff_full, q_cal_band, b_full, weight_mode="temp", n_starts=4, maxiter=35)

    split_out = {
        "n_in": len(q_in), "n_out": len(q_out), "surrogate_routed": tag_sp,
        "M3_param_plus_narrow": {"params": nn_plus_sp, "oos": _score_live(nn_plus_sp, ff_out, iv_out, plus_surr)},
        "Neural_Routed": {"params": nn_sp, "oos": _score_live(nn_sp, ff_out, iv_out, surr_sp)},
        "Hybrid_2Stage": {"params": hyb_sp, "oos": _score_live(hyb_sp, ff_out, iv_out)},
        "Fourier_LBFGS": {"params": fl_sp, "oos": _score_live(fl_sp, ff_out, iv_out)},
        "Bates_13D_Pure": {"params": bt_pure_sp, "oos": _score_live(bt_pure_sp, ff_out, iv_out, bates_13d, is_b=True)},
        "Bates_13D_Hybrid": {"params": bt_hyb_sp, "oos": _score_live(bt_hyb_sp, ff_out, iv_out, is_b=True)},
    }
    full_out = {
        "n_quotes": len(q_cal_band), "surrogate_routed": tag_full,
        "Neural_Routed": {"params": nn_full, "fit": _score_live(nn_full, ff_full, iv_full, surr_full)},
        "Hybrid_2Stage": {"params": hyb_full, "fit": _score_live(hyb_full, ff_full, iv_full)},
        "Fourier_LBFGS": {"params": fl_full, "fit": _score_live(fl_full, ff_full, iv_full)},
    }
    print(
        f"  [Live Nov 2026 Split 5->3 exp] Narrow+={split_out['M3_param_plus_narrow']['oos']['fourier']['rmse_bps']}bps | "
        f"Routed ({tag_sp})={split_out['Neural_Routed']['oos']['fourier']['rmse_bps']}bps (surr={split_out['Neural_Routed']['oos']['surrogate']['rmse_bps']}bps, {nn_sp['calib_sec']}s) | "
        f"Hybrid={split_out['Hybrid_2Stage']['oos']['fourier']['rmse_bps']}bps ({hyb_sp['calib_sec']}s) | "
        f"FL={split_out['Fourier_LBFGS']['oos']['fourier']['rmse_bps']}bps ({fl_sp['calib_sec']}s) | "
        f"Bates-HYB={split_out['Bates_13D_Hybrid']['oos']['fourier']['rmse_bps']}bps",
        flush=True,
    )
    return {"cross_maturity_split": split_out, "full_chain": full_out, "slices": [
        {"expiry": s["expiry"], "series": s["series"], "tau": round(s["tau"], 5), "F": round(s["F"], 2), "D": round(s["D"], 6), "r2": round(s["r2"], 8), "held_out": round(s["tau"], 6) in holdout_taus}
        for s in slices
    ]}


# ==============================================================================
# 9. Stage 6: 4 Dedicated Publication-Grade Vector PDFs (paper/papers/figs_p2/)
# ==============================================================================

def generate_figures(report: dict[str, Any], live_bundle, surr_bank, bates_13d) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    print("\n[Stage 6] Generating 4 Dedicated Vector PDF Figures in paper/papers/figs_p2/...", flush=True)

    # ---- Figure 1: 2x2 Factorial Decomposition + Speed/Amortization Break-Even ----
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"wspace": 0.25, "width_ratios": [1.35, 1.0]})
    eras_9 = [e for e in report["stage2_factorial"]["eras"] if not e["is_yen_carry"]]
    x = np.arange(len(eras_9))
    w = 0.155
    vals_flu = [e["methods"]["fl_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9]
    vals_flt = [e["methods"]["fl_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9]
    vals_nnu = [e["methods"]["nn_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9]
    vals_nnt = [e["methods"]["nn_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9]
    vals_hyb = [e["methods"]["hybrid_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9]
    vals_bth = [e["methods"]["bates_hybrid"]["oos"]["fourier_rmse_bps"] for e in eras_9]

    ax0 = axes[0]
    ax0.bar(x - 2.5 * w, vals_flu, w, color="#9ecae1", edgecolor="#2b5c8f", lw=0.5, label="Fourier-LBFGS (Untemp $s^{-2}$)")
    ax0.bar(x - 1.5 * w, vals_flt, w, color="#2b5c8f", label="Fourier-LBFGS (Temp $w^{\\mathrm{temp}}$)")
    ax0.bar(x - 0.5 * w, vals_nnu, w, color="#fdae6b", edgecolor="#c65d17", lw=0.5, label="Neural-10D (Untemp $s^{-2}$)")
    ax0.bar(x + 0.5 * w, vals_nnt, w, color="#e6550d", label="Neural-10D (Temp $w^{\\mathrm{temp}}$)")
    ax0.bar(x + 1.5 * w, vals_hyb, w, color="#31a354", label="Hybrid 2-Stage (NN $\\to$ 6 Fourier)")
    ax0.bar(x + 2.5 * w, vals_bth, w, color="#756bb1", label="Bates-13D Hybrid (SVJ)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([e["short_label"] for e in eras_9], fontsize=7.5)
    ax0.set_ylabel("Held-Out Week OOS RMSE (bps)")
    ax0.set_title("(a) Clean $2\\times 2$ Factorial & Hybrid OOS Decomposition (9 WRDS Eras)")
    ax0.set_ylim(0, max(max(vals_flu), max(vals_nnu)) * 1.24)
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)

    ax1 = axes[1]
    days_n = np.arange(1, 251)
    # Modern dense SPX chain daily calibration wall-clock costs (measured means!)
    s4 = report["stage4_continuous"]["archive_168d"]
    de_legacy_day = float(np.mean([e["legacy_spxw8_de_sec"] for e in eras_9[-4:] if e["legacy_spxw8_de_sec"]]))
    de_fast_day = float(np.mean([e["methods"]["de_temp"]["params"]["calib_sec"] for e in eras_9[-4:]]))
    fl_cold_day = s4["mean_sec_fl_cold"]
    fl_warm_day = s4["mean_sec_fl_warm"]
    nn_day = s4["mean_sec_nn"]
    hyb_day = s4["mean_sec_hybrid"]

    ax1.plot(days_n, days_n * de_legacy_day / 3600.0, color="#555555", ls="--", lw=1.7, label=f"Global DE + Std. Fourier ({de_legacy_day:.0f}s/d)")
    ax1.plot(days_n, days_n * de_fast_day / 3600.0, color="#2b5c8f", ls="-.", lw=1.7, label=f"Global DE + FastFourier ({de_fast_day:.1f}s/d)")
    ax1.plot(days_n, days_n * fl_cold_day / 3600.0, color="#17becf", lw=1.7, label=f"Cold 4-Start Fourier-LBFGS ({fl_cold_day:.2f}s/d)")
    ax1.plot(days_n, (1746.0 + days_n * nn_day) / 3600.0, color="#e6550d", lw=2.0, label=f"Pure Neural-10D (1,746s + {nn_day:.2f}s/d)")
    ax1.plot(days_n, (1746.0 + days_n * hyb_day) / 3600.0, color="#31a354", lw=2.0, label=f"Hybrid 2-Stage (1,746s + {hyb_day:.2f}s/d)")
    ax1.plot(days_n, (8001.0 + days_n * hyb_day) / 3600.0, color="#756bb1", ls=":", lw=1.9, label="Full 5-Surrogate Suite (2.22h + Hyb)")
    ax1.set_yscale("log")
    ax1.set_xlim(1, 250)
    ax1.set_ylim(0.01, 20.0)
    ax1.set_xlabel("Cumulative Dense SPX Trading Days ($N$)")
    ax1.set_ylabel("Cumulative CPU Hours (log scale)")
    ax1.set_title("(b) Offline Training Amortization & Break-Even Frontier")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(FIG_DIR, "fig_p2_1_factorial_and_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: BCC 3x3 Heatmap + Multi-Horizon Decay + Live Nov 2026 Held-Out Smile ----
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3), gridspec_kw={"wspace": 0.30})

    # Panel A: BCC 3x3 IV RMSE (vol pts) heatmap for Hybrid 2-Stage with % inside [Bid, Ask] annotated
    ax0 = axes[0]
    bcc_hyb = report["stage2_factorial"]["bcc_wrds_113k"]["hybrid_temp"]
    t_lbls = ["Short (<1m)", "Medium (1-6m)", "Long (>6m)"]
    m_lbls = ["OTM Put (K/F<0.95)", "ATM (0.95-1.05)", "OTM Call (K/F>1.05)"]
    mat_iv = np.zeros((3, 3))
    mat_ba = np.zeros((3, 3))
    for i, tl in enumerate(t_lbls):
        for j, ml in enumerate(m_lbls):
            cell = bcc_hyb[tl][ml]
            mat_iv[i, j] = cell["iv_rmse_vp"] if cell["iv_rmse_vp"] is not None else np.nan
            mat_ba[i, j] = cell["inside_ba_pct"] if cell["inside_ba_pct"] is not None else np.nan
    im = ax0.imshow(mat_iv, cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=max(3.5, float(np.nanmax(mat_iv))))
    ax0.set_xticks([0, 1, 2])
    ax0.set_xticklabels(["OTM Put\n$K/F<0.95$", "ATM\n$0.95$–$1.05$", "OTM Call\n$K/F>1.05$"], fontsize=7.6)
    ax0.set_yticks([0, 1, 2])
    ax0.set_yticklabels(["Short\n(<1m)", "Med.\n(1–6m)", "Long\n(>6m)"], fontsize=7.8)
    for i in range(3):
        for j in range(3):
            txt_col = "white" if mat_iv[i, j] > 2.2 else "black"
            ax0.text(j, i, f"{mat_iv[i,j]:.2f} vp\n({mat_ba[i,j]:.0f}% BA)", ha="center", va="center", color=txt_col, fontsize=7.6, fontweight="bold")
    ax0.set_title("(a) BCC 3$\\times$3 Error Matrix (WRDS 113k OOS)")

    # Panel B: Multi-Horizon OOS Decay (h = 1, 5, 10, 20 trading days, 168-day archive)
    ax1 = axes[1]
    hs = [1, 5, 10, 20]
    hz = report["stage4_continuous"]["archive_168d"]["horizons"]
    for mk, col, mrk, lbl in [
        ("nn_surr", "#ff7f0e", "^--", "Neural-10D (Standalone Surr.)"),
        ("nn_fourier", "#e6550d", "o-", "Neural-10D (Fourier Eval.)"),
        ("hybrid", "#31a354", "s-", "Hybrid 2-Stage (NN$\\to$Fourier)"),
        ("fl_warm", "#2b5c8f", "d:", "Warm Fast-Fourier-LBFGS"),
    ]:
        ys_iv = [hz[f"h{h}"]["methods"][mk]["median_iv_vp"] for h in hs]
        ax1.plot(hs, ys_iv, mrk, color=col, lw=1.9, ms=5.2, label=lbl)
    ax1.set_xticks(hs)
    ax1.set_xticklabels(["1d", "5d", "10d", "20d"])
    ax1.set_xlabel("Forecast Horizon $h$ (Frozen $\\Theta_t^*$, 1D $v_0$ Re-Anchor)")
    ax1.set_ylabel("Median OOS BS IV RMSE (vol pts)")
    ax1.set_title("(b) Multi-Horizon OOS Decay (168d Archive)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel C: Live Cboe Nov 2026 Held-Out Unseen Expiry Smile (Mar 2027) vs Bid-Ask Band
    ax2 = axes[2]
    slices, _, q_cal_band = live_bundle
    sl_target = slices[3]  # Held-out Mar 2027 expiry
    tau_i = sl_target["tau"]
    q_sl = sorted([q for q in q_cal_band if abs(q[0] - tau_i) < 1e-6 and abs(q[1]) <= 0.28], key=lambda z: -z[1])
    xs_arr = np.array([q[1] for q in q_sl])
    kf_log = -xs_arr  # ln(K/F)
    ts_arr = np.full_like(xs_arr, tau_i)
    cm_arr = np.array([q[2] for q in q_sl])
    sp_arr = np.array([q[3] for q in q_sl])
    iv_mid = invert_bs_iv_vec(cm_arr, xs_arr, ts_arr) * 100.0
    iv_bid = invert_bs_iv_vec(np.maximum(cm_arr - 0.5 * sp_arr, 1e-9), xs_arr, ts_arr) * 100.0
    iv_ask = invert_bs_iv_vec(cm_arr + 0.5 * sp_arr, xs_arr, ts_arr) * 100.0

    ff_sl = FastFourierSurface(q_sl)
    # Match ordering of q_sl (ff_sl preserves slice order since single tau)
    st5 = report["stage5_live_cboe"]["cross_maturity_split"]
    p_nn = st5["Neural_Routed"]["params"]
    p_hyb = st5["Hybrid_2Stage"]["params"]
    p_bth = st5["Bates_13D_Hybrid"]["params"]
    p_plus = st5["M3_param_plus_narrow"]["params"]
    iv_nn_s = invert_bs_iv_vec(eval_surrogate_on_ff(surr_bank[st5["surrogate_routed"]][0], ff_sl, p_nn), ff_sl.xs, ff_sl.taus) * 100.0
    iv_hyb_f = invert_bs_iv_vec(ff_sl.prices_heston(p_hyb["v0"], p_hyb["kappa"], p_hyb["theta"], p_hyb["xi"], p_hyb["rho"]), ff_sl.xs, ff_sl.taus) * 100.0
    iv_bth_f = invert_bs_iv_vec(ff_sl.prices_bates(p_bth["v0"], p_bth["kappa"], p_bth["theta"], p_bth["xi"], p_bth["rho"], p_bth["lam"], p_bth["mu_j"], p_bth["sig_j"]), ff_sl.xs, ff_sl.taus) * 100.0
    iv_pl_f = invert_bs_iv_vec(ff_sl.prices_heston(p_plus["v0"], p_plus["kappa"], p_plus["theta"], p_plus["xi"], p_plus["rho"]), ff_sl.xs, ff_sl.taus) * 100.0

    ok = np.isfinite(iv_mid) & np.isfinite(iv_bid) & np.isfinite(iv_ask)
    ord_sl = np.argsort(-ff_sl.xs)
    ax2.fill_between(kf_log[ok], iv_bid[ok], iv_ask[ok], color="#cccccc", alpha=0.60, label="Cboe Bid–Ask Band")
    ax2.plot(-ff_sl.xs[ord_sl], iv_pl_f[ord_sl], ":", color="#d62728", lw=1.6, label="Narrow $\\xi \\leq 0.8$ (Capped)")
    ax2.plot(-ff_sl.xs[ord_sl], iv_nn_s[ord_sl], "--", color="#e6550d", lw=1.8, label="Routed Neural-10D (Surr.)")
    ax2.plot(-ff_sl.xs[ord_sl], iv_hyb_f[ord_sl], "-", color="#31a354", lw=2.0, label="Hybrid 2-Stage (Heston)")
    ax2.plot(-ff_sl.xs[ord_sl], iv_bth_f[ord_sl], "-.", color="#756bb1", lw=1.8, label="Bates-13D Hybrid (SVJ)")
    ax2.set_xlabel("Log-Strike Moneyness $\\ln(K/F)$")
    ax2.set_ylabel("Black–Scholes Implied Vol (%)")
    ax2.set_title(f"(c) Held-Out Live Expiry ({sl_target['expiry']})")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True)

    fig.savefig(os.path.join(FIG_DIR, "fig_p2_2_bcc_buckets_and_horizon.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: 168-Day Continuous Rolling Stability, Feller Violation & Bid-Ask Capture ----
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3), gridspec_kw={"wspace": 0.42})
    a168 = report["stage4_continuous"]["archive_168d"]
    p_nn_l = a168["daily_params_nn"]
    p_hyb_l = a168["daily_params_hyb"]
    p_flw_l = a168["daily_params_flw"]
    h1_l = a168["daily_h1_series"]
    idx_x = np.arange(len(p_nn_l))
    ticks = np.linspace(0, len(p_nn_l) - 1, 6, dtype=int)
    tlbls = [p_nn_l[i]["date"][2:] for i in ticks]

    ax0 = axes[0]
    vols = [100.0 * math.sqrt(r["v0"]) for r in p_hyb_l]
    f_rat = [(r["xi"] ** 2) / max(2.0 * r["kappa"] * r["theta"], 1e-12) for r in p_hyb_l]
    ax0.plot(idx_x, vols, color="#1f77b4", lw=1.7, label="Spot Vol $\\sqrt{v_0^*(t)}$ (%)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot(idx_x, f_rat, color="#d62728", lw=1.2, ls="--", alpha=0.82, label="Feller Ratio $\\xi^2/(2\\kappa\\theta)$")
    ax0_r.axhline(1.0, color="#333333", lw=0.8, ls=":")
    ax0.set_xticks(ticks); ax0.set_xticklabels(tlbls, rotation=18)
    ax0.set_ylabel("Spot Volatility (%)", color="#1f77b4")
    ax0_r.set_ylabel("Feller Ratio (>1 Violated)", color="#d62728")
    ax0.set_title("(a) 168d Spot Vol & 100% Feller Violation")
    ax0.grid(alpha=0.25)

    ax1 = axes[1]
    ax1.plot(idx_x, [r["xi"] for r in p_flw_l], color="#2b5c8f", lw=1.3, alpha=0.8, label="Warm Fourier-LBFGS $\\xi^*(t)$")
    ax1.plot(idx_x, [r["xi"] for r in p_hyb_l], color="#31a354", lw=1.6, label="Hybrid 2-Stage $\\xi^*(t)$")
    ax1.plot(idx_x, [r["xi"] for r in p_nn_l], color="#e6550d", lw=1.3, ls="--", alpha=0.9, label="Pure Neural-10D $\\xi^*(t)$")
    ax1.set_xticks(ticks); ax1.set_xticklabels(tlbls, rotation=18)
    ax1.set_ylabel("Calibrated Vol-of-Vol $\\xi^*(t)$")
    ax1.set_title("(b) Daily Parameter Stability Across 168 Days")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.2, frameon=True)

    ax2 = axes[2]
    idx_h1 = np.arange(1, len(p_nn_l))
    ax2.plot(idx_h1, [r["nn_surr_iv"] for r in h1_l], color="#ff7f0e", lw=1.2, alpha=0.75, label="Neural-10D (Standalone Surr.)")
    ax2.plot(idx_h1, [r["hybrid_iv"] for r in h1_l], color="#31a354", lw=1.6, label="Hybrid 2-Stage (Exact Fourier)")
    ax2.plot(idx_h1, [r["fl_warm_iv"] for r in h1_l], color="#2b5c8f", lw=1.2, ls="--", alpha=0.85, label="Warm Fourier-LBFGS")
    ax2.set_xticks(ticks); ax2.set_xticklabels(tlbls, rotation=18)
    ax2.set_ylabel("Next-Day OOS BS IV RMSE (vol pts)")
    ax2.set_title("(c) Rolling Next-Day OOS Implied Vol Fit")
    ax2.set_ylim(0.3, min(4.8, max(r["nn_surr_iv"] for r in h1_l) * 1.15))
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.1, frameon=True)

    fig.savefig(os.path.join(FIG_DIR, "fig_p2_3_rolling_stability_and_feller.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: March 2020 Bates Jump Activation & Supervised vs Label-Free Comparison ----
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.3), gridspec_kw={"wspace": 0.44})

    # Panel A: March 2020 COVID (22d) Daily OOS Heston vs Bates-13D + Jump Intensity lambda*(t)
    ax0 = axes[0]
    m20 = report["stage4_continuous"]["wrds_continuous_months"]["March_2020_COVID_22d"]["daily"]
    d_m20 = [r["date"][5:] for r in m20]
    x_m20 = np.arange(len(m20))
    oos_i = [i for i, r in enumerate(m20) if r["oos"]]
    ax0.plot(oos_i, [m20[i]["oos"]["hybrid_bps"] for i in oos_i], "o-", color="#31a354", lw=1.7, ms=3.8, label="Heston Hybrid OOS (bps)")
    ax0.plot(oos_i, [m20[i]["oos"]["bates_hybrid_bps"] for i in oos_i], "s-", color="#756bb1", lw=1.7, ms=3.8, label="Bates-13D Hybrid OOS (bps)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.bar(x_m20, [r["bates_lam"] for r in m20], width=0.48, color="#d62728", alpha=0.28, label="Jump Intensity $\\lambda^*(t)$")
    ax0.set_xticks(x_m20[::4]); ax0.set_xticklabels(d_m20[::4], rotation=20)
    ax0.set_ylabel("Next-Day OOS RMSE (bps)")
    ax0_r.set_ylabel("Calibrated Jump Intensity $\\lambda^*(t)$", color="#b22222")
    ax0.set_title("(a) Mar 2020 COVID: Jump Relief & $\\lambda^*(t)$")
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel B: August 2025 (21d) Calm Panel (Heston vs Bates + Bid-Ask Capture)
    ax1 = axes[1]
    a25 = report["stage4_continuous"]["wrds_continuous_months"]["August_2025_21d"]["daily"]
    d_a25 = [r["date"][5:] for r in a25]
    x_a25 = np.arange(len(a25))
    oos_25 = [i for i, r in enumerate(a25) if r["oos"]]
    ax1.plot(oos_25, [a25[i]["oos"]["nn_surr_bps"] for i in oos_25], "^--", color="#ff7f0e", lw=1.4, ms=3.5, label="Neural-10D Surr. (bps)")
    ax1.plot(oos_25, [a25[i]["oos"]["hybrid_bps"] for i in oos_25], "s-", color="#31a354", lw=1.7, ms=3.8, label="Hybrid 2-Stage (bps)")
    ax1.plot(oos_25, [a25[i]["oos"]["bates_hybrid_bps"] for i in oos_25], "d:", color="#756bb1", lw=1.5, ms=3.6, label="Bates-13D Hybrid (bps)")
    ax1.set_xticks(x_a25[::4]); ax1.set_xticklabels(d_a25[::4], rotation=20)
    ax1.set_ylabel("Next-Day OOS RMSE (bps)")
    ax1.set_ylim(6.5, 19.8)
    ax1.set_title("(b) Aug 2025 Calm Panel (21d, 176k Quotes)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True)

    # Panel C: Supervised 50k MLP (Sup-Raw, Sup-CV) vs Label-Free CV-RBA-PINN (P2 Feller-Violated Greeks)
    ax2 = axes[2]
    zs_p2 = report["stage3_supervised"]["zeroshot_875pt"]["P2_FellerBad"]
    g_keys = [("c", "Price"), ("gam", "Gamma"), ("cv", "Vega"), ("cxv", "Vanna"), ("cvv", "Volga")]
    xg_p = np.arange(len(g_keys))
    wb = 0.25
    ax2.bar(xg_p - wb, [zs_p2["Sup_Raw_MLP"][k] for k, _ in g_keys], wb, color="#d62728", label="Sup-Raw MLP (50k labels)")
    ax2.bar(xg_p, [zs_p2["Sup_CV_MLP"][k] for k, _ in g_keys], wb, color="#1f77b4", label="Sup-CV MLP (50k labels)")
    ax2.bar(xg_p + wb, [zs_p2["CV_RBA_PINN_Wide"][k] for k, _ in g_keys], wb, color="#31a354", label="CV-RBA-PINN (0 labels)")
    ax2.set_yscale("log")
    ax2.set_xticks(xg_p)
    ax2.set_xticklabels([lbl for _, lbl in g_keys])
    ax2.set_ylabel("875-pt Relative $\\ell_2$ RMSE (log scale)")
    ax2.set_title("(c) Supervised MLPs vs. Label-Free PINN (P2)")
    ax2.set_ylim(8e-4, 90.0)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(FIG_DIR, "fig_p2_4_crisis_regimes_and_supervised.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved 4 vector PDFs to {FIG_DIR}/", flush=True)


# ==============================================================================
# 10. Main Orchestrator with Stage Cache
# ==============================================================================

def main():
    t_start = time.perf_counter()
    cache = {}
    if os.path.exists(CACHE_PKL):
        try:
            with open(CACHE_PKL, "rb") as f:
                cache = pickle.load(f)
            print(f"Loaded stage cache from {CACHE_PKL} with keys {list(cache.keys())}", flush=True)
        except Exception:
            cache = {}

    surr_bank = {
        "M3_param_wide": dc.load_surrogate(opt2.WIDE_CKPT),
        "M3_param_crisis_v2": dc.load_surrogate(opt2.CRISIS_V2_CKPT),
        "M3_param_wide_m192": dc.load_surrogate(rda.WIDE_M192_CKPT),
        "M3_param_crisis_m192": dc.load_surrogate(rda.CRISIS_M192_CKPT),
    }
    bates_13d = cpb.load_bates_surrogate()

    # One-step autograd warmup so first benchmarked era excludes JIT/graph setup
    _ = calibrate_neural_heston(
        [(0.1, 0.0, 0.025, 0.001), (0.25, 0.05, 0.07, 0.001)],
        surr_bank["M3_param_wide"], n_starts=2, adam_steps=2, lbfgs_iter=2,
    )

    stage1_pkl = "/tmp/paper2_jef_stage1.pkl"
    if os.path.exists(stage1_pkl):
        with open(stage1_pkl, "rb") as f:
            stage1_attr, wrds_day_cache, archive_chains, live_bundle = pickle.load(f)
        print(f"Loaded Stage 1 market data cache from {stage1_pkl}", flush=True)
    else:
        stage1_attr, wrds_day_cache, archive_chains, live_bundle = run_stage1_attrition()
        with open(stage1_pkl, "wb") as f:
            pickle.dump((stage1_attr, wrds_day_cache, archive_chains, live_bundle), f)

    if "stage2" not in cache:
        cache["stage2"] = run_stage2_factorial_wrds_and_yen(wrds_day_cache, archive_chains, surr_bank, bates_13d)
        with open(CACHE_PKL, "wb") as f:
            pickle.dump(cache, f)

    if "stage3" not in cache:
        cache["stage3"] = run_stage3_supervised_baseline(wrds_day_cache, surr_bank["M3_param_wide"])
        with open(CACHE_PKL, "wb") as f:
            pickle.dump(cache, f)

    if "stage4" not in cache:
        cache["stage4"] = run_stage4_continuous_panels(archive_chains, wrds_day_cache, surr_bank, bates_13d)
        with open(CACHE_PKL, "wb") as f:
            pickle.dump(cache, f)

    if "stage5" not in cache:
        cache["stage5"] = run_stage5_live_cboe(live_bundle, surr_bank, bates_13d)
        with open(CACHE_PKL, "wb") as f:
            pickle.dump(cache, f)

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "stage1_attrition": stage1_attr,
        "stage2_factorial": cache["stage2"],
        "stage3_supervised": cache["stage3"],
        "stage4_continuous": cache["stage4"],
        "stage5_live_cboe": cache["stage5"],
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {OUT_JSON} (total elapsed {report['total_runtime_sec']}s)", flush=True)

    generate_figures(report, live_bundle, surr_bank, bates_13d)
    print("\nPAPER 2 (JEF) CALIBRATION & ECONOMETRIC SUITE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
