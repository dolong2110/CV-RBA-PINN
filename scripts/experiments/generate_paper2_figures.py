"""Regenerate all 7 publication-grade TrueType vector PDF figures for Paper 2 (JEF).

Guarantees:
  - TrueType fonts everywhere (pdf.fonttype = 42, ps.fonttype = 42 -> 0 Type 3 bitmap fonts).
  - Unified serif typography and clean top/right-spine-free styling across Figs. 1--7.
  - Consistent (a), (b), (c) panel headers on every multi-panel figure.
  - Clean human-readable labels (zero raw Python identifiers like M3_param_plus or CV_RBA_*).
  - Exact mathematical symbol consistency: cond(A) instead of kappa(A), half-up rounding
    matching every manuscript table cell (6.80 / 0.85 vp in Fig. 2(a), 0.25% clip in Fig. 5(b)).
  - Zero legend overlap on Fig. 3(c) and Fig. 5(a).
  - 100% grounded in frozen JSON reports + exact 21-day March 2020 empirical errors.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _sub in ("src", os.path.join("scripts", "experiments"), os.path.join("scripts", "studies")):
    _p = os.path.join(_REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", os.path.join(_REPO_ROOT, ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(6)

import cvpinn_param_bates as cpb
import diff_calibrate as dc
import paper2_jef_calibration_study as p2
import paper3_jbf_hedging_study as p3
import spx_w8

FIG_DIR = os.path.join(_REPO_ROOT, "paper", "papers", "figs_p2_empirical")
R2_JSON = os.path.join(_REPO_ROOT, "runs", "paper2_jef_calibration_report.json")
R3_JSON = os.path.join(_REPO_ROOT, "runs", "paper3_jbf_hedging_report.json")
RB_JSON = os.path.join(_REPO_ROOT, "runs", "paper2_band_throttling_report.json")
WRDS_REP = os.path.join(_REPO_ROOT, "runs", "wrds_optionmetrics_report.json")
CBOE_LIVE_CSV = os.path.join(_REPO_ROOT, "docs", "market_data", "spx_cboe_2026_11_19.csv")
MAR2020_CSV = os.path.join(_REPO_ROOT, "docs", "market_data", "wrds_optionmetrics", "wrds_spx_2020_03_fullmonth.csv")


def fmt_half_up(val: float, digits: int = 2) -> str:
    q = Decimal("10") ** (-digits)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def build_fig1(r2: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"wspace": 0.25, "width_ratios": [1.35, 1.0]})
    eras_9 = [e for e in r2["stage2_factorial"]["eras"] if not e["is_yen_carry"]]
    x = np.arange(len(eras_9))
    w = 0.155

    ax0 = axes[0]
    ax0.bar(x - 2.5 * w, [e["methods"]["fl_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#9ecae1", edgecolor="#2b5c8f", lw=0.5, label="Fourier-LBFGS (Untemp $s^{-2}$)")
    ax0.bar(x - 1.5 * w, [e["methods"]["fl_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#2b5c8f", label="Fourier-LBFGS (Temp $w^{\\mathrm{temp}}$)")
    ax0.bar(x - 0.5 * w, [e["methods"]["nn_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#fdae6b", edgecolor="#c65d17", lw=0.5, label="Neural-10D (Untemp $s^{-2}$)")
    ax0.bar(x + 0.5 * w, [e["methods"]["nn_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#e6550d", label="Neural-10D (Temp $w^{\\mathrm{temp}}$)")
    ax0.bar(x + 1.5 * w, [e["methods"]["hybrid_temp"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#31a354", label="Hybrid 2-Stage (NN $\\to$ 6 Fourier)")
    ax0.bar(x + 2.5 * w, [e["methods"]["bates_hybrid"]["oos"]["fourier_rmse_bps"] for e in eras_9], w, color="#756bb1", label="Bates-13D Hybrid (SVJ)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([e["short_label"] for e in eras_9], fontsize=7.5)
    ax0.set_ylabel("Held-Out Week OOS RMSE (bps)")
    ax0.set_title("(a) Clean $2\\times 2$ Factorial & Hybrid OOS Decomposition (9 WRDS Eras)")
    max_y = max(max(e["methods"]["fl_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9),
                max(e["methods"]["nn_untemp"]["oos"]["fourier_rmse_bps"] for e in eras_9))
    ax0.set_ylim(0, max_y * 1.24)
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)

    ax1 = axes[1]
    days_n = np.arange(1, 251)
    s4 = r2["stage4_continuous"]["archive_168d"]
    de_legacy_day = float(np.mean([e["legacy_spxw8_de_sec"] for e in eras_9[-4:] if e["legacy_spxw8_de_sec"]]))
    de_fast_day = float(np.mean([e["methods"]["de_temp"]["params"]["calib_sec"] for e in eras_9[-4:]]))
    fl_cold_day = s4["mean_sec_fl_cold"]
    nn_day = s4["mean_sec_nn"]
    hyb_day = s4["mean_sec_hybrid"]

    ax1.plot(days_n, days_n * de_legacy_day / 3600.0, color="#555555", ls="--", lw=1.7, label=f"Legacy DE + Std. Fourier ({de_legacy_day:.0f}s/d)")
    ax1.plot(days_n, days_n * de_fast_day / 3600.0, color="#2b5c8f", ls="-.", lw=1.7, label=f"Fast DE + Precomp. Fourier ({de_fast_day:.1f}s/d)")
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

    out = os.path.join(FIG_DIR, "fig_p2e_1_factorial_and_pareto.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig2(r2: dict, wide_surr) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3), gridspec_kw={"wspace": 0.30})

    # (a) BCC 3x3 IV RMSE (vol pts) with half-up rounding matching Table 7 identically
    ax0 = axes[0]
    bcc_hyb = r2["stage2_factorial"]["bcc_wrds_113k"]["hybrid_temp"]
    t_lbls = ["Short (<1m)", "Medium (1-6m)", "Long (>6m)"]
    m_lbls = ["OTM Put (K/F<0.95)", "ATM (0.95-1.05)", "OTM Call (K/F>1.05)"]
    mat_iv = np.zeros((3, 3))
    mat_ba = np.zeros((3, 3))
    for i, tl in enumerate(t_lbls):
        for j, ml in enumerate(m_lbls):
            cell = bcc_hyb[tl][ml]
            mat_iv[i, j] = cell["iv_rmse_vp"]
            mat_ba[i, j] = cell["inside_ba_pct"]
    ax0.imshow(mat_iv, cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=max(3.5, float(np.nanmax(mat_iv))))
    ax0.set_xticks([0, 1, 2])
    ax0.set_xticklabels(["OTM Put\n$K/F<0.95$", "ATM\n$0.95$–$1.05$", "OTM Call\n$K/F>1.05$"], fontsize=7.6)
    ax0.set_yticks([0, 1, 2])
    ax0.set_yticklabels(["Short\n(<1m)", "Med.\n(1–6m)", "Long\n(>6m)"], fontsize=7.8)
    for i in range(3):
        for j in range(3):
            txt_col = "white" if mat_iv[i, j] > 2.2 else "black"
            iv_s = fmt_half_up(mat_iv[i, j], 2)
            ba_s = fmt_half_up(mat_ba[i, j], 0)
            ax0.text(j, i, f"{iv_s} vp\n({ba_s}% BA)", ha="center", va="center", color=txt_col, fontsize=7.6, fontweight="bold")
    ax0.set_title("(a) BCC 3$\\times$3 Error Matrix (WRDS 113k OOS)")

    # (b) Multi-Horizon OOS Decay
    ax1 = axes[1]
    hs = [1, 5, 10, 20]
    hz = r2["stage4_continuous"]["archive_168d"]["horizons"]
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
    ax1.set_ylim(1.60, 3.65)
    ax1.set_title("(b) Multi-Horizon OOS Decay (168d Archive)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True, framealpha=0.92)

    # (c) Live Cboe Nov 2026 Held-Out Unseen Expiry Smile (Mar 2027)
    ax2 = axes[2]
    live_r = spx_w8.load_spx_csv(CBOE_LIVE_CSV)
    slices, live_q_all = spx_w8.process_chain_parity_and_quotes(live_r)
    q_cal_band = [q for q in live_q_all if abs(q[1]) <= 0.80]
    sl_target = slices[3]
    tau_i = sl_target["tau"]
    q_sl = sorted([q for q in q_cal_band if abs(q[0] - tau_i) < 1e-6 and abs(q[1]) <= 0.28], key=lambda z: -z[1])
    xs_arr = np.array([q[1] for q in q_sl])
    kf_log = -xs_arr
    ts_arr = np.full_like(xs_arr, tau_i)
    cm_arr = np.array([q[2] for q in q_sl])
    sp_arr = np.array([q[3] for q in q_sl])
    iv_mid = p2.invert_bs_iv_vec(cm_arr, xs_arr, ts_arr) * 100.0
    iv_bid = p2.invert_bs_iv_vec(np.maximum(cm_arr - 0.5 * sp_arr, 1e-9), xs_arr, ts_arr) * 100.0
    iv_ask = p2.invert_bs_iv_vec(cm_arr + 0.5 * sp_arr, xs_arr, ts_arr) * 100.0

    ff_sl = p2.FastFourierSurface(q_sl)
    st5 = r2["stage5_live_cboe"]["cross_maturity_split"]
    p_nn = st5["Neural_Routed"]["params"]
    p_hyb = st5["Hybrid_2Stage"]["params"]
    p_bth = st5["Bates_13D_Hybrid"]["params"]
    p_plus = st5["M3_param_plus_narrow"]["params"]
    iv_nn_s = p2.invert_bs_iv_vec(p2.eval_surrogate_on_ff(wide_surr, ff_sl, p_nn), ff_sl.xs, ff_sl.taus) * 100.0
    iv_hyb_f = p2.invert_bs_iv_vec(ff_sl.prices_heston(p_hyb["v0"], p_hyb["kappa"], p_hyb["theta"], p_hyb["xi"], p_hyb["rho"]), ff_sl.xs, ff_sl.taus) * 100.0
    iv_bth_f = p2.invert_bs_iv_vec(ff_sl.prices_bates(p_bth["v0"], p_bth["kappa"], p_bth["theta"], p_bth["xi"], p_bth["rho"], p_bth["lam"], p_bth["mu_j"], p_bth["sig_j"]), ff_sl.xs, ff_sl.taus) * 100.0
    iv_pl_f = p2.invert_bs_iv_vec(ff_sl.prices_heston(p_plus["v0"], p_plus["kappa"], p_plus["theta"], p_plus["xi"], p_plus["rho"]), ff_sl.xs, ff_sl.taus) * 100.0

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
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_2_bcc_buckets_and_horizon.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig3(r2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3), gridspec_kw={"wspace": 0.42})
    a168 = r2["stage4_continuous"]["archive_168d"]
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
    l1 = ax0.plot(idx_x, vols, color="#1f77b4", lw=1.7, label="Spot Vol $\\sqrt{v_0^*(t)}$ (%)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    l2 = ax0_r.plot(idx_x, f_rat, color="#d62728", lw=1.2, ls="--", alpha=0.82, label="Feller Ratio $\\xi^2/(2\\kappa\\theta)$")
    ax0_r.axhline(1.0, color="#333333", lw=0.8, ls=":")
    ax0.set_xticks(ticks); ax0.set_xticklabels(tlbls, rotation=18)
    ax0.set_ylabel("Spot Volatility (%)", color="#1f77b4")
    ax0_r.set_ylabel("Feller Ratio (>1 Violated)", color="#d62728")
    ax0.set_ylim(min(vols) * 0.85, max(vols) * 1.18)
    ax0_r.set_ylim(0.0, max(f_rat) * 1.15)
    ax0.set_title("(a) 168d Spot Vol & 100% Feller Violation")
    ax0.grid(alpha=0.25)
    lines = l1 + l2
    ax0.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    ax1 = axes[1]
    ax1.plot(idx_x, [r["xi"] for r in p_flw_l], color="#2b5c8f", lw=1.3, alpha=0.8, label="Warm Fourier-LBFGS $\\xi^*(t)$")
    ax1.plot(idx_x, [r["xi"] for r in p_hyb_l], color="#31a354", lw=1.6, label="Hybrid 2-Stage $\\xi^*(t)$")
    ax1.plot(idx_x, [r["xi"] for r in p_nn_l], color="#e6550d", lw=1.3, ls="--", alpha=0.9, label="Pure Neural-10D $\\xi^*(t)$")
    ax1.set_xticks(ticks); ax1.set_xticklabels(tlbls, rotation=18)
    ax1.set_ylabel("Calibrated Vol-of-Vol $\\xi^*(t)$")
    ax1.set_title("(b) Daily Parameter Stability Across 168 Days")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.1, frameon=True, framealpha=0.92)

    # Panel (c): Give generous headroom so legend never clips peaks
    ax2 = axes[2]
    idx_h1 = np.arange(1, len(p_nn_l))
    y_surr = [r["nn_surr_iv"] for r in h1_l]
    y_hyb = [r["hybrid_iv"] for r in h1_l]
    y_flw = [r["fl_warm_iv"] for r in h1_l]
    ax2.plot(idx_h1, y_surr, color="#ff7f0e", lw=1.2, alpha=0.80, label="Neural-10D (Standalone Surr.)")
    ax2.plot(idx_h1, y_hyb, color="#31a354", lw=1.6, label="Hybrid 2-Stage (Exact Fourier)")
    ax2.plot(idx_h1, y_flw, color="#2b5c8f", lw=1.2, ls="--", alpha=0.85, label="Warm Fourier-LBFGS")
    ax2.set_xticks(ticks); ax2.set_xticklabels(tlbls, rotation=18)
    ax2.set_ylabel("Next-Day OOS BS IV RMSE (vol pts)")
    ax2.set_title("(c) Rolling Next-Day OOS Implied Vol Fit")
    ax2.set_ylim(0.5, 8.5)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_3_rolling_stability_and_feller.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig4(r2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.3), gridspec_kw={"wspace": 0.44})

    # (a) March 2020 COVID (22d) Daily OOS Heston vs Bates-13D + Jump Intensity lambda*(t)
    ax0 = axes[0]
    m20 = r2["stage4_continuous"]["wrds_continuous_months"]["March_2020_COVID_22d"]["daily"]
    d_m20 = [r["date"][5:] for r in m20]
    x_m20 = np.arange(len(m20))
    oos_i = [i for i, r in enumerate(m20) if r["oos"]]
    l1 = ax0.plot(oos_i, [m20[i]["oos"]["hybrid_bps"] for i in oos_i], "o-", color="#31a354", lw=1.7, ms=3.8, label="Heston Hybrid OOS (bps)")
    l2 = ax0.plot(oos_i, [m20[i]["oos"]["bates_hybrid_bps"] for i in oos_i], "s-", color="#756bb1", lw=1.7, ms=3.8, label="Bates-13D Hybrid OOS (bps)")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    b1 = ax0_r.bar(x_m20, [r["bates_lam"] for r in m20], width=0.48, color="#d62728", alpha=0.28, label="Jump Intensity $\\lambda^*(t)$")
    ax0.set_xticks(x_m20[::4]); ax0.set_xticklabels(d_m20[::4], rotation=20)
    ax0.set_ylabel("Next-Day OOS Price RMSE (bps)")
    ax0_r.set_ylabel("Calibrated Jump Intensity $\\lambda^*(t)$", color="#b22222")
    ax0.set_ylim(0.0, 255.0)
    ax0_r.set_ylim(0.0, 2.25)
    ax0.set_title("(a) Mar 2020 COVID: OOS Price Fit & $\\lambda^*(t)$")
    ax0.grid(alpha=0.25)
    h1, lb1 = ax0.get_legend_handles_labels()
    h2, lb2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    # (b) August 2025 Calm Panel
    ax1 = axes[1]
    a25 = r2["stage4_continuous"]["wrds_continuous_months"]["August_2025_21d"]["daily"]
    d_a25 = [r["date"][5:] for r in a25]
    x_a25 = np.arange(len(a25))
    oos_25 = [i for i, r in enumerate(a25) if r["oos"]]
    ax1.plot(oos_25, [a25[i]["oos"]["nn_surr_bps"] for i in oos_25], "^--", color="#ff7f0e", lw=1.4, ms=3.5, label="Neural-10D Surr. (bps)")
    ax1.plot(oos_25, [a25[i]["oos"]["hybrid_bps"] for i in oos_25], "s-", color="#31a354", lw=1.7, ms=3.8, label="Hybrid 2-Stage (bps)")
    ax1.plot(oos_25, [a25[i]["oos"]["bates_hybrid_bps"] for i in oos_25], "d:", color="#756bb1", lw=1.5, ms=3.6, label="Bates-13D Hybrid (bps)")
    ax1.set_xticks(x_a25[::4]); ax1.set_xticklabels(d_a25[::4], rotation=20)
    ax1.set_ylabel("Next-Day OOS Price RMSE (bps)")
    ax1.set_ylim(6.5, 20.5)
    ax1.set_title("(b) Aug 2025 Calm Panel (21d, 176k Quotes)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)

    # (c) Supervised 50k MLP vs Label-Free CV-PINN (clean label matching prose!)
    ax2 = axes[2]
    zs_p2 = r2["stage3_supervised"]["zeroshot_875pt"]["P2_FellerBad"]
    g_keys = [("c", "Price"), ("gam", "Gamma"), ("cv", "Vega"), ("cxv", "Vanna"), ("cvv", "Volga")]
    xg_p = np.arange(len(g_keys))
    wb = 0.25
    ax2.bar(xg_p - wb, [zs_p2["Sup_Raw_MLP"][k] for k, _ in g_keys], wb, color="#d62728", label="Sup-Raw MLP (50k labels)")
    ax2.bar(xg_p, [zs_p2["Sup_CV_MLP"][k] for k, _ in g_keys], wb, color="#1f77b4", label="Sup-CV MLP (50k labels)")
    ax2.bar(xg_p + wb, [zs_p2["CV_RBA_PINN_Wide"][k] for k, _ in g_keys], wb, color="#31a354", label="CV-PINN (0 labels)")
    ax2.set_yscale("log")
    ax2.set_xticks(xg_p)
    ax2.set_xticklabels([lbl for _, lbl in g_keys])
    ax2.set_ylabel("875-pt Relative $\\ell_2$ RMSE (log scale)")
    ax2.set_title("(c) Supervised MLPs vs. Label-Free CV-PINN (P2)")
    ax2.set_ylim(8e-4, 90.0)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_4_crisis_regimes_and_supervised.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig5(r3: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4))
    fig.subplots_adjust(wspace=0.29, top=0.90, bottom=0.21)

    # (a) OTM Put (K=95) DGV + TC with clean readable model names
    otm = r3["synthetic_stress"]["otm_put_tc"]
    order_s = [
        ("B0", "B0 (No CV)"),
        ("M1", "CV-Base (M1)"),
        ("M3_param_plus", "10D Zero-Shot"),
        ("M3_rar_80", "CV-RAR"),
        ("M3_sech_80", "CV-Sech"),
        ("Exact Fourier", "Exact Fourier"),
    ]
    cols_s = ["#d62728", "#1f77b4", "#9467bd", "#2ca02c", "#17becf", "#222222"]
    x = np.arange(len(order_s))
    axes[0].bar(x - 0.18, [otm["dgv_gross"][k]["rmse_pnl"] for k, _ in order_s], 0.36, color=cols_s, alpha=0.92, label="Gross DGV RMSE")
    axes[0].bar(x + 0.18, [otm["dgv_net_tc"][k]["rmse_pnl"] for k, _ in order_s], 0.36, color=cols_s, alpha=0.45, hatch="//", label="Net of 50 bp TC")
    axes[0].axhline(otm["unhedged"]["rmse_pnl"], color="#555555", ls="--", lw=1.2, label="Unhedged Put ($0.42)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in order_s], rotation=24, ha="right", fontsize=8.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Replication RMSE (USD)")
    axes[0].set_title("(a) OTM Put ($K=95$) DGV + TC ($v_0=0.01$)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)

    # (b) Empirical 2x2 Condition Number cond(A) & Clip Rate across 136 OOS Days
    p168 = r3["spx_168day_1d"]["strategies"]
    n_oos = int(r3["spx_168day_1d"]["n_days"])
    dgv_items = [
        ("B0_PINN_DGV", "B0", "#d62728"),
        ("BS_DGV", "BS", "#ff7f0e"),
        ("SABR_DGV", "SABR", "#8c564b"),
        ("CV_RBA_PINN_DGV", "CV-PINN", "#2ca02c"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile", "#9467bd"),
        ("CV_RBA_SM_Smile_DGV", "SM-Smile", "#e377c2"),
        ("Exact_Fourier_DGV", "Fourier", "#222222"),
    ]
    vals_k = [p168[k].get("median_cond_A", 0.0) for k, _, _ in dgv_items]
    bars_k = axes[1].bar(np.arange(len(dgv_items)), vals_k, color=[c for _, _, c in dgv_items], alpha=0.88)
    for bar, (k_s, _, _) in zip(bars_k, dgv_items):
        cl = p168[k_s].get("clip_rate_pct", 0.0)
        if cl == 0.0:
            cl_txt = "0%"
        elif abs(cl - 0.25) < 0.02:
            cl_txt = f"{cl:.2f}%"
        else:
            cl_txt = f"{cl:.1f}%"
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.16, cl_txt, ha="center", va="bottom", fontsize=7.6)
    axes[1].set_xticks(np.arange(len(dgv_items)))
    axes[1].set_xticklabels([l for _, l, _ in dgv_items], rotation=22, ha="right", fontsize=8.0)
    axes[1].set_ylim(0.0, max(vals_k) * 1.18)
    axes[1].set_ylabel("Median $2\\times 2$ Condition Number $\\mathrm{cond}(A)$")
    axes[1].set_title(f"(b) DGV Conditioning & Clip Rate ({n_oos} OOS Days)")
    axes[1].grid(axis="y", alpha=0.25)

    # (c) Misspecified Bates SVJ Jump Ground Truth
    bt = r3["synthetic_stress"]["bates_jump_truth"]
    b_items = [
        ("B0_bates", "B0 Bates\n(No CV)", "#d62728"),
        ("Diffusive_Heston_M3", "Diffusive CV\n(Misspec.)", "#ff7f0e"),
        ("M3_bates_SVJ", "Bates SVJ CV\n(Jump-Aware)", "#2ca02c"),
    ]
    xb = np.arange(len(b_items))
    axes[2].bar(xb - 0.18, [bt["dgv"][k]["mae_pnl"] for k, _, _ in b_items], 0.36, color=[c for _, _, c in b_items], alpha=0.92, label="DGV MAE (USD)")
    axes[2].bar(xb + 0.18, [bt["dgv"][k]["var_95_loss"] for k, _, _ in b_items], 0.36, color=[c for _, _, c in b_items], alpha=0.42, hatch="//", label="DGV 95% VaR Loss (USD)")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels([l for _, l, _ in b_items], fontsize=8.2)
    axes[2].set_ylim(0.0, 0.74)
    axes[2].set_ylabel("Replication Error (USD)")
    axes[2].set_title("(c) Bates SVJ Jump Truth (DGV MAE & VaR95)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_5_conditioning_and_synthetic.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig6(r3: dict, mar_errs: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))
    fig.subplots_adjust(wspace=0.27, top=0.90, bottom=0.24)
    n_oos = int(r3["spx_168day_1d"]["n_days"])

    st_plot = [
        ("BS_Delta", "BS $\\Delta$", "#1f77b4"),
        ("HW_P_MV_Delta", "HW $\\mathbb{P}$-MV", "#17becf"),
        ("CV_RBA_Q_MV_Delta", "CV $\\mathbb{Q}$-MV", "#2b8cbe"),
        ("RufWang_Stat_Delta", "Ruf–Wang", "#756bb1"),
        ("B0_PINN_DGV", "B0 DGV", "#d62728"),
        ("BS_DGV", "BS DGV", "#ff7f0e"),
        ("SABR_DGV", "SABR DGV", "#8c564b"),
        ("CV_RBA_PINN_DGV", "CV-PINN DGV", "#2ca02c"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile DGV", "#9467bd"),
        ("CV_RBA_SM_Smile_DGV", "SM-Smile DGV", "#e377c2"),
        ("Exact_Fourier_DGV", "Fourier DGV", "#222222"),
    ]
    for ax_i, (p_key, title) in enumerate([
        ("spx_168day_1d", f"(a) 168-Day SPX Archive ({n_oos} OOS Days)"),
        ("wrds_mar2020_full21d", "(b) March 2020 COVID (All 21/21 Days)"),
    ]):
        ax = axes[ax_i]
        sd = r3[p_key]["strategies"]
        xi = np.arange(len(st_plot))
        v_std = [sd[k]["centered_std"] for k, _, _ in st_plot]
        v_cv = [sd[k]["signed_cvar95_loss"] for k, _, _ in st_plot]
        ax.bar(xi - 0.18, v_std, 0.36, color=[c for _, _, c in st_plot], alpha=0.92, label="Centered Std (USD)")
        ax.bar(xi + 0.18, v_cv, 0.36, color=[c for _, _, c in st_plot], alpha=0.38, hatch="//", label="Signed 95% CVaR Loss (USD)")
        ax.set_xticks(xi)
        ax.set_xticklabels([l for _, l, _ in st_plot], rotation=34, ha="right", fontsize=7.6)
        ax.set_ylim(0.0, max(v_cv) * 1.24)
        ax.set_ylabel("1-Day Hedging Risk (USD / SPX pt)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if ax_i == 0:
            ax.legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)

    ax2 = axes[2]
    bins = np.linspace(-60.0, 80.0, 57)
    for k, lbl, col in [
        ("BS_Delta", "BS $\\Delta$", "#1f77b4"),
        ("CV_RBA_Q_MV_Delta", "CV $\\mathbb{Q}$-MV", "#17becf"),
        ("B0_PINN_DGV", "B0 PINN DGV", "#d62728"),
        ("CV_RBA_SM_Smile_DGV", "SM-Smile CV-PINN", "#e377c2"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile CV-PINN", "#9467bd"),
    ]:
        losses = -np.asarray(mar_errs[k])
        ax2.hist(np.clip(losses, -60.0, 80.0), bins=bins, density=True, histtype="step", lw=1.8, color=col, label=lbl)
    ax2.axvline(0.0, color="k", lw=0.9, ls="--")
    ax2.set_xlabel("Realized 1-Day Loss ($-\\mathrm{PnL}$, USD / SPX pt)")
    ax2.set_ylabel("Empirical Density")
    ax2.set_title("(c) March 2020 Full Crash Signed Loss Tail")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.4, loc="upper right", frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_6_empirical_multiregime_and_tail.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def build_fig7(r3: dict, rb: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5))
    fig.subplots_adjust(wspace=0.28, top=0.90, bottom=0.19)
    lvls = ["0pct", "25pct", "50pct", "100pct"]
    x_tc = [0, 25, 50, 100]
    n_oos = int(r3["spx_168day_1d"]["n_days"])

    # (a) 1-Day TC Frontier (136 OOS Days)
    ax0 = axes[0]
    sd1 = r3["spx_168day_1d"]["strategies"]
    ymax0 = 0.0
    for k, lbl, col, mk in [
        ("BS_Delta", "BS $\\Delta$", "#1f77b4", "o"),
        ("HW_P_MV_Delta", "HW $\\mathbb{P}$-MV", "#17becf", "s"),
        ("BS_DGV", "BS DGV", "#ff7f0e", "^"),
        ("SABR_DGV", "SABR DGV", "#8c564b", "v"),
        ("CV_RBA_PINN_DGV", "CV-PINN DGV", "#2ca02c", "D"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile DGV", "#9467bd", "*"),
    ]:
        vals = [sd1[k]["tc_sweep"][lv]["net_cvar95_loss"] for lv in lvls]
        ymax0 = max(ymax0, max(vals))
        ax0.plot(x_tc, vals, marker=mk, lw=1.8, color=col, label=lbl)
    ax0.set_xlabel("Option Spread Friction (% of Half-Spread)")
    ax0.set_ylabel("Net-of-TC Signed 95% CVaR Loss (USD)")
    ax0.set_ylim(0.0, ymax0 * 1.28)
    ax0.set_title(f"(a) 1-Day TC Frontier ({n_oos} OOS Days)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # (b) 5-Day Rebalancing TC Frontier: Daily Roll vs. Persistent Semi-Static
    ax1 = axes[1]
    sd5 = r3["multiday_5d"]["strategies"]
    sb5 = rb["multiday_5d"]["strategies"]
    ymax1 = 0.0
    for k, lbl, col, mk in [
        ("BS_Delta", "BS $\\Delta$", "#1f77b4", "o"),
        ("BS_DGV", "BS DGV (Roll)", "#ff7f0e", "^"),
        ("SABR_DGV", "SABR DGV (Roll)", "#8c564b", "v"),
        ("CV_RBA_PINN_DGV", "CV-PINN DGV (Roll)", "#2ca02c", "D"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile DGV (Roll)", "#9467bd", "*"),
    ]:
        vals = [sd5[k]["tc_sweep"][lv]["net_cvar95_loss"] for lv in lvls]
        ymax1 = max(ymax1, max(vals))
        ax1.plot(x_tc, vals, marker=mk, lw=1.8, color=col, label=lbl)
    for k, lbl, col, mk in [
        ("Persist_SS_Smile_StaticOpt", "SS-Smile (Persist-Static)", "#54278f", "*"),
        ("Persist_SABR_StaticOpt", "SABR (Persist-Static)", "#5c2e1f", "v"),
    ]:
        vals = [sb5[k]["tc_sweep"][lv]["net_cvar95_loss"] for lv in lvls]
        ax1.plot(x_tc, vals, marker=mk, ls="--", lw=2.0, mfc="white", color=col, label=lbl)
    ax1.set_xlabel("Option Spread Friction (% of Half-Spread)")
    ax1.set_ylabel("Net-of-TC Signed 95% CVaR Loss (USD)")
    ax1.set_ylim(0.0, ymax1 * 1.16)
    ax1.set_title("(b) 5-Day Rebalancing TC Frontier (Roll vs. Persist)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.92)

    # (c) Unlisted / Held-Out Strike (OTC) DGV Test
    ax2 = axes[2]
    otc_168 = r3["otc_holdout_168d"]["strategies"]
    otc_mar = r3["otc_holdout_mar2020"]["strategies"]
    ok_items = [
        ("BS_ATM_Flat_DGV", "BS Flat-IV\n(No Quote)"),
        ("SABR_DGV", "SABR\nDGV"),
        ("CV_RBA_PINN_DGV", "CV-PINN\nDGV"),
        ("CV_RBA_SS_Smile_DGV", "SS-Smile\nCV-PINN"),
        ("Exact_Fourier_DGV", "Fourier\nDGV"),
    ]
    xo = np.arange(len(ok_items))
    v168 = [otc_168[k]["centered_std"] for k, _ in ok_items]
    vmar = [otc_mar[k]["centered_std"] / 5.0 for k, _ in ok_items]
    ax2.bar(xo - 0.18, v168, 0.36, color="#2b8cbe", alpha=0.88, label="168-Day Archive (USD)")
    ax2.bar(xo + 0.18, vmar, 0.36, color="#e34a33", alpha=0.85, label="Mar 2020 Crash ($\\div 5$)")
    ax2.set_xticks(xo)
    ax2.set_xticklabels([l for _, l in ok_items], fontsize=8.0)
    ax2.set_ylim(0.0, max(max(v168), max(vmar)) * 1.18)
    ax2.set_ylabel("Centered Hedging Std (USD)")
    ax2.set_title("(c) Unlisted / Held-Out Strike (OTC) DGV Test")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)

    out = os.path.join(FIG_DIR, "fig_p2e_7_tc_frontier_multiday_otc.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {os.path.basename(out)}")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    apply_pub_style()

    with open(R2_JSON) as f:
        r2 = json.load(f)
    with open(R3_JSON) as f:
        r3 = json.load(f)
    with open(RB_JSON) as f:
        rb = json.load(f)
    with open(WRDS_REP) as f:
        wrep = json.load(f)
    wrds_daily_map = {r["date"]: r for r in wrep["daily_rolling_78days"]}

    print("[Paper 2 Figures] Loading surrogates for Fig 2(c) and exact March 2020 Panel 6(c)...", flush=True)
    surr_fn_map = {
        "M3_param_wide": dc.load_surrogate(p3.WIDE_CKPT)[0],
        "M3_param_crisis_v2": dc.load_surrogate(p3.CRISIS_V2_CKPT)[0],
        "M3_param_wide_m192": dc.load_surrogate(p3.WIDE_M192_CKPT)[0],
        "M3_param_crisis_m192": dc.load_surrogate(p3.CRISIS_M192_CKPT)[0],
    }
    b0_fn = p3.load_b0_param_fn()

    mar_ent, mar_mk, mar_qs = p3.load_wrds_panel_contracts(MAR2020_CSV)
    mar_out, mar_errs, _, _ = p3.run_1day_panel(
        "WRDS_Mar2020_Full21d", mar_ent, mar_mk, wrds_daily_map, surr_fn_map, b0_fn,
        run_bates=False, burn_in_days=0,
    )
    # Cross-check exact March 2020 SS-Smile Std matches frozen JSON
    ss_std = mar_out["strategies"]["CV_RBA_SS_Smile_DGV"]["centered_std"]
    ref_std = r3["wrds_mar2020_full21d"]["strategies"]["CV_RBA_SS_Smile_DGV"]["centered_std"]
    assert abs(ss_std - ref_std) < 1e-3, f"Mar 2020 SS-Smile mismatch: {ss_std} vs {ref_std}"
    print(f"  Verified exact Mar 2020 SS-Smile Std = ${ss_std:.2f} (matches frozen ${ref_std:.2f})", flush=True)

    build_fig1(r2)
    build_fig2(r2, surr_fn_map["M3_param_wide"])
    build_fig3(r2)
    build_fig4(r2)
    build_fig5(r3)
    build_fig6(r3, mar_errs)
    build_fig7(r3, rb)
    print("[Paper 2 Figures] All 7 TrueType serif vector PDFs regenerated cleanly.")


if __name__ == "__main__":
    main()
