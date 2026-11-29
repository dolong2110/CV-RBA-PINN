"""cs54539_figures.py - Dedicated Publication-Grade Vector Figures for CSML Final Report.

Reads `runs/paper1_jcp_pde_report.json` and `runs/cs54539_revision_report.json` and writes 6
clean, high-legibility vector PDF figures to `cs54539/figs_csml/`:
  - Larger readable fonts (9-10.5 pt at textwidth)
  - Zero legend/label overlaps
  - Dot plots with error bars on log axes (replacing log-axis bar charts)
  - Fig 1(a): Multi-batch M=256 NTK median + [min,max] bands separating B0 PDE-only, A0_intr, A1, M1, CV-PINN
  - Fig 1(b): Self-similar collapse overlaid with closed-form E1 limit -(rho*xi/4)*z*phi(z)
  - Fig 1(c): Within-arm training trajectory + cross-arm residual-Gamma coupling
  - Fig 2(a): Matched 4x80 shootout dot plot (n=10 paired core arms + n=3 enhancers/ablations)
  - Fig 2(b): 3-tier ablation ladder accurately titled for 4 Greeks
  - Fig 2(c): Wing-envelope sweep with plateau shaded across [0.35, 1.20]
  - Fig 3: Error surfaces (explicit darker=larger error) & 1D low-variance slices
  - Fig 4 (2x2): N_int scaling, Width W scaling, Stage-by-stage loss descent, Feller-ratio sweep (fixed xi, rho)
  - Fig 5: Non-affine SLV & Bates dot plots + tightened Bates quadrature y-axis [1e-6, 5e-3]
  - Fig 6: Honest single-surface Pareto + empirical 4D Chebyshev (M=3,4) vs 7D/10D neural surrogates
"""

import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import math
import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s

OUT_DIR = os.path.join("cs54539", "figs_csml")
P1_JSON = os.path.join("runs", "paper1_jcp_pde_report.json")
REV_JSON = os.path.join("runs", "cs54539_revision_report.json")
REV2_JSON = os.path.join("runs", "cs54539_revision_r2.json")


def _setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.0,
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def generate_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    _setup_style()

    with open(P1_JSON) as f:
        p1 = json.load(f)
    with open(REV_JSON) as f:
        rev = json.load(f)
    with open(REV2_JSON) as f:
        rev2 = json.load(f)

    s1, s2, s3, s4, s5 = p1["stage1"], p1["stage2"], p1["stage3"], p1["stage4"], p1["stage5"]
    ph1 = rev["phase1"]
    ph2 = rev["phase2"]

    C_NAVY = "#1b365d"
    C_TEAL = "#008080"
    C_RED = "#c0392b"
    C_ORANGE = "#d35400"
    C_PURPLE = "#6c3483"
    C_GRAY = "#566573"
    C_GREEN = "#1e8449"
    C_GOLD = "#b7950b"

    # ==========================================================================
    # Fig 1: Multi-Batch + Multi-Init NTK Spectrum (incl. CV+Corner), E1 Collapse, Coupling
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), constrained_layout=True)

    # (a) Multi-batch + multi-init M=256 NTK spectrum (5 batches x 5 inits: mean + [min,max] band)
    ax = axes[0]
    ntk256 = rev2["ntk_multi_batch_init"]["M256"]
    idx = np.arange(1, 101)
    ntk_styles = [
        ("B0_full", "B0 (PDE+term)", C_RED, "-"),
        ("B0_pde_only", "B0 (PDE-only)", "#e74c3c", ":"),
        ("A0_intr", "A0_intr (intrinsic)", C_ORANGE, "--"),
        ("A1_spot", "A1 (spot BS)", C_PURPLE, "-."),
        ("M1_exp", "M1 (exp BS)", C_TEAL, ":"),
        ("M3_sech_lw", "CV-Base (exp+lw)", C_NAVY, "--"),
        ("M3_corner_lw", "CV+Corner (+$\\eta$)", C_GREEN, "-"),
    ]
    for key, lbl, col, ls in ntk_styles:
        d_k = ntk256[key]
        mu = np.array(d_k["norm_eigs_mean_100"])
        lo = np.array(d_k["norm_eigs_min_100"])
        hi = np.array(d_k["norm_eigs_max_100"])
        k100 = d_k["kappa_1_100_median"]
        ax.semilogy(idx, mu, color=col, ls=ls, lw=1.8, label=f"{lbl} ({k100:.1e})")
        ax.fill_between(idx, lo, hi, color=col, alpha=0.11)
    ax.set_xlabel("Eigenvalue index $k$")
    ax.set_ylabel("Normalized NTK eigenvalue $\\mu_k / \\mu_1$")
    ax.set_title("(a) Init NTK ($M=256$, 5 batches $\\times$ 5 inits)")
    ax.set_ylim(1e-13, 4.0)
    ax.set_xlim(1, 100)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.9, title="Arm (median $\\mathrm{cond}_{1:100}$)", title_fontsize=7.0)

    # (b) Self-similar collapse + E1 closed-form limit -(rho*xi/4)*z*phi(z)
    ax = axes[1]
    e1 = ph1["e1_small_tau_asymp"]
    zs_e1 = np.array(e1["zs"])
    f_lim = np.array(e1["f_asymp"])
    ax.plot(zs_e1, f_lim, color="black", lw=2.2, ls="-", label="Limit $-\\frac{\\rho\\xi}{4}z\\varphi(z)$", zorder=5)
    for tau_s, col, ls in [("0.08", C_TEAL, "--"), ("0.02", C_ORANGE, "-."), ("0.005", C_NAVY, ":")]:
        tinfo = e1["taus"][tau_s]
        dev = tinfo["max_abs_pinn_vs_asymp"]
        ax.plot(zs_e1, tinfo["u_pinn_over_tau"], color=col, ls=ls, lw=1.9, label=f"$\\tau={tau_s}$ (max $\\Delta={dev:.1e}$)")
    ax.set_xlabel("Self-similar moneyness $z = x / \\sqrt{w_{\\mathrm{exp}}}$")
    ax.set_ylabel("Normalized correction rate $u_\\phi / \\tau$")
    ax.set_title("(b) Small-$\\tau$ Collapse vs. Limit ($v=0.04$)")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-0.029, 0.032)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    # (c) Within-arm training trajectory + cross-arm comparison
    ax = axes[2]
    traj = ph2["probes"]["trajectory"]["trajectory"]
    # Skip init if huge, or plot Adam 100 -> L-BFGS R2
    t_pts = [pt for pt in traj if pt["tag"] != "init"]
    tx = np.array([pt["weighted_pde_res_l2"] for pt in t_pts])
    tg = np.array([pt["gam_rel"] * 100.0 for pt in t_pts])
    tv = np.array([pt["cxv_rel"] * 100.0 for pt in t_pts])
    ax.loglog(tx, tg, "-o", color=C_NAVY, lw=1.9, ms=5.2, label="CV-Base traj. (Gamma %)")
    ax.loglog(tx, tv, "--s", color=C_TEAL, lw=1.5, ms=4.5, alpha=0.85, label="CV-Base traj. (Vanna %)")
    # Within-arm log-log slope
    slp_t, icp_t = np.polyfit(np.log10(tx), np.log10(tg), 1)
    r2_t = float(np.corrcoef(np.log10(tx), np.log10(tg))[0, 1] ** 2)
    # Cross-arm carrier checkpoints (excluding B0 & A0_intr)
    pts_cv = [pt for pt in s1["thm1_correlation"] if pt["arm"] not in ("A0_intr", "B0")]
    pts_a0 = [pt for pt in s1["thm1_correlation"] if pt["arm"] == "A0_intr"]
    ax.loglog([pt["weighted_pde_res_l2"] for pt in pts_cv], [pt["gam_rel"] * 100.0 for pt in pts_cv],
              "D", color=C_ORANGE, ms=5.5, alpha=0.85, label="Carrier arms (Gamma %)")
    if pts_a0:
        ax.loglog([pts_a0[0]["weighted_pde_res_l2"]], [pts_a0[0]["gam_rel"] * 100.0],
                  "X", color=C_RED, ms=8.0, label="A0_intr (misses $\\delta(x)$)")
    ax.annotate("Adam 100", (tx[0], tg[0]), xytext=(-44, -15), textcoords="offset points", fontsize=7.6, color=C_NAVY)
    ax.annotate("L-BFGS end", (tx[-1], tg[-1]), xytext=(-52, -12), textcoords="offset points", fontsize=7.6, color=C_NAVY)
    ax.text(0.04, 0.92, f"Traj. slope $= {slp_t:.2f}$ ($R^2={r2_t:.2f}$)", transform=ax.transAxes,
            fontsize=8.2, color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GRAY, alpha=0.9))
    ax.set_xlabel("Weighted PDE residual $\\|r\\|_{L^2(\\tilde{w})}$")
    ax.set_ylabel("875-pt Relative $\\ell_2$ Error (%)")
    ax.set_title("(c) Within-Arm Residual–Greek Coupling")
    ax.set_ylim(1.0, 260.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.4)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_1_conditioning_and_collapse.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 2: Matched 4x80 Shootout (Dot Plot!), 3-Tier Ladder (4 Greeks), Alpha Sweep
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.35), constrained_layout=True)

    # (a) Dot plot grouped by seed set (R1: never mix n=3 and n=10 in one sorted rank!)
    ax = axes[0]
    sh = s2["matched_shootout"]
    n10 = ph2["n10_shootout"]
    abl = ph2["ablations"]
    grp_nonbs = [
        ("A0_intr80 (n=3)", sh["A0_intr_rar80"]["overall_mean"]["gam"] * 100, sh["A0_intr_rar80"]["overall_sd"]["gam"] * 100,
         sh["A0_intr_rar80"]["overall_mean"]["cxv"] * 100, sh["A0_intr_rar80"]["overall_sd"]["cxv"] * 100),
        ("B0_rar80 (n=3)", sh["B0_rar80"]["overall_mean"]["gam"] * 100, sh["B0_rar80"]["overall_sd"]["gam"] * 100,
         sh["B0_rar80"]["overall_mean"]["cxv"] * 100, sh["B0_rar80"]["overall_sd"]["cxv"] * 100),
        ("A0_smooth (n=3)", abl["A0_smooth_m"]["overall_mean"]["gam"] * 100, abl["A0_smooth_m"]["overall_sd"]["gam"] * 100,
         abl["A0_smooth_m"]["overall_mean"]["cxv"] * 100, abl["A0_smooth_m"]["overall_sd"]["cxv"] * 100),
    ]
    grp_exp3 = sorted([
        ("CV+ArbPen (n=3)", abl["M3_arb_m"]["overall_mean"]["gam"] * 100, abl["M3_arb_m"]["overall_sd"]["gam"] * 100,
         abl["M3_arb_m"]["overall_mean"]["cxv"] * 100, abl["M3_arb_m"]["overall_sd"]["cxv"] * 100),
        ("CV+FF-Mod (n=3)", sh["M3_ff_mod_m"]["overall_mean"]["gam"] * 100, sh["M3_ff_mod_m"]["overall_sd"]["gam"] * 100,
         sh["M3_ff_mod_m"]["overall_mean"]["cxv"] * 100, sh["M3_ff_mod_m"]["overall_sd"]["cxv"] * 100),
        ("CV+gPINN (n=3)", sh["M3_gpinn_m"]["overall_mean"]["gam"] * 100, sh["M3_gpinn_m"]["overall_sd"]["gam"] * 100,
         sh["M3_gpinn_m"]["overall_mean"]["cxv"] * 100, sh["M3_gpinn_m"]["overall_sd"]["cxv"] * 100),
        ("CV+RAD (n=3)", sh["M3_rad_m"]["overall_mean"]["gam"] * 100, sh["M3_rad_m"]["overall_sd"]["gam"] * 100,
         sh["M3_rad_m"]["overall_mean"]["cxv"] * 100, sh["M3_rad_m"]["overall_sd"]["cxv"] * 100),
        ("CV+v/tau (n=3)", abl["M3_vtau_m"]["overall_mean"]["gam"] * 100, abl["M3_vtau_m"]["overall_sd"]["gam"] * 100,
         abl["M3_vtau_m"]["overall_mean"]["cxv"] * 100, abl["M3_vtau_m"]["overall_sd"]["cxv"] * 100),
        ("CV+Cor+RBA (n=3)", abl["M3_corner_rba_m"]["overall_mean"]["gam"] * 100, abl["M3_corner_rba_m"]["overall_sd"]["gam"] * 100,
         abl["M3_corner_rba_m"]["overall_mean"]["cxv"] * 100, abl["M3_corner_rba_m"]["overall_sd"]["cxv"] * 100),
    ], key=lambda r: r[1], reverse=True)
    grp_core10 = [
        ("CV-Base (n=10)", n10["M3_sech_m"]["overall_mean"]["gam"] * 100, n10["M3_sech_m"]["overall_sd"]["gam"] * 100,
         n10["M3_sech_m"]["overall_mean"]["cxv"] * 100, n10["M3_sech_m"]["overall_sd"]["cxv"] * 100),
        ("CV+RBA (n=10)", n10["M3_rba_m"]["overall_mean"]["gam"] * 100, n10["M3_rba_m"]["overall_sd"]["gam"] * 100,
         n10["M3_rba_m"]["overall_mean"]["cxv"] * 100, n10["M3_rba_m"]["overall_sd"]["cxv"] * 100),
        ("CV+Corner (n=10)", n10["M3_corner_m"]["overall_mean"]["gam"] * 100, n10["M3_corner_m"]["overall_sd"]["gam"] * 100,
         n10["M3_corner_m"]["overall_mean"]["cxv"] * 100, n10["M3_corner_m"]["overall_sd"]["cxv"] * 100),
    ]
    rows_sh = grp_nonbs + grp_exp3 + grp_core10
    ys = np.arange(len(rows_sh))
    ax.axhline(2.5, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    ax.axhline(8.5, color=C_NAVY, ls="--", lw=1.1, alpha=0.85)
    ax.axhspan(8.5, 11.6, color=C_NAVY, alpha=0.05)
    ax.errorbar([r[1] for r in rows_sh], ys - 0.14, xerr=[r[2] for r in rows_sh], fmt="o",
                color=C_NAVY, ms=5.5, elinewidth=1.5, capsize=2.8, label="Gamma (%)")
    ax.errorbar([r[3] for r in rows_sh], ys + 0.14, xerr=[r[4] for r in rows_sh], fmt="s",
                color=C_TEAL, ms=5.0, elinewidth=1.4, capsize=2.8, alpha=0.9, label="Vanna (%)")
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows_sh], fontsize=7.9)
    for idx_y in (9, 10, 11):
        ax.get_yticklabels()[idx_y].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(a) Matched $4\\times 80$ Shootout (grouped by $n$)")
    ax.set_xlim(1.5, 175.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    # (b) 3-tier ablation ladder (4 Greeks — accurately labeled!)
    ax = axes[1]
    aud = s1["audited"]
    lad = [
        ("P2::B0", "B0"),
        ("P2::A1", "A1"),
        ("P2::M1_noz", "M1_noz"),
        ("P2::M1", "M1"),
        ("P2::M2_zv_lw", "M2"),
        ("P2::M3_rar_80", "CV-RAR"),
        ("P2::M3_sech_80", "CV-Full"),
    ]
    xl = np.arange(len(lad))
    for metric, lbl, col, mk in [("gam", "Gamma", C_NAVY, "o"), ("cxv", "Vanna", C_TEAL, "s"),
                                 ("cv", "Vega", C_ORANGE, "^"), ("cvv", "Volga", C_PURPLE, "D")]:
        vals = [aud[k]["overall_mean"][metric] * 100.0 for k, _ in lad]
        ax.semilogy(xl, vals, marker=mk, color=col, lw=1.7, ms=5.2, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([l for _, l in lad], fontsize=8.2, rotation=24)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(b) 3-Tier Ablation Ladder (P2, 4 Greeks)")
    ax.set_ylim(0.8, 650.0)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)

    # (c) Wing-envelope sweep alpha in [0, 1.20] — plateau extended to [0.35, 1.20]!
    ax = axes[2]
    asw = s3["alpha_sweep_3seed"]
    a_vals = np.array([0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20])
    gm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["gam"] * 100.0 for a in a_vals])
    gs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["gam"] * 100.0 for a in a_vals])
    vm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["cxv"] * 100.0 for a in a_vals])
    vs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["cxv"] * 100.0 for a in a_vals])
    ax.axvspan(0.32, 1.23, color=C_GREEN, alpha=0.11, label="Low-error band $[0.35, 1.20]$")
    ax.errorbar(a_vals, gm_a, yerr=gs_a, fmt="-o", color=C_NAVY, lw=1.8, ms=5.2, capsize=3.0, label="Gamma (%)")
    ax.errorbar(a_vals, vm_a, yerr=vs_a, fmt="--s", color=C_TEAL, lw=1.7, ms=4.8, capsize=3.0, label="Vanna (%)")
    ax.set_xlabel("Wing-envelope decay $\\omega_z$ in $\\mathrm{sech}(\\omega_z z)$")
    ax.set_ylabel("3-Seed Mean Relative RMSE (%)")
    ax.set_title("(c) Wing-Envelope Sweep (P2, $n=3$)")
    ax.set_xlim(-0.06, 1.28)
    ax.set_ylim(2.5, 23.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_2_shootout_and_ablations.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 3: Error Surfaces (explicit dark=large error) & 1D Boundary-Layer Slices
    # ==========================================================================
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    preds_p2 = {}
    for arm_k, kind_k in [("B0", "tier1"), ("M1", "tier1"), ("M3_sech_80", "m3")]:
        pfn, _, _ = p1s.load_existing_checkpoint_price_fn(kind_k, arm_k, "P2", 0)
        preds_p2[arm_k] = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)

    fig = plt.figure(figsize=(13.0, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08])
    zs_arr = np.asarray(hgv.EVAL_ZS)
    vs_arr = np.asarray(hgv.EVAL_VS)
    vmin_h, vmax_h = 1e-4, 25.0
    for col_i, (arm_k, title_k) in enumerate([
        ("B0", "(a) B0 $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$, Seed 0)"),
        ("M1", "(b) M1 $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$, Seed 0)"),
        ("M3_sech_80", "(c) CV-Full $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$, Seed 0)"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        err = np.maximum(np.abs(preds_p2[arm_k]["gam"][0] - ref_p2["gam"][0]), vmin_h)
        im = ax.pcolormesh(zs_arr, np.arange(len(vs_arr)), err, shading="nearest",
                           norm=LogNorm(vmin=vmin_h, vmax=vmax_h), cmap="magma_r")
        ax.set_yticks(np.arange(len(vs_arr)))
        ax.set_yticklabels([f"{v:.3f}" for v in vs_arr])
        ax.set_xlabel("Self-similar moneyness $z$")
        if col_i == 0:
            ax.set_ylabel("Variance $v$")
        ax.set_title(title_k)
        if col_i == 2:
            cb = fig.colorbar(im, ax=ax, pad=0.02)
            cb.set_label("Abs. Gamma error (darker = larger)")

    it_s, iv_s = 1, 0  # tau=0.05, v=0.005
    for col_i, (gkey, ylab, ttl) in enumerate([
        ("gam", "Normalized Gamma $\\Gamma_{\\mathrm{norm}}$", "(d) Gamma ($\\tau=0.05, v=0.005$)"),
        ("cxv", "Vanna $c_{xv}$", "(e) Vanna ($\\tau=0.05, v=0.005$)"),
        ("cvv", "Volga $c_{vv}$", "(f) Volga ($\\tau=0.05, v=0.005$)"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        ax.plot(zs_arr, ref_p2[gkey][it_s, iv_s], color="black", lw=2.2, label="Exact Fourier")
        ax.plot(zs_arr, preds_p2["B0"][gkey][it_s, iv_s], color=C_RED, ls=":", lw=1.7, label="B0")
        ax.plot(zs_arr, preds_p2["M1"][gkey][it_s, iv_s], color=C_ORANGE, ls="--", lw=1.7, label="M1")
        ax.plot(zs_arr, preds_p2["M3_sech_80"][gkey][it_s, iv_s], color=C_NAVY, ls="-.", lw=1.9, label="CV-Full")
        ax.set_xlabel("Self-similar moneyness $z$")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        if col_i == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.2)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_3_error_surfaces_and_slices.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 4 (2x2): N_int Scaling, Width W Scaling, Loss Descent, & Feller-Ratio Sweep
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), constrained_layout=True)

    # (a) Collocation scaling N_int
    ax = axes[0, 0]
    ns = np.array([4096, 8192, 16384, 32768])
    c_sc = s4["collocation_scaling"]
    g_l2 = np.array([c_sc[str(n)]["overall_mean"]["gam"] * 100.0 for n in ns])
    g_l2_s = np.array([c_sc[str(n)]["overall_sd"]["gam"] * 100.0 for n in ns])
    v_l2 = np.array([c_sc[str(n)]["overall_mean"]["cxv"] * 100.0 for n in ns])
    g_li = np.array([c_sc[str(n)]["overall_max_abs_mean"]["gam"] for n in ns])
    ax.errorbar(ns, g_l2, yerr=g_l2_s, fmt="-o", color=C_NAVY, lw=1.8, ms=5.5, capsize=3.0, label="Gamma $\\ell_2$ (%)")
    ax.plot(ns, v_l2, "--s", color=C_TEAL, lw=1.7, ms=5.0, label="Vanna $\\ell_2$ (%)")
    ax.plot(ns, g_li, ":^", color=C_RED, lw=1.7, ms=5.2, label="Gamma $\\ell_\\infty$ (abs.)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.set_xlabel("Base collocation count $N_{\\mathrm{int}}$ ($8\\times$ span)")
    ax.set_ylabel("Error ($\\ell_2$ % / $\\ell_\\infty$ abs.)")
    ax.set_title("(a) Collocation Scaling (P2, fixed 1.9k budget, $n=2$)")
    ax.set_ylim(1.5, 25.0)
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.95, fontsize=7.8)

    # (b) Network width scaling W — zero legend overlap!
    ax = axes[0, 1]
    ws = np.array([32, 48, 64, 80, 112])
    w_sc = s4["width_scaling"]
    gw = np.array([w_sc[str(w)]["overall_mean"]["gam"] * 100.0 for w in ws])
    gw_s = np.array([w_sc[str(w)]["overall_sd"]["gam"] * 100.0 for w in ws])
    vw = np.array([w_sc[str(w)]["overall_mean"]["cxv"] * 100.0 for w in ws])
    vgw = np.array([w_sc[str(w)]["overall_mean"]["cv"] * 100.0 for w in ws])
    ax.errorbar(ws, gw, yerr=gw_s, fmt="-o", color=C_NAVY, lw=1.8, ms=5.5, capsize=3.0, label="Gamma $\\ell_2$ (%)")
    ax.plot(ws, vw, "--s", color=C_TEAL, lw=1.7, ms=5.0, label="Vanna $\\ell_2$ (%)")
    ax.plot(ws, vgw, "-.^", color=C_ORANGE, lw=1.7, ms=5.0, label="Vega $\\ell_2$ (%)")
    ax.set_yscale("log")
    ax.set_xticks(ws)
    ax.set_xlabel("Hidden layer width $W$ (depth $= 4$)")
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(b) Network Capacity Scaling (P2, fixed 1.9k budget, $n=2$)")
    ax.set_ylim(1.8, 32.0)
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.95, fontsize=7.8)

    # (c) Stage-by-stage weighted PDE loss descent (matching exact Table 6 & Table 10 names!)
    ax = axes[1, 0]
    for arm_k, lbl_k, col_k, ls_k in [
        ("M3_rar_80", "CV-RAR ($\\omega_z=0$)", C_TEAL, "--"),
        ("M3_sech_80", "CV-Full ($\\omega_z=0.35$)", C_NAVY, "-"),
        ("M3_rar_112_arb", "CV-RAR-112-Arb", C_RED, ":"),
        ("M3_rar_112_silu", "CV-RAR-112-SiLU", C_ORANGE, "-."),
    ]:
        with open(os.path.join("runs", "m3", f"{arm_k}_P2_seed0.json")) as f:
            j = json.load(f)
        ti = j["train_info"]
        xs_t, ys_t = [], []
        for st, lv in ti["adam_trace"]:
            xs_t.append(st); ys_t.append(lv)
        cur_x = 4000
        for rd_i in ti["lbfgs_rounds"]:
            for ev, lv in rd_i["trace"]:
                if ev == 0:
                    continue
                xs_t.append(cur_x + ev); ys_t.append(lv)
            cur_x += rd_i["lbfgs_evals"]
        ax.semilogy(xs_t, ys_t, color=col_k, ls=ls_k, lw=1.8, label=lbl_k)
    ax.axvline(4000, color=C_GRAY, ls=":", lw=1.2)
    ax.text(4200, 1.2e-3, "RAR-L-BFGS", fontsize=8.2, color=C_GRAY)
    ax.set_xlabel("Cumulative optimizer evaluations")
    ax.set_ylabel("Weighted PDE + Edge Loss")
    ax.set_title("(c) Stage-by-Stage Loss Descent (P2, Seed 0)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.9)

    # (d) Feller-ratio sweep (kappa=1.5, xi=0.5, rho=-0.7 FIXED; theta varied) + P1!
    ax = axes[1, 1]
    fr_x = np.array([0.48, 1.00, 1.50])
    sech_m = np.array([
        n10["M3_sech_m"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F100_sech"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F150_sech"]["overall_mean"]["gam"] * 100.0,
    ])
    sech_s = np.array([
        n10["M3_sech_m"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F100_sech"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F150_sech"]["overall_sd"]["gam"] * 100.0,
    ])
    cor_m = np.array([
        n10["M3_corner_m"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F100_corner"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F150_corner"]["overall_mean"]["gam"] * 100.0,
    ])
    cor_s = np.array([
        n10["M3_corner_m"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F100_corner"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F150_corner"]["overall_sd"]["gam"] * 100.0,
    ])
    ax.axvline(1.0, color=C_GRAY, ls="--", lw=1.2, label="Feller threshold ($2\\kappa\\theta/\\xi^2=1$)")
    ax.errorbar(fr_x - 0.02, sech_m, yerr=sech_s, fmt="-o", color=C_ORANGE, lw=1.8, ms=6.0, capsize=3.5, label="CV-Base (no $\\eta$)")
    ax.errorbar(fr_x + 0.02, cor_m, yerr=cor_s, fmt="-D", color=C_NAVY, lw=1.9, ms=6.0, capsize=3.5, label="CV+Corner (with $\\eta$)")
    ax.set_xticks(fr_x)
    ax.set_xticklabels(["0.48\n(P2, $n=10$)", "1.00\n(thresh., $n=3$)", "1.50\n(Feller OK, $n=3$)"])
    ax.set_xlabel("Feller ratio $2\\kappa\\theta / \\xi^2$ (fixed $\\kappa=1.5, \\xi=0.5, \\rho=-0.7$)")
    ax.set_ylabel("Gamma Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(d) Controlled Feller Sweep Across $2\\kappa\\theta/\\xi^2 = 1$")
    ax.set_xlim(0.32, 1.68)
    ax.set_ylim(0.0, max(float(np.max(sech_m + sech_s)) * 1.25, 7.5))
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_4_scaling_and_mechanisms.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 5: SLV & Bates Dot Plots (NOT log-axis bars!) + Tightened Quadrature Axis
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), constrained_layout=True)
    gkeys = ("c", "cx", "gam", "cv", "cxv", "cvv")
    glbls = ["Price", "Delta", "Gamma", "Vega", "Vanna", "Volga"]
    x6 = np.arange(6)

    # (a) Non-affine 2D Heston-SLV dot plot with error bars
    ax = axes[0]
    b0_s = s1["audited"]["SLV::B0_slv"]
    m3_s = s1["audited"]["SLV::M3_slv"]
    m3_g = s4["gen_slv"]["M3_slv_gen"]
    ax.errorbar(x6 - 0.18, [b0_s["overall_mean"][k] * 100 for k in gkeys],
                yerr=[b0_s["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=5.8, elinewidth=1.5, capsize=2.8, label="B0_slv ($L_0=1$, $n=3$)")
    ax.errorbar(x6, [m3_s["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_s["overall_sd"][k] * 100 for k in gkeys],
                fmt="o", color=C_NAVY, ms=6.0, elinewidth=1.6, capsize=2.8, label="CV-SLV ($L_0=1$, $n=3$)")
    ax.errorbar(x6 + 0.18, [m3_g["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_g["overall_sd"][k] * 100 for k in gkeys],
                fmt="^", color=C_TEAL, ms=6.0, elinewidth=1.5, capsize=2.8, label="CV-SLV ($L_0(\\tau)\\neq 1$, $n=3$)")
    ax.set_yscale("log")
    ax.set_xticks(x6); ax.set_xticklabels(glbls)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(a) Non-Affine 2D Heston-SLV (vs. ADI)")
    ax.set_ylim(0.015, 220.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)

    # (b) Nonlocal 2D Bates SVJ PIDE dot plot with error bars
    ax = axes[1]
    b0_b = s3["B0_bates_3seed"]
    m3_b = s1["audited"]["BATES::M3_bates"]
    ax.errorbar(x6 - 0.14, [b0_b["overall_mean"][k] * 100 for k in gkeys],
                yerr=[b0_b["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=5.8, elinewidth=1.5, capsize=2.8, label="B0_bates (16-GH, $n=3$)")
    ax.errorbar(x6 + 0.14, [m3_b["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_b["overall_sd"][k] * 100 for k in gkeys],
                fmt="o", color=C_NAVY, ms=6.0, elinewidth=1.6, capsize=2.8, label="CV-Bates (Merton CV, $n=3$)")
    ax.set_yscale("log")
    ax.set_xticks(x6); ax.set_xticklabels(glbls)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(b) Nonlocal 2D Bates SVJ PIDE ($n=3$)")
    ax.set_ylim(0.025, 220.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)

    # (c) Bates quadrature refinement — TIGHTENED y-axis [1e-6, 5e-3]!
    ax = axes[2]
    qg = s4["bates_quad_gate"]
    taus_q = np.array([0.005, 0.02, 0.05, 0.10])
    for qk, lbl, col, mk in [
        ("gh16", "16-GH (tr. $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh16"]["overall_mean"]["gam"] * 100), C_RED, "o"),
        ("gh32", "32-GH (tr. $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh32"]["overall_mean"]["gam"] * 100), C_ORANGE, "s"),
        ("gh64", "64-GH (gate only)", C_PURPLE, "^"),
        ("split_gl32", "Split-GL-32 (tr. $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["split_gl32"]["overall_mean"]["gam"] * 100), C_NAVY, "D"),
    ]:
        vals = [max(qg[qk][str(t)], 1e-16) for t in taus_q]
        ax.loglog(taus_q, vals, marker=mk, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.set_xlabel("Maturity $\\tau$")
    ax.set_ylabel("Raw-Carrier Gate G2 Error ($\\ell_\\infty$)")
    ax.set_title("(c) Bates Raw-Carrier Jump Quadrature")
    ax.set_ylim(1.5e-6, 4.5e-3)
    ax.legend(loc="center left", frameon=True, framealpha=0.95, fontsize=7.4)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_5_slv_and_bates_pide.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 6: Honest Single-Surface Pareto & Measured 4D/7D Parametric Trade-Off
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

    # (a) Single fixed-parameter surface (d_param = 0) — ZERO colliding labels!
    ax = axes[0]
    adi_sec = s5["cached_adi_spline"]["build_sec"]
    pts_a = [
        (adi_sec, 0.127, "Cached 2D ADI\n(0.13% vs Fourier)", C_GREEN, "*", 13, (10, -4)),
        (658.0, 9.90, "M1 (P2)", C_GRAY, "o", 7, (-14, 10)),
        (907.0, 7.13, "M2 (P2)", C_ORANGE, "s", 7, (8, 5)),
        (2502.0, 1.66, "CV-Full (P2)", C_NAVY, "D", 8, (-52, -18)),
        (1454.0, 2.01, "CV-SLV", C_TEAL, "^", 8, (-18, 9)),
        (2053.0, 5.19, "CV-Bates", C_PURPLE, "v", 8, (-28, 10)),
    ]
    for bx, gy, lbl, col, mk, ms, ofs in pts_a:
        ax.loglog([bx], [gy], marker=mk, color=col, ms=ms, linestyle="None")
        ax.annotate(lbl, (bx, gy), xytext=ofs, textcoords="offset points", fontsize=8.1, color=col, fontweight="bold" if col in (C_GREEN, C_NAVY) else "normal")
    ax.set_xlabel("Offline build / training time (s, 6-thread CPU)")
    ax.set_ylabel("Gamma Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(a) Single Fixed-Parameter Surface ($d_{\\mathrm{param}}=0$)")
    ax.set_xlim(22.0, 5200.0)
    ax.set_ylim(0.08, 22.0)

    # (b) Measured Parametric Surrogates vs Equal-Box 4D Chebyshev (m_cheb=3, 4) — S1 FIXED!
    ax = axes[1]
    cb = rev2["chebyshev_trainbox_6out"]
    h7 = s5["parametric_7d_heston"]
    b10 = s5["parametric_10d_bates"]
    pts_b = [
        (cb["M3"]["build_fourier_sec"], cb["M3"]["errors"]["gam"]["median"] * 100.0,
         "4D Cheb $m_{\\mathrm{cheb}}=3$\n(81 Fourier, 2.42%)", C_GREEN, "s", 8, (8, 6)),
        (cb["M4"]["build_fourier_sec"], cb["M4"]["errors"]["gam"]["median"] * 100.0,
         "4D Cheb $m_{\\mathrm{cheb}}=4$\n(256 Fourier, 0.96%)", C_GREEN, "D", 8, (8, -10)),
        (h7["train_sec"], h7["oos_20_median_rel_rmse"]["gam"] * 100.0,
         "CV-Param-7D\n($d_{\\mathrm{param}}=4$, 2.98%)", C_NAVY, "o", 9, (-98, 8)),
        (b10["train_sec"], b10["oos_20_median_rel_rmse"]["gam"] * 100.0,
         "CV-Param-10D\n($d_{\\mathrm{param}}=7$, 19.7%)", C_PURPLE, "^", 9, (-104, -18)),
    ]
    for bx, gy, lbl, col, mk, ms, ofs in pts_b:
        ax.loglog([bx], [gy], marker=mk, color=col, ms=ms, mew=2.0, linestyle="None")
        ax.annotate(lbl, (bx, gy), xytext=ofs, textcoords="offset points", fontsize=7.8, color=col,
                    fontweight="bold" if col in (C_NAVY, C_GREEN) else "normal")
    # Connect Fourier Cheb m_cheb=3 -> 4
    ax.loglog([cb["M3"]["build_fourier_sec"], cb["M4"]["build_fourier_sec"]],
              [cb["M3"]["errors"]["gam"]["median"] * 100.0, cb["M4"]["errors"]["gam"]["median"] * 100.0],
              ":", color=C_GREEN, lw=1.4, alpha=0.8)
    # Projected non-affine ADI build costs as VERTICAL reference lines (no fake accuracy y-value!)
    ax.axvline(81 * 35.9, color=C_RED, ls="--", lw=1.3, alpha=0.85)
    ax.axvline(256 * 35.9, color=C_RED, ls=":", lw=1.3, alpha=0.85)
    ax.text(81 * 35.9 * 1.07, 11.5, "81$\\times$ ADI\n(2.9k s proj.\nbuild only)", fontsize=7.3, color=C_RED, va="top")
    ax.text(256 * 35.9 * 1.07, 11.5, "256$\\times$ ADI\n(9.2k s proj.\nbuild only)", fontsize=7.3, color=C_RED, va="top")
    ax.set_xlabel("Offline build / training time (s, 6-thread CPU)")
    ax.set_ylabel("20-Tuple OOS Median Gamma RMSE (%)")
    ax.set_title("(b) Parametric Build vs. Accuracy ($d_{\\mathrm{param}}=4, 7$; equal box)")
    ax.set_xlim(45.0, 28000.0)
    ax.set_ylim(0.55, 42.0)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_6_pareto_and_highdim.pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"[PASS] Generated 6 clean CSML vector PDF figures in {OUT_DIR}/", flush=True)


def sync_to_papers():
    """Copy the 6 regenerated vector PDFs to Paper 1 (figs_p1/) and Monograph (paper/fig22-25)."""
    import shutil

    p1_map = [
        ("fig_csml_1_conditioning_and_collapse.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_1_conditioning_and_collapse.pdf")),
        ("fig_csml_2_shootout_and_ablations.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_2_matched_shootout_and_ladder.pdf")),
        ("fig_csml_3_error_surfaces_and_slices.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_3_error_surfaces_and_slices.pdf")),
        ("fig_csml_4_scaling_and_mechanisms.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_4_convergence_scaling.pdf")),
        ("fig_csml_5_slv_and_bates_pide.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_5_slv_and_bates_pide.pdf")),
        ("fig_csml_6_pareto_and_highdim.pdf", os.path.join("paper", "papers", "figs_p1", "fig_p1_6_pareto_and_highdim.pdf")),
    ]
    main_map = [
        ("fig_csml_1_conditioning_and_collapse.pdf", os.path.join("paper", "fig22_ntk_and_smalltau.pdf")),
        ("fig_csml_2_shootout_and_ablations.pdf", os.path.join("paper", "fig23_matched_shootout_10seed.pdf")),
        ("fig_csml_4_scaling_and_mechanisms.pdf", os.path.join("paper", "fig24_scaling_and_feller.pdf")),
        ("fig_csml_6_pareto_and_highdim.pdf", os.path.join("paper", "fig25_pareto_chebyshev.pdf")),
    ]
    for src_name, dst in p1_map + main_map:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(OUT_DIR, src_name), dst)
    print("[PASS] Synced redesigned vector PDFs to paper/papers/figs_p1/ and paper/fig22-25.", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-papers", action="store_true", help="Also copy vector PDFs into Paper 1 and Monograph.")
    args = ap.parse_args()
    generate_all()
    if args.sync_papers:
        sync_to_papers()
