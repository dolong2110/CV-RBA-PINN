"""cs54539_figures.py - High-Legibility Publication-Grade Vector Figures for CSML Reports.

Reads `runs/paper1_jcp_pde_report.json`, `runs/cs54539_revision_report.json`,
`runs/cs54539_revision_r2.json`, and `runs/cs54539_revision_r3.json` and writes 6
large-font, print-legible vector PDF figures to `cs54539/figs_csml/`:
  - Compact 8.4-8.8 in canvas with 11-12.8 pt Matplotlib fonts -> 7.2-8.5 pt true print size
    at 5.5 in NeurIPS textwidth (2x+ larger than prior 13.2 in layouts!)
  - Zero legend/label overlaps, clear visual hierarchy
  - Fig 1: Init NTK (5 paired batch/init trials, M=256), Small-tau Collapse, Residual-Greek Coupling
  - Fig 2: Matched 4x80 Comparison (grouped by n), 3-Tier Ablation Ladder, Wing-Envelope Sweep
  - Fig 3: Error Surfaces (darker=larger) & 1D Low-Variance Greek Slices (P2, Seed 0)
  - Fig 4 (2x2): N_int Scaling, Width W Scaling, Loss Descent, Controlled Feller Sweep
  - Fig 5: Non-Affine 2D SLV & Nonlocal 2D Bates Dot Plots + Quadrature Aliasing
  - Fig 6: Neural vs Classical Cost-Accuracy Frontier (incl. m=3,4,5 raw & carrier-subtracted Cheb)
"""

import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s

OUT_DIR = os.path.join("cs54539", "figs_csml")
P1_JSON = os.path.join("runs", "paper1_jcp_pde_report.json")
REV_JSON = os.path.join("runs", "cs54539_revision_report.json")
REV2_JSON = os.path.join("runs", "cs54539_revision_r2.json")
REV3_JSON = os.path.join("runs", "cs54539_revision_r3.json")


def _setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11.2,
        "axes.titlesize": 11.8,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.0,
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
    with open(REV3_JSON) as f:
        rev3 = json.load(f)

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

    # ==========================================================================
    # Fig 1: Spacious 2-Row Layout (Top wide NTK; Bottom Small-tau + Coupling)
    # ==========================================================================
    fig = plt.figure(figsize=(8.6, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # (a) Init NTK (M=256, 5 paired batch/init trials) — full width so legend & curves breathe
    ax = fig.add_subplot(gs[0, :])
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
        ax.semilogy(idx, mu, color=col, ls=ls, lw=2.2, label=f"{lbl} ({k100:.1e})")
        ax.fill_between(idx, lo, hi, color=col, alpha=0.11)
    ax.set_xlabel("Eigenvalue index $k$")
    ax.set_ylabel("Normalized NTK $\\mu_k / \\mu_1$")
    ax.set_title("(a) Initialization NTK Decay ($M=256$, 5 paired batch/init trials; legend shows median $\\mathrm{cond}_{1:100}$)")
    ax.set_ylim(1e-13, 4.0)
    ax.set_xlim(1, 100)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.96, fontsize=8.7)

    # (b) Small-tau self-similar collapse
    ax = fig.add_subplot(gs[1, 0])
    e1 = ph1["e1_small_tau_asymp"]
    zs_e1 = np.array(e1["zs"])
    f_lim = np.array(e1["f_asymp"])
    ax.plot(zs_e1, f_lim, color="black", lw=2.4, ls="-", label="Limit $-\\frac{\\rho\\xi}{4}z\\varphi(z)$", zorder=5)
    for tau_s, col, ls in [("0.08", C_TEAL, "--"), ("0.02", C_ORANGE, "-."), ("0.005", C_NAVY, ":")]:
        tinfo = e1["taus"][tau_s]
        dev = tinfo["max_abs_pinn_vs_asymp"]
        ax.plot(zs_e1, tinfo["u_pinn_over_tau"], color=col, ls=ls, lw=2.1, label=f"$\\tau={tau_s}$ ($\\Delta={dev:.1e}$)")
    ax.set_xlabel("Self-similar moneyness $z = x / \\sqrt{w_{\\mathrm{exp}}}$")
    ax.set_ylabel("Correction rate $u_\\phi / \\tau$")
    ax.set_title("(b) Small-$\\tau$ Collapse ($v=0.04$)")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-0.029, 0.034)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.4)

    # (c) Within-arm residual-Greek coupling
    ax = fig.add_subplot(gs[1, 1])
    traj = ph2["probes"]["trajectory"]["trajectory"]
    t_pts = [pt for pt in traj if pt["tag"] != "init"]
    tx = np.array([pt["weighted_pde_res_l2"] for pt in t_pts])
    tg = np.array([pt["gam_rel"] * 100.0 for pt in t_pts])
    tv = np.array([pt["cxv_rel"] * 100.0 for pt in t_pts])
    ax.loglog(tx, tg, "-o", color=C_NAVY, lw=2.1, ms=5.8, label="CV-Base traj. (Gamma)")
    ax.loglog(tx, tv, "--s", color=C_TEAL, lw=1.7, ms=5.0, alpha=0.88, label="CV-Base traj. (Vanna)")
    slp_t, _ = np.polyfit(np.log10(tx), np.log10(tg), 1)
    r2_t = float(np.corrcoef(np.log10(tx), np.log10(tg))[0, 1] ** 2)
    pts_cv = [pt for pt in s1["thm1_correlation"] if pt["arm"] not in ("A0_intr", "B0")]
    pts_a0 = [pt for pt in s1["thm1_correlation"] if pt["arm"] == "A0_intr"]
    ax.loglog([pt["weighted_pde_res_l2"] for pt in pts_cv], [pt["gam_rel"] * 100.0 for pt in pts_cv],
              "D", color=C_ORANGE, ms=6.0, alpha=0.85, label="Carrier arms (Gamma)")
    if pts_a0:
        ax.loglog([pts_a0[0]["weighted_pde_res_l2"]], [pts_a0[0]["gam_rel"] * 100.0],
                  "X", color=C_RED, ms=8.8, label="A0_intr (misses $\\delta(x)$)")
    ax.annotate("Adam 100", (tx[0], tg[0]), xytext=(-48, 8), textcoords="offset points", fontsize=8.4, color=C_NAVY)
    ax.annotate("L-BFGS end", (tx[-1], tg[-1]), xytext=(8, -5), textcoords="offset points", fontsize=8.4, color=C_NAVY)
    ax.text(0.04, 0.90, f"Slope $= {slp_t:.2f}$ ($R^2={r2_t:.2f}$)", transform=ax.transAxes,
            fontsize=9.0, color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GRAY, alpha=0.92))
    ax.set_xlabel("Weighted PDE residual $\\|r\\|_{L^2(\\tilde{w})}$")
    ax.set_ylabel("Relative $\\ell_2$ Error (%)")
    ax.set_title("(c) Residual–Greek Coupling")
    ax.set_xlim(1.6e-5, 2.2e-2)
    ax.set_ylim(1.0, 280.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.2)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_1_conditioning_and_collapse.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 2: Spacious 2-Column Layout (Left tall Matched Comparison; Right Ladder + Sweep)
    # ==========================================================================
    fig = plt.figure(figsize=(8.6, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0])

    # (a) Matched 4x80 comparison grouped by seed count
    ax = fig.add_subplot(gs[:, 0])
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
    ax.axhline(2.5, color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
    ax.axhline(8.5, color=C_NAVY, ls="--", lw=1.2, alpha=0.85)
    ax.axhspan(8.5, 11.6, color=C_NAVY, alpha=0.06)
    ax.errorbar([r[1] for r in rows_sh], ys - 0.15, xerr=[r[2] for r in rows_sh], fmt="o",
                color=C_NAVY, ms=6.2, elinewidth=1.7, capsize=3.2, label="Gamma (%)")
    ax.errorbar([r[3] for r in rows_sh], ys + 0.15, xerr=[r[4] for r in rows_sh], fmt="s",
                color=C_TEAL, ms=5.6, elinewidth=1.5, capsize=3.2, alpha=0.92, label="Vanna (%)")
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows_sh], fontsize=9.3)
    for idx_y in (9, 10, 11):
        ax.get_yticklabels()[idx_y].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(a) Matched $4\\times 80$ Comparison (grouped by $n$)")
    ax.set_xlim(1.5, 185.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.0)

    # (b) 3-tier ablation ladder (4 Greeks)
    ax = fig.add_subplot(gs[0, 1])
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
        ax.semilogy(xl, vals, marker=mk, color=col, lw=2.0, ms=5.6, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([l for _, l in lad], fontsize=8.8, rotation=22)
    ax.set_ylabel("Rel. $\\ell_2$ RMSE (%)")
    ax.set_title("(b) Design Progression (P2, 4 Greeks)")
    ax.set_ylim(0.8, 650.0)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.4)

    # (c) Wing-envelope sweep
    ax = fig.add_subplot(gs[1, 1])
    asw = s3["alpha_sweep_3seed"]
    a_vals = np.array([0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20])
    gm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["gam"] * 100.0 for a in a_vals])
    gs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["gam"] * 100.0 for a in a_vals])
    vm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["cxv"] * 100.0 for a in a_vals])
    vs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["cxv"] * 100.0 for a in a_vals])
    ax.axvspan(0.32, 1.23, color=C_GREEN, alpha=0.11, label="Low-err. $[0.35, 1.20]$")
    ax.errorbar(a_vals, gm_a, yerr=gs_a, fmt="-o", color=C_NAVY, lw=2.0, ms=5.8, capsize=3.2, label="Gamma (%)")
    ax.errorbar(a_vals, vm_a, yerr=vs_a, fmt="--s", color=C_TEAL, lw=1.9, ms=5.4, capsize=3.2, label="Vanna (%)")
    ax.set_xlabel("Wing decay $\\omega_z$ in $\\mathrm{sech}(\\omega_z z)$")
    ax.set_ylabel("3-Seed RMSE (%)")
    ax.set_title("(c) Wing-Envelope Sweep (P2, $n=3$)")
    ax.set_xlim(-0.06, 1.28)
    ax.set_ylim(2.5, 24.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_2_shootout_and_ablations.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 2 (Peer-Review Edition): 2-Panel Only (Omits Wing-Envelope Sweep)
    # ==========================================================================
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(8.8, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True
    )
    peer_labels = {
        "A0_intr80 (n=3)": "Intrinsic Sub. (n=3)",
        "B0_rar80 (n=3)": "Naive PDE (n=3)",
        "A0_smooth (n=3)": "Smooth Payoff (n=3)",
        "CV+v/tau (n=3)": "CV+Unscaled (n=3)",
    }
    ax_l.axhline(2.5, color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
    ax_l.axhline(8.5, color=C_NAVY, ls="--", lw=1.2, alpha=0.85)
    ax_l.axhspan(8.5, 11.6, color=C_NAVY, alpha=0.06)
    ax_l.errorbar([r[1] for r in rows_sh], ys - 0.15, xerr=[r[2] for r in rows_sh], fmt="o",
                  color=C_NAVY, ms=6.2, elinewidth=1.7, capsize=3.2, label="Gamma (%)")
    ax_l.errorbar([r[3] for r in rows_sh], ys + 0.15, xerr=[r[4] for r in rows_sh], fmt="s",
                  color=C_TEAL, ms=5.6, elinewidth=1.5, capsize=3.2, alpha=0.92, label="Vanna (%)")
    ax_l.set_xscale("log")
    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([peer_labels.get(r[0], r[0]) for r in rows_sh], fontsize=9.2)
    for idx_y in (9, 10, 11):
        ax_l.get_yticklabels()[idx_y].set_fontweight("bold")
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax_l.set_title("(a) Matched $4\\times 80$ Comparison (grouped by $n$)")
    ax_l.set_xlim(1.5, 185.0)
    ax_l.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.0)

    lad_peer = [
        ("P2::B0", "B0"),
        ("P2::A1", "A1"),
        ("P2::M1", "M1"),
        ("P2::M2_zv_lw", "M2"),
        ("P2::M3_rar_80", "CV-RAR"),
        ("P2::M3_sech_80", "CV-Full"),
    ]
    xl_p = np.arange(len(lad_peer))
    for metric, lbl, col, mk in [("gam", "Gamma", C_NAVY, "o"), ("cxv", "Vanna", C_TEAL, "s"),
                                 ("cv", "Vega", C_ORANGE, "^"), ("cvv", "Volga", C_PURPLE, "D")]:
        vals = [aud[k]["overall_mean"][metric] * 100.0 for k, _ in lad_peer]
        ax_r.semilogy(xl_p, vals, marker=mk, color=col, lw=2.1, ms=6.0, label=lbl)
    ax_r.set_xticks(xl_p)
    ax_r.set_xticklabels([l for _, l in lad_peer], fontsize=9.2, rotation=20)
    ax_r.set_ylabel("Rel. $\\ell_2$ RMSE (%)")
    ax_r.set_title("(b) Design Progression (P2, 4 Greeks)")
    ax_r.set_ylim(0.8, 650.0)
    ax_r.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.8)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_2_peer.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 3: Error Surfaces & 1D Boundary-Layer Slices (Compact 8.8 x 4.9 in!)
    # ==========================================================================
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    preds_p2 = {}
    for arm_k, kind_k in [("B0", "tier1"), ("M1", "tier1"), ("M3_sech_80", "m3")]:
        pfn, _, _ = p1s.load_existing_checkpoint_price_fn(kind_k, arm_k, "P2", 0)
        preds_p2[arm_k] = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)

    fig = plt.figure(figsize=(8.8, 4.85), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])
    zs_arr = np.asarray(hgv.EVAL_ZS)
    vs_arr = np.asarray(hgv.EVAL_VS)
    vmin_h, vmax_h = 1e-4, 25.0
    for col_i, (arm_k, title_k) in enumerate([
        ("B0", "(a) B0 $|\\hat{\\Gamma}-\\Gamma|$"),
        ("M1", "(b) M1 $|\\hat{\\Gamma}-\\Gamma|$"),
        ("M3_sech_80", "(c) CV-Full $|\\hat{\\Gamma}-\\Gamma|$"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        err = np.maximum(np.abs(preds_p2[arm_k]["gam"][0] - ref_p2["gam"][0]), vmin_h)
        im = ax.pcolormesh(zs_arr, np.arange(len(vs_arr)), err, shading="nearest",
                           norm=LogNorm(vmin=vmin_h, vmax=vmax_h), cmap="magma_r")
        ax.set_yticks(np.arange(len(vs_arr)))
        ax.set_yticklabels([f"{v:.3f}" for v in vs_arr], fontsize=9.2)
        ax.set_xlabel("Moneyness $z$")
        if col_i == 0:
            ax.set_ylabel("Variance $v$")
        ax.set_title(title_k)
        if col_i == 2:
            cb = fig.colorbar(im, ax=ax, pad=0.03)
            cb.set_label("Abs. err. (darker=larger)", fontsize=9.5)

    it_s, iv_s = 1, 0  # tau=0.05, v=0.005
    for col_i, (gkey, ylab, ttl) in enumerate([
        ("gam", "Gamma $\\Gamma_{\\mathrm{norm}}$", "(d) Gamma ($\\tau=0.05, v=0.005$)"),
        ("cxv", "Vanna $c_{xv}$", "(e) Vanna ($\\tau=0.05, v=0.005$)"),
        ("cvv", "Volga $c_{vv}$", "(f) Volga ($\\tau=0.05, v=0.005$)"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        ax.plot(zs_arr, ref_p2[gkey][it_s, iv_s], color="black", lw=2.3, label="Exact")
        ax.plot(zs_arr, preds_p2["B0"][gkey][it_s, iv_s], color=C_RED, ls=":", lw=1.9, label="B0")
        ax.plot(zs_arr, preds_p2["M1"][gkey][it_s, iv_s], color=C_ORANGE, ls="--", lw=1.9, label="M1")
        ax.plot(zs_arr, preds_p2["M3_sech_80"][gkey][it_s, iv_s], color=C_NAVY, ls="-.", lw=2.1, label="CV-Full")
        ax.set_xlabel("Moneyness $z$")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        if col_i == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.6)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_3_error_surfaces_and_slices.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 4 (2x2): N_int Scaling, Width W Scaling, Loss Descent, & Feller Sweep
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8), constrained_layout=True)

    ax = axes[0, 0]
    ns = np.array([4096, 8192, 16384, 32768])
    c_sc = s4["collocation_scaling"]
    g_l2 = np.array([c_sc[str(n)]["overall_mean"]["gam"] * 100.0 for n in ns])
    g_l2_s = np.array([c_sc[str(n)]["overall_sd"]["gam"] * 100.0 for n in ns])
    v_l2 = np.array([c_sc[str(n)]["overall_mean"]["cxv"] * 100.0 for n in ns])
    g_li = np.array([c_sc[str(n)]["overall_max_abs_mean"]["gam"] for n in ns])
    ax.errorbar(ns, g_l2, yerr=g_l2_s, fmt="-o", color=C_NAVY, lw=2.0, ms=6.0, capsize=3.2, label="Gamma $\\ell_2$")
    ax.plot(ns, v_l2, "--s", color=C_TEAL, lw=1.9, ms=5.4, label="Vanna $\\ell_2$")
    ax.plot(ns, g_li, ":^", color=C_RED, lw=1.9, ms=5.6, label="Gamma $\\ell_\\infty$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.set_xlabel("Base collocation count $N_{\\mathrm{int}}$")
    ax.set_ylabel("Error ($\\ell_2$ % / $\\ell_\\infty$ abs.)")
    ax.set_title("(a) Collocation Scaling (P2, $n=2$)")
    ax.set_ylim(1.5, 26.0)
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.95, fontsize=8.0)

    ax = axes[0, 1]
    ws = np.array([32, 48, 64, 80, 112])
    w_sc = s4["width_scaling"]
    gw = np.array([w_sc[str(w)]["overall_mean"]["gam"] * 100.0 for w in ws])
    gw_s = np.array([w_sc[str(w)]["overall_sd"]["gam"] * 100.0 for w in ws])
    vw = np.array([w_sc[str(w)]["overall_mean"]["cxv"] * 100.0 for w in ws])
    vgw = np.array([w_sc[str(w)]["overall_mean"]["cv"] * 100.0 for w in ws])
    ax.errorbar(ws, gw, yerr=gw_s, fmt="-o", color=C_NAVY, lw=2.0, ms=6.0, capsize=3.2, label="Gamma")
    ax.plot(ws, vw, "--s", color=C_TEAL, lw=1.9, ms=5.4, label="Vanna")
    ax.plot(ws, vgw, "-.^", color=C_ORANGE, lw=1.9, ms=5.4, label="Vega")
    ax.set_yscale("log"); ax.set_xticks(ws)
    ax.set_xlabel("Hidden layer width $W$ (depth $= 4$)")
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(b) Network Width Scaling (P2, $n=2$)")
    ax.set_ylim(1.8, 32.0)
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.95, fontsize=8.4)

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
        ax.semilogy(xs_t, ys_t, color=col_k, ls=ls_k, lw=2.0, label=lbl_k)
    ax.axvline(4000, color=C_GRAY, ls=":", lw=1.3)
    ax.text(3850, 2.5e-3, "RAR-L-BFGS →", fontsize=8.5, color=C_GRAY, ha="right")
    ax.set_xlabel("Cumulative optimizer evaluations")
    ax.set_ylabel("Weighted PDE + Edge Loss")
    ax.set_title("(c) Stage-by-Stage Loss Descent (Seed 0)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.3)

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
    ax.axvline(1.0, color=C_GRAY, ls="--", lw=1.3, label="Feller = 1")
    ax.errorbar(fr_x - 0.025, sech_m, yerr=sech_s, fmt="-o", color=C_ORANGE, lw=2.0, ms=6.2, capsize=3.5, label="CV-Base (no $\\eta$)")
    ax.errorbar(fr_x + 0.025, cor_m, yerr=cor_s, fmt="-D", color=C_NAVY, lw=2.1, ms=6.2, capsize=3.5, label="CV+Corner (+$\\eta$)")
    ax.set_xticks(fr_x)
    ax.set_xticklabels(["0.48\n(P2, n=10)", "1.00\n(n=3)", "1.50\n(n=3)"])
    ax.set_xlabel("Feller ratio $2\\kappa\\theta / \\xi^2$")
    ax.set_ylabel("Gamma RMSE (%)")
    ax.set_title("(d) Controlled Feller Sweep")
    ax.set_xlim(0.30, 1.70)
    ax.set_ylim(0.0, max(float(np.max(sech_m + sech_s)) * 1.25, 8.2))
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.4)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_4_scaling_and_mechanisms.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 5: SLV & Bates Dot Plots + Quadrature Refinement (Compact 8.8 x 5.0)
    # ==========================================================================
    fig = plt.figure(figsize=(8.8, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    gkeys = ("c", "cx", "gam", "cv", "cxv", "cvv")
    glbls = ["Price", "Delta", "Gamma", "Vega", "Vanna", "Volga"]
    x6 = np.arange(6)

    ax = fig.add_subplot(gs[0, 0])
    b0_s = s1["audited"]["SLV::B0_slv"]
    m3_s = s1["audited"]["SLV::M3_slv"]
    m3_g = s4["gen_slv"]["M3_slv_gen"]
    ax.errorbar(x6 - 0.18, [b0_s["overall_mean"][k] * 100 for k in gkeys],
                yerr=[b0_s["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=6.0, elinewidth=1.6, capsize=3.0, label="B0_slv ($L_0=1$)")
    ax.errorbar(x6, [m3_s["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_s["overall_sd"][k] * 100 for k in gkeys],
                fmt="o", color=C_NAVY, ms=6.2, elinewidth=1.7, capsize=3.0, label="CV-SLV ($L_0=1$)")
    ax.errorbar(x6 + 0.18, [m3_g["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_g["overall_sd"][k] * 100 for k in gkeys],
                fmt="^", color=C_TEAL, ms=6.2, elinewidth=1.6, capsize=3.0, label="CV-SLV ($L_0\\neq 1$)")
    ax.set_yscale("log"); ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=9.2)
    ax.set_ylabel("Rel. $\\ell_2$ RMSE (%)")
    ax.set_title("(a) Non-Affine 2D Heston-SLV ($n=3$)")
    ax.set_ylim(0.015, 220.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

    ax = fig.add_subplot(gs[0, 1])
    b0_b = s3["B0_bates_3seed"]
    m3_b = s1["audited"]["BATES::M3_bates"]
    ax.errorbar(x6 - 0.14, [b0_b["overall_mean"][k] * 100 for k in gkeys],
                yerr=[b0_b["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=6.0, elinewidth=1.6, capsize=3.0, label="B0_bates (16-GH)")
    ax.errorbar(x6 + 0.14, [m3_b["overall_mean"][k] * 100 for k in gkeys],
                yerr=[m3_b["overall_sd"][k] * 100 for k in gkeys],
                fmt="o", color=C_NAVY, ms=6.2, elinewidth=1.7, capsize=3.0, label="CV-Bates (Merton CV)")
    ax.set_yscale("log"); ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=9.2)
    ax.set_ylabel("Rel. $\\ell_2$ RMSE (%)")
    ax.set_title("(b) Nonlocal 2D Bates SVJ PIDE ($n=3$)")
    ax.set_ylim(0.025, 220.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.4)

    ax = fig.add_subplot(gs[1, :])
    qg = s4["bates_quad_gate"]
    taus_q = np.array([0.005, 0.02, 0.05, 0.10])
    for qk, lbl, col, mk in [
        ("gh16", "16-GH (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh16"]["overall_mean"]["gam"] * 100), C_RED, "o"),
        ("gh32", "32-GH (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh32"]["overall_mean"]["gam"] * 100), C_ORANGE, "s"),
        ("gh64", "64-GH (gate check only)", C_PURPLE, "^"),
        ("split_gl32", "Split-GL-32 (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["split_gl32"]["overall_mean"]["gam"] * 100), C_NAVY, "D"),
    ]:
        vals = [max(qg[qk][str(t)], 1e-16) for t in taus_q]
        ax.loglog(taus_q, vals, marker=mk, color=col, lw=2.1, ms=6.0, label=lbl)
    ax.set_xlabel("Maturity $\\tau$")
    ax.set_ylabel("Raw-Carrier Gate G2 Error ($\\ell_\\infty$)")
    ax.set_title("(c) Bates Raw-Carrier Jump Quadrature Aliasing vs. Maturity")
    ax.set_ylim(1.2e-6, 4.5e-3)
    ax.legend(loc="center left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.4)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_5_slv_and_bates_pide.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Fig 6: Neural vs Classical Cost-Accuracy Frontier (Compact 8.6 x 3.7 in!)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.75), constrained_layout=True)

    # (a) Single fixed-parameter surface (d_param = 0) — fixed x-axis label (no misleading 6-thread claim!)
    ax = axes[0]
    adi_sec = s5["cached_adi_spline"]["build_sec"]
    pts_a = [
        (adi_sec, 0.127, "Cached 2D ADI\n(0.13%)", C_GREEN, "*", 14, (8, -4)),
        (658.0, 9.90, "M1 (P2)", C_GRAY, "o", 7.5, (-22, 9)),
        (907.0, 7.13, "M2 (P2)", C_ORANGE, "s", 7.5, (-54, -4)),
        (2502.0, 1.66, "CV-Full", C_NAVY, "D", 8.5, (-44, -18)),
        (1454.0, 2.01, "CV-SLV", C_TEAL, "^", 8.5, (-46, 7)),
        (2053.0, 5.19, "CV-Bates", C_PURPLE, "v", 8.5, (-14, 10)),
    ]
    for bx, gy, lbl, col, mk, ms, ofs in pts_a:
        ax.loglog([bx], [gy], marker=mk, color=col, ms=ms, linestyle="None")
        ax.annotate(lbl, (bx, gy), xytext=ofs, textcoords="offset points", fontsize=9.0, color=col,
                    fontweight="bold" if col in (C_GREEN, C_NAVY) else "normal")
    ax.set_xlabel("Offline build / training time (s)")
    ax.set_ylabel("Gamma Rel. $\\ell_2$ RMSE (%)")
    ax.set_title("(a) Fixed Surface ($d_{\\mathrm{param}}=0$)")
    ax.set_xlim(22.0, 5500.0)
    ax.set_ylim(0.08, 22.0)

    # (b) Parametric Neural vs Equal-Box 4D Chebyshev (m=3,4,5 raw & carrier-subtracted)
    ax = axes[1]
    cb_r3 = rev3["u4_chebyshev_controls"]
    h7 = s5["parametric_7d_heston"]
    b10 = s5["parametric_10d_bates"]
    # Plot raw Chebyshev (m=3,4,5 using 6-worker build times) and carrier-subtracted Chebyshev
    cheb_raw_x = [cb_r3[f"M{m}_raw"]["build_wall_6workers_sec"] for m in (3, 4, 5)]
    cheb_raw_y = [cb_r3[f"M{m}_raw"]["errors"]["gam"]["median"] * 100.0 for m in (3, 4, 5)]
    cheb_cv_y = [cb_r3[f"M{m}_cv_carrier"]["errors"]["gam"]["median"] * 100.0 for m in (3, 4, 5)]

    ax.loglog(cheb_raw_x, cheb_raw_y, ":s", color=C_GREEN, lw=1.6, ms=7.2, mfc="white", mew=1.8, label="4D Cheb raw ($m=3,4,5$)")
    ax.loglog(cheb_raw_x, cheb_cv_y, "-D", color=C_GREEN, lw=2.0, ms=7.2, label="4D Cheb + BS CV ($m=3,4,5$)")
    ax.annotate("$m=3$", (cheb_raw_x[0], cheb_raw_y[0]), xytext=(7, 3), textcoords="offset points", fontsize=8.6, color=C_GREEN)
    ax.annotate("$m=4$", (cheb_raw_x[1], cheb_cv_y[1]), xytext=(7, 2), textcoords="offset points", fontsize=8.6, color=C_GREEN)
    ax.annotate("$m=5$ (0.44%)", (cheb_raw_x[2], cheb_cv_y[2]), xytext=(8, -4), textcoords="offset points", fontsize=8.6, color=C_GREEN, fontweight="bold")

    ax.loglog([h7["train_sec"]], [h7["oos_20_median_rel_rmse"]["gam"] * 100.0], "o", color=C_NAVY, ms=9.0)
    ax.annotate("CV-Param-7D\n(2.98% grid /\n2.75% off-grid)", (h7["train_sec"], h7["oos_20_median_rel_rmse"]["gam"] * 100.0),
                xytext=(-94, -4), textcoords="offset points", fontsize=8.3, color=C_NAVY, fontweight="bold")
    ax.loglog([b10["train_sec"]], [b10["oos_20_median_rel_rmse"]["gam"] * 100.0], "^", color=C_PURPLE, ms=9.0)
    ax.annotate("CV-Param-10D\n(19.7%)", (b10["train_sec"], b10["oos_20_median_rel_rmse"]["gam"] * 100.0),
                xytext=(-96, -24), textcoords="offset points", fontsize=8.3, color=C_PURPLE)

    ax.axvline(81 * 35.9, color=C_RED, ls="--", lw=1.4, alpha=0.85)
    ax.axvline(256 * 35.9, color=C_RED, ls=":", lw=1.4, alpha=0.85)
    ax.text(81 * 35.9 * 1.08, 12.0, "81$\\times$ ADI\n(2.9k s)", fontsize=8.1, color=C_RED, va="top")
    ax.text(256 * 35.9 * 1.08, 12.0, "256$\\times$ ADI\n(9.2k s)", fontsize=8.1, color=C_RED, va="top")
    ax.set_xlabel("Offline build / training time (s)")
    ax.set_ylabel("20-Tuple Median Gamma RMSE (%)")
    ax.set_title("(b) Parametric ($d_{\\mathrm{param}}=4, 7$; equal box)")
    ax.set_xlim(18.0, 26000.0)
    ax.set_ylim(0.30, 62.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.9)

    fig.savefig(os.path.join(OUT_DIR, "fig_csml_6_pareto_and_highdim.pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"[PASS] Generated 7 high-legibility CSML vector PDF figures (incl. peer Fig 2) in {OUT_DIR}/", flush=True)


if __name__ == "__main__":
    generate_all()
