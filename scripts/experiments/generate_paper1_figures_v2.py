"""generate_paper1_figures_v2.py — Publication-grade vector PDF figures for Paper 1.

Addresses every visual, typography, legend, axis, and data-integrity audit item:
  - TrueType fonts everywhere (pdf.fonttype = 42, ps.fonttype = 42 -> 0 Type 3 fonts!)
  - Fig 1: Median (not mean) NTK decay with legend outside, 10^0 tick, M1_noz & B0_pde_z;
           Small-tau collapse with Exact Fourier overlay & clean 10^-3 scientific notation;
           Residual-Greek coupling with fitted regression line, clean label offsets & ||R||_{2,w}
  - Fig 2: Matched 4x80 comparison with u=0, unconfounded controls (M1_noz_m, B0_6in_m, A0_smooth_6in_m),
           CV+Share (n=5), 4x60 label for FF-Mod, seeds 0-2 refs for Base/RBA/Corner, offset A0_intr80,
           and individual seed dots behind n=10 core bars;
           Development progression (4 Greeks) with 10^3 tick, u=0, CV-Full+Corner, SD error bars,
           and disconnected A1 side branch;
           Wing-envelope sweep marking omega_z = 0.35 a priori choice
  - Fig 3: Validation-grid Gamma error heatmaps at tau=0.05 (aligned with d-f, vmax=10^2, extend='max');
           1D slices at (tau=0.05, v=0.005) with error-residual subpanels below each curve
  - Fig 4: Full y-ticks (2, 3, 5, 10, 20), twin axis for l_inf in (a), raw 2-seed dots in (a,b);
           RAR round markers (R1, R2, R3), 10^-6 tick, and CV-Full+Corner endpoint in (c);
           Matched n=3 curve alongside n=10 at ratio 0.48 in (d)
  - Fig 5: 0 Type 3 fonts; u=0 & B0_slv_gen (n=3) & L0(0)=1.25 matched vs unmatched in (a);
           u=0 Merton carrier in (b); clear raw-carrier Gate G2 vs carrier-subtracted trained Gamma in (c)
  - Fig 6: PDE families distinguished by marker shape + thread counts noted + CV-Full+Cor/SLV+Cor/M1/M2 in (a);
           4D Cheb raw & +CV (m=3,4,5), separated 7D points (20t & 100t), diagnostic 10D Bates, and
           measured 6-worker parallel ADI reference lines (1,100 s & 3,477 s) in (b)

Writes directly to paper/papers/figs_p1/fig_p1_{1..6}_*.pdf.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s

OUT_DIR = ROOT / "paper/papers/figs_p1"


def _fmt_sci(val: float) -> str:
    s = f"{val:.1e}"
    mant, exp = s.split("e")
    return rf"{mant}\times 10^{{{int(exp)}}}"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.2,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavuserif",
    })


def generate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()

    p1 = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    rev = json.loads((ROOT / "runs/cs54539_revision_report.json").read_text())
    rev3 = json.loads((ROOT / "runs/cs54539_revision_r3.json").read_text())
    fast = json.loads((ROOT / "runs/paper1_review_audit_fast.json").read_text())
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    r2_sum = json.loads((ROOT / "runs/paper1_round2_summary.json").read_text())
    r3_sum = json.loads((ROOT / "runs/paper1_round3_summary.json").read_text())

    s1, s2, s3, s4, s5 = p1["stage1"], p1["stage2"], p1["stage3"], p1["stage4"], p1["stage5"]
    ph1, ph2 = rev["phase1"], rev["phase2"]
    u0_all = fast["section1_u0_baselines"]

    C_NAVY = "#1b365d"
    C_TEAL = "#008080"
    C_RED = "#c0392b"
    C_ORANGE = "#d35400"
    C_PURPLE = "#6c3483"
    C_GRAY = "#566573"
    C_GREEN = "#1e8449"
    C_BROWN = "#873600"
    C_BLUE = "#2471a3"

    # ==========================================================================
    # FIG 1: Conditioning (Median NTK, legend outside), Small-tau + Fourier, Coupling + Fit
    # ==========================================================================
    fig = plt.figure(figsize=(9.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0])

    # (a) Median NTK Decay (M=256, 5 paired trials)
    ax = fig.add_subplot(gs[0, :])
    m256 = fast["section2_ntk_invariance"]["M256"]["arms"]
    idx = np.arange(1, 101)
    ntk_styles = [
        ("B0_pde_z", "B0-pde-z ($+\\tanh$, ungated)", "#8e44ad", "-."),
        ("B0_full", "B0-full (PDE+100$\\times$term)", C_RED, "-"),
        ("A0_intr", "A0-intr ($=$ M1-noz-80)", C_ORANGE, "--"),
        ("M1_noz", "M1-noz-80 (raw inputs)", "#f39c12", ":"),
        ("B0_pde_only", "B0-pde-only", "#e74c3c", ":"),
        ("A1_spot", "A1 (spot BS)", C_BROWN, "-."),
        ("M1_exp", "M1 (exp BS, $+z$)", C_TEAL, "--"),
        ("CV_Base_wt", "CV-Base (weighted)", C_NAVY, "-"),
        ("CV_Corner_wt", "CV+Corner ($+\\eta$, wt.)", C_GREEN, "-"),
    ]
    for key, lbl, col, ls in ntk_styles:
        d_k = m256[key]
        med = np.array(d_k["norm_eigs_median_100"])
        lo = np.array(d_k["norm_eigs_min_100"])
        hi = np.array(d_k["norm_eigs_max_100"])
        k100 = d_k["kappa_1_100_median"]
        lw = 2.4 if key in ("CV_Base_wt", "CV_Corner_wt", "B0_full", "B0_pde_z") else 1.8
        ax.semilogy(idx, med, color=col, ls=ls, lw=lw, label=f"{lbl} ({k100:.1e})")
        if key not in ("M1_noz",):  # avoid double shading with identical A0_intr
            ax.fill_between(idx, lo, hi, color=col, alpha=0.09)
    ax.set_xlabel("Eigenvalue index $k$")
    ax.set_ylabel("Median normalized $\\mu_k / \\mu_1$")
    ax.set_title("(a) Initialization NTK Decay ($M=256$, 5 paired trials; median $\\mathrm{cond}_{1:100}$ in legend)")
    ax.set_ylim(1e-13, 3.0)
    ax.set_xlim(1, 100)
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, framealpha=0.96, fontsize=8.0)

    # (b) Small-tau collapse with Exact Fourier overlay
    ax = fig.add_subplot(gs[1, 0])
    e1 = ph1["e1_small_tau_asymp"]
    zs_e1 = np.array(e1["zs"])
    f_lim = np.array(e1["f_asymp"])
    ax.plot(zs_e1, f_lim, color="black", lw=2.3, ls="-", label=r"Limit $-\frac{\rho\xi}{4}z\varphi(z)$", zorder=6)
    for tau_s, col, mk in [("0.08", C_TEAL, "o"), ("0.02", C_ORANGE, "s"), ("0.005", C_NAVY, "^")]:
        tinfo = e1["taus"][tau_s]
        dev_p = tinfo["max_abs_pinn_vs_asymp"]
        dev_e = tinfo["max_abs_exact_vs_asymp"]
        ax.plot(zs_e1, tinfo["u_exact_over_tau"], color=col, ls="-", lw=1.4, alpha=0.80,
                label=rf"Exact $\tau={tau_s}$ ($\Delta={_fmt_sci(dev_e)}$)")
        ax.plot(zs_e1, tinfo["u_pinn_over_tau"], color=col, ls="--", lw=2.0,
                label=rf"CV-Full $\tau={tau_s}$ ($\Delta={_fmt_sci(dev_p)}$)")
    ax.set_xlabel(r"Self-similar moneyness $z = x / \sqrt{w_{\mathrm{exp}}}$")
    ax.set_ylabel(r"Correction rate $u / \tau$")
    ax.set_title(r"(b) Fixed-$v$ Small-$\tau$ Collapse ($v=0.04$, Seed 0)")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-0.027, 0.050)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.5, handlelength=1.6, columnspacing=0.8, labelspacing=0.25)

    # (c) Residual-Greek coupling with explicit fitted line
    ax = fig.add_subplot(gs[1, 1])
    traj = ph2["probes"]["trajectory"]["trajectory"]
    t_pts = [pt for pt in traj if pt["tag"] != "init"]
    tx = np.array([pt["weighted_pde_res_l2"] for pt in t_pts])
    tg = np.array([pt["gam_rel"] * 100.0 for pt in t_pts])
    tv = np.array([pt["cxv_rel"] * 100.0 for pt in t_pts])
    slp_t, icp_t = np.polyfit(np.log10(tx), np.log10(tg), 1)
    r2_t = float(np.corrcoef(np.log10(tx), np.log10(tg))[0, 1] ** 2)
    x_fit = np.geomspace(tx.min() * 0.85, tx.max() * 1.15, 50)
    y_fit = 10.0 ** (slp_t * np.log10(x_fit) + icp_t)
    ax.loglog(x_fit, y_fit, color=C_NAVY, ls=":", lw=1.6, alpha=0.85, label=rf"$\Gamma$ fit: slope ${slp_t:.2f}$ ($R^2={r2_t:.2f}$)")
    ax.loglog(tx, tg, "-o", color=C_NAVY, lw=2.0, ms=5.4, label=r"CV-Base traj. ($\Gamma$, Seed 0)")
    ax.loglog(tx, tv, "--s", color=C_TEAL, lw=1.6, ms=4.8, alpha=0.88, label=r"CV-Base traj. ($c_{xv}$, Seed 0)")

    pts_cv = [pt for pt in s1["thm1_correlation"] if pt["arm"] not in ("A0_intr", "B0")]
    pts_a0 = [pt for pt in s1["thm1_correlation"] if pt["arm"] == "A0_intr"]
    ax.loglog([pt["weighted_pde_res_l2"] for pt in pts_cv], [pt["gam_rel"] * 100.0 for pt in pts_cv],
              "D", color=C_ORANGE, ms=5.6, alpha=0.85, label=r"Converged carrier arms ($\Gamma$)")
    if pts_a0:
        ax.loglog([pts_a0[0]["weighted_pde_res_l2"]], [pts_a0[0]["gam_rel"] * 100.0],
                  "X", color=C_RED, ms=8.5, label=r"A0-intr (10k+500; misses $\delta$)")
    ax.annotate("Adam 100", (tx[0], tg[0]), xytext=(-8, -28), textcoords="offset points",
                fontsize=8.0, color=C_NAVY, ha="center", arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax.annotate("L-BFGS end", (tx[-1], tg[-1]), xytext=(8, -6), textcoords="offset points", fontsize=8.0, color=C_NAVY)
    ax.set_xlabel(r"Weighted PDE residual $\|\mathcal{R}\|_{2,\tilde{w}}$")
    ax.set_ylabel(r"Relative $\ell_2$ Error (%)")
    ax.set_title("(c) Residual–Greek Coupling (P2)")
    ax.set_xlim(1.5e-5, 3.2e-2)
    ax.set_ylim(1.0, 260.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.5)

    fig.savefig(OUT_DIR / "fig_p1_1_conditioning_and_collapse.pdf", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # FIG 2: Matched 4x80 Benchmark (+ unconfounded & CV+Share), Progression (no A1 line), Sweep
    # ==========================================================================
    fig = plt.figure(figsize=(9.4, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0])

    # (a) Matched 4x80 comparison grouped by n
    ax = fig.add_subplot(gs[:, 0])
    sh = s2["matched_shootout"]
    n10 = ph2["n10_shootout"]
    abl = ph2["ablations"]
    na = comp["new_arms_summary"]

    def _row(lbl, gm, gs_, vm, vs_, seeds_g=None, seeds_v=None):
        return (lbl, gm, gs_, vm, vs_, seeds_g, seeds_v)

    grp_nonbs = [
        _row("A0-intr80 (n=3)", sh["A0_intr_rar80"]["overall_mean"]["gam"] * 100, sh["A0_intr_rar80"]["overall_sd"]["gam"] * 100,
             sh["A0_intr_rar80"]["overall_mean"]["cxv"] * 100, sh["A0_intr_rar80"]["overall_sd"]["cxv"] * 100),
        _row("B0-rar80 (n=3)", sh["B0_rar80"]["overall_mean"]["gam"] * 100, sh["B0_rar80"]["overall_sd"]["gam"] * 100,
             sh["B0_rar80"]["overall_mean"]["cxv"] * 100, sh["B0_rar80"]["overall_sd"]["cxv"] * 100),
        _row("A0-smooth-6in (n=3)", na["A0_smooth_6in_m"]["val"]["gam"]["mean"], na["A0_smooth_6in_m"]["val"]["gam"]["sd"],
             na["A0_smooth_6in_m"]["val"]["cxv"]["mean"], na["A0_smooth_6in_m"]["val"]["cxv"]["sd"]),
        _row("A0-smooth (3-in, n=3)", abl["A0_smooth_m"]["overall_mean"]["gam"] * 100, abl["A0_smooth_m"]["overall_sd"]["gam"] * 100,
             abl["A0_smooth_m"]["overall_mean"]["cxv"] * 100, abl["A0_smooth_m"]["overall_sd"]["cxv"] * 100),
        _row("B0-6in (n=3)", na["B0_6in_m"]["val"]["gam"]["mean"], na["B0_6in_m"]["val"]["gam"]["sd"],
             na["B0_6in_m"]["val"]["cxv"]["mean"], na["B0_6in_m"]["val"]["cxv"]["sd"]),
        _row(r"$u_\phi \equiv 0$ carrier", u0_all["P2"]["overall"]["gam"] * 100, 0.0, u0_all["P2"]["overall"]["cxv"] * 100, 0.0),
        _row("M1-noz-80 (n=3)", na["M1_noz_m"]["val"]["gam"]["mean"], na["M1_noz_m"]["val"]["gam"]["sd"],
             na["M1_noz_m"]["val"]["cxv"]["mean"], na["M1_noz_m"]["val"]["cxv"]["sd"]),
    ]
    grp_exp3 = [
        _row("CV+ArbPen (n=3)", abl["M3_arb_m"]["overall_mean"]["gam"] * 100, abl["M3_arb_m"]["overall_sd"]["gam"] * 100,
             abl["M3_arb_m"]["overall_mean"]["cxv"] * 100, abl["M3_arb_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+FF-Mod (4x60, n=3)", sh["M3_ff_mod_m"]["overall_mean"]["gam"] * 100, sh["M3_ff_mod_m"]["overall_sd"]["gam"] * 100,
             sh["M3_ff_mod_m"]["overall_mean"]["cxv"] * 100, sh["M3_ff_mod_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+gPINN (n=3)", sh["M3_gpinn_m"]["overall_mean"]["gam"] * 100, sh["M3_gpinn_m"]["overall_sd"]["gam"] * 100,
             sh["M3_gpinn_m"]["overall_mean"]["cxv"] * 100, sh["M3_gpinn_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+RAD (n=3)", sh["M3_rad_m"]["overall_mean"]["gam"] * 100, sh["M3_rad_m"]["overall_sd"]["gam"] * 100,
             sh["M3_rad_m"]["overall_mean"]["cxv"] * 100, sh["M3_rad_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+v/tau (n=3)", abl["M3_vtau_m"]["overall_mean"]["gam"] * 100, abl["M3_vtau_m"]["overall_sd"]["gam"] * 100,
             abl["M3_vtau_m"]["overall_mean"]["cxv"] * 100, abl["M3_vtau_m"]["overall_sd"]["cxv"] * 100),
        _row("CV-Base (ref. s0-2)", sh["M3_sech_m"]["overall_mean"]["gam"] * 100, sh["M3_sech_m"]["overall_sd"]["gam"] * 100,
             sh["M3_sech_m"]["overall_mean"]["cxv"] * 100, sh["M3_sech_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+Cor+RBA (n=3)", abl["M3_corner_rba_m"]["overall_mean"]["gam"] * 100, abl["M3_corner_rba_m"]["overall_sd"]["gam"] * 100,
             abl["M3_corner_rba_m"]["overall_mean"]["cxv"] * 100, abl["M3_corner_rba_m"]["overall_sd"]["cxv"] * 100),
        _row("CV+Corner (ref. s0-2)", sh["M3_corner_m"]["overall_mean"]["gam"] * 100, sh["M3_corner_m"]["overall_sd"]["gam"] * 100,
             sh["M3_corner_m"]["overall_mean"]["cxv"] * 100, sh["M3_corner_m"]["overall_sd"]["cxv"] * 100),
    ]
    mf = r3_sum["mechanism_factorial_s04"]["arms"]
    grp_mech5 = [
        _row("CV+Cor-Cent (n=5)", mf["CV+Cor-Cent"]["gam"]["mean"], mf["CV+Cor-Cent"]["gam"]["sd"],
             mf["CV+Cor-Cent"]["cxv"]["mean"], mf["CV+Cor-Cent"]["cxv"]["sd"],
             mf["CV+Cor-Cent"]["gam"]["vals"], mf["CV+Cor-Cent"]["cxv"]["vals"]),
        _row("CV+Cor-Half (n=5)", mf["CV+Corner-HalfDenom"]["gam"]["mean"], mf["CV+Corner-HalfDenom"]["gam"]["sd"],
             mf["CV+Corner-HalfDenom"]["cxv"]["mean"], mf["CV+Corner-HalfDenom"]["cxv"]["sd"],
             mf["CV+Corner-HalfDenom"]["gam"]["vals"], mf["CV+Corner-HalfDenom"]["cxv"]["vals"]),
        _row("CV+Cor-NoEps (n=5)", mf["CV+Corner-NoEps"]["gam"]["mean"], mf["CV+Corner-NoEps"]["gam"]["sd"],
             mf["CV+Corner-NoEps"]["cxv"]["mean"], mf["CV+Corner-NoEps"]["cxv"]["sd"],
             mf["CV+Corner-NoEps"]["gam"]["vals"], mf["CV+Corner-NoEps"]["cxv"]["vals"]),
        _row("CV+Sh-SmallT (n=5)", mf["CV+Share-SmallTau"]["gam"]["mean"], mf["CV+Share-SmallTau"]["gam"]["sd"],
             mf["CV+Share-SmallTau"]["cxv"]["mean"], mf["CV+Share-SmallTau"]["cxv"]["sd"],
             mf["CV+Share-SmallTau"]["gam"]["vals"], mf["CV+Share-SmallTau"]["cxv"]["vals"]),
        _row("CV+Sh-Uncent (n=5)", mf["CV+Share-Uncent"]["gam"]["mean"], mf["CV+Share-Uncent"]["gam"]["sd"],
             mf["CV+Share-Uncent"]["cxv"]["mean"], mf["CV+Share-Uncent"]["cxv"]["sd"],
             mf["CV+Share-Uncent"]["gam"]["vals"], mf["CV+Share-Uncent"]["cxv"]["vals"]),
    ]
    sh10 = r2_sum["cv_share_n10"]["val"]
    grp_core = [
        _row("CV-Base (n=10)", n10["M3_sech_m"]["overall_mean"]["gam"] * 100, n10["M3_sech_m"]["overall_sd"]["gam"] * 100,
             n10["M3_sech_m"]["overall_mean"]["cxv"] * 100, n10["M3_sech_m"]["overall_sd"]["cxv"] * 100,
             [r["val"]["gam"] for r in comp["n10_per_seed"]["M3_sech_m"]],
             [r["val"]["cxv"] for r in comp["n10_per_seed"]["M3_sech_m"]]),
        _row("CV+RBA (n=10)", n10["M3_rba_m"]["overall_mean"]["gam"] * 100, n10["M3_rba_m"]["overall_sd"]["gam"] * 100,
             n10["M3_rba_m"]["overall_mean"]["cxv"] * 100, n10["M3_rba_m"]["overall_sd"]["cxv"] * 100,
             [r["val"]["gam"] for r in comp["n10_per_seed"]["M3_rba_m"]],
             [r["val"]["cxv"] for r in comp["n10_per_seed"]["M3_rba_m"]]),
        _row("CV+Corner (n=10)", n10["M3_corner_m"]["overall_mean"]["gam"] * 100, n10["M3_corner_m"]["overall_sd"]["gam"] * 100,
             n10["M3_corner_m"]["overall_mean"]["cxv"] * 100, n10["M3_corner_m"]["overall_sd"]["cxv"] * 100,
             [r["val"]["gam"] for r in comp["n10_per_seed"]["M3_corner_m"]],
             [r["val"]["cxv"] for r in comp["n10_per_seed"]["M3_corner_m"]]),
        _row("CV+Share (n=10)", sh10["gam"]["mean"], sh10["gam"]["sd"], sh10["cxv"]["mean"], sh10["cxv"]["sd"],
             sh10["gam"]["vals"], sh10["cxv"]["vals"]),
    ]
    rows_sh = grp_nonbs + grp_exp3 + grp_mech5 + grp_core
    ys = np.arange(len(rows_sh))
    ax.axhline(len(grp_nonbs) - 0.5, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    ax.axhline(len(grp_nonbs) + len(grp_exp3) - 0.5, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    core_start = len(grp_nonbs) + len(grp_exp3) + len(grp_mech5)
    ax.axhline(core_start - 0.5, color=C_NAVY, ls="--", lw=1.2, alpha=0.85)
    ax.axhspan(core_start - 0.5, len(rows_sh) - 0.4, color=C_NAVY, alpha=0.06)

    for yi, r in enumerate(rows_sh):
        off = 0.24 if r[0].startswith("A0-intr80") else 0.16
        if r[5] is not None:
            ax.scatter(r[5], np.full(len(r[5]), yi - off), color=C_NAVY, s=14, alpha=0.35, zorder=2)
            ax.scatter(r[6], np.full(len(r[6]), yi + off), color=C_TEAL, s=14, marker="s", alpha=0.35, zorder=2)
        ax.errorbar([r[1]], [yi - off], xerr=[r[2]] if r[2] > 0 else None, fmt="o",
                    color=C_NAVY, ms=5.5, elinewidth=1.5, capsize=2.8, label="Gamma (%)" if yi == 0 else None, zorder=4)
        ax.errorbar([r[3]], [yi + off], xerr=[r[4]] if r[4] > 0 else None, fmt="s",
                    color=C_TEAL, ms=5.0, elinewidth=1.4, capsize=2.8, alpha=0.92, label="Vanna (%)" if yi == 0 else None, zorder=4)
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows_sh], fontsize=8.1)
    for idx_y in range(core_start, len(rows_sh)):
        ax.get_yticklabels()[idx_y].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel(r"Relative $\ell_2$ Error (%) [log]")
    ax.set_title(r"(a) Matched $4\times 80$ Comparison (grouped by $n$)")
    ax.set_xlim(1.5, 190.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    # (b) Development Progression on P2 (CV-Full & CV-Full+Share at n=6; A1 disconnected!)
    ax = fig.add_subplot(gs[0, 1])
    aud = s1["audited"]
    cf_full = fast["section3_v0_and_forensics"]["full_budget_sds"]["P2_CV_Full_Corner"]
    fb_n6 = r3_sum["full_budget_n6"]["n6_all"]
    prog_main = [
        ("B0\n(n=5)", {k: (aud["P2::B0"]["overall_mean"][k] * 100, aud["P2::B0"]["overall_sd"][k] * 100) for k in ("gam", "cxv", "cv", "cvv")}),
        ("u=0\n(car.)", {k: (u0_all["P2"]["overall"][k] * 100, 0.0) for k in ("gam", "cxv", "cv", "cvv")}),
        ("M1-noz\n(n=1)", {k: (aud["P2::M1_noz"]["overall_mean"][k] * 100, 0.0) for k in ("gam", "cxv", "cv", "cvv")}),
        ("M1\n(n=5)", {k: (aud["P2::M1"]["overall_mean"][k] * 100, aud["P2::M1"]["overall_sd"][k] * 100) for k in ("gam", "cxv", "cv", "cvv")}),
        ("M2\n(n=5)", {k: (aud["P2::M2_zv_lw"]["overall_mean"][k] * 100, aud["P2::M2_zv_lw"]["overall_sd"][k] * 100) for k in ("gam", "cxv", "cv", "cvv")}),
        ("RAR\n(n=3)", {k: (aud["P2::M3_rar_80"]["overall_mean"][k] * 100, aud["P2::M3_rar_80"]["overall_sd"][k] * 100) for k in ("gam", "cxv", "cv", "cvv")}),
        ("Full\n(n=6)", {k: (fb_n6["CV-Full"][k]["mean"], fb_n6["CV-Full"][k]["sd"]) for k in ("gam", "cxv", "cv", "cvv")}),
        ("Full+C\n(n=3)", {k: (cf_full[k]["mean"] * 100 if cf_full[k]["mean"] < 1.0 else cf_full[k]["mean"],
                                 cf_full[k]["sd"] * 100 if cf_full[k]["mean"] < 1.0 else cf_full[k]["sd"]) for k in ("gam", "cxv", "cv", "cvv")}),
        ("Full+S\n(n=6)", {k: (fb_n6["CV-Full+Share"][k]["mean"], fb_n6["CV-Full+Share"][k]["sd"]) for k in ("gam", "cxv", "cv", "cvv")}),
    ]
    xl = np.array([0.0, 0.96, 2.02, 3.00, 3.92, 4.88, 5.86, 6.96, 8.12])
    for metric, lbl, col, mk in [("gam", "Gamma", C_NAVY, "o"), ("cxv", "Vanna", C_TEAL, "s"),
                                 ("cv", "Vega", C_ORANGE, "^"), ("cvv", "Volga", C_PURPLE, "D")]:
        vals = [d[metric][0] for _, d in prog_main]
        sds = [d[metric][1] for _, d in prog_main]
        ax.errorbar(xl, vals, yerr=sds, marker=mk, color=col, lw=1.8, ms=4.8, capsize=2.0, label=lbl)
        # Disconnected A1 side-branch marker at x = 9.45
        a1_m = aud["P2::A1"]["overall_mean"][metric] * 100
        a1_s = aud["P2::A1"]["overall_sd"][metric] * 100
        ax.errorbar([9.45], [a1_m], yerr=[a1_s], marker=mk, color=col, mfc="white", mew=1.5, ms=5.3, capsize=2.0)
    ax.axvline(8.78, color=C_GRAY, ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_xticks(list(xl) + [9.45])
    ax.set_xticklabels([l for l, _ in prog_main] + ["A1*\n(spot)"], fontsize=6.5)
    ax.set_ylabel(r"Rel. $\ell_2$ Error (%)")
    ax.set_title("(b) Development Progression (P2; *A1 side branch)")
    ax.set_ylim(0.8, 1200.0)
    ax.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.8)

    # (c) Wing-envelope sweep marking omega_z = 0.35
    ax = fig.add_subplot(gs[1, 1])
    asw = s3["alpha_sweep_3seed"]
    a_vals = np.array([0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20])
    gm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["gam"] * 100.0 for a in a_vals])
    gs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["gam"] * 100.0 for a in a_vals])
    vm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["cxv"] * 100.0 for a in a_vals])
    vs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["cxv"] * 100.0 for a in a_vals])
    ax.axvspan(0.32, 1.23, color=C_GREEN, alpha=0.10, label="Flat band $[0.35, 1.20]$")
    ax.axvline(0.35, color=C_RED, ls="--", lw=1.3, label=r"Default $\omega_z=0.35$")
    ax.errorbar(a_vals, gm_a, yerr=gs_a, fmt="-o", color=C_NAVY, lw=1.9, ms=5.4, capsize=3.0, label="Gamma (%)")
    ax.errorbar(a_vals, vm_a, yerr=vs_a, fmt="--s", color=C_TEAL, lw=1.8, ms=5.0, capsize=3.0, label="Vanna (%)")
    ax.annotate("a priori\ndefault", (0.35, gm_a[3]), xytext=(14, -22), textcoords="offset points",
                fontsize=7.8, color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    ax.set_xlabel(r"Wing decay $\omega_z$ in $\mathrm{sech}(\omega_z z)$")
    ax.set_ylabel(r"3-Seed Rel. $\ell_2$ Error (%)")
    ax.set_title("(c) Wing-Envelope Sweep (P2, $n=3$)")
    ax.set_xlim(-0.06, 1.28)
    ax.set_ylim(2.0, 24.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.8)

    fig.savefig(OUT_DIR / "fig_p1_2_matched_shootout_and_ladder.pdf", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # FIG 3: Validation-Grid Heatmaps (tau=0.05, vmax=10^2, extend='max') + 1D Slices & Residual Subpanels
    # ==========================================================================
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    preds_p2 = {}
    for arm_k, kind_k in [("B0", "tier1"), ("M1", "tier1"), ("M3_sech_80", "m3")]:
        pfn, _, _ = p1s.load_existing_checkpoint_price_fn(kind_k, arm_k, "P2", 0)
        preds_p2[arm_k] = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)

    fig = plt.figure(figsize=(9.2, 6.1), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.15, 0.55])
    zs_arr = np.asarray(hgv.EVAL_ZS)
    vs_arr = np.asarray(hgv.EVAL_VS)
    it_s, iv_s = 1, 0  # tau = 0.05, v = 0.005 (aligned across top & bottom!)
    vmin_h, vmax_h = 1e-4, 1e2
    for col_i, (arm_k, title_k) in enumerate([
        ("B0", r"(a) B0 $|\hat{\Gamma}-\Gamma|$ ($\tau=0.05$)"),
        ("M1", r"(b) M1 $|\hat{\Gamma}-\Gamma|$ ($\tau=0.05$)"),
        ("M3_sech_80", r"(c) CV-Full $|\hat{\Gamma}-\Gamma|$ ($\tau=0.05$)"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        err = np.maximum(np.abs(preds_p2[arm_k]["gam"][it_s] - ref_p2["gam"][it_s]), vmin_h)
        im = ax.pcolormesh(zs_arr, np.arange(len(vs_arr)), err, shading="nearest",
                           norm=LogNorm(vmin=vmin_h, vmax=vmax_h), cmap="magma_r")
        ax.set_yticks(np.arange(len(vs_arr)))
        ax.set_yticklabels([f"{v:.3f}" for v in vs_arr], fontsize=8.5)
        ax.set_xlabel("Moneyness $z$")
        if col_i == 0:
            ax.set_ylabel("Val.-grid $v$")
        ax.set_title(title_k, fontsize=9.8)
        if col_i == 2:
            cb = fig.colorbar(im, ax=ax, pad=0.03, extend="max")
            cb.set_label(r"$|\hat{\Gamma}-\Gamma|$ (darker=larger)", fontsize=8.8)

    for col_i, (gkey, ylab, ttl) in enumerate([
        ("gam", r"Gamma $\Gamma_{\mathrm{norm}}$", r"(d) Gamma ($\tau=0.05, v=0.005$)"),
        ("cxv", r"Vanna $c_{xv}$", r"(e) Vanna ($\tau=0.05, v=0.005$)"),
        ("cvv", r"Volga $c_{vv}$", r"(f) Volga ($\tau=0.05, v=0.005$)"),
    ]):
        ax_top = fig.add_subplot(gs[1, col_i])
        ax_top.plot(zs_arr, ref_p2[gkey][it_s, iv_s], color="black", lw=2.2, label="Exact")
        ax_top.plot(zs_arr, preds_p2["B0"][gkey][it_s, iv_s], color=C_RED, ls=":", lw=1.8, label="B0")
        ax_top.plot(zs_arr, preds_p2["M1"][gkey][it_s, iv_s], color=C_ORANGE, ls="--", lw=1.8, label="M1")
        ax_top.plot(zs_arr, preds_p2["M3_sech_80"][gkey][it_s, iv_s], color=C_NAVY, ls="-.", lw=2.0, label="CV-Full")
        ax_top.set_ylabel(ylab)
        ax_top.set_title(ttl, fontsize=9.8)
        ax_top.tick_params(labelbottom=False)
        if col_i == 0:
            ax_top.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

        ax_res = fig.add_subplot(gs[2, col_i], sharex=ax_top)
        res_m1 = preds_p2["M1"][gkey][it_s, iv_s] - ref_p2[gkey][it_s, iv_s]
        res_cv = preds_p2["M3_sech_80"][gkey][it_s, iv_s] - ref_p2[gkey][it_s, iv_s]
        ax_res.axhline(0.0, color="black", lw=0.9, ls="-")
        ax_res.plot(zs_arr, res_m1, color=C_ORANGE, ls="--", lw=1.3, alpha=0.75, label="M1 err.")
        ax_res.plot(zs_arr, res_cv, color=C_NAVY, lw=1.7, label="CV-Full err.")
        ax_res.set_xlabel("Moneyness $z$")
        ax_res.set_ylabel(r"$\hat{g}-g$", fontsize=8.6)
        if col_i == 0:
            ax_res.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.savefig(OUT_DIR / "fig_p1_3_error_surfaces_and_slices.pdf", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # FIG 4 (2x2): Full log ticks, twin axis, raw 2-seed dots, RAR rounds, matched n=3 Feller
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), constrained_layout=True)

    # (a) Collocation Scaling (n=2, raw seeds + twin axis for l_inf)
    ax = axes[0, 0]
    ns = np.array([4096, 8192, 16384, 32768])
    c_sc = s4["collocation_scaling"]
    g_l2 = np.array([c_sc[str(n)]["overall_mean"]["gam"] * 100.0 for n in ns])
    v_l2 = np.array([c_sc[str(n)]["overall_mean"]["cxv"] * 100.0 for n in ns])
    g_li = np.array([c_sc[str(n)]["overall_max_abs_mean"]["gam"] for n in ns])
    l1, = ax.plot(ns, g_l2, "-o", color=C_NAVY, lw=2.0, ms=5.8, label=r"Gamma $\ell_2$ (%)")
    l2, = ax.plot(ns, v_l2, "--s", color=C_TEAL, lw=1.8, ms=5.2, label=r"Vanna $\ell_2$ (%)")
    for n_val in ns:
        s_g = [sd["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0 for sd in c_sc[str(n_val)]["seeds"]]
        s_v = [sd["buckets"]["overall"]["cxv"]["rel_rmse"] * 100.0 for sd in c_sc[str(n_val)]["seeds"]]
        ax.scatter([n_val, n_val], s_g, color=C_NAVY, s=18, alpha=0.45, zorder=3)
        ax.scatter([n_val, n_val], s_v, color=C_TEAL, s=16, marker="s", alpha=0.40, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20]))
    ax.yaxis.set_major_formatter(FixedFormatter(["2", "3", "5", "10", "20"]))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(2.2, 22.0)
    ax.set_xlabel(r"Base collocation count $N_{\mathrm{int}}$")
    ax.set_ylabel(r"Relative $\ell_2$ Error (%)")
    ax.set_title(r"(a) Exploratory $N_{\mathrm{int}}$ Sweep (P2, $n=2$ raw seeds)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_RED)
    l3, = ax2.plot(ns, g_li, ":^", color=C_RED, lw=1.8, ms=5.5, label=r"Gamma $\ell_\infty$ (abs.)")
    for n_val in ns:
        s_li = [sd["buckets"]["overall"]["gam"]["max_abs"] for sd in c_sc[str(n_val)]["seeds"]]
        ax2.scatter([n_val, n_val], s_li, color=C_RED, s=16, marker="^", alpha=0.40)
    ax2.set_ylabel(r"Max Abs. Gamma Error $\ell_\infty$", color=C_RED)
    ax2.tick_params(axis="y", colors=C_RED)
    ax2.set_ylim(1.0, 6.0)
    ax2.grid(False)
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              loc="lower left", frameon=True, framealpha=0.95, fontsize=7.6)

    # (b) Width Scaling (n=2, raw seeds + explicit y-ticks)
    ax = axes[0, 1]
    ws = np.array([32, 48, 64, 80, 112])
    w_sc = s4["width_scaling"]
    gw = np.array([w_sc[str(w)]["overall_mean"]["gam"] * 100.0 for w in ws])
    vw = np.array([w_sc[str(w)]["overall_mean"]["cxv"] * 100.0 for w in ws])
    vgw = np.array([w_sc[str(w)]["overall_mean"]["cv"] * 100.0 for w in ws])
    ax.plot(ws, gw, "-o", color=C_NAVY, lw=2.0, ms=5.8, label="Gamma (%)")
    ax.plot(ws, vw, "--s", color=C_TEAL, lw=1.8, ms=5.2, label="Vanna (%)")
    ax.plot(ws, vgw, "-.^", color=C_ORANGE, lw=1.8, ms=5.2, label="Vega (%)")
    for w_val in ws:
        s_g = [sd["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0 for sd in w_sc[str(w_val)]["seeds"]]
        s_v = [sd["buckets"]["overall"]["cxv"]["rel_rmse"] * 100.0 for sd in w_sc[str(w_val)]["seeds"]]
        ax.scatter([w_val, w_val], s_g, color=C_NAVY, s=18, alpha=0.45)
        ax.scatter([w_val, w_val], s_v, color=C_TEAL, s=16, marker="s", alpha=0.40)
    ax.set_yscale("log"); ax.set_xticks(ws)
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30]))
    ax.yaxis.set_major_formatter(FixedFormatter(["2", "3", "5", "10", "20", "30"]))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(2.2, 26.0)
    ax.set_xlabel(r"Hidden layer width $W$ (depth $= 4$)")
    ax.set_ylabel(r"Relative $\ell_2$ Error (%)")
    ax.set_title(r"(b) Exploratory Width Sweep (P2, $n=2$ raw seeds)")
    ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.95, fontsize=7.8)

    # (c) Stage-by-Stage Loss Descent (RAR boundaries marked + 10^-6 tick + CV-Full+Corner endpoint)
    ax = axes[1, 0]
    rar_bounds = None
    for arm_k, lbl_k, col_k, ls_k in [
        ("M3_rar_80", r"CV-RAR ($\omega_z=0$)", C_TEAL, "--"),
        ("M3_sech_80", r"CV-Full ($\omega_z=0.35$)", C_NAVY, "-"),
        ("M3_rar_112_arb", "CV-RAR-112-Arb (incl. pen.)", C_RED, ":"),
        ("M3_rar_112_silu", "CV-RAR-112-SiLU", C_ORANGE, "-."),
    ]:
        j = json.loads((ROOT / f"runs/m3/{arm_k}_P2_seed0.json").read_text())
        ti = j["train_info"]
        xs_t, ys_t = [], []
        for st, lv in ti["adam_trace"]:
            xs_t.append(st); ys_t.append(lv)
        cur_x = 4000
        bnds = [4000]
        for rd_i in ti["lbfgs_rounds"]:
            for ev, lv in rd_i["trace"]:
                if ev == 0:
                    continue
                xs_t.append(cur_x + ev); ys_t.append(lv)
            cur_x += rd_i["lbfgs_evals"]
            bnds.append(cur_x)
        if arm_k == "M3_sech_80":
            rar_bounds = bnds
        ax.semilogy(xs_t, ys_t, color=col_k, ls=ls_k, lw=1.9, label=lbl_k)
    # Mark CV-Full+Corner & CV-Full+Share Seed-0 final post-L-BFGS losses
    cf_s0 = json.loads((ROOT / "runs/paper1_corner_upgrades/M3_corner_full_80_P2_seed0.json").read_text())
    fs_s0_loss = r2_sum["cv_full_share_n3"]["lbfgs_best_loss"][0]
    fs_s0_x = 4000 + r2_sum["cv_full_share_n3"]["lbfgs_evals"]["vals"][0]
    ax.semilogy([rar_bounds[-1]], [cf_s0["lbfgs_post_loss"]], marker="D", color=C_GREEN, ms=6.8,
                linestyle="None", zorder=6, label=r"CV-Full+Corner end ($1.4\times 10^{-6}$)")
    ax.semilogy([fs_s0_x], [fs_s0_loss], marker="*", color=C_BLUE, ms=9.2,
                linestyle="None", zorder=7, label=r"CV-Full+Share end ($6.8\times 10^{-7}$)")
    for ri, bx in enumerate(rar_bounds[:3], start=1):
        ax.axvline(bx, color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
        ax.text(bx + 70, 4.6e-7, f"R{ri}", fontsize=7.8, color=C_GRAY, va="bottom")
    ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    ax.set_ylim(3.8e-7, 4e-2)
    ax.set_xlabel("Cumulative optimizer evaluations")
    ax.set_ylabel("Training Objective Loss")
    ax.set_title("(c) Stage-by-Stage Loss Descent (Seed 0, RAR R1–R3)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.96, fontsize=7.3)

    # (d) Controlled Feller-Ratio Sweep (matched n=3 curve + n=10 markers at 0.48)
    ax = axes[1, 1]
    fr_x = np.array([0.48, 1.00, 1.50])
    sech_m3 = np.array([
        sh["M3_sech_m"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F100_sech"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F150_sech"]["overall_mean"]["gam"] * 100.0,
    ])
    sech_s3 = np.array([
        sh["M3_sech_m"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F100_sech"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F150_sech"]["overall_sd"]["gam"] * 100.0,
    ])
    cor_m3 = np.array([
        sh["M3_corner_m"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F100_corner"]["overall_mean"]["gam"] * 100.0,
        abl["feller_F150_corner"]["overall_mean"]["gam"] * 100.0,
    ])
    cor_s3 = np.array([
        sh["M3_corner_m"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F100_corner"]["overall_sd"]["gam"] * 100.0,
        abl["feller_F150_corner"]["overall_sd"]["gam"] * 100.0,
    ])
    sh_s02_vals = r2_sum["cv_share_n10"]["val"]["gam"]["vals"][:3]
    sh_m3 = np.array([
        float(np.mean(sh_s02_vals)),
        r3_sum["share_outside_p2"]["F100"]["CV+Share"]["gam"]["mean"],
        r3_sum["share_outside_p2"]["F150"]["CV+Share"]["gam"]["mean"],
    ])
    sh_s3 = np.array([
        float(np.std(sh_s02_vals, ddof=1)),
        r3_sum["share_outside_p2"]["F100"]["CV+Share"]["gam"]["sd"],
        r3_sum["share_outside_p2"]["F150"]["CV+Share"]["gam"]["sd"],
    ])
    ax.axvline(1.0, color=C_GRAY, ls="--", lw=1.2, label="Feller $= 1$")
    ax.errorbar(fr_x - 0.04, sech_m3, yerr=sech_s3, fmt="-o", color=C_ORANGE, lw=1.8, ms=5.4, capsize=3.0, label=r"CV-Base ($n=3$)")
    ax.errorbar(fr_x, cor_m3, yerr=cor_s3, fmt="-D", color=C_NAVY, lw=1.9, ms=5.4, capsize=3.0, label=r"CV+Corner ($n=3$)")
    ax.errorbar(fr_x + 0.04, sh_m3, yerr=sh_s3, fmt="-^", color=C_TEAL, lw=1.9, ms=5.6, capsize=3.0, label=r"CV+Share ($n=3$)")
    # Also show n=10 at ratio 0.48 offset slightly
    ax.errorbar([0.48 - 0.11], [n10["M3_sech_m"]["overall_mean"]["gam"] * 100], yerr=[n10["M3_sech_m"]["overall_sd"]["gam"] * 100],
                fmt="o", color=C_ORANGE, mfc="white", mew=1.7, ms=5.8, capsize=2.8, label=r"Base ($n=10$)")
    ax.errorbar([0.48 + 0.11], [n10["M3_corner_m"]["overall_mean"]["gam"] * 100], yerr=[n10["M3_corner_m"]["overall_sd"]["gam"] * 100],
                fmt="D", color=C_NAVY, mfc="white", mew=1.7, ms=5.8, capsize=2.8, label=r"Corner ($n=10$)")
    ax.errorbar([0.48 + 0.17], [r2_sum["cv_share_n10"]["val"]["gam"]["mean"]], yerr=[r2_sum["cv_share_n10"]["val"]["gam"]["sd"]],
                fmt="^", color=C_TEAL, mfc="white", mew=1.7, ms=6.0, capsize=2.8, label=r"Share ($n=10$)")
    ax.set_xticks(fr_x)
    ax.set_xticklabels(["0.48\n(P2)", "1.00\n($\\theta=1/12$)", "1.50\n($\\theta=0.125$)"])
    ax.set_xlabel(r"Feller ratio $2\kappa\theta / \xi^2$")
    ax.set_ylabel(r"Gamma Rel. $\ell_2$ Error (%)")
    ax.set_title("(d) Controlled Feller-Ratio Sweep")
    ax.set_xlim(0.28, 1.72)
    ax.set_ylim(0.5, 10.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7, handletextpad=0.3, columnspacing=0.6)

    fig.savefig(OUT_DIR / "fig_p1_4_convergence_scaling.pdf", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # FIG 5: Non-Affine 2D SLV (+ L0(0)=1.25 + u=0 + B0_slv_gen) & Bates + Quadrature (0 Type 3!)
    # ==========================================================================
    fig = plt.figure(figsize=(9.4, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    gkeys = ("c", "cx", "gam", "cv", "cxv", "cvv")
    glbls = ["Price", "Delta", "Gamma", "Vega", "Vanna", "Volga"]
    x6 = np.arange(6)
    slv_c = comp["slv_bates_compiled"]

    ax = fig.add_subplot(gs[0, 0])
    b0_s = s1["audited"]["SLV::B0_slv"]
    m3_s = slv_c["cv_slv_full"]
    m3_sc = slv_c["cv_slv_cor_full"]
    m3_ss = r3_sum["slv_share"]["CV-SLV+Share"]
    m3_g = slv_c["cv_slv_gen_full"]
    b0_g = slv_c["b0_slv_gen_n3"]
    l125_m = na["CV_SLV_L0125_matched"]["val"]
    l125_u = na["CV_SLV_L0125_unmatched"]["val"]
    ax.plot(x6, [u0_all["SLV"][k] * 100 for k in gkeys],
            "x--", color=C_GRAY, ms=6.0, lw=1.2, label=r"$u_\phi\equiv 0$ ($L_0=1$)")
    ax.errorbar(x6 - 0.28, [b0_s["overall_mean"][k] * 100 for k in gkeys], yerr=[b0_s["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=4.5, elinewidth=1.1, capsize=2.0, label=r"B0-slv ($L_0=1$)")
    ax.errorbar(x6 - 0.19, [b0_g[k]["mean"] for k in gkeys], yerr=[b0_g[k]["sd"] for k in gkeys],
                fmt="s", color="#e67e22", mfc="white", mew=1.2, ms=4.5, elinewidth=1.1, capsize=2.0, label=r"B0-slv-gen ($n=3$)")
    ax.errorbar(x6 - 0.10, [m3_s[k]["mean"] for k in gkeys], yerr=[m3_s[k]["sd"] for k in gkeys],
                fmt="o", color=C_NAVY, ms=4.8, elinewidth=1.2, capsize=2.0, label=r"CV-SLV ($L_0=1$)")
    ax.errorbar(x6 - 0.02, [m3_sc[k]["mean"] for k in gkeys], yerr=[m3_sc[k]["sd"] for k in gkeys],
                fmt="D", color=C_GREEN, ms=4.5, elinewidth=1.2, capsize=2.0, label=r"CV-SLV+Cor ($+\eta$)")
    ax.errorbar(x6 + 0.07, [m3_ss[k]["mean"] for k in gkeys], yerr=[m3_ss[k]["sd"] for k in gkeys],
                fmt="*", color="#117864", ms=7.2, elinewidth=1.3, capsize=2.2, label=r"CV-SLV+Sh ($+2s{-}1$)")
    ax.errorbar(x6 + 0.16, [m3_g[k]["mean"] for k in gkeys], yerr=[m3_g[k]["sd"] for k in gkeys],
                fmt="^", color=C_TEAL, ms=4.8, elinewidth=1.1, capsize=2.0, label=r"CV-SLV-Gen")
    ax.errorbar(x6 + 0.25, [l125_m[k]["mean"] for k in gkeys], yerr=[l125_m[k]["sd"] for k in gkeys],
                fmt="P", color=C_BLUE, ms=4.8, elinewidth=1.1, capsize=2.0, label=r"$L_0(0)=1.25$ ODE")
    ax.errorbar(x6 + 0.33, [l125_u[k]["mean"] for k in gkeys], yerr=[l125_u[k]["sd"] for k in gkeys],
                fmt="v", color=C_PURPLE, mfc="white", mew=1.2, ms=4.6, elinewidth=1.1, capsize=2.0, label=r"$L_0(0)=1.25$ unm.")
    ax.set_yscale("log"); ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=8.8)
    ax.set_ylabel(r"Rel. $\ell_2$ Error (%)")
    ax.set_title("(a) Non-Affine 2D Heston-SLV ($n=3$ each)")
    ax.set_ylim(0.012, 250.0)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.4, handletextpad=0.25, columnspacing=0.5)

    ax = fig.add_subplot(gs[0, 1])
    b0_b = s3["B0_bates_3seed"]
    m3_b = slv_c["cv_bates_full"]
    ax.plot(x6, [u0_all["Bates_2D"]["overall"][k] * 100 for k in gkeys], "x--", color=C_GRAY, ms=6.5, lw=1.4, label=r"$u_\phi\equiv 0$ (Merton carrier)")
    ax.errorbar(x6 - 0.14, [b0_b["overall_mean"][k] * 100 for k in gkeys], yerr=[b0_b["overall_sd"][k] * 100 for k in gkeys],
                fmt="s", color=C_RED, ms=5.6, elinewidth=1.5, capsize=2.8, label="B0-bates (16-GH)")
    ax.errorbar(x6 + 0.14, [m3_b[k]["mean"] for k in gkeys], yerr=[m3_b[k]["sd"] for k in gkeys],
                fmt="o", color=C_NAVY, ms=5.8, elinewidth=1.6, capsize=2.8, label="CV-Bates (Merton CV)")
    ax.set_yscale("log"); ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=8.8)
    ax.set_ylabel(r"Rel. $\ell_2$ Error (%)")
    ax.set_title("(b) Nonlocal 2D Bates SVJ PIDE ($n=3$ each)")
    ax.set_ylim(0.025, 250.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    ax = fig.add_subplot(gs[1, :])
    qg = s4["bates_quad_gate"]
    taus_q = np.array([0.005, 0.02, 0.05, 0.10])
    for qk, lbl, col, mk in [
        ("gh16", r"16-GH raw-carrier gate (CV-Bates $\Gamma$: 7.06%)", C_RED, "o"),
        ("gh32", r"32-GH raw-carrier gate (CV-Bates $\Gamma$: 6.81%)", C_ORANGE, "s"),
        ("gh64", "64-GH raw-carrier gate (gate check only)", C_PURPLE, "^"),
        ("split_gl32", r"Split-GL-32 raw-carrier gate (CV-Bates $\Gamma$: 6.45%)", C_NAVY, "D"),
    ]:
        vals = [max(qg[qk][str(t)], 1e-16) for t in taus_q]
        ax.loglog(taus_q, vals, marker=mk, color=col, lw=2.0, ms=5.8, label=lbl)
    ax.set_xlabel(r"Maturity $\tau$")
    ax.set_ylabel(r"Raw-Carrier Gate G2 Error ($\ell_\infty$)")
    ax.set_title(r"(c) Raw-Carrier Bates Quadrature Aliasing over $[-2.5, 2.5]\times[0, 0.5]$ vs. Maturity")
    ax.set_ylim(1.2e-6, 4.5e-3)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.22), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    fig.savefig(OUT_DIR / "fig_p1_5_slv_and_bates_pide.pdf", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # FIG 6: CPU Cost-Accuracy Comparison (PDE shapes, 6w ADI projections, separated 7D dots)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), constrained_layout=True)

    # (a) Single fixed surface (d_param = 0) — distinct marker shapes per PDE family!
    # Filled = isolated 6-thread build times; open = concurrent 2-thread worker means.
    ax = axes[0]
    adi_sec = s5["cached_adi_spline"]["build_sec"]
    iso6 = r2_sum["isolated_6thread_timings"]
    t_cf_cor = float(np.mean([json.loads((ROOT / f"runs/paper1_corner_upgrades/M3_corner_full_80_P2_seed{s}.json").read_text())["train_sec"] for s in (0, 1, 2)]))
    t_slv_cor = float(np.mean([json.loads((ROOT / f"runs/paper1_corner_upgrades/M3_slv_corner_SLV_seed{s}.json").read_text())["train_sec"] for s in (0, 1, 2)]))
    t_cf_sh = r3_sum["full_budget_n6"]["iso6_full_share_s5"]["train_sec"]
    t_slv_sh = r3_sum["slv_share"]["CV-SLV+Share"]["train_sec"]["mean"]
    # (x, y, label, color, marker, ms, offset, arrow, filled)
    pts_a = [
        (adi_sec, 0.127, "Cached 2D ADI\n(0.13%, 36 s, 6t)", C_GREEN, "*", 13, (10, -4), False, True),
        (658.0, 9.90, "M1 (P2, 2t)", C_GRAY, "o", 6.8, (8, -2), False, False),
        (907.0, 7.13, "M2 (P2, 2t)", C_ORANGE, "o", 7.0, (-62, -4), False, False),
        (iso6["r2_iso6_cv_full_s0"]["train_sec"], 1.84, "CV-Full (1.84%, 6t)", C_NAVY, "o", 8.0, (-128, -34), True, True),
        (t_cf_cor, 1.91, "CV-Full+Cor\n(1.91%, 2t)", C_BLUE, "o", 7.2, (-88, 38), True, False),
        (t_cf_sh, 1.70, "CV-Full+Share\n(1.70%, 6t iso.)", C_BLUE, "o", 8.0, (-56, -42), True, True),
        (iso6["r2_iso6_cv_slv_s0"]["train_sec"], 2.01, "CV-SLV (2.01%, 6t)", C_TEAL, "s", 7.5, (-128, 12), True, True),
        (t_slv_cor, 1.91, "CV-SLV+Cor (1.91%, 2t)", C_GREEN, "s", 7.0, (-132, -10), True, False),
        (t_slv_sh, 1.60, "CV-SLV+Share\n(1.60%, 2w-2t)", "#117864", "s", 7.6, (-26, 26), True, False),
        (iso6["r2_iso6_cv_bates_s0"]["train_sec"], 5.19, "CV-Bates\n(5.19%, 6t)", C_PURPLE, "^", 8.2, (10, 4), False, True),
    ]
    for bx, gy, lbl, col, mk, ms, ofs, use_arr, is_filled in pts_a:
        mfc = col if is_filled else "white"
        ax.loglog([bx], [gy], marker=mk, color=col, mfc=mfc, mew=1.6, ms=ms, linestyle="None")
        arr_kw = dict(arrowprops=dict(arrowstyle="->", color=col, lw=0.75)) if use_arr else {}
        ax.annotate(lbl, (bx, gy), xytext=ofs, textcoords="offset points", fontsize=7.4, color=col,
                    fontweight="bold" if lbl.startswith(("Cached", "CV-Full+Share", "CV-Full (")) else "normal", **arr_kw)
    # Legend for PDE shapes & thread mode
    ax.plot([], [], "o", color="black", ms=6, label="Heston P2 (filled: 6t iso.)")
    ax.plot([], [], "s", color="black", ms=6, label="2D SLV (open: conc. 2t)")
    ax.plot([], [], "^", color="black", ms=6, label="2D Bates")
    ax.plot([], [], "*", color=C_GREEN, ms=9, label="Classical ADI (6t)")
    ax.set_xlabel("Offline build / training time (s)")
    ax.set_ylabel(r"Gamma Rel. $\ell_2$ Error (%)")
    ax.set_title(r"(a) Fixed Surface ($d_{\mathrm{param}}=0$; COS-256: $0$ s, $0.002\%$)")
    ax.set_xlim(22.0, 13500.0)
    ax.set_ylim(0.08, 22.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.3)

    # (b) Parametric Manifolds (4D Cheb raw & +CV vs 7D Heston & 10D Bates + 6w Parallel ADI)
    ax = axes[1]
    cb_r3 = rev3["u4_chebyshev_controls"]
    h7 = s5["parametric_7d_heston"]
    b10 = s5["parametric_10d_bates"]
    p100 = fast["section5_param_100tuple"]
    cheb_x = [cb_r3[f"M{m}_raw"]["build_wall_6workers_sec"] for m in (3, 4, 5)]
    cheb_raw_y = [cb_r3[f"M{m}_raw"]["errors"]["gam"]["median"] * 100.0 for m in (3, 4, 5)]
    cheb_cv_y = [cb_r3[f"M{m}_cv_carrier"]["errors"]["gam"]["median"] * 100.0 for m in (3, 4, 5)]

    ax.loglog(cheb_x, cheb_raw_y, ":s", color=C_GREEN, lw=1.6, ms=6.8, mfc="white", mew=1.6, label=r"4D Cheb raw ($d=4$ Heston)")
    ax.loglog(cheb_x, cheb_cv_y, "-D", color=C_GREEN, lw=2.0, ms=6.8, label=r"4D Cheb + BS CV ($d=4$)")
    ax.annotate("$m=3$", (cheb_x[0], cheb_raw_y[0]), xytext=(6, 4), textcoords="offset points", fontsize=8.0, color=C_GREEN)
    ax.annotate("$m=4$", (cheb_x[1], cheb_cv_y[1]), xytext=(6, 2), textcoords="offset points", fontsize=8.0, color=C_GREEN)
    ax.annotate("$m=5$\n(0.44%)", (cheb_x[2], cheb_cv_y[2]), xytext=(7, -8), textcoords="offset points", fontsize=8.0, color=C_GREEN, fontweight="bold")

    # Separate 7D Heston points cleanly (20t grid 2.98%, 20t off-grid 2.75%, 100t int 3.77%, 100t full 3.95%)
    t7 = h7["train_sec"]
    ax.loglog([t7], [2.98], "o", color=C_NAVY, ms=7.8, label=r"CV-Param-7D ($d=4$ Heston)")
    ax.loglog([t7], [3.77], "o", color=C_BLUE, mfc="white", mew=1.6, ms=7.4)
    ax.annotate("7D 20t grid (2.98%)\n& off-grid (2.75%)", (t7, 2.98), xytext=(-108, -28), textcoords="offset points",
                fontsize=7.6, color=C_NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax.annotate("7D 100t int (3.77%)\n/ full (3.95%)", (t7, 3.77), xytext=(-108, 12), textcoords="offset points",
                fontsize=7.5, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))

    # Diagnostic 10D Bates (50t interior 16.44%)
    t10 = b10["train_sec"]
    g10_med = p100["param10d_oos_interior_50"]["pinn"]["gam"]["median"] * 100.0
    ax.loglog([t10], [g10_med], "^", color=C_PURPLE, ms=8.0,
              label=r"CV-Param-10D ($d=7$ Bates, diag.)")
    ax.annotate(f"10D Bates diag.\n({g10_med:.1f}%, $N_J=14$)", (t10, g10_med), xytext=(-106, -4), textcoords="offset points",
                fontsize=7.6, color=C_PURPLE)

    # Measured 6-worker parallel 2D SLV ADI build projections (1,100 s and 3,477 s!)
    adi81 = 1100.0
    adi256 = 3477.0
    ax.axvline(adi81, color=C_RED, ls="--", lw=1.3, alpha=0.85)
    ax.axvline(adi256, color=C_RED, ls=":", lw=1.4, alpha=0.85)
    ax.text(adi81 * 0.92, 34.0, "81$\\times$ SLV ADI\n(1.1k s, 6w)", fontsize=7.5, color=C_RED, ha="right", va="top")
    ax.text(adi256 * 1.07, 34.0, "256$\\times$ SLV ADI\n(3.5k s, 6w)", fontsize=7.5, color=C_RED, ha="left", va="top")
    ax.set_xlabel("Offline build / training time (s, 6 workers)")
    ax.set_ylabel(r"Held-Out Median Gamma Error (%)")
    ax.set_title("(b) Parametric Manifolds (Equal Wide Box)")
    ax.set_xlim(18.0, 14000.0)
    ax.set_ylim(0.30, 52.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=7.1)

    fig.savefig(OUT_DIR / "fig_p1_6_pareto_and_highdim.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"[PASS] Generated all 6 TrueType vector PDF figures in {OUT_DIR}/", flush=True)


if __name__ == "__main__":
    generate_all()
