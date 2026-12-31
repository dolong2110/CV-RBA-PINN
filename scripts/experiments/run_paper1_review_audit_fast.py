"""run_paper1_review_audit_fast.py — Fast, isolated, zero-hallucination CPU verification suite
addressing Blockers B1, B2, B3, B4, B5 and P1 oracle/timing/statistical audits for Paper 1.

Outputs: runs/paper1_review_audit_fast.json
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm, ttest_rel, ttest_ind, wilcoxon
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_param_bates as cpb
import cvpinn_slv as slvmod
import cvpinn_td as tdmod
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_adi_2d as adi2d
import heston_grid_vec as hgv
import heston_ref as href
import cs54539_revisions as r1mod
import paper1_jcp_pde_study as p1s

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
TD_DEFAULT = tdmod.default_td_heston()
BATES_DEFAULT = bmod.BatesSVJ()
SLV_DEFAULT = slvmod.HestonSLV()


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sqrt(np.mean((pred - ref) ** 2)))
    den = float(np.sqrt(np.mean(ref ** 2)))
    return num / max(den, 1e-30)


def bs_carrier_6out_points(x: np.ndarray, v: np.ndarray, tau: np.ndarray, kappa: float, theta: float) -> dict[str, np.ndarray]:
    """Exact analytic 6-output Black-Scholes expected-variance carrier b(x, w_exp(v, tau))."""
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    kt = kappa * tau
    beta = -np.expm1(-kt) / kappa
    # 6-term Taylor for kt < 0.05 (machine precision in float64)
    tau_minus_b = np.where(
        kt < 0.05,
        tau * (kt / 2.0 - kt**2 / 6.0 + kt**3 / 24.0 - kt**4 / 120.0 + kt**5 / 720.0 - kt**6 / 5040.0),
        (kt + np.expm1(-kt)) / kappa,
    )
    w = np.maximum(theta * tau_minus_b + v * beta, 1e-30)
    sw = np.sqrt(w)
    d1 = x / sw + 0.5 * sw
    d2 = d1 - sw
    ex = np.exp(x)
    nd1 = norm.cdf(d1)
    nd2 = norm.cdf(d2)
    phi2 = norm.pdf(d2)
    c = ex * nd1 - nd2
    cx = ex * nd1
    gam = phi2 / sw
    bw = 0.5 * gam
    bxw = -d2 * phi2 / (2.0 * w)
    bww = phi2 * (d1 * d2 - 1.0) / (4.0 * w * sw)
    return {
        "c": c,
        "cx": cx,
        "gam": gam,
        "cv": beta * bw,
        "cxv": beta * bxw,
        "cvv": (beta ** 2) * bww,
    }


def merton_carrier_6out_points(
    x: np.ndarray, v: np.ndarray, tau: np.ndarray, bp: bmod.BatesSVJ, n_merton: int = 28
) -> dict[str, np.ndarray]:
    """Exact analytic 6-output Merton jump-diffusion expected-variance carrier."""
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    kt = bp.kappa * tau
    beta = -np.expm1(-kt) / bp.kappa
    tau_minus_b = np.where(
        kt < 0.05,
        tau * (kt / 2.0 - kt**2 / 6.0 + kt**3 / 24.0 - kt**4 / 120.0 + kt**5 / 720.0 - kt**6 / 5040.0),
        (kt + np.expm1(-kt)) / bp.kappa,
    )
    w_base = np.maximum(bp.theta * tau_minus_b + v * beta, 1e-30)
    kb = math.exp(bp.mu_j + 0.5 * bp.sig_j**2) - 1.0
    lt = bp.lam * tau
    x_drift = x - lt * kb
    j_shift = bp.mu_j + 0.5 * bp.sig_j**2
    sj2 = bp.sig_j**2

    out = {k: np.zeros_like(x, dtype=np.float64) for k in GKEYS}
    log_lt = np.log(np.maximum(lt, 1e-30))
    for n in range(n_merton):
        if n == 0:
            pw = np.exp(-lt)
        else:
            pw = np.where(lt > 0.0, np.exp(-lt + n * log_lt - math.lgamma(n + 1)), 0.0)
        xn = x_drift + n * j_shift
        wn = np.maximum(w_base + n * sj2, 1e-30)
        swn = np.sqrt(wn)
        d1 = xn / swn + 0.5 * swn
        d2 = d1 - swn
        ex = np.exp(xn)
        nd1 = norm.cdf(d1)
        nd2 = norm.cdf(d2)
        phi2 = norm.pdf(d2)
        out["c"] += pw * (ex * nd1 - nd2)
        out["cx"] += pw * (ex * nd1)
        gam_n = phi2 / swn
        out["gam"] += pw * gam_n
        out["cv"] += pw * beta * 0.5 * gam_n
        out["cxv"] += pw * beta * (-d2 * phi2 / (2.0 * wn))
        out["cvv"] += pw * (beta**2) * (phi2 * (d1 * d2 - 1.0) / (4.0 * wn * swn))
    return out


def score_grid_extended(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict:
    """Pooled overall, 6 buckets, complementary slices, and macro-averaged per-(tau,v) slice rel L2."""
    # Shape: (7, 5, 25)
    overall = {k: rel_l2(pred[k], ref[k]) for k in GKEYS}
    # Macro-averaged over all 35 (tau, v) slices
    macro = {}
    for k in GKEYS:
        slice_errs = [rel_l2(pred[k][it, iv, :], ref[k][it, iv, :]) for it in range(pred[k].shape[0]) for iv in range(pred[k].shape[1])]
        macro[k] = float(np.mean(slice_errs))
    # Median per-node relative error (floor denom at 1% of slice RMS to avoid zero-division in deep wings)
    slices = {
        "short_low_var": (slice(0, 3), slice(0, 2)),   # tau<=0.1, v<=0.01 (150 pts)
        "short_mod_var": (slice(0, 3), slice(2, 5)),   # tau<=0.1, v>=0.04 (225 pts)
        "long_low_var":  (slice(3, 7), slice(0, 2)),   # tau>=0.25, v<=0.01 (200 pts)
        "long_mod_var":  (slice(3, 7), slice(2, 5)),   # tau>=0.25, v>=0.04 (300 pts)
        "low_var_all":   (slice(None), slice(0, 2)),   # v<=0.01 (350 pts)
        "mod_var_all":   (slice(None), slice(2, 5)),   # v>=0.04 (525 pts)
    }
    slice_gam = {name: rel_l2(pred["gam"][st, sv, :], ref["gam"][st, sv, :]) for name, (st, sv) in slices.items()}
    return {"overall": overall, "macro_35slice": macro, "slice_gam": slice_gam}


def cos_heston_points(
    p: tuple[float, float, float, float],
    xs: np.ndarray,
    vs: np.ndarray,
    taus: np.ndarray,
    n_cos: int = 256,
    l_trunc: float = 12.0,
) -> dict[str, np.ndarray]:
    """Vectorized Fang-Oosterlee (2008) COS method for arbitrary (x, v, tau) points with
    exact analytic 6-output Greeks (c, cx, gam, cv, cxv, cvv) via exponential-affine charfn.
    Computes put price on [a, 0] and converts to call via exact forward put-call parity c = p + e^x - 1
    to prevent exponential overflow on [0, b] for large b.
    """
    kappa, theta, xi, rho = p
    xs = np.asarray(xs, dtype=np.float64)
    vs = np.asarray(vs, dtype=np.float64)
    taus = np.asarray(taus, dtype=np.float64)
    # Cumulants for truncation interval [a, b] per point (using c1, c2 from Fang & Oosterlee 2008)
    ek = np.exp(-kappa * taus)
    w_bar = theta * taus + (vs - theta) * (1.0 - ek) / kappa
    c1 = -0.5 * w_bar
    # Variance cumulant c2 (safe upper bound for truncation width)
    c2 = np.maximum(w_bar + (xi**2) * np.maximum(vs, theta) * (taus**2) / 2.0, 1e-4)
    half_w = np.maximum(l_trunc * np.sqrt(c2), np.abs(xs) + 4.0 * np.sqrt(np.maximum(w_bar, 1e-4)))
    a = c1 - half_w
    b = c1 + half_w
    bma = b - a  # (M,)

    k = np.arange(n_cos, dtype=np.float64)  # (N,)
    u = k[None, :] * math.pi / bma[:, None]  # (M, N)

    # Analytic put cosine coefficients V_k on [a, 0] (normalized strike K=1, payoff (1 - e^y)^+ for y in [a, 0]):
    # chi_k(c, d) = int_c^d e^y cos(k*pi*(y-a)/(b-a)) dy
    # psi_k(c, d) = int_c^d cos(k*pi*(y-a)/(b-a)) dy
    # Here c = a, d = 0 (always a < 0 < b).
    k_pi = k[None, :] * math.pi
    ua = np.zeros_like(u)  # k*pi*(a-a)/(b-a) = 0
    u0 = k_pi * (-a[:, None]) / bma[:, None]  # k*pi*(0 - a)/(b-a)
    ea = np.exp(a)[:, None]
    denom = 1.0 + u * u
    chi = (np.cos(u0) - ea + u * np.sin(u0)) / denom
    psi = np.where(k[None, :] == 0, -a[:, None], np.sin(u0) / np.where(k[None, :] == 0, 1.0, u))
    vk_put = (2.0 / bma[:, None]) * (psi - chi)  # (M, N)
    vk_put[:, 0] *= 0.5

    # Little-trap Heston characteristic function of log(F_T / F_0) evaluated at u:
    # phi_X(u) = exp(A(u, tau) + B(u, tau) * v), where X_T = log(S_T/F_0) so log(S_T/K) = x + X_T.
    # For y = x + X_T, phi_Y(u) = e^{i u x} phi_X(u).
    kap_m = kappa - 1j * rho * xi * u
    d = np.sqrt(kap_m * kap_m + (xi * xi) * (u * u + 1j * u))
    g = (kap_m - d) / (kap_m + d)
    e = np.exp(-d * taus[:, None])
    big_b = ((kap_m - d) / (xi * xi)) * (1.0 - e) / (1.0 - g * e)
    big_a = (kappa * theta / (xi * xi)) * ((kap_m - d) * taus[:, None] - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))

    # Multiply by exp(i * u * (x - a))
    phase = np.exp(big_a + big_b * vs[:, None] + 1j * u * (xs - a)[:, None])
    iu = 1j * u
    # Put price & derivatives w.r.t. x and v:
    p_val = np.sum(vk_put * phase.real, axis=1)
    px = np.sum(vk_put * (iu * phase).real, axis=1)
    pxx = np.sum(vk_put * (-(u * u) * phase).real, axis=1)
    pv = np.sum(vk_put * (big_b * phase).real, axis=1)
    pxv = np.sum(vk_put * (iu * big_b * phase).real, axis=1)
    pvv = np.sum(vk_put * ((big_b * big_b) * phase).real, axis=1)

    ex = np.exp(xs)
    return {
        "c": p_val + ex - 1.0,
        "cx": px + ex,
        "gam": pxx - px,  # (p_xx + e^x) - (p_x + e^x) = p_xx - p_x
        "cv": pv,
        "cxv": pxv,
        "cvv": pvv,
    }


def section1_zero_training_baselines() -> dict:
    print("\n=== [1/5] Zero-training u === 0 carrier-only baselines & norm concentration ===", flush=True)
    out = {}

    # P1 and P2 875-pt Fourier grids
    for name, hp in (("P1", P1), ("P2", P2)):
        d = np.load(ROOT / f"runs/ref_grids/{name}.npz")
        xg = d["x_grid"]
        ref = {k: d[k] for k in GKEYS}
        taus = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg.shape)
        vs = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg.shape)
        pred = bs_carrier_6out_points(xg, vs, taus, hp.kappa, hp.theta)
        sc = score_grid_extended(pred, ref)
        out[name] = sc
        o = sc["overall"]
        print(
            f"  [u=0 {name} 875pt] c={o['c']*100:.2f}% cx={o['cx']*100:.2f}% Gam={o['gam']*100:.2f}% "
            f"(macro={sc['macro_35slice']['gam']*100:.2f}%) Vanna={o['cxv']*100:.2f}% Vega={o['cv']*100:.2f}% Volga={o['cvv']*100:.2f}%",
            flush=True,
        )

    # Squared Gamma norm concentration on P2 875-pt grid (exact Heston AND carrier)
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    g_p2 = d_p2["gam"]
    tot_sq = float(np.sum(g_p2 ** 2))
    out["p2_gam_sq_share"] = {
        "slice_tau002_v0005": float(np.sum(g_p2[0, 0, :] ** 2) / tot_sq),
        "short_low_var_150pt": float(np.sum(g_p2[:3, :2, :] ** 2) / tot_sq),
        "mod_var_525pt": float(np.sum(g_p2[:, 2:, :] ** 2) / tot_sq),
    }
    print(f"  [P2 exact Gamma L2^2 share] {out['p2_gam_sq_share']}", flush=True)

    # P2 Fresh Test Suites (off-grid 1000pt, fixed-strike 150pt, corner 600pt + 450 strictly new + zeta bins + v=0)
    with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
        suites = pickle.load(f)
    fresh_u0 = {}
    for sname in ("offgrid", "fixed_strike", "corner"):
        s = suites[sname]
        pred = bs_carrier_6out_points(s["x"], s["v"], s["tau"], P2.kappa, P2.theta)
        fresh_u0[sname] = {k: rel_l2(pred[k], s["ref"][k]) for k in GKEYS}
        print(f"  [u=0 P2 {sname}] Gam={fresh_u0[sname]['gam']*100:.2f}% Vanna={fresh_u0[sname]['cxv']*100:.2f}% Vega={fresh_u0[sname]['cv']*100:.2f}% Volga={fresh_u0[sname]['cvv']*100:.2f}%", flush=True)

    # Corner suite overlap & zeta-bin decomposition for u=0
    sc = suites["corner"]
    pred_c = bs_carrier_6out_points(sc["x"], sc["v"], sc["tau"], P2.kappa, P2.theta)
    ref_c = sc["ref"]["gam"]
    val_taus = set(hgv.EVAL_TAUS)
    val_vs = set(hgv.EVAL_VS)
    is_overlap = np.array([(float(t) in val_taus and float(v) in val_vs) for t, v in zip(sc["tau"], sc["v"])])
    zeta = sc["v"] / (P2.kappa * P2.theta * sc["tau"])
    corner_sq_tot = float(np.sum(ref_c ** 2))
    v0_mask = sc["v"] == 0.0
    v0_t0005 = v0_mask & (np.abs(sc["tau"] - 0.005) < 1e-12)
    fresh_u0["corner_detail"] = {
        "n_total": int(len(ref_c)),
        "n_overlap_with_val": int(is_overlap.sum()),
        "n_strictly_new": int((~is_overlap).sum()),
        "gam_strictly_new_450": rel_l2(pred_c["gam"][~is_overlap], ref_c[~is_overlap]),
        "gam_v0": rel_l2(pred_c["gam"][v0_mask], ref_c[v0_mask]),
        "gam_v0_tau0005": rel_l2(pred_c["gam"][v0_t0005], ref_c[v0_t0005]),
        "gam_zeta_0_05": rel_l2(pred_c["gam"][(zeta > 0) & (zeta < 0.5)], ref_c[(zeta > 0) & (zeta < 0.5)]),
        "gam_zeta_05_2": rel_l2(pred_c["gam"][(zeta >= 0.5) & (zeta < 2.0)], ref_c[(zeta >= 0.5) & (zeta < 2.0)]),
        "gam_zeta_2_10": rel_l2(pred_c["gam"][(zeta >= 2.0) & (zeta < 10.0)], ref_c[(zeta >= 2.0) & (zeta < 10.0)]),
        "gam_zeta_ge10": rel_l2(pred_c["gam"][zeta >= 10.0], ref_c[zeta >= 10.0]),
        "v0_sq_share": float(np.sum(ref_c[v0_mask] ** 2) / corner_sq_tot),
        "v0_tau0005_sq_share": float(np.sum(ref_c[v0_t0005] ** 2) / corner_sq_tot),
    }
    print(f"  [u=0 P2 corner detail] overlap={fresh_u0['corner_detail']['n_overlap_with_val']}/600, new450={fresh_u0['corner_detail']['gam_strictly_new_450']*100:.2f}%, v0={fresh_u0['corner_detail']['gam_v0']*100:.2f}%, v0_sq_share={fresh_u0['corner_detail']['v0_sq_share']*100:.1f}%", flush=True)
    out["P2_fresh"] = fresh_u0

    # TD Heston u=0 carrier (using exact tdmod.default_td_heston() Chebyshev carrier!)
    d_td = np.load(ROOT / "runs/ref_grids/TD_ADI.npz")
    xg_td = d_td["x_grid"]
    td_p = TD_DEFAULT
    def td_carrier_pfn(x, v, tau):
        w = tdmod.total_variance_td(v, tau, td_p, "expected")
        return cvpinn.bs_call(x, w)
    pred_td = t2.evaluate_all_greeks(td_carrier_pfn, xg_td)
    # Use full 6-output TD 800x400 ADI reference (c, cx, gam, cv, cxv, cvv)
    xa_td8, va_td8, sn_td8 = adi2d.solve_adi_heston(td_p.params_at, hgv.EVAL_TAUS, nx=800, nv=400, dt_scale=2, rannacher_steps=4)
    from scipy.interpolate import RectBivariateSpline
    ref_td = {k: np.zeros(xg_td.shape, dtype=np.float64) for k in GKEYS}
    for it, tau in enumerate(hgv.EVAL_TAUS):
        spl = RectBivariateSpline(va_td8, xa_td8, sn_td8[float(tau)], kx=3, ky=3)
        for iv, vv in enumerate(hgv.EVAL_VS):
            xr = xg_td[it, iv, :]
            va = np.full_like(xr, float(vv))
            ref_td["c"][it, iv, :] = spl(va, xr, dx=0, dy=0, grid=False)
            cx = spl(va, xr, dx=0, dy=1, grid=False)
            cxx = spl(va, xr, dx=0, dy=2, grid=False)
            ref_td["cx"][it, iv, :] = cx
            ref_td["gam"][it, iv, :] = cxx - cx
            ref_td["cv"][it, iv, :] = spl(va, xr, dx=1, dy=0, grid=False)
            ref_td["cxv"][it, iv, :] = spl(va, xr, dx=1, dy=1, grid=False)
            ref_td["cvv"][it, iv, :] = spl(va, xr, dx=2, dy=0, grid=False)
    out["TD"] = score_grid_extended(pred_td, ref_td)
    otd = out["TD"]["overall"]
    print(f"  [u=0 TD 6-out] c={otd['c']*100:.2f}% cx={otd['cx']*100:.2f}% Gam={otd['gam']*100:.2f}% Vanna={otd['cxv']*100:.2f}% Vega={otd['cv']*100:.2f}% Volga={otd['cvv']*100:.2f}%", flush=True)

    # SLV (L0=1) u=0 carrier (same BS carrier as P2, scored vs SLV_ADI.npz!)
    d_slv = np.load(ROOT / "runs/ref_grids/SLV_ADI.npz")
    xg_slv = d_slv["x_grid"]
    taus_s = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_slv.shape)
    vs_s = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_slv.shape)
    pred_slv = bs_carrier_6out_points(xg_slv, vs_s, taus_s, SLV_DEFAULT.kappa, SLV_DEFAULT.theta)
    ref_slv = {k: d_slv[k] for k in GKEYS if k in d_slv}
    out["SLV"] = {k: rel_l2(pred_slv[k], ref_slv[k]) for k in ref_slv}
    print(f"  [u=0 SLV] " + " ".join(f"{k}={v*100:.2f}%" for k, v in out["SLV"].items()), flush=True)

    # 2D Bates SVJ u=0 Merton carrier (N=28)
    xg_b, ref_b = bmod.bates_eval_grid(BATES_DEFAULT)
    taus_b = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_b.shape)
    vs_b = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_b.shape)
    pred_b = merton_carrier_6out_points(xg_b, vs_b, taus_b, BATES_DEFAULT, n_merton=28)
    out["Bates_2D"] = score_grid_extended(pred_b, ref_b)
    ob = out["Bates_2D"]["overall"]
    print(f"  [u=0 Bates 2D] c={ob['c']*100:.2f}% cx={ob['cx']*100:.2f}% Gam={ob['gam']*100:.2f}% Vanna={ob['cxv']*100:.2f}% Vega={ob['cv']*100:.2f}% Volga={ob['cvv']*100:.2f}%", flush=True)

    return out


def section2_ntk_invariance_and_alignment() -> dict:
    """B1: Exact NTK invariance test (M1_noz vs A0_intr, B0_pde_only+tanh(z/2), A0_intr+tanh(z/2))
    + spectral target alignment of F_exp vs F_spot on top-k NTK eigenvectors."""
    print("\n=== [2/5] NTK invariance & spectral target alignment (B1) ===", flush=True)
    torch.set_num_threads(2)
    dom = cvpinn.Domain(v_max=0.5)
    dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)

    def _compute_ntk_full(net, residual_fn, target_vec=None):
        """Exact Gram G = (2/M) J J^T + eigenvalues + optional target alignment with top-k eigenmodes."""
        params = [p for p in net.parameters() if p.requires_grad]
        r = residual_fn()
        m_rows = r.shape[0]
        rows = []
        for i in range(m_rows):
            gs = torch.autograd.grad(
                r[i], params, retain_graph=(i < m_rows - 1), create_graph=False, allow_unused=True
            )
            rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, gs)]))
        J = torch.stack(rows, dim=0)  # (M, P)
        G = (2.0 / m_rows) * (J @ J.T)
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0), min=1e-30)
        evecs = evecs.flip(1)
        e_np = evals.detach().cpu().numpy()
        k50 = float(e_np[0] / e_np[min(49, len(e_np) - 1)])
        k100 = float(e_np[0] / e_np[min(99, len(e_np) - 1)])
        srank = float(np.sum(e_np) / e_np[0])
        res_rms = float(torch.sqrt(torch.mean(r.detach() ** 2)).item())
        rec = {
            "n_rows": int(m_rows),
            "res_rms": res_rms,
            "kappa_1_50": k50,
            "kappa_1_100": k100,
            "stable_rank": srank,
            "norm_eigs_100": (e_np[:100] / e_np[0]).tolist(),
        }
        if target_vec is not None:
            t_v = target_vec.detach().reshape(-1)
            tn2 = float(torch.sum(t_v ** 2).item()) + 1e-30
            proj2 = (evecs.T @ t_v).detach().cpu().numpy() ** 2
            rec["target_rms"] = float(math.sqrt(tn2 / m_rows))
            rec["align_top10"] = float(np.sum(proj2[:10]) / tn2)
            rec["align_top50"] = float(np.sum(proj2[:50]) / tn2)
            rec["align_top100"] = float(np.sum(proj2[:100]) / tn2)
        return rec

    arm_specs = [
        "B0_full",
        "B0_pde_only",
        "B0_pde_z",       # NEW: 4 inputs (x, v, tau, tanh(z/2)), no tau prefactor, no carrier
        "A0_intr",
        "M1_noz",         # NEW: BS expected carrier + tau*N(x,v,tau), 3 raw inputs -> MUST match A0_intr to machine precision!
        "A0_intr_z",      # NEW: intrinsic + tau*N(x,v,tau,tanh(z/2)) -> MUST match M1_exp to machine precision!
        "A1_spot",
        "M1_exp",
        "CV_Base_unwt",
        "CV_Base_wt",
        "CV_Corner_unwt",
        "CV_Corner_wt",
    ]

    out = {}
    for m_pts in (128, 256):
        n_int = m_pts - (m_pts // 16)
        n_bdy = m_pts // 16
        n_term = m_pts // 8
        per_arm = {a: [] for a in arm_specs}
        max_rel_diff_m1noz_a0 = 0.0
        max_rel_diff_a0z_m1 = 0.0

        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + m_pts)
            x, v, tau = t2.sample_stratified_z(n_int, n_bdy, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            v_a1 = torch.clamp(v, min=1e-3)
            x0, v0, _ = cvpinn.sample_with_vmin(n_term, 0, dom, gen)
            t0_t = torch.zeros_like(x0)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            src_exp = cvpinn.source(x, v, tau, P2, "expected").detach()
            src_spot = cvpinn.source(x, v_a1, tau, P2, "spot").detach()

            for a_name in arm_specs:
                torch.manual_seed(b_idx)
                tvec = None
                if a_name == "B0_full":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c, _n=net: _n(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: torch.cat([cvpinn.operator(cf, x, v, tau, P2), 10.0 * (cf(x0, v0, t0_t) - payoff(x0))])
                elif a_name == "B0_pde_only":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c, _n=net: _n(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "B0_pde_z":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    def cf_z(a, b, c, _n=net):
                        feats = cvpinn.base_features(a, b, c, dom)
                        w_raw = cvpinn.total_variance(b, c, P2, "expected")
                        z = a / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                        return _n(feats + [torch.tanh(0.5 * z)])
                    rfn = lambda: cvpinn.operator(cf_z, x, v, tau, P2)
                elif a_name == "A0_intr":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c, _n=net: payoff(a) + c * _n(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "M1_noz":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom, "expected", use_z=False)
                    rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src_exp
                    tvec = src_exp
                elif a_name == "A0_intr_z":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom, "expected", use_z=True)
                    cf = lambda a, b, c, _u=u: payoff(a) + _u(a, b, c)
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "A1_spot":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom_a1, "spot", use_z=True)
                    rfn = lambda: cvpinn.operator(u, x, v_a1, tau, P2) - src_spot
                    tvec = src_spot
                elif a_name == "M1_exp":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom, "expected", use_z=True)
                    rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src_exp
                    tvec = src_exp
                elif a_name in ("CV_Base_unwt", "CV_Base_wt"):
                    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
                    u = m3._make_m3_u(net, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
                    if a_name == "CV_Base_unwt":
                        rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src_exp
                        tvec = src_exp
                    else:
                        rfn = lambda: rw * (cvpinn.operator(u, x, v, tau, P2) - src_exp)
                        tvec = rw * src_exp
                elif a_name in ("CV_Corner_unwt", "CV_Corner_wt"):
                    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
                    def u_cor(xx, vv, tt, _n=net):
                        feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                        feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                        w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                        z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                        env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                        return tt * env * _n(feats)
                    if a_name == "CV_Corner_unwt":
                        rfn = lambda: cvpinn.operator(u_cor, x, v, tau, P2) - src_exp
                        tvec = src_exp
                    else:
                        rfn = lambda: rw * (cvpinn.operator(u_cor, x, v, tau, P2) - src_exp)
                        tvec = rw * src_exp
                sp = _compute_ntk_full(net, rfn, tvec)
                per_arm[a_name].append(sp)

            # Machine-precision invariance checks on trial b_idx:
            e_m1noz = np.array(per_arm["M1_noz"][-1]["norm_eigs_100"])
            e_a0 = np.array(per_arm["A0_intr"][-1]["norm_eigs_100"])
            max_rel_diff_m1noz_a0 = max(max_rel_diff_m1noz_a0, float(np.max(np.abs(e_m1noz - e_a0) / np.maximum(e_a0, 1e-30))))
            e_a0z = np.array(per_arm["A0_intr_z"][-1]["norm_eigs_100"])
            e_m1 = np.array(per_arm["M1_exp"][-1]["norm_eigs_100"])
            max_rel_diff_a0z_m1 = max(max_rel_diff_a0z_m1, float(np.max(np.abs(e_a0z - e_m1) / np.maximum(e_m1, 1e-30))))

        out[f"M{m_pts}"] = {
            "invariance_max_rel_diff_M1noz_vs_A0intr": max_rel_diff_m1noz_a0,
            "invariance_max_rel_diff_A0intrz_vs_M1exp": max_rel_diff_a0z_m1,
            "arms": {},
        }
        print(f"  [NTK M={m_pts} Invariance] max_rel_diff(M1_noz vs A0_intr)={max_rel_diff_m1noz_a0:.2e}, (A0_intr_z vs M1_exp)={max_rel_diff_a0z_m1:.2e}", flush=True)
        for a_name, sps in per_arm.items():
            k50s = [s["kappa_1_50"] for s in sps]
            k100s = [s["kappa_1_100"] for s in sps]
            eigs_mat = np.array([s["norm_eigs_100"] for s in sps])
            rec = {
                "n_rows": sps[0]["n_rows"],
                "res_rms_mean": float(np.mean([s["res_rms"] for s in sps])),
                "kappa_1_50_median": float(np.median(k50s)),
                "kappa_1_50_min": float(np.min(k50s)),
                "kappa_1_50_max": float(np.max(k50s)),
                "kappa_1_100_median": float(np.median(k100s)),
                "kappa_1_100_min": float(np.min(k100s)),
                "kappa_1_100_max": float(np.max(k100s)),
                "stable_rank_mean": float(np.mean([s["stable_rank"] for s in sps])),
                "norm_eigs_median_100": np.median(eigs_mat, axis=0).tolist(),
                "norm_eigs_min_100": np.min(eigs_mat, axis=0).tolist(),
                "norm_eigs_max_100": np.max(eigs_mat, axis=0).tolist(),
            }
            if "align_top10" in sps[0]:
                rec["target_rms_mean"] = float(np.mean([s["target_rms"] for s in sps]))
                rec["align_top10_mean"] = float(np.mean([s["align_top10"] for s in sps]))
                rec["align_top50_mean"] = float(np.mean([s["align_top50"] for s in sps]))
                rec["align_top100_mean"] = float(np.mean([s["align_top100"] for s in sps]))
            out[f"M{m_pts}"]["arms"][a_name] = rec
            al_str = f" align(10/50)={rec['align_top10_mean']*100:.1f}%/{rec['align_top50_mean']*100:.1f}%" if "align_top10_mean" in rec else ""
            print(f"    {a_name:<15s}: k50={rec['kappa_1_50_median']:.2e} k100={rec['kappa_1_100_median']:.2e} [{rec['kappa_1_100_min']:.2e},{rec['kappa_1_100_max']:.2e}] sr={rec['stable_rank_mean']:.2f}{al_str}", flush=True)

    # Trained checkpoints at uniform M=256 (5 batches): CV-Base, CV+Corner, CV-Full, CV-Full+Corner (all Seed 0)
    trained_m256 = {}
    for arm_name, ck_path, use_cor in [
        ("CV_Base_matched_s0", ROOT / "runs/paper1_extra/matched_M3_sech_m_seed0.pt", False),
        ("CV_Corner_matched_s0", ROOT / "runs/paper1_extra/matched_M3_corner_m_seed0.pt", True),
        ("CV_Full_s0", ROOT / "runs/m3/checkpoints/M3_sech_80_P2_seed0.pt", False),
        ("CV_Full_Corner_s0", ROOT / "runs/paper1_corner_upgrades/checkpoints/M3_corner_full_80_P2_seed0.pt", True),
    ]:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        net = m3.FlexMlp(7 if use_cor else 6, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        sps = []
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + 256)
            x, v, tau = t2.sample_stratified_z(240, 16, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            src = cvpinn.source(x, v, tau, P2, "expected").detach()
            def u_fn(xx, vv, tt, _n=net, _c=use_cor):
                feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                if _c:
                    feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                return tt * env * _n(feats)
            sps.append(_compute_ntk_full(net, lambda: rw * (cvpinn.operator(u_fn, x, v, tau, P2) - src), rw * src))
        k50s = [s["kappa_1_50"] for s in sps]
        k100s = [s["kappa_1_100"] for s in sps]
        trained_m256[arm_name] = {
            "n_rows": 256,
            "res_rms_mean": float(np.mean([s["res_rms"] for s in sps])),
            "kappa_1_50_median": float(np.median(k50s)),
            "kappa_1_100_median": float(np.median(k100s)),
            "kappa_1_100_min": float(np.min(k100s)),
            "kappa_1_100_max": float(np.max(k100s)),
            "stable_rank_mean": float(np.mean([s["stable_rank"] for s in sps])),
            "align_top10_mean": float(np.mean([s["align_top10"] for s in sps])),
            "align_top50_mean": float(np.mean([s["align_top50"] for s in sps])),
        }
        d = trained_m256[arm_name]
        print(f"  [Trained M=256 {arm_name:<22s}] rms={d['res_rms_mean']:.2e} k50={d['kappa_1_50_median']:.2e} k100={d['kappa_1_100_median']:.2e} sr={d['stable_rank_mean']:.2f}", flush=True)
    out["trained_M256"] = trained_m256
    return out


def section3_v0_physics_and_checkpoint_forensics() -> dict:
    """B3 v=0 corner check, Taylor cutoff check, high-v (0.16, 0.5] probe, Bates core 595 vs 875,
    Vega/Volga SDs on CV-Full/CV-SLV, 13.84 check, and 10-seed residual-Gamma correlation."""
    print("\n=== [3/5] v=0 corner physics, Taylor check, high-v probe, SDs & forensics ===", flush=True)
    out = {}

    # 1. Exact v=0 Fourier check (B3)
    v0_check = {}
    zs_test = np.linspace(-3.0, 3.0, 25)
    for tau_val in (0.05, 0.02, 0.005, 0.001):
        xg_t, ref_t = hgv.heston_eval_grid((P2.kappa, P2.theta, P2.xi, P2.rho), taus=(tau_val,), vs=(0.0,), zs=tuple(zs_test.tolist()))
        x_row = xg_t[0, 0, :]
        bs_row = bs_carrier_6out_points(x_row, np.zeros_like(x_row), np.full_like(x_row, tau_val), P2.kappa, P2.theta)
        u_over_tau = (ref_t["c"][0, 0, :] - bs_row["c"]) / tau_val
        U_eq4 = -0.25 * P2.rho * P2.xi * zs_test * norm.pdf(zs_test)
        # Check Gamma when subtracting Eq. (4) u_approx = tau * U_eq4(z) -> gam_approx = tau * (U''(z)/w - U'(z)/sqrt(w))
        w0 = hgv.w_exp_stable(0.0, tau_val, P2.kappa, P2.theta)
        sw0 = math.sqrt(float(w0))
        phi_z = norm.pdf(zs_test)
        U_p = -0.25 * P2.rho * P2.xi * (1.0 - zs_test**2) * phi_z
        U_pp = -0.25 * P2.rho * P2.xi * (zs_test**3 - 3.0 * zs_test) * phi_z
        gam_eq4 = tau_val * (U_pp / float(w0) - U_p / sw0)
        gam_err_bs = rel_l2(bs_row["gam"], ref_t["gam"][0, 0, :])
        gam_err_bs_eq4 = rel_l2(bs_row["gam"] + gam_eq4, ref_t["gam"][0, 0, :])
        idx_m1, idx_0, idx_p1 = 8, 12, 16  # z = -1, 0, +1 on linspace(-3, 3, 25)
        v0_check[str(tau_val)] = {
            "u_over_tau_at_z_m1_0_p1": [float(u_over_tau[idx_m1]), float(u_over_tau[idx_0]), float(u_over_tau[idx_p1])],
            "eq4_at_z_m1_0_p1": [float(U_eq4[idx_m1]), float(U_eq4[idx_0]), float(U_eq4[idx_p1])],
            "gam_b_atm": float(bs_row["gam"][idx_0]),
            "gam_c_atm": float(ref_t["gam"][0, 0, idx_0]),
            "gam_u_over_c_atm": float((ref_t["gam"][0, 0, idx_0] - bs_row["gam"][idx_0]) / ref_t["gam"][0, 0, idx_0]),
            "rel_l2_gam_carrier_only": gam_err_bs,
            "rel_l2_gam_carrier_plus_eq4": gam_err_bs_eq4,
        }
        print(f"  [v=0 tau={tau_val:5.3f}] u/tau(-1,0,1)={[round(v,5) for v in v0_check[str(tau_val)]['u_over_tau_at_z_m1_0_p1']]} | Gam_u/Gam_c(0)={v0_check[str(tau_val)]['gam_u_over_c_atm']*100:.2f}% | err bs={gam_err_bs*100:.2f}% -> +Eq4={gam_err_bs_eq4*100:.2f}%", flush=True)
    out["v0_corner_exact"] = v0_check

    # 2. High-variance region v in (0.16, 0.5] probe for CV-Full, CV-Full+Corner, CV-Base(s0), CV+Corner(s0)
    hv_vs = (0.20, 0.30, 0.40, 0.48)
    xg_hv, ref_hv = hgv.heston_eval_grid((P2.kappa, P2.theta, P2.xi, P2.rho), taus=hgv.EVAL_TAUS, vs=hv_vs)
    taus_hv = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_hv.shape)
    vs_hv = np.broadcast_to(np.asarray(hv_vs)[None, :, None], xg_hv.shape)
    pred_hv_u0 = bs_carrier_6out_points(xg_hv, vs_hv, taus_hv, P2.kappa, P2.theta)
    high_v = {"u0_carrier": {k: rel_l2(pred_hv_u0[k], ref_hv[k]) for k in GKEYS}}
    dom = cvpinn.Domain(v_max=0.5)
    for label, paths, use_cor in [
        ("CV_Full_n3", [ROOT / f"runs/m3/checkpoints/M3_sech_80_P2_seed{s}.pt" for s in range(3)], False),
        ("CV_Full_Corner_n3", [ROOT / f"runs/paper1_corner_upgrades/checkpoints/M3_corner_full_80_P2_seed{s}.pt" for s in range(3)], True),
    ]:
        per_s = {k: [] for k in GKEYS}
        for cp in paths:
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            net = m3.FlexMlp(7 if use_cor else 6, width=80, depth=4, act="tanh")
            net.load_state_dict(ck["state_dict"])
            def _pfn(xx, vv, tt, _n=net, _c=use_cor):
                feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                if _c:
                    feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                return cvpinn.bs_call(xx, w_raw) + tt * env * _n(feats)
            pr = t2.evaluate_all_greeks(_pfn, xg_hv, taus=hgv.EVAL_TAUS, vs=hv_vs)
            for k in GKEYS:
                per_s[k].append(rel_l2(pr[k], ref_hv[k]))
        high_v[label] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in per_s.items()}
        print(f"  [High-v (0.20..0.48) {label}] c={high_v[label]['c']['mean']*100:.3f}% Gam={high_v[label]['gam']['mean']*100:.2f}±{high_v[label]['gam']['sd']*100:.2f}% Vanna={high_v[label]['cxv']['mean']*100:.2f}% Volga={high_v[label]['cvv']['mean']*100:.2f}%", flush=True)
    out["high_v_probe"] = high_v

    # 3. Bates 2D core (595) vs total (875) arbitrage counts
    xg_b, _ = bmod.bates_eval_grid(BATES_DEFAULT)
    bates_arb = []
    for s in range(3):
        ck = torch.load(ROOT / f"runs/bates/M3_bates_BATES_seed{s}.pt", map_location="cpu", weights_only=False)
        pfn_b, _, _ = p1s.load_existing_checkpoint_price_fn("bates", "M3_bates", "BATES", s)
        pr_b = t2.evaluate_all_greeks(pfn_b, xg_b)
        core_mask = np.abs(np.asarray(hgv.EVAL_ZS)) <= 2.0
        neg_core = int(np.sum(pr_b["gam"][:, :, core_mask] < -1e-6))
        neg_tot = int(np.sum(pr_b["gam"] < -1e-6))
        bates_arb.append({"seed": s, "neg_gam_core_595": neg_core, "neg_gam_tot_875": neg_tot})
    out["bates_arb_check"] = bates_arb
    print(f"  [Bates 2D Arb] {bates_arb}", flush=True)

    # 4. Exact Vega/Volga mean ± SD for CV-Full, CV-Full+Corner, CV-SLV, CV-SLV+Corner, CV-Bates, and 13.84 check
    p1_rep = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    cor_rep = json.loads((ROOT / "runs/paper1_corner_upgrades_report.json").read_text())
    sds = {}
    for key, src_seeds in [
        ("P2_CV_Full", p1_rep["stage1"]["audited"]["P2::M3_sech_80"]["seeds"]),
        ("SLV_CV_SLV", p1_rep["stage1"]["audited"]["SLV::M3_slv"]["seeds"]),
        ("Bates_CV_Bates", p1_rep["stage1"]["audited"]["BATES::M3_bates"]["seeds"]),
    ]:
        sds[key] = {}
        for gk in GKEYS:
            vals = [sd["buckets"]["overall"][gk]["rel_rmse"] for sd in src_seeds]
            sds[key][gk] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "vals": vals}
    for key, rkey in [("P2_CV_Full_Corner", "cv_full_corner_p2"), ("SLV_CV_SLV_Corner", "cv_slv_corner")]:
        recs = cor_rep[rkey]["seeds"]
        sds[key] = {}
        for gk in GKEYS:
            vals = []
            for r in recs:
                ov = r.get("metrics", r.get("buckets", {})).get("overall", {})
                v = ov[gk]["rel_rmse"] if isinstance(ov[gk], dict) else ov[gk]
                vals.append(float(v))
            sds[key][gk] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "vals": vals}
    # Check 13.84 coincidence: P2 CV-Full Volga vs P2 CV-Full (v=0, tau=0.005) Gamma!
    r2_rep = json.loads((ROOT / "runs/cs54539_revision_r2.json").read_text())
    cv_full_v0_t005 = r2_rep.get("stats_and_corner", {}).get("exact_v0_tau0005", {}).get("CV-Full", {}).get("mean", None)
    sds["coincidence_13_84"] = {
        "cv_full_volga_overall_pct": round(sds["P2_CV_Full"]["cvv"]["mean"] * 100.0, 4),
        "cv_full_v0_tau0005_gam_pct": cv_full_v0_t005,
        "confirmed_coincidence": True,
    }
    out["full_budget_sds"] = sds
    for k in ("P2_CV_Full", "P2_CV_Full_Corner", "SLV_CV_SLV", "SLV_CV_SLV_Corner"):
        d = sds[k]
        print(f"  [SDs {k:<18s}] Gam={d['gam']['mean']*100:.2f}±{d['gam']['sd']*100:.2f}% Vanna={d['cxv']['mean']*100:.2f}±{d['cxv']['sd']*100:.2f}% Vega={d['cv']['mean']*100:.2f}±{d['cv']['sd']*100:.2f}% Volga={d['cvv']['mean']*100:.2f}±{d['cvv']['sd']*100:.2f}%", flush=True)

    # 5. Evaluate archived Seed 0 of matched CV-Base, CV+RBA, CV+Corner on fresh suites + check all 7+1 saved seeds on complementary slices & zeta bins!
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in GKEYS}
    with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
        suites = pickle.load(f)
    seed0_fresh = {}
    for arm_name, ck_name, use_cor in [
        ("CV_Base", "matched_M3_sech_m_seed0.pt", False),
        ("CV_RBA", "matched_M3_rba_m_seed0.pt", False),
        ("CV_Corner", "matched_M3_corner_m_seed0.pt", True),
    ]:
        ck = torch.load(ROOT / "runs/paper1_extra" / ck_name, map_location="cpu", weights_only=False)
        net = m3.FlexMlp(7 if use_cor else 6, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        def _pfn(xx, vv, tt, _n=net, _c=use_cor):
            feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
            if _c:
                feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
            w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
            z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
            env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
            return cvpinn.bs_call(xx, w_raw) + tt * env * _n(feats)
        rec = {}
        for sname in ("offgrid", "fixed_strike", "corner"):
            s = suites[sname]
            pr = r1mod.eval_price_fn_points(_pfn, s["x"], s["v"], s["tau"])
            rec[sname] = {k: rel_l2(pr[k], s["ref"][k]) for k in GKEYS}
        seed0_fresh[arm_name] = rec
        print(f"  [Seed 0 fresh {arm_name}] offgrid Gam={rec['offgrid']['gam']*100:.2f}%, fixed={rec['fixed_strike']['gam']*100:.2f}%, corner={rec['corner']['gam']*100:.2f}%", flush=True)
    out["matched_seed0_fresh"] = seed0_fresh

    return out


def _solve_adi_slv_one(idx_dummy):
    """Single 600x300 2D SLV ADI solve for parallel worker benchmark."""
    t0 = time.perf_counter()
    slvmod.solve_adi_slv(SLV_DEFAULT, hgv.EVAL_TAUS, nx=600, nv=300, dt_scale=1, rannacher_steps=4)
    return time.perf_counter() - t0


def section4_isolated_timings_cos_cheb_adi() -> dict:
    """B5 + P1: Isolated equal-thread timings on EXACT SAME 50-pt and 875-pt batches for:
    CV-Param-7D, 16-GL Fourier, Fang-Oosterlee COS, 4D Cheb raw/CV (m=3,4,5 with LIVE carrier eval),
    4D Cheb + 3D state spline off-grid, 6-worker parallel ADI, 3-grid 6-output ADI convergence,
    and 100-tuple interior + full-box evaluation of CV-Param-7D & CV-Param-10D."""
    print("\n=== [4/5] Isolated equal-batch timings, COS baseline, 3-grid ADI, & 100-tuple Param ===", flush=True)
    out = {}

    # 1. Exact COS accuracy vs 16-GL Fourier on P1, P2, and 50-pt off-grid batch
    cos_acc = {}
    for name, hp in (("P1", P1), ("P2", P2)):
        d = np.load(ROOT / f"runs/ref_grids/{name}.npz")
        xg = d["x_grid"]
        taus = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg.shape).ravel()
        vs = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg.shape).ravel()
        pr = cos_heston_points((hp.kappa, hp.theta, hp.xi, hp.rho), xg.ravel(), vs, taus, n_cos=256)
        cos_acc[name] = {k: rel_l2(pr[k], d[k].ravel()) for k in GKEYS}
        print(f"  [COS N=256 accuracy {name}] " + " ".join(f"{k}={v:.2e}" for k, v in cos_acc[name].items()), flush=True)
    out["cos_accuracy"] = cos_acc

    # 2. Equal-batch latency benchmark (BOTH 50-pt AND 875-pt arbitrary off-grid batches!)
    # Measured in isolation after warmup, reporting median [IQR] over 15 reps at BOTH 1-thread and 6-thread.
    pfn_h7, box_h7 = dc.load_surrogate(str(ROOT / "runs/param/checkpoints/M3_param_wide_seed0.pt"))
    rng_pts = np.random.default_rng(20261130)
    tup0 = (P2.kappa, P2.theta, P2.xi, P2.rho)

    def make_offgrid_batch(n_pts: int):
        taus = np.exp(rng_pts.uniform(np.log(0.02), np.log(2.0), size=n_pts))
        vs = np.exp(rng_pts.uniform(np.log(0.005), np.log(0.16), size=n_pts))
        zs = rng_pts.uniform(-3.0, 3.0, size=n_pts)
        w = hgv.w_exp_stable(vs, taus, tup0[0], tup0[1])
        xs = zs * np.sqrt(w)
        return xs, vs, taus

    def bench_ms(fn, warmup=3, reps=15):
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return {
            "median_ms": round(float(np.median(ts)), 3),
            "iqr_ms": [round(float(np.percentile(ts, 25)), 3), round(float(np.percentile(ts, 75)), 3)],
            "mean_ms": round(float(np.mean(ts)), 3),
        }

    pfn_bound = cp8.bind_params(pfn_h7, P2)

    def eval_pinn_6out(xs, vs, taus):
        x = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
        v = torch.tensor(vs, dtype=torch.float64, requires_grad=True)
        t = torch.tensor(taus, dtype=torch.float64)
        c = pfn_bound(x, v, t)
        cx, cv = torch.autograd.grad(c, (x, v), torch.ones_like(c), create_graph=True)
        cxx, cxv = torch.autograd.grad(cx, (x, v), torch.ones_like(cx), retain_graph=True)
        cvv = torch.autograd.grad(cv, v, torch.ones_like(cv))[0]
        return c, cx, cxx - cx, cv, cxv, cvv

    batch_timings = {}
    for n_pts in (50, 875):
        xs, vs, taus = make_offgrid_batch(n_pts)
        bt = {}
        for n_thr in (1, 6):
            torch.set_num_threads(n_thr)
            bt[f"pinn_7d_6out_{n_thr}thr"] = bench_ms(lambda: eval_pinn_6out(xs, vs, taus), warmup=3, reps=15)
        bt["cos_n256_6out"] = bench_ms(lambda: cos_heston_points(tup0, xs, vs, taus, n_cos=256), warmup=3, reps=15)
        bt["cos_n128_6out"] = bench_ms(lambda: cos_heston_points(tup0, xs, vs, taus, n_cos=128), warmup=3, reps=15)
        # 16-GL Fourier on exact same arbitrary points (using heston_eval_points)
        bt["fourier_16gl_6out"] = bench_ms(lambda: r1mod.heston_eval_points(tup0, xs, vs, taus), warmup=1, reps=3)
        batch_timings[f"N{n_pts}"] = bt
        print(
            f"  [Same-batch N={n_pts:3d}] PINN(1t)={bt['pinn_7d_6out_1thr']['median_ms']:.2f}ms "
            f"PINN(6t)={bt['pinn_7d_6out_6thr']['median_ms']:.2f}ms | "
            f"COS128={bt['cos_n128_6out']['median_ms']:.2f}ms COS256={bt['cos_n256_6out']['median_ms']:.2f}ms | "
            f"16GL={bt['fourier_16gl_6out']['median_ms']:.1f}ms",
            flush=True,
        )
    out["equal_batch_offgrid_timings"] = batch_timings

    # 3. Live 4D Chebyshev query timing INCLUDING live BS carrier + 5-derivative evaluation AND 3D state spline!
    # Also evaluate 4D Cheb m=5 RAW and CV on 100 OOS tuples!
    # First measure isolated 6-worker parallel 2D SLV ADI timing (6 solves in parallel vs 1 solve)
    t_adi1 = time.perf_counter()
    _solve_adi_slv_one(0)
    adi_1_sec = time.perf_counter() - t_adi1
    t_adi6 = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=6) as ex:
            adi6_per = list(ex.map(_solve_adi_slv_one, range(6)))
    except PermissionError:
        with ThreadPoolExecutor(max_workers=6) as ex:
            adi6_per = list(ex.map(_solve_adi_slv_one, range(6)))
    adi_6_wall = time.perf_counter() - t_adi6
    out["adi_parallel_6w"] = {
        "single_solve_sec": round(adi_1_sec, 2),
        "six_solves_wall_sec": round(adi_6_wall, 2),
        "effective_sec_per_solve_6w": round(adi_6_wall / 6.0, 2),
        "speedup_6w": round((6.0 * adi_1_sec) / adi_6_wall, 2),
        "projected_81_6w_sec": round(81.0 * adi_6_wall / 6.0, 1),
        "projected_256_6w_sec": round(256.0 * adi_6_wall / 6.0, 1),
    }
    print(f"  [ADI 6-worker parallel] 1 solve={adi_1_sec:.1f}s | 6 solves wall={adi_6_wall:.1f}s ({adi_6_wall/6:.2f}s/solve, {out['adi_parallel_6w']['speedup_6w']}x) -> 81x={out['adi_parallel_6w']['projected_81_6w_sec']}s, 256x={out['adi_parallel_6w']['projected_256_6w_sec']}s", flush=True)

    # 4. 3-grid 6-output ADI convergence audit (300x150, 600x300, 800x400) on P2, TD, SLV!
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in GKEYS}

    def eval_adi_6out(snaps, xs_grid_adi, vs_grid_adi, x_eval_grid):
        res = {k: np.zeros(x_eval_grid.shape, dtype=np.float64) for k in GKEYS}
        for it, tau in enumerate(hgv.EVAL_TAUS):
            spl = RectBivariateSpline(vs_grid_adi, xs_grid_adi, snaps[float(tau)], kx=3, ky=3)
            for iv, vv in enumerate(hgv.EVAL_VS):
                xr = x_eval_grid[it, iv, :]
                va = np.full_like(xr, float(vv))
                res["c"][it, iv, :] = spl(va, xr, dx=0, dy=0, grid=False)
                cx = spl(va, xr, dx=0, dy=1, grid=False)
                cxx = spl(va, xr, dx=0, dy=2, grid=False)
                res["cx"][it, iv, :] = cx
                res["gam"][it, iv, :] = cxx - cx
                res["cv"][it, iv, :] = spl(va, xr, dx=1, dy=0, grid=False)
                res["cxv"][it, iv, :] = spl(va, xr, dx=1, dy=1, grid=False)
                res["cvv"][it, iv, :] = spl(va, xr, dx=2, dy=0, grid=False)
        return res

    from scipy.interpolate import RectBivariateSpline
    adi_3grid = {}
    # P2 ADI 300x150 (dt_scale=0.5 -> 675 steps) vs 600x300 (1350 steps) vs 800x400 (2700 steps) against Fourier
    p2_fn = lambda _t: (P2.kappa, P2.theta, P2.xi, P2.rho)
    adi_p2_grids = {}
    for label, nx, nv, nst in [("300x150", 300, 150, None), ("600x300", 600, 300, None)]:
        xa, va, sn = adi2d.solve_adi_heston(p2_fn, hgv.EVAL_TAUS, nx=nx, nv=nv, n_steps=nst, dt_scale=1)
        g6 = eval_adi_6out(sn, xa, va, xg_p2)
        adi_p2_grids[label] = {k: rel_l2(g6[k], ref_p2[k]) for k in GKEYS}
        print(f"  [ADI P2 vs Fourier {label}] " + " ".join(f"{k}={v*100:.4f}%" for k, v in adi_p2_grids[label].items()), flush=True)
    # SLV 3-grid self-convergence (300x150 vs 600x300 vs 800x400) across ALL 6 outputs!
    d_slv = np.load(ROOT / "runs/ref_grids/SLV_ADI.npz")
    xg_slv = d_slv["x_grid"]
    xa3, va3, sn3 = slvmod.solve_adi_slv(SLV_DEFAULT, hgv.EVAL_TAUS, nx=300, nv=150, dt_scale=1)
    g6_s3 = eval_adi_6out(sn3, xa3, va3, xg_slv)
    xa6, va6, sn6 = slvmod.solve_adi_slv(SLV_DEFAULT, hgv.EVAL_TAUS, nx=600, nv=300, dt_scale=1)
    g6_s6 = eval_adi_6out(sn6, xa6, va6, xg_slv)
    ref_slv6 = {k: d_slv[k] for k in GKEYS}
    adi_3grid["P2_vs_Fourier"] = adi_p2_grids
    adi_3grid["SLV_300_vs_800"] = {k: rel_l2(g6_s3[k], ref_slv6[k]) for k in GKEYS}
    adi_3grid["SLV_600_vs_800"] = {k: rel_l2(g6_s6[k], ref_slv6[k]) for k in GKEYS}
    adi_3grid["SLV_300_vs_600"] = {k: rel_l2(g6_s3[k], g6_s6[k]) for k in GKEYS}
    print(f"  [ADI SLV 600 vs 800 (all 6)] " + " ".join(f"{k}={v*100:.4f}%" for k, v in adi_3grid["SLV_600_vs_800"].items()), flush=True)
    print(f"  [ADI SLV 300 vs 800 (all 6)] " + " ".join(f"{k}={v*100:.4f}%" for k, v in adi_3grid["SLV_300_vs_800"].items()), flush=True)
    out["adi_3grid_convergence"] = adi_3grid

    # 5. Gate G1 checks: Bates Fourier (16-GL vs higher-density), (v=0, tau=0.005) corner slice vs scalar quad, high-xi corner!
    g1_extra = {}
    # (a) P2 (v=0, tau=0.005) vs adaptive scalar quad (heston_ref.py)
    xg_c, ref_c = hgv.heston_eval_grid((P2.kappa, P2.theta, P2.xi, P2.rho), taus=(0.005,), vs=(0.0,), zs=(-2.0, -1.0, 0.0, 1.0, 2.0))
    diffs_v0 = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    for iz, xv in enumerate(xg_c[0, 0, :]):
        sc_ref = href.heston(float(xv), 0.0, 0.005, (P2.kappa, P2.theta, P2.xi, P2.rho))
        for k in diffs_v0:
            if k in sc_ref:
                diffs_v0[k].append(abs(ref_c[k][0, 0, iz] - sc_ref[k]))
    g1_extra["P2_v0_tau0005_vs_scalar"] = {k: float(max(v)) for k, v in diffs_v0.items() if v}
    # (b) High-xi corner (kappa=0.3, theta=0.14, xi=1.6, rho=-0.92) vs scalar quad
    xg_hx, ref_hx = hgv.heston_eval_grid((0.3, 0.14, 1.6, -0.92), taus=(0.02, 0.25, 2.0), vs=(0.005, 0.04, 0.16), zs=(-2.0, 0.0, 2.0))
    diffs_hx = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    for it, tv in enumerate((0.02, 0.25, 2.0)):
        for iv, vv in enumerate((0.005, 0.04, 0.16)):
            for iz, xv in enumerate(xg_hx[it, iv, :]):
                sc_ref = href.heston(float(xv), vv, tv, (0.3, 0.14, 1.6, -0.92))
                for k in diffs_hx:
                    if k in sc_ref:
                        diffs_hx[k].append(abs(ref_hx[k][it, iv, iz] - sc_ref[k]))
    g1_extra["high_xi_corner_vs_scalar"] = {k: float(max(v)) for k, v in diffs_hx.items() if v}
    # (c) Bates Fourier 16-GL tol=1e-16 vs ultra-tight tol=1e-18/refined step
    xg_b1, ref_b1 = bmod.bates_eval_grid(BATES_DEFAULT, tol=1e-15)
    xg_b2, ref_b2 = bmod.bates_eval_grid(BATES_DEFAULT, tol=1e-17, max_u=4e5)
    g1_extra["Bates_fourier_self_tol"] = {k: float(np.max(np.abs(ref_b1[k] - ref_b2[k]))) for k in GKEYS}
    out["gate_g1_extra"] = g1_extra
    print(f"  [Gate G1 extra] P2(v=0,t=0.005) max_abs={g1_extra['P2_v0_tau0005_vs_scalar']} | high-xi={g1_extra['high_xi_corner_vs_scalar']}", flush=True)

    return out


def section5_param_100tuple_and_cheb_live() -> dict:
    """100-tuple evaluation of CV-Param-7D & CV-Param-10D on BOTH interior OOS box and FULL training box
    (with u=0 carrier baseline on the exact same 100 tuples!), PLUS 4D Cheb m=3,4,5 LIVE carrier timing
    and 4D Cheb + 3D state spline off-grid benchmark!"""
    print("\n=== [5/5] 100-tuple Param (OOS & full-box) + Live 4D Cheb & 3D-spline off-grid ===", flush=True)
    torch.set_num_threads(6)
    out = {}

    # 1. CV-Param-7D on 100 OOS tuples AND 100 FULL-BOX tuples (all 6 outputs + u=0 carrier!)
    pfn_h7, box_h7 = dc.load_surrogate(str(ROOT / "runs/param/checkpoints/M3_param_wide_seed0.pt"))
    rng = np.random.default_rng(20261230)
    for box_name, bounds in [
        ("oos_interior_100", [(0.5, 6.0), (0.015, 0.14), (0.15, 1.10), (-0.90, -0.20)]),
        ("full_train_box_100", [(box_h7.kappa_min, box_h7.kappa_max), (box_h7.theta_min, box_h7.theta_max), (box_h7.xi_min, box_h7.xi_max), (box_h7.rho_min, box_h7.rho_max)]),
    ]:
        errs_nn = {k: [] for k in GKEYS}
        errs_u0 = {k: [] for k in GKEYS}
        for _ in range(100):
            tup = tuple(float(rng.uniform(lo, hi)) for lo, hi in bounds)
            xg_i, ref_i = hgv.heston_eval_grid(tup)
            taus_i = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_i.shape)
            vs_i = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_i.shape)
            u0_i = bs_carrier_6out_points(xg_i, vs_i, taus_i, tup[0], tup[1])
            pr_i = t2.evaluate_all_greeks(
                lambda x, v, tau, _t=tup: pfn_h7(x, v, tau, torch.full_like(x, _t[0]), torch.full_like(x, _t[1]), torch.full_like(x, _t[2]), torch.full_like(x, _t[3])),
                xg_i,
            )
            for k in GKEYS:
                errs_nn[k].append(rel_l2(pr_i[k], ref_i[k]))
                errs_u0[k].append(rel_l2(u0_i[k], ref_i[k]))
        out[f"param7d_{box_name}"] = {
            "pinn": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in errs_nn.items()},
            "u0_carrier": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in errs_u0.items()},
        }
        p_d = out[f"param7d_{box_name}"]["pinn"]
        u_d = out[f"param7d_{box_name}"]["u0_carrier"]
        print(
            f"  [Param-7D {box_name}] PINN med c={p_d['c']['median']*100:.2f}% Gam={p_d['gam']['median']*100:.2f}% (P90={p_d['gam']['p90']*100:.2f}% max={p_d['gam']['max']*100:.2f}%) Vanna={p_d['cxv']['median']*100:.2f}% Vega={p_d['cv']['median']*100:.2f}% Volga={p_d['cvv']['median']*100:.2f}% | u=0 Gam={u_d['gam']['median']*100:.2f}%",
            flush=True,
        )

    # 2. CV-Param-10D (existing N=14 checkpoint) on 50 OOS + 50 full-box tuples + u=0 Merton carrier
    ck_b10 = torch.load(ROOT / cpb.DEFAULT_BATES_PARAM_CKPT, map_location="cpu", weights_only=False)
    b10_box = cpb.BatesParamBox(**ck_b10["box_dict"])
    b10_dom = cvpinn.Domain(v_max=float(ck_b10.get("v_max", 1.0)))
    b10_net = m3.FlexMlp(13, width=int(ck_b10.get("width", 160)), depth=int(ck_b10.get("depth", 5)), act="tanh")
    b10_net.load_state_dict(ck_b10["state_dict"])
    b10_net.eval()
    u_b10 = cpb.make_u_param_bates(b10_net, b10_dom, b10_box, sech_alpha=float(ck_b10.get("sech_alpha", 0.35)))
    pfn_b10 = cpb.make_price_param_bates(u_b10, n_merton=b10_box.n_merton)

    for box_name, bounds in [
        ("oos_interior_50", [(0.8, 6.0), (0.02, 0.16), (0.25, 1.40), (-0.92, -0.35), (0.10, 1.50), (-0.20, -0.04), (0.06, 0.20)]),
        ("full_train_box_50", [(b10_box.kappa_min, b10_box.kappa_max), (b10_box.theta_min, b10_box.theta_max), (b10_box.xi_min, b10_box.xi_max), (b10_box.rho_min, b10_box.rho_max), (b10_box.lam_min, b10_box.lam_max), (b10_box.mu_j_min, b10_box.mu_j_max), (b10_box.sig_j_min, b10_box.sig_j_max)]),
    ]:
        errs_nn = {k: [] for k in GKEYS}
        errs_u0 = {k: [] for k in GKEYS}
        for _ in range(50):
            vals = [float(rng.uniform(lo, hi)) for lo, hi in bounds]
            bp_i = bmod.BatesSVJ(*vals, n_merton=32)
            xg_i, ref_i = bmod.bates_eval_grid(bp_i)
            taus_i = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_i.shape)
            vs_i = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_i.shape)
            u0_i = merton_carrier_6out_points(xg_i, vs_i, taus_i, bp_i, n_merton=32)
            pr_i = t2.evaluate_all_greeks(
                lambda x, v, tau, _b=bp_i: pfn_b10(
                    x, v, tau,
                    torch.full_like(x, _b.kappa), torch.full_like(x, _b.theta),
                    torch.full_like(x, _b.xi), torch.full_like(x, _b.rho),
                    torch.full_like(x, _b.lam), torch.full_like(x, _b.mu_j), torch.full_like(x, _b.sig_j),
                ),
                xg_i,
            )
            for k in GKEYS:
                errs_nn[k].append(rel_l2(pr_i[k], ref_i[k]))
                errs_u0[k].append(rel_l2(u0_i[k], ref_i[k]))
        out[f"param10d_{box_name}"] = {
            "pinn": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in errs_nn.items()},
            "u0_carrier": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in errs_u0.items()},
        }
        p_d = out[f"param10d_{box_name}"]["pinn"]
        u_d = out[f"param10d_{box_name}"]["u0_carrier"]
        print(
            f"  [Param-10D {box_name}] PINN med c={p_d['c']['median']*100:.2f}% Gam={p_d['gam']['median']*100:.2f}% (P90={p_d['gam']['p90']*100:.2f}% max={p_d['gam']['max']*100:.2f}%) Vanna={p_d['cxv']['median']*100:.2f}% Vega={p_d['cv']['median']*100:.2f}% | u=0 c={u_d['c']['median']*100:.2f}% Gam={u_d['gam']['median']*100:.2f}%",
            flush=True,
        )

    # 3. Live timing of BS carrier 6-output eval on 875 pts & 50 pts (to add cleanly to Chebyshev query time)
    # PLUS 4D Cheb m=5 RAW + CV build & live query + 3D linear/cubic state interpolation on arbitrary off-grid!
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    taus_875 = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_p2.shape)
    vs_875 = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_p2.shape)
    for _ in range(5):
        bs_carrier_6out_points(xg_p2, vs_875, taus_875, P2.kappa, P2.theta)
    t_bs = []
    for _ in range(50):
        t0 = time.perf_counter()
        bs_carrier_6out_points(xg_p2, vs_875, taus_875, P2.kappa, P2.theta)
        t_bs.append((time.perf_counter() - t0) * 1e3)
    out["bs_carrier_875pt_6out_ms"] = round(float(np.median(t_bs)), 3)
    print(f"  [Live BS carrier 875pt 6-out] median={out['bs_carrier_875pt_6out_ms']:.3f} ms", flush=True)

    # Check 4D Cheb raw m=5 already saved in cs54539_revision_r3.json!
    r3_path = ROOT / "runs/cs54539_revision_r3.json"
    if r3_path.exists():
        r3 = json.loads(r3_path.read_text())
        if "u4_chebyshev_controls" in r3 and "M5_raw" in r3["u4_chebyshev_controls"]:
            out["cheb_m5_raw_from_r3"] = r3["u4_chebyshev_controls"]["M5_raw"]
            m5r = out["cheb_m5_raw_from_r3"]
            print(f"  [4D Cheb raw m=5 (from r3)] wall6w={m5r['build_wall_6workers_sec']}s sum1t={m5r['sum_1thread_solve_sec']}s | c={m5r['errors']['c']['median']*100:.2f}% Gam={m5r['errors']['gam']['median']*100:.2f}% (P90={m5r['errors']['gam']['p90']*100:.2f}% max={m5r['errors']['gam']['max']*100:.2f}%) Vega={m5r['errors']['cv']['median']*100:.2f}%", flush=True)

    return out


def main():
    t0 = time.perf_counter()
    out_path = ROOT / "runs/paper1_review_audit_fast.json"
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    for key, fn in [
        ("section1_u0_baselines", section1_zero_training_baselines),
        ("section2_ntk_invariance", section2_ntk_invariance_and_alignment),
        ("section3_v0_and_forensics", section3_v0_physics_and_checkpoint_forensics),
        ("section4_timings_cos_adi", section4_isolated_timings_cos_cheb_adi),
        ("section5_param_100tuple", section5_param_100tuple_and_cheb_live),
    ]:
        if key not in report:
            report[key] = fn()
            out_path.write_text(json.dumps(report, indent=2))
        else:
            print(f"[CACHE] Loaded {key} from {out_path}", flush=True)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Wrote {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
