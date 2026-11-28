"""cs54539_revisions.py - Comprehensive Revision Diagnostics & Strengthening Experiments for CSML Final Report.

Addresses referee critiques in CS5300_CV_BRAA without modifying any frozen `runs/*.json` or `runs/ref_grids/*.npz`:
  Phase 1 (Zero-training diagnostics, ~60-90s):
    - E1: Closed-form small-tau asymptotic limit overlay check for Fig. 1(b)
    - B2: Fresh off-grid test set (1,000 random pts), true corner evaluation (v in {0, 0.001}, tau in {0.005, 0.01}),
          fixed-strike moneyness slice, zeta-binned errors (zeta = v/(kappa*theta*tau)), per-slice errors,
          and wing true-Gamma magnitude audit (A6)
    - A5: Multi-batch (5 batches) & multi-M (M in {128, 256}) exact Gauss-Newton / NTK conditioning spread,
          separating B0 (PDE+term) vs B0 (PDE-only), hard constraint, carrier, and inverse-variance weighting
    - A3: Full 20-tuple OOS distributions (mean/median/P90/max) for 7D Heston & 10D Bates,
          plus empirical coarse 4D Chebyshev interpolation (M=3 -> 81 solves, M=4 -> 256 solves) on the same 20 tuples

  Phase 2 (Parallel multi-seed & mechanism training runs via deadlock-free subprocess pool):
    - A2/E5: Paired n=10 seeds (new seeds 3..9 merged with existing 0..2) for M3_sech_m, M3_corner_m, M3_rba_m,
             with paired differences, exact paired Wilcoxon signed-rank p-values, paired bootstrap 95% CIs,
             and measured L-BFGS function-evaluation counts
    - A6: Unconfounded matched 4x80 soft-arbitrage penalty arm (M3_arb_m, n=3)
    - B1: Unscaled v/tau ablation (M3_vtau_m, n=3), smoothed-intrinsic baseline (A0_smooth_m, n=3),
          and Corner+RBA arm (M3_corner_rba_m, n=3)
    - A9/E4: Feller-ratio sweep (F in {0.48, 1.00, 1.50} with kappa=1.5, xi=0.5, rho=-0.7 fixed; n=3 per new point)
             and eta evaluation on Feller-satisfied P1 (M3_sech_m vs M3_corner_m, n=3 each)
    - B8/E4/E7/A4: Single-precision float32 probe, within-arm training residual-vs-Gamma trajectory (Fig. 1c),
                   and far-field v_max=1.0 sensitivity run

Outputs:
  - runs/cs54539_revision_report.json
  - runs/cs54539_revisions/jobs/*.pkl (per-job cache)
"""

import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
from scipy.stats import wilcoxon
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_param_bates as cpb
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s

P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)

REV_DIR = os.path.join("runs", "cs54539_revisions")
JOB_DIR = os.path.join(REV_DIR, "jobs")
OUT_JSON = os.path.join("runs", "cs54539_revision_report.json")
P1_REPORT_JSON = os.path.join("runs", "paper1_jcp_pde_report.json")


# ==============================================================================
# Helpers: Exact Arbitrary-Point Fourier Oracle & Paired Statistics
# ==============================================================================

def heston_eval_points(p_tuple, x_arr, v_arr, tau_arr, tol=1e-14, max_u=3e5):
    """Exact vectorized Lewis-Albrecher Fourier evaluator at arbitrary (x, v, tau) points (supports v >= 0)."""
    kappa, theta, xi, rho = p_tuple
    x_arr = np.asarray(x_arr, dtype=np.float64)
    v_arr = np.asarray(v_arr, dtype=np.float64)
    tau_arr = np.asarray(tau_arr, dtype=np.float64)
    n = len(x_arr)
    out = {k: np.zeros(n, dtype=np.float64) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    # Group by unique tau values if few, else evaluate point-by-point in vectorized chunks by tau quantiles
    uniq_t, inv = np.unique(np.round(tau_arr, 12), return_inverse=True)
    if len(uniq_t) <= 64:
        groups = [(float(tv), np.where(inv == idx)[0]) for idx, tv in enumerate(uniq_t)]
    else:
        # Arbitrary continuous tau: evaluate directly per point? Vectorize in chunks of 64 points with shared u-grid!
        groups = [(None, np.arange(i0, min(i0 + 64, n))) for i0 in range(0, n, 64)]

    for tv, idxs in groups:
        xs = x_arr[idxs]
        vs = v_arr[idxs]
        ts = tau_arr[idxs]
        v_min = float(np.min(vs))
        t_min = float(np.min(ts))
        wide = min(2.0, math.pi / (2.0 * max(float(np.max(np.abs(xs))), 1e-3)))
        p_near = min(0.5, wide)
        n_near = int(math.ceil(4.0 / p_near))
        sums = np.zeros((6, len(idxs)), dtype=np.float64)
        u_cursor, first = 0.0, True
        while u_cursor < max_u:
            if first:
                first = False
                starts = np.arange(n_near) * p_near
                widths = np.full(n_near, p_near)
                u_cursor = n_near * p_near
            else:
                starts = u_cursor + np.arange(64) * wide
                widths = np.full(64, wide)
                u_cursor += 64 * wide
            u_nodes = (starts[:, None] + 0.5 * widths[:, None] * (hgv.GLX[None, :] + 1.0)).ravel()
            w_nodes = (0.5 * widths[:, None] * hgv.GLW[None, :]).ravel()
            z_cf = u_nodes - 0.5j
            a = kappa - 1j * rho * xi * z_cf
            d = np.sqrt(a * a + (xi * xi) * (z_cf * z_cf + 1j * z_cf))
            g = (a - d) / (a + d)

            # Broadcast (U, M)
            e = np.exp(-d[:, None] * ts[None, :])
            big_b = ((a - d) / (xi * xi))[:, None] * (1.0 - e) / (1.0 - g[:, None] * e)
            big_a = (kappa * theta / (xi * xi)) * (
                (a - d)[:, None] * ts[None, :] - 2.0 * np.log((1.0 - g[:, None] * e) / (1.0 - g[:, None]))
            )
            env = np.abs(np.exp(big_a + big_b * vs[None, :])) * (1.0 + np.abs(big_b)) ** 2
            phi = np.exp(big_a + big_b * vs[None, :] + 1j * u_nodes[:, None] * xs[None, :])
            den = (u_nodes * u_nodes + 0.25)[:, None]
            f = (0.5 + 1j * u_nodes)[:, None]
            w_arr = w_nodes[:, None]

            sums[0] += np.sum(w_arr * (phi / den).real, axis=0)
            sums[1] += np.sum(w_arr * (f * phi / den).real, axis=0)
            sums[2] += np.sum(w_arr * phi.real, axis=0)
            sums[3] += np.sum(w_arr * (big_b * phi / den).real, axis=0)
            sums[4] += np.sum(w_arr * (f * big_b * phi / den).real, axis=0)
            sums[5] += np.sum(w_arr * (big_b * big_b * phi / den).real, axis=0)

            if len(starts) >= 3 and np.max(env[-48:, :]) < tol:
                break

        pref, ex = np.exp(0.5 * xs) / math.pi, np.exp(xs)
        out["c"][idxs] = ex - pref * sums[0]
        out["cx"][idxs] = ex - pref * sums[1]
        out["gam"][idxs] = pref * sums[2]
        out["cv"][idxs] = -pref * sums[3]
        out["cxv"][idxs] = -pref * sums[4]
        out["cvv"][idxs] = -pref * sums[5]
    return out


def eval_price_fn_points(price_fn, x_arr, v_arr, tau_arr):
    x = torch.tensor(x_arr, dtype=torch.float64, requires_grad=True)
    v = torch.tensor(v_arr, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(tau_arr, dtype=torch.float64, requires_grad=True)
    c = price_fn(x, v, tau)
    c_x, c_v, c_tau = torch.autograd.grad(
        c, (x, v, tau), torch.ones_like(c), create_graph=True, retain_graph=True, allow_unused=True
    )
    c_x = torch.zeros_like(x) if c_x is None else c_x
    c_v = torch.zeros_like(v) if c_v is None else c_v
    c_tau = torch.zeros_like(tau) if c_tau is None else c_tau
    c_xx, c_xv = torch.autograd.grad(c_x, (x, v), torch.ones_like(c_x), create_graph=False, retain_graph=True, allow_unused=True)
    c_xx = torch.zeros_like(x) if c_xx is None else c_xx
    c_xv = torch.zeros_like(v) if c_xv is None else c_xv
    c_vv = torch.autograd.grad(c_v, v, torch.ones_like(c_v), create_graph=False, allow_unused=True)[0]
    c_vv = torch.zeros_like(v) if c_vv is None else c_vv
    gam = c_xx - c_x
    return {
        k: t.detach().cpu().numpy()
        for k, t in (("c", c), ("cx", c_x), ("gam", gam), ("cv", c_v), ("cxv", c_xv), ("cvv", c_vv), ("ctau", c_tau))
    }


def rel_rmse(pred, ref):
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-30))


def paired_stats(vals_a, vals_b, n_boot=10000, seed=12345):
    """Computes paired diff (a - b), mean/median/IQR, bootstrap 95% CI, and two-sided Wilcoxon p-value."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Ratio of means bootstrap CI (a / b)
    boot_a = a[idx].mean(axis=1)
    boot_b = b[idx].mean(axis=1)
    ratios = boot_a / np.maximum(boot_b, 1e-30)
    r_lo, r_hi = np.percentile(ratios, [2.5, 97.5])
    try:
        w_stat, w_p = wilcoxon(a, b, alternative="two-sided", method="exact")
    except Exception:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "n": int(n),
        "mean_diff": float(diff.mean()),
        "sd_diff": float(diff.std(ddof=1)) if n > 1 else 0.0,
        "median_diff": float(np.median(diff)),
        "boot95_mean_diff": [float(ci_lo), float(ci_hi)],
        "mean_ratio_a_over_b": float(a.mean() / max(b.mean(), 1e-30)),
        "boot95_ratio": [float(r_lo), float(r_hi)],
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p_exact": float(w_p),
        "wins_a_lt_b": int(np.sum(a < b)),
    }


def load_matched_ckpt(arm, seed=0):
    """Loads saved matched 4x80 checkpoint from runs/paper1_extra/."""
    dom = cvpinn.Domain(v_max=0.5)
    p = P2
    ck_path = os.path.join("runs", "paper1_extra", f"matched_{arm}_seed{seed}.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    use_corner = (arm == "M3_corner_m")
    use_ff_mod = (arm == "M3_ff_mod_m")
    if arm == "B0_rar80":
        net = m3.FlexMlp(3, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        return lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))
    if arm == "A0_intr_rar80":
        net = m3.FlexMlp(3, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        return lambda x, v, tau: torch.relu(torch.exp(x) - 1.0) + tau * net(cvpinn.base_features(x, v, tau, dom))
    n_in = 7 if use_corner else 6
    if use_ff_mod:
        net = p1s.FourierModifiedMlp(n_in, n_ff=16, width=60, depth=4, seed=seed)
    else:
        net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
    net.load_state_dict(ck["state_dict"])

    def u(x, v, tau):
        feats = t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
        if use_corner:
            feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
        w_raw = cvpinn.total_variance(v, tau, p, "expected")
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
        return tau * env * net(feats)

    return cvpinn.make_price(u, p, "expected")


def load_extra_corner80(seed=0):
    dom = cvpinn.Domain(v_max=0.5)
    p = P2
    ck = torch.load(os.path.join("runs", "paper1_extra", f"M3_corner_80_P2_seed{seed}.pt"), map_location="cpu", weights_only=False)
    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
    net.load_state_dict(ck["state_dict"])

    def u(x, v, tau):
        feats = t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
        feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
        w_raw = cvpinn.total_variance(v, tau, p, "expected")
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
        return tau * env * net(feats)

    return cvpinn.make_price(u, p, "expected")


# ==============================================================================
# Build Fresh Test Suites (Off-Grid, True Corner, Fixed-Strike)
# ==============================================================================

def build_test_suites_p2():
    """Builds and caches exact Fourier ground truth for 3 fresh P2 test suites."""
    os.makedirs(REV_DIR, exist_ok=True)
    cache_f = os.path.join(REV_DIR, "p2_fresh_test_suites.pkl")
    if os.path.exists(cache_f):
        with open(cache_f, "rb") as f:
            return pickle.load(f)

    p_tup = (P2.kappa, P2.theta, P2.xi, P2.rho)
    rng = np.random.default_rng(20261128)

    # 1. Fresh Off-Grid Test Set (1,000 random points: off-grid tau, v, z)
    n_off = 1000
    t_off = np.exp(rng.uniform(np.log(0.02), np.log(2.0), size=n_off))
    v_off = np.exp(rng.uniform(np.log(0.005), np.log(0.16), size=n_off))
    z_off = rng.uniform(-3.0, 3.0, size=n_off)
    w_off = hgv.w_exp_stable(v_off, t_off, P2.kappa, P2.theta)
    x_off = z_off * np.sqrt(w_off)
    ref_off = heston_eval_points(p_tup, x_off, v_off, t_off)

    # 2. True Corner Test Grid: tau in {0.005, 0.01, 0.02, 0.05}, v in {0.0, 0.001, 0.002, 0.005, 0.01, 0.04}, 25 z in [-3, 3]
    c_taus = (0.005, 0.01, 0.02, 0.05)
    c_vs = (0.0, 0.001, 0.002, 0.005, 0.01, 0.04)
    c_zs = np.linspace(-3.0, 3.0, 25)
    xc_grid, ref_corner_grid = hgv.heston_eval_grid(p_tup, taus=c_taus, vs=c_vs, zs=c_zs)
    tc_arr = np.broadcast_to(np.asarray(c_taus)[:, None, None], xc_grid.shape).ravel()
    vc_arr = np.broadcast_to(np.asarray(c_vs)[None, :, None], xc_grid.shape).ravel()
    xc_arr = xc_grid.ravel()
    ref_corner = {k: v.ravel() for k, v in ref_corner_grid.items()}
    zeta_c = vc_arr / (P2.kappa * P2.theta * tc_arr)

    # 3. Fixed-Strike Slice: x in [-0.30, 0.30] (25 pts), tau in {0.05, 0.25, 1.0}, v in {0.01, 0.04}
    fs_taus = np.array([0.05, 0.25, 1.0])
    fs_vs = np.array([0.01, 0.04])
    fs_xs = np.linspace(-0.30, 0.30, 25)
    tt_fs, vv_fs, xx_fs = np.meshgrid(fs_taus, fs_vs, fs_xs, indexing="ij")
    ref_fs = heston_eval_points(p_tup, xx_fs.ravel(), vv_fs.ravel(), tt_fs.ravel())

    suites = {
        "offgrid": {"x": x_off, "v": v_off, "tau": t_off, "z": z_off, "ref": ref_off},
        "corner": {
            "x": xc_arr, "v": vc_arr, "tau": tc_arr, "zeta": zeta_c,
            "taus": c_taus, "vs": c_vs, "zs": c_zs.tolist(), "ref": ref_corner,
        },
        "fixed_strike": {
            "x": xx_fs.ravel(), "v": vv_fs.ravel(), "tau": tt_fs.ravel(),
            "taus": fs_taus.tolist(), "vs": fs_vs.tolist(), "xs": fs_xs.tolist(), "ref": ref_fs,
        },
    }
    with open(cache_f, "wb") as f:
        pickle.dump(suites, f)
    return suites


def score_on_fresh_suites(price_fn, suites):
    out = {}
    for sname in ("offgrid", "corner", "fixed_strike"):
        s = suites[sname]
        pred = eval_price_fn_points(price_fn, s["x"], s["v"], s["tau"])
        res = {k: rel_rmse(pred[k], s["ref"][k]) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
        if sname == "corner":
            zeta = s["zeta"]
            # Binned by zeta = v/(kappa*theta*tau)
            bins = [
                ("v=0", s["v"] == 0.0),
                ("zeta_0_0.5", (s["v"] > 0.0) & (zeta < 0.5)),
                ("zeta_0.5_2", (zeta >= 0.5) & (zeta < 2.0)),
                ("zeta_2_10", (zeta >= 2.0) & (zeta < 10.0)),
                ("zeta_ge_10", zeta >= 10.0),
            ]
            res["zeta_bins"] = {}
            for bname, mask in bins:
                if np.any(mask):
                    res["zeta_bins"][bname] = {
                        "n": int(mask.sum()),
                        "gam": rel_rmse(pred["gam"][mask], s["ref"]["gam"][mask]),
                        "cxv": rel_rmse(pred["cxv"][mask], s["ref"]["cxv"][mask]),
                        "c": rel_rmse(pred["c"][mask], s["ref"]["c"][mask]),
                    }
        out[sname] = res
    return out


# ==============================================================================
# Phase 1: Zero-Training Diagnostics
# ==============================================================================

def run_phase1():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    print("[Phase 1] Running zero-training diagnostics (E1, B2 fresh/corner/slice, A5 multi-batch NTK, A3 OOS+Chebyshev)...", flush=True)

    # 0. Hardware & versions
    hw = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    try:
        hw["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        hw["cores"] = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"]).decode().strip())
        hw["ram_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()) / (1024 ** 3), 1)
    except Exception:
        pass
    print("  [HW]", hw, flush=True)

    # 1. E1: Closed-form small-tau asymptotic limit check at v=0.04 on P2
    pfn_sech80, _, _ = p1s.load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", 0)
    zs_e1 = np.linspace(-3.5, 3.5, 161)
    v_fix = 0.04
    phi_z = np.exp(-0.5 * zs_e1 ** 2) / math.sqrt(2.0 * math.pi)
    # Leading small-tau limit of u/tau: let's check both signs against exact Fourier!
    # PDE: L[u] = F_exp, at leading order u_tau - (v/2) u_xx = rho*xi*v*tau * (-z*phi(z) / (2*v*tau)) = -(rho*xi/2) z phi(z)
    # Wait: if u = tau * f(z) with z = x / sqrt(v*tau), then u_tau = f(z) - (z/2) f'(z), and (v/2) u_xx = (1/2) f''(z).
    # For f(z) = A * z * phi(z): f'(z) = A(1 - z^2)phi(z), f''(z) = A(-3z + z^3)phi(z).
    # Then f(z) - (z/2) f'(z) - (1/2) f''(z) = A [z - (z - z^3)/2 - (-3z + z^3)/2] phi(z) = A [2z] phi(z)!
    # Setting 2 A z phi(z) = -(rho*xi/2) z phi(z) => A = -rho*xi / 4!
    # For P2 (rho=-0.7, xi=0.5): A = +0.0875, peak at z=1 is 0.0875 * phi(1) = 0.02117!
    f_asymp = (-P2.rho * P2.xi / 4.0) * zs_e1 * phi_z
    e1_res = {"v_fix": v_fix, "coeff_minus_rho_xi_over_4": float(-P2.rho * P2.xi / 4.0), "zs": zs_e1.tolist(), "f_asymp": f_asymp.tolist(), "taus": {}}
    for tau_v in (0.08, 0.02, 0.005):
        w_v = float(hgv.w_exp_stable(v_fix, tau_v, P2.kappa, P2.theta))
        x_np = zs_e1 * math.sqrt(w_v)
        x_t = torch.tensor(x_np, dtype=torch.float64)
        v_t = torch.full_like(x_t, v_fix)
        t_t = torch.full_like(x_t, tau_v)
        with torch.no_grad():
            bs_np = cvpinn.bs_call(x_t, torch.full_like(x_t, w_v)).numpy()
            u_pinn = pfn_sech80(x_t, v_t, t_t).numpy() - bs_np
        ref_e1 = heston_eval_points((P2.kappa, P2.theta, P2.xi, P2.rho), x_np, np.full_like(x_np, v_fix), np.full_like(x_np, tau_v))
        u_exact = ref_e1["c"] - bs_np
        max_dev_pinn_asymp = float(np.max(np.abs(u_pinn / tau_v - f_asymp)))
        max_dev_exact_asymp = float(np.max(np.abs(u_exact / tau_v - f_asymp)))
        max_dev_pinn_exact = float(np.max(np.abs(u_pinn / tau_v - u_exact / tau_v)))
        e1_res["taus"][str(tau_v)] = {
            "u_pinn_over_tau": (u_pinn / tau_v).tolist(),
            "u_exact_over_tau": (u_exact / tau_v).tolist(),
            "max_abs_pinn_vs_asymp": max_dev_pinn_asymp,
            "max_abs_exact_vs_asymp": max_dev_exact_asymp,
            "max_abs_pinn_vs_exact": max_dev_pinn_exact,
        }
        print(f"  [E1 tau={tau_v}] max|u_PINN/tau - f_lim|={max_dev_pinn_asymp:.4e}, max|u_exact/tau - f_lim|={max_dev_exact_asymp:.4e}, max|PINN - exact|/tau={max_dev_pinn_exact:.4e}", flush=True)

    # 2. B2 Fresh Test Suites + Wing True-Gamma Range (A6) + Per-Slice Errors
    suites = build_test_suites_p2()
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    # Wing mask (|z| > 2 -> indices 0..3 and 21..24, 280 nodes)
    wing_mask = np.zeros(25, dtype=bool)
    wing_mask[:4] = True
    wing_mask[21:] = True
    wing_gam_true = ref_p2["gam"][:, :, wing_mask]
    wing_c_tv = ref_p2["c"][:, :, wing_mask] - np.maximum(np.exp(xg_p2[:, :, wing_mask]) - 1.0, 0.0)
    wing_audit = {
        "n_wing_nodes": int(wing_gam_true.size),
        "true_gam_min": float(wing_gam_true.min()),
        "true_gam_median": float(np.median(wing_gam_true)),
        "true_gam_max": float(wing_gam_true.max()),
        "true_time_value_min": float(wing_c_tv.min()),
        "true_time_value_median": float(np.median(wing_c_tv)),
        "true_time_value_max": float(wing_c_tv.max()),
    }
    print(f"  [A6 Wing True Gamma] min={wing_audit['true_gam_min']:.4f}, median={wing_audit['true_gam_median']:.4f}, max={wing_audit['true_gam_max']:.4f}", flush=True)

    # Evaluate saved checkpoints on fresh suites + per-slice on 875-pt grid
    ckpt_evals = {}
    ckpt_list = [
        ("B0_rar80_s0", load_matched_ckpt("B0_rar80", 0)),
        ("M3_sech_m_s0", load_matched_ckpt("M3_sech_m", 0)),
        ("M3_corner_m_s0", load_matched_ckpt("M3_corner_m", 0)),
        ("M3_rba_m_s0", load_matched_ckpt("M3_rba_m", 0)),
        ("M3_sech_80_s0", p1s.load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", 0)[0]),
        ("M3_sech_80_s1", p1s.load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", 1)[0]),
        ("M3_sech_80_s2", p1s.load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", 2)[0]),
        ("M3_corner_80_s0", load_extra_corner80(0)),
        ("M3_corner_80_s1", load_extra_corner80(1)),
        ("M3_corner_80_s2", load_extra_corner80(2)),
    ]
    for name, pfn in ckpt_list:
        fr = score_on_fresh_suites(pfn, suites)
        # Per-tau and per-v slices on 875-pt grid
        pred_875 = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)
        by_tau = {str(hgv.EVAL_TAUS[it]): rel_rmse(pred_875["gam"][it], ref_p2["gam"][it]) for it in range(len(hgv.EVAL_TAUS))}
        by_v = {str(hgv.EVAL_VS[iv]): rel_rmse(pred_875["gam"][:, iv, :], ref_p2["gam"][:, iv, :]) for iv in range(len(hgv.EVAL_VS))}
        fr["slice_875_gam_by_tau"] = by_tau
        fr["slice_875_gam_by_v"] = by_v
        ckpt_evals[name] = fr
        print(
            f"  [B2 {name:<16s}] offgrid_G={fr['offgrid']['gam']*100:.2f}%, corner_G={fr['corner']['gam']*100:.2f}% "
            f"(v=0: {fr['corner']['zeta_bins']['v=0']['gam']*100:.2f}%, z[0.5,2]: {fr['corner']['zeta_bins']['zeta_0.5_2']['gam']*100:.2f}%), "
            f"fixedK_G={fr['fixed_strike']['gam']*100:.2f}%",
            flush=True,
        )

    # 3. A5: Multi-Batch (5 batches) & Multi-M (M in {128, 256}) Exact NTK Conditioning Spread
    print("  [A5] Computing multi-batch & multi-M exact NTK spectra...", flush=True)
    torch.set_num_threads(2)
    dom = cvpinn.Domain(v_max=0.5)
    dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)
    ntk_spread = {}
    for m_pts in (128, 256):
        n_int = m_pts - (m_pts // 16)
        n_bdy = m_pts // 16
        n_term = m_pts // 8  # 16 or 32
        arm_specs = ["B0_full", "B0_pde_only", "A0_intr", "A1_spot", "M1_exp", "M3_sech_unwt", "M3_sech_lw"]
        per_arm = {a: [] for a in arm_specs}
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + m_pts)
            x, v, tau = t2.sample_stratified_z(n_int, n_bdy, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            v_a1 = torch.clamp(v, min=1e-3)
            x0, v0, _ = cvpinn.sample_with_vmin(n_term, 0, dom, gen)
            t0_t = torch.zeros_like(x0)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            for a_name in arm_specs:
                torch.manual_seed(0)
                if a_name == "B0_full":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: torch.cat([cvpinn.operator(cf, x, v, tau, P2), 10.0 * (cf(x0, v0, t0_t) - payoff(x0))])
                elif a_name == "B0_pde_only":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "A0_intr":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: payoff(a) + c * net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "A1_spot":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom_a1, "spot", use_z=True)
                    src = cvpinn.source(x, v_a1, tau, P2, "spot").detach()
                    rfn = lambda: cvpinn.operator(u, x, v_a1, tau, P2) - src
                elif a_name == "M1_exp":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom, "expected", use_z=True)
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src
                elif a_name == "M3_sech_unwt":
                    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
                    u = m3._make_m3_u(net, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src
                elif a_name == "M3_sech_lw":
                    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
                    u = m3._make_m3_u(net, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    rfn = lambda: rw * (cvpinn.operator(u, x, v, tau, P2) - src)
                sp = p1s._compute_ntk_spectrum(net, rfn, m_pts)
                per_arm[a_name].append(sp)
        ntk_spread[f"M{m_pts}"] = {}
        for a_name, sps in per_arm.items():
            k50s = [s["kappa_1_50"] for s in sps]
            k100s = [s["kappa_1_100"] for s in sps]
            rms_s = [s["res_rms"] for s in sps]
            er_s = [s["eff_rank"] for s in sps]
            ntk_spread[f"M{m_pts}"][a_name] = {
                "n_rows": sps[0]["n_pts"],
                "res_rms_mean": float(np.mean(rms_s)), "res_rms_sd": float(np.std(rms_s, ddof=1)),
                "kappa_1_50_median": float(np.median(k50s)), "kappa_1_50_min": float(np.min(k50s)), "kappa_1_50_max": float(np.max(k50s)),
                "kappa_1_100_median": float(np.median(k100s)), "kappa_1_100_min": float(np.min(k100s)), "kappa_1_100_max": float(np.max(k100s)),
                "eff_rank_mean": float(np.mean(er_s)), "eff_rank_sd": float(np.std(er_s, ddof=1)),
                "norm_eigs_mean_100": np.mean([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
                "norm_eigs_min_100": np.min([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
                "norm_eigs_max_100": np.max([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
            }
            d_m = ntk_spread[f"M{m_pts}"][a_name]
            print(f"    [NTK M={m_pts} {a_name:<12s}] rows={d_m['n_rows']}, res={d_m['res_rms_mean']:.2e}, k50_med={d_m['kappa_1_50_median']:.2e} [{d_m['kappa_1_50_min']:.1e},{d_m['kappa_1_50_max']:.1e}], k100_med={d_m['kappa_1_100_median']:.2e}, er={d_m['eff_rank_mean']:.2f}", flush=True)

    # 4. A3: Full OOS stats (mean/median/P90/max) for 7D Heston & 10D Bates + Empirical 4D Coarse Chebyshev (M=3, M=4)
    print("  [A3] Auditing 20-tuple OOS distributions + empirical 4D Chebyshev (M=3, M=4) on affine Heston...", flush=True)
    torch.set_num_threads(6)
    rng = np.random.default_rng(2026)
    pfn_h7, box_h7 = dc.load_surrogate(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"))
    h7_tuples = []
    h7_errs = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    h7_refs = []
    for _ in range(20):
        kap = float(rng.uniform(0.5, 6.0))
        tht = float(rng.uniform(0.015, 0.14))
        xi = float(rng.uniform(0.15, 1.10))
        rho = float(rng.uniform(-0.90, -0.20))
        h7_tuples.append((kap, tht, xi, rho))
        xg_i, ref_i = hgv.heston_eval_grid((kap, tht, xi, rho))
        h7_refs.append((xg_i, ref_i))
        pred_i = t2.evaluate_all_greeks(
            lambda x, v, tau, kp=kap, th=tht, xi_=xi, rh=rho: pfn_h7(
                x, v, tau, torch.full_like(x, kp), torch.full_like(x, th), torch.full_like(x, xi_), torch.full_like(x, rh)
            ),
            xg_i,
        )
        sc_i = t2.score_all_six_buckets(pred_i, ref_i)
        for k in h7_errs:
            h7_errs[k].append(sc_i["overall"][k]["rel_rmse"])

    # 10D Bates (exact same rng continuation as Stage 5!)
    ck_b10 = torch.load(cpb.DEFAULT_BATES_PARAM_CKPT, map_location="cpu", weights_only=False)
    with open(cpb.DEFAULT_BATES_PARAM_JSON) as f:
        j_b10 = json.load(f)
    b10_box = cpb.BatesParamBox(**ck_b10["box_dict"]) if "box_dict" in ck_b10 else cpb.BatesParamBox(**j_b10["box"])
    b10_dom = cvpinn.Domain(v_max=float(ck_b10.get("v_max", j_b10.get("v_max", 1.0))))
    b10_net = m3.FlexMlp(13, width=int(ck_b10.get("width", j_b10.get("width", 160))), depth=int(ck_b10.get("depth", j_b10.get("depth", 5))), act="tanh")
    b10_net.load_state_dict(ck_b10["state_dict"])
    b10_net.eval()
    for pr in b10_net.parameters():
        pr.requires_grad_(False)
    u_b10 = cpb.make_u_param_bates(b10_net, b10_dom, b10_box, sech_alpha=float(ck_b10.get("sech_alpha", 0.35)))
    pfn_b10 = cpb.make_price_param_bates(u_b10, n_merton=b10_box.n_merton)
    b10_errs = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    for _ in range(20):
        bp_i = bmod.BatesSVJ(
            kappa=float(rng.uniform(0.8, 6.0)),
            theta=float(rng.uniform(0.02, 0.16)),
            xi=float(rng.uniform(0.25, 1.40)),
            rho=float(rng.uniform(-0.92, -0.35)),
            lam=float(rng.uniform(0.10, 1.50)),
            mu_j=float(rng.uniform(-0.20, -0.04)),
            sig_j=float(rng.uniform(0.06, 0.20)),
            n_merton=32,
        )
        xg_i, ref_i = bmod.bates_eval_grid(bp_i)
        pred_i = t2.evaluate_all_greeks(
            lambda x, v, tau, bp_=bp_i: pfn_b10(
                x, v, tau,
                torch.full_like(x, bp_.kappa), torch.full_like(x, bp_.theta),
                torch.full_like(x, bp_.xi), torch.full_like(x, bp_.rho),
                torch.full_like(x, bp_.lam), torch.full_like(x, bp_.mu_j), torch.full_like(x, bp_.sig_j),
            ),
            xg_i,
        )
        sc_i = t2.score_all_six_buckets(pred_i, ref_i)
        for k in b10_errs:
            b10_errs[k].append(sc_i["overall"][k]["rel_rmse"])

    def _dist_summary(ed):
        return {
            k: {
                "mean": float(np.mean(v)),
                "median": float(np.median(v)),
                "p90": float(np.percentile(v, 90)),
                "max": float(np.max(v)),
                "min": float(np.min(v)),
            }
            for k, v in ed.items()
        }

    h7_summary = _dist_summary(h7_errs)
    b10_summary = _dist_summary(b10_errs)
    print(f"    [7D Heston OOS 20] Gam med={h7_summary['gam']['median']*100:.2f}%, mean={h7_summary['gam']['mean']*100:.2f}%, P90={h7_summary['gam']['p90']*100:.2f}%, max={h7_summary['gam']['max']*100:.2f}%", flush=True)
    print(f"    [10D Bates OOS 20] Gam med={b10_summary['gam']['median']*100:.2f}%, mean={b10_summary['gam']['mean']*100:.2f}%, P90={b10_summary['gam']['p90']*100:.2f}%, max={b10_summary['gam']['max']*100:.2f}%", flush=True)

    # Empirical 4D Chebyshev interpolation (Gaß et al. 2018) on the test box [0.5,6] x [0.015,0.14] x [0.15,1.10] x [-0.90,-0.20]
    # Note: we interpolate Gamma(tau, v, z) in self-similar z-coordinates across the 4 parameter axes (fair & favorable to Chebyshev!).
    cheb_bounds = [(0.5, 6.0), (0.015, 0.14), (0.15, 1.10), (-0.90, -0.20)]
    cheb_results = {}
    for m_nodes in (3, 4):
        t_cb0 = time.perf_counter()
        # Chebyshev-Lobatto (or first-kind) nodes in [-1, 1]
        k_idx = np.arange(m_nodes)
        s_nodes = np.cos((2 * k_idx + 1) * math.pi / (2 * m_nodes))  # first-kind Chebyshev roots
        axes_vals = [0.5 * (lo + hi) + 0.5 * (hi - lo) * s_nodes for lo, hi in cheb_bounds]
        # Evaluate 875-pt Fourier grids at all m_nodes^4 parameter combinations
        tensor_c = np.zeros((m_nodes, m_nodes, m_nodes, m_nodes, 7, 5, 25), dtype=np.float64)
        tensor_g = np.zeros((m_nodes, m_nodes, m_nodes, m_nodes, 7, 5, 25), dtype=np.float64)
        for i0, kp in enumerate(axes_vals[0]):
            for i1, th in enumerate(axes_vals[1]):
                for i2, xi_ in enumerate(axes_vals[2]):
                    for i3, rh in enumerate(axes_vals[3]):
                        _, rf = hgv.heston_eval_grid((float(kp), float(th), float(xi_), float(rh)))
                        tensor_c[i0, i1, i2, i3] = rf["c"]
                        tensor_g[i0, i1, i2, i3] = rf["gam"]
        build_fourier_sec = time.perf_counter() - t_cb0
        # Barycentric / Lagrange basis weights at Chebyshev first-kind nodes
        # Evaluate on the same 20 OOS tuples
        def _lagrange_w(s_pts, s_eval):
            w = np.ones(len(s_pts), dtype=np.float64)
            for j in range(len(s_pts)):
                for m in range(len(s_pts)):
                    if m != j:
                        w[j] *= (s_eval - s_pts[m]) / (s_pts[j] - s_pts[m])
            return w

        c_errs_cb, g_errs_cb = [], []
        t_q0 = time.perf_counter()
        for idx_t, (kp, th, xi_, rh) in enumerate(h7_tuples):
            vals = (kp, th, xi_, rh)
            ws = [
                _lagrange_w(s_nodes, 2.0 * (val - lo) / (hi - lo) - 1.0)
                for val, (lo, hi) in zip(vals, cheb_bounds)
            ]
            pred_c = np.einsum("a,b,c,d,abcdijk->ijk", ws[0], ws[1], ws[2], ws[3], tensor_c)
            pred_g = np.einsum("a,b,c,d,abcdijk->ijk", ws[0], ws[1], ws[2], ws[3], tensor_g)
            _, ref_i = h7_refs[idx_t]
            c_errs_cb.append(rel_rmse(pred_c, ref_i["c"]))
            g_errs_cb.append(rel_rmse(pred_g, ref_i["gam"]))
        q_ms = (time.perf_counter() - t_q0) * 1e3 / 20.0
        cheb_results[f"M{m_nodes}"] = {
            "n_solves": int(m_nodes ** 4),
            "build_fourier_sec": round(build_fourier_sec, 2),
            "equiv_adi_build_sec_at_35.9s": round((m_nodes ** 4) * 35.9, 1),
            "query_ms": round(q_ms, 3),
            "c_rel": {"median": float(np.median(c_errs_cb)), "mean": float(np.mean(c_errs_cb)), "p90": float(np.percentile(c_errs_cb, 90)), "max": float(np.max(c_errs_cb))},
            "gam_rel": {"median": float(np.median(g_errs_cb)), "mean": float(np.mean(g_errs_cb)), "p90": float(np.percentile(g_errs_cb, 90)), "max": float(np.max(g_errs_cb))},
        }
        r_cb = cheb_results[f"M{m_nodes}"]
        print(
            f"    [4D Cheb M={m_nodes} ({r_cb['n_solves']} solves, Fourier {r_cb['build_fourier_sec']:.1f}s / ADI {r_cb['equiv_adi_build_sec_at_35.9s']:.0f}s)] "
            f"Gam med={r_cb['gam_rel']['median']*100:.2f}%, mean={r_cb['gam_rel']['mean']*100:.2f}%, max={r_cb['gam_rel']['max']*100:.2f}%",
            flush=True,
        )

    out = {
        "hardware": hw,
        "e1_small_tau_asymp": e1_res,
        "a6_wing_true_gamma": wing_audit,
        "b2_fresh_checkpoint_evals": ckpt_evals,
        "a5_ntk_multibatch": ntk_spread,
        "a3_oos_distributions": {
            "heston_7d": h7_summary,
            "bates_10d": b10_summary,
            "heston_7d_train_box": vars(box_h7),
            "heston_7d_oos_box": {"kappa": [0.5, 6.0], "theta": [0.015, 0.14], "xi": [0.15, 1.10], "rho": [-0.90, -0.20]},
            "bates_10d_train_box": vars(b10_box),
            "bates_10d_oos_box": {"kappa": [0.8, 6.0], "theta": [0.02, 0.16], "xi": [0.25, 1.40], "rho": [-0.92, -0.35], "lam": [0.10, 1.50], "mu_j": [-0.20, -0.04], "sig_j": [0.06, 0.20]},
            "chebyshev_4d_heston": cheb_results,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(REV_DIR, exist_ok=True)
    with open(os.path.join(REV_DIR, "phase1.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Phase 1] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Phase 2: Worker for Multi-Seed & Mechanism Training Runs
# ==============================================================================

def _run_training_job(job):
    """Single deadlock-free worker executing any matched-budget training arm with full eval & L-BFGS eval logging."""
    job_key = job["job_key"]
    os.makedirs(JOB_DIR, exist_ok=True)
    jcache = os.path.join(JOB_DIR, f"{job_key}.pkl")
    if os.path.exists(jcache):
        with open(jcache, "rb") as f:
            return pickle.load(f)

    use_fp32 = job.get("dtype", "float64") == "float32"
    dtype = torch.float32 if use_fp32 else torch.float64
    torch.set_default_dtype(dtype)
    torch.set_num_threads(2)

    arm = job["arm"]
    seed = int(job["seed"])
    p_tup = tuple(job["heston_params"])  # (kappa, theta, xi, rho)
    p = cvpinn.Heston(*p_tup)
    v_max = float(job.get("v_max", 0.5))
    dom = cvpinn.Domain(v_max=v_max)
    adam_steps = int(job.get("adam_steps", 1200))
    lbfgs_rounds = int(job.get("lbfgs_rounds", 2))
    lbfgs_per_round = int(job.get("lbfgs_per_round", 350))
    n_base = int(job.get("n_base", 8192))
    n_rar = int(job.get("n_rar", 2048))
    width = int(job.get("width", 80))
    sech_alpha = float(job.get("sech_alpha", 0.35))
    record_traj = bool(job.get("record_traj", False))

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    use_corner = arm in ("M3_corner_m", "M3_corner_rba_m")
    use_vtau = (arm == "M3_vtau_m")
    use_rba = arm in ("M3_rba_m", "M3_corner_rba_m")
    use_arb = (arm == "M3_arb_m")
    is_a0_smooth = (arm == "A0_smooth_m")

    if is_a0_smooth:
        eps_sm = 0.02
        net = m3.FlexMlp(3, width=width, depth=4, act="tanh")
        def smooth_payoff(xx):
            diff = torch.exp(xx) - 1.0
            return eps_sm * torch.nn.functional.softplus(diff / eps_sm)
        price_fn = lambda x, v, tau: smooth_payoff(x) + tau * net(cvpinn.base_features(x, v, tau, dom))
        u = None
    else:
        n_in = 7 if (use_corner or use_vtau) else 6
        net = m3.FlexMlp(n_in, width=width, depth=4, act="tanh")
        def u(x, v, tau):
            feats = t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
            if use_corner:
                feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
            elif use_vtau:
                feats.append(torch.tanh(v / (tau + 1e-4)))
            w_raw = cvpinn.total_variance(v, tau, p, "expected")
            z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
            if sech_alpha > 0.0:
                env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
                return tau * env * net(feats)
            return tau * net(feats)
        price_fn = cvpinn.make_price(u, p, "expected")

    def _op_res(x, v, tau, src_cached=None):
        if is_a0_smooth:
            return cvpinn.operator(price_fn, x, v, tau, p)
        src = cvpinn.source(x, v, tau, p, "expected") if src_cached is None else src_cached
        return cvpinn.operator(u, x, v, tau, p) - src

    # Prepare evaluation grid (exact Fourier for arbitrary p_tup!)
    if p_tup == (P2.kappa, P2.theta, P2.xi, P2.rho):
        d_ref = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
        xg = d_ref["x_grid"]
        ref = {k: d_ref[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    elif p_tup == (P1.kappa, P1.theta, P1.xi, P1.rho):
        d_ref = np.load(os.path.join("runs", "ref_grids", "P1.npz"))
        xg = d_ref["x_grid"]
        ref = {k: d_ref[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    else:
        xg, ref = hgv.heston_eval_grid(p_tup)

    # Trajectory logging helper (for A4 within-arm Fig. 1c)
    traj_pts = []
    if record_traj:
        gen_tr = torch.Generator().manual_seed(999)
        xr_tr, vr_tr, tr_tr = t2.sample_stratified_z(4096, 256, p, dom, gen_tr, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        rw_tr = 1.0 / torch.sqrt(vr_tr + 0.02)
        rw_tr = (rw_tr / torch.sqrt((rw_tr ** 2).mean() + 1e-30)).detach()
        src_tr = cvpinn.source(xr_tr, vr_tr, tr_tr, p, "expected").detach()

        def _log_traj(tag):
            r_tr = cvpinn.operator(u, xr_tr, vr_tr, tr_tr, p) - src_tr
            w_l2 = float(torch.sqrt(((rw_tr * r_tr.detach()) ** 2).mean()).item())
            pr_tr = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
            b_tr = t2.score_all_six_buckets(pr_tr, ref)
            traj_pts.append({
                "tag": tag,
                "weighted_pde_res_l2": w_l2,
                "c_rel": b_tr["overall"]["c"]["rel_rmse"],
                "gam_rel": b_tr["overall"]["gam"]["rel_rmse"],
                "cxv_rel": b_tr["overall"]["cxv"]["rel_rmse"],
                "cv_rel": b_tr["overall"]["cv"]["rel_rmse"],
            })

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=1e-4)
    t0 = time.perf_counter()

    if use_rba:
        fx, fv, ft = t2.sample_stratified_z(4096, 256, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        fxe, fve, fte = cvpinn.sample_edges(512, dom, gen)
        fsrc = cvpinn.source(fx, fv, ft, p, "expected").detach()
        rba_lam = torch.zeros_like(fx)

    if record_traj:
        _log_traj("init")

    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)
    for step in range(1, adam_steps + 1):
        if use_rba:
            r = _op_res(fx, fv, ft, src_cached=fsrc)
            with torch.no_grad():
                abs_r = r.detach().abs()
                rba_lam = 0.999 * rba_lam + 0.01 * (abs_r / (abs_r.max() + 1e-12))
                w_raw = (1.0 + rba_lam) / torch.sqrt(fv + 0.02)
                rw = w_raw / torch.sqrt((w_raw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u(fxe, fve, fte) ** 2).mean()
        elif is_a0_smooth:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            loss = (r ** 2).mean() + ((price_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
        elif use_arb:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            l_u, c_val, gam_val = m3.operator_with_gam_and_c(u, x, v, tau, p, is_td=False)
            r = l_u - cvpinn.source(x, v, tau, p, "expected")
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
                pay_int = payoff(x)
            loss = (
                ((rw * r) ** 2).mean()
                + (u(xe, ve, te) ** 2).mean()
                + 1e-4 * (torch.relu(-gam_val) ** 2).mean()
                + 10.0 * (torch.relu(pay_int - c_val) ** 2).mean()
            )
        else:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()

        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if record_traj and step in (100, 300, 600, 1200):
            _log_traj(f"adam_{step}")

    total_lbfgs_evals = 0
    total_lbfgs_iters = 0
    round_losses = []
    round_evals = []
    round_iters = []
    for rd in range(1, lbfgs_rounds + 1):
        lx, lv, lt = t2.sample_stratified_z(n_base, n_base // 16, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2 and n_rar > 0:
            n_pool = max(n_base * 3, 24576)
            xp, vp, tp = t2.sample_stratified_z(n_pool, n_pool // 16, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            scs = []
            for i0 in range(0, len(xp), 8192):
                sli = slice(i0, i0 + 8192)
                rc = _op_res(xp[sli], vp[sli], tp[sli])
                with torch.no_grad():
                    w_sc = torch.ones_like(vp[sli]) if is_a0_smooth else (1.0 / torch.sqrt(vp[sli] + 0.02))
                    scs.append((w_sc * rc.detach()).abs())
            all_sc = torch.cat(scs)
            idx_add = torch.topk(all_sc, k=min(n_rar, len(all_sc))).indices
            lx = torch.cat([lx, xp[idx_add].detach()])
            lv = torch.cat([lv, vp[idx_add].detach()])
            lt = torch.cat([lt, tp[idx_add].detach()])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        if is_a0_smooth:
            pay_e = payoff(lxe).detach()
            def lloss():
                return (cvpinn.operator(price_fn, lx, lv, lt, p) ** 2).mean() + ((price_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        elif use_arb:
            src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            pay_l = payoff(lx).detach()
            def lloss():
                lu, cv_, gv_ = m3.operator_with_gam_and_c(u, lx, lv, lt, p, is_td=False)
                rl = lu - src_c
                return (
                    ((lw * rl) ** 2).mean()
                    + (u(lxe, lve, lte) ** 2).mean()
                    + 1e-4 * (torch.relu(-gv_) ** 2).mean()
                    + 10.0 * (torch.relu(pay_l - cv_) ** 2).mean()
                )
        else:
            src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            if use_rba:
                with torch.enable_grad():
                    r_snap = _op_res(lx, lv, lt, src_cached=src_c).detach().abs()
                lw_raw = (1.0 + 0.5 * (r_snap / (r_snap.mean() + 1e-12))) * lw_raw
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = _op_res(lx, lv, lt, src_cached=src_c)
                return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        if record_traj:
            # Split L-BFGS round into sub-chunks to log trajectory!
            sub_steps = [50, 100, 200] if lbfgs_per_round == 350 else [lbfgs_per_round]
            done_s = 0
            for ss in sub_steps:
                rinfo = m3._run_lbfgs_logged(net, lloss, ss, history_size=80, log_every=200)
                done_s += ss
                total_lbfgs_evals += int(rinfo["lbfgs_evals"])
                total_lbfgs_iters += int(rinfo["lbfgs_iters"])
                _log_traj(f"r{rd}_it{done_s}")
            round_losses.append(float(rinfo["lbfgs_post_loss"]))
            round_evals.append(total_lbfgs_evals)
            round_iters.append(total_lbfgs_iters)
        else:
            rinfo = m3._run_lbfgs_logged(net, lloss, lbfgs_per_round, history_size=80, log_every=200)
            total_lbfgs_evals += int(rinfo["lbfgs_evals"])
            total_lbfgs_iters += int(rinfo["lbfgs_iters"])
            round_losses.append(float(rinfo["lbfgs_post_loss"]))
            round_evals.append(int(rinfo["lbfgs_evals"]))
            round_iters.append(int(rinfo["lbfgs_iters"]))

    train_sec = time.perf_counter() - t0

    # Evaluate in float64 (or cast inputs for float32 model)
    if use_fp32:
        def price_fn_eval(x64, v64, t64):
            return price_fn(x64.to(torch.float32), v64.to(torch.float32), t64.to(torch.float32)).to(torch.float64)
        # Compute autograd in float32 directly for fp32 model!
        shape = xg.shape
        t_arr = np.broadcast_to(np.asarray(hgv.EVAL_TAUS, dtype=np.float64)[:, None, None], shape).ravel()
        v_arr = np.broadcast_to(np.asarray(hgv.EVAL_VS, dtype=np.float64)[None, :, None], shape).ravel()
        x_arr = np.asarray(xg, dtype=np.float64).ravel()
        x32 = torch.tensor(x_arr, dtype=torch.float32, requires_grad=True)
        v32 = torch.tensor(v_arr, dtype=torch.float32, requires_grad=True)
        t32 = torch.tensor(t_arr, dtype=torch.float32, requires_grad=True)
        c32 = price_fn(x32, v32, t32)
        cx32, cv32, ct32 = torch.autograd.grad(c32, (x32, v32, t32), torch.ones_like(c32), create_graph=True, retain_graph=True)
        cxx32, cxv32 = torch.autograd.grad(cx32, (x32, v32), torch.ones_like(cx32), create_graph=False, retain_graph=True)
        cvv32 = torch.autograd.grad(cv32, v32, torch.ones_like(cv32), create_graph=False)[0]
        pred = {
            k: t.detach().cpu().numpy().astype(np.float64).reshape(shape)
            for k, t in (("c", c32), ("cx", cx32), ("gam", cxx32 - cx32), ("cv", cv32), ("cxv", cxv32), ("cvv", cvv32), ("ctau", ct32))
        }
    else:
        pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)

    bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)

    # Also evaluate fresh suites for P2 float64 jobs
    fresh_res = None
    if (not use_fp32) and p_tup == (P2.kappa, P2.theta, P2.xi, P2.rho):
        suites = build_test_suites_p2()
        fresh_res = score_on_fresh_suites(price_fn, suites)

    # Compute final weighted PDE residual on fixed diagnostic batch
    gen_d = torch.Generator().manual_seed(999)
    xd, vd, td = t2.sample_stratified_z(2048, 128, p, dom, gen_d, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    rwd = 1.0 / torch.sqrt(vd + 0.02)
    rwd = (rwd / torch.sqrt((rwd ** 2).mean() + 1e-30)).detach()
    rd_val = _op_res(xd, vd, td)
    final_wres_l2 = float(torch.sqrt(((rwd * rd_val.detach()) ** 2).mean()).item())

    out_rec = {
        "job_key": job_key,
        "arm": arm,
        "group": job.get("group", ""),
        "heston_params": list(p_tup),
        "feller_ratio": round(2.0 * p.kappa * p.theta / (p.xi ** 2), 4),
        "seed": seed,
        "dtype": job.get("dtype", "float64"),
        "v_max": v_max,
        "n_params": m3.count_parameters(net),
        "train_sec": round(train_sec, 2),
        "lbfgs_total_evals": int(total_lbfgs_evals),
        "lbfgs_total_iters": int(total_lbfgs_iters),
        "lbfgs_evals_per_iter": round(total_lbfgs_evals / max(total_lbfgs_iters, 1), 3),
        "round_losses": round_losses,
        "round_evals": round_evals,
        "round_iters": round_iters,
        "final_weighted_pde_res_l2": final_wres_l2,
        "buckets": bks,
        "arb": arb,
        "dist": dist,
        "fresh_suites": fresh_res,
        "trajectory": traj_pts if record_traj else None,
    }
    with open(jcache + ".tmp", "wb") as f:
        pickle.dump(out_rec, f)
    os.replace(jcache + ".tmp", jcache)
    return out_rec


def _run_pool(jobs, max_workers=5):
    os.makedirs(JOB_DIR, exist_ok=True)
    results = {}
    pending = []
    for j in jobs:
        jk = j["job_key"]
        out_pkl = os.path.join(JOB_DIR, f"{jk}.pkl")
        if os.path.exists(out_pkl):
            with open(out_pkl, "rb") as f:
                res = pickle.load(f)
            results[jk] = res
            print(
                f"  [cached] {jk:<28s} gam={res['buckets']['overall']['gam']['rel_rmse']*100:5.2f}% "
                f"cxv={res['buckets']['overall']['cxv']['rel_rmse']*100:5.2f}% "
                f"evals={res['lbfgs_total_evals']} ({res['train_sec']:.0f}s)",
                flush=True,
            )
        else:
            pending.append((j, out_pkl))

    running = []
    idx = 0
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < max_workers:
            j, out_pkl = pending[idx]
            idx += 1
            jk = j["job_key"]
            in_pkl = os.path.join(JOB_DIR, f"{jk}.in.pkl")
            with open(in_pkl, "wb") as f:
                pickle.dump(j, f)
            env = os.environ.copy()
            for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[v] = "2"
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker-in", in_pkl],
                env=env,
            )
            running.append((proc, in_pkl, out_pkl, jk))

        still = []
        for proc, in_pkl, out_pkl, jk in running:
            ret = proc.poll()
            if ret is None:
                still.append((proc, in_pkl, out_pkl, jk))
            else:
                if ret != 0:
                    raise RuntimeError(f"Worker failed for {jk} with exit code {ret}")
                if os.path.exists(in_pkl):
                    os.remove(in_pkl)
                with open(out_pkl, "rb") as f:
                    res = pickle.load(f)
                results[jk] = res
                print(
                    f"  [done  ] {jk:<28s} gam={res['buckets']['overall']['gam']['rel_rmse']*100:5.2f}% "
                    f"cxv={res['buckets']['overall']['cxv']['rel_rmse']*100:5.2f}% "
                    f"coreG={res['arb']['neg_gam_core_count']:2d} cal={res['arb']['cal_viol_core_count']:2d} "
                    f"evals={res['lbfgs_total_evals']} ({res['train_sec']:.0f}s)",
                    flush=True,
                )
        running = still
        if running:
            time.sleep(0.3)
    return results


def run_phase2(max_workers=5):
    t0 = time.perf_counter()
    print(f"[Phase 2] Launching revision training suite across {max_workers} parallel CPU workers...", flush=True)
    # Ensure fresh test suites cache exists before spawning workers
    build_test_suites_p2()

    p2_t = [P2.kappa, P2.theta, P2.xi, P2.rho]
    p1_t = [P1.kappa, P1.theta, P1.xi, P1.rho]
    # Feller sweep with kappa=1.5, xi=0.5, rho=-0.7 FIXED:
    # F = 2*1.5*theta / 0.25 = 12*theta => F=0.48 (theta=0.04, P2), F=1.00 (theta=1/12), F=1.50 (theta=0.125)
    f100_t = [1.5, 1.0 / 12.0, 0.5, -0.7]
    f150_t = [1.5, 0.125, 0.5, -0.7]

    jobs = []
    # 1. Paired n=10 shootout seeds 3..9 for M3_sech_m, M3_corner_m, M3_rba_m (21 jobs)
    for arm in ("M3_corner_m", "M3_sech_m", "M3_rba_m"):
        for s in range(3, 10):
            jobs.append({"job_key": f"n10_{arm}_s{s}", "group": "n10_shootout", "arm": arm, "seed": s, "heston_params": p2_t})

    # 2. Unconfounded 4x80 soft-arbitrage penalty arm (A6, n=3)
    for s in (0, 1, 2):
        jobs.append({"job_key": f"arb80_M3_arb_m_s{s}", "group": "arb_matched", "arm": "M3_arb_m", "seed": s, "heston_params": p2_t})

    # 3. Physics-scaling ablation M3_vtau_m, smoothed intrinsic A0_smooth_m, and Corner+RBA (B1, n=3 each)
    for arm, grp in [("M3_vtau_m", "vtau_ablation"), ("A0_smooth_m", "smooth_intr"), ("M3_corner_rba_m", "corner_rba")]:
        for s in (0, 1, 2):
            jobs.append({"job_key": f"{grp}_{arm}_s{s}", "group": grp, "arm": arm, "seed": s, "heston_params": p2_t})

    # 4. Feller-ratio sweep (F=1.00 and F=1.50 with xi, rho, kappa fixed, n=3 each)
    for ftag, pt in [("F100", f100_t), ("F150", f150_t)]:
        for arm in ("M3_sech_m", "M3_corner_m"):
            for s in (0, 1, 2):
                jobs.append({"job_key": f"feller_{ftag}_{arm}_s{s}", "group": f"feller_{ftag}", "arm": arm, "seed": s, "heston_params": pt})

    # 5. Corner feature eta on Feller-satisfied P1 (n=3 each at matched budget)
    for arm in ("M3_sech_m", "M3_corner_m"):
        for s in (0, 1, 2):
            jobs.append({"job_key": f"p1_{arm}_s{s}", "group": "p1_matched", "arm": arm, "seed": s, "heston_params": p1_t})

    # 6. Mechanism probes: float32, within-arm trajectory (Fig 1c), and v_max=1.0 far-field sensitivity
    jobs.append({"job_key": "probe_fp32_M3_sech_m_s0", "group": "probe_fp32", "arm": "M3_sech_m", "seed": 0, "heston_params": p2_t, "dtype": "float32"})
    jobs.append({"job_key": "probe_traj_M3_sech_m_s0", "group": "probe_traj", "arm": "M3_sech_m", "seed": 0, "heston_params": p2_t, "record_traj": True})
    jobs.append({"job_key": "probe_vmax1_M3_sech_m_s0", "group": "probe_vmax1", "arm": "M3_sech_m", "seed": 0, "heston_params": p2_t, "v_max": 1.0})

    print(f"[Phase 2] Total jobs queued: {len(jobs)}", flush=True)
    res_map = _run_pool(jobs, max_workers=max_workers)

    # Merge seeds 0..2 from paper1_jcp_pde_report.json with new seeds 3..9 for paired n=10 statistics!
    with open(P1_REPORT_JSON) as f:
        p1_rep = json.load(f)
    s2_sh = p1_rep["stage2"]["matched_shootout"]

    n10_summary = {}
    n10_raw = {}
    for arm in ("M3_sech_m", "M3_corner_m", "M3_rba_m"):
        # Seeds 0..2 from s2_sh + seeds 3..9 from res_map
        recs = list(s2_sh[arm]["seeds"]) + [res_map[f"n10_{arm}_s{s}"] for s in range(3, 10)]
        recs = sorted(recs, key=lambda r: r["seed"])
        agg = p1s.aggregate_seed_audits(recs)
        # Add medians, IQR, and per-seed compact table + L-BFGS eval stats (over seeds 3..9)
        per_seed = []
        for r in recs:
            per_seed.append({
                "seed": int(r["seed"]),
                "c": r["buckets"]["overall"]["c"]["rel_rmse"],
                "cx": r["buckets"]["overall"]["cx"]["rel_rmse"],
                "gam": r["buckets"]["overall"]["gam"]["rel_rmse"],
                "cv": r["buckets"]["overall"]["cv"]["rel_rmse"],
                "cxv": r["buckets"]["overall"]["cxv"]["rel_rmse"],
                "cvv": r["buckets"]["overall"]["cvv"]["rel_rmse"],
                "core_neg_gam": int(r["arb"]["neg_gam_core_count"]),
                "core_cal": int(r["arb"]["cal_viol_core_count"]),
                "train_sec": r.get("train_sec"),
                "lbfgs_total_evals": r.get("lbfgs_total_evals"),
                "lbfgs_evals_per_iter": r.get("lbfgs_evals_per_iter"),
                "offgrid_gam": r["fresh_suites"]["offgrid"]["gam"] if r.get("fresh_suites") else None,
                "corner_gam": r["fresh_suites"]["corner"]["gam"] if r.get("fresh_suites") else None,
                "corner_v0_gam": r["fresh_suites"]["corner"]["zeta_bins"]["v=0"]["gam"] if r.get("fresh_suites") else None,
                "corner_z05_2_gam": r["fresh_suites"]["corner"]["zeta_bins"]["zeta_0.5_2"]["gam"] if r.get("fresh_suites") else None,
            })
        n10_raw[arm] = per_seed
        gams = np.array([x["gam"] for x in per_seed])
        cxvs = np.array([x["cxv"] for x in per_seed])
        cvs = np.array([x["cv"] for x in per_seed])
        cvvs = np.array([x["cvv"] for x in per_seed])
        evals_7 = [x["lbfgs_total_evals"] for x in per_seed if x["lbfgs_total_evals"] is not None]
        epi_7 = [x["lbfgs_evals_per_iter"] for x in per_seed if x["lbfgs_evals_per_iter"] is not None]
        off_7 = [x["offgrid_gam"] for x in per_seed if x["offgrid_gam"] is not None]
        cor_7 = [x["corner_gam"] for x in per_seed if x["corner_gam"] is not None]
        cor_v0_7 = [x["corner_v0_gam"] for x in per_seed if x["corner_v0_gam"] is not None]
        cor_z_7 = [x["corner_z05_2_gam"] for x in per_seed if x["corner_z05_2_gam"] is not None]
        n10_summary[arm] = {
            "n_seeds": 10,
            "overall_mean": agg["overall_mean"],
            "overall_sd": agg["overall_sd"],
            "gam_median": float(np.median(gams)),
            "gam_iqr": [float(np.percentile(gams, 25)), float(np.percentile(gams, 75))],
            "cxv_median": float(np.median(cxvs)),
            "cv_median": float(np.median(cvs)),
            "cvv_median": float(np.median(cvvs)),
            "arb": agg["arb"],
            "train_sec_mean": agg["train_sec_mean"],
            "train_sec_sd": agg["train_sec_sd"],
            "lbfgs_evals_mean_s3_9": float(np.mean(evals_7)) if evals_7 else None,
            "lbfgs_evals_sd_s3_9": float(np.std(evals_7, ddof=1)) if len(evals_7) > 1 else None,
            "lbfgs_evals_per_iter_mean_s3_9": float(np.mean(epi_7)) if epi_7 else None,
            "offgrid_gam_mean_s3_9": float(np.mean(off_7)) if off_7 else None,
            "offgrid_gam_sd_s3_9": float(np.std(off_7, ddof=1)) if len(off_7) > 1 else None,
            "corner_gam_mean_s3_9": float(np.mean(cor_7)) if cor_7 else None,
            "corner_gam_sd_s3_9": float(np.std(cor_7, ddof=1)) if len(cor_7) > 1 else None,
            "corner_v0_gam_mean_s3_9": float(np.mean(cor_v0_7)) if cor_v0_7 else None,
            "corner_z05_2_gam_mean_s3_9": float(np.mean(cor_z_7)) if cor_z_7 else None,
            "per_seed": per_seed,
        }

    # Paired statistical tests (n=10)
    paired_tests = {}
    for metric in ("gam", "cxv", "cv", "cvv", "c"):
        paired_tests[f"corner_vs_sech::{metric}"] = paired_stats(
            [x[metric] for x in n10_raw["M3_corner_m"]],
            [x[metric] for x in n10_raw["M3_sech_m"]],
        )
        paired_tests[f"corner_vs_rba::{metric}"] = paired_stats(
            [x[metric] for x in n10_raw["M3_corner_m"]],
            [x[metric] for x in n10_raw["M3_rba_m"]],
        )
        paired_tests[f"rba_vs_sech::{metric}"] = paired_stats(
            [x[metric] for x in n10_raw["M3_rba_m"]],
            [x[metric] for x in n10_raw["M3_sech_m"]],
        )

    def _agg_keys(keys):
        return p1s.aggregate_seed_audits([res_map[k] for k in keys])

    ablation_summary = {
        "M3_arb_m": _agg_keys([f"arb80_M3_arb_m_s{s}" for s in (0, 1, 2)]),
        "M3_vtau_m": _agg_keys([f"vtau_ablation_M3_vtau_m_s{s}" for s in (0, 1, 2)]),
        "A0_smooth_m": _agg_keys([f"smooth_intr_A0_smooth_m_s{s}" for s in (0, 1, 2)]),
        "M3_corner_rba_m": _agg_keys([f"corner_rba_M3_corner_rba_m_s{s}" for s in (0, 1, 2)]),
        "feller_F100_sech": _agg_keys([f"feller_F100_M3_sech_m_s{s}" for s in (0, 1, 2)]),
        "feller_F100_corner": _agg_keys([f"feller_F100_M3_corner_m_s{s}" for s in (0, 1, 2)]),
        "feller_F150_sech": _agg_keys([f"feller_F150_M3_sech_m_s{s}" for s in (0, 1, 2)]),
        "feller_F150_corner": _agg_keys([f"feller_F150_M3_corner_m_s{s}" for s in (0, 1, 2)]),
        "p1_matched_sech": _agg_keys([f"p1_M3_sech_m_s{s}" for s in (0, 1, 2)]),
        "p1_matched_corner": _agg_keys([f"p1_M3_corner_m_s{s}" for s in (0, 1, 2)]),
    }
    probes = {
        "fp32": res_map["probe_fp32_M3_sech_m_s0"],
        "trajectory": res_map["probe_traj_M3_sech_m_s0"],
        "vmax1": res_map["probe_vmax1_M3_sech_m_s0"],
    }

    phase2_out = {
        "n10_shootout": n10_summary,
        "paired_tests_n10": paired_tests,
        "ablations": ablation_summary,
        "probes": probes,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    # Combine with phase1 if present
    p1_path = os.path.join(REV_DIR, "phase1.json")
    full_out = {"phase2": phase2_out}
    if os.path.exists(p1_path):
        with open(p1_path) as f:
            full_out["phase1"] = json.load(f)
    with open(OUT_JSON, "w") as f:
        json.dump(full_out, f, indent=2)
    print(f"[Phase 2] Completed in {phase2_out['elapsed_sec']:.1f}s. Saved -> {OUT_JSON}", flush=True)
    return phase2_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--phase2", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--worker-in", type=str, default=None)
    args = ap.parse_args()

    if args.worker_in:
        with open(args.worker_in, "rb") as f:
            job = pickle.load(f)
        _run_training_job(job)
    else:
        if args.phase1 or (not args.phase1 and not args.phase2):
            run_phase1()
        if args.phase2 or (not args.phase1 and not args.phase2):
            run_phase2(max_workers=args.workers)
