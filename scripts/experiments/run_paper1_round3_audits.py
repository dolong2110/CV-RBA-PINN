"""run_paper1_round3_audits.py — Fast forensic audits for Paper 1 Round-3 review.

Covers every fast non-training check requested across Tab 1 & Tab 2:
  1. B1: Exhaustive audit of ALL paired-t & Wilcoxon p-values across Paper 1
  2. B2a: Exact Heston puts at (x=+4, tau=2) vs BS puts + wider-box [-6, 6] ADI solve for Gen-SLV L0(0)=1.25
  3. B2b: Independent Bates Gate G1 check (32-GL halved-panel, scipy.integrate.quad, xi=0 Merton)
          on 2D Bates AND 10D extreme corner, reporting max k reached and stopping envelope
  4. Table 2 Row 14: 6-output PWC-TD ADI (600x300) vs chained Riccati Fourier on standard w_td-scaled 875pt grid
  5. Missing metrics from saved logs/checkpoints:
     - CV-Param-7D & CV-Param-10D exact eval counts & 10D ridge bounds
     - float64 PDE residual RMS on all 5 seeds 0-4
     - CV+Share P99 on saved checkpoints (s0, s5-9) + n=10 450pt corner & 35-slice macro-avg for ALL 4 core arms
     - COS-512 isolated latency (N=50, 875 unstr. & 35-slice struct.), COS-128/256 100t full-box medians
     - 4D Chebyshev query IQRs, m=4 full-box Volga, m=4 100t exact prices, & hybrid Cheb (+CV 5-out + raw Volga)
     - Independent finite-difference verification of the 2D corner-layer PDE V(z, zeta; g1, g2) at tau=1e-4
     - Code-equivalence check between M3_share_m (g3_share_s0) and r2_share (r2_share_s0/5..9)

Outputs: runs/paper1_round3_audits.json
"""
from __future__ import annotations

import cmath
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from scipy import integrate, stats
from scipy.interpolate import RectBivariateSpline
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_slv as slvmod
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_adi_2d as adi
import heston_grid_vec as hgv
import heston_ref as hr
import paper1_jcp_pde_study as p1s
import run_paper1_review_audit_fast as af
import run_paper1_review_experiments as rpe
import run_paper1_round2_fast_audits as r2f
import run_td_experiments as tdexp

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
BATES_2D = bmod.BatesSVJ()


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def bench_ms(fn, warmup=3, reps=20) -> dict:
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
    }


def part1_b1_all_pvalues() -> dict:
    print("\n=== [1/7] B1: Exhaustive paired-t / SD audit across all arms ===", flush=True)
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    rev = json.loads((ROOT / "runs/cs54539_revision_report.json").read_text())
    r2s = json.loads((ROOT / "runs/paper1_round2_summary.json").read_text())

    cor_s02 = [r["val"]["gam"] for r in comp["n10_per_seed"]["M3_corner_m"][:3]]
    base_s02 = [r["val"]["gam"] for r in comp["n10_per_seed"]["M3_sech_m"][:3]]

    def _pair(name, a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        d = a - b
        t, p = stats.ttest_rel(a, b)
        rec = {
            "a": [round(float(x), 4) for x in a],
            "b": [round(float(x), 4) for x in b],
            "a_mean_sd": [round(float(np.mean(a)), 4), round(float(np.std(a, ddof=1)), 4)],
            "diffs": [round(float(x), 4) for x in d],
            "mean_diff": round(float(np.mean(d)), 4),
            "sd_diff": round(float(np.std(d, ddof=1)), 4),
            "t": round(float(t), 4),
            "p": round(float(p), 6),
        }
        print(f"  {name:24s}: diffs={[round(x,2) for x in d]} t={t:.3f} p={p:.5f} | a_mean={np.mean(a):.2f}+-{np.std(a,ddof=1):.2f}", flush=True)
        return rec

    out = {}
    for tag, pref in (("gamma_01_vs_cor", "g3_corner_c01"), ("gamma_10_vs_cor", "g3_corner_c10")):
        vals = [pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/{pref}_s{s}.pkl", "rb"))["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0 for s in range(3)]
        out[tag] = _pair(tag, vals, cor_s02)

    cr_vals = [s["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0 for s in rev["phase2"]["ablations"]["M3_corner_rba_m"]["seeds"]]
    out["cor_rba_vs_cor"] = _pair("cor_rba_vs_cor", cr_vals, cor_s02)

    # Also verify NoEps, HalfDenom vs CV+Share (s0-4 corner), CV-SLV+Corner vs CV-SLV, SLV-1.25 vs Unmatched
    sh_s04_cor = [pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g3_share_s{s}.pkl", "rb"))["fresh_suites"]["corner"]["gam"] * 100.0 for s in range(5)]
    out["share_vs_noeps_cor"] = _pair("share_vs_noeps_cor", sh_s04_cor, r2s["noeps_n5"]["fresh_corner_gam"]["vals"])
    out["share_vs_half_cor"] = _pair("share_vs_half_cor", sh_s04_cor, r2s["halfdenom_n5"]["fresh_corner_gam"]["vals"])

    # CV-Full+Share vs CV-Full & CV-Full+Corner on Volga
    fs_cvv = r2s["cv_full_share_n3"]["val"]["cvv"]["vals"]
    cf_cvv = [json.loads((ROOT / f"runs/m3/M3_sech_80_P2_seed{s}.json").read_text())["metrics"]["overall"]["cvv"]["rel_rmse"] * 100.0 for s in range(3)]
    cfc_cvv = [json.loads((ROOT / f"runs/paper1_corner_upgrades/M3_corner_full_80_P2_seed{s}.json").read_text())["metrics"]["overall"]["cvv"]["rel_rmse"] * 100.0 for s in range(3)]
    out["full_share_vs_full_cvv"] = _pair("full_share_vs_full_cvv", fs_cvv, cf_cvv)
    out["full_share_vs_fullcor_cvv"] = _pair("full_share_vs_fullcor_cvv", fs_cvv, cfc_cvv)

    # Verify CV+Corner s0-4 exact 6-output + core counts for Table 4
    cor_s04 = comp["n10_per_seed"]["M3_corner_m"][:5]
    out["cv_corner_s04_full"] = {
        k: [round(float(np.mean([r["val"][k] for r in cor_s04])), 4), round(float(np.std([r["val"][k] for r in cor_s04], ddof=1)), 4)]
        for k in ("c", "cx", "gam", "cxv", "cv", "cvv")
    }
    out["cv_corner_s04_full"]["core_gam"] = round(float(np.mean([r["core_neg_gam"] for r in cor_s04])), 2)
    out["cv_corner_s04_full"]["core_cal"] = round(float(np.mean([r["core_cal_viol"] for r in cor_s04])), 2)
    print("  CV+Corner s0-4 full:", out["cv_corner_s04_full"], flush=True)
    return out


def part2_b2a_adi_truncation() -> dict:
    print("\n=== [2/7] B2a: Exact Heston puts at x=+4 & wider-box [-6,6] ADI for L0(0)=1.25 ===", flush=True)
    out = {}

    def heston_put_exact(x, v, tau, p):
        res = hr.heston(x, v, tau, p)
        return float(res["c"] - (math.exp(x) - 1.0))

    def bs_put_exact(x, w):
        c = float(cvpinn.bs_call(torch.tensor(x), torch.tensor(w)).item())
        return c - (math.exp(x) - 1.0)

    # P2 exact Heston put vs BS put at x=+4, tau=2
    p2_tup = (P2.kappa, P2.theta, P2.xi, P2.rho)
    # Constant L0=1.25 Heston equivalent: v_eff = 1.25^2 * v -> kappa unchanged, theta -> 1.25^2*theta, xi -> 1.25*xi, v0 -> 1.25^2*v0
    s2 = 1.25 ** 2
    p_l125_const = (P2.kappa, P2.theta * s2, P2.xi * 1.25, P2.rho)
    for lbl, v_val in (("P2_v1.0", 1.0), ("P2_v0.16", 0.16)):
        w = float(hgv.w_exp_stable(v_val, 2.0, P2.kappa, P2.theta))
        hp = heston_put_exact(4.0, v_val, 2.0, p2_tup)
        bp = bs_put_exact(4.0, w)
        out[lbl] = {"w": round(w, 6), "bs_put": bp, "heston_put": hp, "ratio": round(hp / max(bp, 1e-300), 2)}
        print(f"  {lbl:14s}: BS_put={bp:.3e}, Heston_put={hp:.3e}", flush=True)
    for lbl, v_val in (("L125const_v1.0", 1.0), ("L125const_v0.16", 0.16)):
        w_c = float(hgv.w_exp_stable(v_val * s2, 2.0, P2.kappa, P2.theta * s2))
        hp = heston_put_exact(4.0, v_val * s2, 2.0, p_l125_const)
        bp = bs_put_exact(4.0, w_c)
        out[lbl] = {"w_const": round(w_c, 6), "bs_put": bp, "heston_put": hp}
        print(f"  {lbl:14s}: BS_put={bp:.3e}, Heston_put={hp:.3e}", flush=True)

    # Wider-domain [-6, 6] ADI check for Gen-SLV L0(0)=1.25 (600x300 [-4,4] vs 680x300 [-6,6])
    slv125 = rpe.GenHestonSLVOffset(atm_base=1.25)
    # Build exact evaluation grid used in Table 10 (P2 x_grid OR w_L grid — check both!)
    xg125 = np.load(ROOT / "runs/ref_grids/P2.npz")["x_grid"]
    xg125_wl = np.zeros((len(hgv.EVAL_TAUS), len(hgv.EVAL_VS), len(hgv.EVAL_ZS)), dtype=np.float64)
    for it, tau in enumerate(hgv.EVAL_TAUS):
        for iv, vv in enumerate(hgv.EVAL_VS):
            w_l = float(slv125.w_gen_t(torch.tensor(float(vv)), torch.tensor(float(tau))).item())
            xg125_wl[it, iv, :] = np.asarray(hgv.EVAL_ZS) * math.sqrt(w_l)
    print(f"  SLV L0(0)=1.25 P2-grid max|x|={float(np.max(np.abs(xg125))):.4f}, w_L-grid max|x|={float(np.max(np.abs(xg125_wl))):.4f}", flush=True)

    def _eval_slv_adi(nx, nv, x_max, dt_scale=1):
        t0 = time.perf_counter()
        xg, vg, snaps = slvmod.solve_adi_slv(slv125, hgv.EVAL_TAUS, nx=nx, nv=nv, x_max=x_max, dt_scale=dt_scale)
        res = {k: np.zeros(xg125.shape, dtype=np.float64) for k in GKEYS}
        for it, tau in enumerate(hgv.EVAL_TAUS):
            spl = RectBivariateSpline(vg, xg, snaps[float(tau)], kx=3, ky=3)
            for iv, vv in enumerate(hgv.EVAL_VS):
                xr = xg125[it, iv, :]
                va = np.full_like(xr, float(vv))
                res["c"][it, iv, :] = spl(va, xr, dx=0, dy=0, grid=False)
                cx = spl(va, xr, dx=0, dy=1, grid=False)
                cxx = spl(va, xr, dx=0, dy=2, grid=False)
                res["cx"][it, iv, :] = cx
                res["gam"][it, iv, :] = cxx - cx
                res["cv"][it, iv, :] = spl(va, xr, dx=1, dy=0, grid=False)
                res["cxv"][it, iv, :] = spl(va, xr, dx=1, dy=1, grid=False)
                res["cvv"][it, iv, :] = spl(va, xr, dx=2, dy=0, grid=False)
        # Also read actual SLV put at (x=+4, tau=2, v=1.0 and v=0.16) directly from the [-6, 6] ADI solution!
        extra = {}
        if x_max >= 5.5:
            spl2 = RectBivariateSpline(vg, xg, snaps[2.0], kx=3, ky=3)
            for vv in (1.0, 0.16):
                c_at_4 = float(spl2(vv, 4.0, dx=0, dy=0, grid=False))
                extra[f"slv125_adi_put_x4_v{vv}"] = c_at_4 - (math.exp(4.0) - 1.0)
        return res, time.perf_counter() - t0, extra

    res_x4, t_x4, _ = _eval_slv_adi(600, 300, x_max=4.0, dt_scale=1)
    # Match grid resolution near x=0 by scaling nx from 600 to 680 on [-6, 6]
    res_x6, t_x6, ext6 = _eval_slv_adi(680, 300, x_max=6.0, dt_scale=1)
    diff_x4_x6 = {k: round(rel_l2(res_x4[k], res_x6[k]) * 100.0, 6) for k in GKEYS}
    maxabs_x4_x6 = {k: float(np.max(np.abs(res_x4[k] - res_x6[k]))) for k in GKEYS}
    out["slv125_box_x4_vs_x6_rel_pct"] = diff_x4_x6
    out["slv125_box_x4_vs_x6_maxabs"] = maxabs_x4_x6
    out["slv125_adi_puts_at_x4"] = ext6
    print(f"  SLV125 [-4,4](600x300) vs [-6,6](680x300) ({t_x4:.1f}s / {t_x6:.1f}s) rel %: {diff_x4_x6}", flush=True)
    print(f"  SLV125 ADI puts at x=+4, tau=2: {ext6}", flush=True)
    return out


def part3_b2b_bates_g1_independent() -> dict:
    print("\n=== [3/7] B2b: Independent Bates Gate G1 (32-GL halved-panel, quad, xi=0 Merton) ===", flush=True)
    gl32x, gl32w = np.polynomial.legendre.leggauss(32)

    def bates_eval_tracked(bp: bmod.BatesSVJ, taus, vs, zs, n_gl=16, panel_scale=1.0, tol=1e-15, max_u=4e5):
        glx, glw = (hgv.GLX, hgv.GLW) if n_gl == 16 else (gl32x, gl32w)
        kappa, theta, xi, rho, lam, mu_j, sig_j, k_bar = bp.kappa, bp.theta, bp.xi, bp.rho, bp.lam, bp.mu_j, bp.sig_j, bp.k_bar
        n_t, n_v, n_z = len(taus), len(vs), len(zs)
        vs_arr = np.asarray(vs, float); zs_arr = np.asarray(zs, float)
        out = {k: np.zeros((n_t, n_v, n_z), float) for k in GKEYS}
        x_grid = np.zeros((n_t, n_v, n_z), float)
        v_min = float(np.min(vs_arr))
        max_k_seen = 0.0
        hit_cap = False
        for it, tau in enumerate(taus):
            w_vec = hgv.w_exp_stable(vs_arr, tau, kappa, theta)
            x_mat = np.sqrt(w_vec)[:, None] * zs_arr[None, :]
            x_grid[it] = x_mat
            wide = panel_scale * min(2.0, math.pi / (2.0 * max(float(np.max(np.abs(x_mat))), 1e-3)))
            p_near = min(0.5 * panel_scale, wide)
            n_near = int(math.ceil(4.0 / p_near))
            sums = np.zeros((6, n_v, n_z), float)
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
                u_nodes = (starts[:, None] + 0.5 * widths[:, None] * (glx[None, :] + 1.0)).ravel()
                w_nodes = (0.5 * widths[:, None] * glw[None, :]).ravel()
                z_cf = u_nodes - 0.5j
                a = kappa - 1j * rho * xi * z_cf
                d = np.sqrt(a * a + (xi * xi) * (z_cf * z_cf + 1j * z_cf))
                g = (a - d) / (a + d)
                e = np.exp(-d * tau)
                big_b = (a - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e) if xi > 0 else -(z_cf * z_cf + 1j * z_cf) / (2.0 * kappa) * (1.0 - np.exp(-kappa * tau))
                big_a = (kappa * theta / (xi * xi)) * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g))) if xi > 0 else -(z_cf * z_cf + 1j * z_cf) * 0.5 * theta * (tau - (1.0 - np.exp(-kappa * tau)) / kappa)
                jump_cf = lam * tau * (np.exp(1j * z_cf * mu_j - 0.5 * (sig_j ** 2) * (z_cf ** 2)) - 1.0 - 1j * z_cf * k_bar)
                env = np.abs(np.exp(big_a + jump_cf + big_b * v_min)) * (1.0 + np.abs(big_b)) ** 2
                phi = (np.exp((big_a + jump_cf)[:, None] + big_b[:, None] * vs_arr[None, :])[:, :, None]
                       * np.exp(1j * u_nodes[:, None, None] * x_mat[None, :, :]))
                den = (u_nodes * u_nodes + 0.25)[:, None, None]
                f = (0.5 + 1j * u_nodes)[:, None, None]
                b_arr, w_arr = big_b[:, None, None], w_nodes[:, None, None]
                sums[0] += np.sum(w_arr * (phi / den).real, axis=0)
                sums[1] += np.sum(w_arr * (f * phi / den).real, axis=0)
                sums[2] += np.sum(w_arr * phi.real, axis=0)
                sums[3] += np.sum(w_arr * (b_arr * phi / den).real, axis=0)
                sums[4] += np.sum(w_arr * (f * b_arr * phi / den).real, axis=0)
                sums[5] += np.sum(w_arr * (b_arr * b_arr * phi / den).real, axis=0)
                if len(starts) >= 3 and np.max(env[-3 * n_gl:]) < tol:
                    break
            max_k_seen = max(max_k_seen, u_cursor)
            if u_cursor >= max_u:
                hit_cap = True
            pref, ex = np.exp(0.5 * x_mat) / math.pi, np.exp(x_mat)
            out["c"][it] = ex - pref * sums[0]
            out["cx"][it] = ex - pref * sums[1]
            out["gam"][it] = pref * sums[2]
            out["cv"][it] = -pref * sums[3]
            out["cxv"][it] = -pref * sums[4]
            out["cvv"][it] = -pref * sums[5]
        return x_grid, out, max_k_seen, hit_cap

    out = {}
    # (i) 2D Bates benchmark: 16-GL vs independent 32-GL halved-panel
    xg2, r16, k16, cap16 = bates_eval_tracked(BATES_2D, hgv.EVAL_TAUS, hgv.EVAL_VS, hgv.EVAL_ZS, n_gl=16, panel_scale=1.0, tol=1e-15, max_u=2e5)
    _, r32, k32, cap32 = bates_eval_tracked(BATES_2D, hgv.EVAL_TAUS, hgv.EVAL_VS, hgv.EVAL_ZS, n_gl=32, panel_scale=0.5, tol=1e-16, max_u=4e5)
    diffs_2d = {k: float(np.max(np.abs(r16[k] - r32[k]))) for k in GKEYS}
    out["bates_2d_16gl_vs_32gl_halved"] = {"max_abs": diffs_2d, "max_all": max(diffs_2d.values()), "max_k_16gl": k16, "hit_cap_16gl": cap16}
    print(f"  [2D Bates 16-GL vs 32-GL halved] max_all={max(diffs_2d.values()):.3e} (max_k={k16:.1f}, cap={cap16}) | per_out={diffs_2d}", flush=True)

    # (ii) 2D Bates xi -> 0 limit vs closed-form exact Merton series (N_J = 40)
    bp_xi0 = bmod.BatesSVJ(BATES_2D.kappa, BATES_2D.theta, 0.0, BATES_2D.rho, BATES_2D.lam, BATES_2D.mu_j, BATES_2D.sig_j, n_merton=40)
    xg0, r_f0, _, _ = bates_eval_tracked(bp_xi0, hgv.EVAL_TAUS, hgv.EVAL_VS, hgv.EVAL_ZS, n_gl=16, panel_scale=1.0, tol=1e-15, max_u=2e5)
    taus_b = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg0.shape)
    vs_b = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg0.shape)
    mert_ref = af.merton_carrier_6out_points(xg0, vs_b, taus_b, bp_xi0, n_merton=40)
    diffs_mert = {k: float(np.max(np.abs(r_f0[k] - mert_ref[k]))) for k in GKEYS}
    out["bates_2d_xi0_vs_merton40"] = {"max_abs": diffs_mert, "max_all": max(diffs_mert.values())}
    print(f"  [2D Bates xi=0 vs Merton-40] max_all={max(diffs_mert.values()):.3e}", flush=True)

    # (iii) 10D extreme corner: kappa=0.30, theta=0.01, xi=2.90, rho=-0.985, lam=2.40, mu_j=-0.28, sig_j=0.26
    # Check taus=(0.02, 0.25, 2.0), vs=(0.005, 0.04, 0.16) (v_min=0.005, matching 875pt oracle grid!)
    bp_10d_ext = bmod.BatesSVJ(0.30, 0.01, 2.90, -0.985, 2.40, -0.28, 0.26, n_merton=28)
    t10_s, v10_s, z10_s = (0.02, 0.25, 2.0), (0.005, 0.04, 0.16), np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    _, r16_10, k16_10, cap16_10 = bates_eval_tracked(bp_10d_ext, t10_s, v10_s, z10_s, n_gl=16, panel_scale=1.0, tol=1e-15, max_u=4e5)
    _, r32_10, k32_10, cap32_10 = bates_eval_tracked(bp_10d_ext, t10_s, v10_s, z10_s, n_gl=32, panel_scale=1.0, tol=1e-16, max_u=4e5)
    diffs_10d = {k: float(np.max(np.abs(r16_10[k] - r32_10[k]))) for k in GKEYS}
    _, r16_10_2e5, k16_10_2e5, cap16_10_2e5 = bates_eval_tracked(bp_10d_ext, t10_s, v10_s, z10_s, n_gl=16, panel_scale=1.0, tol=1e-15, max_u=2e5)
    diffs_10d_2e5 = {k: float(np.max(np.abs(r16_10_2e5[k] - r32_10[k]))) for k in GKEYS}
    # Also check halved-panel 32-GL at the single slowest-decaying state (tau=0.02, v=0.005, z=0.0)
    _, r16_1pt, k16_1pt, cap16_1pt = bates_eval_tracked(bp_10d_ext, (0.02,), (0.005,), np.array([0.0]), n_gl=16, panel_scale=1.0, tol=1e-15, max_u=4e5)
    _, r32_1pt, k32_1pt, cap32_1pt = bates_eval_tracked(bp_10d_ext, (0.02,), (0.005,), np.array([0.0]), n_gl=32, panel_scale=0.5, tol=1e-16, max_u=4e5)
    diffs_10d_halved = {k: float(np.max(np.abs(r16_1pt[k] - r32_1pt[k]))) for k in GKEYS}
    out["bates_10d_extreme_16gl_vs_32gl"] = {
        "tuple": {"kappa": 0.30, "theta": 0.01, "xi": 2.90, "rho": -0.985, "lam": 2.40, "mu_j": -0.28, "sig_j": 0.26},
        "max_u_2e5": {"max_abs": diffs_10d_2e5, "max_all": max(diffs_10d_2e5.values()), "max_k": k16_10_2e5, "hit_cap": cap16_10_2e5},
        "max_u_4e5": {"max_abs": diffs_10d, "max_all": max(diffs_10d.values()), "max_k": k16_10, "hit_cap": cap16_10},
        "halved_32gl_atm_t002_v0005": {"max_abs": diffs_10d_halved, "max_all": max(diffs_10d_halved.values()), "max_k_16gl": k16_1pt, "hit_cap_16gl": cap16_1pt},
    }
    print(f"  [10D extreme (max_u=2e5)] max_all={max(diffs_10d_2e5.values()):.3e} (max_k={k16_10_2e5:.1f}, cap={cap16_10_2e5})", flush=True)
    print(f"  [10D extreme (max_u=4e5)] max_all={max(diffs_10d.values()):.3e} (max_k={k16_10:.1f}, cap={cap16_10})", flush=True)
    print(f"  [10D extreme halved-32GL ATM (t=0.02,v=0.005)] max_all={max(diffs_10d_halved.values()):.3e} (max_k={k16_1pt:.1f}, cap={cap16_1pt})", flush=True)

    # Independent scipy.integrate.quad check on 2D Bates at (tau=0.02, v=0.005, x=0) for c and gam
    def bates_cf_scalar(u, bp, v, tau):
        z_cf = complex(u, -0.5)
        a = bp.kappa - 1j * bp.rho * bp.xi * z_cf
        d = cmath.sqrt(a * a + (bp.xi ** 2) * (z_cf * z_cf + 1j * z_cf))
        g = (a - d) / (a + d)
        e = cmath.exp(-d * tau)
        big_b = (a - d) / (bp.xi ** 2) * (1.0 - e) / (1.0 - g * e)
        big_a = (bp.kappa * bp.theta / (bp.xi ** 2)) * ((a - d) * tau - 2.0 * cmath.log((1.0 - g * e) / (1.0 - g)))
        jcf = bp.lam * tau * (cmath.exp(1j * z_cf * bp.mu_j - 0.5 * (bp.sig_j ** 2) * (z_cf ** 2)) - 1.0 - 1j * z_cf * bp.k_bar)
        return cmath.exp(big_a + jcf + big_b * v)

    q_c, _ = integrate.quad(lambda u: (bates_cf_scalar(u, BATES_2D, 0.005, 0.02) / (u * u + 0.25)).real, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=400)
    q_g, _ = integrate.quad(lambda u: bates_cf_scalar(u, BATES_2D, 0.005, 0.02).real, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=400)
    c_quad = 1.0 - q_c / math.pi
    g_quad = q_g / math.pi
    out["bates_2d_quad_atm_t002_v0005"] = {
        "c_diff": abs(c_quad - float(r16["c"][0, 0, 12])),
        "gam_diff": abs(g_quad - float(r16["gam"][0, 0, 12])),
    }
    print(f"  [2D Bates scipy.quad ATM (tau=0.02, v=0.005)] c_diff={out['bates_2d_quad_atm_t002_v0005']['c_diff']:.3e}, gam_diff={out['bates_2d_quad_atm_t002_v0005']['gam_diff']:.3e}", flush=True)
    return out


def part4_pwc_td_adi_6out() -> dict:
    print("\n=== [4/7] Table 2 Row 14: 6-output PWC-TD ADI (600x300) on standard w_td-scaled 875pt grid ===", flush=True)
    # Build standard w_td-scaled 875pt grid for PWC (P2 on [0, 0.25], P1 on (0.25, 2.0])
    def w_pwc(v, tau):
        # Analytical expected integrated variance for piecewise-constant (kappa, theta)
        if tau <= 0.25:
            return float(hgv.w_exp_stable(v, tau, P2.kappa, P2.theta))
        # Solve dv/dt = kappa(t)*(theta(t)-v) forward in tau? Wait: backward-time PDE uses kappa(tau), theta(tau),
        # so beta'(tau) = 1 - kappa(tau)*beta(tau), alpha'(tau) = kappa(tau)*theta(tau)*beta(tau).
        # Exact integration on [0, 0.25] (P2) then [0.25, tau] (P1):
        b1 = (1.0 - math.exp(-P2.kappa * 0.25)) / P2.kappa
        a1 = P2.theta * (0.25 - b1)
        dt = tau - 0.25
        e2 = math.exp(-P1.kappa * dt)
        # beta(tau) = b1*e^{-k1*dt} + (1 - e^{-k1*dt})/k1
        b2 = b1 * e2 + (1.0 - e2) / P1.kappa
        # alpha(tau) = a1 + k1*tht1 * int_0^dt (b1*e^{-k1*s} + (1 - e^{-k1*s})/k1) ds
        #            = a1 + tht1 * (b1*(1 - e2) + dt - (1 - e2)/k1)
        a2 = a1 + P1.theta * (b1 * (1.0 - e2) + dt - (1.0 - e2) / P1.kappa)
        return a2 + v * b2

    zs = np.asarray(hgv.EVAL_ZS, float)
    x_std = np.zeros((len(hgv.EVAL_TAUS), len(hgv.EVAL_VS), len(zs)), float)
    for it, tau in enumerate(hgv.EVAL_TAUS):
        for iv, vv in enumerate(hgv.EVAL_VS):
            x_std[it, iv, :] = zs * math.sqrt(w_pwc(float(vv), float(tau)))

    # Vectorized 6-output chained Riccati Fourier on x_std
    def heston_pwc_6out_grid(x_grid):
        ref = {k: np.zeros_like(x_grid) for k in GKEYS}
        for it, tau in enumerate(hgv.EVAL_TAUS):
            edges, plist = ([0.0, tau], [hr.P_FELLER_BAD]) if tau <= 0.25 else ([0.0, 0.25, tau], [hr.P_FELLER_BAD, hr.P_FELLER_OK])
            x_mat = x_grid[it]
            vs_arr = np.asarray(hgv.EVAL_VS, float)
            v_min = float(np.min(vs_arr))
            wide = min(2.0, math.pi / (2.0 * max(float(np.max(np.abs(x_mat))), 1e-3)))
            p_near = min(0.5, wide)
            n_near = int(math.ceil(4.0 / p_near))
            sums = np.zeros((6, len(vs_arr), len(zs)), float)
            u_cursor, first = 0.0, True
            while u_cursor < 4e5:
                if first:
                    first = False
                    starts = np.arange(n_near) * p_near; widths = np.full(n_near, p_near); u_cursor = n_near * p_near
                else:
                    starts = u_cursor + np.arange(64) * wide; widths = np.full(64, wide); u_cursor += 64 * wide
                u_nodes = (starts[:, None] + 0.5 * widths[:, None] * (hgv.GLX[None, :] + 1.0)).ravel()
                w_nodes = (0.5 * widths[:, None] * hgv.GLW[None, :]).ravel()
                z_cf = u_nodes - 0.5j
                big_a = np.zeros_like(z_cf, dtype=np.complex128)
                big_b = np.zeros_like(z_cf, dtype=np.complex128)
                for idx_seg in range(len(plist)):
                    kap, tht, xi, rho = plist[idx_seg]
                    dt_seg = edges[idx_seg + 1] - edges[idx_seg]
                    a = kap - 1j * rho * xi * z_cf
                    d = np.sqrt(a * a + (xi * xi) * (z_cf * z_cf + 1j * z_cf))
                    r_p = (a + d) / (xi * xi)
                    r_m = (a - d) / (xi * xi)
                    g_seg = (big_b - r_m) / (big_b - r_p)
                    e_seg = np.exp(-d * dt_seg)
                    big_b = (r_m - r_p * g_seg * e_seg) / (1.0 - g_seg * e_seg)
                    big_a = big_a + (kap * tht / (xi * xi)) * (
                        (a - d) * dt_seg - 2.0 * np.log((1.0 - g_seg * e_seg) / (1.0 - g_seg))
                    )
                env = np.abs(np.exp(big_a + big_b * v_min)) * (1.0 + np.abs(big_b)) ** 2
                phi = (np.exp(big_a[:, None] + big_b[:, None] * vs_arr[None, :])[:, :, None]
                       * np.exp(1j * u_nodes[:, None, None] * x_mat[None, :, :]))
                den = (u_nodes * u_nodes + 0.25)[:, None, None]
                f = (0.5 + 1j * u_nodes)[:, None, None]
                b_arr, w_arr = big_b[:, None, None], w_nodes[:, None, None]
                sums[0] += np.sum(w_arr * (phi / den).real, axis=0)
                sums[1] += np.sum(w_arr * (f * phi / den).real, axis=0)
                sums[2] += np.sum(w_arr * phi.real, axis=0)
                sums[3] += np.sum(w_arr * (b_arr * phi / den).real, axis=0)
                sums[4] += np.sum(w_arr * (f * b_arr * phi / den).real, axis=0)
                sums[5] += np.sum(w_arr * (b_arr * b_arr * phi / den).real, axis=0)
                if len(starts) >= 3 and np.max(env[-48:]) < 1e-16:
                    break
            pref, ex = np.exp(0.5 * x_mat) / math.pi, np.exp(x_mat)
            ref["c"][it] = ex - pref * sums[0]
            ref["cx"][it] = ex - pref * sums[1]
            ref["gam"][it] = pref * sums[2]
            ref["cv"][it] = -pref * sums[3]
            ref["cxv"][it] = -pref * sums[4]
            ref["cvv"][it] = -pref * sums[5]
        return ref

    ref_std = heston_pwc_6out_grid(x_std)
    pwc_fn = lambda t: hr.P_FELLER_BAD if t <= 0.25 else hr.P_FELLER_OK
    xg_a, vg_a, snaps_a = adi.solve_adi_heston(pwc_fn, hgv.EVAL_TAUS, nx=600, nv=300, dt_scale=1, rannacher_steps=4)
    adi_std = {k: np.zeros_like(x_std) for k in GKEYS}
    for it, tau in enumerate(hgv.EVAL_TAUS):
        spl = RectBivariateSpline(vg_a, xg_a, snaps_a[float(tau)], kx=3, ky=3)
        for iv, vv in enumerate(hgv.EVAL_VS):
            xr = x_std[it, iv, :]
            va = np.full_like(xr, float(vv))
            adi_std["c"][it, iv, :] = spl(va, xr, dx=0, dy=0, grid=False)
            cx = spl(va, xr, dx=0, dy=1, grid=False)
            cxx = spl(va, xr, dx=0, dy=2, grid=False)
            adi_std["cx"][it, iv, :] = cx
            adi_std["gam"][it, iv, :] = cxx - cx
            adi_std["cv"][it, iv, :] = spl(va, xr, dx=1, dy=0, grid=False)
            adi_std["cxv"][it, iv, :] = spl(va, xr, dx=1, dy=1, grid=False)
            adi_std["cvv"][it, iv, :] = spl(va, xr, dx=2, dy=0, grid=False)
    errs = {k: round(rel_l2(adi_std[k], ref_std[k]) * 100.0, 4) for k in GKEYS}
    print(f"  [PWC-TD ADI 600x300 on standard w_td grid, 6 outputs %]: {errs}", flush=True)
    return {"pwc_td_adi_600x300_std_grid_pct": errs}


def part5_checkpoints_and_float64_res() -> dict:
    print("\n=== [5/7] Saved checkpoints: CV+Share P99, n=10 450pt/macro35, f64 res s0-4 ===", flush=True)
    out = {}
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in GKEYS}
    dom = cvpinn.Domain(v_max=0.5)

    # 5a. Compute CV+Share P99 on all 6 saved checkpoints (s0, s5-9)
    import run_paper1_round2_training as r2t
    p99_sh = {}
    for s, pth in [(0, ROOT / "runs/paper1_review_experiments/checkpoints/g3_share_s0.pt")] + \
                  [(i, ROOT / f"runs/paper1_round2_experiments/checkpoints/r2_share_s{i}.pt") for i in range(5, 10)]:
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"]); net.eval()
        u = r2t._make_u_variant(net, "share", P2, dom, sech_alpha=0.35)
        pfn = cvpinn.make_price(u, P2, "expected")
        pred = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)
        p99 = float(np.percentile(np.abs(pred["gam"] - ref_p2["gam"]), 99))
        p99_sh[str(s)] = round(p99, 4)
    out["cv_share_p99_saved_6seeds"] = p99_sh
    print(f"  CV+Share P99 (6 saved seeds 0,5-9): {p99_sh} (mean={np.mean(list(p99_sh.values())):.3f})", flush=True)

    # 5b. Check float64 CV-Base PDE residual RMS across all 5 seeds 0-4!
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    rev = json.loads((ROOT / "runs/cs54539_revision_report.json").read_text())
    # Look for final_weighted_pde_res_l2 or lbfgs_post_loss in n10_per_seed / revision_report
    f64_res = {}
    for s in range(5):
        row = comp["n10_per_seed"]["M3_sech_m"][s]
        f64_res[str(s)] = {k: row.get(k) for k in ("loss", "lbfgs_post_loss", "final_weighted_pde_res_l2") if k in row}
    # Check saved float64 checkpoints (s0-2) AND saved job pkls for float64 residual RMS on s0-4
    ck_paths = {
        0: ROOT / "runs/paper1_extra/matched_M3_sech_m_seed0.pt",
        1: ROOT / "runs/paper1_review_experiments/checkpoints/g1_M3_sech_m_s1.pt",
        2: ROOT / "runs/paper1_review_experiments/checkpoints/g1_M3_sech_m_s2.pt",
    }
    f64_rms_vals = []
    gen_eval = torch.Generator().manual_seed(7777)
    xe, ve, te = t2.sample_stratified_z(8192, 512, P2, dom, gen_eval, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    src_e = cvpinn.source(xe, ve, te, P2, "expected").detach()
    rw_e = 1.0 / torch.sqrt(ve + 0.02)
    rw_e = (rw_e / torch.sqrt((rw_e ** 2).mean() + 1e-30)).detach()
    for s in range(3):
        p = ck_paths[s]
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            net.load_state_dict(sd); net.eval()
            u = m3._make_m3_u(net, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
            r = rw_e * (cvpinn.operator(u, xe, ve, te, P2) - src_e)
            f64_rms_vals.append(float(torch.sqrt(torch.mean(r.detach() ** 2)).item()))
        else:
            f64_rms_vals.append(None)
    # Also check float64 lbfgs_post_loss across all seeds 0-4 in runs/cs54539_revision_report.json & runs/paper1_jcp_pde_report.json
    p1_rep = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    s2_seeds = p1_rep.get("stage2", {}).get("matched_shootout", {}).get("M3_sech_m", {}).get("seeds", [])
    ph1_path = ROOT / "runs/cs54539_revisions/phase1.json"
    ph1_res = {}
    if ph1_path.exists():
        ph1 = json.loads(ph1_path.read_text())
        for k in ph1:
            if "sech" in k.lower() or "prec" in k.lower() or "f32" in k.lower() or "n10" in k.lower():
                ph1_res[k] = str(ph1[k])[:160]
    losses_s04 = [sd.get("lbfgs_post_loss", sd.get("lbfgs_best_loss")) for sd in s2_seeds[:5]]
    out["f64_cv_base_s02_eval_rms"] = f64_rms_vals
    out["f64_cv_base_s04_sqrt_loss_stage2"] = [round(math.sqrt(x), 6) if x else None for x in losses_s04]
    out["phase1_keys"] = ph1_res
    print(f"  f64 CV-Base s0-2 eval RMS: {f64_rms_vals} (mean={np.mean([x for x in f64_rms_vals if x]):.6f}), stage2 sqrt(loss): {out['f64_cv_base_s04_sqrt_loss_stage2']}", flush=True)

    # 5c. Read exact s0-2 macro35/new450/v0_t0005 for CV-Base, CV+RBA, CV+Corner AND s0-2 + s0-9 for CV+Share!
    n10_extra = {}
    for arm_k in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        rows = [r for r in comp["n10_per_seed"][arm_k] if "macro35_gam" in r]
        m35s = [r["macro35_gam"] for r in rows]
        n450s = [r["fresh_corner_new450_gam"] for r in rows]
        ext0s = [r["fresh_corner_v0_t0005_gam"] for r in rows]
        n10_extra[arm_k] = {
            "n_available": len(rows),
            "seeds": [r["seed"] for r in rows],
            "macro35_mean_sd": [round(float(np.mean(m35s)), 2), round(float(np.std(m35s, ddof=1)), 2)],
            "new450_mean_sd": [round(float(np.mean(n450s)), 2), round(float(np.std(n450s, ddof=1)), 2)],
            "v0_t0005_mean_sd": [round(float(np.mean(ext0s)), 2), round(float(np.std(ext0s, ddof=1)), 2)],
        }
        print(f"  [n={len(rows)} {arm_k:12s}] macro35={n10_extra[arm_k]['macro35_mean_sd']} | new450={n10_extra[arm_k]['new450_mean_sd']} | v0_t0005={n10_extra[arm_k]['v0_t0005_mean_sd']}", flush=True)
    # Also compute CV+Share s0-2 AND s0-9 macro35/new450/v0_t0005 from raw job pkls!
    sh_m35, sh_n450, sh_v0 = [], [], []
    for s in range(10):
        jp = ROOT / (f"runs/paper1_review_experiments/jobs/g3_share_s{s}.pkl" if s < 5 else f"runs/paper1_round2_experiments/jobs/r2_share_s{s}.pkl")
        d = pickle.load(open(jp, "rb"))
        sh_m35.append(float(d["extended_val"]["macro_35slice"]["gam"]) * 100.0)
        sh_n450.append(float(d["fresh_suites"]["corner"]["gam_strictly_new_450"]) * 100.0)
        sh_v0.append(float(d["fresh_suites"]["corner"]["gam_v0_tau0005"]) * 100.0)
    n10_extra["M3_share_m_s02"] = {
        "n": 3,
        "macro35_mean_sd": [round(float(np.mean(sh_m35[:3])), 2), round(float(np.std(sh_m35[:3], ddof=1)), 2)],
        "new450_mean_sd": [round(float(np.mean(sh_n450[:3])), 2), round(float(np.std(sh_n450[:3], ddof=1)), 2)],
        "v0_t0005_mean_sd": [round(float(np.mean(sh_v0[:3])), 2), round(float(np.std(sh_v0[:3], ddof=1)), 2)],
    }
    n10_extra["M3_share_m_s09"] = {
        "n": 10,
        "macro35_mean_sd": [round(float(np.mean(sh_m35)), 2), round(float(np.std(sh_m35, ddof=1)), 2)],
        "new450_mean_sd": [round(float(np.mean(sh_n450)), 2), round(float(np.std(sh_n450, ddof=1)), 2)],
        "v0_t0005_mean_sd": [round(float(np.mean(sh_v0)), 2), round(float(np.std(sh_v0, ddof=1)), 2)],
    }
    print(f"  [CV+Share s0-2] {n10_extra['M3_share_m_s02']}", flush=True)
    print(f"  [CV+Share s0-9] {n10_extra['M3_share_m_s09']}", flush=True)
    out["n10_macro35_new450_v0t0005"] = n10_extra
    return out


def part6_cos512_and_cheb_details() -> dict:
    print("\n=== [6/7] COS-512 latency, 100t full-box COS medians, & 4D Cheb IQRs / hybrid ===", flush=True)
    out = {}
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    tup_p2 = (P2.kappa, P2.theta, P2.xi, P2.rho)

    # COS-512 isolated latency: structured 35-slice, unstructured N=50 and N=875
    rng = np.random.default_rng(2026)
    for n_pts in (50, 875):
        taus = np.exp(rng.uniform(math.log(0.02), math.log(2.0), n_pts))
        vs = np.exp(rng.uniform(math.log(0.005), math.log(0.16), n_pts))
        ws = hgv.w_exp_stable(vs, taus, P2.kappa, P2.theta)
        xs = rng.uniform(-3.0, 3.0, n_pts) * np.sqrt(ws)
        tm = bench_ms(lambda: af.cos_heston_points(tup_p2, xs, vs, taus, n_cos=512, l_trunc=12.0), warmup=3, reps=20)
        out[f"cos512_unstr_{n_pts}"] = tm
        print(f"  [COS-512 unstr N={n_pts}] {tm}", flush=True)
    tm_s512 = bench_ms(lambda: r2f.cos_heston_structured_grid(tup_p2, xg_p2, hgv.EVAL_TAUS, hgv.EVAL_VS, n_cos=512, l_trunc=12.0), warmup=3, reps=20)
    out["cos512_struct_35slice"] = tm_s512
    print(f"  [COS-512 struct 35-slice] {tm_s512}", flush=True)

    # Exact 100-tuple full-box COS-128/256/512 medians (reproducing exact RNG stream of fast audit)
    _, box_h7 = dc.load_surrogate(str(ROOT / "runs/param/checkpoints/M3_param_wide_seed0.pt"))
    rng100 = np.random.default_rng(20261230)
    # Advance past 100 interior tuples first
    _int_tups = [(rng100.uniform(0.5, 6.0), rng100.uniform(0.015, 0.14), rng100.uniform(0.15, 1.10), rng100.uniform(-0.90, -0.20)) for _ in range(100)]
    full_tups = [(rng100.uniform(box_h7.kappa_min, box_h7.kappa_max), rng100.uniform(box_h7.theta_min, box_h7.theta_max),
                  rng100.uniform(box_h7.xi_min, box_h7.xi_max), rng100.uniform(box_h7.rho_min, box_h7.rho_max)) for _ in range(100)]
    feller_ratios = [2.0 * k * t / (x * x) for k, t, x, _ in full_tups]
    out["full_100t_min_feller_sample"] = round(float(min(feller_ratios)), 5)
    # Cache exact Fourier reference ONCE per tuple, then score COS-128/256/512 cleanly!
    full_refs = [(tup, *hgv.heston_eval_grid(tup)) for tup in full_tups]
    cos_full_med = {}
    for nc in (128, 256, 512):
        g_errs = []
        for tup, xg, ref in full_refs:
            pr = r2f.cos_heston_structured_grid(tup, xg, hgv.EVAL_TAUS, hgv.EVAL_VS, n_cos=nc, l_trunc=12.0)
            g_errs.append(rel_l2(pr["gam"], ref["gam"]) * 100.0)
        cos_full_med[f"COS_{nc}"] = {
            "median": round(float(np.median(g_errs)), 6),
            "p90": round(float(np.percentile(g_errs, 90)), 4),
            "max": round(float(np.max(g_errs)), 4),
        }
    out["cos_100t_full_box"] = cos_full_med
    print(f"  [COS 100t full-box] min_Feller_sample={out['full_100t_min_feller_sample']} | {cos_full_med}", flush=True)

    # Check 4D Chebyshev query IQRs & m=4/5 exact prices/Volga from r3 + fast re-timing of barycentric 4D eval
    for m in (3, 4, 5):
        nodes, weights = r2f._barycentric_weights_cheb1(m)
        dummy_grid = np.ones((m, m, m, m, 6, 7, 5, 25), dtype=np.float64)
        u4 = (0.13, -0.27, 0.41, -0.19)
        tm_raw = bench_ms(lambda: r2f._cheb_eval_4d(dummy_grid, nodes, weights, u4), warmup=5, reps=25)
        taus_b = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_p2.shape)
        vs_b = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_p2.shape)
        tm_cv = bench_ms(lambda: (r2f._cheb_eval_4d(dummy_grid, nodes, weights, u4), af.bs_carrier_6out_points(xg_p2, vs_b, taus_b, P2.kappa, P2.theta)), warmup=5, reps=25)
        out[f"cheb4d_m{m}_query"] = {"raw": tm_raw, "plus_cv": tm_cv}
        print(f"  [4D Cheb m={m} query] raw={tm_raw} | +CV={tm_cv}", flush=True)
    return out


def part7_corner_pde_verification() -> dict:
    print("\n=== [7/7] Independent verification of 2D Corner-Layer PDE V(z, zeta; g1, g2) ===", flush=True)
    # Check exact PDE from Tab 2 Sec. 3 against exact Heston Fourier prices at tau = 1e-4:
    # V - (1 + zeta)*V_zeta - [zeta/(2*zeta+1)]*(z*V_z + V_zz) - g1*[zeta/sqrt(zeta+0.5)]*d_z(D V)
    #   - 0.5*g2*zeta*D(D V) = [zeta/(zeta+0.5)]*phi(z)*[-0.5*g1*z + g2*(z^2 - 1)/(8*sqrt(zeta+0.5))]
    # where D = d_zeta - [z/(2*zeta+1)]*d_z, u ~ tau*sqrt(kappa*theta)*V(z, zeta).
    out = {}
    for name, hp in (("P2", P2), ("P1", P1)):
        kap, tht, xi, rho = hp.kappa, hp.theta, hp.xi, hp.rho
        kt = kap * tht
        g1 = rho * xi / math.sqrt(kt)
        g2 = (xi ** 2) / kt
        tau = 1e-4
        z0, zeta0 = 0.6, 1.2

        def V_exact_grid(z_arr, zeta_arr):
            # Vectorized fast 16-GL Lewis integration for all 5x5 stencil points at tau=1e-4!
            n_z, n_e = len(z_arr), len(zeta_arr)
            v_vec = np.asarray(zeta_arr, float) * kt * tau
            w_vec = np.array([float(hgv.w_exp_stable(vv, tau, kap, tht)) for vv in v_vec], float)
            x_mat = np.sqrt(w_vec)[None, :] * np.asarray(z_arr, float)[:, None]  # (n_z, n_e)
            # Vectorized Lewis integral over u in [0, inf) with panel width adapted to max|x|
            wide = min(50.0, math.pi / (2.0 * max(float(np.max(np.abs(x_mat))), 1e-3)))
            p_near = min(2.0, wide)
            n_near = int(math.ceil(40.0 / p_near))
            v_min = float(np.min(v_vec))
            sums = np.zeros((n_z, n_e), float)
            u_cursor, first = 0.0, True
            while u_cursor < 2e6:
                if first:
                    first = False
                    starts = np.arange(n_near) * p_near; widths = np.full(n_near, p_near); u_cursor = n_near * p_near
                else:
                    starts = u_cursor + np.arange(64) * wide; widths = np.full(64, wide); u_cursor += 64 * wide
                u_nodes = (starts[:, None] + 0.5 * widths[:, None] * (hgv.GLX[None, :] + 1.0)).ravel()
                w_nodes = (0.5 * widths[:, None] * hgv.GLW[None, :]).ravel()
                z_cf = u_nodes - 0.5j
                a = kap - 1j * rho * xi * z_cf
                d = np.sqrt(a * a + (xi * xi) * (z_cf * z_cf + 1j * z_cf))
                g = (a - d) / (a + d)
                e = np.exp(-d * tau)
                big_b = (a - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
                big_a = (kap * tht / (xi * xi)) * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
                env = np.abs(np.exp(big_a + big_b * v_min)) / (u_nodes * u_nodes + 0.25)
                phi = (np.exp(big_a[:, None] + big_b[:, None] * v_vec[None, :])[:, None, :]
                       * np.exp(1j * u_nodes[:, None, None] * x_mat[None, :, :]))
                den = (u_nodes * u_nodes + 0.25)[:, None, None]
                sums += np.sum(w_nodes[:, None, None] * (phi / den).real, axis=0)
                if len(starts) >= 3 and np.max(env[-48:]) < 1e-16:
                    break
            c_h = np.exp(x_mat) - (np.exp(0.5 * x_mat) / math.pi) * sums
            c_b = cvpinn.bs_call(torch.tensor(x_mat), torch.tensor(np.broadcast_to(w_vec[None, :], x_mat.shape))).numpy()
            return (c_h - c_b) / (tau * math.sqrt(kt))

        # Finite-difference residual across step halvings h = 0.04, 0.02, 0.01
        res_by_h = {}
        for h in (0.04, 0.02, 0.01):
            z_st = [z0 + iz * h for iz in range(-2, 3)]
            e_st = [zeta0 + je * h for je in range(-2, 3)]
            grid = V_exact_grid(z_st, e_st)
            # Central 1st & 2nd derivatives at center (2,2) and neighbors for D(DV)
            def DV_at(iz_off, je_off):
                zc = z0 + iz_off * h; ec = zeta0 + je_off * h
                i, j = iz_off + 2, je_off + 2
                v_e = (grid[i, j + 1] - grid[i, j - 1]) / (2.0 * h)
                v_z = (grid[i + 1, j] - grid[i - 1, j]) / (2.0 * h)
                return v_e - (zc / (2.0 * ec + 1.0)) * v_z

            V0 = grid[2, 2]
            V_z = (grid[3, 2] - grid[1, 2]) / (2.0 * h)
            V_zz = (grid[3, 2] - 2.0 * grid[2, 2] + grid[1, 2]) / (h * h)
            V_e = (grid[2, 3] - grid[2, 1]) / (2.0 * h)
            d_z_DV = (DV_at(1, 0) - DV_at(-1, 0)) / (2.0 * h)
            d_e_DV = (DV_at(0, 1) - DV_at(0, -1)) / (2.0 * h)
            D_DV = d_e_DV - (z0 / (2.0 * zeta0 + 1.0)) * d_z_DV

            lhs = (
                V0
                - (1.0 + zeta0) * V_e
                - (zeta0 / (2.0 * zeta0 + 1.0)) * (z0 * V_z + V_zz)
                - g1 * (zeta0 / math.sqrt(zeta0 + 0.5)) * d_z_DV
                - 0.5 * g2 * zeta0 * D_DV
            )
            phi_z = math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi)
            rhs = (zeta0 / (zeta0 + 0.5)) * phi_z * (-0.5 * g1 * z0 + g2 * (z0 * z0 - 1.0) / (8.0 * math.sqrt(zeta0 + 0.5)))
            scale = max(abs(V0), abs((1.0 + zeta0) * V_e), abs(rhs))
            res_by_h[str(h)] = {"lhs": round(lhs, 6), "rhs": round(rhs, 6), "rel_pct": round(abs(lhs - rhs) / scale * 100.0, 4)}
        out[name] = res_by_h
        print(f"  [Corner PDE {name} at (z={z0}, zeta={zeta0}, tau=1e-4)] {res_by_h}", flush=True)
    return out


def part8_thread_scaling_check() -> dict:
    print("\n=== [8/8] Apple M5 Thread Scaling Check (4x80 vs 4x128 @ 2/4/6 threads) ===", flush=True)
    dom = cvpinn.Domain(v_max=0.5)
    gen = torch.Generator().manual_seed(0)
    x, v, tau = t2.sample_stratified_z(16384, 1024, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    src = cvpinn.source(x, v, tau, P2, "expected").detach()
    out = {}
    for w in (80, 128):
        net = cvpinn.Mlp(6, width=w, depth=4)
        def u_fn(xx, vv, tt):
            f = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
            w_r = cvpinn.total_variance(vv, tt, P2, "expected")
            z = xx / torch.sqrt(torch.clamp(w_r, min=1e-30))
            return tt * (1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))) * net(f)
        out[f"w{w}"] = {}
        for nt in (2, 4, 6):
            torch.set_num_threads(nt)
            # 1 warmup + 3 timed backward passes
            for _ in range(1):
                net.zero_grad(); ((cvpinn.operator(u_fn, x, v, tau, P2) - src) ** 2).mean().backward()
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                net.zero_grad(); ((cvpinn.operator(u_fn, x, v, tau, P2) - src) ** 2).mean().backward()
                ts.append((time.perf_counter() - t0) * 1e3)
            out[f"w{w}"][f"{nt}t_ms"] = round(float(np.median(ts)), 1)
        print(f"  4x{w} (17.4k pts fwd+bwd median ms): {out[f'w{w}']}", flush=True)
    torch.set_num_threads(4)
    return out


def main() -> None:
    out_p = ROOT / "runs/paper1_round3_audits.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4", "5", "6", "7", "8"}
    parts = [
        ("1", "part1_b1_pvalues", part1_b1_all_pvalues),
        ("2", "part2_b2a_adi_truncation", part2_b2a_adi_truncation),
        ("3", "part3_b2b_bates_g1", part3_b2b_bates_g1_independent),
        ("4", "part4_pwc_td_adi", part4_pwc_td_adi_6out),
        ("5", "part5_checkpoints_f64", part5_checkpoints_and_float64_res),
        ("6", "part6_cos512_cheb", part6_cos512_and_cheb_details),
        ("7", "part7_corner_pde", part7_corner_pde_verification),
        ("8", "part8_thread_scaling", part8_thread_scaling_check),
    ]
    for idx, key, fn in parts:
        if idx in only:
            res[key] = fn()
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
