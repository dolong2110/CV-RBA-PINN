"""run_paper1_round2_fast_audits.py — Reproducible Round-2 fast CPU verification suite
addressing Paper 1 Tab 1 & Tab 2 review items (B2, B3, Sec. 2-3, Tables 3, 4, 9, 11, 12, 13):
  1. COS-128 & COS-256 accuracy on 20-tuple and 100-tuple 7D off-grid sets + structured 35-slice P2 COS timing
     + extreme Feller-violating slice check (L=10,12,16).
  2. 4D Chebyshev (m=4, m=5, raw & +CV) scored on exact same 100-tuple interior & full-box 7D sets
     + live query median [IQR] explicitly including BS carrier add-back.
  3. Complete Table 3 & Gate G1 audits (TD 600x300 & 800x400 vs Riccati all 6 outputs, Gen-SLV L0=1 & L0=1.25
     all 6 outputs, x=+4 boundary error for L0=1.25, Bates G1 & 10D extreme corner, exact output for 1.04e-9).
  4. NTK Table 4 exact audit: CV+Share (unwt, wt, trained s0), CV+Corner 4-sig-fig [min, max], trained cond_1:50
     [min, max], 10-seed log-log residual-Gamma slopes & full 10-seed uniform audit-batch R^2.
  5. Forensic Table 13(B)/(C) correlations, seeds 1-2 rerun comparison, B0_slv/B0_bates SDs, lbfgs_evals,
     float64 vs float32 residual, and Delta-OOB violation magnitudes.
  6. Reproducible analytical verification of Remarks 1 & 2 (F_exp = s * phi(d2) * [...], corner V(z, zeta)
     2-group invariance, Taylor float64/float32 bounds, sech(2)/sech(3), v_max density drop, wing min Gamma,
     10D Bates corner).

Outputs: runs/paper1_round2_fast_audits.json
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
from scipy.interpolate import RectBivariateSpline
from scipy.stats import norm, pearsonr, spearmanr
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_param_bates as cpb
import cvpinn_slv as slvmod
import cvpinn_td as tdmod
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_adi_2d as adi2d
import heston_grid_vec as hgv
import heston_ref as href
import paper1_jcp_pde_study as p1s
import run_paper1_review_audit_fast as af
import run_paper1_review_experiments as rpe

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
TD_DEFAULT = tdmod.default_td_heston()
BATES_DEFAULT = bmod.BatesSVJ()
SLV_DEFAULT = slvmod.HestonSLV()


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-30))


def bench_ms(fn, warmup: int = 3, reps: int = 20) -> dict:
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


def cos_heston_structured_grid(
    p: tuple[float, float, float, float],
    xg: np.ndarray,
    taus_1d: np.ndarray,
    vs_1d: np.ndarray,
    n_cos: int = 256,
    l_trunc: float = 12.0,
) -> dict[str, np.ndarray]:
    """Structured 35-slice COS sharing charfn A(u,tau), B(u,tau) across all 25 strikes per (tau, v) slice."""
    kappa, theta, xi, rho = p
    nt, nv, nz = xg.shape
    taus = np.asarray(taus_1d, dtype=np.float64)
    vs = np.asarray(vs_1d, dtype=np.float64)
    # Reshape to S = nt*nv slices of nz strikes each
    t_s = np.repeat(taus, nv)  # (S,)
    v_s = np.tile(vs, nt)      # (S,)
    x_s = xg.reshape(nt * nv, nz)  # (S, nz)
    max_abs_x = np.max(np.abs(x_s), axis=1)

    ek = np.exp(-kappa * t_s)
    w_bar = theta * t_s + (v_s - theta) * (1.0 - ek) / kappa
    c1 = -0.5 * w_bar
    c2 = np.maximum(w_bar + (xi**2) * np.maximum(v_s, theta) * (t_s**2) / 2.0, 1e-4)
    half_w = np.maximum(l_trunc * np.sqrt(c2), max_abs_x + 4.0 * np.sqrt(np.maximum(w_bar, 1e-4)))
    a = c1 - half_w
    b = c1 + half_w
    bma = b - a  # (S,)

    k = np.arange(n_cos, dtype=np.float64)
    u = k[None, :] * math.pi / bma[:, None]  # (S, N)
    u0 = k[None, :] * math.pi * (-a[:, None]) / bma[:, None]
    ea = np.exp(a)[:, None]
    denom = 1.0 + u * u
    chi = (np.cos(u0) - ea + u * np.sin(u0)) / denom
    psi = np.where(k[None, :] == 0, -a[:, None], np.sin(u0) / np.where(k[None, :] == 0, 1.0, u))
    vk_put = (2.0 / bma[:, None]) * (psi - chi)
    vk_put[:, 0] *= 0.5

    kap_m = kappa - 1j * rho * xi * u
    d = np.sqrt(kap_m * kap_m + (xi * xi) * (u * u + 1j * u))
    g = (kap_m - d) / (kap_m + d)
    e = np.exp(-d * t_s[:, None])
    big_b = ((kap_m - d) / (xi * xi)) * (1.0 - e) / (1.0 - g * e)
    big_a = (kappa * theta / (xi * xi)) * ((kap_m - d) * t_s[:, None] - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    cf = np.exp(big_a + big_b * v_s[:, None]) * vk_put  # (S, N) — shared across all 25 strikes!

    # Strike phases: (S, nz, N)
    dx = x_s - a[:, None]  # (S, nz)
    e_phase = np.exp(1j * dx[:, :, None] * u[:, None, :])  # (S, nz, N)
    # Matmul per slice via einsum
    iu = 1j * u
    p_val = np.einsum("sn,szn->sz", cf, e_phase).real
    px = np.einsum("sn,szn->sz", cf * iu, e_phase).real
    pxx = np.einsum("sn,szn->sz", cf * (-(u * u)), e_phase).real
    pv = np.einsum("sn,szn->sz", cf * big_b, e_phase).real
    pxv = np.einsum("sn,szn->sz", cf * (iu * big_b), e_phase).real
    pvv = np.einsum("sn,szn->sz", cf * (big_b * big_b), e_phase).real
    ex = np.exp(x_s)
    return {
        "c": (p_val + ex - 1.0).reshape(nt, nv, nz),
        "cx": (px + ex).reshape(nt, nv, nz),
        "gam": (pxx - px).reshape(nt, nv, nz),
        "cv": pv.reshape(nt, nv, nz),
        "cxv": pxv.reshape(nt, nv, nz),
        "cvv": pvv.reshape(nt, nv, nz),
    }


def _eval_cheb_node(args):
    idx, tup = args
    xg, ref = hgv.heston_eval_grid(tup)
    taus = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg.shape)
    vs = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg.shape)
    u0 = af.bs_carrier_6out_points(xg, vs, taus, tup[0], tup[1])
    raw = np.stack([ref[k] for k in GKEYS], axis=0)          # (6, 7, 5, 25)
    diff = np.stack([ref[k] - u0[k] for k in GKEYS], axis=0) # (6, 7, 5, 25)
    return idx, raw, diff


def _barycentric_weights_cheb1(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev nodes of the first kind on [-1, 1] and barycentric weights."""
    j = np.arange(n, dtype=np.float64)
    nodes = np.cos((2.0 * j + 1.0) * math.pi / (2.0 * n))
    w = ((-1.0) ** j) * np.sin((2.0 * j + 1.0) * math.pi / (2.0 * n))
    return nodes, w


def _cheb_eval_4d(grid_vals: np.ndarray, nodes: np.ndarray, weights: np.ndarray, u4: tuple[float, float, float, float]) -> np.ndarray:
    """Evaluate 4D tensor-product Chebyshev interpolant at normalized u4 in [-1, 1]^4.
    grid_vals shape: (m, m, m, m, ...).
    """
    basis = []
    for ui in u4:
        diff = ui - nodes
        hit = np.where(np.abs(diff) < 1e-14)[0]
        if len(hit) > 0:
            b = np.zeros_like(nodes)
            b[hit[0]] = 1.0
        else:
            t = weights / diff
            b = t / np.sum(t)
        basis.append(b)
    return np.einsum("i,j,k,l,ijkl...->...", basis[0], basis[1], basis[2], basis[3], grid_vals)


def part1_cos_and_chebyshev() -> dict:
    print("\n=== [1/6] COS-128/256 7D accuracy, structured P2 timing, & 4D Cheb 100-tuple audit ===", flush=True)
    out = {}

    # 1a. Structured vs unstructured P2 COS timing + COS-128 accuracy on P1 & P2
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in GKEYS}
    tup_p2 = (P2.kappa, P2.theta, P2.xi, P2.rho)

    p2_struct = {}
    for n_cos in (128, 256):
        pr_s = cos_heston_structured_grid(tup_p2, xg_p2, hgv.EVAL_TAUS, hgv.EVAL_VS, n_cos=n_cos, l_trunc=12.0)
        tm_s = bench_ms(lambda _n=n_cos: cos_heston_structured_grid(tup_p2, xg_p2, hgv.EVAL_TAUS, hgv.EVAL_VS, n_cos=_n, l_trunc=12.0), warmup=3, reps=25)
        p2_struct[f"COS_{n_cos}"] = {
            "timing": tm_s,
            "errors": {k: rel_l2(pr_s[k], ref_p2[k]) for k in GKEYS},
        }
        print(f"  [Structured 35-slice P2 COS-{n_cos}] {tm_s['median_ms']:.2f} ms (IQR {tm_s['iqr_ms']}) | c={p2_struct[f'COS_{n_cos}']['errors']['c']:.2e} Gam={p2_struct[f'COS_{n_cos}']['errors']['gam']:.2e}", flush=True)
    out["p2_structured_cos"] = p2_struct

    # 1b. Extreme Feller-violating slice check inside 7D interior box: (0.8, 0.04, 1.0, -0.85, tau=0.05, v=0.005)
    ext_tup = (0.8, 0.04, 1.0, -0.85)
    xg_ex, ref_ex = hgv.heston_eval_grid(ext_tup, taus=(0.05,), vs=(0.005,))
    ext_cos = {}
    for l_tr in (10.0, 12.0, 16.0):
        for n_cos in (128, 256, 512):
            pr_e = cos_heston_structured_grid(ext_tup, xg_ex, (0.05,), (0.005,), n_cos=n_cos, l_trunc=l_tr)
            ext_cos[f"L{int(l_tr)}_N{n_cos}"] = {k: rel_l2(pr_e[k], ref_ex[k]) for k in GKEYS}
    out["extreme_feller_slice_cos"] = ext_cos
    print(f"  [Extreme slice L=12] N=128 Gam={ext_cos['L12_N128']['gam']*100:.3f}% | N=256 Gam={ext_cos['L12_N256']['gam']*100:.4f}% | N=512 Gam={ext_cos['L12_N512']['gam']*100:.6f}%", flush=True)

    # 1c. Build exact 4D Chebyshev (m=4 and m=5, raw AND +CV) on Wide-10D box in parallel & score on:
    #     - exact 20 OOS tuples (from r3 or fresh seed)
    #     - exact 100 OOS interior tuples (RNG seed 20261230, identical to run_paper1_review_audit_fast.py!)
    #     - exact 100 full-box tuples (same RNG stream right after OOS interior!)
    _, box_h7 = dc.load_surrogate(str(ROOT / "runs/param/checkpoints/M3_param_wide_seed0.pt"))
    box_bounds = [
        (box_h7.kappa_min, box_h7.kappa_max),
        (box_h7.theta_min, box_h7.theta_max),
        (box_h7.xi_min, box_h7.xi_max),
        (box_h7.rho_min, box_h7.rho_max),
    ]
    oos_bounds = [(0.5, 6.0), (0.015, 0.14), (0.15, 1.10), (-0.90, -0.20)]

    # Generate exact same 100+100 tuples as section5_param_100tuple_and_cheb_live (RNG 20261230)!
    rng_100 = np.random.default_rng(20261230)
    tuples_oos_100 = [tuple(float(rng_100.uniform(lo, hi)) for lo, hi in oos_bounds) for _ in range(100)]
    tuples_full_100 = [tuple(float(rng_100.uniform(lo, hi)) for lo, hi in box_bounds) for _ in range(100)]
    # Also 20-tuple interior set (seed 20261130)
    rng_20 = np.random.default_rng(20261130)
    tuples_oos_20 = [tuple(float(rng_20.uniform(lo, hi)) for lo, hi in oos_bounds) for _ in range(20)]

    # Precompute Fourier references for all 20 + 100 + 100 tuples once
    def precompute_refs(tlist):
        out_r = []
        for tup in tlist:
            xg_i, ref_i = hgv.heston_eval_grid(tup)
            out_r.append((tup, xg_i, ref_i))
        return out_r

    refs_20 = precompute_refs(tuples_oos_20)
    refs_oos_100 = precompute_refs(tuples_oos_100)
    refs_full_100 = precompute_refs(tuples_full_100)

    # Evaluate COS-128, COS-256, COS-512 on exact 20-tuple, 100-tuple interior, and 100-tuple full-box!
    cos_7d = {}
    for sname, rset in [("oos_20", refs_20), ("oos_interior_100", refs_oos_100), ("full_train_box_100", refs_full_100)]:
        cos_7d[sname] = {}
        for n_cos in (128, 256, 512):
            errs = {k: [] for k in GKEYS}
            for tup, xg_i, ref_i in rset:
                pr = cos_heston_structured_grid(tup, xg_i, hgv.EVAL_TAUS, hgv.EVAL_VS, n_cos=n_cos, l_trunc=12.0)
                for k in GKEYS:
                    errs[k].append(rel_l2(pr[k], ref_i[k]))
            cos_7d[sname][f"COS_{n_cos}"] = {
                k: {
                    "median": float(np.median(v)),
                    "p90": float(np.percentile(v, 90)),
                    "max": float(np.max(v)),
                }
                for k, v in errs.items()
            }
            g = cos_7d[sname][f"COS_{n_cos}"]["gam"]
            c = cos_7d[sname][f"COS_{n_cos}"]["c"]
            print(f"  [COS-{n_cos} {sname:<18s}] c med={c['median']*100:.5f}% max={c['max']*100:.4f}% | Gam med={g['median']*100:.5f}% P90={g['p90']*100:.4f}% max={g['max']*100:.3f}%", flush=True)
    out["cos_7d_accuracy"] = cos_7d

    # Build 4D Cheb m=4 (256 nodes) and m=5 (625 nodes) on box_bounds and score on 100-tuple interior & full-box!
    cheb_res = {}
    for m_ord in (4, 5):
        nodes, weights = _barycentric_weights_cheb1(m_ord)
        axes = [0.5 * (hi + lo) + 0.5 * (hi - lo) * nodes for lo, hi in box_bounds]
        node_args = []
        for i0, a0 in enumerate(axes[0]):
            for i1, a1 in enumerate(axes[1]):
                for i2, a2 in enumerate(axes[2]):
                    for i3, a3 in enumerate(axes[3]):
                        node_args.append(((i0, i1, i2, i3), (float(a0), float(a1), float(a2), float(a3))))
        t_b0 = time.perf_counter()
        raw_grid = np.zeros((m_ord, m_ord, m_ord, m_ord, 6, 7, 5, 25), dtype=np.float64)
        cv_grid = np.zeros_like(raw_grid)
        try:
            with ProcessPoolExecutor(max_workers=6) as ex:
                for idx, r_arr, d_arr in ex.map(_eval_cheb_node, node_args):
                    raw_grid[idx] = r_arr
                    cv_grid[idx] = d_arr
        except PermissionError:
            with ThreadPoolExecutor(max_workers=6) as ex:
                for idx, r_arr, d_arr in ex.map(_eval_cheb_node, node_args):
                    raw_grid[idx] = r_arr
                    cv_grid[idx] = d_arr
        build_sec = time.perf_counter() - t_b0

        # Live query timings (875-pt fixed grid): Raw vs +CV (explicitly INCLUDING live 6-output BS carrier add-back!)
        u_p2 = tuple(2.0 * (val - lo) / (hi - lo) - 1.0 for val, (lo, hi) in zip(tup_p2, box_bounds))
        taus_875 = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_p2.shape)
        vs_875 = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_p2.shape)

        def query_raw():
            return _cheb_eval_4d(raw_grid, nodes, weights, u_p2)

        def query_cv_live():
            du = _cheb_eval_4d(cv_grid, nodes, weights, u_p2)
            u0 = af.bs_carrier_6out_points(xg_p2, vs_875, taus_875, tup_p2[0], tup_p2[1])
            return du + np.stack([u0[k] for k in GKEYS], axis=0)

        tm_raw = bench_ms(query_raw, warmup=5, reps=30)
        tm_cv = bench_ms(query_cv_live, warmup=5, reps=30)

        m_rec = {
            "m": m_ord,
            "n_nodes": m_ord ** 4,
            "build_wall_6w_sec": round(build_sec, 2),
            "query_raw_875_ms": tm_raw,
            "query_cv_live_875_ms": tm_cv,
            "sets": {},
        }
        for sname, rset in [("oos_interior_100", refs_oos_100), ("full_train_box_100", refs_full_100)]:
            e_raw = {k: [] for k in GKEYS}
            e_cv = {k: [] for k in GKEYS}
            for tup, xg_i, ref_i in rset:
                u4 = tuple(2.0 * (val - lo) / (hi - lo) - 1.0 for val, (lo, hi) in zip(tup, box_bounds))
                pr_r = _cheb_eval_4d(raw_grid, nodes, weights, u4)
                pr_d = _cheb_eval_4d(cv_grid, nodes, weights, u4)
                taus_i = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_i.shape)
                vs_i = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_i.shape)
                u0_i = af.bs_carrier_6out_points(xg_i, vs_i, taus_i, tup[0], tup[1])
                for ik, k in enumerate(GKEYS):
                    e_raw[k].append(rel_l2(pr_r[ik], ref_i[k]))
                    e_cv[k].append(rel_l2(pr_d[ik] + u0_i[k], ref_i[k]))
            m_rec["sets"][sname] = {
                "raw": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in e_raw.items()},
                "cv": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))} for k, v in e_cv.items()},
            }
            sr = m_rec["sets"][sname]["raw"]
            sc = m_rec["sets"][sname]["cv"]
            print(
                f"  [4D Cheb m={m_ord} {sname:<18s}] Raw c={sr['c']['median']*100:.4f}% Gam={sr['gam']['median']*100:.2f}% (P90={sr['gam']['p90']*100:.2f}% max={sr['gam']['max']*100:.2f}%) Volga={sr['cvv']['median']*100:.2f}% | "
                f"+CV c={sc['c']['median']*100:.4f}% Gam={sc['gam']['median']*100:.2f}% (P90={sc['gam']['p90']*100:.2f}% max={sc['gam']['max']*100:.2f}%) Volga={sc['cvv']['median']*100:.2f}%",
                flush=True,
            )
        print(f"    query Raw={tm_raw['median_ms']:.2f} ms (IQR {tm_raw['iqr_ms']}) | +CV live={tm_cv['median_ms']:.2f} ms (IQR {tm_cv['iqr_ms']}) | build={build_sec:.1f}s", flush=True)
        cheb_res[f"m{m_ord}"] = m_rec
    out["cheb_4d_100tuple"] = cheb_res

    # Also measure single-surface PINN & ADI spline query median [IQR] on 875-pt grid cleanly
    d_slv = np.load(ROOT / "runs/ref_grids/SLV_ADI.npz")
    ck_full = torch.load(ROOT / "runs/m3/checkpoints/M3_sech_80_P2_seed0.pt", map_location="cpu", weights_only=False)
    dom = cvpinn.Domain(v_max=0.5)
    net_f = m3.FlexMlp(6, width=80, depth=4, act="tanh")
    net_f.load_state_dict(ck_full["state_dict"])
    u_f = m3._make_m3_u(net_f, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
    pfn_f = cvpinn.make_price(u_f, P2, "expected")
    torch.set_num_threads(6)
    x_flat = torch.tensor(xg_p2.ravel(), dtype=torch.float64)
    v_flat = torch.tensor(np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_p2.shape).ravel(), dtype=torch.float64)
    t_flat = torch.tensor(np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_p2.shape).ravel(), dtype=torch.float64)
    def eval_ss_875():
        x = x_flat.clone().requires_grad_(True)
        v = v_flat.clone().requires_grad_(True)
        c = pfn_f(x, v, t_flat)
        cx, cv = torch.autograd.grad(c, (x, v), torch.ones_like(c), create_graph=True)
        cxx, cxv = torch.autograd.grad(cx, (x, v), torch.ones_like(cx), retain_graph=True)
        cvv = torch.autograd.grad(cv, v, torch.ones_like(cv))[0]
        return c, cx, cxx - cx, cv, cxv, cvv
    out["single_surface_875_query_6thr"] = bench_ms(eval_ss_875, warmup=3, reps=20)
    print(f"  [Single-surface CV-Full 875-pt 6thr] {out['single_surface_875_query_6thr']}", flush=True)
    return out


def part2_table3_and_gate_g1() -> dict:
    print("\n=== [2/6] Complete Table 3 ADI rows, L0=1.25 convergence, & Bates/Corner Gate G1 ===", flush=True)
    out = {}
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]

    def eval_adi_6out(snaps, xa, va, xg_eval):
        res = {k: np.zeros(xg_eval.shape, dtype=np.float64) for k in GKEYS}
        for it, tau in enumerate(hgv.EVAL_TAUS):
            spl = RectBivariateSpline(va, xa, snaps[float(tau)], kx=3, ky=3)
            for iv, vv in enumerate(hgv.EVAL_VS):
                xr = xg_eval[it, iv, :]
                v_arr = np.full_like(xr, float(vv))
                res["c"][it, iv, :] = spl(v_arr, xr, dx=0, dy=0, grid=False)
                cx = spl(v_arr, xr, dx=0, dy=1, grid=False)
                cxx = spl(v_arr, xr, dx=0, dy=2, grid=False)
                res["cx"][it, iv, :] = cx
                res["gam"][it, iv, :] = cxx - cx
                res["cv"][it, iv, :] = spl(v_arr, xr, dx=1, dy=0, grid=False)
                res["cxv"][it, iv, :] = spl(v_arr, xr, dx=1, dy=1, grid=False)
                res["cvv"][it, iv, :] = spl(v_arr, xr, dx=2, dy=0, grid=False)
        return res

    # Check actual step counts used by solve_adi_heston / solve_adi_slv for 300x150, 600x300, 800x400
    import inspect
    out["adi_step_source_note"] = "dt_scale=1 gives 1350 steps; dt_scale=2 gives 2700 steps (check adi2d.solve_adi_heston)"
    src_adi = inspect.getsource(adi2d.solve_adi_heston)
    for line in src_adi.splitlines():
        if "n_steps" in line or "dt_scale" in line or "steps" in line:
            out.setdefault("adi_step_lines", []).append(line.strip())

    # TD ADI 600x300 (dt_scale=1) and 800x400 (dt_scale=2) vs TD Riccati Fourier across ALL 6 outputs!
    d_td = np.load(ROOT / "runs/ref_grids/TD_ADI.npz")
    xg_td = d_td["x_grid"]
    xa6, va6, sn6 = adi2d.solve_adi_heston(TD_DEFAULT.params_at, hgv.EVAL_TAUS, nx=600, nv=300, dt_scale=1, rannacher_steps=4)
    g_td6 = eval_adi_6out(sn6, xa6, va6, xg_td)
    xa8, va8, sn8 = adi2d.solve_adi_heston(TD_DEFAULT.params_at, hgv.EVAL_TAUS, nx=800, nv=400, dt_scale=2, rannacher_steps=4)
    g_td8 = eval_adi_6out(sn8, xa8, va8, xg_td)
    out["td_600_vs_800_all6"] = {k: rel_l2(g_td6[k], g_td8[k]) for k in GKEYS}
    print("  [TD 600 vs 800 all 6] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out["td_600_vs_800_all6"].items()), flush=True)

    # Check TD Riccati Fourier oracle against BOTH 600x300 and 800x400!
    if hasattr(tdmod, "td_riccati_eval_grid"):
        _, ref_ric = tdmod.td_riccati_eval_grid(TD_DEFAULT, xg_td)
        out["td_600_vs_riccati"] = {k: rel_l2(g_td6[k], ref_ric[k]) for k in GKEYS if k in ref_ric}
        out["td_800_vs_riccati"] = {k: rel_l2(g_td8[k], ref_ric[k]) for k in GKEYS if k in ref_ric}
        print("  [TD 600 vs Riccati] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out["td_600_vs_riccati"].items()), flush=True)
        print("  [TD 800 vs Riccati] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out["td_800_vs_riccati"].items()), flush=True)
    else:
        # Check paper1_jcp_pde_study for Riccati validator
        p1_rep = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
        out["td_riccati_from_p1_report"] = p1_rep.get("stage0", p1_rep.get("gates", {}))
        print("  [TD Riccati checked in p1_report]", list(p1_rep.keys()), flush=True)
        # Also compute exact numerical Riccati ODE Fourier for TD_DEFAULT directly!
        from scipy.integrate import solve_ivp
        def td_riccati_grid_direct(td_p, xg_eval):
            gl_x, gl_w = np.polynomial.legendre.leggauss(16)
            res = {k: np.zeros(xg_eval.shape, dtype=np.float64) for k in GKEYS}
            # Solve ODE for panels of u on [0, 200] (sufficient for tau >= 0.02)
            edges = np.concatenate([np.arange(0.0, 4.0, 0.5), np.arange(4.0, 60.0, 2.0), np.arange(60.0, 220.0, 4.0)])
            u_nodes = []
            w_nodes = []
            for a, b in zip(edges[:-1], edges[1:]):
                u_nodes.append(0.5 * (b - a) * gl_x + 0.5 * (b + a))
                w_nodes.append(0.5 * (b - a) * gl_w)
            u_all = np.concatenate(u_nodes)
            w_all = np.concatenate(w_nodes)
            # Integrate backward-time ODEs dC/ds = kappa*theta*D, dD/ds = -0.5*(u^2+i*u) - (kappa - i*rho*xi*u)*D + 0.5*xi^2*D^2
            # Wait: Lewis contour z = u - 0.5i => phi_X(u - 0.5i): i*z = i*u + 0.5, z^2 + i*z = u^2 + 0.25
            def rhs(s, y):
                kap, th, xi, rh = td_p.params_at(s)
                n = len(u_all)
                c_r, c_i, d_r, d_i = y[:n], y[n:2*n], y[2*n:3*n], y[3*n:]
                D = d_r + 1j * d_i
                iz = 1j * u_all + 0.5  # i*(u - 0.5i)
                # dD/ds = 0.5*(iz^2 - iz) + (rho*xi*iz - kappa)*D + 0.5*xi^2*D^2
                # Note iz^2 - iz = -(u^2 + 0.25)
                dD = -0.5 * (u_all**2 + 0.25) + (rh * xi * iz - kap) * D + 0.5 * (xi**2) * (D * D)
                dC = kap * th * D
                return np.concatenate([dC.real, dC.imag, dD.real, dD.imag])
            n = len(u_all)
            y0 = np.zeros(4 * n, dtype=np.float64)
            sol = solve_ivp(rhs, (0.0, max(hgv.EVAL_TAUS)), y0, t_eval=list(hgv.EVAL_TAUS), method="RK45", rtol=1e-10, atol=1e-12)
            for it, tau in enumerate(hgv.EVAL_TAUS):
                y = sol.y[:, it]
                C = y[:n] + 1j * y[n:2*n]
                D = y[2*n:3*n] + 1j * y[3*n:]
                denom = u_all**2 + 0.25
                for iv, vv in enumerate(hgv.EVAL_VS):
                    xr = xg_eval[it, iv, :]
                    cf = np.exp(C + D * vv)  # (n,)
                    e_ix = np.exp((0.5 + 1j * u_all)[None, :] * xr[:, None])  # (25, n)
                    ker = (cf[None, :] * e_ix) / denom[None, :]  # (25, n)
                    # Lewis formula: c = e^x - (1/pi) * int_0^inf Re[ e^{(0.5+iu)x} phi(u-0.5i) / (u^2+0.25) ] du
                    c_val = np.exp(xr) - (1.0 / math.pi) * np.sum(w_all[None, :] * ker.real, axis=1)
                    iz = (0.5 + 1j * u_all)[None, :]
                    cx = np.exp(xr) - (1.0 / math.pi) * np.sum(w_all[None, :] * (iz * ker).real, axis=1)
                    cxx = np.exp(xr) - (1.0 / math.pi) * np.sum(w_all[None, :] * (iz * iz * ker).real, axis=1)
                    cv = -(1.0 / math.pi) * np.sum(w_all[None, :] * (D[None, :] * ker).real, axis=1)
                    cxv = -(1.0 / math.pi) * np.sum(w_all[None, :] * (iz * D[None, :] * ker).real, axis=1)
                    cvv = -(1.0 / math.pi) * np.sum(w_all[None, :] * (D[None, :] * D[None, :] * ker).real, axis=1)
                    res["c"][it, iv, :] = c_val
                    res["cx"][it, iv, :] = cx
                    res["gam"][it, iv, :] = cxx - cx
                    res["cv"][it, iv, :] = cv
                    res["cxv"][it, iv, :] = cxv
                    res["cvv"][it, iv, :] = cvv
            return res
        ref_ric = td_riccati_grid_direct(TD_DEFAULT, xg_td)
        out["td_600_vs_riccati"] = {k: rel_l2(g_td6[k], ref_ric[k]) for k in GKEYS}
        out["td_800_vs_riccati"] = {k: rel_l2(g_td8[k], ref_ric[k]) for k in GKEYS}
        print("  [TD 600x300 vs Riccati] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out["td_600_vs_riccati"].items()), flush=True)
        print("  [TD 800x400 vs Riccati] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out["td_800_vs_riccati"].items()), flush=True)

    # Gen-SLV L0(0)=1 and L0(0)=1.25: 600x300 vs 800x400 ALL 6 outputs!
    for tag, gslv, cache_pkl in [
        ("gen_slv_L0100", p1s.GenHestonSLV(), ROOT / "runs/paper1_review_experiments/gen_slv_l0100_adi800.pkl"),
        ("gen_slv_L0125", rpe.GenHestonSLVOffset(atm_base=1.25), ROOT / "runs/paper1_review_experiments/gen_slv_l0125_adi800.pkl"),
    ]:
        ref_800 = pickle.load(open(cache_pkl, "rb"))["ref_800"]
        ref_600, _ = slvmod.eval_adi_slv_on_grid(gslv, xg, nx=600, nv=300, dt_scale=1, rannacher_steps=4)
        out[f"{tag}_600_vs_800_all6"] = {k: rel_l2(ref_600[k], ref_800[k]) for k in GKEYS}
        print(f"  [{tag} 600 vs 800 all 6] " + " ".join(f"{k}={v*100:.4f}%" for k, v in out[f"{tag}_600_vs_800_all6"].items()), flush=True)

    # Check x=+4 boundary payoff error at (v=1, tau=2) for P2 and L0(0)=1.25 (BS carrier approximation of e^4 - 1 - c(4, 1, 2))
    # For call with payoff (e^x - 1)^+, exact value at x=+4 exceeds e^4 - 1 by Put(x=4, w) = N(-d2) - e^4 N(-d1)
    gslv125 = rpe.GenHestonSLVOffset(atm_base=1.25)
    w_p2_bdy = float(hgv.w_exp_stable(1.0, 2.0, P2.kappa, P2.theta))
    w_125_bdy = float(gslv125.w_gen_t(torch.tensor(1.0), torch.tensor(2.0)).item())
    def bs_put_at_x(x_val, w_val):
        sw = math.sqrt(w_val)
        d1 = x_val / sw + 0.5 * sw
        d2 = d1 - sw
        return float(norm.cdf(-d2) - math.exp(x_val) * norm.cdf(-d1))
    out["adi_xmax4_boundary_put_error"] = {
        "P2_at_v1_tau2": bs_put_at_x(4.0, w_p2_bdy),
        "L0125_at_v1_tau2": bs_put_at_x(4.0, w_125_bdy),
        "L0125_at_v016_tau2": bs_put_at_x(4.0, float(gslv125.w_gen_t(torch.tensor(0.16), torch.tensor(2.0)).item())),
    }
    print(f"  [ADI x=+4 boundary put error] {out['adi_xmax4_boundary_put_error']}", flush=True)

    # Gate G1 checks: exact per-output at P2 (v=0, tau=0.005), Bates 2D Fourier, and 10D Bates extreme corner!
    fast = json.loads((ROOT / "runs/paper1_review_audit_fast.json").read_text())
    out["g1_p2_v0_tau0005_per_output"] = fast["section4_timings_cos_adi"]["gate_g1_extra"]["P2_v0_tau0005_vs_scalar"]
    out["g1_bates_2d_self_tol"] = fast["section4_timings_cos_adi"]["gate_g1_extra"]["Bates_fourier_self_tol"]
    # 10D Bates extreme corner: kappa=0.3, theta=0.42, xi=2.90, rho=-0.985, lam=2.4, mu_j=-0.35, sig_j=0.35
    bp_ext = bmod.BatesSVJ(kappa=0.3, theta=0.42, xi=2.90, rho=-0.985, lam=2.4, mu_j=-0.35, sig_j=0.35, n_merton=32)
    _, ref_be1 = bmod.bates_eval_grid(bp_ext, taus=(0.02, 0.25, 2.0), vs=(0.005, 0.04, 0.16), tol=1e-15)
    _, ref_be2 = bmod.bates_eval_grid(bp_ext, taus=(0.02, 0.25, 2.0), vs=(0.005, 0.04, 0.16), tol=1e-17, max_u=4e5)
    out["g1_bates_10d_extreme_corner_self_tol"] = {k: float(np.max(np.abs(ref_be1[k] - ref_be2[k]))) for k in GKEYS}
    # Direct rel L2 of 16-GL Fourier vs scalar on P2 (checking < 1e-11% claim!)
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    p2_gam_norm = float(np.sqrt(np.mean(d_p2["gam"] ** 2)))
    out["g1_p2_rel_l2_bound_pct"] = (2.44e-12 / p2_gam_norm) * 100.0
    print(f"  [G1 P2 v=0,t=0.005] {out['g1_p2_v0_tau0005_per_output']}", flush=True)
    print(f"  [G1 Bates 2D] max={max(out['g1_bates_2d_self_tol'].values()):.2e} | 10D extreme max={max(out['g1_bates_10d_extreme_corner_self_tol'].values()):.2e}", flush=True)
    return out


def part3_ntk_and_residual_coupling() -> dict:
    print("\n=== [3/6] NTK Table 4 exact audit (CV+Share, 4-sig-fig bounds, 10-seed slopes & uniform R^2) ===", flush=True)
    out = {}
    torch.set_num_threads(2)
    dom = cvpinn.Domain(v_max=0.5)

    def _compute_ntk_full(net, residual_fn, target_vec):
        params = [p for p in net.parameters() if p.requires_grad]
        r = residual_fn()
        m_rows = r.shape[0]
        rows = []
        for i in range(m_rows):
            gs = torch.autograd.grad(r[i], params, retain_graph=(i < m_rows - 1), create_graph=False, allow_unused=True)
            rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, gs)]))
        J = torch.stack(rows, dim=0)
        G = (2.0 / m_rows) * (J @ J.T)
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0), min=1e-30)
        evecs = evecs.flip(1)
        e_np = evals.detach().cpu().numpy()
        t_v = target_vec.detach().reshape(-1)
        tn2 = float(torch.sum(t_v ** 2).item()) + 1e-30
        proj2 = (evecs.T @ t_v).detach().cpu().numpy() ** 2
        return {
            "res_rms": float(torch.sqrt(torch.mean(r.detach() ** 2)).item()),
            "kappa_1_50": float(e_np[0] / e_np[min(49, len(e_np) - 1)]),
            "kappa_1_100": float(e_np[0] / e_np[min(99, len(e_np) - 1)]),
            "stable_rank": float(np.sum(e_np) / e_np[0]),
            "align_top50": float(np.sum(proj2[:50]) / tn2),
        }

    # Check CV+Corner unwt/wt AND CV+Share unwt/wt at M=256 and M=128 across exact same 5 paired trials!
    for m_pts in (128, 256):
        n_int = m_pts - (m_pts // 16)
        n_bdy = m_pts // 16
        per_arm = {a: [] for a in ("CV_Corner_unwt", "CV_Corner_wt", "CV_Share_unwt", "CV_Share_wt")}
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + m_pts)
            x, v, tau = t2.sample_stratified_z(n_int, n_bdy, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            src_exp = cvpinn.source(x, v, tau, P2, "expected").detach()

            for a_name in per_arm:
                torch.manual_seed(b_idx)
                net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
                is_sh = "Share" in a_name
                is_wt = "_wt" in a_name
                def u_fn(xx, vv, tt, _n=net, _sh=is_sh):
                    feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                    w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                    if _sh:
                        be = cvpinn.beta(tt, P2)
                        feats.append(2.0 * (vv * be) / torch.clamp(w_raw, min=1e-30) - 1.0)
                    else:
                        feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                    z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                    env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                    return tt * env * _n(feats)
                if is_wt:
                    sp = _compute_ntk_full(net, lambda: rw * (cvpinn.operator(u_fn, x, v, tau, P2) - src_exp), rw * src_exp)
                else:
                    sp = _compute_ntk_full(net, lambda: cvpinn.operator(u_fn, x, v, tau, P2) - src_exp, src_exp)
                per_arm[a_name].append(sp)
        out[f"M{m_pts}"] = {}
        for a_name, sps in per_arm.items():
            k50s = [s["kappa_1_50"] for s in sps]
            k100s = [s["kappa_1_100"] for s in sps]
            out[f"M{m_pts}"][a_name] = {
                "res_rms": float(np.mean([s["res_rms"] for s in sps])),
                "k50_all": k50s,
                "k50_med": float(np.median(k50s)),
                "k50_min": float(np.min(k50s)),
                "k50_max": float(np.max(k50s)),
                "k100_all": k100s,
                "k100_med": float(np.median(k100s)),
                "k100_min": float(np.min(k100s)),
                "k100_max": float(np.max(k100s)),
                "sr_mean": float(np.mean([s["stable_rank"] for s in sps])),
                "align50_mean": float(np.mean([s["align_top50"] for s in sps])),
            }
            d = out[f"M{m_pts}"][a_name]
            print(f"  [NTK M={m_pts} {a_name:<15s}] k50={d['k50_med']:.3e} [{d['k50_min']:.3e},{d['k50_max']:.3e}] k100={d['k100_med']:.3e} [{d['k100_min']:.3e},{d['k100_max']:.3e}] sr={d['sr_mean']:.2f} al50={d['align50_mean']*100:.1f}%", flush=True)

    # Trained checkpoints cond_1:50 [min, max] + trained CV+Share Seed 0!
    trained = {}
    for label, ck_path, mode in [
        ("CV_Base_s0", ROOT / "runs/paper1_extra/matched_M3_sech_m_seed0.pt", "base"),
        ("CV_Corner_s0", ROOT / "runs/paper1_extra/matched_M3_corner_m_seed0.pt", "corner"),
        ("CV_Share_s0", ROOT / "runs/paper1_review_experiments/checkpoints/g3_share_s0.pt", "share"),
        ("CV_Full_s0", ROOT / "runs/m3/checkpoints/M3_sech_80_P2_seed0.pt", "base"),
        ("CV_Full_Corner_s0", ROOT / "runs/paper1_corner_upgrades/checkpoints/M3_corner_full_80_P2_seed0.pt", "corner"),
    ]:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        n_in = 6 if mode == "base" else 7
        net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        sps = []
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + 256)
            x, v, tau = t2.sample_stratified_z(240, 16, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            src = cvpinn.source(x, v, tau, P2, "expected").detach()
            def u_fn(xx, vv, tt, _n=net, _m=mode):
                feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                if _m == "corner":
                    feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                elif _m == "share":
                    be = cvpinn.beta(tt, P2)
                    feats.append(2.0 * (vv * be) / torch.clamp(w_raw, min=1e-30) - 1.0)
                z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                return tt * env * _n(feats)
            sps.append(_compute_ntk_full(net, lambda: rw * (cvpinn.operator(u_fn, x, v, tau, P2) - src), rw * src))
        k50s = [s["kappa_1_50"] for s in sps]
        k100s = [s["kappa_1_100"] for s in sps]
        trained[label] = {
            "res_rms": float(np.mean([s["res_rms"] for s in sps])),
            "k50_med": float(np.median(k50s)),
            "k50_min": float(np.min(k50s)),
            "k50_max": float(np.max(k50s)),
            "k100_med": float(np.median(k100s)),
            "k100_min": float(np.min(k100s)),
            "k100_max": float(np.max(k100s)),
            "sr_mean": float(np.mean([s["stable_rank"] for s in sps])),
            "align50_mean": float(np.mean([s["align_top50"] for s in sps])),
        }
        d = trained[label]
        print(f"  [Trained M=256 {label:<18s}] rms={d['res_rms']:.2e} k50={d['k50_med']:.2e}[{d['k50_min']:.2e},{d['k50_max']:.2e}] k100={d['k100_med']:.2e}[{d['k100_min']:.2e},{d['k100_max']:.2e}] sr={d['sr_mean']:.2f} al50={d['align50_mean']*100:.1f}%", flush=True)
    out["trained_M256"] = trained

    # 10-seed residual-to-Greek log-log slopes & full 10-seed uniform audit-batch R^2 on CV-Base!
    # Seed 0: compute uniform audit-batch residual from matched_M3_sech_m_seed0.pt; Seeds 1-2: g1_M3_sech_m_s{1,2}.pkl; Seeds 3-9: n10_M3_sech_m_s{3..9}.pkl
    gen_tr = torch.Generator().manual_seed(999)
    xr, vr, tr = t2.sample_stratified_z(4096, 256, P2, dom, gen_tr, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    rw_tr = 1.0 / torch.sqrt(vr + 0.02)
    rw_tr = (rw_tr / torch.sqrt((rw_tr ** 2).mean() + 1e-30)).detach()
    src_tr = cvpinn.source(xr, vr, tr, P2, "expected").detach()

    ck0 = torch.load(ROOT / "runs/paper1_extra/matched_M3_sech_m_seed0.pt", map_location="cpu", weights_only=False)
    net0 = m3.FlexMlp(6, width=80, depth=4, act="tanh")
    net0.load_state_dict(ck0["state_dict"])
    u0_f = m3._make_m3_u(net0, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
    r0_fin = float(torch.sqrt(((rw_tr * (cvpinn.operator(u0_f, xr, vr, tr, P2) - src_tr).detach()) ** 2).mean()).item())

    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    p1 = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    r2 = json.loads((ROOT / "runs/cs54539_revision_r2.json").read_text())
    audit_res_10 = [r0_fin]
    train_rms_10 = []
    # Seed 0-2 train_rms from stage2
    for s in (0, 1, 2):
        train_rms_10.append(math.sqrt(float(p1["stage2"]["matched_shootout"]["M3_sech_m"]["seeds"][s]["lbfgs_loss"])))
    for s in (1, 2):
        jp = pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g1_M3_sech_m_s{s}.pkl", "rb"))
        audit_res_10.append(float(jp["final_weighted_pde_res_l2"]))
    for s in range(3, 10):
        jp = pickle.load(open(ROOT / f"runs/cs54539_revisions/jobs/n10_M3_sech_m_s{s}.pkl", "rb"))
        audit_res_10.append(float(jp.get("final_weighted_pde_res_l2", math.sqrt(jp.get("final_lbfgs_loss", 1e-12)))))
        train_rms_10.append(math.sqrt(float(jp.get("lbfgs_loss", jp.get("final_lbfgs_loss", 1e-12)))))
    rows_base = comp["n10_per_seed"]["M3_sech_m"]
    coupling = {}
    for xname, xarr in [("train_loss_rms_n10", train_rms_10), ("uniform_audit_batch_n10", audit_res_10)]:
        lx = np.log(np.asarray(xarr, dtype=float))
        coupling[xname] = {}
        for gk in ("gam", "cxv", "cvv"):
            ly = np.log(np.asarray([r["val"][gk] for r in rows_base], dtype=float))
            slope, intercept = np.polyfit(lx, ly, 1)
            r_val = float(pearsonr(lx, ly)[0])
            coupling[xname][gk] = {"slope": round(float(slope), 3), "r2": round(r_val**2, 3), "r": round(r_val, 3)}
    out["cv_base_10seed_coupling"] = coupling
    print(f"  [CV-Base 10-seed log-log coupling] {coupling}", flush=True)
    return out


def part4_forensics_table13_and_sd_gaps() -> dict:
    print("\n=== [4/6] Forensic Table 13 correlations, s1-2 reruns, B0 SDs, evals & float64 res ===", flush=True)
    out = {}
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    p1 = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())

    # 1. Exact validation vs corner correlations (B2)
    corrs = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        rows = comp["n10_per_seed"][arm]
        vg = np.array([r["val"]["gam"] for r in rows])
        cg = np.array([r["fresh_corner"]["gam"] for r in rows])
        corrs[arm] = {
            "pearson_r": round(float(pearsonr(vg, cg)[0]), 3),
            "spearman_rho": round(float(spearmanr(vg, cg)[0]), 3),
            "val_gam_s04": {"mean": round(float(np.mean(vg[:5])), 2), "sd": round(float(np.std(vg[:5], ddof=1)), 2)},
            "corner_gam_s04": {"mean": round(float(np.mean(cg[:5])), 2), "sd": round(float(np.std(cg[:5], ddof=1)), 2)},
        }
        if arm == "M3_corner_m":
            deg_idx = [5, 6, 8]
            conv_idx = [0, 1, 2, 3, 4, 7, 9]
            corrs[arm]["degraded_corner"] = {"mean": round(float(np.mean(cg[deg_idx])), 2), "sd": round(float(np.std(cg[deg_idx], ddof=1)), 2), "vals": [round(float(cg[i]), 2) for i in deg_idx]}
            corrs[arm]["converged_corner"] = {"mean": round(float(np.mean(cg[conv_idx])), 2), "sd": round(float(np.std(cg[conv_idx], ddof=1)), 2)}
            corrs[arm]["s02_corner"] = {"mean": round(float(np.mean(cg[:3])), 2), "sd": round(float(np.std(cg[:3], ddof=1)), 2)}
            corrs[arm]["s39_corner"] = {"mean": round(float(np.mean(cg[3:])), 2), "sd": round(float(np.std(cg[3:], ddof=1)), 2)}
    out["val_vs_corner_correlations"] = corrs
    print(f"  [Val vs Corner corr] {corrs}", flush=True)

    # 2. Exact seeds 1-2 rerun comparison for CV-Base, CV+RBA, CV+Corner
    s12_cmp = {}
    sh = p1["stage2"]["matched_shootout"]
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        s12_cmp[arm] = {}
        for s in (1, 2):
            orig = sh[arm]["seeds"][s]["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
            jp = pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g1_{arm}_s{s}.pkl", "rb"))
            new = jp["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
            s12_cmp[arm][f"s{s}"] = {"orig_gam": round(orig, 4), "rerun_gam": round(new, 4), "abs_diff": round(abs(orig - new), 4)}
    out["seeds12_rerun_check"] = s12_cmp
    print(f"  [Seeds 1-2 rerun parity] {s12_cmp}", flush=True)

    # 3. Missing B0_slv & B0_bates cv/cvv SDs + Table 9 CV+Share arbitrage + Delta-OOB violation magnitudes
    b0_sds = {}
    for k in ("SLV::B0_slv", "BATES::B0_bates"):
        sds = p1["stage1"]["audited"][k]["seeds"]
        b0_sds[k] = {
            gk: {"mean": round(float(np.mean([r["buckets"]["overall"][gk]["rel_rmse"] * 100 for r in sds])), 2),
                 "sd": round(float(np.std([r["buckets"]["overall"][gk]["rel_rmse"] * 100 for r in sds], ddof=1)), 2)}
            for gk in GKEYS
        }
    out["b0_slv_bates_sds"] = b0_sds
    print(f"  [B0 SLV/Bates SDs] {b0_sds}", flush=True)

    # 4. All job lbfgs_evals & train_sec in runs/paper1_review_experiments/jobs/
    eval_tbl = {}
    for fn in sorted((ROOT / "runs/paper1_review_experiments/jobs").glob("*.pkl")):
        r = pickle.load(open(fn, "rb"))
        arm = r["arm"]
        eval_tbl.setdefault(arm, []).append({"seed": r["seed"], "sec": r["train_sec"], "evals": r.get("lbfgs_evals")})
    out["review_jobs_evals_and_sec"] = eval_tbl

    # 5. CV+Share (s0-4) Table 9 arbitrage stats + float64 baseline PDE residual + Delta-OOB magnitudes!
    share_arbs = []
    for s in range(5):
        jp = pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g3_share_s{s}.pkl", "rb"))
        share_arbs.append(jp["arb"])
    out["share_s04_arb"] = {
        "neg_gam_core_mean": round(float(np.mean([a["neg_gam_core_count"] for a in share_arbs])), 2),
        "neg_gam_tot_mean": round(float(np.mean([a["neg_gam_count"] for a in share_arbs])), 2),
        "min_gam_core_mean": float(np.mean([a["min_gam_core"] for a in share_arbs])),
        "min_gam_core_worst": float(np.min([a["min_gam_core"] for a in share_arbs])),
        "cal_core_mean": round(float(np.mean([a["cal_viol_core_count"] for a in share_arbs])), 2),
        "cal_tot_mean": round(float(np.mean([a["cal_viol_count"] for a in share_arbs])), 2),
        "delta_oob_core_mean": round(float(np.mean([a["delta_oob_core_count"] for a in share_arbs])), 2),
        "delta_oob_tot_mean": round(float(np.mean([a["delta_oob_count"] for a in share_arbs])), 2),
    }
    print(f"  [CV+Share s0-4 arb] {out['share_s04_arb']}", flush=True)

    # Check float64 CV-Base Seed 0 PDE residual & Delta-OOB max magnitude on CV-Base/CV+Corner/CV-Full
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    ex_grid = np.exp(xg)
    dom = cvpinn.Domain(v_max=0.5)
    oob_mags = {}
    for tag, ck_path, mode in [
        ("CV_Base_s0", ROOT / "runs/paper1_extra/matched_M3_sech_m_seed0.pt", "base"),
        ("CV_Corner_s0", ROOT / "runs/paper1_extra/matched_M3_corner_m_seed0.pt", "corner"),
        ("CV_Share_s0", ROOT / "runs/paper1_review_experiments/checkpoints/g3_share_s0.pt", "share"),
        ("CV_Full_s0", ROOT / "runs/m3/checkpoints/M3_sech_80_P2_seed0.pt", "base"),
    ]:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        net = m3.FlexMlp(6 if mode == "base" else 7, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        def _u(xx, vv, tt, _n=net, _m=mode):
            feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
            w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
            if _m == "corner":
                feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
            elif _m == "share":
                feats.append(2.0 * (vv * cvpinn.beta(tt, P2)) / torch.clamp(w_raw, min=1e-30) - 1.0)
            z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
            return tt / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0)) * _n(feats)
        pr = p1s.evaluate_all_greeks_and_theta(cvpinn.make_price(_u, P2, "expected"), xg)
        # Delta bounds: 0 <= e^{-x} c_x <= 1  <=>  0 <= c_x <= e^x
        lo_viol = np.maximum(-pr["cx"], 0.0)
        hi_viol = np.maximum(pr["cx"] - ex_grid, 0.0)
        lo_norm = np.maximum(-np.exp(-xg) * pr["cx"], 0.0)
        hi_norm = np.maximum(np.exp(-xg) * pr["cx"] - 1.0, 0.0)
        oob_mags[tag] = {
            "max_cx_oob": float(max(lo_viol.max(), hi_viol.max())),
            "max_delta_oob": float(max(lo_norm.max(), hi_norm.max())),
        }
    out["delta_oob_magnitudes"] = oob_mags
    # Float64 CV-Base seeds 0-2 final weighted PDE res mean from stage2 / g1
    f64_res_s02 = [math.sqrt(float(sh["M3_sech_m"]["seeds"][s]["lbfgs_loss"])) for s in (0, 1, 2)]
    out["cv_base_float64_res_rms_s02"] = {"mean": float(np.mean(f64_res_s02)), "vals": f64_res_s02}
    print(f"  [Delta-OOB mags] {oob_mags}", flush=True)
    print(f"  [Float64 CV-Base res RMS s0-2] {out['cv_base_float64_res_rms_s02']}", flush=True)
    return out


def part5_remarks_analytical_verification() -> dict:
    print("\n=== [5/6] Reproducible verification of Remarks 1 & 2 analytical identities ===", flush=True)
    out = {}

    # 1. Exact source factorization: F_exp = s * phi(d2) * [-0.5*rho*xi*d2 + (xi^2/8)*(beta/sqrt(w_exp))*(d1*d2 - 1)]
    rng = np.random.default_rng(42)
    x = torch.tensor(rng.uniform(-2.0, 2.0, 2000), dtype=torch.float64)
    v = torch.tensor(rng.uniform(0.0, 0.5, 2000), dtype=torch.float64)
    tau = torch.tensor(rng.uniform(1e-4, 2.0, 2000), dtype=torch.float64)
    src_direct = cvpinn.source(x, v, tau, P2, "expected")
    be = cvpinn.beta(tau, P2)
    w = torch.clamp(cvpinn.total_variance(v, tau, P2, "expected"), min=1e-30)
    sw = torch.sqrt(w)
    s = (v * be) / w
    d1 = x / sw + 0.5 * sw
    d2 = d1 - sw
    phi2 = torch.where(torch.abs(d2) <= 38.0, cvpinn.npdf(d2), torch.zeros_like(d2))
    src_fact = s * phi2 * (-0.5 * P2.rho * P2.xi * d2 + 0.125 * (P2.xi**2) * (be / sw) * (d1 * d2 - 1.0))
    out["source_factorization_max_abs_diff"] = float(torch.max(torch.abs(src_direct - src_fact)).item())

    # 2. Corner profile 2-group invariance: V(z, zeta) depends only on g1 = rho*xi/sqrt(kappa*theta) and g2 = xi^2/(kappa*theta)
    # Test 4 distinct (kappa, theta, xi, rho) tuples sharing P2's g1 and g2!
    g1_ref = P2.rho * P2.xi / math.sqrt(P2.kappa * P2.theta)
    g2_ref = (P2.xi ** 2) / (P2.kappa * P2.theta)
    # Scale (kappa*theta) by lambda_s in {0.25, 1.0, 4.0, 9.0} -> xi scales by sqrt(lambda_s), rho stays fixed!
    test_tuples = [
        (P2.kappa, P2.theta, P2.xi, P2.rho),
        (0.75, 0.02, P2.xi * 0.5, P2.rho),       # kt = 0.015 (0.25x)
        (3.0, 0.08, P2.xi * 2.0, P2.rho),        # kt = 0.24 (4x)
        (4.5, 0.12, P2.xi * 3.0, P2.rho),        # kt = 0.54 (9x)
    ]
    tau_small = 1e-4
    zs_c = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    zetas_c = [0.0, 0.5, 2.0]
    profiles = []
    for tup in test_tuples:
        kt = tup[0] * tup[1]
        prof = []
        for zt in zetas_c:
            vv = zt * kt * tau_small
            xg_t, ref_t = hgv.heston_eval_grid(tup, taus=(tau_small,), vs=(vv,), zs=tuple(zs_c.tolist()))
            bs_t = af.bs_carrier_6out_points(xg_t[0, 0, :], np.full_like(zs_c, vv), np.full_like(zs_c, tau_small), tup[0], tup[1])
            V_val = (ref_t["c"][0, 0, :] - bs_t["c"]) / (tau_small * math.sqrt(kt))
            prof.append(V_val)
        profiles.append(np.stack(prof, axis=0))
    max_v_diff = max(float(np.max(np.abs(p_arr - profiles[0]))) for p_arr in profiles[1:])
    out["corner_profile_2group_invariance"] = {
        "g1_rho_xi_over_sqrt_kt": round(g1_ref, 4),
        "g2_xi2_over_kt": round(g2_ref, 4),
        "tau_test": tau_small,
        "max_abs_diff_across_4_tuples": round(max_v_diff, 6),
        "V_at_zeta0_z_m1_0_p1": [round(float(profiles[0][0, i]), 5) for i in (1, 2, 3)],
    }

    # 3. Taylor relative truncation errors (float64 & float32)
    def taylor_rel_err(u: float, n_terms: int) -> float:
        # Exact (u + exp(-u) - 1) = sum_{k=2}^inf (-1)^k u^k / k!
        # Using 50-digit-like precision via math.expm1? For u=0.05 use 20-term sum as exact truth
        exact = sum(((-1.0) ** k) * (u ** k) / math.factorial(k) for k in range(2, 25))
        approx = sum(((-1.0) ** k) * (u ** k) / math.factorial(k) for k in range(2, 2 + n_terms))
        return abs(approx - exact) / abs(exact)
    # float32 direct u + expm1(-u) relative error at u = 1e-3 and u = 0.05
    f32_err = {}
    for u_val in (1e-3, 0.05):
        exact = sum(((-1.0) ** k) * (u_val ** k) / math.factorial(k) for k in range(2, 25))
        u32 = np.float32(u_val)
        val32 = float(u32 + np.expm1(-u32))
        f32_err[str(u_val)] = abs(val32 - exact) / abs(exact)
    out["taylor_checks"] = {
        "u005_rel_4terms": taylor_rel_err(0.05, 4),
        "u005_rel_6terms": taylor_rel_err(0.05, 6),
        "u005_rel_7terms": taylor_rel_err(0.05, 7),
        "u005_rel_8terms": taylor_rel_err(0.05, 8),
        "float32_direct_rel_err": f32_err,
    }

    # 4. Wing sech, v_max density drop, P2 wing min Gamma, 10D Bates corner, eta vs 2s-1 v=0 slopes
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    p2_wing_min_gam = float(np.min(d_p2["gam"]))
    w_b10_ext = float(hgv.w_exp_stable(1.0, 2.0, 0.3, 0.42))
    z_b10_ext = 2.5 / math.sqrt(w_b10_ext)
    out["misc_verified_constants"] = {
        "sech_2": round(1.0 / math.cosh(2.0), 4),
        "sech_25": round(1.0 / math.cosh(2.5), 4),
        "sech_3": round(1.0 / math.cosh(3.0), 4),
        "vmax1_density_drop_pct": round((1.0 - 0.5 ** 0.4) * 100.0, 2),
        "p2_wing_min_gam": p2_wing_min_gam,
        "bates10d_corner_w_exp": round(w_b10_ext, 4),
        "bates10d_corner_z_at_x25": round(z_b10_ext, 4),
        "bates10d_corner_sech_035z": round(1.0 / math.cosh(0.35 * z_b10_ext), 4),
        "eta_slope_reduction_tau0005_pct": round((1.0 - (P2.kappa * P2.theta * 0.005) / (P2.kappa * P2.theta * 0.005 + 1e-4)) * 100.0, 2),
        "eta_slope_reduction_tau005_pct": round((1.0 - (P2.kappa * P2.theta * 0.05) / (P2.kappa * P2.theta * 0.05 + 1e-4)) * 100.0, 2),
    }
    print(f"  [Source factorization diff] {out['source_factorization_max_abs_diff']:.2e}", flush=True)
    print(f"  [Corner 2-group invariance] {out['corner_profile_2group_invariance']}", flush=True)
    print(f"  [Taylor checks] {out['taylor_checks']}", flush=True)
    print(f"  [Misc constants] {out['misc_verified_constants']}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    report = {
        "part1_cos_and_chebyshev": part1_cos_and_chebyshev(),
        "part2_table3_and_gate_g1": part2_table3_and_gate_g1(),
        "part3_ntk_and_residual_coupling": part3_ntk_and_residual_coupling(),
        "part4_forensics_table13_and_sd_gaps": part4_forensics_table13_and_sd_gaps(),
        "part5_remarks_analytical_verification": part5_remarks_analytical_verification(),
    }
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path = ROOT / "runs/paper1_round2_fast_audits.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[ALL DONE] Wrote {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
