"""paper1_jcp_pde_study.py - Comprehensive JCP PDE/PIDE Numerical Study Suite for Paper 1.

Produces `runs/paper1_jcp_pde_report.json` and 6 publication-grade vector PDF figures
under `paper/papers/figs_p1/` without altering any existing `runs/*.json` or `runs/ref_grids/*.npz`.

Stages (independently cached in /tmp/paper1_jcp_cache.pkl):
  1. Full checkpoint forensic re-audit (all existing P1/P2/TD/SLV/Bates checkpoints),
     full 6-output TD ADI oracle (adding Vega & Volga), calendar-spread arbitrage audit,
     true worst-seed min Gamma, L_inf max errors, and genuine independent Put-PDE parity check.
  2. Exact NTK / Gauss-Newton Hessian eigenvalue spectrum & condition-number diagnostic
     + compute- & width-matched 4x80 modern PINN shootout on P2 (8 arms x 3 seeds:
     B0_rar80, A0_intr_rar80, M3_sech_m, M3_rba_m, M3_rad_m, M3_ff_mod_m, M3_gpinn_m, M3_corner_m).
  3. Missing multi-seed benchmarks: M3_sech_80 (n=3) on P1 and TD, B0_bates (seeds 1-2 -> n=3),
     and extended multi-seed alpha sweep (alpha in {0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20}, n=3).
  4. Bates quadrature refinement study (16-GH, 32-GH, 64-GH, Split-GL-32 gate & trained M3_bates),
     log-log collocation (N_int) & width (W) convergence scaling on P2 (L2 and L_inf),
     and generalized non-unit ATM Heston-SLV verification (L(0, tau) != 1, Prop. 3 extension).
  5. Honest single-thread-consistent (6-thread) Pareto, cached 2D ADI + RectBivariateSpline
     benchmark, and high-dimensional parametric scaling (7D Heston & 10D Bates manifolds vs
     tensor-grid Chebyshev/ADI across d_param in {0, 1, 2, 4, 7}).
  6. Generate 6 dedicated vector PDF figures under paper/papers/figs_p1/.
"""

import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import dataclasses
import json
import math
import os
import pickle
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import solve_banded
import torch
from torch import nn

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
import heston_adi_2d as adi
import heston_grid_vec as hgv

# Use 2 threads per independent subprocess worker (4 concurrent subprocesses = 8 cores, zero deadlock!)
torch.set_num_threads(2)

CACHE_PATH = "/tmp/paper1_jcp_cache.pkl"
JOB_CACHE_DIR = "/tmp/paper1_jcp_jobs"
OUT_JSON = os.path.join("runs", "paper1_jcp_pde_report.json")
FIG_DIR = os.path.join("paper", "papers", "figs_p1")
EXTRA_CKPT_DIR = os.path.join("runs", "paper1_extra")


def _run_jobs_subproc(specs, max_workers=4, on_done=None):
    """Deadlock-free parallel job runner using independent OS subprocesses + disk caching.
    Each item in specs is (fn_name, payload, job_key, meta).
    Returns list of (meta, result) in completion order.
    """
    os.makedirs(JOB_CACHE_DIR, exist_ok=True)
    results = []
    pending = []
    for fn_name, payload, job_key, meta in specs:
        out_pkl = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        if os.path.exists(out_pkl):
            with open(out_pkl, "rb") as f:
                res = pickle.load(f)
            results.append((meta, res))
            if on_done:
                on_done(meta, res, True)
        else:
            pending.append((fn_name, payload, job_key, meta, out_pkl))

    running = []  # list of (Popen, in_pkl, out_pkl, job_key, meta)
    idx = 0
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < max_workers:
            fn_name, payload, job_key, meta, out_pkl = pending[idx]
            idx += 1
            in_pkl = os.path.join(JOB_CACHE_DIR, f"{job_key}.in.pkl")
            with open(in_pkl, "wb") as f:
                pickle.dump((fn_name, payload), f)
            env = os.environ.copy()
            for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[v] = "2"
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker-in", in_pkl, "--worker-out", out_pkl],
                env=env,
            )
            running.append((proc, in_pkl, out_pkl, job_key, meta))

        still = []
        for proc, in_pkl, out_pkl, job_key, meta in running:
            ret = proc.poll()
            if ret is None:
                still.append((proc, in_pkl, out_pkl, job_key, meta))
            else:
                if ret != 0:
                    raise RuntimeError(f"Worker subprocess failed for {job_key} with exit code {ret}")
                if os.path.exists(in_pkl):
                    os.remove(in_pkl)
                with open(out_pkl, "rb") as f:
                    res = pickle.load(f)
                results.append((meta, res))
                if on_done:
                    on_done(meta, res, False)
        running = still
        if running:
            time.sleep(0.25)
    return results

P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
TD_DEFAULT = tdmod.default_td_heston()
SLV_DEFAULT = slvmod.HestonSLV()
BATES_DEFAULT = bmod.BatesSVJ()


# ==============================================================================
# Core Evaluators, Arbitrage Audits & Cache Helpers
# ==============================================================================

def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    return {}


def save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(cache, f)
    os.replace(tmp, CACHE_PATH)


def evaluate_all_greeks_and_theta(price_fn, x_grid_np, taus=hgv.EVAL_TAUS, vs=hgv.EVAL_VS):
    """Evaluates c, cx, gam, cv, cxv, cvv, and ctau (calendar derivative) by float64 autograd."""
    shape = x_grid_np.shape
    t_arr = np.broadcast_to(np.asarray(taus, dtype=np.float64)[:, None, None], shape).ravel()
    v_arr = np.broadcast_to(np.asarray(vs, dtype=np.float64)[None, :, None], shape).ravel()
    x_arr = np.asarray(x_grid_np, dtype=np.float64).ravel()

    x = torch.tensor(x_arr, dtype=torch.float64, requires_grad=True)
    v = torch.tensor(v_arr, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(t_arr, dtype=torch.float64, requires_grad=True)

    c = price_fn(x, v, tau)
    c_x, c_v, c_tau = torch.autograd.grad(
        c, (x, v, tau), torch.ones_like(c), create_graph=True, retain_graph=True, allow_unused=True
    )
    c_x = torch.zeros_like(x) if c_x is None else c_x
    c_v = torch.zeros_like(v) if c_v is None else c_v
    c_tau = torch.zeros_like(tau) if c_tau is None else c_tau
    if c_x.requires_grad:
        c_xx, c_xv = torch.autograd.grad(
            c_x, (x, v), torch.ones_like(c_x), create_graph=False, retain_graph=True, allow_unused=True
        )
        c_xx = torch.zeros_like(x) if c_xx is None else c_xx
        c_xv = torch.zeros_like(v) if c_xv is None else c_xv
    else:
        c_xx, c_xv = torch.zeros_like(x), torch.zeros_like(v)
    if c_v.requires_grad:
        c_vv = torch.autograd.grad(c_v, v, torch.ones_like(c_v), create_graph=False, allow_unused=True)[0]
        c_vv = torch.zeros_like(v) if c_vv is None else c_vv
    else:
        c_vv = torch.zeros_like(v)

    gam = c_xx - c_x
    return {
        k: t.detach().cpu().numpy().reshape(shape)
        for k, t in (("c", c), ("cx", c_x), ("gam", gam), ("cv", c_v), ("cxv", c_xv), ("cvv", c_vv), ("ctau", c_tau))
    }


def audit_full_arbitrage(pred, ref, x_grid_np):
    """Complete static & calendar no-arbitrage audit + L2/Linf/percentile metrics."""
    payoff = np.maximum(np.exp(x_grid_np) - 1.0, 0.0)
    ex = np.exp(x_grid_np)
    gam = pred["gam"]
    c = pred["c"]
    cx = pred["cx"]
    ctau = pred["ctau"]

    arb = {
        "neg_gam_count": int((gam < 0.0).sum()),
        "neg_gam_core_count": int((gam[:, :, 4:21] < 0.0).sum()),  # |z| <= 2 (595 nodes)
        "min_gam": float(gam.min()),
        "min_gam_core": float(gam[:, :, 4:21].min()),
        "floor_viol_count": int((c < payoff - 1e-6).sum()),
        "floor_viol_core_count": int((c[:, :, 4:21] < payoff[:, :, 4:21] - 1e-6).sum()),
        "min_c_minus_payoff": float((c - payoff).min()),
        "delta_oob_count": int(((cx < -1e-6) | (cx > ex + 1e-6)).sum()),
        "cal_viol_count": int((ctau < -1e-6).sum()),
        "cal_viol_core_count": int((ctau[:, :, 4:21] < -1e-6).sum()),
        "min_ctau": float(ctau.min()),
    }
    buckets = t2.score_all_six_buckets(pred, ref)
    dist = {}
    for k in ("c", "cx", "gam", "cv", "cxv", "cvv"):
        if k not in pred or k not in ref:
            continue
        ae = np.abs(pred[k] - ref[k])
        dist[k] = {
            "mae": float(np.mean(ae)),
            "p95_abs": float(np.percentile(ae, 95)),
            "p99_abs": float(np.percentile(ae, 99)),
            "max_abs": float(np.max(ae)),
        }
    return buckets, arb, dist


def aggregate_seed_audits(seed_records):
    """Aggregates per-seed audits with mean/SD AND true worst-seed min Gamma & calendar stats."""
    n = len(seed_records)
    keys6 = ("c", "cx", "gam", "cv", "cxv", "cvv")
    ov_mean, ov_sd, ov_max_abs_mean = {}, {}, {}
    for k in keys6:
        vals = [r["buckets"]["overall"][k]["rel_rmse"] for r in seed_records if k in r["buckets"]["overall"]]
        if vals:
            ov_mean[k] = float(np.mean(vals))
            ov_sd[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ov_max_abs_mean[k] = float(np.mean([r["buckets"]["overall"][k]["max_abs"] for r in seed_records]))
    b_summary = {}
    for bname in ("overall", "short_mat", "low_var", "mod_var", "short_low_var", "short_mod_var"):
        b_summary[bname] = {}
        for k in keys6:
            vals = [r["buckets"][bname][k]["rel_rmse"] for r in seed_records if k in r["buckets"][bname]]
            if vals:
                b_summary[bname][k] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "max_abs_mean": float(np.mean([r["buckets"][bname][k]["max_abs"] for r in seed_records])),
                }
    arb_keys = (
        "neg_gam_count", "neg_gam_core_count", "floor_viol_count", "floor_viol_core_count",
        "delta_oob_count", "cal_viol_count", "cal_viol_core_count",
    )
    arb_agg = {k: float(np.mean([r["arb"][k] for r in seed_records])) for k in arb_keys}
    arb_agg["min_gam_mean"] = float(np.mean([r["arb"]["min_gam"] for r in seed_records]))
    arb_agg["min_gam_worst"] = float(np.min([r["arb"]["min_gam"] for r in seed_records]))
    arb_agg["min_gam_core_worst"] = float(np.min([r["arb"]["min_gam_core"] for r in seed_records]))
    arb_agg["min_ctau_worst"] = float(np.min([r["arb"]["min_ctau"] for r in seed_records]))
    arb_agg["min_c_minus_payoff_worst"] = float(np.min([r["arb"]["min_c_minus_payoff"] for r in seed_records]))

    gam_dist = {
        stat: float(np.mean([r["dist"]["gam"][stat] for r in seed_records]))
        for stat in ("mae", "p95_abs", "p99_abs", "max_abs")
    }
    train_secs = [r["train_sec"] for r in seed_records if r.get("train_sec") is not None]
    return {
        "n_seeds": n,
        "overall_mean": ov_mean,
        "overall_sd": ov_sd,
        "overall_max_abs_mean": ov_max_abs_mean,
        "buckets": b_summary,
        "arb": arb_agg,
        "gam_dist": gam_dist,
        "train_sec_mean": float(np.mean(train_secs)) if train_secs else None,
        "train_sec_sd": float(np.std(train_secs, ddof=1)) if len(train_secs) > 1 else 0.0,
        "seeds": seed_records,
    }


def eval_adi_td_6out(td_obj, x_eval_grid, nx=600, nv=300, dt_scale=1, rannacher_steps=4):
    """Runs 2D Hundsdorfer-Verwer ADI for TD Heston and exports ALL 6 outputs (incl. Vega & Volga)."""
    t0 = time.perf_counter()
    xg, vg, snaps = adi.solve_adi_heston(
        td_obj.params_at, hgv.EVAL_TAUS, nx=nx, nv=nv, dt_scale=dt_scale, rannacher_steps=rannacher_steps
    )
    out = {k: np.zeros(x_eval_grid.shape, dtype=np.float64) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    for it, tau in enumerate(hgv.EVAL_TAUS):
        spl = RectBivariateSpline(vg, xg, snaps[float(tau)], kx=3, ky=3)
        for iv, vv in enumerate(hgv.EVAL_VS):
            xs_row = x_eval_grid[it, iv, :]
            vv_arr = np.full_like(xs_row, float(vv))
            out["c"][it, iv, :] = spl(vv_arr, xs_row, dx=0, dy=0, grid=False)
            cx_v = spl(vv_arr, xs_row, dx=0, dy=1, grid=False)
            cxx_v = spl(vv_arr, xs_row, dx=0, dy=2, grid=False)
            out["cx"][it, iv, :] = cx_v
            out["gam"][it, iv, :] = cxx_v - cx_v
            out["cv"][it, iv, :] = spl(vv_arr, xs_row, dx=1, dy=0, grid=False)
            out["cxv"][it, iv, :] = spl(vv_arr, xs_row, dx=1, dy=1, grid=False)
            out["cvv"][it, iv, :] = spl(vv_arr, xs_row, dx=2, dy=0, grid=False)
    return out, time.perf_counter() - t0


def load_existing_checkpoint_price_fn(kind, arm, regime, seed):
    """Reconstructs exact callable price_fn + n_params + logged train_sec from existing checkpoints."""
    dom = cvpinn.Domain(v_max=0.5)
    p = P1 if regime == "P1" else P2
    if kind == "tier1":
        ck = torch.load(os.path.join("runs", "checkpoints", f"{arm}_{regime}_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", f"{arm}_{regime}_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                j = json.load(f)
                tsec = float(j.get("adam_sec", 0.0)) + float(j.get("lbfgs_sec", 0.0))
        if arm == "B0":
            net = cvpinn.Mlp(3, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            return (lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))), net, tsec
        elif arm == "A1":
            dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
            net = cvpinn.Mlp(4, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            u = cvpinn.make_correction(net, p, dom_a1, "spot", use_z=True)
            return cvpinn.make_price(u, p, "spot"), net, tsec
        else:  # M1, A2a, A2b
            net = cvpinn.Mlp(4, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            u = cvpinn.make_correction(net, p, dom, "expected", use_z=True)
            return cvpinn.make_price(u, p, "expected"), net, tsec
    elif kind == "tier1_td":
        ck = torch.load(os.path.join("runs", "td", "checkpoints", f"{arm}_TD_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", "td", f"{arm}_TD_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                j = json.load(f)
                tsec = float(j.get("adam_sec", 0.0)) + float(j.get("lbfgs_sec", 0.0))
        if arm == "B0_td":
            net = cvpinn.Mlp(3, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            return (lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))), net, tsec
        elif arm == "A1_td":
            dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
            net = cvpinn.Mlp(4, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            u = tdmod.make_correction_td(net, TD_DEFAULT, dom_a1, "spot")
            return tdmod.make_price_td(u, TD_DEFAULT, "spot"), net, tsec
        else:
            net = cvpinn.Mlp(4, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            u = tdmod.make_correction_td(net, TD_DEFAULT, dom, "expected")
            return tdmod.make_price_td(u, TD_DEFAULT, "expected"), net, tsec
    elif kind == "tier2":
        ck = torch.load(os.path.join("runs", "tier2", "checkpoints", f"{arm}_{regime}_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", "tier2", f"{arm}_{regime}_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                j = json.load(f)
                tsec = float(j.get("adam_sec", 0.0)) + float(j.get("lbfgs_sec", 0.0))
        cfg = ck.get("config", None)
        if cfg is None:
            if arm == "A0_intr":
                cfg = {"intrinsic": True, "width": 64, "depth": 4}
            elif arm == "M1_noz":
                cfg = {"use_z": False, "extra_scales": False, "width": 64, "depth": 4}
            else:
                cfg = {"use_z": True, "extra_scales": True, "no_z2": True, "z2": False, "width": 80, "depth": 4}
        if regime == "TD":
            net = t2.build_net_from_cfg(cfg)
            net.load_state_dict(ck["state_dict"])
            u = t2.make_correction_tier2(net, TD_DEFAULT, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=True)
            return tdmod.make_price_td(u, TD_DEFAULT, "expected"), net, tsec
        if cfg.get("intrinsic"):
            net = cvpinn.Mlp(3, width=cfg["width"], depth=cfg["depth"])
        else:
            net = t2.build_net_from_cfg(cfg)
        net.load_state_dict(ck["state_dict"])
        return t2._make_price_from_net_t2(cfg, net, p, v_max=0.5), net, tsec
    elif kind == "m3":
        ck = torch.load(os.path.join("runs", "m3", "checkpoints", f"{arm}_{regime}_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", "m3", f"{arm}_{regime}_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                tsec = float(json.load(f).get("train_sec", 0.0))
        cfg = ck["config"]
        net = m3.build_m3_net(cfg)
        net.load_state_dict(ck["state_dict"])
        p_or_td = TD_DEFAULT if regime == "TD" else (P1 if regime == "P1" else P2)
        return m3.make_m3_price_from_net(cfg, net, p_or_td, v_max=0.5, is_td=(regime == "TD")), net, tsec
    elif kind == "slv":
        ck = torch.load(os.path.join("runs", "slv", "checkpoints", f"{arm}_SLV_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", "slv", f"{arm}_SLV_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                tsec = float(json.load(f).get("train_sec", 0.0))
        if arm == "B0_slv":
            net = cvpinn.Mlp(3, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            return (lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))), net, tsec
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        u = m3._make_m3_u(net, SLV_DEFAULT.to_heston(), dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35}, is_td=False)
        return cvpinn.make_price(u, SLV_DEFAULT.to_heston(), "expected"), net, tsec
    elif kind == "bates":
        ck = torch.load(os.path.join("runs", "bates", f"{arm}_BATES_seed{seed}.pt"), map_location="cpu", weights_only=False)
        jpath = os.path.join("runs", "bates", f"{arm}_BATES_seed{seed}.json")
        tsec = None
        if os.path.exists(jpath):
            with open(jpath) as f:
                tsec = float(json.load(f).get("train_sec", 0.0))
        if arm == "B0_bates":
            net = cvpinn.Mlp(3, width=64, depth=4)
            net.load_state_dict(ck["state_dict"])
            return (lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))), net, tsec
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        u = m3._make_m3_u(net, BATES_DEFAULT.to_heston(), dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35}, is_td=False)
        return (lambda x, v, tau: bmod.merton_carrier_expected(x, v, tau, BATES_DEFAULT) + u(x, v, tau)), net, tsec
    raise ValueError(f"Unknown kind {kind}")


# ==============================================================================
# Stage 1: Checkpoint Re-Audit + 6-Output TD ADI + Genuine Put-PDE Parity
# ==============================================================================

def _bs_put(x, w):
    """Exact normalized Black-Scholes put p(x, w) = Phi(-d2) - e^x Phi(-d1) = b_call - (e^x - 1)."""
    w_safe = torch.clamp(w, min=1e-30)
    s = torch.sqrt(w_safe)
    d1 = x / s + 0.5 * s
    d2 = d1 - s
    val = cvpinn.ncdf(-d2) - torch.exp(x) * cvpinn.ncdf(-d1)
    return torch.where(w <= 1e-30, torch.relu(1.0 - torch.exp(x)), val)


def _train_independent_put_p2(seed=100):
    """Trains an independent European Put CV-PINN on P2 for non-tautological put-call parity check."""
    # Keep NTK diagnostic at 1 thread so parent OpenMP pool never conflicts with spawned workers!
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dom = cvpinn.Domain(v_max=0.5)
    p = P2

    # Pre-training Gate G2_put: verify L[b_put(x, w_exp)] + F_exp == 0 directly by autograd!
    xg_t, vg_t, tg_t = cvpinn.sample_with_vmin(2048, 128, dom, gen)
    lhs_put = cvpinn.operator(lambda a, b, c: _bs_put(a, cvpinn.total_variance(b, c, p, "expected")), xg_t, vg_t, tg_t, p)
    rhs_put = -cvpinn.source(xg_t, vg_t, tg_t, p, "expected")
    gate2_put = float((lhs_put - rhs_put).abs().max().item())

    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
    cfg = {"extra_scales": True, "z2": False, "sech_alpha": 0.35}
    u_put = m3._make_m3_u(net, p, dom, cfg, is_td=False)
    put_fn = lambda x, v, tau: _bs_put(x, cvpinn.total_variance(v, tau, p, "expected")) + u_put(x, v, tau)

    ckpt_p = os.path.join(EXTRA_CKPT_DIR, f"M3_sech_80_put_P2_seed{seed}.pt")
    if os.path.exists(ckpt_p):
        ckp = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        net.load_state_dict(ckp["state_dict"])
        tsec = float(ckp.get("train_sec", 300.0))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
        t0 = time.perf_counter()
        for _ in range(2000):
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = cvpinn.operator(u_put, x, v, tau, p) - cvpinn.source(x, v, tau, p, "expected")
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u_put(xe, ve, te) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        for rd in range(1, 3):
            lx, lv, lt = t2.sample_stratified_z(12288, 768, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            if rd >= 2:
                xp, vp, tp = t2.sample_stratified_z(32768, 2048, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
                scs = []
                for i0 in range(0, len(xp), 8192):
                    sli = slice(i0, i0 + 8192)
                    rc = cvpinn.operator(u_put, xp[sli], vp[sli], tp[sli], p) - cvpinn.source(xp[sli], vp[sli], tp[sli], p, "expected")
                    with torch.no_grad():
                        scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
                top_i = torch.topk(torch.cat(scs), k=3072).indices
                lx = torch.cat([lx, xp[top_i].detach()])
                lv = torch.cat([lv, vp[top_i].detach()])
                lt = torch.cat([lt, tp[top_i].detach()])
            lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
            src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = cvpinn.operator(u_put, lx, lv, lt, p) - src_c
                return ((lw * rl) ** 2).mean() + (u_put(lxe, lve, lte) ** 2).mean()
            m3._run_lbfgs_logged(net, lloss, 600, history_size=80, log_every=300)
        tsec = time.perf_counter() - t0
        os.makedirs(EXTRA_CKPT_DIR, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "seed": seed, "train_sec": round(tsec, 2)}, ckpt_p)

    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg = d_p2["x_grid"]
    ex = np.exp(xg)
    ref_put = {
        "c": d_p2["c"] - (ex - 1.0),
        "cx": d_p2["cx"] - ex,
        "gam": d_p2["gam"],
        "cv": d_p2["cv"],
        "cxv": d_p2["cxv"],
        "cvv": d_p2["cvv"],
    }
    pred_put = evaluate_all_greeks_and_theta(put_fn, xg)
    put_buckets = t2.score_all_six_buckets(pred_put, ref_put)

    # Compare against all 3 independent Call M3_sech_80 seeds
    parity_max_errs, parity_rmse_errs, parity_core_max = [], [], []
    for s_call in (0, 1, 2):
        call_fn, _, _ = load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", s_call)
        pred_call = evaluate_all_greeks_and_theta(call_fn, xg)
        diff = np.abs(pred_call["c"] - pred_put["c"] - (ex - 1.0))
        parity_max_errs.append(float(diff.max()))
        parity_rmse_errs.append(float(np.sqrt(np.mean(diff ** 2))))
        parity_core_max.append(float(diff[:, :, 4:21].max()))

    return {
        "gate2_put": gate2_put,
        "train_sec": round(tsec, 2),
        "put_overall_rel_rmse": {k: float(put_buckets["overall"][k]["rel_rmse"]) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")},
        "parity_max_abs_vs_call_seeds": parity_max_errs,
        "parity_max_abs_mean": float(np.mean(parity_max_errs)),
        "parity_core_max_abs_mean": float(np.mean(parity_core_max)),
        "parity_rmse_mean": float(np.mean(parity_rmse_errs)),
    }


def _td_adi_worker(args):
    nx, nv, dt_scale, rann = args
    d_td = np.load(os.path.join("runs", "ref_grids", "TD_ADI.npz"))
    xg = d_td["x_grid"]
    out, sec = eval_adi_td_6out(TD_DEFAULT, xg, nx=nx, nv=nv, dt_scale=dt_scale, rannacher_steps=rann)
    return out, sec


def run_stage1(cache):
    if "stage1" in cache:
        print("[Stage 1] Loaded from cache.", flush=True)
        return cache["stage1"]
    print("[Stage 1] Exporting 6-output TD ADI, re-auditing all existing checkpoints, and running independent Put-PDE parity...", flush=True)
    t0 = time.perf_counter()

    # Run TD ADI 600x300, TD ADI 800x400, and Independent Put-PDE via deadlock-free subprocesses!
    s1_specs = [
        ("_td_adi_worker", (600, 300, 1, 4), "s1_td_med", "med"),
        ("_td_adi_worker", (800, 400, 2, 8), "s1_td_fine", "fine"),
        ("_train_independent_put_p2", 100, "s1_put_p2", "put"),
    ]
    s1_res = dict(_run_jobs_subproc(s1_specs, max_workers=3))
    td_med, td_med_sec = s1_res["med"]
    td_fine, td_fine_sec = s1_res["fine"]
    put_parity = s1_res["put"]

    td_mf_conv = t2.score_all_six_buckets(td_med, td_fine)
    print(
        f"  [TD ADI 6-out] Med ({td_med_sec:.1f}s) vs Fine ({td_fine_sec:.1f}s): "
        f"c={td_mf_conv['overall']['c']['rel_rmse']:.2e}, gam={td_mf_conv['overall']['gam']['rel_rmse']:.2e}, "
        f"cv={td_mf_conv['overall']['cv']['rel_rmse']:.2e}, cxv={td_mf_conv['overall']['cxv']['rel_rmse']:.2e}, "
        f"cvv={td_mf_conv['overall']['cvv']['rel_rmse']:.2e}",
        flush=True,
    )
    print(
        f"  [Put-PDE Parity] G2_put={put_parity['gate2_put']:.2e}, put_gam={put_parity['put_overall_rel_rmse']['gam']:.4f}, "
        f"independent |c_phi - p_psi - (e^x-1)| max={put_parity['parity_max_abs_mean']:.2e} (core={put_parity['parity_core_max_abs_mean']:.2e}, rmse={put_parity['parity_rmse_mean']:.2e})",
        flush=True,
    )

    # Load all reference grids
    d_p1 = np.load(os.path.join("runs", "ref_grids", "P1.npz"))
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    d_td = np.load(os.path.join("runs", "ref_grids", "TD_ADI.npz"))
    d_slv = np.load(os.path.join("runs", "ref_grids", "SLV_ADI.npz"))
    xg_bates, ref_bates = bmod.bates_eval_grid(BATES_DEFAULT)

    refs = {
        "P1": (d_p1["x_grid"], {k: d_p1[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}),
        "P2": (d_p2["x_grid"], {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}),
        "TD": (d_td["x_grid"], td_fine),
        "SLV": (d_slv["x_grid"], {k: d_slv[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}),
        "BATES": (xg_bates, ref_bates),
    }

    # Exact G2 & G3 Bates clarification (analytic vs 16-GH)
    dom = cvpinn.Domain(v_max=0.5)
    g2_bates_an = bmod.gate2_bates_analytic(BATES_DEFAULT, dom, n=1024, seed=0)
    bp0 = bmod.BatesSVJ(BATES_DEFAULT.kappa, BATES_DEFAULT.theta, 0.0, BATES_DEFAULT.rho,
                        BATES_DEFAULT.lam, BATES_DEFAULT.mu_j, BATES_DEFAULT.sig_j, BATES_DEFAULT.n_merton)
    gen0 = torch.Generator().manual_seed(0)
    xt, vt, tt = cvpinn.sample_with_vmin(1024, 64, dom, gen0)
    g3_bates_src = float(bmod.source_bates(xt, vt, torch.clamp(tt, min=0.02), bp0).abs().max().item())
    g3_bates_an = bmod.gate2_bates_analytic(bp0, dom, n=1024, seed=0)
    g3_bates_gh16 = bmod.gate3_bates(BATES_DEFAULT, dom, n=1024, seed=0)

    # Audit every existing checkpoint
    torch.set_num_threads(6)
    audit_specs = [
        ("P1", "tier1", "B0", [0, 1, 2, 3, 4]),
        ("P1", "tier1", "A1", [0, 1, 2, 3, 4]),
        ("P1", "tier1", "M1", [0, 1, 2, 3, 4]),
        ("P1", "tier2", "M2_zv_lw", [0, 1, 2, 3, 4]),
        ("P1", "m3", "M3_rar_80", [0, 1, 2]),
        ("P2", "tier2", "A0_intr", [0]),
        ("P2", "tier1", "B0", [0, 1, 2, 3, 4]),
        ("P2", "tier2", "M1_noz", [0]),
        ("P2", "tier1", "A1", [0, 1, 2, 3, 4]),
        ("P2", "tier1", "M1", [0, 1, 2, 3, 4]),
        ("P2", "tier1", "A2a", [0, 1, 2, 3, 4]),
        ("P2", "tier1", "A2b", [0, 1, 2, 3, 4]),
        ("P2", "tier2", "M2_zv_lw", [0, 1, 2, 3, 4]),
        ("P2", "m3", "M3_rar_80", [0, 1, 2]),
        ("P2", "m3", "M3_rar_112", [0]),
        ("P2", "m3", "M3_rar_112_arb", [0]),
        ("P2", "m3", "M3_rar_112_silu", [0]),
        ("P2", "m3", "M3_sech_80", [0, 1, 2]),
        ("P2", "m3", "M3_sech_a020", [0]),
        ("P2", "m3", "M3_sech_a050", [0]),
        ("TD", "tier1_td", "B0_td", [0, 1, 2, 3, 4]),
        ("TD", "tier1_td", "A1_td", [0, 1, 2, 3, 4]),
        ("TD", "tier1_td", "M1_td", [0, 1, 2, 3, 4]),
        ("TD", "tier1_td", "A2b_td", [0, 1, 2, 3, 4]),
        ("TD", "tier2", "M2_zv_lw_td", [0, 1, 2, 3, 4]),
        ("TD", "m3", "M3_rar_80", [0, 1, 2]),
        ("SLV", "slv", "B0_slv", [0, 1, 2]),
        ("SLV", "slv", "M3_slv", [0, 1, 2]),
        ("BATES", "bates", "B0_bates", [0]),
        ("BATES", "bates", "M3_bates", [0, 1, 2]),
    ]

    audited = {}
    # Also store weighted PDE residual vs interior error for empirical Theorem 1 correlation
    thm1_points = []
    gen_res = torch.Generator().manual_seed(999)
    xr_p2, vr_p2, tr_p2 = t2.sample_stratified_z(4096, 256, P2, dom, gen_res, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    rw_p2 = 1.0 / torch.sqrt(vr_p2 + 0.02)
    rw_p2 = rw_p2 / torch.sqrt((rw_p2 ** 2).mean() + 1e-30)

    for regime, kind, arm, seeds in audit_specs:
        xg, ref = refs[regime]
        s_recs = []
        for s in seeds:
            pfn, net, tsec = load_existing_checkpoint_price_fn(kind, arm, regime, s)
            pred = evaluate_all_greeks_and_theta(pfn, xg)
            bks, arb, dist = audit_full_arbitrage(pred, ref, xg)
            rec = {"seed": s, "n_params": m3.count_parameters(net), "train_sec": tsec, "buckets": bks, "arb": arb, "dist": dist}
            s_recs.append(rec)
            # Theorem 1 correlation point on P2
            if regime == "P2" and s == 0 and arm not in ("A1",):
                r_p2 = cvpinn.operator(pfn, xr_p2, vr_p2, tr_p2, P2)
                w_res_l2 = float(torch.sqrt(((rw_p2 * r_p2.detach()) ** 2).mean()).item())
                u_res_l2 = float(torch.sqrt((r_p2.detach() ** 2).mean()).item())
                thm1_points.append({
                    "arm": arm,
                    "weighted_pde_res_l2": w_res_l2,
                    "unweighted_pde_res_l2": u_res_l2,
                    "c_rel": bks["overall"]["c"]["rel_rmse"],
                    "gam_rel": bks["overall"]["gam"]["rel_rmse"],
                    "cxv_rel": bks["overall"]["cxv"]["rel_rmse"],
                    "cvv_rel": bks["overall"]["cvv"]["rel_rmse"],
                })
        agg = aggregate_seed_audits(s_recs)
        key = f"{regime}::{arm}"
        audited[key] = agg
        print(
            f"  [Audit] {key:<22s} (n={agg['n_seeds']}): "
            f"gam={agg['overall_mean']['gam']:.4f}±{agg['overall_sd']['gam']:.4f} "
            f"cv={agg['overall_mean'].get('cv', float('nan')):.4f} "
            f"worst_minG={agg['arb']['min_gam_worst']:.2e} "
            f"coreG={agg['arb']['neg_gam_core_count']:.1f} "
            f"cal={agg['arb']['cal_viol_count']:.1f} "
            f"dOOB={agg['arb']['delta_oob_count']:.1f}",
            flush=True,
        )

    out = {
        "td_adi_6out_fine": td_fine,
        "td_adi_med_sec": round(td_med_sec, 2),
        "td_adi_fine_sec": round(td_fine_sec, 2),
        "td_adi_med_vs_fine": td_mf_conv,
        "bates_gates": {
            "g2_analytic": g2_bates_an,
            "g3_source_xi0": g3_bates_src,
            "g3_analytic_xi0": g3_bates_an,
            "g3_gh16_xi0": g3_bates_gh16,
        },
        "put_pde_parity": put_parity,
        "audited": audited,
        "thm1_correlation": thm1_points,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    cache["stage1"] = out
    save_cache(cache)
    print(f"[Stage 1] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Stage 2: Exact NTK / Gauss-Newton Conditioning + Matched 4x80 Shootout (P2)
# ==============================================================================

class FourierModifiedMlp(nn.Module):
    """Multi-scale Random Fourier Feature + Wang et al. (2021) Modified-MLP (~20k params)."""

    def __init__(self, n_in, n_ff=16, width=60, depth=4, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 777)
        # Multi-scale fixed random Gaussian frequencies sigma in {0.5, 1.5}
        b1 = torch.randn(n_in, n_ff // 2, generator=gen, dtype=torch.float64) * 0.5
        b2 = torch.randn(n_in, n_ff - n_ff // 2, generator=gen, dtype=torch.float64) * 1.5
        self.register_buffer("B", torch.cat([b1, b2], dim=1))
        d_emb = n_in + 2 * n_ff
        self.enc_u = nn.Linear(d_emb, width)
        self.enc_v = nn.Linear(d_emb, width)
        self.in_layer = nn.Linear(d_emb, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.out_layer = nn.Linear(width, 1)

    def forward(self, feats):
        x0 = torch.stack(feats, dim=-1)
        proj = x0 @ self.B
        emb = torch.cat([x0, torch.sin(proj), torch.cos(proj)], dim=-1)
        u = torch.tanh(self.enc_u(emb))
        v = torch.tanh(self.enc_v(emb))
        h = torch.tanh(self.in_layer(emb))
        for lin in self.hidden:
            z = torch.tanh(lin(h))
            h = (1.0 - z) * u + z * v
        return self.out_layer(h).squeeze(-1)


def _compute_ntk_spectrum(net, res_fn, n_pts):
    """Computes exact Gauss-Newton / NTK Gram matrix K = (2/M) J J^T eigenvalues."""
    params = [p for p in net.parameters() if p.requires_grad]
    r = res_fn()
    m = len(r)
    n_p = sum(p.numel() for p in params)
    J = np.zeros((m, n_p), dtype=np.float64)
    for i in range(m):
        grads = torch.autograd.grad(r[i], params, retain_graph=(i < m - 1), allow_unused=True)
        flat = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])
        J[i] = flat.detach().cpu().numpy()
    J = np.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
    Jt = torch.from_numpy(J)
    G = ((2.0 / float(m)) * (Jt @ Jt.T)).numpy()
    eigs = np.linalg.eigvalsh(G)[::-1]
    eigs = np.maximum(eigs, 1e-30)
    lam1 = float(eigs[0])
    return {
        "n_pts": int(m),
        "n_params": int(n_p),
        "res_rms": float(torch.sqrt((r.detach() ** 2).mean()).item()),
        "lam_max": lam1,
        "lam_10": float(eigs[9]),
        "lam_50": float(eigs[49]),
        "lam_100": float(eigs[99]),
        "kappa_1_20": float(lam1 / max(eigs[19], 1e-30)),
        "kappa_1_50": float(lam1 / max(eigs[49], 1e-30)),
        "kappa_1_100": float(lam1 / max(eigs[99], 1e-30)),
        "eff_rank": float(np.sum(eigs) / max(lam1, 1e-30)),
        "top_128_norm_eigs": (eigs[:128] / max(lam1, 1e-30)).tolist(),
    }


def run_ntk_conditioning_diagnostic():
    """Exact NTK / Gauss-Newton spectrum across B0, A0_intr, A1, M1, M3_sech_80 (init & trained)."""
    # Keep NTK diagnostic at 1 thread so parent OpenMP pool never conflicts with spawned workers!
    torch.set_num_threads(1)
    dom = cvpinn.Domain(v_max=0.5)
    dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
    p = P2
    gen = torch.Generator().manual_seed(42)
    # 224 interior + 16 v=0 strip = 240 PDE points (+ 32 terminal points for soft B0)
    x, v, tau = t2.sample_stratified_z(224, 16, p, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
    v_a1 = torch.clamp(v, min=1e-3)
    x0, v0, _ = cvpinn.sample_with_vmin(32, 0, dom, gen)
    t0 = torch.zeros_like(x0)
    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)
    rw = 1.0 / torch.sqrt(v + 0.02)
    rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()

    results = {}

    # Helper to construct residual vector for each arm
    def _build_arm_init(arm_name):
        torch.manual_seed(0)
        if arm_name == "B0":
            net = cvpinn.Mlp(3, width=80, depth=4)
            c_fn = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
            return net, lambda: torch.cat([cvpinn.operator(c_fn, x, v, tau, p), 10.0 * (c_fn(x0, v0, t0) - payoff(x0))])
        elif arm_name == "B0_pde_only":
            net = cvpinn.Mlp(3, width=80, depth=4)
            c_fn = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
            return net, lambda: cvpinn.operator(c_fn, x, v, tau, p)
        elif arm_name == "A0_intr":
            net = cvpinn.Mlp(3, width=80, depth=4)
            c_fn = lambda a, b, c: payoff(a) + c * net(cvpinn.base_features(a, b, c, dom))
            return net, lambda: cvpinn.operator(c_fn, x, v, tau, p)
        elif arm_name == "A1_spot":
            net = cvpinn.Mlp(4, width=80, depth=4)
            u = cvpinn.make_correction(net, p, dom_a1, "spot", use_z=True)
            src = cvpinn.source(x, v_a1, tau, p, "spot").detach()
            return net, lambda: cvpinn.operator(u, x, v_a1, tau, p) - src
        elif arm_name == "M1_exp":
            net = cvpinn.Mlp(4, width=80, depth=4)
            u = cvpinn.make_correction(net, p, dom, "expected", use_z=True)
            src = cvpinn.source(x, v, tau, p, "expected").detach()
            return net, lambda: cvpinn.operator(u, x, v, tau, p) - src
        elif arm_name == "M3_sech_lw":
            net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
            u = m3._make_m3_u(net, p, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
            src = cvpinn.source(x, v, tau, p, "expected").detach()
            return net, lambda: rw * (cvpinn.operator(u, x, v, tau, p) - src)

    for name in ("B0", "B0_pde_only", "A0_intr", "A1_spot", "M1_exp", "M3_sech_lw"):
        net, rfn = _build_arm_init(name)
        spec = _compute_ntk_spectrum(net, rfn, len(x))
        results[f"init::{name}"] = spec
        print(
            f"  [NTK init::{name:<12s}] res_rms={spec['res_rms']:.3e}, lam1={spec['lam_max']:.3e}, "
            f"k(1:50)={spec['kappa_1_50']:.2e}, k(1:100)={spec['kappa_1_100']:.2e}, eff_rank={spec['eff_rank']:.2f}",
            flush=True,
        )

    # Also compute exact NTK spectrum on trained checkpoints (B0, A1, M1, M3_sech_80 seed 0)
    for tag, kind, arm in [("B0", "tier1", "B0"), ("A1_spot", "tier1", "A1"), ("M1_exp", "tier1", "M1"), ("M3_sech_lw", "m3", "M3_sech_80")]:
        pfn, net, _ = load_existing_checkpoint_price_fn(kind, arm, "P2", 0)
        if tag == "B0":
            rfn = lambda: torch.cat([cvpinn.operator(pfn, x, v, tau, p), 10.0 * (pfn(x0, v0, t0) - payoff(x0))])
        elif tag == "A1_spot":
            rfn = lambda: cvpinn.operator(pfn, x, v_a1, tau, p)
        elif tag == "M1_exp":
            rfn = lambda: cvpinn.operator(pfn, x, v, tau, p)
        else:
            rfn = lambda: rw * cvpinn.operator(pfn, x, v, tau, p)
        spec = _compute_ntk_spectrum(net, rfn, len(x))
        results[f"trained::{tag}"] = spec
        print(
            f"  [NTK trained::{tag:<10s}] res_rms={spec['res_rms']:.3e}, lam1={spec['lam_max']:.3e}, "
            f"k(1:50)={spec['kappa_1_50']:.2e}, k(1:100)={spec['kappa_1_100']:.2e}, eff_rank={spec['eff_rank']:.2f}",
            flush=True,
        )
    return results


def _train_matched_p2_worker(job):
    """Worker for compute- & width-matched 4x80 modern PINN shootout AND alpha/scaling sweeps on P2."""
    arm_name = job["arm"]
    seed = job["seed"]
    p_or_td = job.get("regime", "P2")
    adam_steps = job.get("adam_steps", 1500)
    lbfgs_rounds = job.get("lbfgs_rounds", 2)
    lbfgs_per_round = job.get("lbfgs_per_round", 400)
    n_base = job.get("n_base", 8192)
    n_rar = job.get("n_rar", 2048)
    width = job.get("width", 80)
    sech_alpha = job.get("sech_alpha", 0.35)
    save_tag = job.get("save_tag", None)

    job_key = job.get("job_key", None)
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        if os.path.exists(jcache):
            with open(jcache, "rb") as f:
                return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dom = cvpinn.Domain(v_max=0.5)
    is_td = (p_or_td == "TD")
    p = TD_DEFAULT if is_td else (P1 if p_or_td == "P1" else P2)
    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)

    # Build architecture & u/price_fn
    use_corner = (arm_name == "M3_corner_m")
    use_ff_mod = (arm_name == "M3_ff_mod_m")
    use_rba = (arm_name == "M3_rba_m")
    use_rad = (arm_name == "M3_rad_m")
    use_gpinn = (arm_name == "M3_gpinn_m")
    is_b0 = (arm_name == "B0_rar80")
    is_a0 = (arm_name == "A0_intr_rar80")

    if is_b0:
        net = m3.FlexMlp(3, width=width, depth=4, act="tanh")
        price_fn = lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))
        u = None
    elif is_a0:
        net = m3.FlexMlp(3, width=width, depth=4, act="tanh")
        price_fn = lambda x, v, tau: payoff(x) + tau * net(cvpinn.base_features(x, v, tau, dom))
        u = None
    else:
        n_in = 7 if use_corner else 6
        if use_ff_mod:
            net = FourierModifiedMlp(n_in, n_ff=16, width=60, depth=4, seed=seed)
        else:
            net = m3.FlexMlp(n_in, width=width, depth=4, act="tanh")

        def u(x, v, tau):
            feats = t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=is_td)
            if use_corner:
                kt = p.kappa * p.theta if not is_td else (p.kappa_t(tau) * p.theta_t(tau))
                feats.append(torch.tanh(v / (kt * tau + 1e-4)))
            w_raw = tdmod.total_variance_td(v, tau, p, "expected") if is_td else cvpinn.total_variance(v, tau, p, "expected")
            z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
            if sech_alpha > 0.0:
                env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
                return tau * env * net(feats)
            return tau * net(feats)

        price_fn = tdmod.make_price_td(u, p, "expected") if is_td else cvpinn.make_price(u, p, "expected")

    def _op_res(x, v, tau, src_cached=None):
        if is_b0 or is_a0:
            return cvpinn.operator(price_fn, x, v, tau, p)
        if is_td:
            src = tdmod.source_td(x, v, tau, p, "expected") if src_cached is None else src_cached
            return tdmod.operator_td(u, x, v, tau, p) - src
        src = cvpinn.source(x, v, tau, p, "expected") if src_cached is None else src_cached
        return cvpinn.operator(u, x, v, tau, p) - src

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(adam_steps, 1), eta_min=1e-4)
    t0 = time.perf_counter()

    # For energy-locked RBA (Anagnostopoulos et al. 2024): fixed batch with EMA multipliers during Adam
    if use_rba:
        fx, fv, ft = t2.sample_stratified_z(4096, 256, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2, is_td=is_td)
        fxe, fve, fte = cvpinn.sample_edges(512, dom, gen)
        fsrc = (tdmod.source_td(fx, fv, ft, p, "expected") if is_td else cvpinn.source(fx, fv, ft, p, "expected")).detach()
        rba_lam = torch.zeros_like(fx)

    adam_trace = []
    for step in range(1, adam_steps + 1):
        if use_rba:
            r = _op_res(fx, fv, ft, src_cached=fsrc)
            with torch.no_grad():
                abs_r = r.detach().abs()
                rba_lam = 0.999 * rba_lam + 0.01 * (abs_r / (abs_r.max() + 1e-12))
                w_raw = (1.0 + rba_lam) / torch.sqrt(fv + 0.02)
                rw = w_raw / torch.sqrt((w_raw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u(fxe, fve, fte) ** 2).mean()
        elif is_b0:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            x0, v0, _ = cvpinn.sample_with_vmin(384, 0, dom, gen)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            loss = (r ** 2).mean() + 100.0 * ((price_fn(x0, v0, torch.zeros_like(x0)) - payoff(x0)) ** 2).mean() + ((price_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
        elif is_a0:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            loss = (r ** 2).mean() + ((price_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
        elif use_gpinn:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2, is_td=is_td)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            xg = x.detach().clone().requires_grad_(True)
            vg = v.detach().clone().requires_grad_(True)
            tg = tau.detach().clone().requires_grad_(True)
            uv = u(xg, vg, tg)
            ux, uv_, ut = torch.autograd.grad(uv, (xg, vg, tg), torch.ones_like(uv), create_graph=True)
            uxx, uxv = torch.autograd.grad(ux, (xg, vg), torch.ones_like(ux), create_graph=True)
            uvv = cvpinn.grad(uv_, vg)
            l_u = ut - 0.5 * vg * (uxx - ux) - p.rho * p.xi * vg * uxv - 0.5 * (p.xi ** 2) * vg * uvv - p.kappa * (p.theta - vg) * uv_
            r = l_u - cvpinn.source(xg, vg, tg, p, "expected")
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(vg + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            mask = (vg <= 0.05) & (tg <= 0.5)
            n_m = torch.clamp(mask.sum().to(xg.dtype), min=1.0)
            rx, rv = torch.autograd.grad(r[mask].sum(), (xg, vg), create_graph=True, allow_unused=True)
            rx = torch.zeros_like(xg) if rx is None else rx
            rv = torch.zeros_like(vg) if rv is None else rv
            ws = torch.sqrt(torch.clamp(cvpinn.total_variance(vg, tg, p, "expected"), min=1e-12))
            gp = 0.05 * (((ws * rx) ** 2 + (0.02 * rv) ** 2) * mask.to(xg.dtype)).sum() / n_m
            loss = ((rw * r) ** 2).mean() + gp + (u(xe, ve, te) ** 2).mean()
        else:
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2, is_td=is_td)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()

        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step in (1, adam_steps // 2, adam_steps):
            adam_trace.append((step, float(loss.detach().item())))

    # Multi-round L-BFGS with RAR or RAD
    round_losses = []
    for rd in range(1, lbfgs_rounds + 1):
        lx, lv, lt = t2.sample_stratified_z(n_base, n_base // 16, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2, is_td=is_td)
        if rd >= 2 and n_rar > 0:
            n_pool = max(n_base * 3, 24576)
            xp, vp, tp = t2.sample_stratified_z(n_pool, n_pool // 16, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2, is_td=is_td)
            scs = []
            for i0 in range(0, len(xp), 8192):
                sli = slice(i0, i0 + 8192)
                rc = _op_res(xp[sli], vp[sli], tp[sli])
                with torch.no_grad():
                    w_sc = torch.ones_like(vp[sli]) if (is_b0 or is_a0) else (1.0 / torch.sqrt(vp[sli] + 0.02))
                    scs.append((w_sc * rc.detach()).abs())
            all_sc = torch.cat(scs)
            if use_rad:
                # Wu et al. (2023) RAD probability density p(x) ~ |r|^k / E[|r|^k] + c (k=1, c=1)
                prob = all_sc / (all_sc.mean() + 1e-30) + 1.0
                prob = prob / prob.sum()
                idx_add = torch.multinomial(prob, num_samples=min(n_rar, len(all_sc)), replacement=False, generator=gen)
            else:
                idx_add = torch.topk(all_sc, k=min(n_rar, len(all_sc))).indices
            lx = torch.cat([lx, xp[idx_add].detach()])
            lv = torch.cat([lv, vp[idx_add].detach()])
            lt = torch.cat([lt, tp[idx_add].detach()])

        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        if is_b0:
            lx0, lv0, _ = cvpinn.sample_with_vmin(2048, 0, dom, gen)
            lt0 = torch.zeros_like(lx0)
            pay0 = payoff(lx0).detach()
            pay_e = payoff(lxe).detach()
            def lloss():
                return (cvpinn.operator(price_fn, lx, lv, lt, p) ** 2).mean() + 100.0 * ((price_fn(lx0, lv0, lt0) - pay0) ** 2).mean() + ((price_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        elif is_a0:
            pay_e = payoff(lxe).detach()
            def lloss():
                return (cvpinn.operator(price_fn, lx, lv, lt, p) ** 2).mean() + ((price_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        else:
            src_c = (tdmod.source_td(lx, lv, lt, p, "expected") if is_td else cvpinn.source(lx, lv, lt, p, "expected")).detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            if use_rba:
                # Apply residual-based attention multiplier snapshotted on frozen L-BFGS set (energy-locked!)
                with torch.enable_grad():
                    r_snap = _op_res(lx, lv, lt, src_cached=src_c).detach().abs()
                lw_raw = (1.0 + 0.5 * (r_snap / (r_snap.mean() + 1e-12))) * lw_raw
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = _op_res(lx, lv, lt, src_cached=src_c)
                return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        rinfo = m3._run_lbfgs_logged(net, lloss, lbfgs_per_round, history_size=80, log_every=200)
        round_losses.append(float(rinfo["lbfgs_post_loss"]))

    train_sec = time.perf_counter() - t0
    if save_tag:
        os.makedirs(EXTRA_CKPT_DIR, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "job": job}, os.path.join(EXTRA_CKPT_DIR, f"{save_tag}_seed{seed}.pt"))

    # Evaluate against exact reference
    if p_or_td == "TD":
        xg = job["td_x_grid"]
        ref = job["td_ref"]
    else:
        d = np.load(os.path.join("runs", "ref_grids", f"{p_or_td}.npz"))
        xg = d["x_grid"]
        ref = {k: d[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    pred = evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = audit_full_arbitrage(pred, ref, xg)
    out_rec = {
        "arm": arm_name,
        "regime": p_or_td,
        "seed": seed,
        "n_params": m3.count_parameters(net),
        "train_sec": round(train_sec, 2),
        "adam_trace": adam_trace,
        "round_losses": round_losses,
        "buckets": bks,
        "arb": arb,
        "dist": dist,
    }
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        with open(jcache + ".tmp", "wb") as f:
            pickle.dump(out_rec, f)
        os.replace(jcache + ".tmp", jcache)
    return out_rec


def run_stage2(cache):
    if "stage2" in cache:
        print("[Stage 2] Loaded from cache.", flush=True)
        return cache["stage2"]
    print("[Stage 2] Running exact NTK/Hessian spectrum diagnostic + compute-matched 4x80 shootout on P2 (8 arms x 3 seeds)...", flush=True)
    t0 = time.perf_counter()

    if "stage2_ntk" in cache:
        ntk_spec = cache["stage2_ntk"]
        print("  [Stage 2] Loaded NTK spectrum from cache.", flush=True)
    else:
        ntk_spec = run_ntk_conditioning_diagnostic()
        cache["stage2_ntk"] = ntk_spec
        save_cache(cache)

    arms = [
        "B0_rar80", "A0_intr_rar80", "M3_sech_m", "M3_rba_m",
        "M3_rad_m", "M3_ff_mod_m", "M3_gpinn_m", "M3_corner_m",
    ]
    specs = []
    for arm in arms:
        for s in (0, 1, 2):
            jk = f"s2_{arm}_s{s}"
            j = {
                "job_key": jk,
                "arm": arm, "regime": "P2", "seed": s,
                "adam_steps": 1200, "lbfgs_rounds": 2, "lbfgs_per_round": 350,
                "n_base": 8192, "n_rar": 2048, "width": 80, "sech_alpha": 0.35,
                "save_tag": f"matched_{arm}" if s == 0 else None,
            }
            specs.append(("_train_matched_p2_worker", j, jk, arm))

    by_arm = {a: [] for a in arms}
    def _on_s2(arm_m, res, cached):
        by_arm[arm_m].append(res)
        cflag = " [cached]" if cached else ""
        print(
            f"  [Matched P2] {res['arm']:<14s} s{res['seed']} ({res['train_sec']:.0f}s, {res['n_params']}p){cflag}: "
            f"c={res['buckets']['overall']['c']['rel_rmse']:.4f}, "
            f"gam={res['buckets']['overall']['gam']['rel_rmse']:.4f}, "
            f"cxv={res['buckets']['overall']['cxv']['rel_rmse']:.4f}, "
            f"cv={res['buckets']['overall']['cv']['rel_rmse']:.4f}, "
            f"coreG={res['arb']['neg_gam_core_count']}, cal={res['arb']['cal_viol_count']}",
            flush=True,
        )
    _run_jobs_subproc(specs, max_workers=4, on_done=_on_s2)

    shootout_agg = {}
    for arm in arms:
        recs = sorted(by_arm[arm], key=lambda r: r["seed"])
        shootout_agg[arm] = aggregate_seed_audits(recs)
        a = shootout_agg[arm]
        print(
            f"  ==> [Summary {arm:<14s}] gam={a['overall_mean']['gam']:.4f}±{a['overall_sd']['gam']:.4f}, "
            f"cxv={a['overall_mean']['cxv']:.4f}±{a['overall_sd']['cxv']:.4f}, "
            f"cv={a['overall_mean']['cv']:.4f}, time={a['train_sec_mean']:.0f}s",
            flush=True,
        )

    out = {
        "ntk_spectrum": ntk_spec,
        "matched_schedule": {"adam_steps": 1200, "lbfgs_rounds": 2, "lbfgs_per_round": 350, "n_base": 8192, "n_rar": 2048, "width": 80},
        "matched_shootout": shootout_agg,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    cache["stage2"] = out
    save_cache(cache)
    print(f"[Stage 2] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Stage 3: M3_sech_80 on P1 & TD, B0_bates (n=3), Extended Multi-Seed Alpha Sweep
# ==============================================================================

def _train_b0_bates_worker(seed):
    """Trains exact B0_bates baseline for seeds 1 and 2 (saving in runs/paper1_extra/ only)."""
    os.makedirs(JOB_CACHE_DIR, exist_ok=True)
    jcache = os.path.join(JOB_CACHE_DIR, f"s3_b0_bates_s{seed}.pkl")
    if os.path.exists(jcache):
        with open(jcache, "rb") as f:
            return pickle.load(f)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    bp = BATES_DEFAULT
    dom = cvpinn.Domain(v_max=0.5)
    xg, ref = bmod.bates_eval_grid(bp)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()

    net = cvpinn.Mlp(3, width=64, depth=4)
    c_fn = lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))
    payoff = lambda x: torch.relu(torch.exp(x) - 1.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3500, eta_min=1e-4)
    for _ in range(3500):
        x, v, tau = cvpinn.sample_with_vmin(1024, 64, dom, gen)
        x0, v0, _ = cvpinn.sample_with_vmin(256, 0, dom, gen)
        xe, ve, te = cvpinn.sample_edges(128, dom, gen)
        loss = (
            (bmod.operator_bates(c_fn, x, v, tau, bp) ** 2).mean()
            + 100.0 * ((c_fn(x0, v0, torch.zeros_like(x0)) - payoff(x0)) ** 2).mean()
            + ((c_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
        )
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    lx, lv, lt = cvpinn.sample_with_vmin(6144, 384, dom, gen)
    lx0, lv0, _ = cvpinn.sample_with_vmin(1024, 0, dom, gen)
    lt0 = torch.zeros_like(lx0)
    pay0 = payoff(lx0).detach()
    lxe, lve, lte = cvpinn.sample_edges(512, dom, gen)
    pay_e = payoff(lxe).detach()
    def lloss_b0():
        return (
            (bmod.operator_bates(c_fn, lx, lv, lt, bp) ** 2).mean()
            + 100.0 * ((c_fn(lx0, lv0, lt0) - pay0) ** 2).mean()
            + ((c_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        )
    cvpinn._run_lbfgs_safe(net, lloss_b0, 400)
    tsec = time.perf_counter() - t0
    os.makedirs(EXTRA_CKPT_DIR, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "seed": seed}, os.path.join(EXTRA_CKPT_DIR, f"B0_bates_seed{seed}.pt"))

    pred = evaluate_all_greeks_and_theta(c_fn, xg)
    bks, arb, dist = audit_full_arbitrage(pred, ref, xg)
    out_rec = {"seed": seed, "n_params": m3.count_parameters(net), "train_sec": round(tsec, 2), "buckets": bks, "arb": arb, "dist": dist}
    with open(jcache + ".tmp", "wb") as f:
        pickle.dump(out_rec, f)
    os.replace(jcache + ".tmp", jcache)
    return out_rec


def run_stage3(cache, s1, s2):
    if "stage3" in cache:
        print("[Stage 3] Loaded from cache.", flush=True)
        return cache["stage3"]
    print("[Stage 3] Running M3_sech_80 (n=3) on P1 & TD, B0_bates seeds 1-2, and 3-seed alpha sweep (7 values)...", flush=True)
    t0 = time.perf_counter()

    d_td = np.load(os.path.join("runs", "ref_grids", "TD_ADI.npz"))
    td_xg = d_td["x_grid"]
    td_ref = s1["td_adi_6out_fine"]

    specs = []
    # 1. M3_sech_80 on P1 and TD (n=3 seeds, strong schedule: 2000 Adam + 2x650 RAR-L-BFGS on 12288+3072)
    for reg in ("P1", "TD"):
        for s in (0, 1, 2):
            jk = f"s3_sech_{reg}_s{s}"
            j = {
                "job_key": jk,
                "tag": f"sech_{reg}", "arm": "M3_sech_80", "regime": reg, "seed": s,
                "adam_steps": 2000, "lbfgs_rounds": 2, "lbfgs_per_round": 650,
                "n_base": 12288, "n_rar": 3072, "width": 80, "sech_alpha": 0.35,
                "save_tag": f"M3_sech_80_{reg}",
            }
            if reg == "TD":
                j["td_x_grid"] = td_xg
                j["td_ref"] = td_ref
            specs.append(("_train_matched_p2_worker", j, jk, f"sech_{reg}"))

    # 1b. Flagship M3_corner_80 on P2 at strong schedule (2000 Adam + 2x650 RAR-L-BFGS on 12288+3072)
    for s in (0, 1, 2):
        jk = f"s3_corner_P2_s{s}"
        j = {
            "job_key": jk,
            "tag": "corner_P2", "arm": "M3_corner_m", "regime": "P2", "seed": s,
            "adam_steps": 2000, "lbfgs_rounds": 2, "lbfgs_per_round": 650,
            "n_base": 12288, "n_rar": 3072, "width": 80, "sech_alpha": 0.35,
            "save_tag": "M3_corner_80_P2",
        }
        specs.append(("_train_matched_p2_worker", j, jk, "corner_P2"))

    # 2. Extended 3-seed alpha sweep on P2 (matched 1200 Adam + 2x350 L-BFGS; alpha=0.35 reused from Stage 2!)
    alphas = [0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20]
    for a_val in alphas:
        if abs(a_val - 0.35) < 1e-9:
            continue
        for s in (0, 1, 2):
            jk = f"s3_alpha_{int(round(a_val*100)):03d}_s{s}"
            j = {
                "job_key": jk,
                "tag": f"alpha_{a_val:.2f}", "arm": f"M3_sech_a{int(round(a_val*100)):03d}",
                "regime": "P2", "seed": s,
                "adam_steps": 1200, "lbfgs_rounds": 2, "lbfgs_per_round": 350,
                "n_base": 8192, "n_rar": 2048, "width": 80, "sech_alpha": a_val,
            }
            specs.append(("_train_matched_p2_worker", j, jk, f"alpha_{a_val:.2f}"))

    for s in (1, 2):
        specs.append(("_train_b0_bates_worker", s, f"s3_b0_bates_s{s}", f"b0_bates_{s}"))

    sech_p1, sech_td, corner_p2 = [], [], []
    alpha_recs = {f"{a:.2f}": [] for a in alphas}
    alpha_recs["0.35"] = s2["matched_shootout"]["M3_sech_m"]["seeds"]
    b0_bates_recs = [s1["audited"]["BATES::B0_bates"]["seeds"][0]]

    def _on_s3(tag, res, cached):
        if tag == "sech_P1":
            sech_p1.append(res)
        elif tag == "sech_TD":
            sech_td.append(res)
        elif tag == "corner_P2":
            corner_p2.append(res)
        elif tag.startswith("alpha_"):
            alpha_recs[tag.split("_")[1]].append(res)
        elif tag.startswith("b0_bates_"):
            b0_bates_recs.append(res)
        cflag = " [cached]" if cached else ""
        print(
            f"  [Stage 3] {tag:<12s} s{res['seed']} ({res['train_sec']:.0f}s){cflag}: "
            f"c={res['buckets']['overall']['c']['rel_rmse']:.4f}, "
            f"gam={res['buckets']['overall']['gam']['rel_rmse']:.4f}, "
            f"cxv={res['buckets']['overall']['cxv']['rel_rmse']:.4f}, "
            f"cv={res['buckets']['overall'].get('cv', {}).get('rel_rmse', float('nan')):.4f}",
            flush=True,
        )
    _run_jobs_subproc(specs, max_workers=5, on_done=_on_s3)

    out = {
        "M3_sech_80_P1": aggregate_seed_audits(sorted(sech_p1, key=lambda r: r["seed"])),
        "M3_sech_80_TD": aggregate_seed_audits(sorted(sech_td, key=lambda r: r["seed"])),
        "M3_corner_80_P2": aggregate_seed_audits(sorted(corner_p2, key=lambda r: r["seed"])),
        "B0_bates_3seed": aggregate_seed_audits(sorted(b0_bates_recs, key=lambda r: r["seed"])),
        "alpha_sweep_3seed": {
            k: aggregate_seed_audits(sorted(v, key=lambda r: r["seed"]))
            for k, v in alpha_recs.items()
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    cache["stage3"] = out
    save_cache(cache)
    print(f"[Stage 3] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Stage 4: Bates Quadrature Refinement + Convergence Scaling + Non-Unit ATM SLV
# ==============================================================================

def _jump_integral_quad(fn, x, v, tau, bp: bmod.BatesSVJ, quad_kind="gh16"):
    """Computes E_J[fn(x + J, v, tau) - fn(x, v, tau)] via GH-16/32/64 or variance-adaptive Split-GL-32."""
    n_pts = x.shape[0]
    if quad_kind.startswith("gh"):
        q = int(quad_kind[2:])
        gh_x, gh_w = np.polynomial.hermite.hermgauss(q)
        nodes = torch.tensor(gh_x, dtype=torch.float64, device=x.device)
        weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float64, device=x.device)
        shifts = bp.mu_j + math.sqrt(2.0) * bp.sig_j * nodes  # (q,)
        x_sh = (x[:, None] + shifts[None, :]).reshape(-1)
        v_rep = v[:, None].expand(n_pts, q).reshape(-1)
        t_rep = tau[:, None].expand(n_pts, q).reshape(-1)
        f_sh = fn(x_sh, v_rep, t_rep).reshape(n_pts, q)
        return (f_sh * weights[None, :]).sum(dim=1) - fn(x, v, tau)
    elif quad_kind == "split_gl32":
        # Split [mu_j - 6*sig_j, mu_j + 6*sig_j] at ATM kink J* = -x when J* lies inside!
        # Two 16-node Gauss-Legendre panels = 32 nodes total, capturing the x + J = 0 layer exactly.
        glx = torch.tensor(hgv.GLX, dtype=torch.float64, device=x.device)  # (16,)
        glw = torch.tensor(hgv.GLW, dtype=torch.float64, device=x.device)  # (16,)
        lo = bp.mu_j - 6.0 * bp.sig_j
        hi = bp.mu_j + 6.0 * bp.sig_j
        j_star = -x.detach()
        mid = torch.where((j_star > lo + 1e-4) & (j_star < hi - 1e-4), j_star, torch.full_like(j_star, bp.mu_j))
        # Panel 1: [lo, mid], Panel 2: [mid, hi]
        h1 = 0.5 * (mid - lo)
        c1 = 0.5 * (mid + lo)
        j1 = c1[:, None] + h1[:, None] * glx[None, :]  # (N, 16)
        w1 = h1[:, None] * glw[None, :]
        h2 = 0.5 * (hi - mid)
        c2 = 0.5 * (hi + mid)
        j2 = c2[:, None] + h2[:, None] * glx[None, :]  # (N, 16)
        w2 = h2[:, None] * glw[None, :]
        j_all = torch.cat([j1, j2], dim=1)  # (N, 32)
        w_all = torch.cat([w1, w2], dim=1)
        z_j = (j_all - bp.mu_j) / bp.sig_j
        pdf = torch.exp(-0.5 * z_j * z_j) / (math.sqrt(2.0 * math.pi) * bp.sig_j)
        pw = w_all * pdf
        # Normalize mass over [-6sig, +6sig] (error < 2e-9)
        pw = pw / torch.clamp(pw.sum(dim=1, keepdim=True), min=1e-30)
        x_sh = (x[:, None] + j_all).reshape(-1)
        v_rep = v[:, None].expand(n_pts, 32).reshape(-1)
        t_rep = tau[:, None].expand(n_pts, 32).reshape(-1)
        f_sh = fn(x_sh, v_rep, t_rep).reshape(n_pts, 32)
        return (f_sh * pw).sum(dim=1) - fn(x, v, tau)
    raise ValueError(f"Unknown quad_kind {quad_kind}")


def _operator_bates_quad(fn, x, v, tau, bp: bmod.BatesSVJ, quad_kind="gh16", clamp_jump_domain=True, x_max=2.5):
    x_g, v_g, t_g = (t.detach().clone().requires_grad_(True) for t in (x, v, tau))
    f = fn(x_g, v_g, t_g)
    ones = torch.ones_like(f)
    f_x, f_v, f_tau = torch.autograd.grad(f, (x_g, v_g, t_g), ones, create_graph=True, allow_unused=True)
    f_x = torch.zeros_like(x_g) if f_x is None else f_x
    f_v = torch.zeros_like(v_g) if f_v is None else f_v
    f_tau = torch.zeros_like(t_g) if f_tau is None else f_tau
    f_xx, f_xv = torch.autograd.grad(f_x, (x_g, v_g), torch.ones_like(f_x), create_graph=True, allow_unused=True)
    f_xx = torch.zeros_like(x_g) if f_xx is None else f_xx
    f_xv = torch.zeros_like(v_g) if f_xv is None else f_xv
    f_vv = cvpinn.grad(f_v, v_g)
    l_diff = (
        f_tau - 0.5 * v_g * (f_xx - f_x) - bp.rho * bp.xi * v_g * f_xv
        - 0.5 * (bp.xi ** 2) * v_g * f_vv - bp.kappa * (bp.theta - v_g) * f_v + bp.lam * bp.k_bar * f_x
    )
    if clamp_jump_domain:
        fn_j = lambda xq, vq, tq: torch.where(xq.abs() <= x_max, fn(torch.clamp(xq, -x_max, x_max), vq, tq), torch.zeros_like(xq))
    else:
        fn_j = fn
    j_int = _jump_integral_quad(fn_j, x_g, v_g, t_g, bp, quad_kind=quad_kind)
    return l_diff - bp.lam * j_int


def _train_bates_quad_worker(job):
    """Matched-schedule Bates quadrature comparison: gh16 vs gh32 vs split_gl32."""
    quad_kind = job["quad_kind"]
    seed = job["seed"]
    job_key = job.get("job_key", None)
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        if os.path.exists(jcache):
            with open(jcache, "rb") as f:
                return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    bp = BATES_DEFAULT
    p_h = bp.to_heston()
    dom = cvpinn.Domain(v_max=0.5)
    xg, ref = bmod.bates_eval_grid(bp)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()

    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
    u = m3._make_m3_u(net, p_h, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35}, is_td=False)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    adam_steps = job.get("adam_steps", 2000)
    lbfgs_per_round = job.get("lbfgs_per_round", 500)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-4)

    for _ in range(adam_steps):
        x, v, tau = t2.sample_stratified_z(1024, 64, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        xe, ve, te = cvpinn.sample_edges(192, dom, gen)
        r = _operator_bates_quad(u, x, v, tau, bp, quad_kind=quad_kind, clamp_jump_domain=True, x_max=dom.x_max) - bmod.source_bates(x, v, tau, bp)
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    for rd in range(1, 3):
        lx, lv, lt = t2.sample_stratified_z(8192, 512, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            xp, vp, tp = t2.sample_stratified_z(20480, 1280, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            scs = []
            for i0 in range(0, len(xp), 4096):
                sli = slice(i0, i0 + 4096)
                rc = _operator_bates_quad(u, xp[sli], vp[sli], tp[sli], bp, quad_kind=quad_kind, clamp_jump_domain=True, x_max=dom.x_max) - bmod.source_bates(xp[sli], vp[sli], tp[sli], bp)
                with torch.no_grad():
                    scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=2048).indices
            lx = torch.cat([lx, xp[top_i].detach()])
            lv = torch.cat([lv, vp[top_i].detach()])
            lt = torch.cat([lt, tp[top_i].detach()])
        lxe, lve, lte = cvpinn.sample_edges(512, dom, gen)
        src_c = bmod.source_bates(lx, lv, lt, bp).detach()
        lw_raw = 1.0 / torch.sqrt(lv + 0.02)
        lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
        def lloss():
            rl = _operator_bates_quad(u, lx, lv, lt, bp, quad_kind=quad_kind, clamp_jump_domain=True, x_max=dom.x_max) - src_c
            return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()
        m3._run_lbfgs_logged(net, lloss, lbfgs_per_round, history_size=80, log_every=250)

    tsec = time.perf_counter() - t0
    price_fn = lambda x, v, tau: bmod.merton_carrier_expected(x, v, tau, bp) + u(x, v, tau)
    pred = evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = audit_full_arbitrage(pred, ref, xg)
    out_rec = {"quad_kind": quad_kind, "seed": seed, "n_params": m3.count_parameters(net), "train_sec": round(tsec, 2), "buckets": bks, "arb": arb, "dist": dist}
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        with open(jcache + ".tmp", "wb") as f:
            pickle.dump(out_rec, f)
        os.replace(jcache + ".tmp", jcache)
    return out_rec


# --- Generalized Non-Unit ATM Heston-SLV (Prop. 3 Extension: L(0, tau) = L0(tau) != 1) ---

class GenHestonSLV:
    """Non-affine 2D Heston-SLV with non-unit ATM leverage L0(tau) = 1 + a0*sin(2*tau) != 1."""

    def __init__(self, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7, atm_amp=0.15, skew_amp=0.25, decay=0.5, tau_max=2.0, n_cheb=64):
        self.kappa, self.theta, self.xi, self.rho = kappa, theta, xi, rho
        self.atm_amp, self.skew_amp, self.decay, self.tau_max = atm_amp, skew_amp, decay, tau_max
        # Solve generalized spectral ODE: beta'(tau) = L0(tau)^2 - kappa*beta(tau), alpha'(tau) = kappa*theta*beta(tau)
        s, d_s = tdmod._cheb_diff_matrix(n_cheb)
        taus = 0.5 * tau_max * (1.0 + s)
        d_tau = (2.0 / tau_max) * d_s
        l0_sq = (1.0 + atm_amp * np.sin(2.0 * taus)) ** 2
        # beta(tau) = tau * bt(tau) => tau*bt' + (1 + kappa*tau)*bt = L0(tau)^2, bt(0) = L0(0)^2 = 1.0
        mat_b = taus[:, None] * d_tau + np.diag(1.0 + kappa * taus)
        rhs_b = l0_sq.copy()
        mat_b[-1, :] = 0.0; mat_b[-1, -1] = 1.0; rhs_b[-1] = l0_sq[-1]
        bt_vals = np.linalg.solve(mat_b, rhs_b)
        # alpha(tau) = tau^2 * at(tau) => tau*at' + 2*at = kappa*theta*bt, at(0) = 0.5*kappa*theta*L0(0)^2
        mat_a = taus[:, None] * d_tau + 2.0 * np.eye(n_cheb + 1)
        rhs_a = kappa * theta * bt_vals
        mat_a[-1, :] = 0.0; mat_a[-1, -1] = 1.0; rhs_a[-1] = 0.5 * kappa * theta * l0_sq[-1]
        at_vals = np.linalg.solve(mat_a, rhs_a)
        self.bt_coeffs = tdmod._values_to_cheb_coeffs(bt_vals)
        self.at_coeffs = tdmod._values_to_cheb_coeffs(at_vals)

    def l0_np(self, tau):
        return 1.0 + self.atm_amp * math.sin(2.0 * float(tau))

    def l0_t(self, tau):
        return 1.0 + self.atm_amp * torch.sin(2.0 * tau)

    def lev_np(self, x, tau):
        return self.l0_np(tau) + self.skew_amp * np.tanh(2.0 * x) * math.exp(-self.decay * float(tau))

    def lev_t(self, x, tau):
        return self.l0_t(tau) + self.skew_amp * torch.tanh(2.0 * x) * torch.exp(-self.decay * tau)

    def _clenshaw(self, coeffs, s):
        b_kp1 = torch.zeros_like(s)
        b_kp2 = torch.zeros_like(s)
        for c_k in reversed(coeffs[1:]):
            b_k = c_k + 2.0 * s * b_kp1 - b_kp2
            b_kp2 = b_kp1
            b_kp1 = b_k
        return coeffs[0] + s * b_kp1 - b_kp2

    def beta_t(self, tau):
        s = (2.0 / self.tau_max) * tau - 1.0
        return tau * self._clenshaw(self.bt_coeffs, s)

    def w_gen_t(self, v, tau):
        s = (2.0 / self.tau_max) * tau - 1.0
        al = (tau ** 2) * self._clenshaw(self.at_coeffs, s)
        be = tau * self._clenshaw(self.bt_coeffs, s)
        return al + v * be

    def source_gen(self, x, v, tau):
        w_safe = torch.clamp(self.w_gen_t(v, tau), min=1e-30)
        s = torch.sqrt(w_safe)
        d1 = x / s + 0.5 * s
        d2 = d1 - s
        n_d2 = torch.where(torch.abs(d2) <= 38.0, cvpinn.npdf(d2), torch.zeros_like(d2))
        b_gam = n_d2 / s
        b_xw = -d2 * n_d2 / (2.0 * w_safe)
        b_ww = n_d2 * (d1 * d2 - 1.0) / (4.0 * w_safe * s)
        be = self.beta_t(tau)
        lev = self.lev_t(x, tau)
        l0 = self.l0_t(tau)
        return (
            0.5 * (lev * lev - l0 * l0) * v * b_gam
            + self.rho * self.xi * lev * v * be * b_xw
            + 0.5 * (self.xi ** 2) * v * (be ** 2) * b_ww
        )


def _eval_adi_gen_slv(args):
    nx, nv, dt_scale, rann = args
    gslv = GenHestonSLV()
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg = d_p2["x_grid"]
    out, sec = slvmod.eval_adi_slv_on_grid(gslv, xg, nx=nx, nv=nv, dt_scale=dt_scale, rannacher_steps=rann)
    return out, sec


def _train_gen_slv_worker(job):
    arm, seed, ref_fine = job["arm"], job["seed"], job["ref_fine"]
    job_key = job.get("job_key", None)
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        if os.path.exists(jcache):
            with open(jcache, "rb") as f:
                return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    gslv = GenHestonSLV()
    dom = cvpinn.Domain(v_max=0.5)
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg = d_p2["x_grid"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()

    if arm == "B0_slv_gen":
        net = m3.FlexMlp(3, width=80, depth=4, act="tanh")
        c_fn = lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))
        payoff = lambda x: torch.relu(torch.exp(x) - 1.0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
        for _ in range(2000):
            x, v, tau = t2.sample_stratified_z(1536, 96, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            x0, v0, _ = cvpinn.sample_with_vmin(384, 0, dom, gen)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            loss = (
                (slvmod.operator_slv(c_fn, x, v, tau, gslv) ** 2).mean()
                + 100.0 * ((c_fn(x0, v0, torch.zeros_like(x0)) - payoff(x0)) ** 2).mean()
                + ((c_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
            )
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        lx, lv, lt = t2.sample_stratified_z(10240, 640, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        lx0, lv0, _ = cvpinn.sample_with_vmin(2048, 0, dom, gen); lt0 = torch.zeros_like(lx0); pay0 = payoff(lx0).detach()
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen); pay_e = payoff(lxe).detach()
        def lloss():
            return (slvmod.operator_slv(c_fn, lx, lv, lt, gslv) ** 2).mean() + 100.0 * ((c_fn(lx0, lv0, lt0) - pay0) ** 2).mean() + ((c_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        m3._run_lbfgs_logged(net, lloss, 600, history_size=80, log_every=300)
        price_fn = c_fn
    else:
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        def u_fn(x, v, tau):
            feats = cvpinn.base_features(x, v, tau, dom)
            feats.append(torch.tanh(v / 0.02))
            feats.append(torch.tanh(tau / 0.05))
            w_s = torch.clamp(gslv.w_gen_t(v, tau), min=1e-30)
            z = x / torch.sqrt(w_s)
            feats.append(torch.tanh(0.5 * z))
            env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
            return tau * env * net(feats)
        price_fn = lambda x, v, tau: cvpinn.bs_call(x, gslv.w_gen_t(v, tau)) + u_fn(x, v, tau)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
        for _ in range(2000):
            x, v, tau = t2.sample_stratified_z(1536, 96, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = slvmod.operator_slv(u_fn, x, v, tau, gslv) - gslv.source_gen(x, v, tau)
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u_fn(xe, ve, te) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for rd in range(1, 3):
            lx, lv, lt = t2.sample_stratified_z(10240, 640, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            if rd >= 2:
                xp, vp, tp = t2.sample_stratified_z(32768, 2048, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
                scs = []
                for i0 in range(0, len(xp), 8192):
                    sli = slice(i0, i0 + 8192)
                    rc = slvmod.operator_slv(u_fn, xp[sli], vp[sli], tp[sli], gslv) - gslv.source_gen(xp[sli], vp[sli], tp[sli])
                    with torch.no_grad():
                        scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
                top_i = torch.topk(torch.cat(scs), k=2560).indices
                lx = torch.cat([lx, xp[top_i].detach()]); lv = torch.cat([lv, vp[top_i].detach()]); lt = torch.cat([lt, tp[top_i].detach()])
            lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
            src_c = gslv.source_gen(lx, lv, lt).detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = slvmod.operator_slv(u_fn, lx, lv, lt, gslv) - src_c
                return ((lw * rl) ** 2).mean() + (u_fn(lxe, lve, lte) ** 2).mean()
            m3._run_lbfgs_logged(net, lloss, 600, history_size=80, log_every=300)

    tsec = time.perf_counter() - t0
    pred = evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = audit_full_arbitrage(pred, ref_fine, xg)
    out_rec = {"arm": arm, "seed": seed, "n_params": m3.count_parameters(net), "train_sec": round(tsec, 2), "buckets": bks, "arb": arb, "dist": dist}
    if job_key:
        os.makedirs(JOB_CACHE_DIR, exist_ok=True)
        jcache = os.path.join(JOB_CACHE_DIR, f"{job_key}.pkl")
        with open(jcache + ".tmp", "wb") as f:
            pickle.dump(out_rec, f)
        os.replace(jcache + ".tmp", jcache)
    return out_rec


def run_stage4(cache, s2):
    if "stage4" in cache:
        print("[Stage 4] Loaded from cache.", flush=True)
        return cache["stage4"]
    print("[Stage 4] Running Bates quadrature refinement, N_int/W convergence scaling, and generalized non-unit ATM SLV...", flush=True)
    t0 = time.perf_counter()

    # 4a. Bates Quadrature Gate G2_bates across tau in {0.005, 0.02, 0.05, 0.10}
    dom = cvpinn.Domain(v_max=0.5)
    bp = BATES_DEFAULT
    gen = torch.Generator().manual_seed(0)
    xq, vq, _ = cvpinn.sample_with_vmin(512, 32, dom, gen)
    quad_gate = {}
    for qk in ("gh16", "gh32", "gh64", "split_gl32"):
        quad_gate[qk] = {}
        for tval in (0.005, 0.02, 0.05, 0.10):
            tt = torch.full_like(xq, tval)
            lhs = _operator_bates_quad(lambda a, b, c: bmod.merton_carrier_expected(a, b, c, bp), xq, vq, tt, bp, quad_kind=qk, clamp_jump_domain=False)
            rhs = -bmod.source_bates(xq, vq, tt, bp)
            quad_gate[qk][str(tval)] = float((lhs - rhs).abs().max().item())
        print(
            f"  [Bates Gate {qk:<10s}] tau=0.005: {quad_gate[qk]['0.005']:.2e}, "
            f"tau=0.02: {quad_gate[qk]['0.02']:.2e}, tau=0.05: {quad_gate[qk]['0.05']:.2e}, tau=0.10: {quad_gate[qk]['0.1']:.2e}",
            flush=True,
        )

    # 4b. Generalized Non-Unit ATM SLV Gate G2 & G3 + ADI oracle
    gslv = GenHestonSLV()
    xg_g, vg_g, tg_g = cvpinn.sample_with_vmin(2048, 128, dom, gen)
    lhs_g = slvmod.operator_slv(lambda a, b, c: cvpinn.bs_call(a, gslv.w_gen_t(b, c)), xg_g, vg_g, tg_g, gslv)
    g2_slv_gen = float((lhs_g + gslv.source_gen(xg_g, vg_g, tg_g)).abs().max().item())
    gslv0 = GenHestonSLV(xi=0.0, skew_amp=0.0)
    g3_slv_gen = float(gslv0.source_gen(xg_g, vg_g, tg_g).abs().max().item())
    print(f"  [Gen-SLV L0(tau)!=1 Gates] G2_slv_gen={g2_slv_gen:.2e}, G3_slv_gen={g3_slv_gen:.2e}", flush=True)

    # Run ADI oracles for Gen-SLV via subprocess (2 workers), then parallel batch for Bates quad + scaling + Gen-SLV!
    adi_specs = [
        ("_eval_adi_gen_slv", (600, 300, 1, 4), "s4_adi_gslv_med", "med"),
        ("_eval_adi_gen_slv", (800, 400, 2, 8), "s4_adi_gslv_fine", "fine"),
    ]
    adi_res = dict(_run_jobs_subproc(adi_specs, max_workers=2))
    gslv_med, gslv_med_sec = adi_res["med"]
    gslv_fine, gslv_fine_sec = adi_res["fine"]
    gslv_mf = t2.score_all_six_buckets(gslv_med, gslv_fine)
    print(
        f"  [Gen-SLV ADI] Med ({gslv_med_sec:.1f}s) vs Fine ({gslv_fine_sec:.1f}s): "
        f"c={gslv_mf['overall']['c']['rel_rmse']:.2e}, gam={gslv_mf['overall']['gam']['rel_rmse']:.2e}",
        flush=True,
    )

    # Queue all Stage 4 training jobs via deadlock-free subprocess runner!
    specs4 = []
    for qk in ("gh16", "gh32", "split_gl32"):
        for s in (0, 1):
            jk = f"s4_bates_{qk}_s{s}"
            j = {"job_key": jk, "quad_kind": qk, "seed": s, "adam_steps": 1500, "lbfgs_per_round": 400}
            specs4.append(("_train_bates_quad_worker", j, jk, ("bates", qk)))
    for n_int in (4096, 16384, 32768):  # 8192 reused from Stage 2 M3_sech_m s0-1!
        for s in (0, 1):
            jk = f"s4_n{n_int}_s{s}"
            j = {
                "job_key": jk,
                "tag": f"n_{n_int}", "arm": f"M3_sech_N{n_int}", "regime": "P2", "seed": s,
                "adam_steps": 1200, "lbfgs_rounds": 2, "lbfgs_per_round": 350,
                "n_base": n_int, "n_rar": n_int // 4, "width": 80, "sech_alpha": 0.35,
            }
            specs4.append(("_train_matched_p2_worker", j, jk, ("n", str(n_int))))
    for w_val in (32, 48, 64, 112):  # 80 reused from Stage 2 M3_sech_m s0-1!
        for s in (0, 1):
            jk = f"s4_w{w_val}_s{s}"
            j = {
                "job_key": jk,
                "tag": f"w_{w_val}", "arm": f"M3_sech_W{w_val}", "regime": "P2", "seed": s,
                "adam_steps": 1200, "lbfgs_rounds": 2, "lbfgs_per_round": 350,
                "n_base": 8192, "n_rar": 2048, "width": w_val, "sech_alpha": 0.35,
            }
            specs4.append(("_train_matched_p2_worker", j, jk, ("w", str(w_val))))
    for arm_g, seeds_g in [("B0_slv_gen", (0, 1)), ("M3_slv_gen", (0, 1, 2))]:
        for s in seeds_g:
            jk = f"s4_{arm_g}_s{s}"
            j = {"job_key": jk, "arm": arm_g, "seed": s, "ref_fine": gslv_fine}
            specs4.append(("_train_gen_slv_worker", j, jk, ("gslv", arm_g)))

    bates_quad_res = {qk: [] for qk in ("gh16", "gh32", "split_gl32")}
    n_res = {"4096": [], "8192": s2["matched_shootout"]["M3_sech_m"]["seeds"][:2], "16384": [], "32768": []}
    w_res = {"32": [], "48": [], "64": [], "80": s2["matched_shootout"]["M3_sech_m"]["seeds"][:2], "112": []}
    gslv_res = {"B0_slv_gen": [], "M3_slv_gen": []}

    def _on_s4(meta, res, cached):
        grp, key = meta
        if grp == "bates":
            bates_quad_res[key].append(res)
        elif grp == "n":
            n_res[key].append(res)
        elif grp == "w":
            w_res[key].append(res)
        else:
            gslv_res[key].append(res)
        cflag = " [cached]" if cached else ""
        print(
            f"  [Stage 4 {grp}:{key:<10s}] s{res['seed']} ({res['train_sec']:.0f}s){cflag}: "
            f"c={res['buckets']['overall']['c']['rel_rmse']:.4f}, "
            f"gam={res['buckets']['overall']['gam']['rel_rmse']:.4f} (Linf={res['buckets']['overall']['gam']['max_abs']:.3f}), "
            f"cxv={res['buckets']['overall']['cxv']['rel_rmse']:.4f}",
            flush=True,
        )
    _run_jobs_subproc(specs4, max_workers=5, on_done=_on_s4)

    out = {
        "bates_quad_gate": quad_gate,
        "bates_quad_trained": {k: aggregate_seed_audits(sorted(v, key=lambda r: r["seed"])) for k, v in bates_quad_res.items()},
        "collocation_scaling": {k: aggregate_seed_audits(sorted(v, key=lambda r: r["seed"])) for k, v in n_res.items()},
        "width_scaling": {k: aggregate_seed_audits(sorted(v, key=lambda r: r["seed"])) for k, v in w_res.items()},
        "gen_slv": {
            "g2_slv_gen": g2_slv_gen,
            "g3_slv_gen": g3_slv_gen,
            "adi_med_sec": round(gslv_med_sec, 2),
            "adi_fine_sec": round(gslv_fine_sec, 2),
            "adi_med_vs_fine": gslv_mf,
            "B0_slv_gen": aggregate_seed_audits(sorted(gslv_res["B0_slv_gen"], key=lambda r: r["seed"])),
            "M3_slv_gen": aggregate_seed_audits(sorted(gslv_res["M3_slv_gen"], key=lambda r: r["seed"])),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    cache["stage4"] = out
    save_cache(cache)
    print(f"[Stage 4] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Stage 5: Honest 6-Thread Pareto + Cached 2D ADI+Spline + High-Dim Parametric
# ==============================================================================

def _time_fn_ms(fn, reps=5):
    fn()  # warmup
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def run_stage5(cache):
    if "stage5" in cache:
        print("[Stage 5] Loaded from cache.", flush=True)
        return cache["stage5"]
    print("[Stage 5] Running single-thread-consistent (6-thr) Pareto, cached 2D ADI+spline, and 7D/10D parametric scaling...", flush=True)
    t0 = time.perf_counter()
    torch.set_num_threads(6)

    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    xg_bates, _ = bmod.bates_eval_grid(BATES_DEFAULT)

    # 1. Exact 16-GL Fourier timing (6 threads)
    t_f1 = _time_fn_ms(lambda: hgv.heston_eval_grid((P1.kappa, P1.theta, P1.xi, P1.rho)), reps=3)
    t_f2 = _time_fn_ms(lambda: hgv.heston_eval_grid((P2.kappa, P2.theta, P2.xi, P2.rho)), reps=3)

    # 2. Honest Cached 2D ADI (600x300) + RectBivariateSpline off-grid benchmark!
    t_adi0 = time.perf_counter()
    xg_s, vg_s, snaps_s = slvmod.solve_adi_slv(SLV_DEFAULT, hgv.EVAL_TAUS, nx=600, nv=300, dt_scale=1, rannacher_steps=4)
    splines = {float(tau): RectBivariateSpline(vg_s, xg_s, snaps_s[float(tau)], kx=3, ky=3) for tau in hgv.EVAL_TAUS}
    adi_build_sec = time.perf_counter() - t_adi0

    def _query_adi_spline():
        out = np.empty(xg_p2.shape, dtype=np.float64)
        for it, tau in enumerate(hgv.EVAL_TAUS):
            spl = splines[float(tau)]
            for iv, vv in enumerate(hgv.EVAL_VS):
                xs_r = xg_p2[it, iv, :]
                va = np.full_like(xs_r, float(vv))
                _ = spl(va, xs_r, dx=0, dy=0, grid=False)
                cx = spl(va, xs_r, dx=0, dy=1, grid=False)
                cxx = spl(va, xs_r, dx=0, dy=2, grid=False)
                _ = spl(va, xs_r, dx=1, dy=0, grid=False)
                _ = spl(va, xs_r, dx=1, dy=1, grid=False)
                _ = spl(va, xs_r, dx=2, dy=0, grid=False)
                out[it, iv, :] = cxx - cx
        return out
    adi_spline_query_ms = _time_fn_ms(_query_adi_spline, reps=5)
    print(f"  [Cached 2D ADI + Bicubic Spline] build={adi_build_sec:.2f}s, 875-pt 6-Greek query={adi_spline_query_ms:.2f} ms", flush=True)

    # 3. Single-thread-consistent (6-thread) inference latencies across all single-surface PINNs
    infer_ms = {}
    for key, kind, arm, reg, xg in [
        ("M1_P2", "tier1", "M1", "P2", xg_p2),
        ("M2_zv_lw_P2", "tier2", "M2_zv_lw", "P2", xg_p2),
        ("M3_rar_80_P2", "m3", "M3_rar_80", "P2", xg_p2),
        ("M3_sech_80_P2", "m3", "M3_sech_80", "P2", xg_p2),
        ("M3_slv", "slv", "M3_slv", "SLV", xg_p2),
        ("M3_bates", "bates", "M3_bates", "BATES", xg_bates),
    ]:
        pfn, _, _ = load_existing_checkpoint_price_fn(kind, arm, reg, 0)
        infer_ms[key] = round(_time_fn_ms(lambda: t2.evaluate_all_greeks(pfn, xg), reps=5), 2)

    # 4. High-Dimensional Parametric Scaling: Evaluate 7D Heston (M3_param_wide) & 10D Bates (M3_param_bates_13d)
    # on 20 random out-of-sample parameter vectors across full 875-pt 6-Greek grids!
    rng = np.random.default_rng(2026)

    # 4a. 7D Heston manifold (x, v, tau, kappa, theta, xi, rho) -> d_param = 4
    pfn_h7, box_h7 = dc.load_surrogate(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"))
    with open(os.path.join("runs", "param", "M3_param_wide_seed0.json")) as f:
        j_h7 = json.load(f)
    h7_train_sec = float(j_h7.get("total_sec", j_h7.get("adam_sec", 0.0) + sum(r.get("lbfgs_sec", 0.0) for r in j_h7.get("rounds", []))))
    # Count exact params
    ck_h7 = torch.load(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"), map_location="cpu", weights_only=True)
    h7_nparams = int(sum(v.numel() for v in ck_h7["state_dict"].values()))

    h7_errs = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    h7_q_ms = []
    for i in range(20):
        kap = float(rng.uniform(0.5, 6.0))
        tht = float(rng.uniform(0.015, 0.14))
        xi = float(rng.uniform(0.15, 1.10))
        rho = float(rng.uniform(-0.90, -0.20))
        xg_i, ref_i = hgv.heston_eval_grid((kap, tht, xi, rho))
        def _eval_h7(kp=kap, th=tht, xi_=xi, rh=rho, xgi=xg_i):
            return t2.evaluate_all_greeks(
                lambda x, v, tau: pfn_h7(x, v, tau, torch.full_like(x, kp), torch.full_like(x, th), torch.full_like(x, xi_), torch.full_like(x, rh)),
                xgi,
            )
        t_q = time.perf_counter()
        pred_i = _eval_h7()
        h7_q_ms.append((time.perf_counter() - t_q) * 1e3)
        sc_i = t2.score_all_six_buckets(pred_i, ref_i)
        for k in h7_errs:
            h7_errs[k].append(sc_i["overall"][k]["rel_rmse"])

    # 4b. 10D Bates manifold (x, v, tau, kappa, theta, xi, rho, lam, mu_j, sig_j) -> d_param = 7
    ck_b10 = torch.load(cpb.DEFAULT_BATES_PARAM_CKPT, map_location="cpu", weights_only=False)
    with open(cpb.DEFAULT_BATES_PARAM_JSON) as f:
        j_b10 = json.load(f)
    b10_train_sec = float(j_b10.get("total_sec", j_b10.get("adam_sec", 0.0) + sum(r.get("lbfgs_sec", 0.0) for r in j_b10.get("rounds", []))))
    b10_box = cpb.BatesParamBox(**ck_b10["box_dict"]) if "box_dict" in ck_b10 else cpb.BatesParamBox(**j_b10["box"])
    b10_dom = cvpinn.Domain(v_max=float(ck_b10.get("v_max", j_b10.get("v_max", 1.0))))
    b10_net = m3.FlexMlp(13, width=int(ck_b10.get("width", j_b10.get("width", 160))), depth=int(ck_b10.get("depth", j_b10.get("depth", 5))), act="tanh")
    b10_net.load_state_dict(ck_b10["state_dict"])
    b10_net.eval()
    for pr in b10_net.parameters():
        pr.requires_grad_(False)
    b10_nparams = m3.count_parameters(b10_net)
    u_b10 = cpb.make_u_param_bates(b10_net, b10_dom, b10_box, sech_alpha=float(ck_b10.get("sech_alpha", 0.35)))
    pfn_b10 = cpb.make_price_param_bates(u_b10, n_merton=b10_box.n_merton)

    b10_errs = {k: [] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    b10_q_ms = []
    for i in range(20):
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
        t_q = time.perf_counter()
        pred_i = t2.evaluate_all_greeks(
            lambda x, v, tau: pfn_b10(
                x, v, tau,
                torch.full_like(x, bp_i.kappa), torch.full_like(x, bp_i.theta),
                torch.full_like(x, bp_i.xi), torch.full_like(x, bp_i.rho),
                torch.full_like(x, bp_i.lam), torch.full_like(x, bp_i.mu_j), torch.full_like(x, bp_i.sig_j),
            ),
            xg_i,
        )
        b10_q_ms.append((time.perf_counter() - t_q) * 1e3)
        sc_i = t2.score_all_six_buckets(pred_i, ref_i)
        for k in b10_errs:
            b10_errs[k].append(sc_i["overall"][k]["rel_rmse"])

    print(
        f"  [7D Heston Manifold ({h7_nparams}p, train={h7_train_sec:.0f}s)] 20 OOS surfaces: "
        f"c={np.median(h7_errs['c']):.4f}, gam={np.median(h7_errs['gam']):.4f}, cv={np.median(h7_errs['cv']):.4f}, q={np.median(h7_q_ms):.1f}ms",
        flush=True,
    )
    print(
        f"  [10D Bates Manifold ({b10_nparams}p, train={b10_train_sec:.0f}s)] 20 OOS surfaces: "
        f"c={np.median(b10_errs['c']):.4f}, gam={np.median(b10_errs['gam']):.4f}, cv={np.median(b10_errs['cv']):.4f}, q={np.median(b10_q_ms):.1f}ms",
        flush=True,
    )

    # High-dimensional scaling table: M=8 Chebyshev nodes per parametric axis vs amortized CV-RBA-PINN
    # Note: for non-affine SLV/PIDE, each tensor node requires 1 ADI solve (adi_build_sec ~ 33s).
    # For affine Heston, each tensor node requires 1 16-GL Fourier solve (~0.6s).
    m_cheb = 8
    scaling_rows = []
    for d_p in (0, 1, 2, 3, 4, 7):
        n_nodes = m_cheb ** d_p
        scaling_rows.append({
            "d_param": d_p,
            "total_dim": 3 + d_p,
            "cheb_nodes_M8": int(n_nodes),
            "tensor_adi_sec": float(n_nodes * adi_build_sec),
            "tensor_fourier_sec": float(n_nodes * (0.5 * (t_f1 + t_f2) / 1e3)),
        })

    out = {
        "threads": 6,
        "fourier_16gl_ms": {"P1": round(t_f1, 2), "P2": round(t_f2, 2)},
        "cached_adi_spline": {
            "grid": "600x300x1350t",
            "build_sec": round(adi_build_sec, 2),
            "query_875pt_6greek_ms": round(adi_spline_query_ms, 2),
        },
        "single_surface_infer_ms_6thr": infer_ms,
        "parametric_7d_heston": {
            "n_params": h7_nparams,
            "train_sec": round(h7_train_sec, 2),
            "query_875pt_6greek_ms": round(float(np.median(h7_q_ms)), 2),
            "oos_20_median_rel_rmse": {k: float(np.median(v)) for k, v in h7_errs.items()},
            "oos_20_mean_rel_rmse": {k: float(np.mean(v)) for k, v in h7_errs.items()},
        },
        "parametric_10d_bates": {
            "n_params": b10_nparams,
            "train_sec": round(b10_train_sec, 2),
            "query_875pt_6greek_ms": round(float(np.median(b10_q_ms)), 2),
            "oos_20_median_rel_rmse": {k: float(np.median(v)) for k, v in b10_errs.items()},
            "oos_20_mean_rel_rmse": {k: float(np.mean(v)) for k, v in b10_errs.items()},
        },
        "highdim_scaling_M8": scaling_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    cache["stage5"] = out
    save_cache(cache)
    print(f"[Stage 5] Completed in {out['elapsed_sec']:.1f}s.", flush=True)
    return out


# ==============================================================================
# Stage 6: 6 Publication-Grade Vector PDF Figures (paper/papers/figs_p1/)
# ==============================================================================

def _setup_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def run_stage6(s1, s2, s3, s4, s5):
    print("[Stage 6] Generating 6 dedicated vector PDF figures under paper/papers/figs_p1/...", flush=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    _setup_pub_style()

    C_NAVY = "#1b365d"
    C_TEAL = "#008080"
    C_RED = "#c0392b"
    C_ORANGE = "#d35400"
    C_PURPLE = "#6c3483"
    C_GRAY = "#566573"
    C_GREEN = "#1e8449"

    # --------------------------------------------------------------------------
    # Fig 1: NTK/Hessian Spectrum, Self-Similar Collapse, and Theorem 1 Correlation
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35), constrained_layout=True)

    # (a) Normalized NTK / Gauss-Newton eigenvalue spectrum (at init)
    ax = axes[0]
    ntk = s2["ntk_spectrum"]
    idx = np.arange(1, 101)
    styles = [
        ("init::B0", "B0 (soft payoff)", C_RED, "-"),
        ("init::A0_intr", "A0_intr (hard intrinsic)", C_ORANGE, "--"),
        ("init::A1_spot", "A1 (spot-var carrier)", C_PURPLE, "-."),
        ("init::M1_exp", "M1 (exp-var, unwt.)", C_TEAL, ":"),
        ("init::M3_sech_lw", "M3_sech_80 (exp-var + lw)", C_NAVY, "-"),
    ]
    for key, lbl, col, ls in styles:
        eigs = np.array(ntk[key]["top_128_norm_eigs"][:100])
        k50 = ntk[key]["kappa_1_50"]
        ax.semilogy(idx, eigs, color=col, ls=ls, lw=1.7, label=f"{lbl} ($\\kappa_{{50}}={k50:.1e}$)")
    ax.set_xlabel("Eigenvalue index $k$")
    ax.set_ylabel("Normalized NTK eigenvalue $\\lambda_k / \\lambda_1$")
    ax.set_title("(a) Gauss–Newton / NTK Spectrum (Init)")
    ax.set_ylim(1e-10, 2.0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5)

    # (b) Self-similar near-expiry collapse u_phi / tau vs z on P2 (M3_sech_80)
    ax = axes[1]
    pfn_sech, _, _ = load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", 0)
    zs_plot = np.linspace(-3.5, 3.5, 161)
    v_fix = 0.04
    for tau_v, col, ls in [(0.08, C_TEAL, "-"), (0.02, C_ORANGE, "--"), (0.005, C_NAVY, "-.")]:
        w_v = float(hgv.w_exp_stable(v_fix, tau_v, P2.kappa, P2.theta))
        x_t = torch.tensor(zs_plot * math.sqrt(w_v), dtype=torch.float64)
        v_t = torch.full_like(x_t, v_fix)
        t_t = torch.full_like(x_t, tau_v)
        with torch.no_grad():
            u_val = (pfn_sech(x_t, v_t, t_t) - cvpinn.bs_call(x_t, torch.full_like(x_t, w_v))).numpy()
        ax.plot(zs_plot, u_val / tau_v, color=col, ls=ls, lw=1.7, label=f"$\\tau = {tau_v}$")
    ax.set_xlabel("Self-similar moneyness $z = x / \\sqrt{w_{\\mathrm{exp}}}$")
    ax.set_ylabel("Normalized correction rate $u_\\phi / \\tau$")
    ax.set_title("(b) Self-Similar Collapse on P2 ($v = 0.04$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (c) Empirical Theorem 1 correlation: weighted PDE residual vs Gamma & Vanna errors
    ax = axes[2]
    pts_valid = [pt for pt in s1["thm1_correlation"] if pt["weighted_pde_res_l2"] > 0 and pt["arm"] != "A0_intr"]
    pts_a0 = [pt for pt in s1["thm1_correlation"] if pt["arm"] == "A0_intr"]
    rx = np.array([pt["weighted_pde_res_l2"] for pt in pts_valid])
    yg = np.array([pt["gam_rel"] for pt in pts_valid])
    yv = np.array([pt["cxv_rel"] for pt in pts_valid])
    ax.loglog(rx, yg, "o", color=C_NAVY, ms=5.5, label="Gamma rel. RMSE")
    ax.loglog(rx, yv, "s", color=C_TEAL, ms=5.0, alpha=0.85, label="Vanna rel. RMSE")
    if pts_a0:
        ax.loglog([pts_a0[0]["weighted_pde_res_l2"]], [pts_a0[0]["gam_rel"]], "x", color=C_RED, ms=7.0, mew=1.8, label="A0_intr (misses $\\delta(x)$)")
    # Power-law guide line on valid smooth/CV models
    slp, icp = np.polyfit(np.log10(rx), np.log10(yg), 1)
    r2_val = float(np.corrcoef(np.log10(rx), np.log10(yg))[0, 1] ** 2)
    r_line = np.logspace(np.log10(rx.min() * 0.8), np.log10(rx.max() * 1.2), 50)
    ax.loglog(r_line, 10 ** (icp + slp * np.log10(r_line)), "--", color=C_NAVY, lw=1.2, alpha=0.8, label=f"Fit: slope ${slp:.2f}$ ($R^2={r2_val:.2f}$)")
    for pt in pts_valid:
        if pt["arm"] == "B0":
            ax.annotate("B0", (pt["weighted_pde_res_l2"], pt["gam_rel"]), xytext=(-16, -12), textcoords="offset points", fontsize=6.6, color=C_GRAY)
        elif pt["arm"] == "M1":
            ax.annotate("M1", (pt["weighted_pde_res_l2"], pt["gam_rel"]), xytext=(5, -3), textcoords="offset points", fontsize=6.6, color=C_GRAY)
        elif pt["arm"] == "M2_zv_lw":
            ax.annotate("M2", (pt["weighted_pde_res_l2"], pt["gam_rel"]), xytext=(-18, 2), textcoords="offset points", fontsize=6.6, color=C_GRAY)
        elif pt["arm"] == "M3_sech_80":
            ax.annotate("M3_sech", (pt["weighted_pde_res_l2"], pt["gam_rel"]), xytext=(-46, -2), textcoords="offset points", fontsize=6.6, color=C_NAVY, fontweight="bold")
    ax.set_xlabel("Weighted PDE residual $\\|r\\|_{L^2(\\tilde{w})}$")
    ax.set_ylabel("875-pt Relative $\\ell_2$ Greek Error")
    ax.set_title("(c) A Posteriori Residual–Greek Coupling")
    ax.set_ylim(1.2e-2, 1.8)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.2)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_1_conditioning_and_collapse.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Fig 2: Compute-Matched 4x80 Shootout, Ablation Ladder & Multi-Seed Alpha Sweep
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), constrained_layout=True)

    # (a) Compute- & width-matched 4x80 shootout (3 seeds)
    ax = axes[0]
    sh = s2["matched_shootout"]
    order_sh = [
        ("A0_intr_rar80", "A0_intr\n(4×80)"),
        ("B0_rar80", "B0\n(4×80)"),
        ("M3_ff_mod_m", "CV+FF\nModMLP"),
        ("M3_gpinn_m", "CV+\ngPINN"),
        ("M3_rba_m", "CV+\nRBA"),
        ("M3_rad_m", "CV+\nRAD"),
        ("M3_corner_m", "CV+\nCorner"),
        ("M3_sech_m", "CV+sech\n(Ours)"),
    ]
    xs = np.arange(len(order_sh))
    g_m = [sh[k]["overall_mean"]["gam"] * 100.0 for k, _ in order_sh]
    g_s = [sh[k]["overall_sd"]["gam"] * 100.0 for k, _ in order_sh]
    v_m = [sh[k]["overall_mean"]["cxv"] * 100.0 for k, _ in order_sh]
    v_s = [sh[k]["overall_sd"]["cxv"] * 100.0 for k, _ in order_sh]
    w_bar = 0.36
    ax.bar(xs - w_bar / 2, g_m, w_bar, yerr=g_s, color=C_NAVY, capsize=2.2, label="Gamma (%)")
    ax.bar(xs + w_bar / 2, v_m, w_bar, yerr=v_s, color=C_TEAL, capsize=2.2, alpha=0.88, label="Vanna (%)")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in order_sh], fontsize=6.6)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(a) Compute-Matched $4\\times 80$ Shootout (P2, 3s)")
    ax.set_ylim(1.0, 220.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) Full 3-tier ablation ladder + static/calendar arbitrage counts
    ax = axes[1]
    aud = s1["audited"]
    lad = [
        ("P2::B0", "B0"),
        ("P2::A1", "A1"),
        ("P2::M1_noz", "M1_noz"),
        ("P2::M1", "M1"),
        ("P2::M2_zv_lw", "M2"),
        ("P2::M3_rar_80", "M3_rar"),
        ("P2::M3_sech_80", "M3_sech"),
    ]
    xl = np.arange(len(lad))
    for metric, lbl, col, mk in [("gam", "Gamma", C_NAVY, "o"), ("cxv", "Vanna", C_TEAL, "s"), ("cv", "Vega", C_ORANGE, "^"), ("cvv", "Volga", C_PURPLE, "D")]:
        vals = [aud[k]["overall_mean"][metric] * 100.0 for k, _ in lad]
        ax.semilogy(xl, vals, marker=mk, color=col, lw=1.5, ms=4.5, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([l for _, l in lad], fontsize=7.0, rotation=20)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(b) 3-Tier Ablation Ladder (P2, 6 Greeks)")
    ax.set_ylim(0.8, 600.0)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.7)

    # (c) Extended 3-seed alpha sweep showing plateau [0.10, 0.50] and over-damping breakdown at 0.80, 1.20
    ax = axes[2]
    asw = s3["alpha_sweep_3seed"]
    a_vals = np.array([0.00, 0.10, 0.20, 0.35, 0.50, 0.80, 1.20])
    gm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["gam"] * 100.0 for a in a_vals])
    gs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["gam"] * 100.0 for a in a_vals])
    vm_a = np.array([asw[f"{a:.2f}"]["overall_mean"]["cxv"] * 100.0 for a in a_vals])
    vs_a = np.array([asw[f"{a:.2f}"]["overall_sd"]["cxv"] * 100.0 for a in a_vals])
    ax.axvspan(0.15, 0.52, color=C_GREEN, alpha=0.10, label="Insensitive plateau")
    ax.errorbar(a_vals, gm_a, yerr=gs_a, fmt="-o", color=C_NAVY, lw=1.6, ms=4.8, capsize=2.5, label="Gamma RMSE (%)")
    ax.errorbar(a_vals, vm_a, yerr=vs_a, fmt="--s", color=C_TEAL, lw=1.5, ms=4.5, capsize=2.5, label="Vanna RMSE (%)")
    ax.set_xlabel("Wing-envelope decay rate $\\alpha$ in $\\mathrm{sech}(\\alpha z)$")
    ax.set_ylabel("3-Seed Mean Relative RMSE (%)")
    ax.set_title("(c) Wing-Envelope Sweep $\\alpha \\in [0, 1.20]$ (3s)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_2_matched_shootout_and_ladder.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Fig 3: Flagship M3_sech_80 Error Surfaces & Hardest Slice Profiles (P2)
    # --------------------------------------------------------------------------
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    preds_p2 = {}
    for arm_k, kind_k in [("B0", "tier1"), ("M1", "tier1"), ("M3_sech_80", "m3")]:
        pfn, _, _ = load_existing_checkpoint_price_fn(kind_k, arm_k, "P2", 0)
        preds_p2[arm_k] = evaluate_all_greeks_and_theta(pfn, xg_p2)

    fig = plt.figure(figsize=(11.4, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])
    zs_arr = np.asarray(hgv.EVAL_ZS)
    vs_arr = np.asarray(hgv.EVAL_VS)
    # Top row: log-scale absolute Gamma error heatmap at tau = 0.02 (idx 0) across (z, v)
    vmin_h, vmax_h = 1e-4, 25.0
    for col_i, (arm_k, title_k) in enumerate([("B0", "(a) B0 $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$)"), ("M1", "(b) M1 $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$)"), ("M3_sech_80", "(c) M3_sech_80 $|\\hat{\\Gamma}-\\Gamma|$ ($\\tau=0.02$)")]):
        ax = fig.add_subplot(gs[0, col_i])
        err = np.maximum(np.abs(preds_p2[arm_k]["gam"][0] - ref_p2["gam"][0]), vmin_h)
        im = ax.pcolormesh(zs_arr, np.arange(len(vs_arr)), err, shading="nearest", norm=LogNorm(vmin=vmin_h, vmax=vmax_h), cmap="magma_r")
        ax.set_yticks(np.arange(len(vs_arr)))
        ax.set_yticklabels([f"{v:.3f}" for v in vs_arr])
        ax.set_xlabel("Self-similar moneyness $z$")
        if col_i == 0:
            ax.set_ylabel("Variance $v$")
        ax.set_title(title_k)
        if col_i == 2:
            cb = fig.colorbar(im, ax=ax, pad=0.02)
            cb.set_label("Abs. Gamma error")

    # Bottom row: 1D hardest boundary slice (tau=0.05 idx 1, v=0.005 idx 0) for Gamma, Vanna, Volga!
    it_s, iv_s = 1, 0
    for col_i, (gkey, ylab, ttl) in enumerate([
        ("gam", "Normalized Gamma $\\Gamma_{\\mathrm{norm}}$", "(d) Slice Gamma ($\\tau=0.05, v=0.005$)"),
        ("cxv", "Vanna $c_{xv}$", "(e) Slice Vanna ($\\tau=0.05, v=0.005$)"),
        ("cvv", "Volga $c_{vv}$", "(f) Slice Volga ($\\tau=0.05, v=0.005$)"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        ax.plot(zs_arr, ref_p2[gkey][it_s, iv_s], color="black", lw=2.0, label="Exact Fourier")
        ax.plot(zs_arr, preds_p2["B0"][gkey][it_s, iv_s], color=C_RED, ls=":", lw=1.4, label="B0")
        ax.plot(zs_arr, preds_p2["M1"][gkey][it_s, iv_s], color=C_ORANGE, ls="--", lw=1.4, label="M1")
        ax.plot(zs_arr, preds_p2["M3_sech_80"][gkey][it_s, iv_s], color=C_NAVY, ls="-.", lw=1.6, label="M3_sech_80")
        ax.set_xlabel("Self-similar moneyness $z$")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        if col_i == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_3_error_surfaces_and_slices.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Fig 4: Convergence Scaling (Collocation N_int, Width W, and Training Descent)
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), constrained_layout=True)

    # (a) Collocation scaling N_int (L2 rel RMSE & Linf max abs)
    ax = axes[0]
    ns = np.array([4096, 8192, 16384, 32768])
    c_sc = s4["collocation_scaling"]
    g_l2 = np.array([c_sc[str(n)]["overall_mean"]["gam"] * 100.0 for n in ns])
    v_l2 = np.array([c_sc[str(n)]["overall_mean"]["cxv"] * 100.0 for n in ns])
    g_li = np.array([c_sc[str(n)]["overall_max_abs_mean"]["gam"] for n in ns])
    slp_n, _ = np.polyfit(np.log10(ns), np.log10(g_l2), 1)
    ax.loglog(ns, g_l2, "-o", color=C_NAVY, lw=1.6, ms=5.0, label=f"Gamma $\\ell_2$ (%) [rate ${slp_n:.2f}$]")
    ax.loglog(ns, v_l2, "--s", color=C_TEAL, lw=1.5, ms=4.8, label="Vanna $\\ell_2$ (%)")
    ax.loglog(ns, g_li, ":^", color=C_RED, lw=1.5, ms=4.8, label="Gamma $\\ell_\\infty$ max abs")
    ax.set_xticks(ns)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.set_xlabel("Base collocation count $N_{\\mathrm{int}}$")
    ax.set_ylabel("Error ($\\ell_2$ % / $\\ell_\\infty$ abs.)")
    ax.set_title("(a) Collocation Convergence (P2, $4\\times 80$)")
    ax.set_ylim(1.8, 22.0)
    ax.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=6.6)

    # (b) Network width scaling W
    ax = axes[1]
    ws = np.array([32, 48, 64, 80, 112])
    w_sc = s4["width_scaling"]
    gw = np.array([w_sc[str(w)]["overall_mean"]["gam"] * 100.0 for w in ws])
    vw = np.array([w_sc[str(w)]["overall_mean"]["cxv"] * 100.0 for w in ws])
    vgw = np.array([w_sc[str(w)]["overall_mean"]["cv"] * 100.0 for w in ws])
    ax.semilogy(ws, gw, "-o", color=C_NAVY, lw=1.6, ms=5.0, label="Gamma $\\ell_2$ (%)")
    ax.semilogy(ws, vw, "--s", color=C_TEAL, lw=1.5, ms=4.8, label="Vanna $\\ell_2$ (%)")
    ax.semilogy(ws, vgw, "-.^", color=C_ORANGE, lw=1.5, ms=4.8, label="Vega $\\ell_2$ (%)")
    ax.set_xticks(ws)
    ax.set_xlabel("Hidden layer width $W$ (depth $= 4$)")
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(b) Network Capacity Scaling (P2)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    # (c) Stage-by-stage weighted PDE loss descent (from logged M3 JSON trajectories!)
    ax = axes[2]
    for arm_k, lbl_k, col_k, ls_k in [
        ("M3_rar_80", "M3_rar_80", C_TEAL, "--"),
        ("M3_sech_80", "M3_sech_80 (flagship)", C_NAVY, "-"),
        ("M3_rar_112_arb", "M3_rar_112_arb", C_RED, ":"),
        ("M3_rar_112_silu", "M3_rar_112_silu", C_ORANGE, "-."),
    ]:
        with open(os.path.join("runs", "m3", f"{arm_k}_P2_seed0.json")) as f:
            j = json.load(f)
        ti = j["train_info"]
        xs_t, ys_t = [], []
        for st, lv in ti["adam_trace"]:
            xs_t.append(st)
            ys_t.append(lv)
        cur_x = 4000
        for rd_i in ti["lbfgs_rounds"]:
            for ev, lv in rd_i["trace"]:
                if ev == 0:
                    continue
                xs_t.append(cur_x + ev)
                ys_t.append(lv)
            cur_x += rd_i["lbfgs_evals"]
        ax.semilogy(xs_t, ys_t, color=col_k, ls=ls_k, lw=1.5, label=lbl_k)
    ax.axvline(4000, color=C_GRAY, ls=":", lw=1.0)
    ax.text(4120, 4e-4, "RAR-L-BFGS", fontsize=6.8, color=C_GRAY)
    ax.set_xlabel("Cumulative optimizer evaluations")
    ax.set_ylabel("Weighted PDE + Edge Loss")
    ax.set_title("(c) Stage-by-Stage Loss Descent (P2)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_4_convergence_scaling.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Fig 5: Non-Affine Heston-SLV (Unit & Gen L0!=1) & Nonlocal Bates PIDE + Quadrature
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5), constrained_layout=True)
    gkeys = ("c", "cx", "gam", "cv", "cxv", "cvv")
    glbls = ["Price", "Delta", "Gamma", "Vega", "Vanna", "Volga"]
    x6 = np.arange(6)

    # (a) Non-affine 2D Heston-SLV: B0_slv vs M3_slv (L0=1) vs M3_slv_gen (L0!=1)
    ax = axes[0]
    b0_s = s1["audited"]["SLV::B0_slv"]["overall_mean"]
    m3_s = s1["audited"]["SLV::M3_slv"]["overall_mean"]
    m3_g = s4["gen_slv"]["M3_slv_gen"]["overall_mean"]
    wb = 0.27
    ax.bar(x6 - wb, [b0_s[k] * 100 for k in gkeys], wb, color=C_RED, alpha=0.85, label="B0_slv ($L_0=1$)")
    ax.bar(x6, [m3_s[k] * 100 for k in gkeys], wb, color=C_NAVY, label="M3_slv ($L_0=1$, 3s)")
    ax.bar(x6 + wb, [m3_g[k] * 100 for k in gkeys], wb, color=C_TEAL, label="M3_slv_gen ($L_0(\\tau)\\neq 1$, 3s)")
    ax.set_yscale("log")
    ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=7.2)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(a) Non-Affine 2D Heston-SLV (vs. Fine ADI)")
    ax.set_ylim(0.01, 550.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)

    # (b) Nonlocal 2D Bates SVJ PIDE: B0_bates (3s) vs M3_bates (3s) across 6 Greeks
    ax = axes[1]
    b0_b = s3["B0_bates_3seed"]
    m3_b = s1["audited"]["BATES::M3_bates"]
    wb2 = 0.36
    ax.bar(x6 - wb2 / 2, [b0_b["overall_mean"][k] * 100 for k in gkeys], wb2,
           yerr=[b0_b["overall_sd"][k] * 100 for k in gkeys], color=C_RED, alpha=0.85, capsize=2.2, label="B0_bates (direct 16-GH, 3s)")
    ax.bar(x6 + wb2 / 2, [m3_b["overall_mean"][k] * 100 for k in gkeys], wb2,
           yerr=[m3_b["overall_sd"][k] * 100 for k in gkeys], color=C_NAVY, capsize=2.2, label="M3_bates (Merton CV, 3s)")
    ax.set_yscale("log")
    ax.set_xticks(x6); ax.set_xticklabels(glbls, fontsize=7.2)
    ax.set_ylabel("Relative $\\ell_2$ RMSE (%) [log]")
    ax.set_title("(b) Nonlocal 2D Bates SVJ PIDE (3 Seeds)")
    ax.set_ylim(0.02, 550.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # (c) Bates Quadrature Refinement: Gate G2_bates aliasing vs tau (and trained Gamma callout)
    ax = axes[2]
    qg = s4["bates_quad_gate"]
    taus_q = np.array([0.005, 0.02, 0.05, 0.10])
    for qk, lbl, col, mk in [
        ("gh16", "16-GH (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh16"]["overall_mean"]["gam"] * 100), C_RED, "o"),
        ("gh32", "32-GH (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["gh32"]["overall_mean"]["gam"] * 100), C_ORANGE, "s"),
        ("gh64", "64-GH (gate only)", C_PURPLE, "^"),
        ("split_gl32", "Split-GL-32 (trained $\\Gamma$: %.2f%%)" % (s4["bates_quad_trained"]["split_gl32"]["overall_mean"]["gam"] * 100), C_NAVY, "D"),
    ]:
        vals = [max(qg[qk][str(t)], 1e-16) for t in taus_q]
        ax.loglog(taus_q, vals, marker=mk, color=col, lw=1.6, ms=5.0, label=lbl)
    ax.set_xlabel("Maturity $\\tau$")
    ax.set_ylabel("Raw-Carrier Gate G2 Error ($\\ell_\\infty$)")
    ax.set_title("(c) Bates Jump-Quadrature Refinement")
    ax.set_ylim(1e-15, 2e-1)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_5_slv_and_bates_pide.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Fig 6: Honest Single-Surface Pareto & High-Dimensional Parametric Scaling
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), constrained_layout=True)

    # (a) Honest Single-Surface Total Build+Query Cost vs Gamma Accuracy (showing ADI+Spline dominates fixed 2D!)
    ax = axes[0]
    aud = s1["audited"]
    pts_p = [
        ("16-GL Fourier\n(Affine)", 0.5 * (s5["fourier_16gl_ms"]["P1"] + s5["fourier_16gl_ms"]["P2"]) / 1e3, 2.5e-10, C_GREEN, "*"),
        ("Cached 2D ADI\n+ Spline (SLV)", s5["cached_adi_spline"]["build_sec"], 0.054, C_TEAL, "D"),
        ("M1 (P2)", 658.2, aud["P2::M1"]["overall_mean"]["gam"] * 100, C_ORANGE, "o"),
        ("M2_zv_lw (P2)", 907.4, aud["P2::M2_zv_lw"]["overall_mean"]["gam"] * 100, C_PURPLE, "s"),
        ("M3_sech_80 (P2)", aud["P2::M3_sech_80"]["train_sec_mean"], aud["P2::M3_sech_80"]["overall_mean"]["gam"] * 100, C_NAVY, "P"),
        ("M3_slv (2D)", aud["SLV::M3_slv"]["train_sec_mean"], aud["SLV::M3_slv"]["overall_mean"]["gam"] * 100, C_NAVY, "^"),
        ("M3_bates (PIDE)", aud["BATES::M3_bates"]["train_sec_mean"], aud["BATES::M3_bates"]["overall_mean"]["gam"] * 100, C_RED, "v"),
    ]
    for lbl, t_s, err_p, col, mk in pts_p:
        ax.loglog(t_s, max(err_p, 1e-10), marker=mk, color=col, ms=8.5 if mk == "*" else 6.6, linestyle="none")
        ox, oy = (8, -2)
        if "M1" in lbl:
            ox, oy = (-42, 6)
        elif "M2_zv" in lbl:
            ox, oy = (-74, -4)
        elif "M3_sech" in lbl:
            ox, oy = (-34, -28)
        elif "M3_slv" in lbl:
            ox, oy = (-68, -14)
        elif "M3_bates" in lbl:
            ox, oy = (-42, 8)
        elif "Fourier" in lbl:
            ox, oy = (8, 4)
        elif "Cached" in lbl:
            ox, oy = (8, -8)
        kw_arr = dict(arrowprops=dict(arrowstyle="->", color=col, lw=0.7)) if "M3_sech" in lbl else {}
        ax.annotate(lbl, (t_s, max(err_p, 1e-10)), xytext=(ox, oy), textcoords="offset points", fontsize=6.7, color=col, fontweight="bold" if ("Cached" in lbl or "M3_sech" in lbl) else "normal", **kw_arr)
    ax.set_xlabel("Offline Build + Solve Wall-Clock Time (s, 6-thr CPU)")
    ax.set_ylabel("Gamma Relative $\\ell_2$ RMSE (%)")
    ax.set_title("(a) Single Fixed-Parameter Surface ($d_{\\mathrm{param}}=0$)")
    ax.set_xlim(0.2, 6e3)
    ax.set_ylim(1e-11, 120.0)

    # (b) High-Dimensional Parametric Scaling: Tensor Chebyshev/ADI vs Amortized CV-RBA-PINN
    ax = axes[1]
    sc_rows = s5["highdim_scaling_M8"]
    dps = np.array([r["d_param"] for r in sc_rows])
    t_adi = np.array([r["tensor_adi_sec"] for r in sc_rows])
    t_fou = np.array([r["tensor_fourier_sec"] for r in sc_rows])
    ax.semilogy(dps, t_adi, "-o", color=C_RED, lw=1.8, ms=5.5, label="Tensor-grid 2D ADI ($M=8$ nodes/axis)")
    ax.semilogy(dps, t_fou, "--s", color=C_ORANGE, lw=1.6, ms=5.0, label="Tensor-grid 16-GL Fourier ($M=8$ nodes/axis)")

    # Plot actual measured amortized CV-RBA-PINN checkpoints at d_param = 0, 4 (7D Heston), 7 (10D Bates)
    pin_d = [0, 4, 7]
    pin_t = [aud["SLV::M3_slv"]["train_sec_mean"], s5["parametric_7d_heston"]["train_sec"], s5["parametric_10d_bates"]["train_sec"]]
    ax.semilogy(pin_d, pin_t, "-D", color=C_NAVY, lw=2.0, ms=6.8, label="Amortized CV-RBA-PINN (measured)")
    ax.annotate("7D Heston\n(51k p, med $\\Gamma$=%.1f%%)" % (s5["parametric_7d_heston"]["oos_20_median_rel_rmse"]["gam"] * 100),
                (4, pin_t[1]), xytext=(-86, 26), textcoords="offset points", fontsize=6.6, color=C_NAVY,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax.annotate("10D Bates\n(105k p, med $\\Gamma$=%.1f%%)" % (s5["parametric_10d_bates"]["oos_20_median_rel_rmse"]["gam"] * 100),
                (7, pin_t[2]), xytext=(-88, -40), textcoords="offset points", fontsize=6.6, color=C_NAVY,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax.axvline(2.0, color=C_TEAL, ls=":", lw=1.2)
    ax.text(2.15, 2.5e5, "Non-affine break-even\n($d_{\\mathrm{param}} \\geq 2$)", fontsize=6.7, color=C_TEAL)
    ax.set_xticks(dps)
    ax.set_xticklabels([f"{d}\n({3+d}D)" for d in dps])
    ax.set_xlabel("Parametric dimension $d_{\\mathrm{param}}$ (total manifold dim.)")
    ax.set_ylabel("Offline Surrogate Construction Time (s)")
    ax.set_title("(b) Parametric Manifold Scaling (Curse of Dimensionality)")
    ax.set_ylim(0.3, 4e8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.savefig(os.path.join(FIG_DIR, "fig_p1_6_pareto_and_highdim.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[Stage 6] Saved all 6 vector PDFs to {FIG_DIR}/", flush=True)


# ==============================================================================
# JSON Serialization & Main CLI
# ==============================================================================

def _json_clean(obj):
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items() if k != "td_adi_6out_fine"}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="1,2,3,4,5,6", help="Comma-separated stages to execute.")
    ap.add_argument("--force", default="", help="Comma-separated stages to recompute even if cached.")
    ap.add_argument("--worker-in", default="", help="Internal worker input pickle path.")
    ap.add_argument("--worker-out", default="", help="Internal worker output pickle path.")
    args = ap.parse_args()

    if args.worker_in and args.worker_out:
        with open(args.worker_in, "rb") as f:
            fn_name, payload = pickle.load(f)
        fn_map = {
            "_train_matched_p2_worker": _train_matched_p2_worker,
            "_train_b0_bates_worker": _train_b0_bates_worker,
            "_train_bates_quad_worker": _train_bates_quad_worker,
            "_train_gen_slv_worker": _train_gen_slv_worker,
            "_eval_adi_gen_slv": _eval_adi_gen_slv,
            "_td_adi_worker": _td_adi_worker,
            "_train_independent_put_p2": _train_independent_put_p2,
        }
        res = fn_map[fn_name](payload)
        with open(args.worker_out + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(args.worker_out + ".tmp", args.worker_out)
        return

    stages = {int(x) for x in args.stages.split(",") if x.strip()}
    force = {int(x) for x in args.force.split(",") if x.strip()}

    cache = load_cache()
    for st in force:
        cache.pop(f"stage{st}", None)

    s1 = run_stage1(cache) if 1 in stages else cache.get("stage1")
    s2 = run_stage2(cache) if 2 in stages else cache.get("stage2")
    s3 = run_stage3(cache, s1, s2) if 3 in stages else cache.get("stage3")
    s4 = run_stage4(cache, s2) if 4 in stages else cache.get("stage4")
    s5 = run_stage5(cache) if 5 in stages else cache.get("stage5")
    if 6 in stages:
        run_stage6(s1, s2, s3, s4, s5)

    report = _json_clean({
        "stage1": s1,
        "stage2": s2,
        "stage3": s3,
        "stage4": s4,
        "stage5": s5,
    })
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote comprehensive Paper 1 JCP report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
