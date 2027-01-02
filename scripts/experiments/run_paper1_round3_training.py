#!/usr/bin/env python3
"""Paper 1 Round-3 CPU training suite (Option 2 — complete matched & full-budget runs).

Waves:
  Wave 1 (25 matched-budget runs, 4 parallel 2-thread workers, ~22-25 min):
    1. Exact 2-thread Seed 0 parity check between r2_share and M3_share_m (1 run)
    2. CV+Share outside P2: P1, Feller F=1.00, Feller F=1.50 (seeds 0-2, 9 runs)
    3. Three corner-mechanism controls on P2 (seeds 0-4, 15 runs):
       - CV+Cor-Cent       : 2*tanh(2*v/(kappa*theta*tau)) - 1  (centered, 4x slope, exp tail)
       - CV+Share-SmallTau : (zeta - 0.5) / (zeta + 0.5)        (centered, 4x slope, alg tail, approx zeta)
       - CV+Share-Uncent   : s in [0, 1)                        (uncentered, alg tail, exact beta/alpha)

  Wave 2 (9 full-budget runs, ~3 hours):
    2A (SOLO isolated 6-thread timing + Seed 5, max_workers=1, threads=6):
       - CV-Full+Share on P2 Seed 5
    2B (3 parallel 2-thread workers):
       - CV-Full on P2 Seeds 5, 6, 7
    2C (3 parallel 2-thread workers):
       - CV-Full+Share on P2 Seeds 6, 7 + CV-SLV+Share (L0=1) Seed 0
    2D (2 parallel 2-thread workers):
       - CV-SLV+Share (L0=1) Seeds 1, 2

Usage:
  .venv/bin/python scripts/experiments/run_paper1_round3_training.py --wave 1
  .venv/bin/python scripts/experiments/run_paper1_round3_training.py --wave 2
  .venv/bin/python scripts/experiments/run_paper1_round3_training.py --wave all
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import numpy as np
import torch

import cvpinn
import cvpinn_m3 as m3
import cvpinn_slv as slvmod
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s
import run_paper1_review_experiments as rpe

OUT_DIR = ROOT / "runs" / "paper1_round3_experiments"
JOB_DIR = OUT_DIR / "jobs"
CKPT_DIR = OUT_DIR / "checkpoints"
REF_CACHE_DIR = OUT_DIR / "ref_grids"

P1 = cvpinn.Heston(2.0, 0.04, 0.3, -0.5)
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")

REGIMES = {
    "P2": (P2.kappa, P2.theta, P2.xi, P2.rho),
    "P1": (P1.kappa, P1.theta, P1.xi, P1.rho),
    "F100": (1.5, 1.0 / 12.0, 0.5, -0.7),
    "F150": (1.5, 0.125, 0.5, -0.7),
}


def _load_or_build_heston_ref(regime: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Loads or builds the exact 875-pt 6-output Fourier reference grid for any Heston regime."""
    if regime in ("P1", "P2"):
        p_npz = ROOT / "runs" / "ref_grids" / f"{regime}.npz"
        if p_npz.exists():
            d = np.load(p_npz)
            return d["x_grid"], {k: d[k] for k in GKEYS}
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c_npz = REF_CACHE_DIR / f"{regime}.npz"
    if c_npz.exists():
        d = np.load(c_npz)
        return d["x_grid"], {k: d[k] for k in GKEYS}
    tup = REGIMES[regime]
    xg, ref = hgv.heston_eval_grid(tup)
    np.savez(c_npz, x_grid=xg, **ref)
    return xg, ref


def _make_u_variant(net: torch.nn.Module, variant: str, p: cvpinn.Heston, dom: cvpinn.Domain, sech_alpha: float = 0.35):
    """Builds the maturity-gated residual ansatz u_phi for all Round-3 variants."""
    def u(x, v, tau):
        feats = t2.smooth_features(
            x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False
        )
        w_raw = cvpinn.total_variance(v, tau, p, "expected")
        if variant == "share":
            be = cvpinn.beta(tau, p)
            s_feat = (v * be) / torch.clamp(w_raw, min=1e-30)
            feats.append(2.0 * s_feat - 1.0)
        elif variant == "share_uncent":
            be = cvpinn.beta(tau, p)
            s_feat = (v * be) / torch.clamp(w_raw, min=1e-30)
            feats.append(s_feat)
        elif variant == "share_smalltau":
            # Centered small-maturity share: (zeta - 0.5) / (zeta + 0.5) in [-1, 1)
            # Identical range [-1, 1) and v=0 slope 4/(kappa*theta*tau) to 2*tanh(2*zeta) - 1,
            # differing purely in algebraic vs exponential tail decay.
            kt_tau = torch.clamp(p.kappa * p.theta * tau, min=1e-30)
            zeta = v / kt_tau
            feats.append((zeta - 0.5) / (zeta + 0.5))
        elif variant == "corner_cent":
            # Centered doubled-slope tanh: 2*tanh(2*v/(kappa*theta*tau)) - 1 in [-1, 1)
            kt_tau = torch.clamp(p.kappa * p.theta * tau, min=1e-30)
            feats.append(2.0 * torch.tanh(2.0 * v / kt_tau) - 1.0)
        elif variant == "corner":
            feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
        elif variant != "base":
            raise ValueError(f"Unknown variant: {variant}")
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
        return tau * env * net(feats)
    return u


def _save_pickle_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def run_matched_worker(job: dict) -> dict:
    """Matched-budget worker (4x80 Tanh, 1.2k Adam + 2x350 RAR-L-BFGS, 8192+2048 pts)."""
    job_key = job["job_key"]
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    jcache = JOB_DIR / f"{job_key}.pkl"
    if jcache.exists() and not job.get("force", False):
        with open(jcache, "rb") as f:
            return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(job.get("threads", 2)))

    regime = job["regime"]
    arm = job["arm"]
    variant = job["variant"]
    seed = int(job["seed"])
    p = cvpinn.Heston(*REGIMES[regime])
    dom = cvpinn.Domain(v_max=0.5)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    adam_steps = 1200
    lbfgs_rounds = 2
    lbfgs_per_round = 350
    n_base = 8192
    n_rar = 2048

    n_in = 6 if variant == "base" else 7
    net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
    u = _make_u_variant(net, variant, p, dom, sech_alpha=0.35)
    price_fn = cvpinn.make_price(u, p, "expected")

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-4)
    t0 = time.perf_counter()

    for _ in range(adam_steps):
        x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        xe, ve, te = cvpinn.sample_edges(192, dom, gen)
        r = cvpinn.operator(u, x, v, tau, p) - cvpinn.source(x, v, tau, p, "expected")
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    adam_sec = time.perf_counter() - t0

    total_evals = 0
    last_loss = float("nan")
    for rd in range(1, lbfgs_rounds + 1):
        lx, lv, lt = t2.sample_stratified_z(n_base, 512, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            xp, vp, tp = t2.sample_stratified_z(n_base * 3, 1536, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            scs = []
            for i0 in range(0, len(xp), 4096):
                sl = slice(i0, i0 + 4096)
                rc = cvpinn.operator(u, xp[sl], vp[sl], tp[sl], p) - cvpinn.source(xp[sl], vp[sl], tp[sl], p, "expected")
                with torch.no_grad():
                    scs.append(((1.0 / torch.sqrt(vp[sl] + 0.02)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=n_rar).indices
            lx = torch.cat([lx, xp[top_i].detach()])
            lv = torch.cat([lv, vp[top_i].detach()])
            lt = torch.cat([lt, tp[top_i].detach()])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
        lw_raw = 1.0 / torch.sqrt(lv + 0.02)
        lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()

        def lloss():
            rl = cvpinn.operator(u, lx, lv, lt, p) - src_c
            return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        linfo = rpe._run_lbfgs_counted(net, lloss, lbfgs_per_round, history_size=80)
        total_evals += linfo["n_evals"]
        last_loss = linfo["best_loss"]

    train_sec = time.perf_counter() - t0
    if job.get("save_ckpt", False):
        torch.save(
            {"arm": arm, "variant": variant, "regime": regime, "seed": seed, "state_dict": net.state_dict()},
            CKPT_DIR / f"{job_key}.pt",
        )

    xg, ref = _load_or_build_heston_ref(regime)
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)
    ext_val = rpe.extended_val_scores(pred, ref)

    fresh = None
    if regime == "P2":
        with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
            suites = pickle.load(f)
        fresh = rpe.score_fresh_extended(price_fn, suites)

    # Fixed audit batch residual
    gen_tr = torch.Generator().manual_seed(999)
    xr, vr, tr = t2.sample_stratified_z(4096, 256, p, dom, gen_tr, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    rw_tr = 1.0 / torch.sqrt(vr + 0.02)
    rw_tr = (rw_tr / torch.sqrt((rw_tr ** 2).mean() + 1e-30)).detach()
    r_fin = (cvpinn.operator(u, xr, vr, tr, p) - cvpinn.source(xr, vr, tr, p, "expected")).detach()
    fin_wres = float(torch.sqrt(((rw_tr * r_fin) ** 2).mean()).item())

    out_rec = {
        "job_key": job_key,
        "arm": arm,
        "variant": variant,
        "regime": regime,
        "seed": seed,
        "threads": int(job.get("threads", 2)),
        "n_params": m3.count_parameters(net),
        "adam_sec": round(adam_sec, 2),
        "train_sec": round(train_sec, 2),
        "lbfgs_evals": int(total_evals),
        "lbfgs_best_loss": float(last_loss),
        "final_weighted_pde_res_l2": fin_wres,
        "buckets": bks,
        "extended_val": ext_val,
        "arb": arb,
        "dist": dist,
        "fresh_suites": fresh,
    }
    _save_pickle_atomic(jcache, out_rec)
    return out_rec


def run_full_budget_worker(job: dict) -> dict:
    """Full-budget worker (4x80 Tanh, 4k Adam + 3x1.2k RAR-L-BFGS, 16384+4096 pts) for P2 Heston or L0=1 SLV."""
    job_key = job["job_key"]
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    jcache = JOB_DIR / f"{job_key}.pkl"
    if jcache.exists() and not job.get("force", False):
        with open(jcache, "rb") as f:
            return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(job.get("threads", 2)))

    arm = job["arm"]
    variant = job["variant"]  # "base" or "share"
    operator_kind = job.get("operator", "heston")  # "heston" or "slv"
    seed = int(job["seed"])
    is_slv = (operator_kind == "slv")
    slv_obj = slvmod.HestonSLV() if is_slv else None
    p = slv_obj.to_heston() if is_slv else P2
    dom = cvpinn.Domain(v_max=0.5)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    n_in = 7 if variant != "base" else 6
    net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
    u = _make_u_variant(net, variant, p, dom, sech_alpha=0.35)
    price_fn = cvpinn.make_price(u, p, "expected")

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000, eta_min=1e-4)
    t0 = time.perf_counter()

    for _ in range(4000):
        x, v, tau = t2.sample_stratified_z(2048, 128, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        xe, ve, te = cvpinn.sample_edges(256, dom, gen)
        if is_slv:
            r = slvmod.operator_slv(u, x, v, tau, slv_obj) - slvmod.source_slv(x, v, tau, slv_obj)
        else:
            r = cvpinn.operator(u, x, v, tau, p) - cvpinn.source(x, v, tau, p, "expected")
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    adam_sec = time.perf_counter() - t0

    total_evals = 0
    last_loss = float("nan")
    for rd in range(1, 4):
        lx, lv, lt = t2.sample_stratified_z(16384, 1024, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            xp, vp, tp = t2.sample_stratified_z(49152, 3072, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            scs = []
            for i0 in range(0, len(xp), 8192):
                sli = slice(i0, i0 + 8192)
                if is_slv:
                    rc = slvmod.operator_slv(u, xp[sli], vp[sli], tp[sli], slv_obj) - slvmod.source_slv(xp[sli], vp[sli], tp[sli], slv_obj)
                else:
                    rc = cvpinn.operator(u, xp[sli], vp[sli], tp[sli], p) - cvpinn.source(xp[sli], vp[sli], tp[sli], p, "expected")
                with torch.no_grad():
                    scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=4096).indices
            lx = torch.cat([lx, xp[top_i].detach()])
            lv = torch.cat([lv, vp[top_i].detach()])
            lt = torch.cat([lt, tp[top_i].detach()])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        src_c = (slvmod.source_slv(lx, lv, lt, slv_obj) if is_slv else cvpinn.source(lx, lv, lt, p, "expected")).detach()
        lw_raw = 1.0 / torch.sqrt(lv + 0.02)
        lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()

        def lloss_full():
            rl = (slvmod.operator_slv(u, lx, lv, lt, slv_obj) if is_slv else cvpinn.operator(u, lx, lv, lt, p)) - src_c
            return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        linfo = rpe._run_lbfgs_counted(net, lloss_full, 1200, history_size=100)
        total_evals += linfo["n_evals"]
        last_loss = linfo["best_loss"]

    train_sec = time.perf_counter() - t0
    if job.get("save_ckpt", True):
        torch.save(
            {"arm": arm, "variant": variant, "operator": operator_kind, "seed": seed, "state_dict": net.state_dict()},
            CKPT_DIR / f"{job_key}.pt",
        )

    if is_slv:
        d_s = np.load(ROOT / "runs/ref_grids/SLV_ADI.npz")
        xg = d_s["x_grid"]
        ref = {k: d_s[k] for k in GKEYS}
        pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
        bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)
        ext_val = rpe.extended_val_scores(pred, ref)
        out_rec = {
            "job_key": job_key,
            "arm": arm,
            "variant": variant,
            "operator": operator_kind,
            "seed": seed,
            "threads": int(job.get("threads", 2)),
            "n_params": m3.count_parameters(net),
            "adam_sec": round(adam_sec, 2),
            "train_sec": round(train_sec, 2),
            "lbfgs_evals": int(total_evals),
            "lbfgs_best_loss": float(last_loss),
            "buckets": bks,
            "extended_val": ext_val,
            "arb": arb,
            "dist": dist,
        }
    else:
        xg, ref = _load_or_build_heston_ref("P2")
        pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
        bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)
        ext_val = rpe.extended_val_scores(pred, ref)
        with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
            suites = pickle.load(f)
        fresh = rpe.score_fresh_extended(price_fn, suites)
        out_rec = {
            "job_key": job_key,
            "arm": arm,
            "variant": variant,
            "operator": operator_kind,
            "seed": seed,
            "threads": int(job.get("threads", 2)),
            "n_params": m3.count_parameters(net),
            "adam_sec": round(adam_sec, 2),
            "train_sec": round(train_sec, 2),
            "lbfgs_evals": int(total_evals),
            "lbfgs_best_loss": float(last_loss),
            "buckets": bks,
            "extended_val": ext_val,
            "arb": arb,
            "dist": dist,
            "fresh_suites": fresh,
        }

    _save_pickle_atomic(jcache, out_rec)
    return out_rec


def _dispatch(job: dict) -> dict:
    if job["worker"] == "matched":
        return run_matched_worker(job)
    return run_full_budget_worker(job)


def _fmt_done(prefix: str, idx: int, total: int, r: dict) -> str:
    g = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
    cvv = r["buckets"]["overall"]["cvv"]["rel_rmse"] * 100.0
    cg = r["fresh_suites"]["corner"]["gam"] * 100.0 if r.get("fresh_suites") else float("nan")
    cg_s = f"{cg:6.2f}%" if np.isfinite(cg) else "   n/a "
    return (
        f"  [{prefix} {idx:2d}/{total}] {r['job_key']:<26s} | "
        f"Gam={g:5.2f}% Volga={cvv:5.2f}% Cor={cg_s} evals={r['lbfgs_evals']:4d} ({r['train_sec']:.1f}s)"
    )


def run_queue(jobs: list[dict], max_workers: int, label: str) -> list[dict]:
    print(f"\n=== [{label}] {len(jobs)} jobs (max_workers={max_workers}) ===", flush=True)
    # Pre-warm reference grids in parent process so parallel workers never race on .npz creation
    for reg in sorted({j["regime"] for j in jobs if "regime" in j}):
        _load_or_build_heston_ref(reg)

    results = []
    if max_workers <= 1:
        for j in jobs:
            jcache = JOB_DIR / f"{j['job_key']}.pkl"
            cached = jcache.exists() and not j.get("force", False)
            if not cached:
                env = os.environ.copy()
                nt = str(int(j.get("threads", 6)))
                for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[v] = nt
                proc = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--single-job-json", json.dumps(j)],
                    env=env,
                    check=True,
                )
            with open(jcache, "rb") as f:
                r = pickle.load(f)
            results.append(r)
            print(_fmt_done("CACHE" if cached else "DONE ", len(results), len(jobs), r), flush=True)
        return results

    pending = list(jobs)
    active: list[tuple[dict, subprocess.Popen]] = []
    script_path = str(Path(__file__).resolve())
    done_cnt = 0

    while pending or active:
        while pending and len(active) < max_workers:
            j = pending.pop(0)
            jcache = JOB_DIR / f"{j['job_key']}.pkl"
            if jcache.exists() and not j.get("force", False):
                with open(jcache, "rb") as f:
                    r = pickle.load(f)
                results.append(r)
                done_cnt += 1
                print(_fmt_done("CACHE", done_cnt, len(jobs), r), flush=True)
                continue
            env = os.environ.copy()
            nt = str(int(j.get("threads", 2)))
            for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[v] = nt
            proc = subprocess.Popen(
                [sys.executable, script_path, "--single-job-json", json.dumps(j)],
                env=env,
            )
            active.append((j, proc))

        still_active = []
        for j, proc in active:
            ret = proc.poll()
            if ret is None:
                still_active.append((j, proc))
            else:
                if ret != 0:
                    raise RuntimeError(f"Worker subprocess failed (exit {ret}) for {j['job_key']}")
                with open(JOB_DIR / f"{j['job_key']}.pkl", "rb") as f:
                    r = pickle.load(f)
                results.append(r)
                done_cnt += 1
                print(_fmt_done("DONE ", done_cnt, len(jobs), r), flush=True)
        active = still_active
        if active:
            time.sleep(0.5)
    return results


def build_wave1_jobs() -> list[dict]:
    jobs = []
    # 1. Exact 2-thread Seed 0 parity check against g3_share_s0
    jobs.append({
        "worker": "matched", "arm": "M3_share_m", "variant": "share", "regime": "P2",
        "seed": 0, "job_key": "r3_share_s0_2t_parity", "save_ckpt": False, "threads": 2,
    })
    # 2. CV+Share outside P2: P1, Feller F=1.00, Feller F=1.50 (seeds 0-2, 9 jobs)
    for reg in ("P1", "F100", "F150"):
        for s in (0, 1, 2):
            jobs.append({
                "worker": "matched", "arm": f"M3_share_{reg}", "variant": "share", "regime": reg,
                "seed": s, "job_key": f"r3_share_{reg.lower()}_s{s}", "save_ckpt": (s == 0), "threads": 2,
            })
    # 3. Three corner-mechanism controls on P2 (seeds 0-4, 15 jobs)
    for arm, variant, tag in (
        ("M3_corner_cent", "corner_cent", "cor_cent"),
        ("M3_share_smalltau", "share_smalltau", "share_stau"),
        ("M3_share_uncent", "share_uncent", "share_uncent"),
    ):
        for s in range(5):
            jobs.append({
                "worker": "matched", "arm": arm, "variant": variant, "regime": "P2",
                "seed": s, "job_key": f"r3_{tag}_s{s}", "save_ckpt": (s == 0), "threads": 2,
            })
    return jobs


def build_wave2_batches() -> list[tuple[str, int, list[dict]]]:
    # 2A: SOLO isolated 6-thread CV-Full+Share Seed 5 (uncontended timing + hard seed 5)
    b2a = [{
        "worker": "full", "arm": "CV_Full_Share", "variant": "share", "operator": "heston",
        "seed": 5, "job_key": "r3_full_share_s5_iso6", "save_ckpt": True, "threads": 6,
    }]
    # 2B..2E: 8 remaining full-budget jobs in optimal 2-worker x 2-thread pairs (peak M5 AMX throughput)
    b2b = [
        {"worker": "full", "arm": "CV_Full", "variant": "base", "operator": "heston",
         "seed": s, "job_key": f"r3_full_base_s{s}", "save_ckpt": True, "threads": 2}
        for s in (5, 6, 7)
    ] + [
        {"worker": "full", "arm": "CV_Full_Share", "variant": "share", "operator": "heston",
         "seed": s, "job_key": f"r3_full_share_s{s}", "save_ckpt": True, "threads": 2}
        for s in (6, 7)
    ] + [
        {"worker": "full", "arm": "CV_SLV_Share", "variant": "share", "operator": "slv",
         "seed": s, "job_key": f"r3_slv_share_s{s}", "save_ckpt": True, "threads": 2}
        for s in (0, 1, 2)
    ]
    return [
        ("Wave 2A: Isolated 6-thread CV-Full+Share Seed 5", 1, b2a),
        ("Wave 2B: Full-Budget P2 (s5-7) & SLV+Share (s0-2) (2x2t)", 2, b2b),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=("1", "2", "all"), default="all")
    ap.add_argument("--single-job-json", type=str, default=None)
    args = ap.parse_args()

    if args.single_job_json is not None:
        _dispatch(json.loads(args.single_job_json))
        return

    t_all = time.perf_counter()
    if args.wave in ("1", "all"):
        run_queue(build_wave1_jobs(), max_workers=2, label="Wave 1: Matched P1/Feller + 3 Mechanism Controls")
    if args.wave in ("2", "all"):
        for lbl, mw, batch in build_wave2_batches():
            run_queue(batch, max_workers=mw, label=lbl)
    print(f"\n[ALL DONE] Round-3 wave={args.wave} finished in {(time.perf_counter() - t_all)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
