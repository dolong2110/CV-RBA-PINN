"""run_paper1_round2_training.py — Targeted Round-2 CPU experiments closing Paper 1 Blockers B1, B2, and B3:
  --block share_n10:        CV+Share seeds 5-9 (matched 4x80, completing full n=10 paired with CV-Base & CV+Corner)
  --block eta_controls:     Mechanism controls on seeds 0-4 (n=5 each):
                              * M3_corner_noeps_m:     tanh(v / (kappa*theta*tau))       [isolates +1e-4 offset]
                              * M3_corner_halfdenom_m: tanh(2*v / (kappa*theta*tau))     [matches s's v=0 slope 2/(kt*tau)]
  --block full_share:       Full-budget CV-Full+Share (4k Adam + 3x1.2k RAR-L-BFGS, n=3 seeds 0-2)
  --block isolated_timings: Isolated 6-thread single-run timings (zero worker contention) recording wall-clock sec & L-BFGS evals.

Each job caches independently under runs/paper1_round2_experiments/jobs/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_slv as slvmod
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s
import run_paper1_review_experiments as rpe

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
OUT_DIR = ROOT / "runs/paper1_round2_experiments"
JOB_DIR = OUT_DIR / "jobs"
CKPT_DIR = OUT_DIR / "checkpoints"


def _make_u_variant(net, variant: str, p: cvpinn.Heston, dom: cvpinn.Domain, sech_alpha: float = 0.35):
    def u(x, v, tau):
        feats = t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
        w_raw = cvpinn.total_variance(v, tau, p, "expected")
        if variant == "share":
            be = cvpinn.beta(tau, p)
            s_feat = (v * be) / torch.clamp(w_raw, min=1e-30)
            feats.append(2.0 * s_feat - 1.0)
        elif variant == "corner_noeps":
            feats.append(torch.tanh(v / torch.clamp(p.kappa * p.theta * tau, min=1e-30)))
        elif variant == "corner_halfdenom":
            feats.append(torch.tanh(2.0 * v / torch.clamp(p.kappa * p.theta * tau, min=1e-30)))
        elif variant == "corner":
            feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
        return tau * env * net(feats)
    return u


def run_matched_variant_worker(job: dict) -> dict:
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
    variant = job["variant"]
    seed = int(job["seed"])
    p = P2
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
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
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
        torch.save({"arm": arm, "variant": variant, "seed": seed, "state_dict": net.state_dict()}, CKPT_DIR / f"{job_key}.pt")

    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    ref = {k: d_p2[k] for k in GKEYS}
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, _ = p1s.audit_full_arbitrage(pred, ref, xg)
    ext_val = rpe.extended_val_scores(pred, ref)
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
        "fresh_suites": fresh,
    }
    with open(str(jcache) + ".tmp", "wb") as f:
        pickle.dump(out_rec, f)
    os.replace(str(jcache) + ".tmp", jcache)
    return out_rec


def run_full_budget_worker(job: dict) -> dict:
    """Full-budget 4x80 schedule (4k Adam + 3x1.2k RAR-L-BFGS, N_base=16384, N_rar=4096) for CV-Full+Share or isolated timing."""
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
    variant = job["variant"]  # "share", "base", "slv", "bates"
    seed = int(job["seed"])
    p = P2
    dom = cvpinn.Domain(v_max=0.5)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    is_slv = (variant == "slv")
    is_bates = (variant == "bates")
    slv_obj = slvmod.HestonSLV() if is_slv else None
    bates_obj = bmod.BatesSVJ() if is_bates else None

    t0 = time.perf_counter()
    if is_bates:
        # Match CV-Bates exact schedule: 3k Adam + 2x750 RAR-L-BFGS, 10240 base + 2560 RAR
        p_h = bates_obj.to_heston()
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        u = m3._make_m3_u(net, p_h, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35}, is_td=False)
        price_fn = lambda x, v, tau: bmod.merton_carrier_expected(x, v, tau, bates_obj) + u(x, v, tau)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=1e-4)
        for _ in range(3000):
            x, v, tau = t2.sample_stratified_z(1536, 96, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(256, dom, gen)
            r = bmod.operator_bates(u, x, v, tau, bates_obj, clamp_jump_domain=True, x_max=dom.x_max) - bmod.source_bates(x, v, tau, bates_obj)
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        adam_sec = time.perf_counter() - t0
        total_evals = 0
        for rd in range(1, 3):
            lx, lv, lt = t2.sample_stratified_z(10240, 640, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            if rd >= 2:
                xp, vp, tp = t2.sample_stratified_z(24576, 1536, p_h, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
                scs = []
                for i0 in range(0, len(xp), 4096):
                    sli = slice(i0, i0 + 4096)
                    rc = bmod.operator_bates(u, xp[sli], vp[sli], tp[sli], bates_obj, clamp_jump_domain=True, x_max=dom.x_max) - bmod.source_bates(xp[sli], vp[sli], tp[sli], bates_obj)
                    with torch.no_grad():
                        scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
                top_i = torch.topk(torch.cat(scs), k=2560).indices
                lx = torch.cat([lx, xp[top_i].detach()]); lv = torch.cat([lv, vp[top_i].detach()]); lt = torch.cat([lt, tp[top_i].detach()])
            lxe, lve, lte = cvpinn.sample_edges(768, dom, gen)
            src_c = bmod.source_bates(lx, lv, lt, bates_obj).detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss_b():
                rl = bmod.operator_bates(u, lx, lv, lt, bates_obj, clamp_jump_domain=True, x_max=dom.x_max) - src_c
                return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()
            linfo = rpe._run_lbfgs_counted(net, lloss_b, 750, history_size=80)
            total_evals += linfo["n_evals"]
        train_sec = time.perf_counter() - t0
        xg_b, ref_b = bmod.bates_eval_grid(bates_obj)
        pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg_b)
        bks, arb, _ = p1s.audit_full_arbitrage(pred, ref_b, xg_b)
        out_rec = {
            "job_key": job_key, "arm": arm, "variant": variant, "seed": seed,
            "threads": int(job.get("threads", 2)), "n_params": m3.count_parameters(net),
            "adam_sec": round(adam_sec, 2), "train_sec": round(train_sec, 2),
            "lbfgs_evals": int(total_evals), "buckets": bks, "arb": arb,
        }
    else:
        n_in = 7 if variant in ("share", "corner") else 6
        net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
        u = _make_u_variant(net, "base" if is_slv else variant, p, dom, sech_alpha=0.35)
        price_fn = cvpinn.make_price(u, p, "expected")
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000, eta_min=1e-4)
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
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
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
                lx = torch.cat([lx, xp[top_i].detach()]); lv = torch.cat([lv, vp[top_i].detach()]); lt = torch.cat([lt, tp[top_i].detach()])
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
        if job.get("save_ckpt", False):
            torch.save({"arm": arm, "variant": variant, "seed": seed, "state_dict": net.state_dict()}, CKPT_DIR / f"{job_key}.pt")

        if is_slv:
            d_s = np.load(ROOT / "runs/ref_grids/SLV_ADI.npz")
            xg = d_s["x_grid"]
            ref = {k: d_s[k] for k in GKEYS}
            pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
            bks, arb, _ = p1s.audit_full_arbitrage(pred, ref, xg)
            out_rec = {
                "job_key": job_key, "arm": arm, "variant": variant, "seed": seed,
                "threads": int(job.get("threads", 2)), "n_params": m3.count_parameters(net),
                "adam_sec": round(adam_sec, 2), "train_sec": round(train_sec, 2),
                "lbfgs_evals": int(total_evals), "lbfgs_best_loss": float(last_loss),
                "buckets": bks, "arb": arb,
            }
        else:
            d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
            xg = d_p2["x_grid"]
            ref = {k: d_p2[k] for k in GKEYS}
            pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
            bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)
            ext_val = rpe.extended_val_scores(pred, ref)
            with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
                suites = pickle.load(f)
            fresh = rpe.score_fresh_extended(price_fn, suites)
            out_rec = {
                "job_key": job_key, "arm": arm, "variant": variant, "seed": seed,
                "threads": int(job.get("threads", 2)), "n_params": m3.count_parameters(net),
                "adam_sec": round(adam_sec, 2), "train_sec": round(train_sec, 2),
                "lbfgs_evals": int(total_evals), "lbfgs_best_loss": float(last_loss),
                "buckets": bks, "extended_val": ext_val, "arb": arb, "dist": dist, "fresh_suites": fresh,
            }

    with open(str(jcache) + ".tmp", "wb") as f:
        pickle.dump(out_rec, f)
    os.replace(str(jcache) + ".tmp", jcache)
    return out_rec


def _dispatch(job: dict) -> dict:
    if job["worker"] == "matched":
        return run_matched_variant_worker(job)
    return run_full_budget_worker(job)


def run_queue(jobs: list[dict], max_workers: int):
    results = []
    if max_workers <= 1:
        for j in jobs:
            r = _dispatch(j)
            results.append(r)
            g = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
            cg = r["fresh_suites"]["corner"]["gam"] * 100.0 if "fresh_suites" in r else float("nan")
            print(f"  [DONE {len(results):2d}/{len(jobs)}] {r['job_key']:<28s} | Gam={g:6.2f}% Corner={cg:6.2f}% evals={r['lbfgs_evals']} ({r['train_sec']:.1f}s)", flush=True)
        return results

    # Use isolated OS subprocesses (true multi-core execution + isolated torch.manual_seed per worker)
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
                g = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                cg = r["fresh_suites"]["corner"]["gam"] * 100.0 if "fresh_suites" in r else float("nan")
                print(f"  [CACHE {done_cnt:2d}/{len(jobs)}] {r['job_key']:<28s} | Gam={g:6.2f}% Corner={cg:6.2f}% evals={r['lbfgs_evals']} ({r['train_sec']:.1f}s)", flush=True)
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
                g = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                cg = r["fresh_suites"]["corner"]["gam"] * 100.0 if "fresh_suites" in r else float("nan")
                print(f"  [DONE {done_cnt:2d}/{len(jobs)}] {r['job_key']:<28s} | Gam={g:6.2f}% Corner={cg:6.2f}% evals={r['lbfgs_evals']} ({r['train_sec']:.1f}s)", flush=True)
        active = still_active
        if active:
            time.sleep(0.5)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("share_n10", "eta_controls", "full_share", "isolated_timings", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--single-job-json", type=str, default=None)
    args = parser.parse_args()

    if args.single_job_json:
        job = json.loads(args.single_job_json)
        _dispatch(job)
        return

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.block in ("share_n10", "all"):
        print("\n=== Block 1: CV+Share seeds 5-9 (matched 4x80, completing n=10) ===", flush=True)
        jobs = [
            {"worker": "matched", "arm": "M3_share_m", "variant": "share", "seed": s, "job_key": f"r2_share_s{s}", "save_ckpt": True, "threads": 2}
            for s in range(5, 10)
        ]
        run_queue(jobs, max_workers=args.workers)

    if args.block in ("eta_controls", "all"):
        print("\n=== Block 2: eta mechanism controls (NoEps & HalfDenom, seeds 0-4) ===", flush=True)
        jobs = []
        for s in range(5):
            jobs.append({"worker": "matched", "arm": "M3_corner_noeps_m", "variant": "corner_noeps", "seed": s, "job_key": f"r2_noeps_s{s}", "threads": 2})
            jobs.append({"worker": "matched", "arm": "M3_corner_halfdenom_m", "variant": "corner_halfdenom", "seed": s, "job_key": f"r2_halfdenom_s{s}", "threads": 2})
        run_queue(jobs, max_workers=args.workers)

    if args.block in ("full_share", "all"):
        print("\n=== Block 3: Full-budget CV-Full+Share (seeds 0-2, parallel 2-thread workers) ===", flush=True)
        jobs = [
            {"worker": "full", "arm": "CV_Full_Share", "variant": "share", "seed": s, "job_key": f"r2_full_share_s{s}", "save_ckpt": True, "threads": 2}
            for s in range(3)
        ]
        run_queue(jobs, max_workers=args.workers)

    if args.block in ("isolated_timings", "all"):
        print("\n=== Block 4: Isolated 6-thread single-seed timings (zero contention) ===", flush=True)
        jobs = [
            {"worker": "matched", "arm": "ISO6_CV_Base", "variant": "base", "seed": 0, "job_key": "r2_iso6_cv_base_s0", "threads": 6},
            {"worker": "matched", "arm": "ISO6_CV_Share", "variant": "share", "seed": 0, "job_key": "r2_iso6_cv_share_s0", "threads": 6},
            {"worker": "full", "arm": "ISO6_CV_Full", "variant": "base", "seed": 0, "job_key": "r2_iso6_cv_full_s0", "threads": 6},
            {"worker": "full", "arm": "ISO6_CV_SLV", "variant": "slv", "seed": 0, "job_key": "r2_iso6_cv_slv_s0", "threads": 6},
            {"worker": "full", "arm": "ISO6_CV_Bates", "variant": "bates", "seed": 0, "job_key": "r2_iso6_cv_bates_s0", "threads": 6},
        ]
        run_queue(jobs, max_workers=1)

    print(f"\n[BLOCK {args.block} COMPLETE in {time.perf_counter() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
