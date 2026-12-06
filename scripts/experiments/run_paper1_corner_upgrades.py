"""Paper 1 (JCP) High-Impact Upgrades:
1. Full-Budget CV-Full+Corner (`M3_corner_full_80`, 4k Adam + 3x1.2k RAR-L-BFGS, 3 seeds 0-2)
   on Feller-violating P2 — directly paired against `CV-Full` (`M3_sech_80`, 1.66% Gamma) across
   the 875-pt validation grid, 1,000-pt off-grid, 150-pt fixed-strike, 600-pt zeta-binned corner
   suite, extreme corner (v=0, tau=0.005), and full no-arbitrage / calendar-monotonicity audits.
2. Non-Affine 2D Heston-SLV `CV-SLV+Corner` (`M3_slv_corner`, 4k Adam + 3x1.2k RAR-L-BFGS,
   3 seeds 0-2) — directly paired against `M3_slv` (2.01% Gamma) vs. the 800x400 2D ADI oracle,
   testing whether the dimensionless corner coordinate eta transfers beyond affine Heston.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies"))

import cvpinn
import cvpinn_m3 as m3
import cvpinn_slv as slvmod
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import heston_ref as hr
import paper1_jcp_pde_study as p1s
import cs54539_revisions as rev

OUT_DIR = ROOT / "runs" / "paper1_corner_upgrades"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_JSON = ROOT / "runs" / "paper1_corner_upgrades_report.json"


def _make_corner_u(net, p: cvpinn.Heston, dom: cvpinn.Domain, sech_alpha: float = 0.35):
    def u_fn(x, v, tau):
        feats = t2.smooth_features(
            x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False
        )
        feats.append(torch.tanh(v / (p.kappa * p.theta * tau + 1e-4)))
        w_raw = cvpinn.total_variance(v, tau, p, "expected")
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
        return tau * env * net(feats)

    return u_fn


def _select_rar_corner(u_fn, p, dom, gen, is_slv=False, slv_obj=None, pool_n=49152, add_n=4096):
    xp, vp, tp = t2.sample_stratified_z(
        pool_n, pool_n // 16, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2
    )
    scores = []
    for i0 in range(0, len(xp), 8192):
        sli = slice(i0, i0 + 8192)
        xs, vs, ts = xp[sli], vp[sli], tp[sli]
        if is_slv:
            rc = slvmod.operator_slv(u_fn, xs, vs, ts, slv_obj) - slvmod.source_slv(xs, vs, ts, slv_obj)
        else:
            rc = cvpinn.operator(u_fn, xs, vs, ts, p) - cvpinn.source(xs, vs, ts, p, "expected")
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(vs + 0.02)
            scores.append((rw * rc.detach()).abs())
    top_idx = torch.topk(torch.cat(scores), k=add_n).indices
    return xp[top_idx].detach(), vp[top_idx].detach(), tp[top_idx].detach()


def run_p2_full_corner_seed(seed: int, threads: int = 2, overwrite: bool = False):
    torch.set_num_threads(threads)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    jpath = OUT_DIR / f"M3_corner_full_80_P2_seed{seed}.json"
    cpath = CKPT_DIR / f"M3_corner_full_80_P2_seed{seed}.pt"
    if (not overwrite) and jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))

    p = cvpinn.Heston(*hr.P_FELLER_BAD)
    dom = cvpinn.Domain(v_max=0.5)
    d = np.load(ROOT / "runs" / "ref_grids" / "P2.npz")
    x_grid = d["x_grid"]
    ref = {k: d[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
    u = _make_corner_u(net, p, dom, sech_alpha=0.35)
    price_fn = cvpinn.make_price(u, p, "expected")

    t0 = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000, eta_min=1e-4)
    for step in range(1, 4001):
        x, v, tau = t2.sample_stratified_z(2048, 128, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        xe, ve, te = cvpinn.sample_edges(256, dom, gen)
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
    print(f"[CV-Full+Corner s={seed}] Adam done in {adam_sec:.1f}s (loss={loss.item():.3e})", flush=True)

    rounds = []
    rar_pts = None
    for rd in range(1, 4):
        lx, lv, lt = t2.sample_stratified_z(16384, 1024, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            rar_pts = _select_rar_corner(u, p, dom, gen, is_slv=False)
        if rar_pts is not None:
            lx = torch.cat([lx, rar_pts[0]])
            lv = torch.cat([lv, rar_pts[1]])
            lt = torch.cat([lt, rar_pts[2]])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
        lw_raw = 1.0 / torch.sqrt(lv + 0.02)
        lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()

        def lloss():
            rl = cvpinn.operator(u, lx, lv, lt, p) - src_c
            return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        rinfo = m3._run_lbfgs_logged(net, lloss, 1200, history_size=100, log_every=400)
        rinfo["round"] = rd
        rounds.append(rinfo)
        print(
            f"[CV-Full+Corner s={seed}] L-BFGS rd{rd} done in {rinfo['lbfgs_sec']:.1f}s "
            f"(loss={rinfo['lbfgs_post_loss']:.3e})",
            flush=True,
        )

    train_sec = time.perf_counter() - t0

    # Full 875-pt + calendar audit + fresh off-grid / fixed-strike / 600-pt corner / extreme (v=0, tau=0.005)
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, x_grid)
    metrics, arb, dist = p1s.audit_full_arbitrage(pred, ref, x_grid)
    suites = rev.build_test_suites_p2()
    fresh = rev.score_on_fresh_suites(price_fn, suites)

    # Extreme corner (v=0.0, tau=0.005)
    cs = suites["corner"]
    ext_mask = (cs["v"] == 0.0) & np.isclose(cs["tau"], 0.005)
    pred_c = rev.eval_price_fn_points(price_fn, cs["x"][ext_mask], cs["v"][ext_mask], cs["tau"][ext_mask])
    ext_gam = rev.rel_rmse(pred_c["gam"], cs["ref"]["gam"][ext_mask])
    ext_cxv = rev.rel_rmse(pred_c["cxv"], cs["ref"]["cxv"][ext_mask])

    torch.save({"state_dict": net.state_dict(), "arm": "M3_corner_full_80", "seed": seed, "use_corner": True}, cpath)
    rec = {
        "arm": "M3_corner_full_80",
        "seed": seed,
        "n_params": m3.count_parameters(net),
        "train_sec": round(train_sec, 2),
        "adam_sec": round(adam_sec, 2),
        "lbfgs_post_loss": rounds[-1]["lbfgs_post_loss"],
        "metrics": metrics,
        "arbitrage": arb,
        "dist": dist,
        "fresh": fresh,
        "extreme_v0_tau005": {"gam": ext_gam, "cxv": ext_cxv},
    }
    jpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[DONE CV-Full+Corner s={seed}] {train_sec:.1f}s | Gam={metrics['overall']['gam']['rel_rmse']*100:.2f}% | "
        f"Vanna={metrics['overall']['cxv']['rel_rmse']*100:.2f}% | Vega={metrics['overall']['cv']['rel_rmse']*100:.2f}% | "
        f"Volga={metrics['overall']['cvv']['rel_rmse']*100:.2f}% | OffG={fresh['offgrid']['gam']*100:.2f}% | "
        f"Corner={fresh['corner']['gam']*100:.2f}% | Ext005={ext_gam*100:.2f}%",
        flush=True,
    )
    return rec


def run_slv_corner_seed(seed: int, threads: int = 2, overwrite: bool = False):
    torch.set_num_threads(threads)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    jpath = OUT_DIR / f"M3_slv_corner_SLV_seed{seed}.json"
    cpath = CKPT_DIR / f"M3_slv_corner_SLV_seed{seed}.pt"
    if (not overwrite) and jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))

    slv = slvmod.HestonSLV()
    p = slv.to_heston()
    dom = cvpinn.Domain(v_max=0.5)
    d = np.load(ROOT / "runs" / "ref_grids" / "SLV_ADI.npz")
    x_grid = d["x_grid"]
    ref = {k: d[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
    u = _make_corner_u(net, p, dom, sech_alpha=0.35)
    price_fn = cvpinn.make_price(u, p, "expected")

    t0 = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4000, eta_min=1e-4)
    for _ in range(4000):
        x, v, tau = t2.sample_stratified_z(2048, 128, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        xe, ve, te = cvpinn.sample_edges(256, dom, gen)
        r = slvmod.operator_slv(u, x, v, tau, slv) - slvmod.source_slv(x, v, tau, slv)
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    adam_sec = time.perf_counter() - t0
    print(f"[CV-SLV+Corner s={seed}] Adam done in {adam_sec:.1f}s (loss={loss.item():.3e})", flush=True)

    rounds = []
    for rd in range(1, 4):
        lx, lv, lt = t2.sample_stratified_z(16384, 1024, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            rx, rv, rt = _select_rar_corner(u, p, dom, gen, is_slv=True, slv_obj=slv)
            lx = torch.cat([lx, rx])
            lv = torch.cat([lv, rv])
            lt = torch.cat([lt, rt])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
        src_c = slvmod.source_slv(lx, lv, lt, slv).detach()
        lw_raw = 1.0 / torch.sqrt(lv + 0.02)
        lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()

        def lloss_slv():
            rl = slvmod.operator_slv(u, lx, lv, lt, slv) - src_c
            return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        rinfo = m3._run_lbfgs_logged(net, lloss_slv, 1200, history_size=100, log_every=400)
        rinfo["round"] = rd
        rounds.append(rinfo)
        print(
            f"[CV-SLV+Corner s={seed}] L-BFGS rd{rd} done in {rinfo['lbfgs_sec']:.1f}s "
            f"(loss={rinfo['lbfgs_post_loss']:.3e})",
            flush=True,
        )

    train_sec = time.perf_counter() - t0
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, x_grid)
    metrics, arb, dist = p1s.audit_full_arbitrage(pred, ref, x_grid)
    torch.save({"state_dict": net.state_dict(), "arm": "M3_slv_corner", "seed": seed, "use_corner": True}, cpath)

    rec = {
        "arm": "M3_slv_corner",
        "seed": seed,
        "n_params": m3.count_parameters(net),
        "train_sec": round(train_sec, 2),
        "adam_sec": round(adam_sec, 2),
        "lbfgs_post_loss": rounds[-1]["lbfgs_post_loss"],
        "metrics": metrics,
        "arbitrage": arb,
        "dist": dist,
    }
    jpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[DONE CV-SLV+Corner s={seed}] {train_sec:.1f}s | Price={metrics['overall']['c']['rel_rmse']*100:.3f}% | "
        f"Gam={metrics['overall']['gam']['rel_rmse']*100:.2f}% | Vanna={metrics['overall']['cxv']['rel_rmse']*100:.2f}% | "
        f"Vega={metrics['overall']['cv']['rel_rmse']*100:.2f}% | Volga={metrics['overall']['cvv']['rel_rmse']*100:.2f}%",
        flush=True,
    )
    return rec


def _summarize(recs, include_fresh=False):
    def ms(vals):
        a = np.asarray(vals, dtype=float)
        return {
            "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(x) for x in a],
        }

    out = {
        "n_seeds": len(recs),
        "n_params": recs[0]["n_params"],
        "train_sec": ms([r["train_sec"] for r in recs]),
        "overall": {k: ms([r["metrics"]["overall"][k]["rel_rmse"] for r in recs]) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")},
        "short_low_var": {k: ms([r["metrics"]["short_low_var"][k]["rel_rmse"] for r in recs]) for k in ("c", "gam", "cxv", "cvv")},
        "core_neg_gam": ms([r["arbitrage"]["neg_gam_core_count"] for r in recs]),
        "core_cal_viol": ms([r["arbitrage"]["cal_viol_core_count"] for r in recs]),
        "total_neg_gam": ms([r["arbitrage"]["neg_gam_count"] for r in recs]),
        "total_cal_viol": ms([r["arbitrage"]["cal_viol_count"] for r in recs]),
        "delta_oob": ms([r["arbitrage"]["delta_oob_count"] for r in recs]),
    }
    if include_fresh:
        out["fresh_offgrid_gam"] = ms([r["fresh"]["offgrid"]["gam"] for r in recs])
        out["fresh_fixed_strike_gam"] = ms([r["fresh"]["fixed_strike"]["gam"] for r in recs])
        out["fresh_corner_gam"] = ms([r["fresh"]["corner"]["gam"] for r in recs])
        out["fresh_corner_cxv"] = ms([r["fresh"]["corner"]["cxv"] for r in recs])
        out["extreme_v0_tau005_gam"] = ms([r["extreme_v0_tau005"]["gam"] for r in recs])
        z_keys = list(recs[0]["fresh"]["corner"]["zeta_bins"].keys())
        out["zeta_bins_gam"] = {zk: ms([r["fresh"]["corner"]["zeta_bins"][zk]["gam"] for r in recs]) for zk in z_keys}
    return out


def _dispatch(job):
    kind, seed, threads, overwrite = job
    if kind == "p2_full":
        return kind, seed, run_p2_full_corner_seed(seed, threads=threads, overwrite=overwrite)
    return kind, seed, run_slv_corner_seed(seed, threads=threads, overwrite=overwrite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="p2_full,slv_corner")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    # Pre-warm cached fresh suites once before forking workers
    rev.build_test_suites_p2()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.perf_counter()

    results = {t: [] for t in tasks}
    for task in tasks:
        print(f"\n=== Launching {task} (seeds={seeds}, workers={args.workers}, threads={args.threads}) ===", flush=True)
        jobs = [(task, s, args.threads, args.overwrite) for s in seeds]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_dispatch, j) for j in jobs]
            for fut in as_completed(futs):
                _, _, rec = fut.result()
                results[task].append(rec)
        results[task].sort(key=lambda r: r["seed"])

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    if "p2_full" in results and results["p2_full"]:
        report["cv_full_corner_p2"] = {
            "summary": _summarize(results["p2_full"], include_fresh=True),
            "seeds": results["p2_full"],
        }
    if "slv_corner" in results and results["slv_corner"]:
        report["cv_slv_corner"] = {
            "summary": _summarize(results["slv_corner"], include_fresh=False),
            "seeds": results["slv_corner"],
        }

    # Merge with existing report if running tasks separately
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        prev.update(report)
        report = prev
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (elapsed {report['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
