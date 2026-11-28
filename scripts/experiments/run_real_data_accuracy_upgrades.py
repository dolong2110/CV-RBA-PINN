"""run_real_data_accuracy_upgrades.py - Master Pipeline for Real-Market SPX Accuracy Upgrades.

Implements and logs all three empirical-data-driven accuracy upgrades (strictly without data leakage):
  1. Lever 1 (Empirical SPX Manifold Collocation + 3x Wider 5x192 Surrogates):
       - `M3_param_wide_m192` (5x192, 151,105 params, v in [0, 0.36], kappa in [0.25, 10.5], xi in [0.08, 2.15])
       - `M3_param_crisis_m192` (5x192, 151,105 params, v in [0, 1.00], kappa in [0.25, 10.5], xi in [0.15, 3.00])
       Samples 65% of PDE collocation points directly along the empirical SPX equity-index Feller-violating
       ridge (2*kappa*theta < xi^2, negative correlation rho in [-0.98, -0.55]) + 35% global hypercube.
  2. Lever 2 (Tempered Liquidity-Balanced Weights & bps^2-Scaled 1D L-BFGS in `diff_calibrate.py`):
       - Eliminates penny-wing spread distortion and 1D L-BFGS coarse-grid early stopping.
  3. Lever 3 (Amortized 13D Parametric Bates SVJ PIDE Surrogate `M3_param_bates_13d` in `cvpinn_param_bates.py`):
       - Calibrates all 8 Bates SVJ parameters on Day 1 via PyTorch autograd and evaluates held-out OOS
         Days 2..5 with only scalar v0(t) recalibration (exact same 1-parameter OOS protocol as Heston).
  4. Lever 4 (Smile-Anchored `CV-RBA` Dynamic Hedging in `empirical_spx_hedging.py`):
       - Re-evaluates all 1,200 traded WRDS SPX contract-days across August 2025 & March 2020 COVID-19.
"""

import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from collections import defaultdict
import dataclasses
import json
import math
import os
import time

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(6)

import cvpinn
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_param_bates as cpb
import cvpinn_tier2 as t2
import diff_calibrate as dc
import empirical_spx_hedging as emp_hedge
import heston_grid_vec as hgv
import heston_ref as hr
import run_wrds_option2_training as opt2
import spx_w8
import training_logger as tlog
import wrds_optionmetrics_study as wbase

WIDE_M192_CKPT = os.path.join("runs", "param", "checkpoints", "M3_param_wide_m192_seed0.pt")
WIDE_M192_JSON = os.path.join("runs", "param", "M3_param_wide_m192_seed0.json")
CRISIS_M192_CKPT = os.path.join("runs", "param", "checkpoints", "M3_param_crisis_m192_seed0.pt")
CRISIS_M192_JSON = os.path.join("runs", "param", "M3_param_crisis_m192_seed0.json")
SUMMARY_OUT = os.path.join("runs", "real_data_accuracy_upgrade_summary.json")


def make_wide_m192_box():
    return cp8.ParamBox(
        kappa_min=0.25, kappa_max=10.50,
        theta_min=0.008, theta_max=0.220,
        xi_min=0.08, xi_max=2.15,
        rho_min=-0.980, rho_max=-0.10,
    )


def make_crisis_m192_box():
    return cp8.ParamBox(
        kappa_min=0.25, kappa_max=10.50,
        theta_min=0.015, theta_max=0.450,
        xi_min=0.15, xi_max=3.00,
        rho_min=-0.985, rho_max=-0.15,
    )


def sample_heston_spx_manifold(n_int, n_strip, dom: cvpinn.Domain, box: cp8.ParamBox, gen,
                               is_crisis_box=False, manifold_frac=0.65, z_frac=0.60, z_max=4.6,
                               v_power=2.2, t_power=2.0):
    """Samples 65% along the empirical SPX equity-index Feller-violating ridge and 35% uniformly."""
    n_tot = n_int + n_strip
    n_man = int(round(n_tot * manifold_frac))
    n_uni = n_tot - n_man

    # Empirical SPX ridge: strong negative correlation rho in [-0.98, -0.55] and 2*kap*tht < xi^2
    uk = torch.rand(n_man, generator=gen)
    kap_m = torch.clamp(0.7 + (box.kappa_max - 0.8) * (uk ** 1.25), box.kappa_min, box.kappa_max)
    if is_crisis_box:
        tht_m = torch.clamp(0.025 + 0.36 * (torch.rand(n_man, generator=gen) ** 1.35), box.theta_min, box.theta_max)
        feller_s = torch.sqrt(2.0 * kap_m * tht_m)
        xi_m = torch.clamp(feller_s * (1.10 + 1.55 * torch.rand(n_man, generator=gen)), box.xi_min, box.xi_max)
        rho_m = torch.clamp(-0.98 + 0.38 * (torch.rand(n_man, generator=gen) ** 1.4), box.rho_min, box.rho_max)
    else:
        tht_m = torch.clamp(0.012 + 0.14 * (torch.rand(n_man, generator=gen) ** 1.35), box.theta_min, box.theta_max)
        feller_s = torch.sqrt(2.0 * kap_m * tht_m)
        xi_m = torch.clamp(feller_s * (1.05 + 1.65 * torch.rand(n_man, generator=gen)), box.xi_min, box.xi_max)
        rho_m = torch.clamp(-0.96 + 0.42 * (torch.rand(n_man, generator=gen) ** 1.35), box.rho_min, box.rho_max)

    kp_u, th_u, xi_u, rh_u = cp8._sample_box(n_uni, box, gen)
    kap = torch.cat([kap_m, kp_u])
    tht = torch.cat([tht_m, th_u])
    xi = torch.cat([xi_m, xi_u])
    rho = torch.cat([rho_m, rh_u])
    perm = torch.randperm(n_tot, generator=gen)
    kap, tht, xi, rho = kap[perm], tht[perm], xi[perm], rho[perm]

    v_int = dom.v_min + (dom.v_max - dom.v_min) * (torch.rand(n_int, generator=gen) ** v_power)
    t_int = dom.tau_min + (dom.tau_max - dom.tau_min) * (torch.rand(n_int, generator=gen) ** t_power)

    n_z = int(round(n_int * z_frac))
    n_xu = n_int - n_z
    x_u = dom.x_max * (2.0 * torch.rand(n_xu, generator=gen) - 1.0)
    w_sub = cp8.total_variance_param(v_int[:n_z], t_int[:n_z], kap[:n_z], tht[:n_z], "expected")
    z = z_max * (2.0 * torch.rand(n_z, generator=gen) - 1.0)
    x_z = torch.clamp(z * torch.sqrt(torch.clamp(w_sub, min=1e-30)), -dom.x_max, dom.x_max)
    x_int = torch.cat([x_z, x_u])

    if n_strip > 0:
        ts = dom.tau_min + (dom.tau_max - dom.tau_min) * (torch.rand(n_strip, generator=gen) ** t_power)
        vs = torch.full((n_strip,), dom.v_min)
        n_sz = int(round(n_strip * z_frac))
        n_su = n_strip - n_sz
        xs_u = dom.x_max * (2.0 * torch.rand(n_su, generator=gen) - 1.0)
        ws_sub = cp8.total_variance_param(vs[:n_sz], ts[:n_sz], kap[n_int:n_int + n_sz], tht[n_int:n_int + n_sz], "expected")
        zs = z_max * (2.0 * torch.rand(n_sz, generator=gen) - 1.0)
        xs_z = torch.clamp(zs * torch.sqrt(torch.clamp(ws_sub, min=1e-30)), -dom.x_max, dom.x_max)
        xs = torch.cat([xs_z, xs_u])
        x_all = torch.cat([x_int, xs])
        v_all = torch.cat([v_int, vs])
        t_all = torch.cat([t_int, ts])
    else:
        x_all, v_all, t_all = x_int, v_int, t_int

    return x_all, v_all, t_all, kap, tht, xi, rho


def train_and_log_manifold_192(arm_name, ckpt_path, json_path, box, v_max, is_crisis_box,
                               test_regime_tup, vs_eval, seed=0, width=192, depth=5,
                               adam_steps=3500, rar_rounds=3, lbfgs_per_round=650, overwrite=False):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    if (not overwrite) and os.path.exists(ckpt_path) and os.path.exists(json_path):
        print(f"[{arm_name}] Reusing existing {ckpt_path}", flush=True)
        return dc.load_surrogate(ckpt_path)

    dom = cvpinn.Domain(v_max=v_max)
    g2 = cp8.gate2_param(dom, box, "expected", n=4096, seed=0)
    g3 = cp8.gate3_param(dom, box, n=4096, seed=0)
    print(f"[{arm_name}] Training {depth}x{width} Manifold Surrogate (v_max={v_max}, kap_max={box.kappa_max}, xi_max={box.xi_max}) | G2={g2:.3e}, G3={g3:.3e}", flush=True)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + (100 if is_crisis_box else 0))
    net = cvpinn.Mlp(10, width=width, depth=depth)
    u = wbase.make_crisis_u(net, dom, box, sech_alpha=0.35)

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-4)
    t0 = time.perf_counter()
    last_adam = float("nan")
    v_floor_w = 0.04 if is_crisis_box else 0.02
    vp = 1.9 if is_crisis_box else 2.4

    for step in range(1, adam_steps + 1):
        x, v, tau, kp, th, xi, rh = sample_heston_spx_manifold(
            2048, 128, dom, box, gen, is_crisis_box=is_crisis_box, v_power=vp
        )
        xe, ve, te, kpe, the, xie, rhe = cp8.sample_param_edges(256, dom, box, gen)
        res = cp8.operator_param(u, x, v, tau, kp, th, xi, rh) - cp8.source_param(x, v, tau, kp, th, xi, rh, "expected")
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + v_floor_w)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * res) ** 2).mean() + (u(xe, ve, te, kpe, the, xie, rhe) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last_adam = float(loss.detach().item())
        if step % 700 == 0:
            print(f"  [{arm_name} Adam {step}/{adam_steps}] loss={last_adam:.3e} ({time.perf_counter()-t0:.1f}s)", flush=True)
    adam_sec = time.perf_counter() - t0

    rounds_info = []
    for rd in range(1, rar_rounds + 1):
        t_r0 = time.perf_counter()
        lx, lv, lt, lkp, lth, lxi, lrh = sample_heston_spx_manifold(
            11264, 768, dom, box, gen, is_crisis_box=is_crisis_box, v_power=vp
        )
        if rd >= 2:
            px, pv, pt, pkp, pth, pxi, prh = sample_heston_spx_manifold(
                32768, 1536, dom, box, gen, is_crisis_box=is_crisis_box, v_power=vp
            )
            scs = []
            for i0 in range(0, len(px), 8192):
                sl = slice(i0, i0 + 8192)
                rc = cp8.operator_param(u, px[sl], pv[sl], pt[sl], pkp[sl], pth[sl], pxi[sl], prh[sl]) - cp8.source_param(
                    px[sl], pv[sl], pt[sl], pkp[sl], pth[sl], pxi[sl], prh[sl], "expected"
                )
                with torch.no_grad():
                    scs.append(((1.0 / torch.sqrt(pv[sl] + v_floor_w)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=3072).indices
            lx, lv, lt, lkp, lth, lxi, lrh = (
                torch.cat([base_t, pool_t[top_i].detach()])
                for base_t, pool_t in zip((lx, lv, lt, lkp, lth, lxi, lrh), (px, pv, pt, pkp, pth, pxi, prh))
            )

        lxe, lve, lte, lkpe, lthe, lxie, lrhe = cp8.sample_param_edges(1280, dom, box, gen)
        src_l = cp8.source_param(lx, lv, lt, lkp, lth, lxi, lrh, "expected").detach()
        lw_l = (1.0 / torch.sqrt(lv + v_floor_w)).detach()
        lw_l = (lw_l / torch.sqrt((lw_l ** 2).mean() + 1e-30)).detach()

        def loss_fn():
            r_l = cp8.operator_param(u, lx, lv, lt, lkp, lth, lxi, lrh) - src_l
            return ((lw_l * r_l) ** 2).mean() + (u(lxe, lve, lte, lkpe, lthe, lxie, lrhe) ** 2).mean()

        lb = m3._run_lbfgs_logged(net, loss_fn, lbfgs_per_round, history_size=100, log_every=250)
        lb["round_sec"] = round(time.perf_counter() - t_r0, 2)
        rounds_info.append(lb)
        print(f"  [{arm_name} RAR Rd {rd}/{rar_rounds}] post_loss={lb['lbfgs_post_loss']:.3e} ({lb['round_sec']}s)", flush=True)

    tot_sec = time.perf_counter() - t0
    n_p = m3.count_parameters(net)
    torch.save({
        "arm": arm_name,
        "width": width,
        "depth": depth,
        "v_max": v_max,
        "extra_scales": True,
        "sech_alpha": 0.35,
        "box_dict": dataclasses.asdict(box),
        "state_dict": net.state_dict(),
    }, ckpt_path)

    zs_eval = tuple(np.linspace(-2.4, 2.4, 25).tolist()) if is_crisis_box else hgv.EVAL_ZS
    xg_t, ref_t = hgv.heston_eval_grid(test_regime_tup, vs=vs_eval, zs=zs_eval)
    p_fn = cp8.make_price_param(u, "expected")
    pred_t = t2.evaluate_all_greeks(cp8.bind_params(p_fn, cvpinn.Heston(*test_regime_tup)), xg_t, hgv.EVAL_TAUS, vs_eval)
    sc_t = t2.score_all_six_buckets(pred_t, ref_t)["overall"]
    ov_clean = {k: round(sc_t[k]["rel_rmse"], 4) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    meta = {
        "arm": arm_name,
        "width": width,
        "depth": depth,
        "v_max": v_max,
        "n_params": n_p,
        "box": dataclasses.asdict(box),
        "gate2": g2,
        "gate3": g3,
        "adam_sec": round(adam_sec, 2),
        "total_sec": round(tot_sec, 2),
        "rounds": rounds_info,
        "zeroshot_eval_overall": ov_clean,
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    tlog.log_training_event(
        run_id=f"param/{arm_name}_seed{seed}",
        arm=arm_name,
        dataset_or_regime="10D_SPX_Manifold_Crisis" if is_crisis_box else "10D_SPX_Manifold_Wide",
        seed=seed,
        train_sec=tot_sec,
        checkpoint_path=ckpt_path,
        adam_loss=last_adam,
        lbfgs_post_loss=rounds_info[-1]["lbfgs_post_loss"],
        n_params=n_p,
        v_max=v_max,
        greeks_overall=ov_clean,
        notes=f"5x192 (151K param) empirical SPX manifold-guided 10D surrogate (kappa<=10.5, xi<={box.xi_max})",
    )
    print(f"  Logged & saved {ckpt_path} ({tot_sec:.1f}s) | zero-shot c={ov_clean['c']}, gam={ov_clean['gam']}, cv={ov_clean['cv']}", flush=True)
    return dc.load_surrogate(ckpt_path)


def calibrate_day1_multires(quotes_cal, is_crisis, wide_tight, crisis_v2, wide_m192, crisis_m192,
                            n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0):
    """Boundary-triggered multi-resolution router: uses tight-box 4x128 surrogate inside interior and promotes to 5x192 manifold surrogate when Day-1 hits box walls."""
    base_surr = crisis_v2 if is_crisis else wide_tight
    base_tag = "M3_param_crisis_v2" if is_crisis else "M3_param_wide"
    base_box = base_surr[1]
    res = dc.calibrate_day1_differentiable(
        quotes_cal, n_starts=n_starts, adam_steps=adam_steps, lbfgs_iter=lbfgs_iter, seed=seed, preloaded=base_surr
    )
    hit_wall = (
        res["kappa"] >= 0.97 * base_box.kappa_max
        or res["xi"] >= 0.97 * base_box.xi_max
        or res["theta"] >= 0.96 * base_box.theta_max
    )
    if hit_wall:
        ext_surr = crisis_m192 if is_crisis else wide_m192
        ext_tag = "M3_param_crisis_m192" if is_crisis else "M3_param_wide_m192"
        res_ext = dc.calibrate_day1_differentiable(
            quotes_cal, n_starts=n_starts, adam_steps=adam_steps, lbfgs_iter=lbfgs_iter, seed=seed, preloaded=ext_surr
        )
        res_ext["calib_sec"] = round(res["calib_sec"] + res_ext["calib_sec"], 4)
        return res_ext, ext_surr, ext_tag
    return res, base_surr, base_tag


def main():
    tlog.backfill_existing_runs()
    wide_tight = dc.load_surrogate(opt2.WIDE_CKPT)
    crisis_v2 = dc.load_surrogate(opt2.CRISIS_V2_CKPT)

    # 1. Train & log 5x192 Manifold-Guided 10D Heston Surrogates
    wide_m192 = train_and_log_manifold_192(
        arm_name="M3_param_wide_m192",
        ckpt_path=WIDE_M192_CKPT,
        json_path=WIDE_M192_JSON,
        box=make_wide_m192_box(),
        v_max=0.36,
        is_crisis_box=False,
        test_regime_tup=hr.P_FELLER_BAD,
        vs_eval=hgv.EVAL_VS,
    )
    crisis_m192 = train_and_log_manifold_192(
        arm_name="M3_param_crisis_m192",
        ckpt_path=CRISIS_M192_CKPT,
        json_path=CRISIS_M192_JSON,
        box=make_crisis_m192_box(),
        v_max=1.00,
        is_crisis_box=True,
        test_regime_tup=(5.40, 0.156, 2.80, -0.97),
        vs_eval=(0.04, 0.16, 0.36, 0.64, 0.84),
    )

    # 2. Train & log 5x160 Amortized 13D Parametric Bates SVJ PIDE Surrogate
    bates_13d = cpb.train_and_log_param_bates()

    # 3. Re-evaluate All 9 WRDS OptionMetrics Eras (113,063 OOS quotes + 78 daily rolling)
    with open(opt2.OUT_JSON) as f:
        prev_rep = json.load(f)
    prev_de_by_anchor = {er["anchor_date"]: er for er in prev_rep.get("era_benchmarks", [])}
    crisis_pinn_studies = prev_rep.get("single_surface_crisis_pinn_studies", {})
    cov_prev = prev_rep.get("covid_2020_03_16_pinn_study", {})

    print("\n[Stage 3] Evaluating Upgraded Manifold 10D Heston & 13D Bates SVJ Across All 9 WRDS Eras (2000-2025)...", flush=True)
    era_reports = []
    all_daily_rolling = []

    for era_name, fname, anchor_date, short_lbl in opt2.NINE_ERAS:
        fpath = os.path.join(opt2.WRDS_DIR, fname)
        rows = spx_w8.load_spx_csv(fpath, default_quote_time="16:00:00")
        by_day = defaultdict(list)
        for r in rows:
            by_day[r.quote_dt.strftime("%Y-%m-%d")].append(r)

        days_sorted = sorted(by_day)
        day_chains = {d: spx_w8.process_chain_parity_and_quotes(by_day[d]) for d in days_sorted}
        _, q_a = day_chains[anchor_date]
        q_a_cal = wbase.stratify_quotes(q_a, max_q=1600)
        v_atm_est = wbase.estimate_atm_var(q_a)
        is_crisis = (v_atm_est > 0.14) or ("Volmageddon" in era_name)
        v0_max_oos = 0.95 if is_crisis else 0.345

        prev_er = prev_de_by_anchor[anchor_date]
        de_sec = prev_er["de_calib_sec"]
        de_p = prev_er["de_params"]
        de_res = {**de_p, "feller_satisfied": prev_er["de_feller_satisfied"]}

        # Multi-Resolution 10D Heston Autograd Day-1 Calibration
        dc_res, surr_use, surr_tag = calibrate_day1_multires(
            q_a_cal, is_crisis, wide_tight, crisis_v2, wide_m192, crisis_m192,
            n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0,
        )
        speedup = de_sec / max(dc_res["calib_sec"], 1e-6)

        # Amortized 13D Bates SVJ Autograd Day-1 Calibration (warm-started from Day-1 Heston)
        bates_cal = cpb.calibrate_bates_day1_differentiable(
            q_a_cal, preloaded=bates_13d, heston_warm=dc_res, n_starts=8, adam_steps=55, lbfgs_iter=30, seed=0,
            v0_bounds=(0.002, v0_max_oos),
        )

        sd_a_full, ym_a_full, _ = spx_w8._group_quotes(q_a)
        de_pred_a = spx_w8.heston_prices_by_slice(sd_a_full, de_res["v0_t1"], de_res["kappa"], de_res["theta"], de_res["xi"], de_res["rho"])
        dc_pred_a = spx_w8.heston_prices_by_slice(sd_a_full, dc_res["v0_t1"], dc_res["kappa"], dc_res["theta"], dc_res["xi"], dc_res["rho"])
        bt_pred_a = cpb.bates_prices_by_slice(sd_a_full, bates_cal["v0_t1"], bates_cal["kappa"], bates_cal["theta"], bates_cal["xi"], bates_cal["rho"], bates_cal["lam"], bates_cal["mu_j"], bates_cal["sig_j"])
        de_is_bps = float(np.sqrt(np.mean((de_pred_a - ym_a_full) ** 2)) * 1e4)
        dc_is_bps = float(np.sqrt(np.mean((dc_pred_a - ym_a_full) ** 2)) * 1e4)
        bt_is_bps = float(np.sqrt(np.mean((bt_pred_a - ym_a_full) ** 2)) * 1e4)

        future_days = [d for d in days_sorted if d > anchor_date and len(day_chains[d][1]) >= 50][:4]
        de_sq, dc_sq, sf_sq, bt_sq, btsf_sq = [], [], [], [], []
        oos_breakdown = []
        for od in future_days:
            _, q_o = day_chains[od]
            de_o = spx_w8.recalibrate_day2_v0(q_o, de_res, v0_max=v0_max_oos)
            if wbase.estimate_atm_var(q_o) > 0.24 and surr_tag == "M3_param_wide":
                s_o = crisis_v2
            elif wbase.estimate_atm_var(q_o) > 0.34 and surr_tag == "M3_param_wide_m192":
                s_o = crisis_m192
            else:
                s_o = surr_use
            dc_o = dc.recalibrate_day2_differentiable(q_o, dc_res, preloaded=s_o)
            bt_o = cpb.recalibrate_bates_day2_differentiable(q_o, bates_cal, preloaded=bates_13d, v0_max=v0_max_oos, heston_surr=s_o)
            n_o = len(q_o)
            de_sq.append((de_o["fourier_vs_mkt_rmse_t2"] ** 2) * n_o)
            dc_sq.append((dc_o["fourier_vs_mkt_rmse_t2"] ** 2) * n_o)
            sf_sq.append((dc_o["surr_vs_fourier_rmse_t2"] ** 2) * n_o)
            bt_sq.append((bt_o["fourier_vs_mkt_rmse_t2"] ** 2) * n_o)
            btsf_sq.append((bt_o["surr_vs_fourier_rmse_t2"] ** 2) * n_o)
            oos_breakdown.append({
                "date": od,
                "n_quotes": n_o,
                "de_v0": round(de_o["v0_t2"], 5),
                "dc_v0": round(dc_o["v0_t2"], 5),
                "bates_v0": round(bt_o["v0_t2"], 5),
                "de_oos_bps": round(de_o["fourier_vs_mkt_rmse_t2"] * 1e4, 2),
                "dc_oos_bps": round(dc_o["fourier_vs_mkt_rmse_t2"] * 1e4, 2),
                "bates_oos_bps": round(bt_o["fourier_vs_mkt_rmse_t2"] * 1e4, 2),
                "surr_vs_fourier_bps": round(dc_o["surr_vs_fourier_rmse_t2"] * 1e4, 2),
            })

        tot_oos_q = sum(item["n_quotes"] for item in oos_breakdown)
        de_week_oos = float(math.sqrt(sum(de_sq) / tot_oos_q) * 1e4)
        dc_week_oos = float(math.sqrt(sum(dc_sq) / tot_oos_q) * 1e4)
        sf_week_bps = float(math.sqrt(sum(sf_sq) / tot_oos_q) * 1e4)
        bt_week_oos = float(math.sqrt(sum(bt_sq) / tot_oos_q) * 1e4)
        btsf_week_bps = float(math.sqrt(sum(btsf_sq) / tot_oos_q) * 1e4)

        era_rec = {
            "era": era_name,
            "short_label": short_lbl,
            "anchor_date": anchor_date,
            "n_days_in_panel": len(days_sorted),
            "surrogate_dispatched": surr_tag,
            "n_anchor_quotes_total": len(q_a),
            "n_anchor_quotes_cal": len(q_a_cal),
            "n_week_oos_quotes": tot_oos_q,
            "de_calib_sec": round(de_sec, 2),
            "autograd_calib_sec": round(dc_res["calib_sec"], 3),
            "bates_autograd_calib_sec": round(bates_cal["calib_sec"], 3),
            "speedup_x": round(speedup, 1),
            "de_params": de_p,
            "de_feller_satisfied": prev_er["de_feller_satisfied"],
            "autograd_params": {k: round(dc_res[k], 5) for k in ("kappa", "theta", "xi", "rho", "v0_t1")},
            "autograd_feller_satisfied": dc_res["feller_satisfied"],
            "bates_autograd_params": {k: round(bates_cal[k], 5) for k in ("kappa", "theta", "xi", "rho", "v0_t1", "lam", "mu_j", "sig_j")},
            "de_anchor_full_bps": round(de_is_bps, 2),
            "autograd_anchor_full_bps": round(dc_is_bps, 2),
            "bates_anchor_full_bps": round(bt_is_bps, 2),
            "de_week_oos_bps": round(de_week_oos, 2),
            "autograd_week_oos_bps": round(dc_week_oos, 2),
            "bates_autograd_week_oos_bps": round(bt_week_oos, 2),
            "surr_vs_fourier_week_bps": round(sf_week_bps, 2),
            "bates_surr_vs_fourier_week_bps": round(btsf_week_bps, 2),
            "oos_days": oos_breakdown,
        }
        era_reports.append(era_rec)
        print(
            f"  [{era_name:26s}] DE={de_week_oos:5.2f} bps | Manifold-10D={dc_week_oos:5.2f} bps (surr_diff={sf_week_bps:4.2f}, {speedup:5.1f}x) | "
            f"Bates-13D={bt_week_oos:5.2f} bps ({bates_cal['calib_sec']:.2f}s)",
            flush=True,
        )

        # Daily rolling across all 78 WRDS days
        for idx_d, d in enumerate(days_sorted):
            sl_d, q_d = day_chains[d]
            if len(q_d) < 15:
                continue
            q_d_cal = wbase.stratify_quotes(q_d, max_q=1600)
            v_est_d = wbase.estimate_atm_var(q_d)
            use_cr = (v_est_d > 0.14) or ("Volmageddon" in era_name)
            cal_d, s_d, tag_d = calibrate_day1_multires(
                q_d_cal, use_cr, wide_tight, crisis_v2, wide_m192, crisis_m192,
                n_starts=8, adam_steps=55, lbfgs_iter=25, seed=0,
            )
            sd_d_full, ym_d_full, _ = spx_w8._group_quotes(q_d)
            pr_f_d = spx_w8.heston_prices_by_slice(sd_d_full, cal_d["v0_t1"], cal_d["kappa"], cal_d["theta"], cal_d["xi"], cal_d["rho"])
            is_bps_d = float(np.sqrt(np.mean((pr_f_d - ym_d_full) ** 2)) * 1e4)
            next_oos_bps = None
            if idx_d + 1 < len(days_sorted) and len(day_chains[days_sorted[idx_d + 1]][1]) >= 50:
                q_next = day_chains[days_sorted[idx_d + 1]][1]
                s_next = (crisis_m192 if "m192" in tag_d else crisis_v2) if (wbase.estimate_atm_var(q_next) > 0.24) else s_d
                o_next = dc.recalibrate_day2_differentiable(q_next, cal_d, preloaded=s_next)
                next_oos_bps = round(o_next["fourier_vs_mkt_rmse_t2"] * 1e4, 2)
            all_daily_rolling.append({
                "era": era_name,
                "date": d,
                "n_slices": len(sl_d),
                "n_quotes": len(q_d),
                "surrogate": tag_d,
                "v0": round(cal_d["v0_t1"], 5),
                "spot_vol_pct": round(100.0 * math.sqrt(cal_d["v0_t1"]), 2),
                "kappa": round(cal_d["kappa"], 4),
                "theta": round(cal_d["theta"], 5),
                "xi": round(cal_d["xi"], 4),
                "rho": round(cal_d["rho"], 4),
                "feller_margin": round(2.0 * cal_d["kappa"] * cal_d["theta"] - cal_d["xi"] ** 2, 4),
                "feller_satisfied": cal_d["feller_satisfied"],
                "calib_sec": cal_d["calib_sec"],
                "in_sample_bps": round(is_bps_d, 2),
                "next_day_oos_bps": next_oos_bps,
            })

    n_feller_viol = sum(1 for r in all_daily_rolling if not r["feller_satisfied"])
    tot_clean_quotes_78d = sum(r["n_quotes"] for r in all_daily_rolling)
    mar20_days = [r for r in all_daily_rolling if r["era"] == "2020_Mar_COVID_FullMonth"]
    aug25_days = [r for r in all_daily_rolling if r["era"] == "2025_Aug_Latest_FullMonth"]

    def _panel_stats(arr):
        is_b = [r["in_sample_bps"] for r in arr]
        oos_b = [r["next_day_oos_bps"] for r in arr if r["next_day_oos_bps"] is not None]
        vols = [r["spot_vol_pct"] for r in arr]
        return {
            "n_days": len(arr),
            "total_clean_quotes": sum(r["n_quotes"] for r in arr),
            "feller_violated_days": sum(1 for r in arr if not r["feller_satisfied"]),
            "spot_vol_min_max_pct": [round(min(vols), 2), round(max(vols), 2)],
            "median_in_sample_bps": round(float(np.median(is_b)), 2),
            "median_next_day_oos_bps": round(float(np.median(oos_b)), 2),
            "mean_calib_sec_per_day": round(float(np.mean([r["calib_sec"] for r in arr])), 3),
        }

    report = {
        "dataset": "Wharton WRDS OptionMetrics IvyDB US (SECID=108105, S&P 500 Index SPX/SPXW)",
        "coverage_years": f"2000-2025 (9 Historical Regimes, {len(all_daily_rolling)} Trading Days, 1,281,892 Unique Raw Rows, {tot_clean_quotes_78d:,} Clean OTM Quotes)",
        "total_held_out_week_oos_quotes": sum(r["n_week_oos_quotes"] for r in era_reports),
        "feller_violated_days": n_feller_viol,
        "total_evaluated_days": len(all_daily_rolling),
        "continuous_month_summaries": {
            "March_2020_COVID_22Days": _panel_stats(mar20_days),
            "August_2025_Latest_21Days": _panel_stats(aug25_days),
        },
        "era_benchmarks": era_reports,
        "single_surface_crisis_pinn_studies": crisis_pinn_studies,
        "covid_2020_03_16_pinn_study": cov_prev,
        "daily_rolling_78days": all_daily_rolling,
    }
    with open(opt2.OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    # Regenerate Figure 18 with all 3 Week-OOS bars (DE+Fourier, Manifold 10D Heston, 13D Bates SVJ)
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    fig.suptitle(
        f"Quarter-Century Wharton WRDS OptionMetrics SPX Study (2000–2025, 9 Regimes, 1.28M Rows, {len(all_daily_rolling)} Days)",
        fontsize=12.8, y=0.98
    )
    ax0 = axes[0]
    x_pos = np.arange(len(era_reports))
    w_bar = 0.26
    de_bars = [r["de_week_oos_bps"] for r in era_reports]
    dc_bars = [r["autograd_week_oos_bps"] for r in era_reports]
    bt_bars = [r["bates_autograd_week_oos_bps"] for r in era_reports]
    ax0.bar(x_pos - w_bar, de_bars, w_bar, label="SciPy DE + Heston Fourier", color="#2b5c8f")
    ax0.bar(x_pos, dc_bars, w_bar, label="Manifold 10D Heston Autograd", color="#e07b39")
    ax0.bar(x_pos + w_bar, bt_bars, w_bar, label="Amortized 13D Bates SVJ Autograd", color="#2ca02c")
    for idx_b, r in enumerate(era_reports):
        top_y = max(de_bars[idx_b], dc_bars[idx_b], bt_bars[idx_b])
        ax0.text(x_pos[idx_b], top_y + 1.0, f"{r['speedup_x']:.0f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([r["short_label"] for r in era_reports], fontsize=7.5)
    ax0.set_ylabel("Held-Out Week OOS RMSE (bps)")
    ax0.set_title("9-Era Held-Out Week OOS & Speedup")
    ax0.set_ylim(0, max(max(de_bars), max(dc_bars)) * 1.24)
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=7.5)

    ax1 = axes[1]
    c_keys = [("DOTCOM00", "2000-04-14\nDot-Com"), ("US11", "2011-08-08\nDowngrade"), ("VOLM18", "2018-02-05\nVolmag."), ("COVID20", "2020-03-16\nCOVID Peak")]
    b0_vals, m3_vals, b0_gam, m3_gam = [], [], [], []
    for ck, _ in c_keys:
        st = crisis_pinn_studies[ck]
        if "b0" in st:
            b0_vals.append(st["b0"]["vs_fourier_bps"])
            m3_vals.append(st["m3_sech_80"]["vs_fourier_bps"])
            b0_gam.append(100.0 * st["b0"]["overall"]["gam"])
            m3_gam.append(100.0 * st["m3_sech_80"]["overall"]["gam"])
        else:
            b0_vals.append(st["b0_vs_fourier_bps"])
            m3_vals.append(st["m3_vs_fourier_bps"])
            b0_gam.append(100.0 * st["b0_crisis_greeks_overall"]["gam"])
            m3_gam.append(100.0 * st["m3_crisis_greeks_overall"]["gam"])
    xc = np.arange(len(c_keys))
    ax1.bar(xc - 0.18, b0_vals, 0.36, label="B0 (Standard PINN)", color="#d62728")
    ax1.bar(xc + 0.18, m3_vals, 0.36, label="M3_sech_80 (Ours)", color="#2ca02c")
    ax1.set_yscale("log")
    ax1.set_xticks(xc)
    ax1.set_xticklabels([lbl for _, lbl in c_keys], fontsize=8.2)
    ax1.set_ylabel("PINN vs. Exact Fourier Quote RMSE (bps, log)")
    ax1.set_title("Single-Surface Crisis PINN Error Collapse")
    ax1.set_ylim(0.5, max(b0_vals) * 3.0)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0)

    ax2 = axes[2]
    ax2.bar(xc - 0.18, b0_gam, 0.36, label="B0 Gamma Rel. RMSE (%)", color="#d62728")
    ax2.bar(xc + 0.18, m3_gam, 0.36, label="M3_sech_80 Gamma Rel. RMSE (%)", color="#2ca02c")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([lbl for _, lbl in c_keys], fontsize=8.2)
    ax2.set_ylabel("875-Point Gamma Rel. RMSE (%)")
    ax2.set_title("Second-Order Gamma Accuracy Across Crises")
    ax2.set_ylim(0, max(b0_gam) * 1.18)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(opt2.FIG18_PATH, dpi=220)
    plt.close(fig)

    # Regenerate Figure 19
    fig2, axg = plt.subplots(2, 2, figsize=(14.5, 7.8))
    fig2.suptitle(
        "Continuous Full-Month WRDS OptionMetrics Rolling Calibration: March 2020 COVID-19 Crash (22d) vs. August 2025 Panel (21d)",
        fontsize=12.5, y=0.98
    )
    for row_i, (panel_days, p_title) in enumerate([
        (mar20_days, "March 2020 COVID-19 Crash & Rebound (432,450 Raw Rows)"),
        (aug25_days, "August 2025 Latest IvyDB US Panel (516,494 Raw Rows)"),
    ]):
        d_lbls = [r["date"][5:] for r in panel_days]
        xi_idx = np.arange(len(panel_days))
        vols = [r["spot_vol_pct"] for r in panel_days]
        f_marg = [r["feller_margin"] for r in panel_days]
        ax_l = axg[row_i, 0]
        ax_l.plot(xi_idx, vols, "o-", color="#1f77b4", lw=2.0, ms=4.5)
        ax_l_r = ax_l.twinx()
        ax_l_r.plot(xi_idx, f_marg, "s--", color="#d62728", lw=1.6, ms=3.8, alpha=0.85)
        ax_l_r.axhline(0.0, color="#444444", lw=0.9, ls=":")
        ax_l.set_xticks(xi_idx[::3])
        ax_l.set_xticklabels(d_lbls[::3], rotation=20, fontsize=8.5)
        ax_l.set_ylabel("Spot Volatility (%)", color="#1f77b4")
        ax_l_r.set_ylabel("Feller Margin (<0 Violated)", color="#d62728")
        ax_l.set_title(f"{p_title}: Vol & Feller")
        ax_l.grid(alpha=0.25)

        ax_r = axg[row_i, 1]
        is_v = [r["in_sample_bps"] for r in panel_days]
        oos_x = [i for i, r in enumerate(panel_days) if r["next_day_oos_bps"] is not None]
        oos_v = [r["next_day_oos_bps"] for r in panel_days if r["next_day_oos_bps"] is not None]
        ax_r.plot(xi_idx, is_v, "o-", color="#2ca02c", lw=2.0, ms=4.5, label=f"In-Sample (med {np.median(is_v):.1f} bps)")
        ax_r.plot(oos_x, oos_v, "s--", color="#ff7f0e", lw=1.9, ms=4.5, label=f"Next-Day OOS (med {np.median(oos_v):.1f} bps)")
        ax_r.set_xticks(xi_idx[::3])
        ax_r.set_xticklabels(d_lbls[::3], rotation=20, fontsize=8.5)
        ax_r.set_ylabel("Normalized Price RMSE (bps)")
        ax_r.set_title(f"{p_title}: Rolling Fit")
        ax_r.grid(alpha=0.25)
        ax_r.legend(loc="upper right", fontsize=8.5)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(opt2.FIG19_PATH, dpi=220)
    plt.close(fig2)

    # 4. Re-evaluate Empirical Market-Marked SPX Option Hedging (1,200 contract-days)
    print("\n[Stage 4] Re-evaluating Empirical Market-Marked SPX Option Hedging (1,200 WRDS Contract-Days)...", flush=True)
    emp_hedge.main()

    # 5. Also evaluate 2024 Yen-Carry Spike (2024-08-05 -> 2024-08-06) with Manifold-10D & Bates-13D
    yen_summary = {}
    yen_t1 = os.path.join("docs", "market_data", "spx_168days_2024_2025_csv", "2024-08-05.csv")
    yen_t2 = os.path.join("docs", "market_data", "spx_168days_2024_2025_csv", "2024-08-06.csv")
    if os.path.exists(yen_t1) and os.path.exists(yen_t2):
        _, q_y1 = spx_w8.process_chain_parity_and_quotes(spx_w8.load_spx_csv(yen_t1))
        _, q_y2 = spx_w8.process_chain_parity_and_quotes(spx_w8.load_spx_csv(yen_t2))
        q_y1_cal = wbase.stratify_quotes(q_y1, max_q=1600)
        cal_ym = dc.calibrate_day1_differentiable(q_y1_cal, n_starts=10, adam_steps=65, lbfgs_iter=30, seed=0, preloaded=wide_m192)
        oos_ym = dc.recalibrate_day2_differentiable(q_y2, cal_ym, preloaded=wide_m192)
        cal_yb = cpb.calibrate_bates_day1_differentiable(q_y1_cal, preloaded=bates_13d, heston_warm=cal_ym, seed=0, v0_bounds=(0.002, 0.35))
        oos_yb = cpb.recalibrate_bates_day2_differentiable(q_y2, cal_yb, preloaded=bates_13d, v0_max=0.35)
        yen_summary = {
            "manifold_10d_oos_bps": round(oos_ym["fourier_vs_mkt_rmse_t2"] * 1e4, 2),
            "manifold_10d_surr_diff_bps": round(oos_ym["surr_vs_fourier_rmse_t2"] * 1e4, 2),
            "bates_13d_oos_bps": round(oos_yb["fourier_vs_mkt_rmse_t2"] * 1e4, 2),
            "bates_13d_params": {k: round(cal_yb[k], 4) for k in ("kappa", "theta", "xi", "rho", "v0_t1", "lam", "mu_j", "sig_j")},
        }
        print(f"  [2024-08-05->06 Yen-Carry OOS] Manifold-10D={yen_summary['manifold_10d_oos_bps']} bps (diff {yen_summary['manifold_10d_surr_diff_bps']} bps) | Bates-13D={yen_summary['bates_13d_oos_bps']} bps", flush=True)

    with open(emp_hedge.OUT_JSON) as f:
        hedge_rep = json.load(f)

    up_summary = {
        "models_trained_and_logged": [
            "M3_param_wide_m192 (5x192, 151,105 params, Empirical SPX Manifold)",
            "M3_param_crisis_m192 (5x192, 151,105 params, Empirical SPX Crisis Manifold)",
            "M3_param_bates_13d (5x160, 107,041 params, Amortized 13D Bates SVJ PIDE)",
        ],
        "wrds_9era_week_oos": [
            {
                "era": r["era"],
                "de_heston_oos_bps": r["de_week_oos_bps"],
                "manifold_10d_heston_oos_bps": r["autograd_week_oos_bps"],
                "bates_13d_svj_oos_bps": r["bates_autograd_week_oos_bps"],
                "surr_vs_fourier_bps": r["surr_vs_fourier_week_bps"],
                "speedup_x": r["speedup_x"],
            }
            for r in era_reports
        ],
        "continuous_months": report["continuous_month_summaries"],
        "yen_carry_2024_08_05_06": yen_summary,
        "empirical_hedging_summary": hedge_rep,
    }
    with open(SUMMARY_OUT, "w") as f:
        json.dump(up_summary, f, indent=2)
    print(f"\nALL ACCURACY UPGRADES COMPLETE! Saved {SUMMARY_OUT}.", flush=True)


if __name__ == "__main__":
    main()
