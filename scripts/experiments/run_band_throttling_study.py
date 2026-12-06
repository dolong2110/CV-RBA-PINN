"""Paper 2 (JEF) Upgrade: Benchmark-Roll Decomposition & Persistent-Benchmark No-Trade Band Study.

Proves two empirical microstructure findings on the exact 168-day SPX archive 5-day
(33 cohorts, 660 contracts) and 10-day (15 cohorts, 300 contracts) rebalancing panels:
  1. Under daily nearest-ATM benchmark re-selection (baseline Table 13), >99% of cumulative
     option turnover stems from forced daily strike rolling rather than hedge-weight drift.
  2. Under desk-realistic persistent benchmark holding (retaining entry calendar contracts
     (b1_0, b2_0) across the multi-day window unless they drop from the chain or breach a
     moneyness roll boundary |x| > 0.12) paired with singular-control no-trade option-weight
     deadbands (trade-to-band-edge with daily forward Delta neutrality), cumulative option
     turnover collapses 3x-5x and Sticky-Strike Smile-Anchored CV-PINN is compared head-to-head
     against identically executed BS_DGV, SABR_DGV, CV_RBA_PINN_DGV, and Exact_Fourier_DGV
     under full bid-ask friction (0%-100% half-spread) with HAC DM & Wild Cluster Bootstrap tests.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "studies"))

import diff_calibrate as dc
import paper3_jbf_hedging_study as p3

OUT_JSON = ROOT / "runs" / "paper2_band_throttling_report.json"


def _apply_trade_step(old_pos, b1, b2, w1_t, w2_t, dF_L, dF_b1, dF_b2, band: float | None):
    """Apply optional trade-to-band-edge deadband on benchmark weights; maintain exact forward Delta."""
    if band is None:
        w1_h, w2_h = w1_t, w2_t
    elif band == float("inf"):
        # Static option weights unless contract rolled
        w1_h = old_pos[b1["optionid"]][0] if b1["optionid"] in old_pos else w1_t
        w2_h = old_pos[b2["optionid"]][0] if b2["optionid"] in old_pos else w2_t
    else:
        if b1["optionid"] in old_pos:
            w1_h = float(np.clip(old_pos[b1["optionid"]][0], w1_t - band, w1_t + band))
        else:
            w1_h = w1_t
        if b2["optionid"] in old_pos:
            w2_h = float(np.clip(old_pos[b2["optionid"]][0], w2_t - band, w2_t + band))
        else:
            w2_h = w2_t

    w_fwd_h = dF_L - w1_h * dF_b1 - w2_h * dF_b2
    new_pos = {b1["optionid"]: (w1_h, b1["half_spr"]), b2["optionid"]: (w2_h, b2["half_spr"])}
    step_turn = 0.0
    step_hspr = 0.0
    for oid_p, (w_old, hs_old) in old_pos.items():
        if oid_p not in new_pos:
            step_turn += abs(w_old)
            step_hspr += abs(w_old) * hs_old
    for oid_n, (w_new, hs_new) in new_pos.items():
        w_old = old_pos[oid_n][0] if oid_n in old_pos else 0.0
        dw = abs(w_new - w_old)
        step_turn += dw
        step_hspr += dw * hs_new
    return w1_h, w2_h, w_fwd_h, new_pos, step_turn, step_hspr


def run_persistent_vs_roll_study(
    entry_by_day,
    mark_by_day,
    daily_cal_map,
    surr_fn_map,
    horizon: int = 5,
    stride: int = 5,
    roll_x_cap: float = 0.12,
):
    """Compare daily ATM roll vs persistent benchmark holding + no-trade deadbands fairly across models."""
    days_sorted = sorted(d for d in entry_by_day if d in daily_cal_map)
    strategies = (
        "Unhedged",
        "BS_Delta",
        # Daily-roll reference (exact Table 13 benchmark)
        "Roll_SABR_DGV",
        "Roll_SS_Smile_DGV",
        "Roll_SS_Smile_Band0.15",
        # Persistent-benchmark holding (all models on identical execution rules!)
        "Persist_BS_DGV",
        "Persist_BS_StaticOpt",
        "Persist_SABR_DGV",
        "Persist_SABR_Band0.15",
        "Persist_SABR_StaticOpt",
        "Persist_CV_PINN_DGV",
        "Persist_Exact_Fourier_DGV",
        "Persist_SS_Smile_DGV",
        "Persist_SS_Smile_Band0.10",
        "Persist_SS_Smile_Band0.15",
        "Persist_SS_Smile_Band0.25",
        "Persist_SS_Smile_StaticOpt",
    )
    tc_levels = (0.0, 0.25, 0.50, 1.00)
    pnl_gross = {k: [] for k in strategies}
    pnl_tc = {k: {f"{int(100 * l)}pct": [] for l in tc_levels} for k in strategies}
    cum_turnover = {k: [] for k in strategies}
    cohort_sq_gross = {k: defaultdict(list) for k in strategies}
    cohort_sq_100 = {k: defaultdict(list) for k in strategies}
    cohort_loss_100 = {k: defaultdict(list) for k in strategies}
    cohorts_used = []

    roll_steps_total = 0
    roll_events_daily = 0
    roll_events_persist = 0

    polys_by_day = {}
    sabr_by_day = defaultdict(dict)

    for start_i in range(0, len(days_sorted) - horizon, stride):
        win_days = days_sorted[start_i : start_i + horizon + 1]
        d_start = win_days[0]
        surviving = set(entry_by_day[d_start].keys())
        for d_k in win_days[1:]:
            surviving &= set(mark_by_day[d_k].keys())
        for d_k in win_days[:-1]:
            surviving &= set(entry_by_day[d_k].keys())

        liab_pool = sorted(
            [
                entry_by_day[d_start][o]
                for o in surviving
                if 0.06 <= entry_by_day[d_start][o]["tau"] <= 0.25
                and 0.015 <= abs(entry_by_day[d_start][o]["x"]) <= 0.22
                and entry_by_day[d_start][o]["rel_spr"] <= 0.22
                and (
                    (entry_by_day[d_start][o]["cp"] == "C" and entry_by_day[d_start][o]["x"] < 0.0)
                    or (entry_by_day[d_start][o]["cp"] == "P" and entry_by_day[d_start][o]["x"] > 0.0)
                )
            ],
            key=lambda c: c["x"],
        )
        if len(liab_pool) < 6:
            continue
        if len(liab_pool) > 20:
            liabs_init = [liab_pool[j] for j in np.linspace(0, len(liab_pool) - 1, 20, dtype=int)]
        else:
            liabs_init = liab_pool
        liab_ids = [c["optionid"] for c in liabs_init]
        n_l = len(liab_ids)

        cum_g = {k: np.zeros(n_l, dtype=np.float64) for k in strategies}
        cum_tc_drag = {k: {lvl: np.zeros(n_l, dtype=np.float64) for lvl in tc_levels} for k in strategies}
        cum_turn_arr = {k: np.zeros(n_l, dtype=np.float64) for k in strategies}
        prev_w = {k: {} for k in strategies}
        valid_cohort = True

        # Track persistent benchmark optionids across days h = 0..H-1
        held_b1_oid = None
        held_b2_oid = None
        prev_roll_oids = None

        for h in range(horizon):
            dh, dh1 = win_days[h], win_days[h + 1]
            c0_map, c1_map = entry_by_day[dh], mark_by_day[dh1]
            sh_h = set(c0_map) & set(c1_map)
            b1_r, b2_r = p3.select_calendar_benchmarks(c0_map, sh_h)
            if b1_r is None or b2_r is None:
                valid_cohort = False
                break

            # Persistent benchmark selection: hold entry contracts unless dropped or |x| > roll_x_cap
            if (
                held_b1_oid is not None
                and held_b1_oid in sh_h
                and abs(c0_map[held_b1_oid]["x"]) <= roll_x_cap
                and c0_map[held_b1_oid]["tau"] >= 0.02
            ):
                b1_p = c0_map[held_b1_oid]
            else:
                b1_p = b1_r
                if h > 0:
                    roll_events_persist += 1
            if (
                held_b2_oid is not None
                and held_b2_oid in sh_h
                and abs(c0_map[held_b2_oid]["x"]) <= roll_x_cap
                and c0_map[held_b2_oid]["tau"] >= 0.02
            ):
                b2_p = c0_map[held_b2_oid]
            else:
                b2_p = b2_r
                if h > 0:
                    roll_events_persist += 1

            # Safety guard against identical optionid
            if b1_p["optionid"] == b2_p["optionid"]:
                b1_p, b2_p = b1_r, b2_r

            if h > 0:
                roll_steps_total += 2
                if b1_r["optionid"] != prev_roll_oids[0]:
                    roll_events_daily += 1
                if b2_r["optionid"] != prev_roll_oids[1]:
                    roll_events_daily += 1

            prev_roll_oids = (b1_r["optionid"], b2_r["optionid"])
            held_b1_oid, held_b2_oid = b1_p["optionid"], b2_p["optionid"]

            liabs_h = [c0_map[oid] for oid in liab_ids]
            p_raw = daily_cal_map[dh]
            p_cal = {
                "kappa": float(p_raw["kappa"]),
                "theta": float(p_raw["theta"]),
                "xi": float(p_raw["xi"]),
                "rho": float(p_raw["rho"]),
                "v0": float(p_raw.get("v0", p_raw.get("v0_t1"))),
                "surrogate": p_raw.get("surrogate", "M3_param_wide"),
            }
            pfn_m3 = surr_fn_map.get(p_cal["surrogate"], surr_fn_map["M3_param_wide"])
            if dh not in polys_by_day:
                polys_by_day[dh] = p3.fit_day_slice_smile_polys(c0_map)

            # Evaluate sensitivities on unique union [b1_r, b2_r, b1_p, b2_p] + liabs_h in one batch
            bench_list = [b1_r, b2_r, b1_p, b2_p]
            all_cons = bench_list + liabs_h
            needed_sl = {(c["expiry"], c["series"]) for c in all_cons}
            missing_sl = needed_sl - set(sabr_by_day[dh].keys())
            if missing_sl:
                sabr_by_day[dh].update(p3.fit_sabr_slices(c0_map, target_slices=missing_sl))

            s_m3 = p3.eval_surr_sens_dollar(pfn_m3, all_cons, p_cal)
            s_ss = p3.eval_smile_anchored_sens_dollar(pfn_m3, all_cons, p_cal, polys_by_day[dh], sticky_strike=True)
            s_fr = p3.eval_fourier_sens_dollar_vec(all_cons, p_cal)
            s_sabr = p3.eval_sabr_sens_dollar(all_cons, sabr_by_day[dh], sticky_strike=True)
            s_bs = [p3.bs_forward_greeks(c["F"], c["K"], c["D"], c["tau"], c["bs_iv"], c["cp"])[:3] for c in all_cons]

            dV_b1_r = c1_map[b1_r["optionid"]]["mid"] - b1_r["mid"]
            dV_b2_r = c1_map[b2_r["optionid"]]["mid"] - b2_r["mid"]
            dV_b1_p = c1_map[b1_p["optionid"]]["mid"] - b1_p["mid"]
            dV_b2_p = c1_map[b2_p["optionid"]]["mid"] - b2_p["mid"]
            raw_dF = c1_map[b1_r["optionid"]]["F"] - b1_r["F"]

            for j, con_l in enumerate(liabs_h):
                idx_l = 4 + j
                dV_L = c1_map[con_l["optionid"]]["mid"] - con_l["mid"]
                r_impl = -math.log(max(min(con_l["D"], 1.0), 0.5)) / max(con_l["tau"], 0.02)
                carry_cash = r_impl * (1.0 / 252.0) * con_l["mid"]

                cum_g["Unhedged"][j] += -dV_L + carry_cash
                dF_bs_j = s_bs[idx_l][0]
                cum_g["BS_Delta"][j] += dF_bs_j * raw_dF - dV_L + carry_cash
                for lvl in tc_levels:
                    cum_tc_drag["BS_Delta"][lvl][j] += 0.02

                # Helper to step any DGV arm cleanly
                def step_arm(name_k, s_all, use_persist: bool, band: float | None):
                    if use_persist:
                        ib1, ib2, b1, b2, dVb1, dVb2 = 2, 3, b1_p, b2_p, dV_b1_p, dV_b2_p
                    else:
                        ib1, ib2, b1, b2, dVb1, dVb2 = 0, 1, b1_r, b2_r, dV_b1_r, dV_b2_r
                    w1_t, w2_t, _, _, _ = p3.solve_dgv_weights_diag(s_all[idx_l], s_all[ib1], s_all[ib2])
                    w1_h, w2_h, w_fwd_h, new_pos, st_turn, st_hspr = _apply_trade_step(
                        prev_w[name_k].get(j, {}),
                        b1, b2, w1_t, w2_t,
                        s_all[idx_l][0], s_all[ib1][0], s_all[ib2][0],
                        band=band,
                    )
                    cum_g[name_k][j] += w1_h * dVb1 + w2_h * dVb2 + w_fwd_h * raw_dF - dV_L + carry_cash
                    prev_w[name_k][j] = new_pos
                    cum_turn_arr[name_k][j] += st_turn
                    for lvl in tc_levels:
                        cum_tc_drag[name_k][lvl][j] += lvl * st_hspr + 0.02

                # Daily-roll comparators
                step_arm("Roll_SABR_DGV", s_sabr, use_persist=False, band=None)
                step_arm("Roll_SS_Smile_DGV", s_ss, use_persist=False, band=None)
                step_arm("Roll_SS_Smile_Band0.15", s_ss, use_persist=False, band=0.15)

                # Persistent-benchmark comparators (all models on identical persistent execution!)
                step_arm("Persist_BS_DGV", s_bs, use_persist=True, band=None)
                step_arm("Persist_BS_StaticOpt", s_bs, use_persist=True, band=float("inf"))
                step_arm("Persist_SABR_DGV", s_sabr, use_persist=True, band=None)
                step_arm("Persist_SABR_Band0.15", s_sabr, use_persist=True, band=0.15)
                step_arm("Persist_SABR_StaticOpt", s_sabr, use_persist=True, band=float("inf"))
                step_arm("Persist_CV_PINN_DGV", s_m3, use_persist=True, band=None)
                step_arm("Persist_Exact_Fourier_DGV", s_fr, use_persist=True, band=None)
                step_arm("Persist_SS_Smile_DGV", s_ss, use_persist=True, band=None)
                step_arm("Persist_SS_Smile_Band0.10", s_ss, use_persist=True, band=0.10)
                step_arm("Persist_SS_Smile_Band0.15", s_ss, use_persist=True, band=0.15)
                step_arm("Persist_SS_Smile_Band0.25", s_ss, use_persist=True, band=0.25)
                step_arm("Persist_SS_Smile_StaticOpt", s_ss, use_persist=True, band=float("inf"))

        if not valid_cohort:
            continue
        cohorts_used.append(d_start)
        for k in strategies:
            for j in range(n_l):
                exit_hspr = sum(abs(w) * hs for w, hs in prev_w[k].get(j, {}).values())
                exit_turn = sum(abs(w) for w, _ in prev_w[k].get(j, {}).values())
                g_val = float(cum_g[k][j])
                pnl_gross[k].append(g_val)
                cohort_sq_gross[k][d_start].append(g_val * g_val)
                cum_turnover[k].append(float(cum_turn_arr[k][j] + exit_turn))
                for lvl in tc_levels:
                    tot_tc = float(cum_tc_drag[k][lvl][j] + lvl * exit_hspr)
                    net_val = g_val - tot_tc
                    pnl_tc[k][f"{int(100 * lvl)}pct"].append(net_val)
                    if lvl == 1.0:
                        cohort_sq_100[k][d_start].append(net_val * net_val)
                        cohort_loss_100[k][d_start].append(max(-net_val, 0.0))

    unh_var = float(np.mean(np.square(pnl_gross["Unhedged"])))
    out = {
        "horizon_days": horizon,
        "n_cohorts": len(cohorts_used),
        "n_contracts": len(pnl_gross["Unhedged"]),
        "roll_rate_daily_pct": round(100.0 * roll_events_daily / max(roll_steps_total, 1), 2),
        "roll_rate_persist_pct": round(100.0 * roll_events_persist / max(roll_steps_total, 1), 2),
        "strategies": {},
        "pairwise_gross": {},
        "pairwise_net_100pct": {},
    }
    for k in strategies:
        out["strategies"][k] = p3.compute_strategy_metrics(
            pnl_gross[k], pnl_tc[k], unh_var, turnovers=cum_turnover[k]
        )

    pairs = [
        ("Persist_SS_Smile_DGV", "Roll_SS_Smile_DGV"),
        ("Persist_SS_Smile_Band0.15", "Roll_SS_Smile_DGV"),
        ("Persist_SS_Smile_Band0.15", "Persist_SS_Smile_DGV"),
        ("Persist_SS_Smile_Band0.15", "Persist_SABR_DGV"),
        ("Persist_SS_Smile_Band0.15", "Persist_SABR_Band0.15"),
        ("Persist_SS_Smile_Band0.15", "Roll_SABR_DGV"),
        ("Persist_SS_Smile_Band0.15", "Persist_BS_DGV"),
        ("Persist_SS_Smile_Band0.15", "BS_Delta"),
        ("Persist_SS_Smile_Band0.25", "Persist_SABR_Band0.15"),
        ("Persist_SS_Smile_Band0.25", "Roll_SABR_DGV"),
        ("Persist_SS_Smile_StaticOpt", "Persist_SABR_DGV"),
        ("Persist_SS_Smile_StaticOpt", "Persist_SABR_StaticOpt"),
        ("Persist_SS_Smile_StaticOpt", "Persist_BS_StaticOpt"),
        ("Persist_SS_Smile_StaticOpt", "Roll_SABR_DGV"),
        ("Persist_SS_Smile_StaticOpt", "Roll_SS_Smile_DGV"),
        ("Persist_SS_Smile_StaticOpt", "BS_Delta"),
    ]
    for ka, kb in pairs:
        lbl = f"{ka}_vs_{kb}"
        out["pairwise_gross"][lbl] = p3.compute_pairwise_inference(
            pnl_gross[ka], pnl_gross[kb], cohort_sq_gross[ka], cohort_sq_gross[kb], cohorts_used
        )
        out["pairwise_net_100pct"][lbl] = p3.compute_pairwise_inference(
            pnl_tc[ka]["100pct"], pnl_tc[kb]["100pct"], cohort_sq_100[ka], cohort_sq_100[kb], cohorts_used
        )
    return out


def main():
    t0 = time.perf_counter()
    with open(p3.SPX168_REP) as f:
        r168 = json.load(f)
    spx168_daily_map = {}
    for row in r168["daily"]:
        dc_r = row["day_calibration"]
        spx168_daily_map[row["date"]] = {
            "kappa": dc_r["kappa"],
            "theta": dc_r["theta"],
            "xi": dc_r["xi"],
            "rho": dc_r["rho"],
            "v0": dc_r["v0_t1"],
            "surrogate": "M3_param_wide",
        }
    surr_fn_map = {
        "M3_param_wide": dc.load_surrogate(p3.WIDE_CKPT)[0],
        "M3_param_crisis_v2": dc.load_surrogate(p3.CRISIS_V2_CKPT)[0],
        "M3_param_wide_m192": dc.load_surrogate(p3.WIDE_M192_CKPT)[0],
        "M3_param_crisis_m192": dc.load_surrogate(p3.CRISIS_M192_CKPT)[0],
    }

    print("[Band+Persist Study] Loading 168-day SPX archive contracts...", flush=True)
    e168, m168 = p3.load_168day_archive_contracts()

    print("[Band+Persist Study] Running 5-day (N=660)...", flush=True)
    md5 = run_persistent_vs_roll_study(e168, m168, spx168_daily_map, surr_fn_map, horizon=5, stride=5)
    print("[Band+Persist Study] Running 10-day (N=300)...", flush=True)
    md10 = run_persistent_vs_roll_study(e168, m168, spx168_daily_map, surr_fn_map, horizon=10, stride=10)

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "multiday_5d": md5,
        "multiday_10d": md10,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {report['elapsed_sec']:.1f}s\n")

    for tag, res in [("5-DAY (N=660)", md5), ("10-DAY (N=300)", md10)]:
        print(
            f"================ {tag} (cohorts={res['n_cohorts']}, n={res['n_contracts']}, "
            f"roll_daily={res['roll_rate_daily_pct']}%, roll_persist={res['roll_rate_persist_pct']}%) ================"
        )
        print(f"{'Strategy':27s} | {'Std':>6s} | {'CVaR95':>6s} | {'CVaR99':>6s} | {'Net25':>6s} | {'Net50':>6s} | {'Net100':>6s} | {'Turn':>6s}")
        print("-" * 91)
        for k, s in res["strategies"].items():
            tc = s["tc_sweep"]
            print(
                f"{k:27s} | {s['centered_std']:6.2f} | {s['signed_cvar95_loss']:6.2f} | {s['signed_cvar99_loss']:6.2f} | "
                f"{tc['25pct']['net_cvar95_loss']:6.2f} | {tc['50pct']['net_cvar95_loss']:6.2f} | "
                f"{tc['100pct']['net_cvar95_loss']:6.2f} | {s['mean_opt_abs_weight']:6.2f}"
            )
        print("\n  Key Pairwise Net-100% Squared-Loss HAC DM / WCB Tests:")
        for lbl, pn in res["pairwise_net_100pct"].items():
            pg = res["pairwise_gross"][lbl]
            print(
                f"    {lbl:48s} | gross t={pg['day_hac_dm_t']:+.2f} "
                f"(p_wcb={pg['wild_cluster_boot_p']:.4f}) | "
                f"net100 t={pn['day_hac_dm_t']:+.2f} "
                f"(p_wcb={pn['wild_cluster_boot_p']:.4f})"
            )
        print()


if __name__ == "__main__":
    main()
