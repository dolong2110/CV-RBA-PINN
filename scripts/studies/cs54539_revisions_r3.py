#!/usr/bin/env python3
"""cs54539_revisions_r3.py - Round-3 Audit Diagnostics from Existing Checkpoints & Classical Controls.

Zero frozen artifacts in `runs/manifest_sha256.json` are modified. Computes and logs:
  1. U1 (Per-slice / per-bucket validation breakdown over all n=10 paired seeds):
     CV-Base vs CV+Corner vs CV+RBA on short_low_var (tau<=0.1, v<=0.01), short_mod_var
     (tau<=0.1, v>=0.04), low_var (v<=0.01), mod_var (v>=0.04), short_mat, and overall.
  2. U3 & U6 & Sec-6 (Exact recomputation of all Holm-Bonferroni, exact Wilcoxon, paired t,
     and Welch t-tests, plus full 10-seed admissibility counts and per-seed Volga/off-grid/corner).
  3. U4a (Measured arbitrary off-grid accuracy of CV-Param-7D):
     Evaluates saved `runs/param/checkpoints/M3_param_wide_seed0.pt` on 20 unseen OOS tuples x
     50 random off-grid (x, v, tau) points (= 1,000 arbitrary points) vs exact 16-GL Fourier.
  4. U4b (Carrier-subtracted 4D Chebyshev control & m=5 near-equal-build comparison):
     Builds raw AND BS-carrier-subtracted 4D Chebyshev interpolants (m in {3, 4, 5}) on the exact
     7D PINN training box using vectorized Fourier solves (6-thread timing reported faithfully)
     and scores all 6 outputs on the same 20 unseen OOS tuples.

Output:
  - runs/cs54539_revision_r3.json
"""
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _sub in ("src", os.path.join("scripts", "experiments"), os.path.join("scripts", "studies")):
    _p = os.path.join(_REPO_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy import stats
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_param as cp8
import diff_calibrate as dc
import heston_grid_vec as hgv
import cs54539_revisions as r1mod
import cs54539_revisions_r2 as r2mod

OUT_JSON = os.path.join("runs", "cs54539_revision_r3.json")
GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")


def _bs_carrier_6out_grid(xg, kp, th):
    """Exact expected-variance Black-Scholes carrier and all 5 Greeks on the 875-pt (7,5,25) grid."""
    taus = np.asarray(hgv.EVAL_TAUS, dtype=np.float64)[:, None, None]
    vs = np.asarray(hgv.EVAL_VS, dtype=np.float64)[None, :, None]
    x = torch.tensor(xg, dtype=torch.float64, requires_grad=True)
    v = torch.tensor(np.broadcast_to(vs, xg.shape).copy(), dtype=torch.float64, requires_grad=True)
    t = torch.tensor(np.broadcast_to(taus, xg.shape).copy(), dtype=torch.float64)
    p = cvpinn.Heston(kp, th, 0.0, 0.0)
    w = cvpinn.total_variance(v, t, p, "expected")
    b = cvpinn.bs_call(x, w)
    bx, bv = torch.autograd.grad(b.sum(), (x, v), create_graph=True)
    bxx, bxv = torch.autograd.grad(bx.sum(), (x, v), create_graph=True)
    bvv = torch.autograd.grad(bv.sum(), v, create_graph=False)[0]
    return {
        "c": b.detach().numpy(),
        "cx": bx.detach().numpy(),
        "gam": (bxx - bx).detach().numpy(),
        "cv": bv.detach().numpy(),
        "cxv": bxv.detach().numpy(),
        "cvv": bvv.detach().numpy(),
    }


def _solve_one_fourier(args):
    """Worker for parallel Chebyshev grid construction (pure NumPy Fourier solve)."""
    idx_tuple, kp, th, xi, rh = args
    t0 = time.perf_counter()
    xg, rf = hgv.heston_eval_grid((float(kp), float(th), float(xi), float(rh)))
    raw = np.stack([rf[gk] for gk in GKEYS], axis=0)
    return idx_tuple, xg, raw, float(kp), float(th), time.perf_counter() - t0


def _lagrange_w(s_pts, s_eval):
    w = np.ones(len(s_pts), dtype=np.float64)
    for j in range(len(s_pts)):
        for m in range(len(s_pts)):
            if m != j:
                w[j] *= (s_eval - s_pts[m]) / (s_pts[j] - s_pts[m])
    return w


def audit_u1_u3_u6_stats():
    print("[1/3] Auditing U1 per-bucket breakdown, U3/U6 per-seed/admissibility, and exact p-values...", flush=True)
    r1 = json.load(open("runs/cs54539_revision_report.json"))
    p1 = json.load(open("runs/paper1_jcp_pde_report.json"))
    n10 = r1["phase2"]["n10_shootout"]
    ms_dict = p1["stage2"]["matched_shootout"]

    buckets_names = ("overall", "short_low_var", "short_mod_var", "low_var", "mod_var", "short_mat")
    arb_names = ("neg_gam_count", "neg_gam_core_count", "floor_viol_count", "delta_oob_count", "cal_viol_count", "cal_viol_core_count")

    per_arm_bkt = {}
    per_arm_arb = {}
    per_arm_seeds = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        s2_by_seed = {int(r["seed"]): r for r in ms_dict[arm]["seeds"]}
        bkts = {bk: [] for bk in buckets_names}
        arbs = {ak: [] for ak in arb_names}
        srows = []
        for r in n10[arm]["per_seed"]:
            s = int(r["seed"])
            src = s2_by_seed[s] if s <= 2 else pickle.load(open(f"runs/cs54539_revisions/jobs/n10_{arm}_s{s}.pkl", "rb"))
            for bk in buckets_names:
                bkts[bk].append(float(src["buckets"][bk]["gam"]["rel_rmse"]))
            for ak in arb_names:
                arbs[ak].append(int(src["arb"][ak]))
            srows.append({
                "seed": s,
                "c": float(r["c"]),
                "gam": float(r["gam"]),
                "cxv": float(r["cxv"]),
                "cv": float(r["cv"]),
                "cvv": float(r["cvv"]),
                "offgrid_gam": None if r.get("offgrid_gam") is None else float(r["offgrid_gam"]),
                "corner_gam": None if r.get("corner_gam") is None else float(r["corner_gam"]),
                "core_neg_gam": int(r["core_neg_gam"]),
                "core_cal": int(r["core_cal"]),
                "train_sec": float(r["train_sec"]),
            })
        per_arm_bkt[arm] = bkts
        per_arm_arb[arm] = {
            ak: {
                "mean": float(np.mean(v)),
                "sd": float(np.std(v, ddof=1)),
                "min": int(np.min(v)),
                "max": int(np.max(v)),
            }
            for ak, v in arbs.items()
        }
        per_arm_seeds[arm] = srows

    u1_bucket_tests = {}
    for bk in buckets_names:
        a = np.array(per_arm_bkt["M3_corner_m"][bk])
        b = np.array(per_arm_bkt["M3_sech_m"][bk])
        c = np.array(per_arm_bkt["M3_rba_m"][bk])
        u1_bucket_tests[bk] = {
            "cv_base_mean": float(b.mean()), "cv_base_sd": float(b.std(ddof=1)),
            "cv_rba_mean": float(c.mean()), "cv_rba_sd": float(c.std(ddof=1)),
            "cv_corner_mean": float(a.mean()), "cv_corner_sd": float(a.std(ddof=1)),
            "diff_corner_minus_base_pp": float((a.mean() - b.mean()) * 100.0),
            "rel_reduction_pct": float((1.0 - a.mean() / b.mean()) * 100.0),
            "wins_corner_lt_base": int((a < b).sum()),
            "wilcoxon_p_corner_vs_base": float(stats.wilcoxon(a - b, method="exact").pvalue),
        }

    # Recompute all 6 core paired Wilcoxon + Holm-Bonferroni + paired t-tests
    raw6 = {}
    paired_t6 = {}
    for comp_name, arm_b in (("corner_vs_sech", "M3_sech_m"), ("corner_vs_rba", "M3_rba_m")):
        for mkey in ("gam", "cxv", "cvv"):
            va = np.array([r[mkey] for r in per_arm_seeds["M3_corner_m"]])
            vb = np.array([r[mkey] for r in per_arm_seeds[arm_b]])
            raw6[f"{comp_name}::{mkey}"] = float(stats.wilcoxon(va - vb, method="exact").pvalue)
            paired_t6[f"{comp_name}::{mkey}"] = float(stats.ttest_rel(va, vb).pvalue)
    holm6 = r2mod.holm_adjust(raw6)

    # Recompute Feller sweep & P1 Welch t-tests
    welch_tests = {}
    for grp, pref in (("P1_178", "p1"), ("F100", "feller_F100"), ("F150", "feller_F150")):
        sech = [pickle.load(open(f"runs/cs54539_revisions/jobs/{pref}_M3_sech_m_s{s}.pkl", "rb"))["buckets"]["overall"]["gam"]["rel_rmse"] for s in range(3)]
        cor = [pickle.load(open(f"runs/cs54539_revisions/jobs/{pref}_M3_corner_m_s{s}.pkl", "rb"))["buckets"]["overall"]["gam"]["rel_rmse"] for s in range(3)]
        t_val, p_val = stats.ttest_ind(cor, sech, equal_var=False)
        welch_tests[grp] = {
            "cv_base_mean": float(np.mean(sech)), "cv_base_sd": float(np.std(sech, ddof=1)),
            "cv_corner_mean": float(np.mean(cor)), "cv_corner_sd": float(np.std(cor, ddof=1)),
            "welch_t": float(t_val), "welch_p": float(p_val),
        }

    return {
        "u1_bucket_tests_n10": u1_bucket_tests,
        "admissibility_n10": per_arm_arb,
        "per_seed_n10": per_arm_seeds,
        "recomputed_holm6_raw": raw6,
        "recomputed_holm6_adj": holm6,
        "recomputed_paired_t6": paired_t6,
        "recomputed_welch_feller_p1": welch_tests,
    }


def audit_u4_param_offgrid():
    print("[2/3] Auditing U4a: CV-Param-7D arbitrary off-grid accuracy (20 OOS tuples x 50 pts = 1,000 pts)...", flush=True)
    torch.set_num_threads(6)
    pfn_param, box_h7 = dc.load_surrogate(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"))
    rng = np.random.default_rng(2026)
    h7_tuples = [
        (float(rng.uniform(0.5, 6.0)), float(rng.uniform(0.015, 0.14)), float(rng.uniform(0.15, 1.10)), float(rng.uniform(-0.90, -0.20)))
        for _ in range(20)
    ]
    rng_pts = np.random.default_rng(20261130)
    errs = {gk: [] for gk in GKEYS}
    lat_ms = []
    for tup in h7_tuples:
        kap, tht, xi, rho = tup
        taus = np.exp(rng_pts.uniform(np.log(0.02), np.log(2.0), size=50))
        vs = np.exp(rng_pts.uniform(np.log(0.005), np.log(0.16), size=50))
        zs = rng_pts.uniform(-3.0, 3.0, size=50)
        beta = (1.0 - np.exp(-kap * taus)) / kap
        w_exp = tht * (taus - beta) + vs * beta
        xs = zs * np.sqrt(w_exp)
        hp = cvpinn.Heston(kap, tht, xi, rho)
        pfn = cp8.bind_params(pfn_param, hp)
        t0 = time.perf_counter()
        pred = r1mod.eval_price_fn_points(pfn, xs, vs, taus)
        lat_ms.append((time.perf_counter() - t0) * 1e3)
        ref = r1mod.heston_eval_points(tup, xs, vs, taus)
        for gk in GKEYS:
            errs[gk].append(r1mod.rel_rmse(pred[gk], ref[gk]))
    summary = {
        gk: {
            "median": float(np.median(errs[gk])),
            "mean": float(np.mean(errs[gk])),
            "p90": float(np.percentile(errs[gk], 90)),
            "max": float(np.max(errs[gk])),
        }
        for gk in GKEYS
    }
    print(
        f"  [CV-Param-7D Off-Grid 1,000 pts] Price med={summary['c']['median']*100:.2f}%, "
        f"Gam med={summary['gam']['median']*100:.2f}% (mean={summary['gam']['mean']*100:.2f}%, P90={summary['gam']['p90']*100:.2f}%, max={summary['gam']['max']*100:.2f}%), "
        f"Vega med={summary['cv']['median']*100:.2f}%, 50-pt query={np.mean(lat_ms):.2f}ms",
        flush=True,
    )
    return {
        "n_tuples": 20,
        "pts_per_tuple": 50,
        "total_offgrid_pts": 1000,
        "mean_50pt_6out_query_ms": round(float(np.mean(lat_ms)), 3),
        "errors": summary,
    }


def audit_u4_chebyshev_controls():
    print("[3/3] Auditing U4b: Raw & BS-carrier-subtracted 4D Chebyshev (m=3, 4, 5) on exact training box...", flush=True)
    _, box_h7 = dc.load_surrogate(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"))
    train_bounds = [
        (float(box_h7.kappa_min), float(box_h7.kappa_max)),
        (float(box_h7.theta_min), float(box_h7.theta_max)),
        (float(box_h7.xi_min), float(box_h7.xi_max)),
        (float(box_h7.rho_min), float(box_h7.rho_max)),
    ]
    rng = np.random.default_rng(2026)
    h7_tuples, h7_refs, h7_bs = [], [], []
    for _ in range(20):
        tup = (float(rng.uniform(0.5, 6.0)), float(rng.uniform(0.015, 0.14)), float(rng.uniform(0.15, 1.10)), float(rng.uniform(-0.90, -0.20)))
        xg, rf = hgv.heston_eval_grid(tup)
        bs = _bs_carrier_6out_grid(xg, tup[0], tup[1])
        h7_tuples.append(tup)
        h7_refs.append(rf)
        h7_bs.append(bs)

    out = {"train_bounds": train_bounds}
    for m_nodes in (3, 4, 5):
        t0 = time.perf_counter()
        k_idx = np.arange(m_nodes)
        s_nodes = np.cos((2 * k_idx + 1) * math.pi / (2 * m_nodes))
        axes_vals = [0.5 * (lo + hi) + 0.5 * (hi - lo) * s_nodes for lo, hi in train_bounds]
        tasks = [
            ((i0, i1, i2, i3), axes_vals[0][i0], axes_vals[1][i1], axes_vals[2][i2], axes_vals[3][i3])
            for i0 in range(m_nodes)
            for i1 in range(m_nodes)
            for i2 in range(m_nodes)
            for i3 in range(m_nodes)
        ]
        tensor_raw = np.zeros((m_nodes, m_nodes, m_nodes, m_nodes, 6, 7, 5, 25), dtype=np.float64)
        tensor_res = np.zeros_like(tensor_raw)
        sum_solve_sec = 0.0
        from concurrent.futures import ThreadPoolExecutor
        def _consume(results_iter):
            nonlocal sum_solve_sec
            for (i0, i1, i2, i3), xg, raw_g, kp, th, dt in results_iter:
                bs = _bs_carrier_6out_grid(xg, kp, th)
                res_g = raw_g - np.stack([bs[gk] for gk in GKEYS], axis=0)
                tensor_raw[i0, i1, i2, i3] = raw_g
                tensor_res[i0, i1, i2, i3] = res_g
                sum_solve_sec += dt
        try:
            with ProcessPoolExecutor(max_workers=6) as ex:
                _consume(ex.map(_solve_one_fourier, tasks, chunksize=4))
        except PermissionError:
            with ThreadPoolExecutor(max_workers=6) as ex:
                _consume(ex.map(_solve_one_fourier, tasks))
        wall_6w_sec = time.perf_counter() - t0

        # Score RAW and CARRIER-SUBTRACTED on the exact same 20 OOS tuples
        for mode, tens in (("raw", tensor_raw), ("cv_carrier", tensor_res)):
            errs = {gk: [] for gk in GKEYS}
            t_q0 = time.perf_counter()
            for idx_t, vals in enumerate(h7_tuples):
                ws = [_lagrange_w(s_nodes, 2.0 * (val - lo) / (hi - lo) - 1.0) for val, (lo, hi) in zip(vals, train_bounds)]
                pred_6 = np.einsum("a,b,c,d,abcdgijk->gijk", ws[0], ws[1], ws[2], ws[3], tens)
                ref_i = h7_refs[idx_t]
                bs_i = h7_bs[idx_t]
                for gi, gk in enumerate(GKEYS):
                    p_g = pred_6[gi] + (bs_i[gk] if mode == "cv_carrier" else 0.0)
                    errs[gk].append(r1mod.rel_rmse(p_g, ref_i[gk]))
            q_ms = (time.perf_counter() - t_q0) * 1e3 / 20.0
            summary = {
                gk: {
                    "median": float(np.median(errs[gk])),
                    "mean": float(np.mean(errs[gk])),
                    "p90": float(np.percentile(errs[gk], 90)),
                    "max": float(np.max(errs[gk])),
                }
                for gk in GKEYS
            }
            out[f"M{m_nodes}_{mode}"] = {
                "m_nodes": m_nodes,
                "mode": mode,
                "n_solves": int(m_nodes ** 4),
                "build_wall_6workers_sec": round(wall_6w_sec, 2),
                "sum_1thread_solve_sec": round(sum_solve_sec, 2),
                "query_875pt_6out_ms": round(q_ms, 3),
                "errors": summary,
            }
            c_m = summary["c"]["median"] * 100
            g_m = summary["gam"]["median"] * 100
            g_p90 = summary["gam"]["p90"] * 100
            g_max = summary["gam"]["max"] * 100
            v_m = summary["cv"]["median"] * 100
            print(
                f"  [4D Cheb m={m_nodes} {mode:<10s}] wall6w={wall_6w_sec:.1f}s (1thr_sum={sum_solve_sec:.1f}s), "
                f"q={q_ms:.2f}ms | Price={c_m:.2f}%, Vega={v_m:.2f}%, Gam={g_m:.2f}% (P90={g_p90:.2f}%, max={g_max:.2f}%)",
                flush=True,
            )
    return out


def main():
    t0 = time.perf_counter()
    res = {
        "u1_u3_u6_stats": audit_u1_u3_u6_stats(),
        "u4_param_offgrid": audit_u4_param_offgrid(),
        "u4_chebyshev_controls": audit_u4_chebyshev_controls(),
    }
    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[DONE] Saved Round-3 diagnostics -> {OUT_JSON} in {res['elapsed_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
