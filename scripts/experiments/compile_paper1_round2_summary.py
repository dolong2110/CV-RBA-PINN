"""compile_paper1_round2_summary.py — Lossless frozen aggregator for all Paper 1 Round-2 runs.

Aggregates:
  1. Full n=10 CV+Share (seeds 0-4 from review_experiments + seeds 5-9 from round2_experiments)
  2. eta mechanism controls (CV+Corner-NoEps & CV+Corner-HalfDenom, seeds 0-4, n=5)
  3. Full-budget CV-Full+Share (seeds 0-2, n=3): all 6 Greeks, fresh suites, 450-pt new corner,
     extreme (v=0, tau=0.005), 35-slice macro-avg, all 5 zeta-bins, high-v probe (v in {0.20..0.48}),
     full no-arbitrage admissibility + P99 + Delta-OOB max, and Seed-0 trained NTK (M=256).
  4. All 5 isolated 6-thread single-seed timings (zero contention).

Outputs: runs/paper1_round2_summary.json
"""
from __future__ import annotations

import json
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
from scipy import stats
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)

import cvpinn
import cvpinn_m3 as m3
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s
import run_paper1_round2_training as r2t

GKEYS = ("c", "cx", "gam", "cxv", "cv", "cvv")
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)


def ms(vals):
    a = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {
        "n": len(vals),
        "mean": round(float(np.mean(a)), 4),
        "sd": round(float(np.std(a, ddof=1)), 4) if len(vals) > 1 else 0.0,
        "median": round(float(q50), 4),
        "q1_q3": [round(float(q25), 4), round(float(q75), 4)],
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
        "vals": [round(float(x), 4) for x in a],
    }


def load_full_share_pfn(seed: int):
    dom = cvpinn.Domain(v_max=0.5)
    ck = torch.load(ROOT / f"runs/paper1_round2_experiments/checkpoints/r2_full_share_s{seed}.pt",
                    map_location="cpu", weights_only=False)
    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
    net.load_state_dict(ck["state_dict"])
    net.eval()
    u = r2t._make_u_variant(net, "share", P2, dom, sech_alpha=0.35)
    return net, u, cvpinn.make_price(u, P2, "expected")


def main() -> None:
    out = {}

    # 1. Isolated 6-thread timings
    iso = {}
    for key in ("r2_iso6_cv_base_s0", "r2_iso6_cv_share_s0", "r2_iso6_cv_full_s0", "r2_iso6_cv_slv_s0", "r2_iso6_cv_bates_s0"):
        o = pickle.load(open(ROOT / f"runs/paper1_round2_experiments/jobs/{key}.pkl", "rb"))
        iso[key] = {
            "arm": o["arm"],
            "threads": o["threads"],
            "adam_sec": o["adam_sec"],
            "train_sec": o["train_sec"],
            "lbfgs_evals": o["lbfgs_evals"],
            "val_gam_pct": round(o["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0, 3),
            "corner_gam_pct": round(o["fresh_suites"]["corner"]["gam"] * 100.0, 3) if "fresh_suites" in o else None,
        }
    out["isolated_6thread_timings"] = iso

    # 2. Full-budget CV-Full+Share (n=3, seeds 0-2)
    fs_objs = [pickle.load(open(ROOT / f"runs/paper1_round2_experiments/jobs/r2_full_share_s{s}.pkl", "rb")) for s in range(3)]
    fs = {
        "n": 3,
        "val": {k: ms([o["buckets"]["overall"][k]["rel_rmse"] * 100.0 for o in fs_objs]) for k in GKEYS},
        "s_low_gam": ms([o["buckets"]["short_low_var"]["gam"]["rel_rmse"] * 100.0 for o in fs_objs]),
        "s_mod_gam": ms([o["buckets"]["short_mod_var"]["gam"]["rel_rmse"] * 100.0 for o in fs_objs]),
        "macro35_gam": ms([o["extended_val"]["macro_35slice"]["gam"] * 100.0 for o in fs_objs]),
        "fresh_offgrid": {k: ms([o["fresh_suites"]["offgrid"][k] * 100.0 for o in fs_objs]) for k in GKEYS},
        "fresh_fixed": {k: ms([o["fresh_suites"]["fixed_strike"][k] * 100.0 for o in fs_objs]) for k in GKEYS},
        "fresh_corner": {k: ms([o["fresh_suites"]["corner"][k] * 100.0 for o in fs_objs]) for k in GKEYS},
        "corner_new450_gam": ms([o["fresh_suites"]["corner"]["gam_strictly_new_450"] * 100.0 for o in fs_objs]),
        "corner_v0_t0005_gam": ms([o["fresh_suites"]["corner"]["gam_v0_tau0005"] * 100.0 for o in fs_objs]),
        "corner_zeta_bins": {
            bk: ms([o["fresh_suites"]["corner"]["zeta_bins"][bk] * 100.0 for o in fs_objs])
            for bk in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")
        },
        "arb": {
            k: ms([o["arb"][k] for o in fs_objs])
            for k in ("neg_gam_core_count", "neg_gam_count", "min_gam", "min_gam_core",
                      "floor_viol_core_count", "floor_viol_count", "min_c_minus_payoff",
                      "delta_oob_count", "cal_viol_core_count", "cal_viol_count", "min_ctau")
        },
        "gam_linf": ms([o["buckets"]["overall"]["gam"]["max_abs"] for o in fs_objs]),
        "gam_p99": ms([o["dist"]["gam"]["p99_abs"] for o in fs_objs]),
        "lbfgs_evals": ms([o["lbfgs_evals"] for o in fs_objs]),
        "lbfgs_best_loss": [float(o["lbfgs_best_loss"]) for o in fs_objs],
        "train_sec_3w_2thr": ms([o["train_sec"] for o in fs_objs]),
    }

    # High-v probe (v in {0.20, 0.30, 0.40, 0.48}, 700 pts) + Delta-OOB max + upper bound c <= e^x + 1e-6
    taus_hv = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    vs_hv = np.array([0.20, 0.30, 0.40, 0.48])
    zs_hv = np.linspace(-3.0, 3.0, 25)
    xg_hv, ref_hv = hgv.heston_eval_grid(
        (P2.kappa, P2.theta, P2.xi, P2.rho), taus=taus_hv, vs=vs_hv, zs=zs_hv
    )

    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg_p2 = d_p2["x_grid"]

    hv_errs = {k: [] for k in GKEYS}
    upper_viols = []
    max_delta_oobs = []
    for s in range(3):
        net, u_fn, pfn = load_full_share_pfn(s)
        # Eval on high-v
        pred_hv = p1s.evaluate_all_greeks_and_theta(pfn, xg_hv, taus=taus_hv, vs=vs_hv)
        for k in GKEYS:
            rel = float(np.linalg.norm(pred_hv[k] - ref_hv[k]) / np.linalg.norm(ref_hv[k])) * 100.0
            hv_errs[k].append(rel)
        # Eval on P2 for upper bound & Delta-OOB max
        pred_p2 = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)
        upper_viols.append(int(np.sum(pred_p2["c"] > np.exp(xg_p2) + 1e-6)))
        delta = pred_p2["cx"] * np.exp(-xg_p2)
        oob = np.maximum(0.0, -delta) + np.maximum(0.0, delta - 1.0)
        max_delta_oobs.append(float(np.max(oob)))

    fs["high_v_probe"] = {k: ms(hv_errs[k]) for k in GKEYS}
    fs["upper_bound_viols"] = upper_viols
    fs["max_delta_oob"] = ms(max_delta_oobs)

    # Isolated 6-thread 875-pt 6-output inference latency for Seed-0 CV-Full+Share
    torch.set_num_threads(6)
    _, _, pfn0_t = load_full_share_pfn(0)
    for _ in range(3):
        p1s.evaluate_all_greeks_and_theta(pfn0_t, xg_p2)
    t_inf = []
    for _ in range(20):
        t0 = time.perf_counter()
        p1s.evaluate_all_greeks_and_theta(pfn0_t, xg_p2)
        t_inf.append((time.perf_counter() - t0) * 1e3)
    fs["infer_ms_875pt_6t"] = {
        "median_ms": round(float(np.median(t_inf)), 3),
        "iqr_ms": [round(float(np.percentile(t_inf, 25)), 3), round(float(np.percentile(t_inf, 75)), 3)],
    }
    torch.set_num_threads(4)

    # Seed-0 trained NTK for CV-Full+Share (M=256 over 5 exact paired batches matching Table 4!)
    dom = cvpinn.Domain(v_max=0.5)
    net0, u0, _ = load_full_share_pfn(0)
    c50s, c100s, srks, als, rmss = [], [], [], [], []
    params = [pr for pr in net0.parameters() if pr.requires_grad]
    for b_idx in range(5):
        gen = torch.Generator().manual_seed(1000 + 37 * b_idx + 256)
        x, v, tau = t2.sample_stratified_z(240, 16, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
        src = cvpinn.source(x, v, tau, P2, "expected").detach()
        rw = 1.0 / torch.sqrt(v + 0.02)
        rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
        r_t = rw * (cvpinn.operator(u0, x, v, tau, P2) - src)
        rmss.append(float(torch.sqrt(torch.mean(r_t.detach() ** 2)).item()))
        rows = []
        for i in range(256):
            gs = torch.autograd.grad(r_t[i], params, retain_graph=(i < 255), create_graph=False, allow_unused=True)
            rows.append(torch.cat([(torch.zeros_like(pr) if g is None else g).reshape(-1) for pr, g in zip(params, gs)]))
        J = torch.stack(rows, dim=0)
        G = (2.0 / 256.0) * (J @ J.T)
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0), min=1e-30)
        evecs = evecs.flip(1)
        e_np = evals.detach().cpu().numpy()
        c50s.append(float(e_np[0] / e_np[49]))
        c100s.append(float(e_np[0] / e_np[99]))
        srks.append(float(np.sum(e_np) / e_np[0]))
        t_v = (rw * src).detach().reshape(-1)
        tn2 = float(torch.sum(t_v ** 2).item()) + 1e-30
        proj2 = (evecs.T @ t_v).detach().cpu().numpy() ** 2
        als.append(float(np.sum(proj2[:50]) / tn2 * 100.0))
    fs["trained_ntk_s0_M256"] = {
        "res_rms_med": float(np.median(rmss)),
        "cond50": ms(c50s),
        "cond100": ms(c100s),
        "stable_rank_med": float(np.median(srks)),
        "align50_med": float(np.median(als)),
    }

    # Paired tests: CV-Full+Share vs CV-Full (n=3, seeds 0-2)
    full_jsons = [json.loads((ROOT / f"runs/m3/M3_sech_80_P2_seed{s}.json").read_text()) for s in range(3)]
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    paired_fs_vs_full = {}
    for k in GKEYS:
        a = fs["val"][k]["vals"]
        b = [j["metrics"]["overall"][k]["rel_rmse"] * 100.0 for j in full_jsons]
        diffs = [round(a[i] - b[i], 3) for i in range(3)]
        _, pt = stats.ttest_rel(a, b)
        paired_fs_vs_full[f"val_{k}"] = {"diffs": diffs, "mean_diff": round(float(np.mean(diffs)), 3), "wins": int(sum(d < 0 for d in diffs)), "paired_t_p": round(float(pt), 4)}
    for fk in ("fresh_offgrid", "fresh_fixed", "fresh_corner"):
        a = fs[fk]["gam"]["vals"]
        b = comp["full_budget_extended"]["CV-Full"][fk]["gam"]["vals"]
        diffs = [round(a[i] - b[i], 3) for i in range(3)]
        _, pt = stats.ttest_rel(a, b)
        paired_fs_vs_full[f"{fk}_gam"] = {"diffs": diffs, "mean_diff": round(float(np.mean(diffs)), 3), "wins": int(sum(d < 0 for d in diffs)), "paired_t_p": round(float(pt), 4)}
    fs["paired_vs_cv_full"] = paired_fs_vs_full
    out["cv_full_share_n3"] = fs

    # 3. Also store CV+Share n=10 & eta controls n=5 summaries for complete single-file provenance
    sh_objs = [pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g3_share_s{s}.pkl", "rb")) for s in range(5)] + \
              [pickle.load(open(ROOT / f"runs/paper1_round2_experiments/jobs/r2_share_s{s}.pkl", "rb")) for s in range(5, 10)]
    out["cv_share_n10"] = {
        "val": {k: ms([o["buckets"]["overall"][k]["rel_rmse"] * 100.0 for o in sh_objs]) for k in GKEYS},
        "fresh_offgrid_gam": ms([o["fresh_suites"]["offgrid"]["gam"] * 100.0 for o in sh_objs]),
        "fresh_fixed_gam": ms([o["fresh_suites"]["fixed_strike"]["gam"] * 100.0 for o in sh_objs]),
        "fresh_corner_gam": ms([o["fresh_suites"]["corner"]["gam"] * 100.0 for o in sh_objs]),
        "corner_v0_gam": ms([o["fresh_suites"]["corner"]["zeta_bins"]["v0"] * 100.0 for o in sh_objs]),
        "corner_new450_gam": ms([o["fresh_suites"]["corner"]["gam_strictly_new_450"] * 100.0 for o in sh_objs]),
        "corner_v0_t0005_gam": ms([o["fresh_suites"]["corner"]["gam_v0_tau0005"] * 100.0 for o in sh_objs]),
        "macro35_gam": ms([o["extended_val"]["macro_35slice"]["gam"] * 100.0 for o in sh_objs]),
        "lbfgs_evals": ms([o["lbfgs_evals"] for o in sh_objs]),
    }

    for tag, prefix in (("noeps_n5", "r2_noeps"), ("halfdenom_n5", "r2_halfdenom")):
        objs = [pickle.load(open(ROOT / f"runs/paper1_round2_experiments/jobs/{prefix}_s{s}.pkl", "rb")) for s in range(5)]
        out[tag] = {
            "val": {k: ms([o["buckets"]["overall"][k]["rel_rmse"] * 100.0 for o in objs]) for k in GKEYS},
            "fresh_corner_gam": ms([o["fresh_suites"]["corner"]["gam"] * 100.0 for o in objs]),
            "corner_v0_gam": ms([o["fresh_suites"]["corner"]["zeta_bins"]["v0"] * 100.0 for o in objs]),
            "lbfgs_evals": ms([o["lbfgs_evals"] for o in objs]),
        }

    out_path = ROOT / "runs/paper1_round2_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== CV-Full+Share (n=3, seeds 0-2) SUMMARY ===")
    for k in GKEYS:
        print(f"  val {k:3s}: {fs['val'][k]['mean']:.3f} +- {fs['val'][k]['sd']:.3f}%  vals={fs['val'][k]['vals']}")
    print(f"  s_low={fs['s_low_gam']['mean']:.2f}%, s_mod={fs['s_mod_gam']['mean']:.2f}%, macro35={fs['macro35_gam']['mean']:.2f}+-{fs['macro35_gam']['sd']:.2f}%")
    print(f"  Off={fs['fresh_offgrid']['gam']['mean']:.2f}+-{fs['fresh_offgrid']['gam']['sd']:.2f}% | Fix={fs['fresh_fixed']['gam']['mean']:.2f}+-{fs['fresh_fixed']['gam']['sd']:.2f}% | Cor={fs['fresh_corner']['gam']['mean']:.2f}+-{fs['fresh_corner']['gam']['sd']:.2f}%")
    print(f"  new450={fs['corner_new450_gam']['mean']:.2f}+-{fs['corner_new450_gam']['sd']:.2f}% | v0_t0005={fs['corner_v0_t0005_gam']['mean']:.2f}+-{fs['corner_v0_t0005_gam']['sd']:.2f}%")
    print("  zeta_bins:", {bk: f"{fs['corner_zeta_bins'][bk]['mean']:.2f}+-{fs['corner_zeta_bins'][bk]['sd']:.2f}" for bk in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")})
    print("  high_v:", {k: f"{fs['high_v_probe'][k]['mean']:.2f}+-{fs['high_v_probe'][k]['sd']:.2f}" for k in ("gam", "cxv", "cv", "cvv")})
    print("  arb:", {k: f"{fs['arb'][k]['mean']:.2f} (min={fs['arb'][k]['min']:.4f})" for k in ("neg_gam_core_count", "neg_gam_count", "min_gam", "floor_viol_core_count", "floor_viol_count", "delta_oob_count", "cal_viol_core_count", "cal_viol_count")})
    print(f"  linf={fs['gam_linf']['mean']:.2f}, p99={fs['gam_p99']['mean']:.3f}, upper_viols={fs['upper_bound_viols']}, max_delta_oob={fs['max_delta_oob']['vals']}")
    print("  trained NTK s0 M256:", fs["trained_ntk_s0_M256"])
    print("  paired vs CV-Full:", json.dumps(fs["paired_vs_cv_full"], indent=2))


if __name__ == "__main__":
    main()
