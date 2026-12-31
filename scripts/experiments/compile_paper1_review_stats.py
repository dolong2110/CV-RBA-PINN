"""compile_paper1_review_stats.py — Lossless forensic aggregator for Paper 1 review upgrades.

Combines:
  - runs/paper1_jcp_pde_report.json
  - runs/cs54539_revision_report.json
  - runs/cs54539_revision_r2.json
  - runs/cs54539_revision_r3.json
  - runs/paper1_review_audit_fast.json
  - runs/paper1_review_experiments_report.json (+ per-job pickles & checkpoints)
  - runs/cs54539_revisions/jobs/n10_*.pkl (exact seeds 3-9 all-Greek fresh suites)
  - runs/paper1_extra/matched_*_seed0.pt (exact Seed 0 fresh suites & extended val)
  - runs/m3/checkpoints/M3_sech_80_P2_seed{0,1,2}.pt & runs/paper1_corner_upgrades/checkpoints/*

Outputs: runs/paper1_review_compiled_tables.json (verified single source of truth for Tables 5, 6, 8, 11, 13 & Figs 1-6).
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
from scipy.stats import wilcoxon, ttest_rel
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_m3 as m3
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s
import run_paper1_review_experiments as rpe

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)


def mean_sd(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {
        "n": len(vals),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if len(vals) > 1 else 0.0,
        "median": float(q50),
        "iqr": [float(q25), float(q75)],
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "vals": [float(x) for x in a],
    }


def paired_test(a_vals: list[float], b_vals: list[float]) -> dict:
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diff = a - b
    wins = int(np.sum(a < b))
    res = {
        "n": len(diff),
        "mean_diff": float(np.mean(diff)),
        "wins_a_lt_b": wins,
    }
    if len(diff) >= 2:
        t_stat, p_t = ttest_rel(a, b)
        res["paired_t"] = float(t_stat)
        res["paired_t_p"] = float(p_t)
    if len(diff) >= 5:
        w_stat, p_w = wilcoxon(diff, alternative="two-sided", method="exact")
        res["wilcoxon_stat"] = float(w_stat)
        res["wilcoxon_p"] = float(p_w)
    return res


def load_matched_ckpt_price_fn(ckpt_path: Path, arm: str):
    dom = cvpinn.Domain(v_max=0.5)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    w0 = sd["net.0.weight"] if "net.0.weight" in sd else sd["layers.0.weight"]
    n_in = int(w0.shape[1])
    width = int(w0.shape[0])
    net = m3.FlexMlp(n_in, width=width, depth=4, act="tanh")
    net.load_state_dict(sd)
    net.eval()

    def u(x, v, tau):
        feats = t2.smooth_features(x, v, tau, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
        if arm in ("M3_corner_m", "M3_cor_full", "M3_corner_full_80"):
            feats.append(torch.tanh(v / (P2.kappa * P2.theta * tau + 1e-4)))
        elif arm == "M3_share_m":
            be = cvpinn.beta(tau, P2)
            w_raw = cvpinn.total_variance(v, tau, P2, "expected")
            feats.append(2.0 * (v * be) / torch.clamp(w_raw, min=1e-30) - 1.0)
        w_raw = cvpinn.total_variance(v, tau, P2, "expected")
        z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
        env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
        return tau * env * net(feats)

    return cvpinn.make_price(u, P2, "expected")


def main():
    p1 = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    rev = json.loads((ROOT / "runs/cs54539_revision_report.json").read_text())
    rev3 = json.loads((ROOT / "runs/cs54539_revision_r3.json").read_text())
    fast = json.loads((ROOT / "runs/paper1_review_audit_fast.json").read_text())
    exp = json.loads((ROOT / "runs/paper1_review_experiments_report.json").read_text())

    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in GKEYS}
    with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
        suites = pickle.load(f)

    # 1. Verify Seed 0 matched checkpoints on fresh suites + extended val + upper bound c <= e^x + 1e-6
    seed0_fresh = {}
    seed0_extval = {}
    upper_bound_audit = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        ck = ROOT / f"runs/paper1_extra/matched_{arm}_seed0.pt"
        pfn = load_matched_ckpt_price_fn(ck, arm)
        pred = p1s.evaluate_all_greeks_and_theta(pfn, xg)
        seed0_extval[arm] = rpe.extended_val_scores(pred, ref_p2)
        seed0_fresh[arm] = rpe.score_fresh_extended(pfn, suites)
        upper_viol = int(np.sum(pred["c"] > np.exp(xg) + 1e-6))
        upper_bound_audit[f"{arm}_s0"] = upper_viol

    # Also check full-budget CV-Full & CV-Full+Corner checkpoints on 450 strictly new corner pts, 35-slice macro, & c <= e^x
    full_budget_ext = {}
    for tag, arm_name, ck_pat in [
        ("CV-Full", "M3_sech_80", "runs/m3/checkpoints/M3_sech_80_P2_seed{s}.pt"),
        ("CV-Full+Corner", "M3_corner_full_80", "runs/paper1_corner_upgrades/checkpoints/M3_corner_full_80_P2_seed{s}.pt"),
    ]:
        recs = []
        for s in (0, 1, 2):
            ck = ROOT / ck_pat.format(s=s)
            pfn = load_matched_ckpt_price_fn(ck, arm_name)
            pred = p1s.evaluate_all_greeks_and_theta(pfn, xg)
            ev = rpe.extended_val_scores(pred, ref_p2)
            fr = rpe.score_fresh_extended(pfn, suites)
            upper_bound_audit[f"{tag}_s{s}"] = int(np.sum(pred["c"] > np.exp(xg) + 1e-6))
            recs.append({"seed": s, "ext_val": ev, "fresh": fr})
        full_budget_ext[tag] = {
            "macro35_gam": mean_sd([r["ext_val"]["macro_35slice"]["gam"] * 100 for r in recs]),
            "fresh_offgrid": {k: mean_sd([r["fresh"]["offgrid"][k] * 100 for r in recs]) for k in GKEYS},
            "fresh_fixed": {k: mean_sd([r["fresh"]["fixed_strike"][k] * 100 for r in recs]) for k in GKEYS},
            "fresh_corner": {k: mean_sd([r["fresh"]["corner"][k] * 100 for r in recs]) for k in GKEYS},
            "corner_new450_gam": mean_sd([r["fresh"]["corner"]["gam_strictly_new_450"] * 100 for r in recs]),
            "corner_v0_gam": mean_sd([r["fresh"]["corner"]["gam_v0"] * 100 for r in recs]),
            "corner_v0_t0005_gam": mean_sd([r["fresh"]["corner"]["gam_v0_tau0005"] * 100 for r in recs]),
            "corner_zeta_bins": {
                bk: mean_sd([r["fresh"]["corner"]["zeta_bins"][bk] * 100 for r in recs])
                for bk in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")
            },
        }

    # Check u=0 carrier on fresh suites (incl. 450 strictly new pts, v0, zeta bins, 35-slice macro)
    pfn_u0 = lambda x, v, tau: cvpinn.bs_call(x, cvpinn.total_variance(v, tau, P2, "expected"))
    pred_u0 = p1s.evaluate_all_greeks_and_theta(pfn_u0, xg)
    u0_p2_ext = {
        "ext_val": rpe.extended_val_scores(pred_u0, ref_p2),
        "fresh": rpe.score_fresh_extended(pfn_u0, suites),
    }

    # 2. Assemble COMPLETE n=10 (seeds 0-9) per-seed table + fresh suites for CV-Base, CV+RBA, CV+Corner
    sh_orig = p1["stage2"]["matched_shootout"]
    n10_per_seed = {}
    n10_fresh_summary = {}
    n7_fresh_summary = {}

    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        per_s = []
        # Seeds 0-2 from stage2 (validation + arb) + fresh suites from seed0_fresh & g1 jobs!
        for s in (0, 1, 2):
            rec0 = sh_orig[arm]["seeds"][s]
            if s == 0:
                fr = seed0_fresh[arm]
                ev = seed0_extval[arm]
                new450 = fr["corner"]["gam_strictly_new_450"] * 100.0
                v0_t005 = fr["corner"]["gam_v0_tau0005"] * 100.0
                zb = {
                    "v0": fr["corner"]["zeta_bins"]["v0"] * 100.0,
                    "0_to_05": fr["corner"]["zeta_bins"]["0_to_05"] * 100.0,
                    "05_to_2": fr["corner"]["zeta_bins"]["05_to_2"] * 100.0,
                    "2_to_10": fr["corner"]["zeta_bins"]["2_to_10"] * 100.0,
                    "ge_10": fr["corner"]["zeta_bins"]["ge_10"] * 100.0,
                }
            else:
                jp = pickle.load(open(ROOT / f"runs/paper1_review_experiments/jobs/g1_{arm}_s{s}.pkl", "rb"))
                # Verify close parity between rerun s1/s2 and original stage2!
                g_orig = rec0["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                g_new = jp["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                assert abs(g_orig - g_new) < 0.25, f"Mismatch on {arm} s{s}: orig={g_orig:.4f} vs new={g_new:.4f}!"
                fr = jp["fresh_suites"]
                ev = jp["extended_val"]
                new450 = fr["corner"]["gam_strictly_new_450"] * 100.0
                v0_t005 = fr["corner"]["gam_v0_tau0005"] * 100.0
                zb = {k: fr["corner"]["zeta_bins"][k] * 100.0 for k in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")}
            per_s.append({
                "seed": s,
                "val": {k: rec0["buckets"]["overall"][k]["rel_rmse"] * 100.0 for k in GKEYS},
                "core_neg_gam": int(rec0["arb"]["neg_gam_core_count"]),
                "core_cal_viol": int(rec0["arb"]["cal_viol_core_count"]),
                "train_sec": float(rec0["train_sec"]),
                "fresh_offgrid": {k: fr["offgrid"][k] * 100.0 for k in GKEYS},
                "fresh_fixed": {k: fr["fixed_strike"][k] * 100.0 for k in GKEYS},
                "fresh_corner": {k: fr["corner"][k] * 100.0 for k in GKEYS},
                "fresh_corner_zb": zb,
                "fresh_corner_new450_gam": new450,
                "fresh_corner_v0_t0005_gam": v0_t005,
                "macro35_gam": ev["macro_35slice"]["gam"] * 100.0,
            })

        # Seeds 3-9 from runs/cs54539_revisions/jobs/n10_{arm}_s{s}.pkl
        for s in range(3, 10):
            jp = pickle.load(open(ROOT / f"runs/cs54539_revisions/jobs/n10_{arm}_s{s}.pkl", "rb"))
            fr = jp["fresh_suites"]
            zb_raw = fr["corner"]["zeta_bins"]
            zb = {
                "v0": zb_raw["v=0"]["gam"] * 100.0,
                "0_to_05": zb_raw["zeta_0_0.5"]["gam"] * 100.0,
                "05_to_2": zb_raw["zeta_0.5_2"]["gam"] * 100.0,
                "2_to_10": zb_raw["zeta_2_10"]["gam"] * 100.0,
                "ge_10": zb_raw["zeta_ge_10"]["gam"] * 100.0,
            }
            per_s.append({
                "seed": s,
                "val": {k: jp["buckets"]["overall"][k]["rel_rmse"] * 100.0 for k in GKEYS},
                "core_neg_gam": int(jp["arb"]["neg_gam_core_count"]),
                "core_cal_viol": int(jp["arb"]["cal_viol_core_count"]),
                "train_sec": float(jp["train_sec"]),
                "fresh_offgrid": {k: fr["offgrid"][k] * 100.0 for k in GKEYS},
                "fresh_fixed": {k: fr["fixed_strike"][k] * 100.0 for k in GKEYS},
                "fresh_corner": {k: fr["corner"][k] * 100.0 for k in GKEYS},
                "fresh_corner_zb": zb,
            })

        n10_per_seed[arm] = per_s

        def _agg_fresh(rows):
            return {
                "offgrid": {k: mean_sd([r["fresh_offgrid"][k] for r in rows]) for k in GKEYS},
                "fixed_strike": {k: mean_sd([r["fresh_fixed"][k] for r in rows]) for k in GKEYS},
                "corner": {k: mean_sd([r["fresh_corner"][k] for r in rows]) for k in GKEYS},
                "corner_zb": {bk: mean_sd([r["fresh_corner_zb"][bk] for r in rows]) for bk in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")},
            }

        n10_fresh_summary[arm] = _agg_fresh(per_s)
        n7_fresh_summary[arm] = _agg_fresh(per_s[3:])
        n10_fresh_summary[arm]["s02_new450_gam"] = mean_sd([r["fresh_corner_new450_gam"] for r in per_s[:3]])
        n10_fresh_summary[arm]["s02_v0_t0005_gam"] = mean_sd([r["fresh_corner_v0_t0005_gam"] for r in per_s[:3]])
        n10_fresh_summary[arm]["s02_macro35_gam"] = mean_sd([r["macro35_gam"] for r in per_s[:3]])

    # 3. Group 2 & Group 3 new arms summary (all 6 Greeks, arb, time, fresh suites, macro35, paired tests!)
    new_jobs_by_arm = {}
    for jrec in exp["all_jobs"]:
        new_jobs_by_arm.setdefault(jrec["arm"], []).append(jrec)

    new_arms_summary = {}
    for arm, jlist in sorted(new_jobs_by_arm.items()):
        jlist = sorted(jlist, key=lambda x: x["seed"])
        rec = {
            "n": len(jlist),
            "seeds": [x["seed"] for x in jlist],
            "val": {k: mean_sd([x["buckets"]["overall"][k]["rel_rmse"] * 100.0 for x in jlist]) for k in GKEYS},
            "s_low_gam": mean_sd([x["buckets"]["short_low_var"]["gam"]["rel_rmse"] * 100.0 for x in jlist]),
            "s_mod_gam": mean_sd([x["buckets"]["short_mod_var"]["gam"]["rel_rmse"] * 100.0 for x in jlist]),
            "core_neg_gam": mean_sd([x["arb"]["neg_gam_core_count"] for x in jlist]),
            "core_cal_viol": mean_sd([x["arb"]["cal_viol_core_count"] for x in jlist]),
            "train_sec": mean_sd([x["train_sec"] for x in jlist]),
        }
        if "extended_val" in jlist[0]:
            rec["macro35_gam"] = mean_sd([x["extended_val"]["macro_35slice"]["gam"] * 100.0 for x in jlist])
            rec["slice_gam"] = {
                sn: mean_sd([x["extended_val"]["slice_gam"][sn] * 100.0 for x in jlist])
                for sn in jlist[0]["extended_val"]["slice_gam"]
            }
            rec["val_zeta_bins"] = {
                bk: mean_sd([x["extended_val"]["val_zeta_bins"][bk]["gam"] * 100.0 for x in jlist])
                for bk in jlist[0]["extended_val"]["val_zeta_bins"]
            }
        if "fresh_suites" in jlist[0]:
            rec["fresh_offgrid_gam"] = mean_sd([x["fresh_suites"]["offgrid"]["gam"] * 100.0 for x in jlist])
            rec["fresh_fixed_gam"] = mean_sd([x["fresh_suites"]["fixed_strike"]["gam"] * 100.0 for x in jlist])
            rec["fresh_corner_gam"] = mean_sd([x["fresh_suites"]["corner"]["gam"] * 100.0 for x in jlist])
            rec["fresh_corner_new450_gam"] = mean_sd([x["fresh_suites"]["corner"]["gam_strictly_new_450"] * 100.0 for x in jlist])
            rec["fresh_corner_v0_gam"] = mean_sd([x["fresh_suites"]["corner"]["gam_v0"] * 100.0 for x in jlist])
            rec["fresh_corner_v0_t0005_gam"] = mean_sd([x["fresh_suites"]["corner"]["gam_v0_tau0005"] * 100.0 for x in jlist])
            rec["fresh_corner_zb"] = {
                bk: mean_sd([x["fresh_suites"]["corner"]["zeta_bins"][bk] * 100.0 for x in jlist])
                for bk in ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")
            }
        new_arms_summary[arm] = rec

    # Paired comparisons for CV+Share (n=5, seeds 0-4) and c=0.1, c=10 (n=3, seeds 0-2)
    mech_paired_tests = {}
    if "M3_share_m" in new_arms_summary:
        sh_g = new_arms_summary["M3_share_m"]["val"]["gam"]["vals"]
        base_5 = [r["val"]["gam"] for r in n10_per_seed["M3_sech_m"][:5]]
        cor_5 = [r["val"]["gam"] for r in n10_per_seed["M3_corner_m"][:5]]
        mech_paired_tests["share_vs_base_n5_gam"] = paired_test(sh_g, base_5)
        mech_paired_tests["share_vs_corner_n5_gam"] = paired_test(sh_g, cor_5)
        mech_paired_tests["share_vs_base_n5_vanna"] = paired_test(
            new_arms_summary["M3_share_m"]["val"]["cxv"]["vals"],
            [r["val"]["cxv"] for r in n10_per_seed["M3_sech_m"][:5]],
        )
        mech_paired_tests["share_vs_base_n5_volga"] = paired_test(
            new_arms_summary["M3_share_m"]["val"]["cvv"]["vals"],
            [r["val"]["cvv"] for r in n10_per_seed["M3_sech_m"][:5]],
        )
    for ctag in ("M3_corner_c01", "M3_corner_c10"):
        if ctag in new_arms_summary:
            cg = new_arms_summary[ctag]["val"]["gam"]["vals"]
            base_3 = [r["val"]["gam"] for r in n10_per_seed["M3_sech_m"][:3]]
            cor_3 = [r["val"]["gam"] for r in n10_per_seed["M3_corner_m"][:3]]
            mech_paired_tests[f"{ctag}_vs_base_n3_gam"] = paired_test(cg, base_3)
            mech_paired_tests[f"{ctag}_vs_corner_n3_gam"] = paired_test(cg, cor_3)

    # 4. Complete Table 5 cx (Delta) for ALL existing arms + Table 11 complete SLV & Bates stats (incl. B0_slv_gen n=3 & L0=1.25)
    t5_existing = {}
    for arm_k, rec_d in list(sh_orig.items()) + list(rev["phase2"]["ablations"].items()):
        if "overall_mean" in rec_d and "cx" in rec_d["overall_mean"]:
            t5_existing[arm_k] = {
                k: {"mean": rec_d["overall_mean"][k] * 100.0, "sd": rec_d["overall_sd"][k] * 100.0}
                for k in GKEYS
            }

    # Combine B0_slv_gen seeds 0-1 (from stage4 gen_slv) + seed 2 (from g4_B0_slv_gen_s2)
    b0_sg_old = p1["stage4"]["gen_slv"]["B0_slv_gen"]["seeds"]
    b0_sg_s2 = [x for x in exp["all_jobs"] if x["arm"] == "B0_slv_gen"][0]
    b0_sg_all3 = b0_sg_old + [b0_sg_s2]
    b0_slv_gen_n3 = {
        k: mean_sd([r["buckets"]["overall"][k]["rel_rmse"] * 100.0 for r in b0_sg_all3])
        for k in GKEYS
    }
    b0_slv_gen_n3["s_low_gam"] = mean_sd([r["buckets"]["short_low_var"]["gam"]["rel_rmse"] * 100.0 for r in b0_sg_all3])
    b0_slv_gen_n3["s_mod_gam"] = mean_sd([r["buckets"]["short_mod_var"]["gam"]["rel_rmse"] * 100.0 for r in b0_sg_all3])

    # Unrounded SLV & Bates price ratios + SLV+Corner vs SLV paired win counts
    b0_slv = p1["stage1"]["audited"]["SLV::B0_slv"]
    cv_slv = p1["stage1"]["audited"]["SLV::M3_slv"]
    cv_slv_cor_seeds = [
        json.loads((ROOT / f"runs/paper1_corner_upgrades/M3_slv_corner_SLV_seed{s}.json").read_text())
        for s in (0, 1, 2)
    ]
    slv_paired = {}
    for k in GKEYS:
        a_v = [r["metrics"]["overall"][k]["rel_rmse"] * 100.0 for r in cv_slv_cor_seeds]
        b_v = [r["buckets"]["overall"][k]["rel_rmse"] * 100.0 for r in cv_slv["seeds"]]
        slv_paired[k] = paired_test(a_v, b_v)
    slv_bates_ratios = {
        "slv_b0_over_cv_price_ratio": b0_slv["overall_mean"]["c"] / cv_slv["overall_mean"]["c"],
        "slv_b0_price_pct": b0_slv["overall_mean"]["c"] * 100.0,
        "cv_slv_price_pct": cv_slv["overall_mean"]["c"] * 100.0,
        "cv_slv_cor_price_pct": float(np.mean([r["metrics"]["overall"]["c"]["rel_rmse"] * 100.0 for r in cv_slv_cor_seeds])),
        "bates_b0_over_cv_price_ratio": p1["stage3"]["B0_bates_3seed"]["overall_mean"]["c"] / p1["stage1"]["audited"]["BATES::M3_bates"]["overall_mean"]["c"],
        "cv_slv_paired_corner_vs_base": slv_paired,
        "cv_slv_cor_full": {
            k: mean_sd([r["metrics"]["overall"][k]["rel_rmse"] * 100.0 for r in cv_slv_cor_seeds])
            for k in GKEYS
        },
        "cv_slv_full": {
            k: {"mean": cv_slv["overall_mean"][k] * 100.0, "sd": cv_slv["overall_sd"][k] * 100.0}
            for k in GKEYS
        },
        "cv_slv_gen_full": {
            k: {"mean": p1["stage4"]["gen_slv"]["M3_slv_gen"]["overall_mean"][k] * 100.0, "sd": p1["stage4"]["gen_slv"]["M3_slv_gen"]["overall_sd"][k] * 100.0}
            for k in GKEYS
        },
        "b0_slv_gen_n3": b0_slv_gen_n3,
        "l0125_u0": exp["gen_slv_l0125_u0"],
        "l0100_u0": exp["gen_slv_l0100_u0"],
        "l0125_matched_vs_unmatched_paired_gam": paired_test(
            new_arms_summary["CV_SLV_L0125_matched"]["val"]["gam"]["vals"],
            new_arms_summary["CV_SLV_L0125_unmatched"]["val"]["gam"]["vals"],
        ),
        "cv_bates_full": {
            k: {
                "mean": p1["stage1"]["audited"]["BATES::M3_bates"]["overall_mean"][k] * 100.0,
                "sd": p1["stage1"]["audited"]["BATES::M3_bates"]["overall_sd"][k] * 100.0,
            }
            for k in GKEYS
        },
        "bates_quad_full": {
            qk: {
                k: {
                    "mean": p1["stage4"]["bates_quad_trained"][qk]["overall_mean"][k] * 100.0,
                    "sd": p1["stage4"]["bates_quad_trained"][qk]["overall_sd"][k] * 100.0,
                }
                for k in GKEYS
            }
            for qk in ("gh16", "gh32", "split_gl32")
        },
    }

    # Exact Seed 6 vs Seed 7 diff (CV+Corner - CV+RBA) unrounded
    s6_diff = n10_per_seed["M3_corner_m"][6]["val"]["gam"] - n10_per_seed["M3_rba_m"][6]["val"]["gam"]
    s7_diff = n10_per_seed["M3_corner_m"][7]["val"]["gam"] - n10_per_seed["M3_rba_m"][7]["val"]["gam"]

    compiled = {
        "upper_bound_c_le_exp_x_violations": upper_bound_audit,
        "u0_p2_extended": u0_p2_ext,
        "full_budget_extended": full_budget_ext,
        "n10_per_seed": n10_per_seed,
        "n10_fresh_summary": n10_fresh_summary,
        "n7_fresh_summary": n7_fresh_summary,
        "n10_fresh_paired_tests": {
            "corner_vs_base_n10_offgrid_gam": paired_test(
                [r["fresh_offgrid"]["gam"] for r in n10_per_seed["M3_corner_m"]],
                [r["fresh_offgrid"]["gam"] for r in n10_per_seed["M3_sech_m"]],
            ),
            "corner_vs_base_n10_fixed_gam": paired_test(
                [r["fresh_fixed"]["gam"] for r in n10_per_seed["M3_corner_m"]],
                [r["fresh_fixed"]["gam"] for r in n10_per_seed["M3_sech_m"]],
            ),
            "corner_vs_base_n10_corner_gam": paired_test(
                [r["fresh_corner"]["gam"] for r in n10_per_seed["M3_corner_m"]],
                [r["fresh_corner"]["gam"] for r in n10_per_seed["M3_sech_m"]],
            ),
            "corner_vs_rba_n10_offgrid_gam": paired_test(
                [r["fresh_offgrid"]["gam"] for r in n10_per_seed["M3_corner_m"]],
                [r["fresh_offgrid"]["gam"] for r in n10_per_seed["M3_rba_m"]],
            ),
            "seed6_vs_seed7_cor_minus_rba": {"s6": s6_diff, "s7": s7_diff, "abs_gap": abs(abs(s6_diff) - abs(s7_diff))},
        },
        "new_arms_summary": new_arms_summary,
        "mech_paired_tests": mech_paired_tests,
        "t5_existing_all_greeks": t5_existing,
        "slv_bates_compiled": slv_bates_ratios,
    }

    out_path = ROOT / "runs/paper1_review_compiled_tables.json"
    out_path.write_text(json.dumps(compiled, indent=2))
    print(f"[PASS] Wrote {out_path}")

    # Print crisp human-readable verification digest
    print("\n=== GROUP 2 & 3 NEW ARMS (Table 5) ===")
    for arm in ("M1_noz_m", "B0_6in_m", "A0_smooth_6in_m", "M3_share_m", "M3_corner_c01", "M3_corner_c10"):
        if arm in new_arms_summary:
            r = new_arms_summary[arm]
            print(
                f"  {arm:18s} (n={r['n']}): c={r['val']['c']['mean']:.3f}% cx={r['val']['cx']['mean']:.2f}% "
                f"Gam={r['val']['gam']['mean']:.2f}±{r['val']['gam']['sd']:.2f}% "
                f"Vanna={r['val']['cxv']['mean']:.2f}±{r['val']['cxv']['sd']:.2f}% "
                f"Vega={r['val']['cv']['mean']:.2f}±{r['val']['cv']['sd']:.2f}% "
                f"Volga={r['val']['cvv']['mean']:.2f}±{r['val']['cvv']['sd']:.2f}% "
                f"Core={r['core_neg_gam']['mean']:.1f}/{r['core_cal_viol']['mean']:.1f} t={r['train_sec']['mean']:.0f}s"
            )
    print("\n=== FULL n=10 FRESH SUITES (Table 8) ===")
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        f10 = n10_fresh_summary[arm]
        print(
            f"  {arm:14s} (n=10): Off={f10['offgrid']['gam']['mean']:.2f}±{f10['offgrid']['gam']['sd']:.2f}% "
            f"FixK={f10['fixed_strike']['gam']['mean']:.2f}±{f10['fixed_strike']['gam']['sd']:.2f}% "
            f"Cor={f10['corner']['gam']['mean']:.2f}±{f10['corner']['gam']['sd']:.2f}% "
            f"v0={f10['corner_zb']['v0']['mean']:.2f}±{f10['corner_zb']['v0']['sd']:.2f}% "
            f"(0,.5)={f10['corner_zb']['0_to_05']['mean']:.2f}% [.5,2)={f10['corner_zb']['05_to_2']['mean']:.2f}% "
            f"[2,10)={f10['corner_zb']['2_to_10']['mean']:.2f}% >=10={f10['corner_zb']['ge_10']['mean']:.2f}%"
        )
    print("\n=== GROUP 4 TRUE L0(0)=1.25!=1 GEN-SLV & B0_slv_gen n=3 (Table 11) ===")
    for arm in ("CV_SLV_L0125_matched", "CV_SLV_L0125_unmatched"):
        if arm in new_arms_summary:
            r = new_arms_summary[arm]
            print(
                f"  {arm:24s} (n={r['n']}): c={r['val']['c']['mean']:.3f}% cx={r['val']['cx']['mean']:.2f}% "
                f"Gam={r['val']['gam']['mean']:.2f}±{r['val']['gam']['sd']:.2f}% "
                f"Vanna={r['val']['cxv']['mean']:.2f}±{r['val']['cxv']['sd']:.2f}% "
                f"Vega={r['val']['cv']['mean']:.2f}±{r['val']['cv']['sd']:.2f}% "
                f"Volga={r['val']['cvv']['mean']:.2f}±{r['val']['cvv']['sd']:.2f}% "
                f"s_low={r['s_low_gam']['mean']:.2f}% s_mod={r['s_mod_gam']['mean']:.2f}%"
            )
    print(f"  B0_slv_gen (n=3): Gam={b0_slv_gen_n3['gam']['mean']:.2f}±{b0_slv_gen_n3['gam']['sd']:.2f}% Vanna={b0_slv_gen_n3['cxv']['mean']:.2f}±{b0_slv_gen_n3['cxv']['sd']:.2f}%")
    print(f"  SLV unrounded price ratio B0/CV = {slv_bates_ratios['slv_b0_over_cv_price_ratio']:.2f}x | Bates B0/CV = {slv_bates_ratios['bates_b0_over_cv_price_ratio']:.2f}x")
    print(f"  Upper-bound violations c > e^x + 1e-6: {upper_bound_audit}")


if __name__ == "__main__":
    main()
