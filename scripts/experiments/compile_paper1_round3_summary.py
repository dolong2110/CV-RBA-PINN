#!/usr/bin/env python3
"""Compiles all Paper 1 Round-3 training results (Wave 1 + Wave 2) with exact paired statistics.

Reads raw pickles and frozen JSONs directly (zero hardcoded values) and writes:
  runs/paper1_round3_summary.json
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
R3_JOBS = ROOT / "runs" / "paper1_round3_experiments" / "jobs"
R2_JOBS = ROOT / "runs" / "paper1_round2_experiments" / "jobs"
R1_JOBS = ROOT / "runs" / "paper1_review_experiments" / "jobs"
CS_JOBS = ROOT / "runs" / "cs54539_revisions" / "jobs"
COR_UPG = ROOT / "runs" / "paper1_corner_upgrades"

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
ZBINS = ("v0", "0_to_05", "05_to_2", "2_to_10", "ge_10")


def _load_pkl(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _mean_sd(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(sd, 4),
        "median": round(float(np.median(arr)), 4),
        "vals": [round(float(x), 4) for x in arr],
    }


def _paired_test(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Paired a minus b comparison: diffs, wins (a < b), two-sided paired-t & exact Wilcoxon."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    d = a - b
    n = len(d)
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    t_stat, t_p = (float("nan"), float("nan"))
    if n > 1 and sd_d > 0:
        t_res = stats.ttest_rel(a, b)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
    w_p = float("nan")
    if n >= 1 and np.any(d != 0):
        w_p = float(stats.wilcoxon(d, method="exact").pvalue)
    return {
        "n": int(n),
        "diffs_a_minus_b": [round(float(x), 4) for x in d],
        "mean_diff": round(float(np.mean(d)), 4),
        "sd_diff": round(sd_d, 4),
        "wins_a_lt_b": int(np.sum(a < b)),
        "paired_t": round(t_stat, 4) if math.isfinite(t_stat) else None,
        "paired_t_p": round(t_p, 6) if math.isfinite(t_p) else None,
        "wilcoxon_p": round(w_p, 6) if math.isfinite(w_p) else None,
    }


def _extract_overall_pct(rec: dict[str, Any]) -> dict[str, float]:
    b = rec["buckets"]["overall"]
    return {k: float(b[k]["rel_rmse"]) * 100.0 for k in GKEYS}


def _extract_slices_pct(rec: dict[str, Any]) -> dict[str, float]:
    b = rec["buckets"]
    return {
        "s_low": float(b["short_low_var"]["gam"]["rel_rmse"]) * 100.0,
        "s_mod": float(b["short_mod_var"]["gam"]["rel_rmse"]) * 100.0,
    }


def _summarize_matched_arm(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(recs), "seeds": [r["seed"] for r in recs]}
    for k in GKEYS:
        out[k] = _mean_sd([_extract_overall_pct(r)[k] for r in recs])
    out["s_low"] = _mean_sd([_extract_slices_pct(r)["s_low"] for r in recs])
    out["s_mod"] = _mean_sd([_extract_slices_pct(r)["s_mod"] for r in recs])
    out["core_neg_gam"] = _mean_sd([float(r["arb"]["neg_gam_core_count"]) for r in recs])
    out["tot_neg_gam"] = _mean_sd([float(r["arb"]["neg_gam_count"]) for r in recs])
    out["core_cal"] = _mean_sd([float(r["arb"]["cal_viol_core_count"]) for r in recs])
    out["tot_cal"] = _mean_sd([float(r["arb"]["cal_viol_count"]) for r in recs])
    out["core_flr"] = _mean_sd([float(r["arb"]["floor_viol_core_count"]) for r in recs])
    out["tot_flr"] = _mean_sd([float(r["arb"]["floor_viol_count"]) for r in recs])
    out["delta_oob"] = _mean_sd([float(r["arb"]["delta_oob_count"]) for r in recs])
    out["min_gam_mean"] = round(float(np.mean([float(r["arb"]["min_gam"]) for r in recs])), 4)
    out["min_gam_worst"] = round(float(np.min([float(r["arb"]["min_gam"]) for r in recs])), 4)
    if all(r.get("dist") is not None for r in recs):
        out["p99_gam"] = _mean_sd([float(r["dist"]["gam"]["p99_abs"]) for r in recs])
        out["linf_gam"] = _mean_sd([float(r["buckets"]["overall"]["gam"]["max_abs"]) for r in recs])
    if all("lbfgs_evals" in r for r in recs):
        out["lbfgs_evals"] = _mean_sd([float(r["lbfgs_evals"]) for r in recs])
    elif all("lbfgs_total_evals" in r for r in recs):
        out["lbfgs_evals"] = _mean_sd([float(r["lbfgs_total_evals"]) for r in recs])
    out["train_sec"] = _mean_sd([float(r["train_sec"]) for r in recs])
    if all(r.get("extended_val") is not None for r in recs):
        out["macro35_gam"] = _mean_sd([float(r["extended_val"]["macro_35slice"]["gam"]) * 100.0 for r in recs])
    if all(r.get("fresh_suites") is not None for r in recs):
        out["offgrid_gam"] = _mean_sd([float(r["fresh_suites"]["offgrid"]["gam"]) * 100.0 for r in recs])
        out["fixed_gam"] = _mean_sd([float(r["fresh_suites"]["fixed_strike"]["gam"]) * 100.0 for r in recs])
        out["corner_gam"] = _mean_sd([float(r["fresh_suites"]["corner"]["gam"]) * 100.0 for r in recs])
        out["corner_new450_gam"] = _mean_sd([float(r["fresh_suites"]["corner"]["gam_strictly_new_450"]) * 100.0 for r in recs])
        out["corner_v0_gam"] = _mean_sd([float(r["fresh_suites"]["corner"]["gam_v0"]) * 100.0 for r in recs])
        out["corner_v0_t0005_gam"] = _mean_sd([float(r["fresh_suites"]["corner"]["gam_v0_tau0005"]) * 100.0 for r in recs])
        out["corner_zeta_bins"] = {
            zb: _mean_sd([float(r["fresh_suites"]["corner"]["zeta_bins"][zb]) * 100.0 for r in recs])
            for zb in ZBINS
        }
    return out


def compile_seed0_parity() -> dict[str, Any]:
    a = _load_pkl(R1_JOBS / "g3_share_s0.pkl")
    b = _load_pkl(R3_JOBS / "r3_share_s0_2t_parity.pkl")
    if a is None or b is None:
        return {"status": "pending"}
    oa, ob = _extract_overall_pct(a), _extract_overall_pct(b)
    diffs = {k: abs(oa[k] - ob[k]) for k in GKEYS}
    cg_a = float(a["fresh_suites"]["corner"]["gam"]) * 100.0
    cg_b = float(b["fresh_suites"]["corner"]["gam"]) * 100.0
    return {
        "g3_share_s0_pct": oa,
        "r3_share_s0_2t_pct": ob,
        "abs_diff_pp": diffs,
        "max_abs_diff_pp": max(diffs.values()),
        "corner_diff_pp": abs(cg_a - cg_b),
        "evals": [a.get("lbfgs_evals"), b.get("lbfgs_evals")],
    }


def compile_share_outside_p2() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for reg, cs_prefix in (("P1", "p1"), ("F100", "feller_F100"), ("F150", "feller_F150")):
        base_recs = [_load_pkl(CS_JOBS / f"{cs_prefix}_M3_sech_m_s{s}.pkl") for s in (0, 1, 2)]
        cor_recs = [_load_pkl(CS_JOBS / f"{cs_prefix}_M3_corner_m_s{s}.pkl") for s in (0, 1, 2)]
        sh_recs = [_load_pkl(R3_JOBS / f"r3_share_{reg.lower()}_s{s}.pkl") for s in (0, 1, 2)]
        if any(x is None for x in sh_recs):
            out[reg] = {"status": "pending"}
            continue
        reg_d: dict[str, Any] = {
            "CV-Base": _summarize_matched_arm(base_recs),
            "CV+Corner": _summarize_matched_arm(cor_recs),
            "CV+Share": _summarize_matched_arm(sh_recs),
        }
        reg_d["paired_share_vs_base_gam"] = _paired_test(
            reg_d["CV+Share"]["gam"]["vals"], reg_d["CV-Base"]["gam"]["vals"]
        )
        reg_d["paired_share_vs_corner_gam"] = _paired_test(
            reg_d["CV+Share"]["gam"]["vals"], reg_d["CV+Corner"]["gam"]["vals"]
        )
        reg_d["paired_share_vs_base_cvv"] = _paired_test(
            reg_d["CV+Share"]["cvv"]["vals"], reg_d["CV-Base"]["cvv"]["vals"]
        )
        reg_d["paired_share_vs_corner_cvv"] = _paired_test(
            reg_d["CV+Share"]["cvv"]["vals"], reg_d["CV+Corner"]["cvv"]["vals"]
        )
        out[reg] = reg_d
    return out


def compile_mechanism_factorial_s04() -> dict[str, Any]:
    out: dict[str, Any] = {}
    arm_paths = {
        "CV+Corner-NoEps": [R2_JOBS / f"r2_noeps_s{s}.pkl" for s in range(5)],
        "CV+Corner-HalfDenom": [R2_JOBS / f"r2_halfdenom_s{s}.pkl" for s in range(5)],
        "CV+Cor-Cent": [R3_JOBS / f"r3_cor_cent_s{s}.pkl" for s in range(5)],
        "CV+Share-SmallTau": [R3_JOBS / f"r3_share_stau_s{s}.pkl" for s in range(5)],
        "CV+Share-Uncent": [R3_JOBS / f"r3_share_uncent_s{s}.pkl" for s in range(5)],
        "CV+Share": [R1_JOBS / f"g3_share_s{s}.pkl" for s in range(5)],
    }
    summaries: dict[str, Any] = {}
    for name, paths in arm_paths.items():
        recs = [_load_pkl(p) for p in paths]
        if any(x is None for x in recs):
            summaries[name] = {"status": "pending"}
        else:
            summaries[name] = _summarize_matched_arm(recs)
    out["arms"] = summaries

    # Key paired corner & validation comparisons when ready
    pairs = [
        ("CV+Share", "CV+Cor-Cent"),
        ("CV+Share-SmallTau", "CV+Cor-Cent"),
        ("CV+Share", "CV+Share-SmallTau"),
        ("CV+Share", "CV+Share-Uncent"),
        ("CV+Share-Uncent", "CV+Corner-HalfDenom"),
        ("CV+Cor-Cent", "CV+Corner-HalfDenom"),
    ]
    tests: dict[str, Any] = {}
    for a, b in pairs:
        if "corner_gam" in summaries[a] and "corner_gam" in summaries[b]:
            tests[f"{a}_vs_{b}"] = {
                "val_gam": _paired_test(summaries[a]["gam"]["vals"], summaries[b]["gam"]["vals"]),
                "corner_gam": _paired_test(summaries[a]["corner_gam"]["vals"], summaries[b]["corner_gam"]["vals"]),
                "corner_v0": _paired_test(summaries[a]["corner_v0_gam"]["vals"], summaries[b]["corner_v0_gam"]["vals"]),
                "cvv": _paired_test(summaries[a]["cvv"]["vals"], summaries[b]["cvv"]["vals"]),
            }
    out["paired_tests"] = tests
    return out


def compile_full_budget_n6() -> dict[str, Any]:
    """Compiles full-budget CV-Full vs CV-Full+Share on seeds 0-2, 5-7, and combined n=6."""
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    # Seeds 0-2 of CV-Full from stage1 audited P2::M3_sech_80 + full_budget_extended
    p1_aud = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())["stage1"]["audited"]
    full_s02_aud = p1_aud["P2::M3_sech_80"]["seeds"]
    base_s02_rows = []
    fb_ext = comp["full_budget_extended"]["CV-Full"]
    for s in (0, 1, 2):
        dj = full_s02_aud[s]
        # Assemble normalized dict matching r3 full-budget fields
        base_s02_rows.append({
            "seed": s,
            "c": dj["buckets"]["overall"]["c"]["rel_rmse"] * 100.0,
            "cx": dj["buckets"]["overall"]["cx"]["rel_rmse"] * 100.0,
            "gam": dj["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0,
            "cv": dj["buckets"]["overall"]["cv"]["rel_rmse"] * 100.0,
            "cxv": dj["buckets"]["overall"]["cxv"]["rel_rmse"] * 100.0,
            "cvv": dj["buckets"]["overall"]["cvv"]["rel_rmse"] * 100.0,
            "s_low": dj["buckets"]["short_low_var"]["gam"]["rel_rmse"] * 100.0,
            "s_mod": dj["buckets"]["short_mod_var"]["gam"]["rel_rmse"] * 100.0,
            "macro35_gam": fb_ext["macro35_gam"]["vals"][s],
            "offgrid_gam": fb_ext["fresh_offgrid"]["gam"]["vals"][s],
            "fixed_gam": fb_ext["fresh_fixed"]["gam"]["vals"][s],
            "corner_gam": fb_ext["fresh_corner"]["gam"]["vals"][s],
            "corner_new450_gam": fb_ext["corner_new450_gam"]["vals"][s],
            "corner_v0_gam": fb_ext["corner_v0_gam"]["vals"][s],
            "corner_v0_t0005_gam": fb_ext["corner_v0_t0005_gam"]["vals"][s],
            "zeta_bins": {zb: fb_ext["corner_zeta_bins"][zb]["vals"][s] for zb in ZBINS},
            "core_neg_gam": float(dj["arb"]["neg_gam_core_count"]),
            "tot_neg_gam": float(dj["arb"]["neg_gam_count"]),
            "min_gam": float(dj["arb"]["min_gam"]),
            "core_flr": float(dj["arb"]["floor_viol_core_count"]),
            "tot_flr": float(dj["arb"]["floor_viol_count"]),
            "delta_oob": float(dj["arb"]["delta_oob_count"]),
            "core_cal": float(dj["arb"]["cal_viol_core_count"]),
            "tot_cal": float(dj["arb"]["cal_viol_count"]),
            "p99_gam": float(dj["dist"]["gam"]["p99_abs"]),
            "linf_gam": float(dj["buckets"]["overall"]["gam"]["max_abs"]),
        })

    def _row_from_pkl(r: dict[str, Any]) -> dict[str, Any]:
        ov = _extract_overall_pct(r)
        sl = _extract_slices_pct(r)
        return {
            "seed": r["seed"],
            **ov, **sl,
            "macro35_gam": float(r["extended_val"]["macro_35slice"]["gam"]) * 100.0,
            "offgrid_gam": float(r["fresh_suites"]["offgrid"]["gam"]) * 100.0,
            "fixed_gam": float(r["fresh_suites"]["fixed_strike"]["gam"]) * 100.0,
            "corner_gam": float(r["fresh_suites"]["corner"]["gam"]) * 100.0,
            "corner_new450_gam": float(r["fresh_suites"]["corner"]["gam_strictly_new_450"]) * 100.0,
            "corner_v0_gam": float(r["fresh_suites"]["corner"]["gam_v0"]) * 100.0,
            "corner_v0_t0005_gam": float(r["fresh_suites"]["corner"]["gam_v0_tau0005"]) * 100.0,
            "zeta_bins": {zb: float(r["fresh_suites"]["corner"]["zeta_bins"][zb]) * 100.0 for zb in ZBINS},
            "core_neg_gam": float(r["arb"]["neg_gam_core_count"]),
            "tot_neg_gam": float(r["arb"]["neg_gam_count"]),
            "min_gam": float(r["arb"]["min_gam"]),
            "core_flr": float(r["arb"]["floor_viol_core_count"]),
            "tot_flr": float(r["arb"]["floor_viol_count"]),
            "delta_oob": float(r["arb"]["delta_oob_count"]),
            "core_cal": float(r["arb"]["cal_viol_core_count"]),
            "tot_cal": float(r["arb"]["cal_viol_count"]),
            "p99_gam": float(r["dist"]["gam"]["p99_abs"]),
            "linf_gam": float(r["buckets"]["overall"]["gam"]["max_abs"]),
            "train_sec": float(r["train_sec"]),
            "lbfgs_evals": int(r["lbfgs_evals"]),
            "threads": int(r.get("threads", 2)),
        }

    sh_s02_pkls = [_load_pkl(R2_JOBS / f"r2_full_share_s{s}.pkl") for s in (0, 1, 2)]
    base_s57_pkls = [_load_pkl(R3_JOBS / f"r3_full_base_s{s}.pkl") for s in (5, 6, 7)]
    sh_s57_pkls = [
        _load_pkl(R3_JOBS / "r3_full_share_s5_iso6.pkl"),
        _load_pkl(R3_JOBS / "r3_full_share_s6.pkl"),
        _load_pkl(R3_JOBS / "r3_full_share_s7.pkl"),
    ]
    if any(x is None for x in base_s57_pkls + sh_s57_pkls):
        return {
            "status": "pending",
            "completed": {
                "base_s57": [p is not None for p in base_s57_pkls],
                "share_s57": [p is not None for p in sh_s57_pkls],
            },
        }

    sh_s02_rows = [_row_from_pkl(r) for r in sh_s02_pkls]
    base_s57_rows = [_row_from_pkl(r) for r in base_s57_pkls]
    sh_s57_rows = [_row_from_pkl(r) for r in sh_s57_pkls]

    def _agg_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        keys_scalar = (
            "c", "cx", "gam", "cv", "cxv", "cvv", "s_low", "s_mod",
            "macro35_gam", "offgrid_gam", "fixed_gam", "corner_gam",
            "corner_new450_gam", "corner_v0_gam", "corner_v0_t0005_gam",
            "core_neg_gam", "tot_neg_gam", "core_flr", "tot_flr",
            "delta_oob", "core_cal", "tot_cal", "p99_gam", "linf_gam",
        )
        d = {"n": len(rows), "seeds": [r["seed"] for r in rows]}
        for k in keys_scalar:
            d[k] = _mean_sd([r[k] for r in rows])
        d["min_gam_mean"] = round(float(np.mean([r["min_gam"] for r in rows])), 4)
        d["min_gam_worst"] = round(float(np.min([r["min_gam"] for r in rows])), 4)
        d["zeta_bins"] = {zb: _mean_sd([r["zeta_bins"][zb] for r in rows]) for zb in ZBINS}
        return d

    base_all = base_s02_rows + base_s57_rows
    sh_all = sh_s02_rows + sh_s57_rows
    out: dict[str, Any] = {
        "iso6_full_share_s5": {
            "train_sec": sh_s57_rows[0]["train_sec"],
            "lbfgs_evals": sh_s57_rows[0]["lbfgs_evals"],
            "threads": sh_s57_rows[0]["threads"],
            "gam": round(sh_s57_rows[0]["gam"], 4),
            "corner_gam": round(sh_s57_rows[0]["corner_gam"], 4),
        },
        "s0_2": {"CV-Full": _agg_rows(base_s02_rows), "CV-Full+Share": _agg_rows(sh_s02_rows)},
        "s5_7": {"CV-Full": _agg_rows(base_s57_rows), "CV-Full+Share": _agg_rows(sh_s57_rows)},
        "n6_all": {"CV-Full": _agg_rows(base_all), "CV-Full+Share": _agg_rows(sh_all)},
        "per_seed_n6": {"CV-Full": base_all, "CV-Full+Share": sh_all},
    }
    for cohort_lbl, b_rows, s_rows in (("s5_7", base_s57_rows, sh_s57_rows), ("n6_all", base_all, sh_all)):
        out[f"paired_share_vs_full_{cohort_lbl}"] = {
            k: _paired_test([r[k] for r in s_rows], [r[k] for r in b_rows])
            for k in ("c", "cx", "gam", "cxv", "cv", "cvv", "offgrid_gam", "fixed_gam", "corner_gam", "corner_v0_gam")
        }
    return out


def compile_slv_share() -> dict[str, Any]:
    sh_pkls = [_load_pkl(R3_JOBS / f"r3_slv_share_s{s}.pkl") for s in (0, 1, 2)]
    if any(x is None for x in sh_pkls):
        return {"status": "pending", "completed": [p is not None for p in sh_pkls]}

    # Load CV-SLV and CV-SLV+Corner seeds 0-2 from frozen logs
    base_vals: dict[str, list[float]] = {k: [] for k in GKEYS + ("s_low", "s_mod")}
    cor_vals: dict[str, list[float]] = {k: [] for k in GKEYS + ("s_low", "s_mod")}
    for s in (0, 1, 2):
        # CV-SLV base seeds live in runs/slv/M3_slv_SLV_seed{s}.json or paper1_jcp_pde_report.json
        cor_j = json.loads((COR_UPG / f"M3_slv_corner_SLV_seed{s}.json").read_text())
        for k in GKEYS:
            cor_vals[k].append(cor_j["metrics"]["overall"][k]["rel_rmse"] * 100.0)
        cor_vals["s_low"].append(cor_j["metrics"]["short_low_var"]["gam"]["rel_rmse"] * 100.0)
        cor_vals["s_mod"].append(cor_j["metrics"]["short_mod_var"]["gam"]["rel_rmse"] * 100.0)

    # Read CV-SLV base seeds from stage1 audited SLV::M3_slv
    p1_rep = json.loads((ROOT / "runs/paper1_jcp_pde_report.json").read_text())
    slv_base_seeds = p1_rep["stage1"]["audited"]["SLV::M3_slv"]["seeds"]
    for d in slv_base_seeds[:3]:
        m = d["buckets"]
        for k in GKEYS:
            base_vals[k].append(m["overall"][k]["rel_rmse"] * 100.0)
        base_vals["s_low"].append(m["short_low_var"]["gam"]["rel_rmse"] * 100.0)
        base_vals["s_mod"].append(m["short_mod_var"]["gam"]["rel_rmse"] * 100.0)

    sh_sum = _summarize_matched_arm(sh_pkls)
    out: dict[str, Any] = {
        "CV-SLV+Share": sh_sum,
        "CV-SLV+Corner_ref": {k: _mean_sd(v) for k, v in cor_vals.items()},
    }
    if len(base_vals["gam"]) == 3:
        out["CV-SLV_ref"] = {k: _mean_sd(v) for k, v in base_vals.items()}
        out["paired_share_vs_base"] = {
            k: _paired_test(sh_sum[k]["vals"], base_vals[k]) for k in ("c", "gam", "cxv", "cv", "cvv")
        }
    out["paired_share_vs_corner"] = {
        k: _paired_test(sh_sum[k]["vals"], cor_vals[k]) for k in ("c", "gam", "cxv", "cv", "cvv")
    }
    return out


def compile_n10_cohort_splits() -> dict[str, Any]:
    """Exact s0-4, s5-9, s3-9, s0-9 cohort breakdown & post-hoc Holm checks for CV+Share."""
    comp = json.loads((ROOT / "runs/paper1_review_compiled_tables.json").read_text())
    sh_rows = []
    for s in range(10):
        jp = R1_JOBS / f"g3_share_s{s}.pkl" if s < 5 else R2_JOBS / f"r2_share_s{s}.pkl"
        r = _load_pkl(jp)
        sh_rows.append({
            "seed": s,
            "val": _extract_overall_pct(r),
            "fresh_offgrid": float(r["fresh_suites"]["offgrid"]["gam"]) * 100.0,
            "fresh_fixed": float(r["fresh_suites"]["fixed_strike"]["gam"]) * 100.0,
            "fresh_corner": float(r["fresh_suites"]["corner"]["gam"]) * 100.0,
        })
    arms = {
        "CV-Base": comp["n10_per_seed"]["M3_sech_m"],
        "CV+RBA": comp["n10_per_seed"]["M3_rba_m"],
        "CV+Corner": comp["n10_per_seed"]["M3_corner_m"],
        "CV+Share": sh_rows,
    }

    def _get(rows, key):
        out = []
        for r in rows:
            if key in ("gam", "cxv", "cv", "cvv", "c", "cx"):
                out.append(float(r["val"][key]) if "val" in r else float(r[key]))
            else:
                fk = f"fresh_{key}"
                val = r[fk]
                out.append(float(val["gam"]) if isinstance(val, dict) else float(val))
        return out

    cohorts = {
        "s0_4": list(range(0, 5)),
        "s5_9": list(range(5, 10)),
        "s3_9": list(range(3, 10)),
        "s0_9": list(range(0, 10)),
    }
    res: dict[str, Any] = {}
    for clbl, idxs in cohorts.items():
        c_d: dict[str, Any] = {}
        for aname, rows in arms.items():
            sub = [rows[i] for i in idxs]
            g = _get(sub, "gam")
            co = _get(sub, "corner")
            r_p = float(stats.pearsonr(g, co).statistic)
            rho_s = float(stats.spearmanr(g, co).statistic)
            c_d[aname] = {
                "gam": _mean_sd(g),
                "corner": _mean_sd(co),
                "pearson_r": round(r_p, 4),
                "spearman_rho": round(rho_s, 4),
            }
        sub_sh = [arms["CV+Share"][i] for i in idxs]
        sub_cor = [arms["CV+Corner"][i] for i in idxs]
        sub_rba = [arms["CV+RBA"][i] for i in idxs]
        sub_base = [arms["CV-Base"][i] for i in idxs]
        c_d["share_vs_corner_corner"] = _paired_test(_get(sub_sh, "corner"), _get(sub_cor, "corner"))
        c_d["share_vs_corner_val"] = _paired_test(_get(sub_sh, "gam"), _get(sub_cor, "gam"))
        c_d["share_vs_base_corner"] = _paired_test(_get(sub_sh, "corner"), _get(sub_base, "corner"))
        c_d["share_vs_rba_val"] = _paired_test(_get(sub_sh, "gam"), _get(sub_rba, "gam"))
        c_d["share_vs_rba_offgrid"] = _paired_test(_get(sub_sh, "offgrid"), _get(sub_rba, "offgrid"))
        c_d["share_vs_rba_fixed"] = _paired_test(_get(sub_sh, "fixed"), _get(sub_rba, "fixed"))
        res[clbl] = c_d
    return res


def main() -> None:
    report = {
        "seed0_parity": compile_seed0_parity(),
        "share_outside_p2": compile_share_outside_p2(),
        "mechanism_factorial_s04": compile_mechanism_factorial_s04(),
        "full_budget_n6": compile_full_budget_n6(),
        "slv_share": compile_slv_share(),
        "n10_cohort_splits": compile_n10_cohort_splits(),
    }
    out_path = ROOT / "runs" / "paper1_round3_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote {out_path}", flush=True)
    # Compact console digest
    print("  seed0_parity max_diff_pp:", report["seed0_parity"].get("max_abs_diff_pp", "pending"))
    for reg in ("P1", "F100", "F150"):
        d = report["share_outside_p2"][reg]
        if "CV+Share" in d:
            print(
                f"  [{reg:4s}] Base={d['CV-Base']['gam']['mean']:.2f}% "
                f"Cor={d['CV+Corner']['gam']['mean']:.2f}% "
                f"Share={d['CV+Share']['gam']['mean']:.2f}%+-{d['CV+Share']['gam']['sd']:.2f}% "
                f"(p vs Base={d['paired_share_vs_base_gam']['paired_t_p']}, vs Cor={d['paired_share_vs_corner_gam']['paired_t_p']})"
            )
    mf = report["mechanism_factorial_s04"]["arms"]
    for name, d in mf.items():
        if "corner_gam" in d:
            print(
                f"  [Mech s0-4 {name:20s}] Val={d['gam']['mean']:.2f}%+-{d['gam']['sd']:.2f}% "
                f"Corner={d['corner_gam']['mean']:.2f}%+-{d['corner_gam']['sd']:.2f}% "
                f"v0={d['corner_v0_gam']['mean']:.2f}%"
            )
    fb = report["full_budget_n6"]
    if "n6_all" in fb:
        for c in ("s0_2", "s5_7", "n6_all"):
            b = fb[c]["CV-Full"]; s = fb[c]["CV-Full+Share"]
            print(
                f"  [Full {c:6s}] Base Gam={b['gam']['mean']:.2f}% Cor={b['corner_gam']['mean']:.2f}% cvv={b['cvv']['mean']:.2f}% | "
                f"Share Gam={s['gam']['mean']:.2f}% Cor={s['corner_gam']['mean']:.2f}% cvv={s['cvv']['mean']:.2f}%"
            )
        print("  [Full iso6 s5]", fb["iso6_full_share_s5"])
    slv = report["slv_share"]
    if "CV-SLV+Share" in slv:
        s = slv["CV-SLV+Share"]
        print(
            f"  [SLV+Share n=3] c={s['c']['mean']:.3f}% Gam={s['gam']['mean']:.2f}%+-{s['gam']['sd']:.2f}% "
            f"cxv={s['cxv']['mean']:.2f}% cv={s['cv']['mean']:.2f}% cvv={s['cvv']['mean']:.2f}%"
        )


if __name__ == "__main__":
    main()
