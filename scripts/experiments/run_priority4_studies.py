"""run_priority4_studies.py - Priority 4 multi-seed and wing-envelope sensitivity suite.

Runs:
  Wave 1 (4 parallel CPU workers, 1 thread each):
    - M3_sech_80 (P2, seeds 1 and 2) -> completes 3-seed mean +/- SD alongside seed 0
    - M3_sech_a020 (P2, alpha=0.20, seed 0)
    - M3_sech_a050 (P2, alpha=0.50, seed 0)
  Wave 2 (2 parallel CPU workers, 2 threads each):
    - M3_bates (2D Bates SVJ PIDE, seeds 1 and 2) -> completes 3-seed mean +/- SD alongside seed 0

Saves all checkpoints and JSON logs under runs/m3/ and runs/bates/, appends cleanly to
runs/training_history_log.jsonl + paper/training_log.md, and writes consolidated summary
runs/priority4_multiseed_and_alpha_report.json.
"""
from __future__ import annotations

import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)


from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import time
import numpy as np

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))


def _worker_m3(arm: str, pname: str, seed: int) -> dict:
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    import run_m3_experiments as rm3

    rec, skipped = rm3.run_m3_job(arm, pname, seed, overwrite=False)
    return {"kind": "m3", "arm": arm, "pname": pname, "seed": seed, "skipped": skipped, "rec": rec}


def _worker_bates(seed: int) -> dict:
    json_path = os.path.join("runs", "bates", f"M3_bates_BATES_seed{seed}.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return {"kind": "bates", "arm": "M3_bates", "seed": seed, "skipped": True, "rec": json.load(f), "log_kwargs": {}}
    import torch
    torch.set_default_dtype(torch.float64)
    import cvpinn_bates as cb
    import training_logger as tlog

    torch.set_num_threads(2)
    captured_log = {}

    def _capture(**kwargs):
        captured_log.update(kwargs)

    orig_log = tlog.log_training_event
    tlog.log_training_event = _capture
    try:
        bp = cb.BatesSVJ()
        rec = cb.train_bates_arm("M3_bates", bp, seed=seed)
    finally:
        tlog.log_training_event = orig_log
    return {"kind": "bates", "arm": "M3_bates", "seed": seed, "skipped": False, "rec": rec, "log_kwargs": captured_log}


def _agg_stats(records: list[dict], is_bates: bool = False) -> dict:
    out = {"n_seeds": len(records), "seeds": [int(r["seed"]) for r in records]}
    for bucket in ("overall", "short_low_var", "short_mod_var"):
        out[bucket] = {}
        for k in ("c", "cx", "gam", "cv", "cxv", "cvv"):
            vals = [float(r["metrics"][bucket][k]["rel_rmse"]) for r in records if k in r["metrics"][bucket]]
            if vals:
                out[bucket][k] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                    "values": [round(v, 6) for v in vals],
                }
    arb_keys = ("neg_gam_core_count", "neg_gam_count", "floor_viol_count", "min_gam")
    out["arbitrage"] = {}
    for ak in arb_keys:
        vals = [float(r["arbitrage"][ak]) for r in records if ak in r["arbitrage"]]
        if vals:
            out["arbitrage"][ak] = {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "values": vals,
            }
    if not is_bates and all("percentiles" in r for r in records):
        out["gam_percentiles"] = {}
        for pk in ("mae", "p95_abs", "p99_abs", "max_abs"):
            vals = [float(r["percentiles"]["gam"][pk]) for r in records]
            out["gam_percentiles"][pk] = {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "values": [round(v, 6) for v in vals],
            }
    out["train_sec_mean"] = round(float(np.mean([float(r["train_sec"]) for r in records])), 2)
    return out


def main() -> None:
    import training_logger as tlog

    t_all = time.perf_counter()
    print("=== Wave 1: 4 Parallel M3_sech Jobs (P2 seeds 1,2 + alpha=0.20, 0.50) ===", flush=True)
    wave1_jobs = [
        ("M3_sech_80", "P2", 1),
        ("M3_sech_80", "P2", 2),
        ("M3_sech_a020", "P2", 0),
        ("M3_sech_a050", "P2", 0),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker_m3, arm, pname, seed) for arm, pname, seed in wave1_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            rec = res["rec"]
            ov = rec["metrics"]["overall"]
            sl = rec["metrics"]["short_low_var"]
            arb = rec["arbitrage"]
            print(
                f"  [DONE W1] {res['arm']} s{res['seed']} ({rec['train_sec']:.1f}s) | "
                f"gam={ov['gam']['rel_rmse']:.4f} cxv={ov['cxv']['rel_rmse']:.4f} "
                f"cv={ov['cv']['rel_rmse']:.4f} cvv={ov['cvv']['rel_rmse']:.4f} | "
                f"slv_gam={sl['gam']['rel_rmse']:.4f} | core_neg={arb['neg_gam_core_count']} flr={arb['floor_viol_count']}",
                flush=True,
            )
            if not res["skipped"]:
                ov_map = {k: round(ov[k]["rel_rmse"], 5) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
                tlog.log_training_event(
                    run_id=f"m3/{res['arm']}_{res['pname']}_seed{res['seed']}",
                    arm=res["arm"],
                    dataset_or_regime=res["pname"],
                    seed=res["seed"],
                    train_sec=rec["train_sec"],
                    checkpoint_path=f"runs/m3/checkpoints/{res['arm']}_{res['pname']}_seed{res['seed']}.pt",
                    adam_loss=rec["train_info"].get("adam_last_loss"),
                    lbfgs_post_loss=rec["train_info"].get("lbfgs_post_loss"),
                    n_params=rec["n_params"],
                    v_max=0.5,
                    greeks_overall=ov_map,
                    notes=f"Priority 4 multi-seed / wing-envelope sensitivity run ({res['arm']})",
                )

    print("\n=== Wave 2: 2 Parallel 2D Bates SVJ PIDE Jobs (M3_bates seeds 1,2) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_worker_bates, seed) for seed in (1, 2)]
        for fut in as_completed(futs):
            res = fut.result()
            rec = res["rec"]
            ov = rec["metrics"]["overall"]
            sm = rec["metrics"]["short_mod_var"]
            arb = rec["arbitrage"]
            print(
                f"  [DONE W2] M3_bates s{res['seed']} ({rec['train_sec']:.1f}s) | "
                f"c={ov['c']['rel_rmse']:.4f} gam={ov['gam']['rel_rmse']:.4f} "
                f"cxv={ov['cxv']['rel_rmse']:.4f} cv={ov['cv']['rel_rmse']:.4f} "
                f"sm_gam={sm['gam']['rel_rmse']:.4f} core_neg={arb['neg_gam_core_count']}",
                flush=True,
            )
            if res["log_kwargs"]:
                tlog.log_training_event(**res["log_kwargs"])

    # Aggregate 3-seed M3_sech_80, 3-seed M3_bates, and 4-point alpha sensitivity sweep
    sech_recs = [json.load(open(f"runs/m3/M3_sech_80_P2_seed{s}.json")) for s in (0, 1, 2)]
    bates_recs = [json.load(open(f"runs/bates/M3_bates_BATES_seed{s}.json")) for s in (0, 1, 2)]
    alpha_arms = [
        (0.00, "M3_rar_80", "runs/m3/M3_rar_80_P2_seed0.json"),
        (0.20, "M3_sech_a020", "runs/m3/M3_sech_a020_P2_seed0.json"),
        (0.35, "M3_sech_80", "runs/m3/M3_sech_80_P2_seed0.json"),
        (0.50, "M3_sech_a050", "runs/m3/M3_sech_a050_P2_seed0.json"),
    ]
    alpha_sweep = []
    for alpha_val, arm_name, path in alpha_arms:
        r = json.load(open(path))
        ov = r["metrics"]["overall"]
        sl = r["metrics"]["short_low_var"]
        arb = r["arbitrage"]
        alpha_sweep.append({
            "alpha": alpha_val,
            "arm": arm_name,
            "c": round(ov["c"]["rel_rmse"], 5),
            "cx": round(ov["cx"]["rel_rmse"], 5),
            "gam": round(ov["gam"]["rel_rmse"], 5),
            "cxv": round(ov["cxv"]["rel_rmse"], 5),
            "cv": round(ov["cv"]["rel_rmse"], 5),
            "cvv": round(ov["cvv"]["rel_rmse"], 5),
            "gam_short_low": round(sl["gam"]["rel_rmse"], 5),
            "core_neg_gam": int(arb["neg_gam_core_count"]),
            "total_neg_gam": int(arb["neg_gam_count"]),
            "min_gam": float(arb["min_gam"]),
            "floor_viol": int(arb["floor_viol_count"]),
            "gam_mae": round(float(r["percentiles"]["gam"]["mae"]), 5),
            "gam_p95": round(float(r["percentiles"]["gam"]["p95_abs"]), 5),
            "gam_p99": round(float(r["percentiles"]["gam"]["p99_abs"]), 5),
            "train_sec": float(r["train_sec"]),
        })

    summary = {
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "M3_sech_80_P2_3seed": _agg_stats(sech_recs, is_bates=False),
        "M3_bates_2D_3seed": _agg_stats(bates_recs, is_bates=True),
        "alpha_sensitivity_P2_seed0": alpha_sweep,
    }
    out_path = os.path.join("runs", "priority4_multiseed_and_alpha_report.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved consolidated Priority 4 summary to {out_path} in {summary['total_wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
