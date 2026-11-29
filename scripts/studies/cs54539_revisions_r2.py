"""cs54539_revisions_r2.py - Round-2 Referee Diagnostics & Targeted Verification Runs.

Closes fast empirical gaps raised in the second CS5300_CV_BRAA review without touching any
frozen files in `runs/manifest_sha256.json`:
  1. Multi-batch AND multi-init (5 independent batches x 5 init seeds 0..4) exact NTK spectra
     at M in {128, 256} INCLUDING CV+Corner (M3_corner_unwt, M3_corner_lw), plus matched-row
     M=256 trained-checkpoint NTK for CV-Base and CV+Corner (Seed 0).
  2. Exact paired statistics with Holm-Bonferroni multiplicity correction across the 6 core tests
     (CV+Corner vs CV-Base and CV+RBA on Gamma, Vanna, Volga), added-seed (seeds 3..9, n=7)
     confirmation, and untouched off-grid test set (seeds 3..9, n=7) paired tests.
  3. Full zeta-bin error table on the 600-pt true-corner suite (n=7 for matched arms; n=3 for
     CV-Full and CV+Corner-Mid) plus exact single-slice (v=0, tau=0.005) Gamma errors and
     875-pt validation zeta-bin breakdown for saved checkpoints.
  4. Equal-box 4D Chebyshev interpolation (m_cheb in {3, 4}) built on the EXACT 7D Heston PINN
     training box [0.3, 6.0] x [0.01, 0.14] x [0.10, 1.60] x [-0.92, -0.15], interpolating ALL
     6 outputs (c, cx, gam, cv, cxv, cvv) on the fixed 875-pt (tau, v, z) grid and reporting
     exact 6-output query latency on the same 20 OOS tuples.
  5. Exact Bates 10D N=14 Gate G2 verification across both training box and OOS test box
     (confirming truncation error without vs. with explicit remainder term).
  6. Paired n=5 float32 vs float64 sweep (seeds 0..4 for CV-Base, reusing cached seed 0)
     run in parallel via deadlock-free subprocess workers.

Output:
  - runs/cs54539_revision_r2.json
"""

import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import math
import os
import pickle
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
from scipy.stats import ttest_rel, wilcoxon
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_param_bates as cpb
import cvpinn_tier2 as t2
import cs54539_revisions as r1
import diff_calibrate as dc
import heston_grid_vec as hgv
import paper1_jcp_pde_study as p1s

P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
OUT_JSON = os.path.join("runs", "cs54539_revision_r2.json")


def holm_adjust(pvals_dict):
    """Holm-Bonferroni step-down adjusted p-values for a dict {name: raw_p}."""
    items = sorted(pvals_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[name] = float(running_max)
    return adj


def run_ntk_multi_batch_init():
    """R3 + Table 3: 5 batches x 5 init seeds (0..4) exact NTK at M in {128, 256}, including CV+Corner."""
    print("[1/5] Multi-batch + multi-init exact NTK spectra (M=128, 256; incl. CV+Corner)...", flush=True)
    torch.set_num_threads(2)
    dom = cvpinn.Domain(v_max=0.5)
    dom_a1 = cvpinn.Domain(v_min=1e-3, v_max=0.5)
    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)
    arm_specs = [
        "B0_full", "B0_pde_only", "A0_intr", "A1_spot", "M1_exp",
        "M3_sech_unwt", "M3_sech_lw", "M3_corner_unwt", "M3_corner_lw",
    ]
    out = {}
    for m_pts in (128, 256):
        n_int = m_pts - (m_pts // 16)
        n_bdy = m_pts // 16
        n_term = m_pts // 8
        per_arm = {a: [] for a in arm_specs}
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + m_pts)
            x, v, tau = t2.sample_stratified_z(n_int, n_bdy, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            v_a1 = torch.clamp(v, min=1e-3)
            x0, v0, _ = cvpinn.sample_with_vmin(n_term, 0, dom, gen)
            t0_t = torch.zeros_like(x0)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            for a_name in arm_specs:
                # Vary BOTH batch and weight initialization seed across the 5 trials (seeds 0..4)!
                torch.manual_seed(b_idx)
                if a_name == "B0_full":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: torch.cat([cvpinn.operator(cf, x, v, tau, P2), 10.0 * (cf(x0, v0, t0_t) - payoff(x0))])
                elif a_name == "B0_pde_only":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "A0_intr":
                    net = cvpinn.Mlp(3, width=80, depth=4)
                    cf = lambda a, b, c: payoff(a) + c * net(cvpinn.base_features(a, b, c, dom))
                    rfn = lambda: cvpinn.operator(cf, x, v, tau, P2)
                elif a_name == "A1_spot":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom_a1, "spot", use_z=True)
                    src = cvpinn.source(x, v_a1, tau, P2, "spot").detach()
                    rfn = lambda: cvpinn.operator(u, x, v_a1, tau, P2) - src
                elif a_name == "M1_exp":
                    net = cvpinn.Mlp(4, width=80, depth=4)
                    u = cvpinn.make_correction(net, P2, dom, "expected", use_z=True)
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src
                elif a_name in ("M3_sech_unwt", "M3_sech_lw"):
                    net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
                    u = m3._make_m3_u(net, P2, dom, {"extra_scales": True, "z2": False, "sech_alpha": 0.35})
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    if a_name == "M3_sech_unwt":
                        rfn = lambda: cvpinn.operator(u, x, v, tau, P2) - src
                    else:
                        rfn = lambda: rw * (cvpinn.operator(u, x, v, tau, P2) - src)
                elif a_name in ("M3_corner_unwt", "M3_corner_lw"):
                    net = m3.FlexMlp(7, width=80, depth=4, act="tanh")
                    def u_cor(xx, vv, tt, _net=net):
                        feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                        feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                        w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                        z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                        env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                        return tt * env * _net(feats)
                    src = cvpinn.source(x, v, tau, P2, "expected").detach()
                    if a_name == "M3_corner_unwt":
                        rfn = lambda: cvpinn.operator(u_cor, x, v, tau, P2) - src
                    else:
                        rfn = lambda: rw * (cvpinn.operator(u_cor, x, v, tau, P2) - src)
                sp = p1s._compute_ntk_spectrum(net, rfn, m_pts)
                per_arm[a_name].append(sp)
        out[f"M{m_pts}"] = {}
        for a_name, sps in per_arm.items():
            k50s = [s["kappa_1_50"] for s in sps]
            k100s = [s["kappa_1_100"] for s in sps]
            rms_s = [s["res_rms"] for s in sps]
            er_s = [s["eff_rank"] for s in sps]
            out[f"M{m_pts}"][a_name] = {
                "n_rows": sps[0]["n_pts"],
                "res_rms_mean": float(np.mean(rms_s)),
                "kappa_1_50_median": float(np.median(k50s)), "kappa_1_50_min": float(np.min(k50s)), "kappa_1_50_max": float(np.max(k50s)),
                "kappa_1_100_median": float(np.median(k100s)), "kappa_1_100_min": float(np.min(k100s)), "kappa_1_100_max": float(np.max(k100s)),
                "eff_rank_mean": float(np.mean(er_s)),
                "norm_eigs_mean_100": np.mean([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
                "norm_eigs_min_100": np.min([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
                "norm_eigs_max_100": np.max([s["top_128_norm_eigs"][:100] for s in sps], axis=0).tolist(),
            }
            d = out[f"M{m_pts}"][a_name]
            print(f"  [NTK M={m_pts} {a_name:<14s}] rms={d['res_rms_mean']:.2e} k50={d['kappa_1_50_median']:.2e} k100={d['kappa_1_100_median']:.2e} [{d['kappa_1_100_min']:.1e},{d['kappa_1_100_max']:.1e}] er={d['eff_rank_mean']:.2f}", flush=True)

    # Also evaluate trained Seed-0 CV-Base & CV+Corner checkpoints at M=256 (5 batches)
    trained_m256 = {}
    for arm_name, ck_name, use_cor in [
        ("CV-Base_matched_s0", "matched_M3_sech_m_seed0.pt", False),
        ("CV+Corner_matched_s0", "matched_M3_corner_m_seed0.pt", True),
    ]:
        ck = torch.load(os.path.join("runs", "paper1_extra", ck_name), map_location="cpu", weights_only=False)
        net = m3.FlexMlp(7 if use_cor else 6, width=80, depth=4, act="tanh")
        net.load_state_dict(ck["state_dict"])
        sps = []
        for b_idx in range(5):
            gen = torch.Generator().manual_seed(1000 + 37 * b_idx + 256)
            x, v, tau = t2.sample_stratified_z(240, 16, P2, dom, gen, z_frac=0.60, z_max=4.0, v_power=2.5, t_power=2.2)
            rw = 1.0 / torch.sqrt(v + 0.02)
            rw = (rw / torch.sqrt((rw ** 2).mean() + 1e-30)).detach()
            src = cvpinn.source(x, v, tau, P2, "expected").detach()
            def u_fn(xx, vv, tt, _net=net, _cor=use_cor):
                feats = t2.smooth_features(xx, vv, tt, P2, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)
                if _cor:
                    feats.append(torch.tanh(vv / (P2.kappa * P2.theta * tt + 1e-4)))
                w_raw = cvpinn.total_variance(vv, tt, P2, "expected")
                z = xx / torch.sqrt(torch.clamp(w_raw, min=1e-30))
                env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
                return tt * env * _net(feats)
            sps.append(p1s._compute_ntk_spectrum(net, lambda: rw * (cvpinn.operator(u_fn, x, v, tau, P2) - src), 256))
        trained_m256[arm_name] = {
            "n_rows": 256,
            "res_rms_mean": float(np.mean([s["res_rms"] for s in sps])),
            "kappa_1_50_median": float(np.median([s["kappa_1_50"] for s in sps])),
            "kappa_1_100_median": float(np.median([s["kappa_1_100"] for s in sps])),
            "kappa_1_100_min": float(np.min([s["kappa_1_100"] for s in sps])),
            "kappa_1_100_max": float(np.max([s["kappa_1_100"] for s in sps])),
            "eff_rank_mean": float(np.mean([s["eff_rank"] for s in sps])),
        }
        d = trained_m256[arm_name]
        print(f"  [Trained M=256 {arm_name:<20s}] rms={d['res_rms_mean']:.2e} k50={d['kappa_1_50_median']:.2e} k100={d['kappa_1_100_median']:.2e} [{d['kappa_1_100_min']:.1e},{d['kappa_1_100_max']:.1e}] er={d['eff_rank_mean']:.2f}", flush=True)
    out["trained_M256"] = trained_m256
    return out


def run_stats_and_corner_audit():
    """R1, R2, R3, S2: Holm corrections, added-seed & off-grid paired tests, zeta-bin table, exact (v=0, tau=0.005) slice."""
    print("[2/5] Computing Holm-adjusted stats, off-grid paired tests, and full zeta-bin / extreme-corner audit...", flush=True)
    with open(os.path.join("runs", "cs54539_revision_report.json")) as f:
        rev = json.load(f)
    n10 = rev["phase2"]["n10_shootout"]
    pt = rev["phase2"]["paired_tests_n10"]

    # 1. Holm correction across the 6 primary comparisons (CV+Corner vs CV-Base & CV+RBA on gam, cxv, cvv)
    raw6 = {
        "corner_vs_sech::gam": pt["corner_vs_sech::gam"]["wilcoxon_p_exact"],
        "corner_vs_sech::cxv": pt["corner_vs_sech::cxv"]["wilcoxon_p_exact"],
        "corner_vs_sech::cvv": pt["corner_vs_sech::cvv"]["wilcoxon_p_exact"],
        "corner_vs_rba::gam": pt["corner_vs_rba::gam"]["wilcoxon_p_exact"],
        "corner_vs_rba::cxv": pt["corner_vs_rba::cxv"]["wilcoxon_p_exact"],
        "corner_vs_rba::cvv": pt["corner_vs_rba::cvv"]["wilcoxon_p_exact"],
    }
    holm6 = holm_adjust(raw6)

    # 2. Like-for-like seeds 0..2 summary for CV-Base, CV+RBA, CV+Corner
    s02 = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        rows = [r for r in n10[arm]["per_seed"] if r["seed"] in (0, 1, 2)]
        s02[arm] = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))}
            for k in ("c", "gam", "cxv", "cv", "cvv", "core_neg_gam", "core_cal")
        }

    # 3. Added seeds 3..9 (n=7) paired stats on BOTH validation grid AND untouched off-grid test set
    s39_val = {}
    s39_off = {}
    for comp_name, a_arm, b_arm in [("corner_vs_sech", "M3_corner_m", "M3_sech_m"), ("corner_vs_rba", "M3_corner_m", "M3_rba_m")]:
        a_rows = [r for r in n10[a_arm]["per_seed"] if r["seed"] >= 3]
        b_rows = [r for r in n10[b_arm]["per_seed"] if r["seed"] >= 3]
        for mkey in ("gam", "cxv", "cvv"):
            s39_val[f"{comp_name}::{mkey}"] = r1.paired_stats([r[mkey] for r in a_rows], [r[mkey] for r in b_rows])
        s39_off[f"{comp_name}::offgrid_gam"] = r1.paired_stats(
            [r["offgrid_gam"] for r in a_rows], [r["offgrid_gam"] for r in b_rows]
        )
        # Also off-grid Vanna & fixed-strike from job pkls!
        a_pkls = [pickle.load(open(os.path.join("runs", "cs54539_revisions", "jobs", f"n10_{a_arm}_s{s}.pkl"), "rb")) for s in range(3, 10)]
        b_pkls = [pickle.load(open(os.path.join("runs", "cs54539_revisions", "jobs", f"n10_{b_arm}_s{s}.pkl"), "rb")) for s in range(3, 10)]
        s39_off[f"{comp_name}::offgrid_cxv"] = r1.paired_stats(
            [p["fresh_suites"]["offgrid"]["cxv"] for p in a_pkls],
            [p["fresh_suites"]["offgrid"]["cxv"] for p in b_pkls],
        )
        s39_off[f"{comp_name}::corner_gam"] = r1.paired_stats(
            [p["fresh_suites"]["corner"]["gam"] for p in a_pkls],
            [p["fresh_suites"]["corner"]["gam"] for p in b_pkls],
        )
        s39_off[f"{comp_name}::fixed_strike_gam"] = r1.paired_stats(
            [p["fresh_suites"]["fixed_strike"]["gam"] for p in a_pkls],
            [p["fresh_suites"]["fixed_strike"]["gam"] for p in b_pkls],
        )

    # Full-precision seed 6 & 7 diff check for CV+Corner vs CV+RBA (R2 threshold note)
    c_rows = n10["M3_corner_m"]["per_seed"]
    r_rows = n10["M3_rba_m"]["per_seed"]
    diffs_cr_full = [(r["seed"], (c_rows[i]["gam"] - r["gam"]) * 100.0) for i, r in enumerate(r_rows)]

    # 4. Full zeta-bin table on 600-pt true-corner suite (n=7 for matched arms; n=3 for CV-Full & CV+Corner-Mid)
    #    PLUS exact single-slice (v=0, tau=0.005) Gamma error for saved checkpoints!
    suites = r1.build_test_suites_p2()
    cs = suites["corner"]
    mask_v0_t005 = (cs["v"] == 0.0) & (np.isclose(cs["tau"], 0.005))
    assert int(mask_v0_t005.sum()) == 25

    zeta_table = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        pkls = [pickle.load(open(os.path.join("runs", "cs54539_revisions", "jobs", f"n10_{arm}_s{s}.pkl"), "rb")) for s in range(3, 10)]
        entry = {
            "n": 7,
            "offgrid_gam": {"mean": float(np.mean([p["fresh_suites"]["offgrid"]["gam"] for p in pkls])), "sd": float(np.std([p["fresh_suites"]["offgrid"]["gam"] for p in pkls], ddof=1))},
            "fixed_strike_gam": {"mean": float(np.mean([p["fresh_suites"]["fixed_strike"]["gam"] for p in pkls])), "sd": float(np.std([p["fresh_suites"]["fixed_strike"]["gam"] for p in pkls], ddof=1))},
            "corner_all_gam": {"mean": float(np.mean([p["fresh_suites"]["corner"]["gam"] for p in pkls])), "sd": float(np.std([p["fresh_suites"]["corner"]["gam"] for p in pkls], ddof=1))},
            "zeta_bins": {},
        }
        for bname in ("v=0", "zeta_0_0.5", "zeta_0.5_2", "zeta_2_10", "zeta_ge_10"):
            vals = [p["fresh_suites"]["corner"]["zeta_bins"][bname]["gam"] for p in pkls]
            entry["zeta_bins"][bname] = {
                "n_pts": int(pkls[0]["fresh_suites"]["corner"]["zeta_bins"][bname]["n"]),
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
            }
        zeta_table[arm] = entry

    # Also compute exact (v=0, tau=0.005) single-slice + 600-pt zeta_bins + 875-pt val zeta_bins for CV-Full (n=3), CV+Corner-Mid (n=3), and matched Seed-0 checkpoints!
    d_p2 = np.load(os.path.join("runs", "ref_grids", "P2.npz"))
    xg_p2 = d_p2["x_grid"]
    ref_p2 = {k: d_p2[k] for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}
    t875 = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], xg_p2.shape).ravel()
    v875 = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], xg_p2.shape).ravel()
    zeta_875 = v875 / (P2.kappa * P2.theta * t875)
    bins_875 = [
        ("zeta_lt_0.5", zeta_875 < 0.5),
        ("zeta_0.5_2", (zeta_875 >= 0.5) & (zeta_875 < 2.0)),
        ("zeta_2_10", (zeta_875 >= 2.0) & (zeta_875 < 10.0)),
        ("zeta_ge_10", zeta_875 >= 10.0),
    ]

    def _eval_ckpt_extra(pfn):
        pc = r1.eval_price_fn_points(pfn, cs["x"], cs["v"], cs["tau"])
        v0_t005_gam = r1.rel_rmse(pc["gam"][mask_v0_t005], cs["ref"]["gam"][mask_v0_t005])
        p875 = p1s.evaluate_all_greeks_and_theta(pfn, xg_p2)
        g_pred = p875["gam"].ravel()
        g_ref = ref_p2["gam"].ravel()
        z875 = {bn: {"n_pts": int(m.sum()), "gam": r1.rel_rmse(g_pred[m], g_ref[m])} for bn, m in bins_875}
        return v0_t005_gam, z875

    b2 = rev["phase1"]["b2_fresh_checkpoint_evals"]
    for grp_name, loaders in [
        ("CV-Full_n3", [p1s.load_existing_checkpoint_price_fn("m3", "M3_sech_80", "P2", s)[0] for s in (0, 1, 2)]),
        ("CV+Corner-Mid_n3", [r1.load_extra_corner80(s) for s in (0, 1, 2)]),
    ]:
        keys_b2 = [f"M3_sech_80_s{s}" if grp_name.startswith("CV-Full") else f"M3_corner_80_s{s}" for s in (0, 1, 2)]
        sl_vals, z875_list = [], []
        for pfn in loaders:
            sv, z8 = _eval_ckpt_extra(pfn)
            sl_vals.append(sv)
            z875_list.append(z8)
        entry = {
            "n": 3,
            "offgrid_gam": {"mean": float(np.mean([b2[k]["offgrid"]["gam"] for k in keys_b2])), "sd": float(np.std([b2[k]["offgrid"]["gam"] for k in keys_b2], ddof=1))},
            "fixed_strike_gam": {"mean": float(np.mean([b2[k]["fixed_strike"]["gam"] for k in keys_b2])), "sd": float(np.std([b2[k]["fixed_strike"]["gam"] for k in keys_b2], ddof=1))},
            "corner_all_gam": {"mean": float(np.mean([b2[k]["corner"]["gam"] for k in keys_b2])), "sd": float(np.std([b2[k]["corner"]["gam"] for k in keys_b2], ddof=1))},
            "slice_v0_tau005_gam": {"mean": float(np.mean(sl_vals)), "sd": float(np.std(sl_vals, ddof=1))},
            "zeta_bins": {
                bn: {
                    "n_pts": int(b2[keys_b2[0]]["corner"]["zeta_bins"][bn]["n"]),
                    "mean": float(np.mean([b2[k]["corner"]["zeta_bins"][bn]["gam"] for k in keys_b2])),
                    "sd": float(np.std([b2[k]["corner"]["zeta_bins"][bn]["gam"] for k in keys_b2], ddof=1)),
                }
                for bn in ("v=0", "zeta_0_0.5", "zeta_0.5_2", "zeta_2_10", "zeta_ge_10")
            },
            "val875_zeta_bins": {
                bn: {
                    "n_pts": z875_list[0][bn]["n_pts"],
                    "mean": float(np.mean([z[bn]["gam"] for z in z875_list])),
                    "sd": float(np.std([z[bn]["gam"] for z in z875_list], ddof=1)),
                }
                for bn, _ in bins_875
            },
        }
        zeta_table[grp_name] = entry

    # Seed 0 matched checkpoints on 875-pt zeta bins & single slice (v=0, tau=0.005)
    matched_s0_extra = {}
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        sv, z8 = _eval_ckpt_extra(r1.load_matched_ckpt(arm, 0))
        matched_s0_extra[arm] = {"slice_v0_tau005_gam": sv, "val875_zeta_bins": z8}

    print("  Holm-adjusted 6 tests:", {k: round(v, 4) for k, v in holm6.items()}, flush=True)
    print("  Added-seed offgrid corner_vs_sech:", s39_off["corner_vs_sech::offgrid_gam"]["wilcoxon_p_exact"], "diff=", round(s39_off["corner_vs_sech::offgrid_gam"]["mean_diff"]*100, 2), flush=True)
    print("  Added-seed offgrid corner_vs_rba :", s39_off["corner_vs_rba::offgrid_gam"]["wilcoxon_p_exact"], "diff=", round(s39_off["corner_vs_rba::offgrid_gam"]["mean_diff"]*100, 2), flush=True)
    print("  CV-Full v=0,tau=0.005 slice:", round(zeta_table["CV-Full_n3"]["slice_v0_tau005_gam"]["mean"]*100, 2), "+/-", round(zeta_table["CV-Full_n3"]["slice_v0_tau005_gam"]["sd"]*100, 2), flush=True)
    print("  CV+Corner-Mid v=0,tau=0.005 slice:", round(zeta_table["CV+Corner-Mid_n3"]["slice_v0_tau005_gam"]["mean"]*100, 2), "+/-", round(zeta_table["CV+Corner-Mid_n3"]["slice_v0_tau005_gam"]["sd"]*100, 2), flush=True)
    return {
        "holm6_raw": raw6,
        "holm6_adj": holm6,
        "seeds_0_2_ref": s02,
        "added_seeds_3_9_val": s39_val,
        "added_seeds_3_9_fresh": s39_off,
        "corner_vs_rba_diffs_full_pct": diffs_cr_full,
        "zeta_table": zeta_table,
        "matched_s0_extra": matched_s0_extra,
        "fixed_strike_n_pts": int(len(suites["fixed_strike"]["x"])),
    }


def run_chebyshev_trainbox_6outputs():
    """S1: Build 4D Chebyshev (m_cheb in {3, 4}) on the EXACT 7D Heston PINN training box for ALL 6 outputs."""
    print("[3/5] Building 4D Chebyshev (m=3, 4) on EXACT PINN training box for all 6 outputs...", flush=True)
    torch.set_num_threads(6)
    _, box_h7 = dc.load_surrogate(os.path.join("runs", "param", "checkpoints", "M3_param_wide_seed0.pt"))
    train_bounds = [
        (float(box_h7.kappa_min), float(box_h7.kappa_max)),
        (float(box_h7.theta_min), float(box_h7.theta_max)),
        (float(box_h7.xi_min), float(box_h7.xi_max)),
        (float(box_h7.rho_min), float(box_h7.rho_max)),
    ]
    # Exact same 20 OOS test tuples as phase1
    rng = np.random.default_rng(2026)
    h7_tuples, h7_refs = [], []
    for _ in range(20):
        tup = (float(rng.uniform(0.5, 6.0)), float(rng.uniform(0.015, 0.14)), float(rng.uniform(0.15, 1.10)), float(rng.uniform(-0.90, -0.20)))
        h7_tuples.append(tup)
        h7_refs.append(hgv.heston_eval_grid(tup)[1])

    gkeys = ("c", "cx", "gam", "cv", "cxv", "cvv")

    def _lagrange_w(s_pts, s_eval):
        w = np.ones(len(s_pts), dtype=np.float64)
        for j in range(len(s_pts)):
            for m in range(len(s_pts)):
                if m != j:
                    w[j] *= (s_eval - s_pts[m]) / (s_pts[j] - s_pts[m])
        return w

    res = {"train_bounds": train_bounds}
    for m_nodes in (3, 4):
        t0 = time.perf_counter()
        k_idx = np.arange(m_nodes)
        s_nodes = np.cos((2 * k_idx + 1) * math.pi / (2 * m_nodes))
        axes_vals = [0.5 * (lo + hi) + 0.5 * (hi - lo) * s_nodes for lo, hi in train_bounds]
        tensor_6 = np.zeros((m_nodes, m_nodes, m_nodes, m_nodes, 6, 7, 5, 25), dtype=np.float64)
        for i0, kp in enumerate(axes_vals[0]):
            for i1, th in enumerate(axes_vals[1]):
                for i2, xi_ in enumerate(axes_vals[2]):
                    for i3, rh in enumerate(axes_vals[3]):
                        _, rf = hgv.heston_eval_grid((float(kp), float(th), float(xi_), float(rh)))
                        for gi, gk in enumerate(gkeys):
                            tensor_6[i0, i1, i2, i3, gi] = rf[gk]
        build_sec = time.perf_counter() - t0

        errs = {gk: [] for gk in gkeys}
        t_q0 = time.perf_counter()
        for idx_t, vals in enumerate(h7_tuples):
            ws = [_lagrange_w(s_nodes, 2.0 * (val - lo) / (hi - lo) - 1.0) for val, (lo, hi) in zip(vals, train_bounds)]
            pred_6 = np.einsum("a,b,c,d,abcdgijk->gijk", ws[0], ws[1], ws[2], ws[3], tensor_6)
            ref_i = h7_refs[idx_t]
            for gi, gk in enumerate(gkeys):
                errs[gk].append(r1.rel_rmse(pred_6[gi], ref_i[gk]))
        query_6_ms = (time.perf_counter() - t_q0) * 1e3 / 20.0

        summary = {
            gk: {
                "median": float(np.median(errs[gk])),
                "mean": float(np.mean(errs[gk])),
                "p90": float(np.percentile(errs[gk], 90)),
                "max": float(np.max(errs[gk])),
            }
            for gk in gkeys
        }
        res[f"M{m_nodes}"] = {
            "n_solves": int(m_nodes ** 4),
            "build_fourier_sec": round(build_sec, 2),
            "query_875pt_6out_ms": round(query_6_ms, 3),
            "errors": summary,
        }
        g = summary["gam"]
        print(f"  [Train-box 4D Cheb m={m_nodes}] build={build_sec:.1f}s, 6-out query={query_6_ms:.2f}ms, Gam med={g['median']*100:.2f}%, mean={g['mean']*100:.2f}%, P90={g['p90']*100:.2f}%, max={g['max']*100:.2f}%", flush=True)
    return res


def run_bates_n14_gate_audit():
    """S4: Measure exact Bates N=14 Gate G2 across training box and OOS test box."""
    print("[4/5] Auditing Bates 10D N=14 Gate G2 on training box vs. OOS test box...", flush=True)
    torch.set_num_threads(4)
    with open(cpb.DEFAULT_BATES_PARAM_JSON) as f:
        jb = json.load(f)
    box = cpb.BatesParamBox(**jb["box"])
    dom = cvpinn.Domain(v_max=1.0)

    def _check_box(n_pts, lo_hi_dict, seed):
        gen = torch.Generator().manual_seed(seed)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n_pts, generator=gen)
        x = u(-2.5, 2.5)
        v = u(0.0, 1.0)
        tau = u(0.02, 2.0)
        kap = u(*lo_hi_dict["kappa"])
        tht = u(*lo_hi_dict["theta"])
        xi = u(*lo_hi_dict["xi"])
        rho = u(*lo_hi_dict["rho"])
        lam = u(*lo_hi_dict["lam"])
        muj = u(*lo_hi_dict["mu_j"])
        sigj = u(*lo_hi_dict["sig_j"])

        # Exact analytic Merton PIDE residual: L_Merton[b^(N)] + S_Bates = -R_N (the truncation remainder!)
        # Compute directly via autograd on b^(N) (with exact Gaussian shift E[b^(N)(x+J)] via exact shift property:
        # E_J[b(x_n + J, w_n)] = b(x_{n+1}, w_{n+1})!). So exact analytic L_Bates[b^(N)] + S_Bates = -lam * p_{N-1}(lam*tau) * b(x_N, w_N)!
        lt = lam * tau
        kb = cpb.k_bar_tensor(muj, sigj)
        x_drift = x - lt * kb
        j_shift = muj + 0.5 * (sigj ** 2)
        w_base = cp8.total_variance_param(v, tau, kap, tht, "expected")
        N = box.n_merton
        log_lt = torch.log(torch.clamp(lt, min=1e-30))
        p_nm1 = torch.where(lt > 0, torch.exp(-lt + (N - 1) * log_lt - bmod.LOG_FACT[N - 1]), torch.zeros_like(lt))
        x_N = x_drift + N * j_shift
        w_N = w_base + N * (sigj ** 2)
        rem_exact = (lam * p_nm1 * cvpinn.bs_call(x_N, w_N)).abs()
        return {
            "n_merton": int(N),
            "n_pts": int(n_pts),
            "max_truncation_remainder": float(rem_exact.max().item()),
            "p99_truncation_remainder": float(torch.quantile(rem_exact, 0.99).item()),
            "median_truncation_remainder": float(torch.median(rem_exact).item()),
            "max_lam_tau": float(lt.max().item()),
            "max_k_bar": float(kb.max().item()),
        }

    train_dict = {
        "kappa": (box.kappa_min, box.kappa_max), "theta": (box.theta_min, box.theta_max),
        "xi": (box.xi_min, box.xi_max), "rho": (box.rho_min, box.rho_max),
        "lam": (box.lam_min, box.lam_max), "mu_j": (box.mu_j_min, box.mu_j_max), "sig_j": (box.sig_j_min, box.sig_j_max),
    }
    oos_dict = {
        "kappa": (0.8, 6.0), "theta": (0.02, 0.16), "xi": (0.25, 1.40), "rho": (-0.92, -0.35),
        "lam": (0.10, 1.50), "mu_j": (-0.20, -0.04), "sig_j": (0.06, 0.20),
    }
    tr_res = _check_box(5000, train_dict, seed=42)
    oos_res = _check_box(5000, oos_dict, seed=43)
    print(f"  [Bates N=14] saved JSON gate2={jb.get('gate2_param_bates'):.3e}; 5k-pt train max={tr_res['max_truncation_remainder']:.3e} (p99={tr_res['p99_truncation_remainder']:.3e}); OOS max={oos_res['max_truncation_remainder']:.3e}", flush=True)
    return {
        "saved_json_gate2_param_bates": float(jb.get("gate2_param_bates")),
        "saved_json_gate2_v0_source": float(jb.get("gate2_v0_source")),
        "saved_json_gate3_param_bates": float(jb.get("gate3_param_bates")),
        "remainder_included_in_source": False,
        "train_box_5k": tr_res,
        "oos_box_5k": oos_res,
    }


def run_fp32_5seed():
    """R5: Run paired n=5 float32 sweep (seeds 0..4 for CV-Base; seed 0 cached) in parallel."""
    print("[5/5] Running paired n=5 float32 vs float64 sweep (seeds 0..4, 4 workers)...", flush=True)
    p2_t = [P2.kappa, P2.theta, P2.xi, P2.rho]
    jobs = [
        {"job_key": f"probe_fp32_M3_sech_m_s{s}", "group": "probe_fp32", "arm": "M3_sech_m", "seed": s, "heston_params": p2_t, "dtype": "float32"}
        for s in range(5)
    ]
    res_map = r1._run_pool(jobs, max_workers=4)
    with open(os.path.join("runs", "cs54539_revision_report.json")) as f:
        rev = json.load(f)
    fp64_rows = [r for r in rev["phase2"]["n10_shootout"]["M3_sech_m"]["per_seed"] if r["seed"] < 5]

    fp32_rows = []
    for s in range(5):
        r = res_map[f"probe_fp32_M3_sech_m_s{s}"]
        fp32_rows.append({
            "seed": s,
            "c": r["buckets"]["overall"]["c"]["rel_rmse"],
            "gam": r["buckets"]["overall"]["gam"]["rel_rmse"],
            "cxv": r["buckets"]["overall"]["cxv"]["rel_rmse"],
            "cv": r["buckets"]["overall"]["cv"]["rel_rmse"],
            "cvv": r["buckets"]["overall"]["cvv"]["rel_rmse"],
            "core_neg_gam": int(r["arb"]["neg_gam_core_count"]),
            "core_cal": int(r["arb"]["cal_viol_core_count"]),
            "pde_res": r["final_weighted_pde_res_l2"],
            "train_sec": r["train_sec"],
        })
    g32 = [r["gam"] for r in fp32_rows]
    g64 = [r["gam"] for r in fp64_rows]
    v32 = [r["cxv"] for r in fp32_rows]
    v64 = [r["cxv"] for r in fp64_rows]
    st_gam = r1.paired_stats(g32, g64)
    st_cxv = r1.paired_stats(v32, v64)
    t_stat, t_p = ttest_rel(g32, g64)
    print(
        f"  [float32 n=5] Gam={np.mean(g32)*100:.2f}+/-{np.std(g32,ddof=1)*100:.2f}% vs float64={np.mean(g64)*100:.2f}+/-{np.std(g64,ddof=1)*100:.2f}% "
        f"(diff={st_gam['mean_diff']*100:+.2f}pp, Wilcoxon p={st_gam['wilcoxon_p_exact']:.4f}, paired t p={t_p:.4f}, time={np.mean([r['train_sec'] for r in fp32_rows]):.1f}s)",
        flush=True,
    )
    return {
        "n": 5,
        "fp32_per_seed": fp32_rows,
        "fp64_per_seed_s0_4": fp64_rows,
        "fp32_gam_mean": float(np.mean(g32)), "fp32_gam_sd": float(np.std(g32, ddof=1)),
        "fp64_gam_mean": float(np.mean(g64)), "fp64_gam_sd": float(np.std(g64, ddof=1)),
        "fp32_cxv_mean": float(np.mean(v32)), "fp32_cxv_sd": float(np.std(v32, ddof=1)),
        "fp64_cxv_mean": float(np.mean(v64)), "fp64_cxv_sd": float(np.std(v64, ddof=1)),
        "fp32_time_mean": float(np.mean([r["train_sec"] for r in fp32_rows])),
        "fp32_core_neg_gam_mean": float(np.mean([r["core_neg_gam"] for r in fp32_rows])),
        "fp32_pde_res_mean": float(np.mean([r["pde_res"] for r in fp32_rows])),
        "paired_gam_fp32_minus_fp64": st_gam,
        "paired_cxv_fp32_minus_fp64": st_cxv,
        "paired_t_gam_p": float(t_p),
    }


def main():
    t0 = time.perf_counter()
    out = {
        "ntk_multi_batch_init": run_ntk_multi_batch_init(),
        "stats_and_corner": run_stats_and_corner_audit(),
        "chebyshev_trainbox_6out": run_chebyshev_trainbox_6outputs(),
        "bates_n14_gate": run_bates_n14_gate_audit(),
        "fp32_5seed": run_fp32_5seed(),
    }
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ALL DONE] Saved Round-2 diagnostics -> {OUT_JSON} in {out['elapsed_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
