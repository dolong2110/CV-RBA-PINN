"""run_paper1_review_experiments.py — Targeted CPU ablations & completions addressing
Paper 1 pre-submission reviews (Tab 1 & Tab 2):
  Group 1: Complete seeds 1-2 for matched CV-Base, CV+RBA, CV+Corner (full n=10 fresh suites & all-Greek stats)
  Group 2: Unconfound Table 5 (M1_noz_m, B0_6in_m, A0_smooth_6in_m; n=3, matched 4x80)
  Group 3: Mechanism controls for eta: parameter-free share s = v*beta/w_exp (n=5) & rescaled c=0.1, c=10 (n=3)
  Group 4: True L0(0) != 1 Gen-SLV (L0(tau) = 1.25 + 0.15*sin(2*tau)) matched vs unmatched carrier (n=3)
           + B0_slv_gen Seed 2 (n=3 complete)

Each job caches independently under runs/paper1_review_experiments/jobs/.
Summary written to runs/paper1_review_experiments_report.json.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src", "scripts/experiments", "scripts/studies"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.stats import norm
import torch

torch.set_default_dtype(torch.float64)

import cvpinn
import cvpinn_m3 as m3
import cvpinn_slv as slvmod
import cvpinn_td as tdmod
import cvpinn_tier2 as t2
import heston_grid_vec as hgv
import cs54539_revisions as r1mod
import paper1_jcp_pde_study as p1s

GKEYS = ("c", "cx", "gam", "cv", "cxv", "cvv")
P2 = cvpinn.Heston(1.5, 0.04, 0.5, -0.7)
OUT_DIR = ROOT / "runs/paper1_review_experiments"
JOB_DIR = OUT_DIR / "jobs"
CKPT_DIR = OUT_DIR / "checkpoints"


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-30))


def extended_val_scores(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict:
    """Computes overall, 35-slice macro average, 4 complementary (tau,v) slices, and zeta-binned validation Gamma."""
    overall = {k: rel_l2(pred[k], ref[k]) for k in GKEYS}
    macro = {}
    for k in GKEYS:
        errs = [rel_l2(pred[k][it, iv, :], ref[k][it, iv, :]) for it in range(7) for iv in range(5)]
        macro[k] = float(np.mean(errs))
    slices = {
        "short_low_var": (slice(0, 3), slice(0, 2)),
        "short_mod_var": (slice(0, 3), slice(2, 5)),
        "long_low_var":  (slice(3, 7), slice(0, 2)),
        "long_mod_var":  (slice(3, 7), slice(2, 5)),
        "low_var_all":   (slice(None), slice(0, 2)),
        "mod_var_all":   (slice(None), slice(2, 5)),
    }
    slice_gam = {nm: rel_l2(pred["gam"][st, sv, :], ref["gam"][st, sv, :]) for nm, (st, sv) in slices.items()}

    # Validation grid zeta-bin breakdown (using P2 kappa*theta = 0.06)
    taus = np.broadcast_to(np.asarray(hgv.EVAL_TAUS)[:, None, None], pred["gam"].shape)
    vs = np.broadcast_to(np.asarray(hgv.EVAL_VS)[None, :, None], pred["gam"].shape)
    zeta = vs / (P2.kappa * P2.theta * taus)
    zeta_bins = {}
    for bname, mask in [
        ("zeta_lt_05", zeta < 0.5),
        ("zeta_05_2", (zeta >= 0.5) & (zeta < 2.0)),
        ("zeta_2_10", (zeta >= 2.0) & (zeta < 10.0)),
        ("zeta_ge_10", zeta >= 10.0),
    ]:
        zeta_bins[bname] = {
            "n_pts": int(mask.sum()),
            "gam": rel_l2(pred["gam"][mask], ref["gam"][mask]),
        }
    return {"overall": overall, "macro_35slice": macro, "slice_gam": slice_gam, "val_zeta_bins": zeta_bins}


def score_fresh_extended(price_fn, suites: dict) -> dict:
    """Evaluates all 6 Greeks on offgrid, fixed_strike, corner (+ 450 strictly new corner pts, v=0, (0,0.005), zeta bins)."""
    out = {}
    val_taus = set(hgv.EVAL_TAUS)
    val_vs = set(hgv.EVAL_VS)
    for sname in ("offgrid", "fixed_strike", "corner"):
        s = suites[sname]
        pr = r1mod.eval_price_fn_points(price_fn, s["x"], s["v"], s["tau"])
        rec = {k: rel_l2(pr[k], s["ref"][k]) for k in GKEYS}
        if sname == "corner":
            is_ov = np.array([(float(t) in val_taus and float(v) in val_vs) for t, v in zip(s["tau"], s["v"])])
            zeta = s["v"] / (P2.kappa * P2.theta * s["tau"])
            v0_m = s["v"] == 0.0
            v0_t005 = v0_m & (np.abs(s["tau"] - 0.005) < 1e-12)
            rec["gam_strictly_new_450"] = rel_l2(pr["gam"][~is_ov], s["ref"]["gam"][~is_ov])
            rec["gam_v0"] = rel_l2(pr["gam"][v0_m], s["ref"]["gam"][v0_m])
            rec["gam_v0_tau0005"] = rel_l2(pr["gam"][v0_t005], s["ref"]["gam"][v0_t005])
            rec["zeta_bins"] = {
                "v0": rel_l2(pr["gam"][v0_m], s["ref"]["gam"][v0_m]),
                "0_to_05": rel_l2(pr["gam"][(zeta > 0) & (zeta < 0.5)], s["ref"]["gam"][(zeta > 0) & (zeta < 0.5)]),
                "05_to_2": rel_l2(pr["gam"][(zeta >= 0.5) & (zeta < 2.0)], s["ref"]["gam"][(zeta >= 0.5) & (zeta < 2.0)]),
                "2_to_10": rel_l2(pr["gam"][(zeta >= 2.0) & (zeta < 10.0)], s["ref"]["gam"][(zeta >= 2.0) & (zeta < 10.0)]),
                "ge_10": rel_l2(pr["gam"][zeta >= 10.0], s["ref"]["gam"][zeta >= 10.0]),
            }
        out[sname] = rec
    return out


def _run_lbfgs_counted(net, loss_fn, max_iter: int, history_size: int = 80):
    """Strong-Wolfe L-BFGS with NaN/Inf safe rollback + exact eval/iter accounting."""
    eval_cnt = [0]
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_loss = [float("inf")]

    opt = torch.optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
    )

    def closure():
        opt.zero_grad()
        eval_cnt[0] += 1
        loss = loss_fn()
        val = float(loss.detach().item())
        if math.isfinite(val) and val < best_loss[0]:
            best_loss[0] = val
            for k, v in net.state_dict().items():
                best_state[k].copy_(v.detach())
        if not math.isfinite(val):
            return torch.tensor(1e12, dtype=loss.dtype, requires_grad=True)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:
        pass
    net.load_state_dict(best_state)
    return {"best_loss": best_loss[0], "n_evals": eval_cnt[0]}


def run_matched_p2_worker(job: dict) -> dict:
    """Runs any matched-budget 4x80 P2 arm (1200 Adam + 2x350 L-BFGS, N_base=8192, N_rar=2048)."""
    job_key = job["job_key"]
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    jcache = JOB_DIR / f"{job_key}.pkl"
    if jcache.exists():
        with open(jcache, "rb") as f:
            return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)

    arm = job["arm"]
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
    sech_alpha = 0.35

    payoff = lambda xx: torch.relu(torch.exp(xx) - 1.0)
    smooth_payoff = lambda xx: 0.02 * torch.nn.functional.softplus((torch.exp(xx) - 1.0) / 0.02)

    # Construct architecture & price_fn cleanly
    is_b0_6in = (arm == "B0_6in_m")
    is_a0_sm6 = (arm == "A0_smooth_6in_m")
    is_m1_noz = (arm == "M1_noz_m")
    use_rba = (arm == "M3_rba_m")
    use_corner = (arm == "M3_corner_m")
    use_share = (arm == "M3_share_m")
    corner_scale = job.get("corner_scale", 1.0)  # 1.0, 0.1, or 10.0

    def _six_feats(x, v, tau):
        return t2.smooth_features(x, v, tau, p, dom, kind="expected", use_z=True, extra_scales=True, z2=False, is_td=False)

    if is_b0_6in:
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        price_fn = lambda x, v, tau: net(_six_feats(x, v, tau))
        u = None
    elif is_a0_sm6:
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")
        price_fn = lambda x, v, tau: smooth_payoff(x) + tau * net(_six_feats(x, v, tau))
        u = None
    elif is_m1_noz:
        net = m3.FlexMlp(3, width=80, depth=4, act="tanh")
        u = lambda x, v, tau: tau * net(cvpinn.base_features(x, v, tau, dom))
        price_fn = cvpinn.make_price(u, p, "expected")
    else:
        n_in = 7 if (use_corner or use_share or corner_scale != 1.0) else 6
        net = m3.FlexMlp(n_in, width=80, depth=4, act="tanh")
        def u(x, v, tau):
            feats = _six_feats(x, v, tau)
            if use_share:
                # Parameter-free variance share s = v*beta(tau) / w_exp(v, tau) in [0, 1)
                be = cvpinn.beta(tau, p)
                w_raw = cvpinn.total_variance(v, tau, p, "expected")
                s_feat = (v * be) / torch.clamp(w_raw, min=1e-30)
                feats.append(2.0 * s_feat - 1.0)  # centered in [-1, 1] like tanh features
            elif use_corner or corner_scale != 1.0:
                feats.append(torch.tanh(v / (corner_scale * p.kappa * p.theta * tau + 1e-4)))
            w_raw = cvpinn.total_variance(v, tau, p, "expected")
            z = x / torch.sqrt(torch.clamp(w_raw, min=1e-30))
            env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z, -40.0, 40.0))
            return tau * env * net(feats)
        price_fn = cvpinn.make_price(u, p, "expected")

    def _op_res(x, v, tau, src_cached=None):
        if is_b0_6in or is_a0_sm6:
            return cvpinn.operator(price_fn, x, v, tau, p)
        src = cvpinn.source(x, v, tau, p, "expected") if src_cached is None else src_cached
        return cvpinn.operator(u, x, v, tau, p) - src

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-4)
    t0 = time.perf_counter()

    if use_rba:
        fx, fv, ft = t2.sample_stratified_z(4096, 256, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        fxe, fve, fte = cvpinn.sample_edges(512, dom, gen)
        fsrc = cvpinn.source(fx, fv, ft, p, "expected").detach()
        rba_lam = torch.zeros_like(fx)
        for _ in range(adam_steps):
            r = _op_res(fx, fv, ft, fsrc)
            with torch.no_grad():
                ar = r.detach().abs()
                rba_lam = 0.999 * rba_lam + 0.01 * ar / (ar.max() + 1e-12)
                w_rba = (1.0 + rba_lam) / torch.sqrt(fv + 0.02)
                w_rba = w_rba / torch.sqrt((w_rba ** 2).mean() + 1e-30)
            loss = ((w_rba * r) ** 2).mean() + (u(fxe, fve, fte) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    else:
        for _ in range(adam_steps):
            x, v, tau = t2.sample_stratified_z(1536, 96, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = _op_res(x, v, tau)
            if is_b0_6in:
                x0, v0, _ = cvpinn.sample_with_vmin(384, 0, dom, gen)
                t0_z = torch.zeros_like(x0)
                loss = (r ** 2).mean() + 100.0 * ((price_fn(x0, v0, t0_z) - payoff(x0)) ** 2).mean() + ((price_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
            elif is_a0_sm6:
                loss = (r ** 2).mean() + ((price_fn(xe, ve, te) - smooth_payoff(xe)) ** 2).mean()
            else:
                with torch.no_grad():
                    rw = 1.0 / torch.sqrt(v + 0.02)
                    rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
                loss = ((rw * r) ** 2).mean() + (u(xe, ve, te) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    total_evals = 0
    for rd in range(1, lbfgs_rounds + 1):
        lx, lv, lt = t2.sample_stratified_z(n_base, 512, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        if rd >= 2:
            xp, vp, tp = t2.sample_stratified_z(n_base * 3, 1536, p, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            scs = []
            for i0 in range(0, len(xp), 4096):
                sl = slice(i0, i0 + 4096)
                rc = _op_res(xp[sl], vp[sl], tp[sl])
                with torch.no_grad():
                    if is_b0_6in or is_a0_sm6:
                        scs.append(rc.detach().abs())
                    else:
                        scs.append(((1.0 / torch.sqrt(vp[sl] + 0.02)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=n_rar).indices
            lx = torch.cat([lx, xp[top_i].detach()])
            lv = torch.cat([lv, vp[top_i].detach()])
            lt = torch.cat([lt, tp[top_i].detach()])
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)

        if is_b0_6in:
            lx0, lv0, _ = cvpinn.sample_with_vmin(2048, 0, dom, gen)
            lt0 = torch.zeros_like(lx0)
            pay0 = payoff(lx0).detach()
            paye = payoff(lxe).detach()
            def lloss():
                return (_op_res(lx, lv, lt) ** 2).mean() + 100.0 * ((price_fn(lx0, lv0, lt0) - pay0) ** 2).mean() + ((price_fn(lxe, lve, lte) - paye) ** 2).mean()
        elif is_a0_sm6:
            paye = smooth_payoff(lxe).detach()
            def lloss():
                return (_op_res(lx, lv, lt) ** 2).mean() + ((price_fn(lxe, lve, lte) - paye) ** 2).mean()
        else:
            src_c = cvpinn.source(lx, lv, lt, p, "expected").detach()
            if use_rba:
                r0 = _op_res(lx, lv, lt, src_c).detach().abs()
                lw_raw = (1.0 + 0.5 * r0 / (r0.mean() + 1e-12)) / torch.sqrt(lv + 0.02)
                lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            else:
                lw_raw = 1.0 / torch.sqrt(lv + 0.02)
                lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = _op_res(lx, lv, lt, src_c)
                return ((lw * rl) ** 2).mean() + (u(lxe, lve, lte) ** 2).mean()

        linfo = _run_lbfgs_counted(net, lloss, lbfgs_per_round, history_size=80)
        total_evals += linfo["n_evals"]

    train_sec = time.perf_counter() - t0

    # Save checkpoint for Group 1 seeds 1-2 & CV+Share
    if job.get("save_ckpt", False):
        torch.save({"arm": arm, "seed": seed, "state_dict": net.state_dict()}, CKPT_DIR / f"{job_key}.pt")

    # Full validation + arbitrage + fresh suites evaluation
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    ref = {k: d_p2[k] for k in GKEYS}
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = p1s.audit_full_arbitrage(pred, ref, xg)
    ext_val = extended_val_scores(pred, ref)

    with open(ROOT / "runs/cs54539_revisions/p2_fresh_test_suites.pkl", "rb") as f:
        suites = pickle.load(f)
    fresh = score_fresh_extended(price_fn, suites)

    # Final weighted PDE residual on fixed audit batch (seed 999)
    gen_tr = torch.Generator().manual_seed(999)
    xr, vr, tr = t2.sample_stratified_z(4096, 256, p, dom, gen_tr, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
    rw_tr = 1.0 / torch.sqrt(vr + 0.02)
    rw_tr = (rw_tr / torch.sqrt((rw_tr ** 2).mean() + 1e-30)).detach()
    r_fin = _op_res(xr, vr, tr).detach()
    fin_wres = float(torch.sqrt(((rw_tr * r_fin) ** 2).mean()).item())

    out_rec = {
        "job_key": job_key,
        "arm": arm,
        "group": job["group"],
        "seed": seed,
        "n_params": m3.count_parameters(net),
        "train_sec": round(train_sec, 2),
        "lbfgs_evals": int(total_evals),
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


class GenHestonSLVOffset(p1s.GenHestonSLV):
    """Generalized non-affine 2D Heston-SLV with TRUE L0(0) != 1:
    L0(tau) = atm_base + atm_amp * sin(2*tau), e.g., atm_base = 1.25 => L0(0) = 1.25 (L0(0)^2 = 1.5625 != 1!).
    """
    def __init__(self, atm_base=1.25, atm_amp=0.15, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7, skew_amp=0.25, decay=0.5, tau_max=2.0, n_cheb=64):
        self.atm_base = atm_base
        self.kappa, self.theta, self.xi, self.rho = kappa, theta, xi, rho
        self.atm_amp, self.skew_amp, self.decay, self.tau_max = atm_amp, skew_amp, decay, tau_max
        s, d_s = tdmod._cheb_diff_matrix(n_cheb)
        taus = 0.5 * tau_max * (1.0 + s)
        d_tau = (2.0 / tau_max) * d_s
        l0_sq = (atm_base + atm_amp * np.sin(2.0 * taus)) ** 2
        mat_b = taus[:, None] * d_tau + np.diag(1.0 + kappa * taus)
        rhs_b = l0_sq.copy()
        mat_b[-1, :] = 0.0; mat_b[-1, -1] = 1.0; rhs_b[-1] = l0_sq[-1]  # bt(0) = L0(0)^2 = atm_base^2!
        bt_vals = np.linalg.solve(mat_b, rhs_b)
        mat_a = taus[:, None] * d_tau + 2.0 * np.eye(n_cheb + 1)
        rhs_a = kappa * theta * bt_vals
        mat_a[-1, :] = 0.0; mat_a[-1, -1] = 1.0; rhs_a[-1] = 0.5 * kappa * theta * l0_sq[-1]
        at_vals = np.linalg.solve(mat_a, rhs_a)
        self.bt_coeffs = tdmod._values_to_cheb_coeffs(bt_vals)
        self.at_coeffs = tdmod._values_to_cheb_coeffs(at_vals)

    def l0_np(self, tau):
        return self.atm_base + self.atm_amp * math.sin(2.0 * float(tau))

    def l0_t(self, tau):
        return self.atm_base + self.atm_amp * torch.sin(2.0 * tau)


def run_gen_slv_worker(job: dict) -> dict:
    """Runs Group 4: true L0(0)=1.25!=1 matched ODE carrier vs unmatched L0=1 carrier, plus B0_slv_gen Seed 2."""
    job_key = job["job_key"]
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    jcache = JOB_DIR / f"{job_key}.pkl"
    if jcache.exists():
        with open(jcache, "rb") as f:
            return pickle.load(f)

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)

    arm = job["arm"]
    seed = int(job["seed"])
    ref_fine = job["ref_fine"]
    atm_base = float(job["atm_base"])
    gslv = GenHestonSLVOffset(atm_base=atm_base) if abs(atm_base - 1.0) > 1e-9 else p1s.GenHestonSLV()
    dom = cvpinn.Domain(v_max=0.5)
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()

    if arm == "B0_slv_gen":
        net = m3.FlexMlp(3, width=80, depth=4, act="tanh")
        c_fn = lambda x, v, tau: net(cvpinn.base_features(x, v, tau, dom))
        payoff = lambda x: torch.relu(torch.exp(x) - 1.0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
        for _ in range(2000):
            x, v, tau = t2.sample_stratified_z(1536, 96, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            x0, v0, _ = cvpinn.sample_with_vmin(384, 0, dom, gen)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            loss = (
                (slvmod.operator_slv(c_fn, x, v, tau, gslv) ** 2).mean()
                + 100.0 * ((c_fn(x0, v0, torch.zeros_like(x0)) - payoff(x0)) ** 2).mean()
                + ((c_fn(xe, ve, te) - payoff(xe)) ** 2).mean()
            )
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        lx, lv, lt = t2.sample_stratified_z(10240, 640, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
        lx0, lv0, _ = cvpinn.sample_with_vmin(2048, 0, dom, gen); lt0 = torch.zeros_like(lx0); pay0 = payoff(lx0).detach()
        lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen); pay_e = payoff(lxe).detach()
        def lloss():
            return (slvmod.operator_slv(c_fn, lx, lv, lt, gslv) ** 2).mean() + 100.0 * ((c_fn(lx0, lv0, lt0) - pay0) ** 2).mean() + ((c_fn(lxe, lve, lte) - pay_e) ** 2).mean()
        _run_lbfgs_counted(net, lloss, 600, history_size=80)
        price_fn = c_fn
    else:
        use_matched_ode = (arm == "CV_SLV_L0125_matched")
        net = m3.FlexMlp(6, width=80, depth=4, act="tanh")

        def w_carrier_fn(v, tau):
            if use_matched_ode:
                return gslv.w_gen_t(v, tau)
            return cvpinn.total_variance(v, tau, P2, "expected")

        def src_fn(x, v, tau):
            if use_matched_ode:
                return gslv.source_gen(x, v, tau)
            # Exact source for UNMATCHED L0=1 carrier: -L_SLV[b(x, w_exp)]
            w_s = torch.clamp(cvpinn.total_variance(v, tau, P2, "expected"), min=1e-30)
            s = torch.sqrt(w_s)
            d1 = x / s + 0.5 * s
            d2 = d1 - s
            nd2 = torch.where(torch.abs(d2) <= 38.0, cvpinn.npdf(d2), torch.zeros_like(d2))
            b_gam = nd2 / s
            b_xw = -d2 * nd2 / (2.0 * w_s)
            b_ww = nd2 * (d1 * d2 - 1.0) / (4.0 * w_s * s)
            be = cvpinn.beta(tau, P2)
            lev = gslv.lev_t(x, tau)
            return (
                0.5 * (lev * lev - 1.0) * v * b_gam
                + gslv.rho * gslv.xi * lev * v * be * b_xw
                + 0.5 * (gslv.xi ** 2) * v * (be ** 2) * b_ww
            )

        def u_fn(x, v, tau):
            feats = cvpinn.base_features(x, v, tau, dom)
            feats.append(torch.tanh(v / 0.02))
            feats.append(torch.tanh(tau / 0.05))
            w_s = torch.clamp(w_carrier_fn(v, tau), min=1e-30)
            z = x / torch.sqrt(w_s)
            feats.append(torch.tanh(0.5 * z))
            env = 1.0 / torch.cosh(torch.clamp(0.35 * z, -40.0, 40.0))
            return tau * env * net(feats)

        price_fn = lambda x, v, tau: cvpinn.bs_call(x, w_carrier_fn(v, tau)) + u_fn(x, v, tau)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
        for _ in range(2000):
            x, v, tau = t2.sample_stratified_z(1536, 96, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            xe, ve, te = cvpinn.sample_edges(192, dom, gen)
            r = slvmod.operator_slv(u_fn, x, v, tau, gslv) - src_fn(x, v, tau)
            with torch.no_grad():
                rw = 1.0 / torch.sqrt(v + 0.02)
                rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
            loss = ((rw * r) ** 2).mean() + (u_fn(xe, ve, te) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for rd in range(1, 3):
            lx, lv, lt = t2.sample_stratified_z(10240, 640, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
            if rd >= 2:
                xp, vp, tp = t2.sample_stratified_z(32768, 2048, P2, dom, gen, z_frac=0.60, z_max=5.0, v_power=2.5, t_power=2.2)
                scs = []
                for i0 in range(0, len(xp), 8192):
                    sli = slice(i0, i0 + 8192)
                    rc = slvmod.operator_slv(u_fn, xp[sli], vp[sli], tp[sli], gslv) - src_fn(xp[sli], vp[sli], tp[sli])
                    with torch.no_grad():
                        scs.append(((1.0 / torch.sqrt(vp[sli] + 0.02)) * rc.detach()).abs())
                top_i = torch.topk(torch.cat(scs), k=2560).indices
                lx = torch.cat([lx, xp[top_i].detach()]); lv = torch.cat([lv, vp[top_i].detach()]); lt = torch.cat([lt, tp[top_i].detach()])
            lxe, lve, lte = cvpinn.sample_edges(1024, dom, gen)
            src_c = src_fn(lx, lv, lt).detach()
            lw_raw = 1.0 / torch.sqrt(lv + 0.02)
            lw = (lw_raw / torch.sqrt((lw_raw ** 2).mean() + 1e-30)).detach()
            def lloss():
                rl = slvmod.operator_slv(u_fn, lx, lv, lt, gslv) - src_c
                return ((lw * rl) ** 2).mean() + (u_fn(lxe, lve, lte) ** 2).mean()
            _run_lbfgs_counted(net, lloss, 600, history_size=80)

    tsec = time.perf_counter() - t0
    pred = p1s.evaluate_all_greeks_and_theta(price_fn, xg)
    bks, arb, dist = p1s.audit_full_arbitrage(pred, ref_fine, xg)
    out_rec = {
        "job_key": job_key,
        "arm": arm,
        "group": "group4_gen_slv",
        "seed": seed,
        "atm_base": atm_base,
        "n_params": m3.count_parameters(net),
        "train_sec": round(tsec, 2),
        "buckets": bks,
        "arb": arb,
    }
    with open(str(jcache) + ".tmp", "wb") as f:
        pickle.dump(out_rec, f)
    os.replace(str(jcache) + ".tmp", jcache)
    return out_rec


def _dispatch(job: dict) -> dict:
    if job["worker"] == "matched_p2":
        return run_matched_p2_worker(job)
    return run_gen_slv_worker(job)


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JOB_DIR.mkdir(parents=True, exist_ok=True)

    # First build/cache the converged 800x400 2D ADI oracle for true L0(0)=1.25!=1 AND L0(0)=1 Gen-SLV!
    d_p2 = np.load(ROOT / "runs/ref_grids/P2.npz")
    xg = d_p2["x_grid"]
    gslv_125_cache = OUT_DIR / "gen_slv_l0125_adi800.pkl"
    if gslv_125_cache.exists():
        with open(gslv_125_cache, "rb") as f:
            gslv_125_data = pickle.load(f)
    else:
        print("[Prep] Solving 800x400 2D ADI oracle for L0(tau) = 1.25 + 0.15*sin(2*tau)...", flush=True)
        gslv_125 = GenHestonSLVOffset(atm_base=1.25)
        ref_125, sec_125 = slvmod.eval_adi_slv_on_grid(gslv_125, xg, nx=800, nv=400, dt_scale=2, rannacher_steps=4)
        # Also evaluate u=0 carrier errors (matched ODE vs unmatched L0=1)
        pfn_u0_matched = lambda x, v, tau: cvpinn.bs_call(x, gslv_125.w_gen_t(v, tau))
        pfn_u0_unmatched = lambda x, v, tau: cvpinn.bs_call(x, cvpinn.total_variance(v, tau, P2, "expected"))
        pr_m = t2.evaluate_all_greeks(pfn_u0_matched, xg)
        pr_u = t2.evaluate_all_greeks(pfn_u0_unmatched, xg)
        gslv_125_data = {
            "ref_800": ref_125,
            "adi_sec": sec_125,
            "u0_matched": {k: rel_l2(pr_m[k], ref_125[k]) for k in GKEYS},
            "u0_unmatched": {k: rel_l2(pr_u[k], ref_125[k]) for k in GKEYS},
        }
        with open(gslv_125_cache, "wb") as f:
            pickle.dump(gslv_125_data, f)
        print(f"  [L0(0)=1.25 u=0] matched Gam={gslv_125_data['u0_matched']['gam']*100:.2f}% | unmatched Gam={gslv_125_data['u0_unmatched']['gam']*100:.2f}%", flush=True)

    gslv_100_cache = OUT_DIR / "gen_slv_l0100_adi800.pkl"
    if gslv_100_cache.exists():
        with open(gslv_100_cache, "rb") as f:
            gslv_100_data = pickle.load(f)
    else:
        print("[Prep] Solving 800x400 2D ADI oracle for L0(tau) = 1.00 + 0.15*sin(2*tau) (u=0 + B0 seed2)...", flush=True)
        gslv_100 = p1s.GenHestonSLV()
        ref_100, sec_100 = slvmod.eval_adi_slv_on_grid(gslv_100, xg, nx=800, nv=400, dt_scale=2, rannacher_steps=4)
        pfn_u0_100 = lambda x, v, tau: cvpinn.bs_call(x, gslv_100.w_gen_t(v, tau))
        pr_100 = t2.evaluate_all_greeks(pfn_u0_100, xg)
        gslv_100_data = {
            "ref_800": ref_100,
            "adi_sec": sec_100,
            "u0_matched": {k: rel_l2(pr_100[k], ref_100[k]) for k in GKEYS},
        }
        with open(gslv_100_cache, "wb") as f:
            pickle.dump(gslv_100_data, f)
        print(f"  [L0(0)=1.00 u=0] matched Gam={gslv_100_data['u0_matched']['gam']*100:.2f}%", flush=True)

    # Build full job queue (33 short CPU jobs, 4 parallel workers)
    jobs = []
    # Group 1: Missing seeds 1-2 of core 3 matched arms (6 jobs)
    for arm in ("M3_sech_m", "M3_rba_m", "M3_corner_m"):
        for s in (1, 2):
            jobs.append({"worker": "matched_p2", "group": "group1_n10_fill", "arm": arm, "seed": s, "job_key": f"g1_{arm}_s{s}", "save_ckpt": True})
    # Group 2: Unconfounded Table 5 controls (9 jobs)
    for arm in ("M1_noz_m", "B0_6in_m", "A0_smooth_6in_m"):
        for s in (0, 1, 2):
            jobs.append({"worker": "matched_p2", "group": "group2_unconfound", "arm": arm, "seed": s, "job_key": f"g2_{arm}_s{s}"})
    # Group 3: eta mechanism controls — parameter-free Share s=v*beta/w_exp (n=5) & rescaled c=0.1, c=10 (n=3) (11 jobs)
    for s in range(5):
        jobs.append({"worker": "matched_p2", "group": "group3_eta_mech", "arm": "M3_share_m", "seed": s, "job_key": f"g3_share_s{s}", "save_ckpt": (s == 0)})
    for c_val, tag in ((0.1, "c01"), (10.0, "c10")):
        for s in (0, 1, 2):
            jobs.append({"worker": "matched_p2", "group": "group3_eta_mech", "arm": f"M3_corner_{tag}", "corner_scale": c_val, "seed": s, "job_key": f"g3_corner_{tag}_s{s}"})
    # Group 4: True L0(0)=1.25!=1 Gen-SLV matched vs unmatched (6 jobs) + B0_slv_gen Seed 2 (1 job)
    for arm in ("CV_SLV_L0125_matched", "CV_SLV_L0125_unmatched"):
        for s in (0, 1, 2):
            jobs.append({"worker": "gen_slv", "group": "group4_gen_slv", "arm": arm, "seed": s, "atm_base": 1.25, "ref_fine": gslv_125_data["ref_800"], "job_key": f"g4_{arm}_s{s}"})
    jobs.append({"worker": "gen_slv", "group": "group4_gen_slv", "arm": "B0_slv_gen", "seed": 2, "atm_base": 1.0, "ref_fine": gslv_100_data["ref_800"], "job_key": "g4_B0_slv_gen_s2"})

    print(f"[Queue] Dispatching {len(jobs)} jobs across 4 parallel workers...", flush=True)
    results = []
    try:
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_dispatch, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                g_pct = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                v_pct = r["buckets"]["overall"]["cxv"]["rel_rmse"] * 100.0
                vg_pct = r["buckets"]["overall"]["cv"]["rel_rmse"] * 100.0
                vo_pct = r["buckets"]["overall"]["cvv"]["rel_rmse"] * 100.0
                print(f"  [DONE {len(results):2d}/{len(jobs)}] {r['job_key']:<30s} | Gam={g_pct:6.2f}% Vanna={v_pct:6.2f}% Vega={vg_pct:5.2f}% Volga={vo_pct:6.2f}% ({r['train_sec']:.0f}s)", flush=True)
    except PermissionError:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_dispatch, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                g_pct = r["buckets"]["overall"]["gam"]["rel_rmse"] * 100.0
                print(f"  [DONE {len(results):2d}/{len(jobs)}] {r['job_key']:<30s} | Gam={g_pct:6.2f}% ({r['train_sec']:.0f}s)", flush=True)

    # Aggregate cleanly by arm
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    summary = {}
    for arm, recs in sorted(by_arm.items()):
        recs = sorted(recs, key=lambda x: x["seed"])
        srec = {"n": len(recs), "seeds": [r["seed"] for r in recs]}
        for k in GKEYS:
            vals = [r["buckets"]["overall"][k]["rel_rmse"] for r in recs]
            srec[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "vals": vals}
        if "fresh_suites" in recs[0]:
            for sn in ("offgrid", "fixed_strike", "corner"):
                vals = [r["fresh_suites"][sn]["gam"] for r in recs]
                srec[f"fresh_{sn}_gam"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "vals": vals}
            srec["fresh_corner_new450_gam"] = {
                "mean": float(np.mean([r["fresh_suites"]["corner"]["gam_strictly_new_450"] for r in recs])),
                "vals": [r["fresh_suites"]["corner"]["gam_strictly_new_450"] for r in recs],
            }
            srec["fresh_corner_v0_gam"] = {
                "mean": float(np.mean([r["fresh_suites"]["corner"]["gam_v0"] for r in recs])),
                "vals": [r["fresh_suites"]["corner"]["gam_v0"] for r in recs],
            }
        summary[arm] = srec

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "gen_slv_l0125_u0": {"matched": gslv_125_data["u0_matched"], "unmatched": gslv_125_data["u0_unmatched"]},
        "gen_slv_l0100_u0": gslv_100_data["u0_matched"],
        "summary_by_arm": summary,
        "all_jobs": [{k: v for k, v in r.items() if k != "ref_fine"} for r in sorted(results, key=lambda x: x["job_key"])],
    }
    out_path = ROOT / "runs/paper1_review_experiments_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[ALL DONE] Wrote {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
