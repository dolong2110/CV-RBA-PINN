"""cvpinn_param_bates.py - Amortized 13D Parametric Bates SVJ (Heston + Merton Jumps) PIDE Surrogate.

Promotes all 7 structural Bates parameters (kappa, theta, xi, rho, lam, mu_j, sig_j) alongside
state (x, v, tau) and 3 boundary-layer scales (tanh(v/0.02), tanh(tau/0.05), tanh(0.5*z_tot)) into a
single 13D neural PIDE surrogate `M3_param_bates_13d` anchored to the exact parameter-explicit
Merton jump-diffusion expected-variance carrier:
    c(x, v, tau; Theta) = b_MJD(x, w_exp(v, tau; kappa, theta); lam, mu_j, sig_j) + tau * sech(0.35*z_tot) * N_phi(...)

Exact mathematical guarantees across all 13 dimensions:
  1. At tau == 0: u_phi == 0 identically, recovering exact intrinsic payoff (e^x - 1)^+.
  2. Gate G3_param_bates == 0.0: At xi == 0 (for ANY jump parameters lam, mu_j, sig_j!), b_MJD solves
     the nonlocal jump-diffusion PIDE identically so S_Bates == 0 and u_phi == 0.
  3. At v == 0: S_Bates(x, 0, tau; Theta) == 0 identically (Feller-violating boundary regularity).
"""
import dataclasses
import math
import os
import time

import numpy as np
import torch

import cvpinn
import cvpinn_bates as bmod
import cvpinn_m3 as m3
import cvpinn_param as cp8
import cvpinn_tier2 as t2
import diff_calibrate as dc
import heston_grid_vec as hgv
import spx_w8
import training_logger as tlog

torch.set_default_dtype(torch.float64)

DEFAULT_BATES_PARAM_CKPT = os.path.join("runs", "bates", "M3_param_bates_13d_seed0.pt")
DEFAULT_BATES_PARAM_JSON = os.path.join("runs", "bates", "M3_param_bates_13d_seed0.json")


@dataclasses.dataclass
class BatesParamBox:
    kappa_min: float = 0.30
    kappa_max: float = 10.50
    theta_min: float = 0.010
    theta_max: float = 0.420
    xi_min: float = 0.10
    xi_max: float = 2.90
    rho_min: float = -0.985
    rho_max: float = -0.15
    lam_min: float = 0.00
    lam_max: float = 2.40
    mu_j_min: float = -0.28
    mu_j_max: float = -0.01
    sig_j_min: float = 0.04
    sig_j_max: float = 0.26
    n_merton: int = 32


def k_bar_tensor(mu_j, sig_j):
    return torch.exp(mu_j + 0.5 * (sig_j ** 2)) - 1.0


def merton_carrier_param(x, v, tau, kap, tht, lam, mu_j, sig_j, n_merton=32):
    """Exact parameter-explicit Merton jump-diffusion call evaluated at w_exp(v, tau; kap, tht)."""
    w_base = cp8.total_variance_param(v, tau, kap, tht, "expected")
    lt = lam * tau
    kb = k_bar_tensor(mu_j, sig_j)
    x_drift = x - lt * kb
    j_shift = mu_j + 0.5 * (sig_j ** 2)
    sj2 = sig_j ** 2

    tot = torch.zeros_like(x)
    lt_safe = torch.clamp(lt, min=1e-30)
    log_lt = torch.log(lt_safe)
    pos_lt = lt > 0.0
    for n in range(n_merton):
        if n == 0:
            pois_w = torch.exp(-lt)
        else:
            pois_w = torch.where(pos_lt, torch.exp(-lt + n * log_lt - bmod.LOG_FACT[n]), torch.zeros_like(lt))
        x_n = x_drift + n * j_shift
        w_n = w_base + n * sj2
        tot = tot + pois_w * cvpinn.bs_call(x_n, w_n)
    return tot


def source_param_bates(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, n_merton=32):
    """Exact nonsingular PIDE residual source S_Bates = -L_Bates[b_MJD(x, w_exp)]."""
    w_base = cp8.total_variance_param(v, tau, kap, tht, "expected")
    b_t = cp8.beta_param(tau, kap)
    lt = lam * tau
    lt_safe = torch.clamp(lt, min=1e-30)
    log_lt = torch.log(lt_safe)
    pos_lt = lt > 0.0
    kb = k_bar_tensor(mu_j, sig_j)
    x_drift = x - lt * kb
    j_shift = mu_j + 0.5 * (sig_j ** 2)
    sj2 = sig_j ** 2

    src = torch.zeros_like(x)
    for n in range(n_merton):
        pois_w = torch.exp(-lt) if n == 0 else torch.where(pos_lt, torch.exp(-lt + n * log_lt - bmod.LOG_FACT[n]), torch.zeros_like(lt))
        x_n = x_drift + n * j_shift
        w_n = torch.clamp(w_base + n * sj2, min=1e-30)
        s_n = torch.sqrt(w_n)
        d1 = x_n / s_n + 0.5 * s_n
        d2 = d1 - s_n
        nd2 = torch.where(torch.abs(d2) <= 38.0, cvpinn.npdf(d2), torch.zeros_like(d2))
        b_xw = -d2 * nd2 / (2.0 * w_n)
        b_ww = nd2 * (d1 * d2 - 1.0) / (4.0 * w_n * s_n)
        term_n = rho * xi * v * b_t * b_xw + 0.5 * (xi ** 2) * v * (b_t ** 2) * b_ww
        src = src + pois_w * term_n
    return src


def bates_param_features(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, dom: cvpinn.Domain, box: BatesParamBox):
    w_exp = cp8.total_variance_param(v, tau, kap, tht, "expected")
    w_tot = torch.clamp(w_exp + lam * tau * (mu_j ** 2 + sig_j ** 2), min=1e-30)
    z_tot = x / torch.sqrt(w_tot)
    feats = [
        x / dom.x_max,
        2.0 * v / dom.v_max - 1.0,
        2.0 * tau / dom.tau_max - 1.0,
        2.0 * (kap - box.kappa_min) / (box.kappa_max - box.kappa_min) - 1.0,
        2.0 * (tht - box.theta_min) / (box.theta_max - box.theta_min) - 1.0,
        xi / box.xi_max,
        2.0 * (rho - box.rho_min) / (box.rho_max - box.rho_min) - 1.0,
        lam / box.lam_max,
        2.0 * (mu_j - box.mu_j_min) / (box.mu_j_max - box.mu_j_min) - 1.0,
        2.0 * (sig_j - box.sig_j_min) / (box.sig_j_max - box.sig_j_min) - 1.0,
        torch.tanh(v / 0.02),
        torch.tanh(tau / 0.05),
        torch.tanh(0.5 * z_tot),
    ]
    return feats, z_tot


def make_u_param_bates(net, dom: cvpinn.Domain, box: BatesParamBox, sech_alpha=0.35):
    def u_fn(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j):
        feats, z_tot = bates_param_features(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, dom, box)
        env = 1.0 / torch.cosh(torch.clamp(sech_alpha * z_tot, -40.0, 40.0))
        return tau * env * net(feats)
    return u_fn


def make_price_param_bates(u_fn, n_merton=32):
    return lambda x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j: (
        merton_carrier_param(x, v, tau, kap, tht, lam, mu_j, sig_j, n_merton=n_merton)
        + u_fn(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j)
    )


def operator_param_bates(fn, x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, clamp_jump_domain=True, x_max=2.5):
    """Vectorized 13D nonlocal Bates SVJ PIDE operator with 16-node Gauss-Hermite jump quadrature."""
    xg, vg, tg = (t.detach().clone().requires_grad_(True) for t in (x, v, tau))
    kp, th, xv, rh, lm, mj, sj = (t.detach() for t in (kap, tht, xi, rho, lam, mu_j, sig_j))
    kb = k_bar_tensor(mj, sj)

    f = fn(xg, vg, tg, kp, th, xv, rh, lm, mj, sj)
    if not f.requires_grad:
        l_diff = torch.zeros_like(f)
    else:
        ones = torch.ones_like(f)
        f_x, f_v, f_tau = torch.autograd.grad(f, (xg, vg, tg), ones, create_graph=True, allow_unused=True)
        f_x = torch.zeros_like(xg) if f_x is None else f_x
        f_v = torch.zeros_like(vg) if f_v is None else f_v
        f_tau = torch.zeros_like(tg) if f_tau is None else f_tau
        if f_x.requires_grad:
            f_xx, f_xv = torch.autograd.grad(f_x, (xg, vg), torch.ones_like(f_x), create_graph=True, allow_unused=True)
            f_xx = torch.zeros_like(xg) if f_xx is None else f_xx
            f_xv = torch.zeros_like(vg) if f_xv is None else f_xv
        else:
            f_xx, f_xv = torch.zeros_like(xg), torch.zeros_like(vg)
        f_vv = cvpinn.grad(f_v, vg)
        l_diff = (
            f_tau
            - 0.5 * vg * (f_xx - f_x)
            - rh * xv * vg * f_xv
            - 0.5 * (xv ** 2) * vg * f_vv
            - kp * (th - vg) * f_v
            + lm * kb * f_x
        )

    n_pts = xg.shape[0]
    gh_n = bmod.GH_NODES.to(xg.device)
    gh_w = bmod.GH_WEIGHTS.to(xg.device)
    n_q = gh_n.shape[0]

    # Parameter-explicit shifts: x_i + mu_j_i + sqrt(2)*sig_j_i*gh_q
    x_shifted = (xg[:, None] + mj[:, None] + math.sqrt(2.0) * sj[:, None] * gh_n[None, :]).reshape(-1)
    rep = lambda t: t[:, None].expand(n_pts, n_q).reshape(-1)
    v_r, t_r = rep(vg), rep(tg)
    kp_r, th_r, xv_r, rh_r, lm_r, mj_r, sj_r = (rep(p) for p in (kp, th, xv, rh, lm, mj, sj))

    if clamp_jump_domain:
        in_dom = x_shifted.abs() <= x_max
        x_clamped = torch.clamp(x_shifted, -x_max, x_max)
        f_sh = torch.where(in_dom, fn(x_clamped, v_r, t_r, kp_r, th_r, xv_r, rh_r, lm_r, mj_r, sj_r), torch.zeros_like(x_shifted))
    else:
        f_sh = fn(x_shifted, v_r, t_r, kp_r, th_r, xv_r, rh_r, lm_r, mj_r, sj_r)

    j_int = (f_sh.reshape(n_pts, n_q) * gh_w[None, :]).sum(dim=1) - f
    return l_diff - lm * j_int


def sample_bates_manifold_collocation(n_int, n_strip, dom: cvpinn.Domain, box: BatesParamBox, gen,
                                      manifold_frac=0.65, z_frac=0.60, z_max=4.5, v_power=2.2, t_power=2.0):
    """Samples 65% along the empirical SPX equity-index Feller-violating + downside-jump ridge and 35% globally."""
    n_tot = n_int + n_strip
    n_man = int(round(n_tot * manifold_frac))
    n_uni = n_tot - n_man

    # 1. Empirical SPX Manifold branch (correlated high-kappa/high-xi Feller-violating ridge + negative jump skew)
    u_k = torch.rand(n_man, generator=gen)
    kap_m = torch.clamp(0.8 + 9.2 * (u_k ** 1.3), box.kappa_min, box.kappa_max)
    # Mix calm/moderate theta (70%) and crisis theta (30%)
    is_cr = torch.rand(n_man, generator=gen) < 0.32
    tht_m = torch.where(
        is_cr,
        0.07 + 0.30 * (torch.rand(n_man, generator=gen) ** 1.4),
        0.015 + 0.10 * (torch.rand(n_man, generator=gen) ** 1.3),
    )
    tht_m = torch.clamp(tht_m, box.theta_min, box.theta_max)
    # Enforce Feller violation 2*kap*tht < xi^2 on most manifold points
    feller_scale = torch.sqrt(2.0 * kap_m * tht_m)
    xi_m = torch.clamp(feller_scale * (1.15 + 1.45 * torch.rand(n_man, generator=gen)), box.xi_min, box.xi_max)
    rho_m = torch.clamp(-0.97 + 0.42 * (torch.rand(n_man, generator=gen) ** 1.4), box.rho_min, box.rho_max)
    lam_m = torch.clamp(2.2 * (torch.rand(n_man, generator=gen) ** 1.5), box.lam_min, box.lam_max)
    muj_m = torch.clamp(-0.24 + 0.21 * torch.rand(n_man, generator=gen), box.mu_j_min, box.mu_j_max)
    sigj_m = torch.clamp(0.05 + 0.19 * torch.rand(n_man, generator=gen), box.sig_j_min, box.sig_j_max)

    # 2. Uniform global box branch (ensures PDE fidelity across entire 13D hypercube)
    def _u(lo, hi):
        return lo + (hi - lo) * torch.rand(n_uni, generator=gen)
    kap = torch.cat([kap_m, _u(box.kappa_min, box.kappa_max)])
    tht = torch.cat([tht_m, _u(box.theta_min, box.theta_max)])
    xi = torch.cat([xi_m, _u(box.xi_min, box.xi_max)])
    rho = torch.cat([rho_m, _u(box.rho_min, box.rho_max)])
    lam = torch.cat([lam_m, _u(box.lam_min, box.lam_max)])
    mu_j = torch.cat([muj_m, _u(box.mu_j_min, box.mu_j_max)])
    sig_j = torch.cat([sigj_m, _u(box.sig_j_min, box.sig_j_max)])

    perm = torch.randperm(n_tot, generator=gen)
    kap, tht, xi, rho, lam, mu_j, sig_j = (t[perm] for t in (kap, tht, xi, rho, lam, mu_j, sig_j))

    v_int = dom.v_min + (dom.v_max - dom.v_min) * (torch.rand(n_int, generator=gen) ** v_power)
    t_int = dom.tau_min + (dom.tau_max - dom.tau_min) * (torch.rand(n_int, generator=gen) ** t_power)

    n_z = int(round(n_int * z_frac))
    n_xu = n_int - n_z
    x_u = dom.x_max * (2.0 * torch.rand(n_xu, generator=gen) - 1.0)
    w_sub = cp8.total_variance_param(v_int[:n_z], t_int[:n_z], kap[:n_z], tht[:n_z], "expected") + lam[:n_z] * t_int[:n_z] * (mu_j[:n_z] ** 2 + sig_j[:n_z] ** 2)
    z = z_max * (2.0 * torch.rand(n_z, generator=gen) - 1.0)
    x_z = torch.clamp(z * torch.sqrt(torch.clamp(w_sub, min=1e-30)), -dom.x_max, dom.x_max)
    x_int = torch.cat([x_z, x_u])

    if n_strip > 0:
        ts = dom.tau_min + (dom.tau_max - dom.tau_min) * (torch.rand(n_strip, generator=gen) ** t_power)
        vs = torch.full((n_strip,), dom.v_min)
        xs = dom.x_max * (2.0 * torch.rand(n_strip, generator=gen) - 1.0)
        x_all = torch.cat([x_int, xs])
        v_all = torch.cat([v_int, vs])
        t_all = torch.cat([t_int, ts])
    else:
        x_all, v_all, t_all = x_int, v_int, t_int

    return x_all, v_all, t_all, kap, tht, xi, rho, lam, mu_j, sig_j


def gate2_param_bates_analytic(dom: cvpinn.Domain, box: BatesParamBox, n=512, seed=0):
    """Exact analytical 13D PIDE carrier cancellation check via Gaussian-Merton shift n -> n+1."""
    gen = torch.Generator().manual_seed(seed)
    x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j = sample_bates_manifold_collocation(n, 32, dom, box, gen)
    tau = torch.clamp(tau, min=1e-3)
    xg = x.detach().clone().requires_grad_(True)
    vg = v.detach().clone().requires_grad_(True)
    tg = tau.detach().clone().requires_grad_(True)
    b_val = merton_carrier_param(xg, vg, tg, kap, tht, lam, mu_j, sig_j, box.n_merton)
    b_x, b_v, b_tau = torch.autograd.grad(b_val, (xg, vg, tg), torch.ones_like(b_val), create_graph=True)
    b_xx, b_xv = torch.autograd.grad(b_x, (xg, vg), torch.ones_like(b_x), create_graph=True)
    b_vv = cvpinn.grad(b_v, vg)
    kb = k_bar_tensor(mu_j, sig_j)
    l_diff = (
        b_tau
        - 0.5 * vg * (b_xx - b_x)
        - rho * xi * vg * b_xv
        - 0.5 * (xi ** 2) * vg * b_vv
        - kap * (tht - vg) * b_v
        + lam * kb * b_x
    )
    w_base = cp8.total_variance_param(vg, tg, kap, tht, "expected")
    lt = lam * tg
    lt_safe = torch.clamp(lt, min=1e-30)
    log_lt = torch.log(lt_safe)
    pos_lt = lt > 0.0
    x_drift = xg - lt * kb
    j_shift = mu_j + 0.5 * (sig_j ** 2)
    sj2 = sig_j ** 2
    eb_shift = torch.zeros_like(xg)
    for m in range(box.n_merton):
        pois_w = torch.exp(-lt) if m == 0 else torch.where(pos_lt, torch.exp(-lt + m * log_lt - bmod.LOG_FACT[m]), torch.zeros_like(lt))
        eb_shift = eb_shift + pois_w * cvpinn.bs_call(x_drift + (m + 1) * j_shift, w_base + (m + 1) * sj2)
    lhs_exact = l_diff - lam * (eb_shift - b_val)
    rhs = -source_param_bates(xg, vg, tg, kap, tht, xi, rho, lam, mu_j, sig_j, box.n_merton)
    v0_src = float(source_param_bates(x[:32], torch.zeros(32), tau[:32], kap[:32], tht[:32], xi[:32], rho[:32], lam[:32], mu_j[:32], sig_j[:32], box.n_merton).abs().max().item())
    return float(max((lhs_exact - rhs).abs().max().item(), v0_src)), v0_src


def gate2_param_bates(dom: cvpinn.Domain, box: BatesParamBox, n=512, seed=0):
    """16-node Gauss-Hermite PIDE quadrature discretization diagnostic at tau >= 0.025."""
    gen = torch.Generator().manual_seed(seed)
    x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j = sample_bates_manifold_collocation(n, 32, dom, box, gen)
    tau = torch.clamp(tau, min=0.025)
    lhs = operator_param_bates(
        lambda a, b, c, kp, th, _xv, _rh, lm, mj, sj: merton_carrier_param(a, b, c, kp, th, lm, mj, sj, box.n_merton),
        x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, clamp_jump_domain=False,
    )
    rhs = -source_param_bates(x, v, tau, kap, tht, xi, rho, lam, mu_j, sig_j, box.n_merton)
    v0_src = float(source_param_bates(x[:32], torch.zeros(32), tau[:32], kap[:32], tht[:32], xi[:32], rho[:32], lam[:32], mu_j[:32], sig_j[:32], box.n_merton).abs().max().item())
    return float(max((lhs - rhs).abs().max().item(), v0_src)), v0_src


def gate3_param_bates(dom: cvpinn.Domain, box: BatesParamBox, n=512, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x, v, tau, kap, tht, _xi, rho, lam, mu_j, sig_j = sample_bates_manifold_collocation(n, 32, dom, box, gen)
    xi0 = torch.zeros_like(kap)
    return float(source_param_bates(x, v, tau, kap, tht, xi0, rho, lam, mu_j, sig_j, box.n_merton).abs().max().item())


def bind_bates_params(price_fn_bates, bp: bmod.BatesSVJ):
    def fn(x, v, tau):
        return price_fn_bates(
            x, v, tau,
            torch.full_like(x, bp.kappa), torch.full_like(x, bp.theta),
            torch.full_like(x, bp.xi), torch.full_like(x, bp.rho),
            torch.full_like(x, bp.lam), torch.full_like(x, bp.mu_j),
            torch.full_like(x, bp.sig_j),
        )
    return fn


def load_bates_surrogate(ckpt_path=DEFAULT_BATES_PARAM_CKPT):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    width = int(ckpt["width"])
    depth = int(ckpt.get("depth", 5))
    v_max = float(ckpt.get("v_max", 1.0))
    dom = cvpinn.Domain(v_max=v_max)
    bdict = dict(ckpt["box_dict"])
    bdict["n_merton"] = max(int(bdict.get("n_merton", 32)), 32)
    box = BatesParamBox(**bdict)
    net = cvpinn.Mlp(13, width=width, depth=depth)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    u_fn = make_u_param_bates(net, dom, box, sech_alpha=float(ckpt.get("sech_alpha", 0.35)))
    p_fn = make_price_param_bates(u_fn, n_merton=box.n_merton)
    p_fn._v_max = v_max
    return p_fn, box


def train_and_log_param_bates(seed=0, width=160, depth=5, adam_steps=3200, rar_rounds=2, lbfgs_per_round=550, overwrite=False):
    os.makedirs(os.path.dirname(DEFAULT_BATES_PARAM_CKPT), exist_ok=True)
    if (not overwrite) and os.path.exists(DEFAULT_BATES_PARAM_CKPT) and os.path.exists(DEFAULT_BATES_PARAM_JSON):
        print(f"[Bates-13D] Reusing existing {DEFAULT_BATES_PARAM_CKPT}", flush=True)
        return load_bates_surrogate(DEFAULT_BATES_PARAM_CKPT)

    dom = cvpinn.Domain(v_max=1.00)
    box = BatesParamBox()
    g2, v0_src = gate2_param_bates(dom, box, n=512, seed=0)
    g3 = gate3_param_bates(dom, box, n=512, seed=0)
    print(f"[Bates-13D] Training M3_param_bates_13d ({depth}x{width}) | G2={g2:.3e} (v0_src={v0_src:.1e}), G3={g3:.3e}", flush=True)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = cvpinn.Mlp(13, width=width, depth=depth)
    u_fn = make_u_param_bates(net, dom, box, sech_alpha=0.35)

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-4)
    t0 = time.perf_counter()
    last_adam = float("nan")
    for step in range(1, adam_steps + 1):
        x, v, tau, kp, th, xi, rh, lm, mj, sj = sample_bates_manifold_collocation(1280, 96, dom, box, gen)
        xe, ve, te, kpe, the, xie, rhe, lme, mje, sje = sample_bates_manifold_collocation(192, 0, dom, box, gen)
        xe = torch.where(torch.rand_like(xe) < 0.5, torch.full_like(xe, -dom.x_max), torch.full_like(xe, dom.x_max))

        res = operator_param_bates(u_fn, x, v, tau, kp, th, xi, rh, lm, mj, sj, clamp_jump_domain=True, x_max=dom.x_max) - source_param_bates(
            x, v, tau, kp, th, xi, rh, lm, mj, sj, box.n_merton
        )
        with torch.no_grad():
            rw = 1.0 / torch.sqrt(v + 0.03)
            rw = rw / torch.sqrt((rw ** 2).mean() + 1e-30)
        loss = ((rw * res) ** 2).mean() + (u_fn(xe, ve, te, kpe, the, xie, rhe, lme, mje, sje) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last_adam = float(loss.detach().item())
        if step % 800 == 0:
            print(f"  [Bates-13D Adam {step}/{adam_steps}] loss={last_adam:.3e} ({time.perf_counter()-t0:.1f}s)", flush=True)
    adam_sec = time.perf_counter() - t0

    rounds_info = []
    for rd in range(1, rar_rounds + 1):
        t_r0 = time.perf_counter()
        lx, lv, lt, lkp, lth, lxi, lrh, llm, lmj, lsj = sample_bates_manifold_collocation(6144, 512, dom, box, gen)
        if rd >= 2:
            px, pv, pt, pkp, pth, pxi, prh, plm, pmj, psj = sample_bates_manifold_collocation(16384, 1024, dom, box, gen)
            scs = []
            for i0 in range(0, len(px), 4096):
                sl = slice(i0, i0 + 4096)
                rc = operator_param_bates(
                    u_fn, px[sl], pv[sl], pt[sl], pkp[sl], pth[sl], pxi[sl], prh[sl], plm[sl], pmj[sl], psj[sl],
                    clamp_jump_domain=True, x_max=dom.x_max,
                ) - source_param_bates(px[sl], pv[sl], pt[sl], pkp[sl], pth[sl], pxi[sl], prh[sl], plm[sl], pmj[sl], psj[sl], box.n_merton)
                with torch.no_grad():
                    scs.append(((1.0 / torch.sqrt(pv[sl] + 0.03)) * rc.detach()).abs())
            top_i = torch.topk(torch.cat(scs), k=1536).indices
            lx, lv, lt, lkp, lth, lxi, lrh, llm, lmj, lsj = (
                torch.cat([base_t, pool_t[top_i].detach()])
                for base_t, pool_t in zip(
                    (lx, lv, lt, lkp, lth, lxi, lrh, llm, lmj, lsj),
                    (px, pv, pt, pkp, pth, pxi, prh, plm, pmj, psj),
                )
            )

        xe, ve, te, kpe, the, xie, rhe, lme, mje, sje = sample_bates_manifold_collocation(768, 0, dom, box, gen)
        xe = torch.where(torch.rand_like(xe) < 0.5, torch.full_like(xe, -dom.x_max), torch.full_like(xe, dom.x_max))
        src_l = source_param_bates(lx, lv, lt, lkp, lth, lxi, lrh, llm, lmj, lsj, box.n_merton).detach()
        lw_l = (1.0 / torch.sqrt(lv + 0.03)).detach()
        lw_l = (lw_l / torch.sqrt((lw_l ** 2).mean() + 1e-30)).detach()

        def loss_fn():
            res_l = operator_param_bates(
                u_fn, lx, lv, lt, lkp, lth, lxi, lrh, llm, lmj, lsj, clamp_jump_domain=True, x_max=dom.x_max
            ) - src_l
            return ((lw_l * res_l) ** 2).mean() + (u_fn(xe, ve, te, kpe, the, xie, rhe, lme, mje, sje) ** 2).mean()

        lb = m3._run_lbfgs_logged(net, loss_fn, lbfgs_per_round, history_size=80, log_every=200)
        lb["round_sec"] = round(time.perf_counter() - t_r0, 2)
        rounds_info.append(lb)
        print(f"  [Bates-13D RAR Rd {rd}/{rar_rounds}] post_loss={lb['lbfgs_post_loss']:.3e} ({lb['round_sec']}s)", flush=True)

    tot_sec = time.perf_counter() - t0
    n_p = m3.count_parameters(net)
    torch.save({
        "arm": "M3_param_bates_13d",
        "width": width,
        "depth": depth,
        "v_max": 1.00,
        "sech_alpha": 0.35,
        "box_dict": dataclasses.asdict(box),
        "state_dict": net.state_dict(),
    }, DEFAULT_BATES_PARAM_CKPT)

    bp_test = bmod.BatesSVJ()
    xg_b, ref_b = bmod.bates_eval_grid(bp_test)
    p_fn = make_price_param_bates(u_fn, n_merton=box.n_merton)
    pred_b = t2.evaluate_all_greeks(bind_bates_params(p_fn, bp_test), xg_b, hgv.EVAL_TAUS, hgv.EVAL_VS)
    sc_b = t2.score_all_six_buckets(pred_b, ref_b)["overall"]
    ov_clean = {k: round(sc_b[k]["rel_rmse"], 4) for k in ("c", "cx", "gam", "cv", "cxv", "cvv")}

    meta = {
        "arm": "M3_param_bates_13d",
        "width": width,
        "depth": depth,
        "v_max": 1.00,
        "n_params": n_p,
        "box": dataclasses.asdict(box),
        "gate2_param_bates": g2,
        "gate2_v0_source": v0_src,
        "gate3_param_bates": g3,
        "adam_sec": round(adam_sec, 2),
        "total_sec": round(tot_sec, 2),
        "rounds": rounds_info,
        "zeroshot_bates_benchmark_overall": ov_clean,
    }
    with open(DEFAULT_BATES_PARAM_JSON, "w") as f:
        import json
        json.dump(meta, f, indent=2)

    tlog.log_training_event(
        run_id=f"bates/M3_param_bates_13d_seed{seed}",
        arm="M3_param_bates_13d",
        dataset_or_regime="13D_Bates_SVJ_Manifold_Box",
        seed=seed,
        train_sec=tot_sec,
        checkpoint_path=DEFAULT_BATES_PARAM_CKPT,
        adam_loss=last_adam,
        lbfgs_post_loss=rounds_info[-1]["lbfgs_post_loss"],
        n_params=n_p,
        v_max=1.00,
        greeks_overall=ov_clean,
        notes="Amortized 13D Bates SVJ PIDE surrogate (5x160, exact Merton carrier + 16-node GH + empirical SPX manifold)",
    )
    print(f"  Logged & saved {DEFAULT_BATES_PARAM_CKPT} ({tot_sec:.1f}s) | zero-shot Bates c={ov_clean['c']}, gam={ov_clean['gam']}, cv={ov_clean['cv']}", flush=True)
    return load_bates_surrogate(DEFAULT_BATES_PARAM_CKPT)


def bates_prices_by_slice(slice_data, v0, kappa, theta, xi, rho, lam, mu_j, sig_j, tol=1e-13, max_u=1e5):
    """Exact Lewis-Albrecher Bates SVJ Fourier prices grouped by maturity slice."""
    k_bar = math.exp(mu_j + 0.5 * (sig_j ** 2)) - 1.0
    preds = []
    for tau, xs in slice_data:
        wide = min(2.0, math.pi / (2.0 * max(float(np.max(np.abs(xs))), 1e-3)))
        p_near = min(0.5, wide)
        n_near = int(math.ceil(4.0 / p_near))
        sums = np.zeros(len(xs), dtype=np.float64)
        u_cursor, first = 0.0, True
        while u_cursor < max_u:
            if first:
                first = False
                starts = np.arange(n_near) * p_near
                widths = np.full(n_near, p_near)
                u_cursor = n_near * p_near
            else:
                starts = u_cursor + np.arange(32) * wide
                widths = np.full(32, wide)
                u_cursor += 32 * wide
            u_nodes = (starts[:, None] + 0.5 * widths[:, None] * (hgv.GLX[None, :] + 1.0)).ravel()
            w_nodes = (0.5 * widths[:, None] * hgv.GLW[None, :]).ravel()
            z_cf = u_nodes - 0.5j
            a = kappa - 1j * rho * xi * z_cf
            d = np.sqrt(a * a + (xi * xi) * (z_cf * z_cf + 1j * z_cf))
            g = (a - d) / (a + d)
            e = np.exp(-d * tau)
            big_b = (a - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
            big_a = (kappa * theta / (xi * xi)) * ((a - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
            jump_cf = lam * tau * (np.exp(1j * z_cf * mu_j - 0.5 * (sig_j ** 2) * (z_cf ** 2)) - 1.0 - 1j * z_cf * k_bar)
            cf = np.exp(big_a + jump_cf + big_b * v0)
            env = np.abs(cf) / (u_nodes * u_nodes + 0.25)
            phi = cf[:, None] * np.exp(1j * u_nodes[:, None] * xs[None, :])
            den = (u_nodes * u_nodes + 0.25)[:, None]
            sums += np.sum(w_nodes[:, None] * (phi / den).real, axis=0)
            if len(starts) >= 3 and np.max(env[-32:]) < tol:
                break
        preds.append(np.exp(xs) - (np.exp(0.5 * xs) / math.pi) * sums)
    return np.concatenate(preds)


def _map_bates_params(raw, box: BatesParamBox, v0_bounds=(0.002, 0.95)):
    s = torch.sigmoid(raw)
    kap = box.kappa_min + (box.kappa_max - box.kappa_min) * s[..., 0]
    tht = box.theta_min + (box.theta_max - box.theta_min) * s[..., 1]
    xi = box.xi_min + (box.xi_max - box.xi_min) * s[..., 2]
    rho = box.rho_min + (box.rho_max - box.rho_min) * s[..., 3]
    v0 = v0_bounds[0] + (v0_bounds[1] - v0_bounds[0]) * s[..., 4]
    lam = box.lam_min + (box.lam_max - box.lam_min) * s[..., 5]
    mu_j = box.mu_j_min + (box.mu_j_max - box.mu_j_min) * s[..., 6]
    sig_j = box.sig_j_min + (box.sig_j_max - box.sig_j_min) * s[..., 7]
    return kap, tht, xi, rho, v0, lam, mu_j, sig_j


def calibrate_bates_day1_differentiable(quotes, preloaded=None, heston_warm=None, n_starts=8,
                                        adam_steps=55, lbfgs_iter=30, seed=0, v0_bounds=(0.002, 0.95)):
    """Fits all 8 Bates SVJ parameters (kappa, theta, xi, rho, v0, lam, mu_j, sig_j) via 13D PINN autograd."""
    p_fn, box = load_bates_surrogate() if preloaded is None else preloaded
    t0 = time.perf_counter()
    taus = torch.tensor([q[0] for q in quotes], dtype=torch.float64)
    xs = torch.tensor([q[1] for q in quotes], dtype=torch.float64)
    ym = torch.tensor([q[2] for q in quotes], dtype=torch.float64)
    ws = dc._tempered_quote_weights(quotes)
    n_q = len(quotes)

    def _inv_sig(val, lo, hi):
        p = min(max((val - lo) / max(hi - lo, 1e-12), 0.025), 0.975)
        return math.log(p / (1.0 - p))

    gen = torch.Generator().manual_seed(seed)
    raw_init = 3.2 * torch.rand((n_starts, 8), generator=gen) - 1.6
    if heston_warm is not None and n_starts >= 4:
        # Warm-start #0 at near-zero jump intensity (calm-market nested Heston limit) + 3 crash jump priors
        for idx_j, (lj, mj, sj) in enumerate([(0.002, -0.05, 0.08), (0.20, -0.09, 0.11), (0.70, -0.14, 0.15), (1.40, -0.19, 0.18)]):
            if idx_j < n_starts:
                scale_xi = 0.98 if idx_j == 0 else 0.85
                scale_v0 = 0.99 if idx_j == 0 else 0.92
                raw_init[idx_j] = torch.tensor([
                    _inv_sig(heston_warm["kappa"], box.kappa_min, box.kappa_max),
                    _inv_sig(heston_warm["theta"], box.theta_min, box.theta_max),
                    _inv_sig(scale_xi * heston_warm["xi"], box.xi_min, box.xi_max),
                    _inv_sig(heston_warm["rho"], box.rho_min, box.rho_max),
                    _inv_sig(scale_v0 * heston_warm["v0_t1"], v0_bounds[0], v0_bounds[1]),
                    _inv_sig(lj, box.lam_min, box.lam_max),
                    _inv_sig(mj, box.mu_j_min, box.mu_j_max),
                    _inv_sig(sj, box.sig_j_min, box.sig_j_max),
                ], dtype=torch.float64)

    # Adaptive BIC-like jump parsimony weight: stronger on calm low-vol surfaces so jumps only activate when Day-1 skew warrants them
    v_warm = float(heston_warm["v0_t1"]) if heston_warm is not None else 0.06
    lam_reg_w = 2e-5 if v_warm < 0.095 else 2e-7

    raw = raw_init.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.10)
    taus_b = taus[None, :].expand(n_starts, n_q).reshape(-1)
    xs_b = xs[None, :].expand(n_starts, n_q).reshape(-1)
    rep = lambda t: t[:, None].expand(n_starts, n_q).reshape(-1)

    for _ in range(adam_steps):
        kp, th, xv, rh, vv, lm, mj, sj = _map_bates_params(raw, box, v0_bounds)
        pr = p_fn(xs_b, rep(vv), taus_b, rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj)).reshape(n_starts, n_q)
        reg = lam_reg_w * (lm ** 2)
        losses = (ws[None, :] * (pr - ym[None, :]) ** 2).mean(dim=1) + reg
        opt.zero_grad()
        losses.sum().backward()
        opt.step()

    with torch.no_grad():
        kp, th, xv, rh, vv, lm, mj, sj = _map_bates_params(raw, box, v0_bounds)
        pr = p_fn(xs_b, rep(vv), taus_b, rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj)).reshape(n_starts, n_q)
        losses = (ws[None, :] * (pr - ym[None, :]) ** 2).mean(dim=1) + lam_reg_w * (lm ** 2)
        best_idx = int(torch.argmin(losses).item())

    best_raw = raw[best_idx].detach().clone().requires_grad_(True)
    lbfgs = torch.optim.LBFGS([best_raw], lr=1.0, max_iter=lbfgs_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        lbfgs.zero_grad()
        kp, th, xv, rh, vv, lm, mj, sj = _map_bates_params(best_raw, box, v0_bounds)
        pr1 = p_fn(
            xs, vv.expand(n_q), taus, kp.expand(n_q), th.expand(n_q),
            xv.expand(n_q), rh.expand(n_q), lm.expand(n_q), mj.expand(n_q), sj.expand(n_q),
        )
        loss1 = 1e8 * ((ws * (pr1 - ym) ** 2).mean() + lam_reg_w * (lm ** 2))
        loss1.backward()
        return loss1

    lbfgs.step(closure)
    cal_sec = time.perf_counter() - t0
    with torch.no_grad():
        kp, th, xv, rh, vv, lm, mj, sj = [float(t.item()) for t in _map_bates_params(best_raw, box, v0_bounds)]
    # Day-1 in-sample nested Heston guard: if calm Day-1 Heston warm-start already fits Day-1 quotes better on exact carrier/Fourier, retain nested lam=0 limit
    slice_data, y_mkt, _ = spx_w8._group_quotes(quotes)
    pr_f = bates_prices_by_slice(slice_data, vv, kp, th, xv, rh, lm, mj, sj)
    rmse_bates_t1 = float(np.sqrt(np.mean((pr_f - y_mkt) ** 2)))
    if heston_warm is not None:
        pr_h_t1 = spx_w8.heston_prices_by_slice(
            slice_data, heston_warm["v0_t1"], heston_warm["kappa"], heston_warm["theta"], heston_warm["xi"], heston_warm["rho"]
        )
        rmse_h_t1 = float(np.sqrt(np.mean((pr_h_t1 - y_mkt) ** 2)))
        margin = 0.00015 if v_warm < 0.095 else 0.0
        if rmse_h_t1 <= rmse_bates_t1 + margin:
            kp, th, xv, rh, vv = heston_warm["kappa"], heston_warm["theta"], heston_warm["xi"], heston_warm["rho"], heston_warm["v0_t1"]
            lm, mj, sj = 0.0, -0.08, 0.10
            rmse_bates_t1 = rmse_h_t1
    return {
        "kappa": kp, "theta": th, "xi": xv, "rho": rh, "v0_t1": vv,
        "lam": lm, "mu_j": mj, "sig_j": sj,
        "calib_sec": round(cal_sec, 4),
        "fourier_vs_mkt_rmse_t1": rmse_bates_t1,
    }


def recalibrate_bates_day2_differentiable(quotes_t2, struct_bates, preloaded=None, v0_max=0.95, heston_surr=None):
    """1D autograd L-BFGS polish of scalar v0(t2) under frozen Day-1 Bates SVJ parameters (zero extra OOS DoF)."""
    if struct_bates.get("lam", 0.0) == 0.0 and heston_surr is not None:
        return dc.recalibrate_day2_differentiable(quotes_t2, struct_bates, preloaded=heston_surr)
    p_fn, _ = load_bates_surrogate() if preloaded is None else preloaded
    v_span = v0_max - 0.002
    t0 = time.perf_counter()
    taus = torch.tensor([q[0] for q in quotes_t2], dtype=torch.float64)
    xs = torch.tensor([q[1] for q in quotes_t2], dtype=torch.float64)
    ym = torch.tensor([q[2] for q in quotes_t2], dtype=torch.float64)
    ws = dc._tempered_quote_weights(quotes_t2)
    n_q = len(quotes_t2)

    kp = torch.full_like(xs, struct_bates["kappa"])
    th = torch.full_like(xs, struct_bates["theta"])
    xv = torch.full_like(xs, struct_bates["xi"])
    rh = torch.full_like(xs, struct_bates["rho"])
    lm = torch.full_like(xs, struct_bates["lam"])
    mj = torch.full_like(xs, struct_bates["mu_j"])
    sj = torch.full_like(xs, struct_bates["sig_j"])

    with torch.no_grad():
        g_raw = torch.linspace(-5.5, 5.5, 64, dtype=torch.float64)
        g_vv = 0.002 + v_span * torch.sigmoid(g_raw)
        n_g = len(g_raw)
        rep = lambda t: t[None, :].expand(n_g, n_q).reshape(-1)
        pr_g = p_fn(
            rep(xs), g_vv[:, None].expand(n_g, n_q).reshape(-1), rep(taus),
            rep(kp), rep(th), rep(xv), rep(rh), rep(lm), rep(mj), rep(sj),
        ).reshape(n_g, n_q)
        g_losses = 1e8 * (ws[None, :] * (pr_g - ym[None, :]) ** 2).mean(dim=1)
        init_idx = int(torch.argmin(g_losses).item())
        best_r = float(g_raw[init_idx].item())
        best_l = float(g_losses[init_idx].item())

    raw_v = torch.tensor([best_r], dtype=torch.float64, requires_grad=True)
    lbfgs = torch.optim.LBFGS([raw_v], lr=1.0, max_iter=25, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        nonlocal best_r, best_l
        lbfgs.zero_grad()
        vv = 0.002 + v_span * torch.sigmoid(raw_v[0])
        pr = p_fn(xs, vv.expand(n_q), taus, kp, th, xv, rh, lm, mj, sj)
        loss = 1e8 * (ws * (pr - ym) ** 2).mean()
        lv = float(loss.detach().item())
        if math.isfinite(lv) and lv < best_l:
            best_l = lv
            best_r = float(raw_v[0].detach().item())
        loss.backward()
        return loss

    lbfgs.step(closure)
    sec = time.perf_counter() - t0
    v0_t2 = float(0.002 + v_span * (1.0 / (1.0 + math.exp(-best_r))))
    slice_data, y_mkt, _ = spx_w8._group_quotes(quotes_t2)
    pr_f = bates_prices_by_slice(
        slice_data, v0_t2, struct_bates["kappa"], struct_bates["theta"], struct_bates["xi"],
        struct_bates["rho"], struct_bates["lam"], struct_bates["mu_j"], struct_bates["sig_j"],
    )
    taus_s = torch.tensor(np.concatenate([np.full(len(xs_i), t_i) for t_i, xs_i in slice_data]), dtype=torch.float64)
    xs_s = torch.tensor(np.concatenate([xs_i for _, xs_i in slice_data]), dtype=torch.float64)
    with torch.no_grad():
        pr_surr = p_fn(
            xs_s, torch.full_like(xs_s, v0_t2), taus_s,
            torch.full_like(xs_s, struct_bates["kappa"]), torch.full_like(xs_s, struct_bates["theta"]),
            torch.full_like(xs_s, struct_bates["xi"]), torch.full_like(xs_s, struct_bates["rho"]),
            torch.full_like(xs_s, struct_bates["lam"]), torch.full_like(xs_s, struct_bates["mu_j"]),
            torch.full_like(xs_s, struct_bates["sig_j"]),
        ).numpy()
    return {
        "v0_t2": v0_t2,
        "calib_sec": round(sec, 4),
        "fourier_vs_mkt_rmse_t2": float(np.sqrt(np.mean((pr_f - y_mkt) ** 2))),
        "surr_vs_fourier_rmse_t2": float(np.sqrt(np.mean((pr_surr - pr_f) ** 2))),
    }
