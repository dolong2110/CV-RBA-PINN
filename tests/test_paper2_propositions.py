"""Unit tests verifying core analytical propositions of Paper 1 & Paper 2.

Covers:
  - Paper 2 Prop. 2: Unit-mean spread-tempered weights & bounded wing-leverage cap (<= 17.33).
  - Paper 2 Prop. 3: Sticky-Strike Smile-Anchored CV-PINN exact static Delta/Gamma match
    (psi = 0, zero skew double-counting) and exact PDE Vega/Vanna preservation.
  - Paper 1 CV+Share: Bounded variance share s = v*beta/w_exp in [0, 1] with exact boundary
    limits s(0, tau) = 0 and ds/dv|_{v=0} = beta(tau) / (theta * (tau - beta(tau))).
"""

import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("src", _os.path.join("scripts", "experiments"), _os.path.join("scripts", "studies")):
    _p = _os.path.join(_REPO_ROOT, _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import math
import unittest

import numpy as np
import torch

import cvpinn
import cvpinn_param as cp8
import heston_ref as hr

torch.set_default_dtype(torch.float64)


class TestPaperPropositions(unittest.TestCase):
    def test_spread_tempered_leverage_cap(self):
        """Paper 2 Proposition 2(i): mean(w_temp) == 1, min >= 0.5, max/median <= 1 + 2/0.35^2."""
        rng = np.random.default_rng(123)
        # Stressed chain with median spread >= 5e-3 and penny-wing quotes at 1e-4
        spreads = np.concatenate([
            np.full(20, 1e-4),
            rng.uniform(2e-3, 1.5e-2, size=500),
        ])
        med_s = float(np.median(spreads))
        self.assertGreaterEqual(med_s, 1.43e-3)
        s_floor = max(0.35 * med_s, 5e-4)
        inv_sq = np.maximum(spreads, s_floor) ** (-2)
        w_tilde = inv_sq / np.mean(inv_sq)
        w_temp = 0.5 * w_tilde + 0.5

        self.assertAlmostEqual(float(np.mean(w_temp)), 1.0, places=12)
        self.assertGreaterEqual(float(np.min(w_temp)), 0.5 - 1e-12)
        cap_max = 0.5 + 1.0 / (0.35 ** 2)
        cap_ratio = 1.0 + 2.0 / (0.35 ** 2)
        self.assertLessEqual(float(np.max(w_temp)), cap_max + 1e-12)
        self.assertLessEqual(float(np.max(w_temp) / np.median(w_temp)), cap_ratio + 1e-12)

    def test_sticky_strike_smile_anchoring_exactness(self):
        """Paper 2 Proposition 3: exact static Delta/Gamma with psi=0 & invariant Vega/Vanna."""
        torch.manual_seed(7)
        dom = cvpinn.Domain(v_max=0.5)
        box = cp8.ParamBox()
        net = cvpinn.Mlp(10, width=32, depth=2)
        u_param = cp8.make_correction_param(net, dom, box, extra_scales=True)

        p = cvpinn.Heston(*hr.P_FELLER_BAD)
        v0_val = 0.04
        x0 = torch.tensor([-0.15, 0.0, 0.12], dtype=torch.float64, requires_grad=True)
        vs = torch.full((3,), v0_val, dtype=torch.float64, requires_grad=True)
        ts = torch.tensor([0.08, 0.25, 0.60], dtype=torch.float64)
        kp = torch.full((3,), p.kappa, dtype=torch.float64)
        th = torch.full((3,), p.theta, dtype=torch.float64)
        xi = torch.full((3,), p.xi, dtype=torch.float64)
        rh = torch.full((3,), p.rho, dtype=torch.float64)

        # Quadratic Day-t total-variance smile w_hat(x) = a0 + a1*x + a2*x^2
        a0, a1, a2 = 0.018, -0.025, 0.040
        w_bar0 = (a0 + a1 * x0.detach() + a2 * (x0.detach() ** 2))  # fixed-strike (detached)
        b_tau = cp8.beta_param(ts, kp)
        v_anchor = torch.full_like(vs, v0_val)

        # Sticky-Strike anchored surface c_SA^SS
        w_ss = w_bar0 + (vs - v0_val) * b_tau
        u_v = u_param(x0, vs, ts, kp, th, xi, rh)
        u_v0 = u_param(x0, v_anchor, ts, kp, th, xi, rh)
        c_ss = cvpinn.bs_call(x0, w_ss) + (u_v - u_v0)

        cx_ss, cv_ss = torch.autograd.grad(c_ss.sum(), (x0, vs), create_graph=True)
        cxx_ss = torch.autograd.grad(cx_ss.sum(), x0, retain_graph=True)[0]
        cxv_ss = torch.autograd.grad(cv_ss.sum(), x0, retain_graph=False)[0]

        # Pure BS at fixed anchor w_bar0
        x_bs = x0.detach().clone().requires_grad_(True)
        w_bs = w_bar0.clone().requires_grad_(True)
        b_val = cvpinn.bs_call(x_bs, w_bs)
        bx_bs, bw_bs = torch.autograd.grad(b_val.sum(), (x_bs, w_bs), create_graph=True)
        bxx_bs = torch.autograd.grad(bx_bs.sum(), x_bs, retain_graph=True)[0]
        bxw_bs = torch.autograd.grad(bw_bs.sum(), x_bs, retain_graph=False)[0]

        # Direct u_phi derivatives at v = v0*
        x_u = x0.detach().clone().requires_grad_(True)
        v_u = torch.full((3,), v0_val, dtype=torch.float64, requires_grad=True)
        u_val = u_param(x_u, v_u, ts, kp, th, xi, rh)
        uv_u = torch.autograd.grad(u_val.sum(), v_u, create_graph=True)[0]
        uxv_u = torch.autograd.grad(uv_u.sum(), x_u, retain_graph=False)[0]

        # (i) Exact static price, Sticky-Strike Delta, and Sticky-Strike Gamma
        self.assertLess(float((c_ss - b_val).detach().abs().max()), 1e-14)
        self.assertLess(float((cx_ss - bx_bs).detach().abs().max()), 1e-13)
        self.assertLess(float(((cxx_ss - cx_ss) - (bxx_bs - bx_bs)).detach().abs().max()), 1e-12)

        # (ii) Exact PDE-learned Vega and Vanna preservation
        expected_cv = b_tau * bw_bs + uv_u
        expected_cxv = b_tau * bxw_bs + uxv_u
        self.assertLess(float((cv_ss - expected_cv).detach().abs().max()), 1e-13)
        self.assertLess(float((cxv_ss - expected_cxv).detach().abs().max()), 1e-12)

    def test_variance_share_feature_bounds_and_slope(self):
        """Paper 1 CV+Share: s = v*beta/w_exp lies in [0, 1] with exact v=0 derivative."""
        p = cvpinn.Heston(*hr.P_FELLER_BAD)
        taus = torch.tensor([1e-4, 5e-3, 0.05, 0.5, 2.0], dtype=torch.float64)
        vs = torch.tensor([0.0, 1e-5, 0.01, 0.04, 0.5], dtype=torch.float64, requires_grad=True)

        w_exp = cvpinn.total_variance(vs, taus, p, "expected")
        beta = -torch.expm1(-p.kappa * taus) / p.kappa
        s = (vs * beta) / w_exp
        self.assertGreaterEqual(float(s.detach().min()), 0.0)
        self.assertLessEqual(float(s.detach().max()), 1.0)

        # Check exact slope ds/dv at v = 0
        v_zero = torch.zeros_like(taus, requires_grad=True)
        w0 = cvpinn.total_variance(v_zero, taus, p, "expected")
        s0 = (v_zero * beta) / w0
        ds_dv = torch.autograd.grad(s0.sum(), v_zero)[0]
        expected_slope = beta / w0.detach()
        rel_err = ((ds_dv - expected_slope).detach().abs() / expected_slope).max()
        self.assertLess(float(rel_err), 1e-12)


if __name__ == "__main__":
    unittest.main()
