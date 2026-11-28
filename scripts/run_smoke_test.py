#!/usr/bin/env python3
"""Fast (<5s) offline CPU smoke gate verifying core modules, analytic Gates G2-G3, and forward pass."""

from __future__ import annotations

import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _rel in ("src", "scripts/experiments", "scripts/studies"):
    _p = str((REPO_ROOT / _rel).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import cvpinn  # noqa: E402
import cvpinn_bates as bmod  # noqa: E402
import cvpinn_m3 as m3  # noqa: E402
import cvpinn_param as cp8  # noqa: E402
import cvpinn_param_bates as cpb  # noqa: E402
import cvpinn_slv as slvmod  # noqa: E402
import cvpinn_td as tdmod  # noqa: E402
import cvpinn_tier2 as t2  # noqa: E402
import diff_calibrate  # noqa: E402
import empirical_spx_hedging  # noqa: E402
import hedging_backtest  # noqa: E402
import heston_adi_2d  # noqa: E402
import heston_grid_vec as hgv  # noqa: E402
import heston_ref as hr  # noqa: E402
import spx_w8  # noqa: E402
import training_logger  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    torch.set_default_dtype(torch.float64)

    # 1. Confirm all 16 core library modules are loaded cleanly
    loaded = [
        cvpinn, t2, m3, tdmod, slvmod, bmod, cp8, cpb,
        hr, hgv, heston_adi_2d, spx_w8, diff_calibrate,
        hedging_backtest, empirical_spx_hedging, training_logger,
    ]
    assert len(loaded) == 16

    # 2. Analytic pre-training Gates G2 & G3 across constant Heston and non-affine SLV
    p2 = cvpinn.Heston(*hr.P_FELLER_BAD)
    dom = cvpinn.Domain(v_min=0.0, v_max=0.5)
    g2_const = float(cvpinn.gate2(p2, dom, "expected", n=512))
    assert g2_const <= 1e-12, f"Gate G2 failed: {g2_const}"

    g3_const = float(cvpinn.gate3(p2, dom, n=512))
    assert g3_const == 0.0, f"Gate G3 failed: {g3_const}"

    slv = slvmod.HestonSLV(skew_amp=0.25)
    g2_slv = float(slvmod.gate2_slv(slv, dom, n=512, seed=0))
    assert g2_slv <= 1e-12, f"Gate G2_slv failed: {g2_slv}"

    # 3. Forward-pass finiteness and exact tau=0 terminal condition on flagship M3_sech_80 ansatz
    x = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64)
    v = torch.linspace(0.0, 0.2, 64, dtype=torch.float64)
    tau = torch.linspace(0.02, 1.0, 64, dtype=torch.float64)
    cfg = m3.M3_CONFIGS["M3_sech_80"]
    net = m3.build_m3_net(cfg)
    u_fn = m3._make_m3_u(net, p2, dom, cfg, is_td=False)
    u_val = u_fn(x, v, tau)
    assert torch.isfinite(u_val).all(), "Non-finite output from M3_sech_80 ansatz"
    assert float(u_fn(x, v, torch.zeros_like(tau)).abs().max().item()) == 0.0

    # 4. Verify Cboe preamble full-month date parser fix
    dt_parsed = spx_w8._parse_dt("November 18 2026")
    assert (dt_parsed.year, dt_parsed.month, dt_parsed.day) == (2026, 11, 18)

    elapsed = time.perf_counter() - t0
    report = {
        "status": "PASS",
        "elapsed_sec": round(elapsed, 3),
        "core_modules": len(loaded),
        "g2_const_max_abs_err": g2_const,
        "g3_const_max_abs_err": g3_const,
        "g2_slv_max_abs_err": g2_slv,
    }
    pathlib.Path("/tmp/cvpinn_smoke_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[PASS] Smoke gate OK in {elapsed:.2f}s | 16/16 src/ modules | "
        f"G2={g2_const:.2e} | G3={g3_const:.1e} | G2_slv={g2_slv:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
