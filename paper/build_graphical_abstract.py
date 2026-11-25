"""paper/build_graphical_abstract.py
PaperOrchestra Plotting Agent: Generates a crisp, publication-grade conceptual
Architecture & Graphical Abstract schematic (`paper/fig0_graphical_abstract.png`
and `paper/fig0_graphical_abstract.pdf`) for CV-RBA-PINN.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_card(ax, x, y, w, h, title, lines, header_color, face_color="#FFFFFF", border_color="#CBD5E1", title_color="#FFFFFF"):
    shadow = FancyBboxPatch(
        (x + 0.003, y - 0.005), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        fc="#E2E8F0", ec="none", zorder=1
    )
    ax.add_patch(shadow)
    body = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        fc=face_color, ec=border_color, lw=1.4, zorder=2
    )
    ax.add_patch(body)
    hh = min(0.064, h * 0.24)
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        fc=header_color, ec=header_color, lw=1.0, zorder=3
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2, y + h - hh / 2, title,
        ha="center", va="center", fontsize=9.4, fontweight="bold",
        color=title_color, zorder=4
    )
    top_y = y + h - hh - 0.022
    avail_h = h - hh - 0.032
    step = avail_h / max(len(lines), 1)
    for idx, (txt, bold, col, sz) in enumerate(lines):
        ly = top_y - (idx + 0.45) * step
        ax.text(
            x + 0.012, ly, txt,
            ha="left", va="center", fontsize=sz,
            fontweight="bold" if bold else "normal",
            color=col, zorder=4
        )


def add_arrow(ax, x1, y1, x2, y2, color="#334155", label=None, label_pos=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=8,head_width=5",
        lw=2.1, color=color, zorder=5,
        connectionstyle="arc3,rad=0.0"
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((x1 + x2) / 2, (y1 + y2) / 2)
        ax.text(
            lx, ly, label,
            ha="center", va="center", fontsize=8.0, fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=color, lw=1.0),
            zorder=6
        )


def build_diagram():
    fig, ax = plt.subplots(figsize=(15.8, 6.8), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Top Title Banner
    banner = FancyBboxPatch(
        (0.014, 0.895), 0.972, 0.084,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        fc="#0F172A", ec="#0F172A", zorder=2
    )
    ax.add_patch(banner)
    ax.text(
        0.50, 0.958,
        "CV-RBA-PINN: Operator-Level Expected-Variance Control Variates & Multi-Resolution SPX Manifold Architecture",
        ha="center", va="center", fontsize=11.8, fontweight="bold", color="#FFFFFF", zorder=3
    )
    ax.text(
        0.50, 0.916,
        r"Label-Free Decomposition:   $c(x, v, \tau) = b(x, w_{\mathrm{exp}}(v, \tau)) + \tau\,\mathrm{sech}(\alpha z)\,N_\phi(x, v, \tau, \tanh(z/2), \dots)$,    $z = x / (w_{\mathrm{exp}}(v, \tau))^{1/2}$",
        ha="center", va="center", fontsize=9.3, color="#E2E8F0", zorder=3
    )

    # Column 1: PDE/PIDE Bottleneck -> Analytic Carrier Cancellation
    add_card(
        ax, 0.016, 0.505, 0.292, 0.355,
        "1. Singularity Bottleneck in PINNs",
        [
            (r"• Payoff kink $(e^x - 1)^+$ at $\tau = 0$:", True, "#991B1B", 8.5),
            (r"   Dirac curvature $c_{xx} \sim O(\tau^{-1/2})$ in $|x| \lesssim w^{1/2}$", False, "#334155", 8.1),
            (r"• Feller-violated $v \to 0^+$ ($2\kappa\theta < \xi^2$):", True, "#991B1B", 8.5),
            ("   100% of real SPX days (248 / 248) violate Feller", False, "#334155", 8.1),
            ("• Standard PINN (B0) Greek & hedge failure:", True, "#7F1D1D", 8.5),
            ("   78.3% Γ err, 99.5% Vanna err, USD 5.18 blowup", False, "#334155", 8.1),
        ],
        header_color="#B91C1C", face_color="#FEF2F2", border_color="#FCA5A5"
    )

    add_card(
        ax, 0.016, 0.078, 0.292, 0.358,
        "2. Exact Operator Carrier Cancellation",
        [
            ("• Expected integrated variance:", True, "#0F172A", 8.5),
            (r"   $w_{\mathrm{exp}}(v,\tau) = \theta(\tau - \beta(\tau)) + v\beta(\tau) > 0$", False, "#1E293B", 8.2),
            (r"• Analytic BS / Merton carrier $b(x, w_{\mathrm{exp}})$:", True, "#0369A1", 8.5),
            (r"   Cancels $\tau=0$ kink, $\kappa(\theta-v)$ drift & jumps $\mathcal{I}_J$", False, "#334155", 8.1),
            (r"• Smooth source $F_{\mathrm{exp}}$ down to $v = 0$:", True, "#0369A1", 8.5),
            (r"   $F_{\mathrm{exp}}(x,0,\tau)=0$ & $\xi=0 \Rightarrow u \equiv 0$ (G2 $\leq 10^{-12}$)", False, "#1E293B", 8.1),
        ],
        header_color="#0284C7", face_color="#F0F9FF", border_color="#7DD3FC"
    )
    add_arrow(
        ax, 0.162, 0.500, 0.162, 0.442,
        color="#0284C7", label="Subtract b(x, w_exp)", label_pos=(0.162, 0.471)
    )

    # Column 2: Boundary-Layer PINN & Multi-Family Solver
    add_card(
        ax, 0.346, 0.505, 0.308, 0.355,
        "3. Boundary-Layer Network & RAR-L-BFGS",
        [
            (r"• Self-similar coordinates & low-$(v,\tau)$ scales:", True, "#1E3A8A", 8.5),
            (r"   $\tanh(z/2)$,  $\tanh(v/0.02)$,  $\tanh(\tau/0.05)$", False, "#334155", 8.1),
            (r"• Lee-moment wing envelope $\mathrm{sech}(0.35z)$:", True, "#1E3A8A", 8.5),
            (r"   0 / 875 core ($|z|\leq 2$) negative-Γ violations", False, "#334155", 8.1),
            ("• 3×1,200 Strong-Wolfe RAR-L-BFGS (float64):", True, "#1E3A8A", 8.5),
            (r"   Top-4,096 residual refinement + $(v+0.02)^{-1/2}$", False, "#334155", 8.1),
        ],
        header_color="#1D4ED8", face_color="#EFF6FF", border_color="#93C5FD"
    )

    add_card(
        ax, 0.346, 0.078, 0.308, 0.358,
        "4. Four Unified PDE / PIDE Families (48 Runs)",
        [
            ("1. Affine & TD Heston: 1.66% ± 0.10% Γ, 1.49% Vega (3s)", True, "#0F172A", 7.9),
            ("2. Non-Affine 2D Heston-SLV: 2.01% ± 0.41% Γ (3s)", True, "#0F172A", 7.9),
            ("3. Nonlocal 2D/13D Bates: 0.06% c, 5.19% ± 0.69% Γ (3s)", True, "#0F172A", 7.9),
            ("4. 5×192 SPX Manifold 10D Surrogates:", True, "#4338CA", 8.3),
            (r"   65% Feller-violating ridge ($\kappa \leq 10.5, \xi \leq 3.0$)", False, "#334155", 8.1),
        ],
        header_color="#4338CA", face_color="#EEF2FF", border_color="#A5B4FC"
    )

    add_arrow(ax, 0.312, 0.257, 0.342, 0.650, color="#1D4ED8")
    add_arrow(ax, 0.500, 0.500, 0.500, 0.442, color="#4338CA")

    # Column 3: Empirical SPX Calibration & Hedging Payoff
    add_card(
        ax, 0.692, 0.505, 0.292, 0.355,
        "5. Quarter-Century SPX Calibration (00–26)",
        [
            ("• 248 Trading Days / 5.44M+ SPX & SPXW Quotes:", True, "#065F46", 8.4),
            ("   Wharton WRDS OptionMetrics IvyDB US + Live Cboe", False, "#334155", 8.0),
            (r"• Multi-Res Autograd + $\mathrm{bps}^2$ L-BFGS Polish:", True, "#065F46", 8.4),
            ("   0.50–2.81 s/day (9.3×–130.1× faster than DE)", False, "#334155", 8.1),
            ("• Beats DE + Fourier OOS on 7 / 9 WRDS Eras:", True, "#047857", 8.4),
            ("   GFC 31.6 vs 38.6, COVID 43.7 vs 53.5, 2025 8.29 bps", False, "#1E293B", 8.0),
        ],
        header_color="#059669", face_color="#ECFDF5", border_color="#6EE7B7"
    )

    add_card(
        ax, 0.692, 0.078, 0.292, 0.358,
        "6. Market-Marked Dynamic SPX Hedging",
        [
            ("• 1,200 Traded WRDS Contract-Days (Bid-Ask Mid):", True, "#0F766E", 8.4),
            ("   Two ATM calendar SPX options + forward + spread TC", False, "#334155", 8.0),
            ("• Aug 2025 (800 pairs): CV-RBA USD 1.74 vs 1.61", True, "#0F766E", 8.4),
            ("   94.4% var. red. (USD 0.64 track vs B0 blowup USD 5.18)", False, "#1E293B", 8.0),
            ("• Mar 2020 COVID (400 pairs): USD 9.46 Skew MV-Δ", True, "#0F766E", 8.4),
            ("   27.2% below BS-Δ; Smile CV-RBA USD 10.22 < Four. 10.97", False, "#1E293B", 7.9),
        ],
        header_color="#0D9488", face_color="#F0FDFA", border_color="#5EEAD4"
    )

    add_arrow(ax, 0.658, 0.680, 0.688, 0.680, color="#059669")
    add_arrow(ax, 0.658, 0.257, 0.688, 0.257, color="#0D9488")

    # Footer bar
    ax.text(
        0.50, 0.026,
        "Verification Suite:  24 / 24 Automated Gates Passing   |   Gate G2 <= 1.2e-12 (PDE/PIDE)   |   Gate G3 == 0.0 (Deterministic Limit)   |   Zero Price or Greek Supervision Labels",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=1.0)
    )

    out_png = os.path.join(ROOT, "paper", "fig0_graphical_abstract.png")
    out_pdf = os.path.join(ROOT, "paper", "fig0_graphical_abstract.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    build_diagram()
