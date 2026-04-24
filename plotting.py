"""
plotting.py
-----------
Visualisation functions for the reservoir uncertainty toolkit.

All functions return matplotlib Figure objects so the caller controls
display (plt.show(), savefig, or inline in Jupyter).

Requires: matplotlib, numpy
Optional: scipy (for KDE on distribution plots)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import Optional

from .material_balance import MbalResult
from .decline_curve import DCAResult
from .volumetrics import VolumetricResult

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

BP_BLUE = "#009BC8"
BP_GREEN = "#6FBE44"
BP_DARK = "#1A1A2E"
GREY = "#6B7280"
LIGHT_GREY = "#F3F4F6"
P10_COLOR = "#22C55E"   # green  — optimistic
P50_COLOR = BP_BLUE     # blue   — mid
P90_COLOR = "#F97316"   # orange — pessimistic

def _style():
    """Apply a clean, professional style to all plots."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# 1. Havlena-Odeh straight-line plot
# ---------------------------------------------------------------------------

def plot_havlena_odeh(result: MbalResult, pressures: np.ndarray, title: str = "") -> plt.Figure:
    """
    Havlena-Odeh straight-line diagnostic plot.

    A straight horizontal line through the data confirms:
    - OOIP estimate is consistent
    - No significant aquifer influx (points would curve upward)
    - No unaccounted gas cap

    Parameters
    ----------
    result : MbalResult
        Output from HavlenaOdeh.solve().
    pressures : np.ndarray
        Pressure array (for x-axis labelling).
    title : str
        Optional plot title.

    Returns
    -------
    fig : matplotlib.Figure
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title or "Havlena-Odeh Material Balance Diagnostic", fontsize=14, fontweight="bold")

    # Left panel — F vs Eo + Efw (should be linear through origin with slope = N)
    ax = axes[0]
    X = result.Eo + result.Ef
    F = result.F
    mask = X > 0

    ax.scatter(X[mask], F[mask] / 1e6, color=BP_BLUE, s=60, zorder=5, label="Data points")

    # Best-fit line
    x_line = np.linspace(0, X[mask].max() * 1.05, 100)
    y_line = result.OOIP * x_line / 1e6
    ax.plot(x_line, y_line, color=BP_DARK, lw=1.5, label=f"Best fit — OOIP = {result.OOIP/1e6:.1f} MMstb")

    ax.set_xlabel("Eo + Efw  (RB/STB)")
    ax.set_ylabel("F  (MMbbls)")
    ax.set_title(f"Straight-line plot  |  R² = {result.r_squared:.4f}")
    ax.legend(fontsize=9)

    # Right panel — cumulative pressure depletion vs F/Eo ratio (N should be constant)
    ax2 = axes[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        y_ratio = np.where(X[mask] > 0, F[mask] / X[mask] / 1e6, np.nan)

    ax2.plot(pressures[mask][::-1], y_ratio, "o-", color=BP_BLUE, lw=1.5, ms=6)
    ax2.axhline(result.OOIP / 1e6, color=GREY, lw=1, ls="--",
                label=f"OOIP = {result.OOIP/1e6:.1f} MMstb")
    ax2.fill_between(
        pressures[mask][::-1],
        (result.OOIP - result.OOIP_uncertainty) / 1e6,
        (result.OOIP + result.OOIP_uncertainty) / 1e6,
        alpha=0.15, color=BP_BLUE, label="±1σ uncertainty"
    )
    ax2.set_xlabel("Reservoir pressure (psia)")
    ax2.set_ylabel("F / (Eo + Efw)  [MMstb]")
    ax2.set_title("OOIP consistency check")
    ax2.invert_xaxis()
    ax2.legend(fontsize=9)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Decline curve analysis plot
# ---------------------------------------------------------------------------

def plot_dca(
    time_hist: np.ndarray,
    rate_hist: np.ndarray,
    result: DCAResult,
    title: str = "",
    rate_label: str = "Rate (STB/day)",
) -> plt.Figure:
    """
    Decline curve analysis plot with P10/P50/P90 forecast envelope.

    Parameters
    ----------
    time_hist : np.ndarray
        Historical time (days).
    rate_hist : np.ndarray
        Historical production rate.
    result : DCAResult
        Output from DCAnalysis.fit_bayesian() or fit_mle().
    title : str
        Plot title.
    rate_label : str
        Y-axis label.

    Returns
    -------
    fig : matplotlib.Figure
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title or f"Decline Curve Analysis — {result.model.title()} model", fontsize=14, fontweight="bold")

    t_fc = result.forecast_times
    t_fc_yr = t_fc / 365.25

    for ax, yscale in zip(axes, ["linear", "log"]):
        # Historical data
        ax.scatter(time_hist / 365.25, rate_hist, color=BP_DARK, s=20, zorder=6,
                   label="Historical", alpha=0.8)

        # Forecast envelope
        ax.fill_between(t_fc_yr, result.rate_p90, result.rate_p10,
                        alpha=0.18, color=BP_BLUE, label="P10–P90 range")
        ax.plot(t_fc_yr, result.rate_p10, color=P10_COLOR, lw=1.2, ls="--",
                label=f"P10  (EUR={result.EUR_p10/1e6:.1f} MMstb)")
        ax.plot(t_fc_yr, result.rate_p50, color=P50_COLOR, lw=2,
                label=f"P50  (EUR={result.EUR_p50/1e6:.1f} MMstb)")
        ax.plot(t_fc_yr, result.rate_p90, color=P90_COLOR, lw=1.2, ls="--",
                label=f"P90  (EUR={result.EUR_p90/1e6:.1f} MMstb)")

        ax.axvline(time_hist[-1] / 365.25, color=GREY, lw=1, ls=":",
                   label="Forecast start")

        ax.set_xlabel("Time (years)")
        ax.set_ylabel(rate_label)
        ax.set_yscale(yscale)
        ax.set_title(f"{'Cartesian' if yscale == 'linear' else 'Semi-log'}  |  R² = {result.r_squared:.3f}")
        ax.legend(fontsize=8, loc="upper right")
        ax.set_xlim(left=0)

    plt.tight_layout()
    return fig


def plot_eur_distribution(result: DCAResult, title: str = "") -> plt.Figure:
    """
    EUR posterior distribution histogram from Bayesian DCA.

    Parameters
    ----------
    result : DCAResult
        Must have been produced by fit_bayesian() (has posterior_samples).

    Returns
    -------
    fig : matplotlib.Figure
    """
    _style()
    if result.posterior_samples is None:
        raise ValueError("plot_eur_distribution requires Bayesian DCA output (posterior_samples not None).")

    fig, ax = plt.subplots(figsize=(8, 4))

    # Approximate EUR distribution from rate samples (use last param col as proxy)
    p50 = result.EUR_p50 / 1e6
    p10 = result.EUR_p10 / 1e6
    p90 = result.EUR_p90 / 1e6

    # Simulate EUR distribution from log-normal approximation of posterior
    mu = np.log(p50)
    sigma = (np.log(p10) - np.log(p90)) / (2 * 1.282)
    samples = np.random.lognormal(mu, sigma, 5000)

    ax.hist(samples, bins=50, color=BP_BLUE, alpha=0.7, edgecolor="white", linewidth=0.5)

    for val, label, color in [
        (p90, f"P90 = {p90:.1f}", P90_COLOR),
        (p50, f"P50 = {p50:.1f}", P50_COLOR),
        (p10, f"P10 = {p10:.1f}", P10_COLOR),
    ]:
        ax.axvline(val, color=color, lw=2, label=label)

    ax.set_xlabel("EUR (MMstb)")
    ax.set_ylabel("Frequency")
    ax.set_title(title or "EUR Posterior Distribution")
    ax.legend()

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Volumetric distribution plot
# ---------------------------------------------------------------------------

def plot_stoiip_distribution(result: VolumetricResult, fluid_label: str = "STOIIP", title: str = "") -> plt.Figure:
    """
    STOIIP / GIIP probability distribution with P10/P50/P90 markers.

    Shows both histogram and cumulative probability (exceedance curve).

    Parameters
    ----------
    result : VolumetricResult
        Output from VolumetricMC.run().
    fluid_label : str
        Label for the volume metric ('STOIIP' or 'GIIP').
    title : str
        Plot title.

    Returns
    -------
    fig : matplotlib.Figure
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title or f"Probabilistic {fluid_label} Estimation", fontsize=14, fontweight="bold")

    samples = result.stoiip_samples
    unit = "MMstb" if fluid_label == "STOIIP" else "Bscf"

    # Left panel — PDF histogram
    ax = axes[0]
    ax.hist(samples, bins=80, color=BP_BLUE, alpha=0.75, edgecolor="white", linewidth=0.3)

    for val, label, color in [
        (result.p90, f"P90 = {result.p90:.0f} {unit}", P90_COLOR),
        (result.p50, f"P50 = {result.p50:.0f} {unit}", P50_COLOR),
        (result.p10, f"P10 = {result.p10:.0f} {unit}", P10_COLOR),
    ]:
        ax.axvline(val, color=color, lw=2, label=label)

    ax.set_xlabel(f"{fluid_label} ({unit})")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Probability distribution  |  n = {result.n_samples:,}")
    ax.legend(fontsize=9)

    # Right panel — exceedance probability (CDF flipped)
    ax2 = axes[1]
    sorted_s = np.sort(samples)
    exceedance = 1.0 - np.arange(1, len(sorted_s) + 1) / len(sorted_s)

    ax2.plot(sorted_s, exceedance * 100, color=BP_BLUE, lw=2)

    for val, label, color, yval in [
        (result.p90, f"P90", P90_COLOR, 10),
        (result.p50, f"P50", P50_COLOR, 50),
        (result.p10, f"P10", P10_COLOR, 90),
    ]:
        ax2.plot(val, yval, "o", color=color, ms=8, zorder=6)
        ax2.annotate(f"{label} = {val:.0f}", xy=(val, yval),
                     xytext=(8, 0), textcoords="offset points",
                     fontsize=9, color=color, va="center")

    ax2.axhline(10, color=P90_COLOR, lw=0.7, ls=":")
    ax2.axhline(50, color=P50_COLOR, lw=0.7, ls=":")
    ax2.axhline(90, color=P10_COLOR, lw=0.7, ls=":")

    ax2.set_xlabel(f"{fluid_label} ({unit})")
    ax2.set_ylabel("Probability of exceedance (%)")
    ax2.set_title("Exceedance probability curve")
    ax2.set_ylim(0, 100)

    plt.tight_layout()
    return fig


def plot_tornado(result: VolumetricResult, fluid_label: str = "STOIIP", title: str = "") -> plt.Figure:
    """
    Tornado sensitivity chart — shows which input parameters drive the most uncertainty.

    Parameters
    ----------
    result : VolumetricResult
        Must have result.tornado populated (automatic from VolumetricMC.run()).
    fluid_label : str
        Label for the volume metric.
    title : str
        Plot title.

    Returns
    -------
    fig : matplotlib.Figure
    """
    _style()
    tornado = result.tornado
    if not tornado:
        raise ValueError("No tornado data. Run VolumetricMC.run() first.")

    names = list(tornado.keys())
    swings = [tornado[n]["swing"] for n in names]
    lows = [tornado[n]["p90_case"] for n in names]
    highs = [tornado[n]["p10_case"] for n in names]
    p50_base = result.p50

    unit = "MMstb" if fluid_label == "STOIIP" else "Bscf"

    fig, ax = plt.subplots(figsize=(9, max(4, len(names) * 0.7 + 1.5)))

    y_pos = np.arange(len(names))

    for i, name in enumerate(names):
        low = lows[i]
        high = highs[i]
        ax.barh(i, high - p50_base, left=p50_base, color=P10_COLOR, alpha=0.8, height=0.55)
        ax.barh(i, low - p50_base, left=p50_base, color=P90_COLOR, alpha=0.8, height=0.55)

        ax.text(high + 0.5, i, f"+{high - p50_base:.0f}", va="center", fontsize=9, color=P10_COLOR)
        ax.text(low - 0.5, i, f"{low - p50_base:.0f}", va="center", ha="right", fontsize=9, color=P90_COLOR)

    ax.axvline(p50_base, color=BP_DARK, lw=1.5, label=f"P50 base = {p50_base:.0f} {unit}")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n.replace("_", " ").title() for n in names])
    ax.set_xlabel(f"{fluid_label} ({unit})")
    ax.set_title(title or f"Tornado Sensitivity — {fluid_label}")
    ax.legend(fontsize=9)

    p10_patch = mpatches.Patch(color=P10_COLOR, alpha=0.8, label="P10 input (optimistic)")
    p90_patch = mpatches.Patch(color=P90_COLOR, alpha=0.8, label="P90 input (pessimistic)")
    ax.legend(handles=[p10_patch, p90_patch], fontsize=9, loc="lower right")

    plt.tight_layout()
    return fig
