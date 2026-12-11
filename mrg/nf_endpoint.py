"""Figure 1: alternative interpretations of the same N_f endpoint."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import erf


def endpoint_comparison(T=25.0, n_f=36, cleanings_per_year=12, g_opt=0.03):
    """Return step, exponential and Weibull persistence for one endpoint.

    The step treats N_f as abrupt failure. The gradual curves instead satisfy
    r(N_f)=0.10. These are alternative endpoint interpretations, not fits.
    """
    t_f = n_f / cleanings_per_year
    lambda_exp = -t_f / np.log(0.10)
    phi_exp = lambda_exp / T * (1 - np.exp(-T / lambda_exp))
    lambda_weibull = t_f / np.sqrt(np.log(10))
    lambda_integral = lambda_weibull * np.sqrt(np.pi) / 2
    phi_weibull = lambda_integral / T * erf(np.sqrt(np.pi) * T / (2 * lambda_integral))
    phi_step = t_f / T
    frame = pd.DataFrame({
        "model": ["step", "exponential", "weibull_m2"],
        "N_f": [n_f] * 3,
        "endpoint_years": [t_f] * 3,
        "endpoint_interpretation": ["abrupt failure", "10% retention", "10% retention"],
        "phi_dur": [phi_step, phi_exp, phi_weibull],
        "Yd_percentage_points": 100 * g_opt * np.array([phi_step, phi_exp, phi_weibull]),
    })
    return frame


def save_endpoint_figure(results_dir):
    frame = endpoint_comparison()
    t_f = float(frame.endpoint_years.iloc[0])
    t = np.linspace(0, 10, 1000)
    r_step = np.where(t < t_f, 1.0, 0.0)
    r_exp = np.exp(np.log(0.10) * t / t_f)
    lambda_weibull = t_f / np.sqrt(np.log(10))
    r_weibull = np.exp(-(t / lambda_weibull) ** 2)
    colors = ["#176B87", "#D17B0F", "#6A4C93"]
    labels = ["Step: failure at $N_f$", "Exponential: $r(N_f)=0.10$", "Weibull ($m=2$): $r(N_f)=0.10$"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    for retention, label, color in zip([r_step, r_exp, r_weibull], labels, colors):
        ax.plot(t, retention, lw=2.4, label=label, color=color)
    ax.axvline(t_f, color="#555555", ls="--", lw=1.2)
    ax.axhline(0.10, color="#888888", ls=":", lw=1)
    ax.text(t_f + 0.15, 0.84, "$t_f=N_f/12=3$ yr", fontsize=10, color="#444444")
    ax.set(xlim=(0, 10), ylim=(0, 1.04), xlabel="Time (years)", ylabel="Optical retention $r(t)$")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("A  Same $N_f=36$, different retention curves", loc="left", fontsize=11, fontweight="bold")
    ax = axes[1]
    bars = ax.bar(range(3), frame.phi_dur, color=colors, width=0.64)
    ax.set_xticks(range(3), ["Step", "Exponential", "Weibull"], rotation=18, ha="right")
    ax.set_ylim(0, 0.145)
    ax.set_ylabel("Persistence $\\varphi_{dur}$ over 25 years")
    for bar, phi, yd in zip(bars, frame.phi_dur, frame.Yd_percentage_points):
        ax.text(bar.get_x() + bar.get_width()/2, phi + 0.004,
                f"$\\varphi$ = {phi:.3f}\n$Y_d$ = {yd:.2f} pp", ha="center", fontsize=9)
    ax.set_title("B  Different retained benefit", loc="left", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.012,
             "Alternative interpretations of the same endpoint; $Y_d$ uses $g_{opt}=3\\%$, $s=0$.\n"
             "Illustrative scenario outputs only — not field-life predictions.",
             ha="center", fontsize=9, color="#444444")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.4)
    fig.savefig(results_dir / "Figure_1_Nf_endpoint.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return frame
