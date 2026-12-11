"""Core equations for the Mean Retained Gain framework.

All gains are fractions unless a variable name ends in ``_points`` (percentage
points). The functions implement assumptions A1--A6; they do not validate them.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.special import erf

SHAPES = ("step", "linear", "exponential", "weibull2")


def g_max(r0: float = 0.042, rc: float = 0.0) -> float:
    """Maximum relative current gain, Eq. (G)."""
    return r0 * (1.0 - rc) / (1.0 - r0)


def persistence(shape: str, integral_lifetime: float, horizon: float):
    """Finite-horizon persistence for a curve anchored to integral lifetime Λ."""
    lam = np.asarray(integral_lifetime, dtype=float)
    T = np.asarray(horizon, dtype=float)
    if shape == "step":
        return np.minimum(1.0, lam / T)
    if shape == "linear":
        return np.where(2.0 * lam <= T, lam / T, 1.0 - T / (4.0 * lam))
    if shape == "exponential":
        return (lam / T) * (-np.expm1(-T / lam))
    if shape == "weibull2":
        return (lam / T) * erf(math.sqrt(math.pi) * T / (2.0 * lam))
    raise ValueError(f"Unknown decay shape: {shape}")


def retention(t, shape: str, integral_lifetime: float):
    """Retention curve r(t), with the same Λ convention as persistence()."""
    t = np.asarray(t, dtype=float)
    lam = float(integral_lifetime)
    if shape == "step":
        return (t < lam).astype(float)
    if shape == "linear":
        return np.clip(1.0 - t / (2.0 * lam), 0.0, 1.0)
    if shape == "exponential":
        return np.exp(-t / lam)
    if shape == "weibull2":
        scale = 2.0 * lam / math.sqrt(math.pi)
        return np.exp(-(t / scale) ** 2)
    raise ValueError(f"Unknown decay shape: {shape}")


def chemical_persistence(l80: float, horizon: float) -> float:
    """Linear chemical-thinning persistence; valid for T <= 5 L80."""
    if horizon > 5.0 * l80:
        raise ValueError("Chemical linear expression requires T <= 5 L80")
    return 1.0 - 0.1 * horizon / l80


def mean_retained_gain(g_opt: float, phi: float, soiling: float = 0.0,
                       soiling_mode: str = "decaying") -> float:
    """First-order current surrogate under A1--A5.

    decaying: s(t)=s*r(t), hence Yd=(g_opt-s)φ.
    constant: s(t)=s, hence Yd=g_opt*φ-s.
    """
    if soiling_mode == "decaying":
        return (g_opt - soiling) * phi
    if soiling_mode == "constant":
        return g_opt * phi - soiling
    raise ValueError("soiling_mode must be 'decaying' or 'constant'")


def exact_multiplicative_gain(g_opt: float, soiling: float) -> float:
    """Exact multiplicative gain (1+g_opt)(1-s)-1."""
    return (1.0 + g_opt) * (1.0 - soiling) - 1.0


def voc_increment_mv(g_opt: float = 0.03, temperature: float = 300.0) -> float:
    """Ideal kT ln(1+g) contribution per junction, in mV."""
    k_b = 1.380649e-23
    q = 1.602176634e-19
    return 1000.0 * k_b * temperature / q * math.log1p(g_opt)


def integral_lifetime_from_remaining_fraction(
        time_at_remaining: float, remaining: float, shape: str) -> float:
    """Infer Λ when r(t_f)=remaining at a declared failure time t_f."""
    if not 0.0 < remaining < 1.0:
        raise ValueError("remaining must lie strictly between zero and one")
    if shape == "step":
        raise ValueError("A step has no interior remaining fraction")
    if shape == "linear":
        return time_at_remaining / (2.0 * (1.0 - remaining))
    if shape == "exponential":
        return -time_at_remaining / math.log(remaining)
    if shape == "weibull2":
        scale = time_at_remaining / math.sqrt(-math.log(remaining))
        return math.sqrt(math.pi) * scale / 2.0
    raise ValueError(f"Unknown decay shape: {shape}")


def interval_dependent_cycles(nf_monthly: float, cleanings_per_year: float,
                              alpha: float) -> float:
    """Continuous damage-equivalent cycles, normalised to monthly cleaning.

    Damage per cleaning scales as interval**alpha. The monthly reference uses
    12 cleanings/year. Returned values are continuous; integer endpoint counts
    require a declared rounding convention.
    """
    return nf_monthly * (cleanings_per_year / 12.0) ** alpha


def weighted_step_exact(g_opt: float, life: float, horizon: float,
                        degradation: float = 0.0, model: str = "exponential") -> float:
    """Definition (D) for step retention and degradation-dependent weights."""
    if model == "linear":
        numerator = life - degradation * life**2 / 2.0
        denominator = horizon - degradation * horizon**2 / 2.0
    elif model == "exponential":
        if degradation == 0.0:
            return g_opt * life / horizon
        numerator = -np.expm1(-degradation * life) / degradation
        denominator = -np.expm1(-degradation * horizon) / degradation
    else:
        raise ValueError("model must be 'linear' or 'exponential'")
    return g_opt * numerator / denominator


def module_pair_sigma_points(sigma_module: float = 0.005, pairs: int = 5) -> float:
    """One-standard-deviation energy-channel sensitivity in percentage points."""
    return 100.0 * math.sqrt(2.0) * sigma_module / math.sqrt(pairs)


@dataclass(frozen=True)
class Scenario:
    name: str
    coating: str
    cleanings_per_year: float
    nf_low: float
    nf_high: float
    field_nf_low: float | None = None
    field_nf_high: float | None = None
    stress_factor: float = 1.0


SCENARIOS = (
    Scenario("Porous silica, monthly cleaning", "porous", 12.0, 50.0, 200.0, 24.0, 60.0),
    Scenario("Porous silica, weekly cleaning", "porous", 52.0, 50.0, 200.0, 24.0, 60.0),
    Scenario("Porous silica, daily cleaning", "porous", 360.0, 50.0, 200.0, 24.0, 60.0),
    Scenario("Dense multilayer, monthly cleaning", "dense", 12.0, 1000.0, 5000.0, stress_factor=16.7),
    Scenario("Dense multilayer, weekly cleaning", "dense", 52.0, 1000.0, 5000.0, stress_factor=16.7),
    Scenario("Dense multilayer, daily cleaning", "dense", 360.0, 1000.0, 5000.0, stress_factor=16.7),
)
