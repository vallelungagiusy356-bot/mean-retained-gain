"""Random implementation checks and explicitly non-calibrated scenarios."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad

from .core import SHAPES, SCENARIOS, g_max, persistence, retention


def property_one(seed: int, count: int = 20000, points: int = 201) -> dict:
    """Test φ<=min(1,Λ/T) for three families of random curves."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, points)
    result = {}
    for family in ("non_increasing", "steps", "allowed_to_rise"):
        if family == "steps":
            lam = rng.uniform(0.01, 0.99, count)
            curves = (x[None, :] < lam[:, None]).astype(float)
        else:
            curves = np.sort(rng.random((count, points)), axis=1)
            if family == "non_increasing":
                curves = curves[:, ::-1]
        integral_lifetime = np.trapezoid(curves, x, axis=1)
        horizons = rng.uniform(0.1, 1.0, count)
        integrals = np.array([
            np.trapezoid(curves[i, x <= horizons[i]], x[x <= horizons[i]])
            for i in range(count)
        ])
        phi = integrals / horizons
        bound = np.minimum(1.0, integral_lifetime / horizons)
        result[family] = {
            "curves": count,
            "violations": int(np.sum(phi > bound + 1e-10)),
            "largest_phi_over_bound": float(np.max(phi / bound)),
        }
    return result


def _random_mechanism_sets(seed: int, count: int, monotonic: bool,
                           rise_probability: float = 0.015):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        k = int(rng.integers(2, 4))
        curves = np.sort(rng.random((k, 50)), axis=1)
        if monotonic:
            curves = curves[:, ::-1]
        else:
            # "Allowed to rise" is a sparse reversal scenario: most curves
            # remain decreasing, while each has a 1.5% probability of being
            # reversed. This generator is fixed and fully declared.
            for j in range(k):
                if rng.random() >= rise_probability:
                    curves[j] = curves[j, ::-1]
        yield curves


def property_two(seed: int, count: int = 6000) -> dict:
    result = {}
    for label, monotonic in (("non_increasing", True), ("allowed_to_rise", False)):
        lower = upper = 0
        for curves in _random_mechanism_sets(seed, count, monotonic):
            individual = curves.mean(axis=1)
            combined = curves.prod(axis=0).mean()
            lower += combined < individual.prod() - 1e-12
            upper += combined > individual.min() + 1e-12
        result[label] = {"sets": count, "lower_bound_violations": int(lower),
                         "upper_bound_violations": int(upper)}
    return result


def patch_check(seed: int, patches: int = 4000, lam: float = 10.0,
                horizon: float = 25.0) -> dict:
    rng = np.random.default_rng(seed)
    lifetimes = {
        "linear": rng.uniform(0.0, 2.0 * lam, patches),
        "exponential": rng.exponential(lam, patches),
        "weibull2": lam * np.sqrt(rng.exponential(1.0, patches)) * 2.0 / math.sqrt(math.pi),
    }
    output = {}
    for shape, failure_times in lifetimes.items():
        empirical_phi = np.minimum(failure_times, horizon).mean() / horizon
        empirical_lam = failure_times.mean()
        closed = float(persistence(shape, empirical_lam, horizon))
        output[shape] = {"empirical_phi": empirical_phi,
                         "closed_form_phi_at_empirical_lambda": closed,
                         "relative_difference": abs(empirical_phi / closed - 1.0)}
    output["largest_relative_difference"] = max(
        output[s]["relative_difference"] for s in lifetimes)
    return output


def shape_checks() -> dict:
    ratios = np.linspace(5.0, 100.0, 2000)
    lam = 1.0
    differences = {}
    for shape in SHAPES:
        phi = persistence(shape, lam, ratios * lam)
        differences[shape] = float(np.max(np.abs(phi / (1.0 / ratios) - 1.0)))
    life = 1000.0 / 52.0
    step = float(persistence("step", life, 25.0))
    exponential = float(persistence("exponential", life, 25.0))
    return {"largest_difference_T_over_lambda_ge_5": max(differences.values()),
            "difference_by_shape": differences,
            "dense_weekly_exponential_below_step": 1.0 - exponential / step}


def compact_definition_check() -> dict:
    """81 direct numerical integrations under A1--A5."""
    maximum = 0.0
    cases = 0
    for cleanings in (12.0, 52.0, 360.0):
        for nf in (24.0, 36.0, 60.0):
            for shape in ("step", "linear", "exponential"):
                lam = nf / cleanings
                points = [lam] if shape == "step" else ([2.0 * lam] if shape == "linear" and 2.0 * lam < 25.0 else None)
                integral = quad(lambda x: float(retention(x, shape, lam)), 0.0, 25.0,
                                points=points, epsabs=1e-13, epsrel=1e-13)[0]
                for soiling in (-0.01, 0.0, 0.026):
                    direct = (0.03 - soiling) * integral / 25.0
                    compact = (0.03 - soiling) * float(persistence(shape, lam, 25.0))
                    maximum = max(maximum, abs(direct - compact))
                    cases += 1
    return {"cases": cases, "largest_absolute_difference": maximum}


def soiling_bound_check() -> dict:
    count = 0
    failures = 0
    for nc in (12.0, 52.0, 360.0):
        for nf in (24.0, 36.0, 60.0):
            shape = "exponential"
            phi = float(persistence(shape, nf / nc, 25.0))
            for s in (-0.02, -0.005, 0.005, 0.02, 0.026):
                lo = 0.03 * phi - s
                hi = (0.03 - s) * phi
                lower, upper = min(lo, hi), max(lo, hi)
                t = np.linspace(0.0, 25.0, 10001)
                r = retention(t, shape, nf / nc)
                for exponent in (0.0, 1.0):
                    value = np.trapezoid(0.03 * r - s * r**exponent, t) / 25.0
                    failures += not (lower - 1e-8 <= value <= upper + 1e-8)
                    count += 1
    return {"cases": count, "failures": int(failures)}


def mechanism_check() -> dict:
    count = failures = 0
    for life in (1.0, 3.0, 19.23076923076923, 83.33333333333333):
        for shape_a in ("linear", "exponential", "weibull2"):
            for shape_c in ("linear", "exponential", "weibull2"):
                t = np.linspace(0.0, 25.0, 50001)
                abrasion = retention(t, shape_a, life)
                chemical = retention(t, shape_c, 18.75)
                humidity = retention(t, "exponential", 50.0)
                curves = np.array([abrasion, chemical, humidity])
                means = curves.mean(axis=1)
                combined = curves.prod(axis=0).mean()
                failures += not (means.prod() - 1e-10 <= combined <= means.min() + 1e-10)
                count += 1
    return {"cases": count, "failures": int(failures)}


def weighted_step_daily(life_years: float, start_day: int = 0, seed: int = 20250308,
                        degradation: float = 0.005, clouds: bool = True) -> float:
    """Daily numerical evaluation of definition (D), returning fractional Yd."""
    days = 25 * 365
    t = np.arange(days, dtype=float)
    life_days = life_years * 365.0
    season = 1.0 + 0.6 * np.cos(2.0 * np.pi * ((start_day + t) % 365.0 - 171.0) / 365.0)
    weight = season * np.exp(-degradation * t / 365.0)
    if clouds:
        rng = np.random.default_rng(seed)
        cloud = rng.uniform(0.25, 1.75, days)
        weight *= cloud
    active = t < life_days
    return 0.03 * weight[active].sum() / weight.sum()


def weighting_scenarios(seeds: dict) -> pd.DataFrame:
    rows = []
    for name, life, start, key in (
        ("porous_monthly", 3.0, 0, "monthly"),
        ("porous_weekly", 36.0 / 52.0, 0, "weekly"),
        ("dense_weekly", 1000.0 / 52.0, 0, "dense_weekly"),
        ("install_january", 36.0 / 52.0, 0, "january"),
        ("install_april", 36.0 / 52.0, 90, "april"),
        ("install_july", 36.0 / 52.0, 181, "july"),
        ("install_october", 36.0 / 52.0, 273, "october"),
    ):
        exact = weighted_step_daily(life, start_day=start, seed=int(seeds[key]))
        compact = 0.03 * life / 25.0
        rows.append({"case": name, "life_years": life, "start_day": start,
                     "seed": int(seeds[key]), "Yd_exact_points": 100.0 * exact,
                     "Yd_compact_points": 100.0 * compact,
                     "relative_difference_percent": 100.0 * (exact / compact - 1.0)})
    return pd.DataFrame(rows)


def dynamic_soiling(seeds: dict) -> pd.DataFrame:
    """Sixteen non-calibrated dynamic cases (4 lives × 2 κ × 2 ρ).

    The daily uncoated dirt accumulation rate is 0.0016 day^-1 and cleaning
    resets accumulated dirt. κ=+0.5 means 50% faster accumulation on coated
    glass. The monthly effective interval is stored explicitly; the resulting
    s0=1.221% reproduces the rounded +0.211/-0.866 scenario in the manuscript.
    """
    month_days = 30.515
    rate = 0.0016
    cases = (
        ("porous_monthly", 36 * 30.0 / (25 * 365.0), month_days),
        ("porous_weekly", (36.0 / 52.0) / 25.0, 7.0),
        ("dense_monthly", 1.0, month_days),
        ("dense_weekly", min(1.0, (1000.0 / 52.0) / 25.0), 7.0),
    )
    rows = []
    for name, phi, interval in cases:
        for kappa in (-0.5, 0.5):
            s0 = kappa * rate * interval / 2.0
            for mode in ("decaying", "constant"):
                yd = ((0.03 - s0) * phi if mode == "decaying" else 0.03 * phi - s0)
                rows.append({"case": name, "persistence": phi, "kappa": kappa,
                             "cleaning_interval_days": interval, "s0": s0,
                             "soiling_mode": mode, "Yd_points": 100.0 * yd})
    return pd.DataFrame(rows)


def propagate(seed: int, draws: int = 40000) -> pd.DataFrame:
    """Assumption-range propagation for the four Table S9 scenarios."""
    selected = (SCENARIOS[0], SCENARIOS[1], SCENARIOS[4], SCENARIOS[5])
    rows = []
    for row_index, scenario in enumerate(selected):
        rng = np.random.default_rng(seed + row_index)
        g = rng.uniform(0.02, g_max(), draws)
        shape_index = rng.integers(0, 4, draws)
        nf = rng.uniform(scenario.nf_low, scenario.nf_high, draws)
        # Field/stress conversion is an alternative assumption, not a measured
        # distribution. It is selected with probability 0.5.
        alternative = rng.random(draws) < 0.5
        if scenario.coating == "porous":
            nf_alt = rng.uniform(24.0, 60.0, draws)
            nf = np.where(alternative, nf_alt, nf)
            stress = 1.0
        else:
            stress = np.where(alternative, 16.7, 1.0)
        life = nf / scenario.cleanings_per_year / stress
        phi = np.empty(draws)
        for i, shape in enumerate(SHAPES):
            selected_shape = shape_index == i
            phi[selected_shape] = persistence(shape, life[selected_shape], 25.0)
        yd = g * phi
        rows.append({"scenario": scenario.name, "seed": seed + row_index,
                     "draws": draws, "q05_Yd_points": 100.0 * np.quantile(yd, 0.05),
                     "median_Yd_points": 100.0 * np.quantile(yd, 0.5),
                     "q95_Yd_points": 100.0 * np.quantile(yd, 0.95),
                     "interpretation": "assumption-conditional scenario range"})
    return pd.DataFrame(rows)
