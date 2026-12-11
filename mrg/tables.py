"""Regeneration of manuscript Tables 1--2 and Supplementary Tables S4--S5."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .core import SCENARIOS, chemical_persistence, interval_dependent_cycles, persistence


def _range(low, high, decimals=2):
    return f"{low:.{decimals}f}–{high:.{decimals}f}"


def table_one() -> pd.DataFrame:
    rows = []
    for s in SCENARIOS:
        low, high = s.nf_low / s.cleanings_per_year, s.nf_high / s.cleanings_per_year
        row = {"Scenario": s.name, "L (years)": _range(low, high, 2 if low >= 1 else 2)}
        for label, shape in (("Step", "step"), ("Linear", "linear"),
                             ("Exponential", "exponential"), ("Weibull m = 2", "weibull2")):
            lo = float(persistence(shape, low, 25.0))
            hi = float(persistence(shape, high, 25.0))
            decimals = 3 if hi < 0.1 else 2
            row[label] = _range(lo, hi, decimals) if abs(hi-lo) > 0.0005 else f"{lo:.2f}"
        if s.coating == "porous":
            field = 36.0 / s.cleanings_per_year / 25.0
            flo, fhi = 24.0 / s.cleanings_per_year / 25.0, 60.0 / s.cleanings_per_year / 25.0
            dec = 3 if s.cleanings_per_year == 52.0 else (4 if s.cleanings_per_year == 360.0 else 2)
            row["Field / stress"] = f"{field:.{dec}f} ({flo:.{dec}f}–{fhi:.{dec}f}; L = {36.0/s.cleanings_per_year:.2g})"
        else:
            lo = min(1.0, low / s.stress_factor / 25.0)
            hi = min(1.0, high / s.stress_factor / 25.0)
            dec = 3 if s.cleanings_per_year == 360.0 else 2
            row["Field / stress"] = _range(lo, hi, dec)
        rows.append(row)
    rows.append({
        "Scenario": "Porous silica, chemical thinning only (L80 = 7.5–25 years; Λ = 18.8–62.5 years)",
        "L (years)": "–", "Step": "–",
        "Linear": _range(chemical_persistence(7.5, 25.0), chemical_persistence(25.0, 25.0), 2),
        "Exponential": "–", "Weibull m = 2": "–", "Field / stress": "–"})
    return pd.DataFrame(rows)


def table_two() -> pd.DataFrame:
    values = []
    for index in (0, 1, 4, 5):
        s = SCENARIOS[index]
        upper = min(1.0, s.nf_high / s.cleanings_per_year / 25.0) * 3.0
        if s.coating == "porous":
            lower = 24.0 / s.cleanings_per_year / 25.0 * 3.0
        else:
            lower = s.nf_low / s.cleanings_per_year / s.stress_factor / 25.0 * 3.0
        values.append((s.name, lower, upper))
    # Manuscript intervals use one significant digit, with two retained for 0.06.
    display = ("0.2–2", "0.06–0.5", "0.1–3", "0.02–2")
    return pd.DataFrame([
        {"Scenario": name, "Yd_lower_points": lo, "Yd_upper_points": hi,
         "Yd (percentage points)": shown}
        for (name, lo, hi), shown in zip(values, display)])


def table_s5() -> pd.DataFrame:
    """Continuous interval-wear results and the published integer endpoints.

    The continuous daily values are 197.18 and 1080. The SI's displayed 198
    and 1079 reflect a discrete endpoint convention not specified in the text;
    both raw and displayed values are therefore retained for audit.
    """
    published = {
        0.0: (36, 36, 36),
        0.5: (36, 75, 198),
        1.0: (36, 156, 1079),
    }
    rows = []
    for alpha in (0.0, 0.5, 1.0):
        raw = [interval_dependent_cycles(36.0, nc, alpha) for nc in (12.0, 52.0, 360.0)]
        pub = published[alpha]
        # Persistence uses the published integer scenario endpoints to regenerate S5.
        phis = [min(1.0, n / nc / 25.0) for n, nc in zip(pub, (12.0, 52.0, 360.0))]
        rows.append({"alpha": alpha,
                     "cycles_monthly_continuous": raw[0], "cycles_weekly_continuous": raw[1],
                     "cycles_daily_continuous": raw[2],
                     "cycles_monthly_SI": pub[0], "cycles_weekly_SI": pub[1], "cycles_daily_SI": pub[2],
                     "phi25_monthly": phis[0], "phi25_weekly": phis[1], "phi25_daily": phis[2],
                     "phi2_weekly": min(1.0, pub[1] / 52.0 / 2.0),
                     "daily_integer_difference": pub[2] - raw[2]})
    return pd.DataFrame(rows)


def table_s4(check_rows: list[dict]) -> pd.DataFrame:
    """Compact audit table corresponding to Supplementary Table S4."""
    by_id = {row["id"]: row for row in check_rows}
    def value(i):
        return by_id[i]["value"]
    rows = [
        ("Property 1", "20,000 random curves in each of three families",
         f"violations={value('P1_MONO')}+{value('P1_STEP')}+{value('P1_RISE')}; largest ratio={by_id['P1_RATIO']['value']:.3f}"),
        ("Property 2", "6,000 random sets of two or three curves",
         f"monotonic lower/upper={value('P2_MONO_LOWER')}/{value('P2_MONO_UPPER')}; rising lower={by_id['P2_RISE_LOWER']['value']}"),
        ("Tables S8 and S9", "Formula recomputation",
         f"Table S8 numeric fields={value('TABLE1')}/78; Table S9 intervals={value('TABLE2')}/4"),
        ("Shapes of r(t)", "Four shapes with common Λ",
         f"T/Λ>=5 maximum={100*by_id['SHAPES_CLOSE']['value']:.2f}%; exponential deficit={100*by_id['SHAPES_DEFICIT']['value']:.1f}%"),
        ("Compact form and definition (D)", "81 A1–A5 cases",
         f"largest difference={by_id['COMPACT']['value']:.2e}"),
        ("Patches and closed forms", "4,000 patches per gradual shape",
         f"largest relative difference={100*by_id['PATCHES']['value']:.1f}%"),
        ("Soiling bounds", "90 endpoint cases", f"failures={value('SOILING')}"),
        ("Three mechanisms", "36 combinations", f"failures={value('MECHANISMS')}"),
        ("Numbers in the main text", "Ceiling, ratios, P3(i), Karin and voltage",
         f"gmax={by_id['GMAX0']['value']:.4%}; ratio={by_id['RATIO']['value']:.2f}; Voc={by_id['VOC']['value']:.3f} mV"),
    ]
    return pd.DataFrame(rows, columns=("Check", "What was tested", "Result"))
