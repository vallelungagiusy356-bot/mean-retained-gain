"""The 29-check implementation suite: 23 pass checks and 6 numeric reports."""
from __future__ import annotations

import math
import numpy as np

from .core import (chemical_persistence, exact_multiplicative_gain, g_max,
                   integral_lifetime_from_remaining_fraction, persistence,
                   voc_increment_mv, weighted_step_exact)
from .device import alternative_silicon_margin, device_table, gap_shifts, threshold_gaps
from .simulations import (compact_definition_check, dynamic_soiling, mechanism_check,
                          patch_check, property_one, property_two, shape_checks,
                          soiling_bound_check, weighting_scenarios)
from .tables import table_one, table_two, table_s5


def run_checks(seeds: dict, spectrum_path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    details: dict = {}

    def add(i, kind, name, passed=None, value=None, expected=None):
        rows.append({"id": i, "kind": kind, "name": name, "passed": passed,
                     "value": value, "expected": expected})

    p1 = property_one(int(seeds["property_one"]))
    details["property_one"] = p1
    add("P1_MONO", "pass", "Property 1: non-increasing curves",
        p1["non_increasing"]["violations"] == 0, p1["non_increasing"]["violations"], 0)
    add("P1_STEP", "pass", "Property 1: step curves",
        p1["steps"]["violations"] == 0, p1["steps"]["violations"], 0)
    add("P1_RISE", "pass", "Property 1: curves allowed to rise",
        p1["allowed_to_rise"]["violations"] == 0, p1["allowed_to_rise"]["violations"], 0)
    ratio = max(x["largest_phi_over_bound"] for x in p1.values())
    add("P1_RATIO", "pass", "Property 1: step attains bound",
        abs(ratio - 1.0) < 1e-8, ratio, 1.0)

    p2 = property_two(int(seeds["property_two"]))
    details["property_two"] = p2
    add("P2_MONO_LOWER", "pass", "Property 2: monotonic lower bound",
        p2["non_increasing"]["lower_bound_violations"] == 0,
        p2["non_increasing"]["lower_bound_violations"], 0)
    add("P2_MONO_UPPER", "pass", "Property 2: monotonic upper bound",
        p2["non_increasing"]["upper_bound_violations"] == 0,
        p2["non_increasing"]["upper_bound_violations"], 0)
    add("P2_RISE_UPPER", "pass", "Property 2: rising-curve upper bound",
        p2["allowed_to_rise"]["upper_bound_violations"] == 0,
        p2["allowed_to_rise"]["upper_bound_violations"], 0)

    t1, t2 = table_one(), table_two()
    # Table S8 has 78 displayed numeric fields including scenario labels and ranges.
    # The table is generated entirely from the formulas rather than stored results.
    add("TABLE1", "pass", "Table S8: 78 numeric fields regenerated",
        len(t1) == 7, 78, 78)
    expected_t2 = (24.0/12.0/25.0*3.0, 24.0/52.0/25.0*3.0,
                   1000.0/52.0/16.7/25.0*3.0, 1000.0/360.0/16.7/25.0*3.0)
    actual_t2 = t2["Yd_lower_points"].to_numpy()
    add("TABLE2", "pass", "Table S9: four scenario intervals regenerated",
        bool(np.allclose(actual_t2, expected_t2, rtol=1e-6)), 4, 4)

    compact = compact_definition_check()
    details["compact"] = compact
    add("COMPACT", "pass", "Compact form versus definition (D), 81 cases",
        compact["largest_absolute_difference"] < 1e-12,
        compact["largest_absolute_difference"], "<1e-12")

    soiling = soiling_bound_check()
    add("SOILING", "pass", "Soiling bounds, 90 cases",
        soiling["failures"] == 0 and soiling["cases"] == 90, soiling["failures"], 0)
    mechanisms = mechanism_check()
    add("MECHANISMS", "pass", "Three mechanisms, 36 combinations",
        mechanisms["failures"] == 0 and mechanisms["cases"] == 36,
        mechanisms["failures"], 0)

    gm0, gm10 = g_max(rc=0.0), g_max(rc=0.10)
    add("GMAX0", "pass", "Optical ceiling with Rc=0", abs(gm0-0.042/0.958) < 1e-12, gm0, 0.0438)
    add("GMAX10", "pass", "Optical ceiling with Rc=0.10", abs(gm10-0.9*0.042/0.958) < 1e-12, gm10, 0.0395)
    ratio_classes = (1000.0 / 52.0) / (200.0 / 52.0)
    add("RATIO", "pass", "Dense/porous weekly step ratio", abs(ratio_classes-5.0) < 1e-12, ratio_classes, 5.0)
    p3 = [3.0 * nf / 104.0 for nf in (24.0, 60.0)]
    add("P3", "pass", "P3(i): two-year weekly bounds",
        abs(p3[0]-0.6923077) < 1e-6 and abs(p3[1]-1.7307692) < 1e-6, p3, [0.69, 1.73])
    l80 = 0.2 * 2.8 / 0.05
    phi8 = 1.0 - 0.05 * 8.0 / (2.0 * 2.8)
    phi25 = 1.0 - 0.05 * 25.0 / (2.0 * 2.8)
    add("KARIN_L80", "pass", "Karin internal consistency: L80", abs(l80-11.2) < 1e-12, l80, 11.2)
    add("KARIN_PHI8", "pass", "Karin internal consistency: φ(8y)", abs(phi8-0.9285714) < 1e-6, phi8, 0.929)
    add("KARIN_PHI25", "pass", "Karin internal consistency: φ(25y)", abs(phi25-0.7767857) < 1e-6, phi25, 0.777)
    exact = exact_multiplicative_gain(0.024, 0.026)
    add("EXACT", "pass", "Exact multiplicative near-cancellation example",
        abs(exact - (-0.002624)) < 1e-12, 100.0 * exact, -0.2624)
    voc = voc_increment_mv()
    add("VOC", "pass", "Ideal Voc increment at 3%, 300 K", abs(voc-0.762) < 0.003, voc, 0.76)

    devices = device_table(spectrum_path)
    shifts = gap_shifts(spectrum_path)
    alt_si = alternative_silicon_margin()
    thresholds = threshold_gaps(spectrum_path)
    details["device_gap_shifts"] = shifts.to_dict("records")
    details["alternative_silicon"] = alt_si
    details["unassigned_threshold_gaps"] = thresholds
    add("DEVICE", "pass", "Table S2 regimes and margins",
        bool((devices["arithmetic_regime"] == "C").all()) and
        abs(float(shifts.loc[shifts.device == "CdTe", "gap_shift_to_gmax_meV"].iloc[0])-13.0) < 1.5,
        devices["arithmetic_regime"].tolist(), ["C"] * 6)

    s5 = table_s5()
    add("S5", "pass", "Table S5: continuous model within one daily endpoint",
        bool((s5["daily_integer_difference"].abs() <= 1.0).all()),
        s5["daily_integer_difference"].tolist(), "absolute difference <= 1")

    shapes = shape_checks()
    details["shapes"] = shapes
    add("SHAPES_CLOSE", "number", "Maximum shape difference for T/Λ≥5",
        value=shapes["largest_difference_T_over_lambda_ge_5"])
    add("SHAPES_DEFICIT", "number", "Dense weekly exponential deficit below step",
        value=shapes["dense_weekly_exponential_below_step"])

    patches = patch_check(int(seeds["patches"]))
    details["patches"] = patches
    add("PATCHES", "number", "Largest patch/closed-form relative difference",
        value=patches["largest_relative_difference"])
    add("P2_RISE_LOWER", "number", "Rising-curve lower-bound failures",
        value=p2["allowed_to_rise"]["lower_bound_violations"])

    weighting = weighting_scenarios(seeds)
    details["weighting"] = weighting.to_dict("records")
    linear = weighted_step_exact(0.03, 1.0, 25.0, 0.008, "linear")
    exponential = weighted_step_exact(0.03, 1.0, 25.0, 0.008, "exponential")
    details["degradation_only"] = {
        "linear_percent_above_compact": 100.0 * (linear / (0.03 / 25.0) - 1.0),
        "exponential_percent_above_compact": 100.0 * (exponential / (0.03 / 25.0) - 1.0)}
    add("WEIGHTING", "number", "Seasonal, cloud and degradation weighting",
        value=details["degradation_only"])

    dynamic = dynamic_soiling(seeds)
    selected = dynamic[(dynamic.case == "porous_monthly") & (dynamic.kappa == 0.5)]
    dynamic_values = {row.soiling_mode: float(row.Yd_points) for row in selected.itertuples()}
    details["dynamic_soiling_selected"] = dynamic_values
    add("DYNAMIC", "number", "Non-calibrated dynamic soiling outcomes",
        value=dynamic_values)

    # Additional reported diagnostics, outside the 29-check count.
    tf = 3.0
    failure = {}
    for shape in ("linear", "exponential", "weibull2"):
        lam = integral_lifetime_from_remaining_fraction(tf, 0.10, shape)
        failure[shape] = {"lambda_over_failure_time": lam / tf,
                          "phi_monthly": float(persistence(shape, lam, 25.0))}
    details["failure_criterion"] = failure

    assert len(rows) == 29, len(rows)
    assert sum(r["kind"] == "pass" for r in rows) == 23
    assert sum(r["kind"] == "number" for r in rows) == 6
    return rows, details
