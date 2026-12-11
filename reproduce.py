#!/usr/bin/env python3
"""One-command reproduction: python reproduce.py"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from mrg import __version__
from mrg.checks import run_checks
from mrg.device import device_table, gap_shifts
from mrg.simulations import dynamic_soiling, propagate, weighting_scenarios
from mrg.tables import table_one, table_two, table_s4, table_s5
from mrg.field_validation import digitise_nishioka
from mrg.nf_endpoint import save_endpoint_figure

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value) -> None:
    def convert(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert) + "\n")


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    # Remove superseded manuscript-numbered outputs so stale files cannot be
    # mistaken for part of the current framework/supplementary structure.
    for legacy in ("Table_1.csv", "Table_2.csv", "Figure_2_Nf_endpoint.csv", "Figure_2_Nf_endpoint.png",
                   "Figure_3_soiling_scenarios.png", "Figure_4_soiling_scenarios.png"):
        (RESULTS / legacy).unlink(missing_ok=True)
    seeds = json.loads((ROOT / "config/seeds.json").read_text())
    spectrum = ROOT / "data/raw/ASTMG173.csv"

    checks, details = run_checks(seeds, spectrum)
    check_frame = pd.DataFrame(checks)
    check_frame["status"] = check_frame.apply(
        lambda r: "PASS" if r.kind == "pass" and r.passed else
                  ("FAIL" if r.kind == "pass" else "NUMBER"), axis=1)
    check_frame.to_csv(RESULTS / "29_checks.csv", index=False)
    save_json(RESULTS / "check_details.json", details)

    devices = device_table(spectrum)
    devices.to_csv(RESULTS / "Table_S2.csv", index=False)
    gap_shifts(spectrum).to_csv(RESULTS / "Table_S2_gap_shifts.csv", index=False)
    table_one().to_csv(RESULTS / "Table_S8.csv", index=False)
    table_two().to_csv(RESULTS / "Table_S9.csv", index=False)
    endpoint = save_endpoint_figure(RESULTS)
    endpoint.to_csv(RESULTS / "Figure_1_Nf_endpoint.csv", index=False)
    s5 = table_s5()
    s5.to_csv(RESULTS / "Table_S5.csv", index=False)
    table_s4(checks).to_csv(RESULTS / "Table_S4.csv", index=False)
    weighting_scenarios(seeds).to_csv(RESULTS / "weighting_scenarios.csv", index=False)
    dynamic = dynamic_soiling(seeds)
    dynamic.to_csv(RESULTS / "dynamic_soiling_16_cases.csv", index=False)
    propagation = propagate(int(seeds["propagation"]))
    propagation.to_csv(RESULTS / "propagation_40000_draws_per_row.csv", index=False)
    nishioka_columns, nishioka_summary = digitise_nishioka(ROOT)
    save_json(RESULTS / "nishioka_field_check.json", nishioka_summary)

    selected = dynamic[(dynamic.case == "porous_monthly") & (dynamic.kappa == 0.5)]
    fig, ax = plt.subplots(figsize=(8.2, 4.32))
    labels = ["Additional soiling\ndecays with coating", "Additional soiling\nremains constant"]
    values = [float(selected.loc[selected.soiling_mode == mode, "Yd_points"].iloc[0])
              for mode in ("decaying", "constant")]
    colors = ["#287D8E", "#B65C4A"]
    bars = ax.barh(labels, values, color=colors, height=0.52)
    ax.axvline(0, color="#263238", linewidth=0.9)
    ax.set_xlabel("Mean retained gain $Y_d$ (percentage points)")
    ax.set_title("Illustrative scenario: soiling dynamics can reverse the sign of $Y_d$", pad=30)
    ax.text(0.0, 1.015, "Illustrative scenario outputs only — assumption-conditional and non-calibrated.\nPorous silica; monthly cleaning; κ = +0.5",
            transform=ax.transAxes, fontsize=9, color="#526066")
    for bar, value in zip(bars, values):
        ax.text(value + (0.035 if value >= 0 else -0.035), bar.get_y()+bar.get_height()/2,
                f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right",
                fontweight="bold")
    ax.set_xlim(min(values)-0.35, max(values)+0.35)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "Figure_S2_soiling_scenarios.png", dpi=220)
    plt.close(fig)

    environment = {
        "package_version": __version__, "python": sys.version,
        "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "spectrum_sha256": sha256(spectrum), "seeds": seeds,
        "draws_per_propagation_row": 40000,
    }
    save_json(RESULTS / "execution_environment.json", environment)

    passed = int((check_frame.status == "PASS").sum())
    failed = int((check_frame.status == "FAIL").sum())
    numeric = int((check_frame.status == "NUMBER").sum())
    summary = {
        "checks_total": len(check_frame), "pass_criteria": passed+failed,
        "passed": passed, "failed": failed, "numeric_reports": numeric,
        "dynamic_selected_points": details["dynamic_soiling_selected"],
        "propagation_rows": len(propagation),
        "propagation_draws_per_row": 40000,
        "physical_validation": "limited_field_check",
        "field_check": "Nishioka et al. (2019): published 3.9% mean gain and 3.5-year persistence; approximate figure trend only.",
        "scope": "Implementation checks plus a bounded external field consistency check. No measured serial r(t), no calibration of A6, no abrasion-to-field validation, and no universal decay-law validation."
    }
    save_json(RESULTS / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
