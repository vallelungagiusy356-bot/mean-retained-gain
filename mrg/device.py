"""ASTM G173 Shockley--Queisser photocurrent calculations for Table S2."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.constants import elementary_charge, h, c
from scipy.optimize import brentq

from .core import g_max

# Published measured currents and adopted reference currents. References are
# documented in data/processed/provenance.csv and README.md.
DEVICE_INPUTS = (
    ("CIGS", 1.12, 43.90, 39.58, "Green et al. 2024; Guillemoles et al. 2019"),
    ("CdTe", 1.42, 32.10, 30.25, "Green et al. 2024; Guillemoles et al. 2019"),
    ("GaAs", 1.42, 32.10, 29.78, "Green et al. 2024; Guillemoles et al. 2019"),
    ("Perovskite, 1.57 eV", 1.57, 26.55, 24.16, "Green et al. 2026; ASTM G173 recalculation"),
    ("Perovskite, 1.67 eV", 1.67, 23.38, 20.77, "Green et al. 2026; ASTM G173 recalculation"),
    ("c-Si", 1.10, 44.30, 41.45, "Green et al. 2024; Guillemoles et al. 2019"),
)


def load_spectrum(path: str | Path):
    frame = pd.read_csv(path)
    if len(frame) != 2002:
        raise ValueError(f"ASTM G173 must contain 2002 rows, found {len(frame)}")
    wavelength_m = frame["wavelength_nm"].to_numpy(float) * 1e-9
    irradiance = frame["global_W_m2_nm"].to_numpy(float) * 1e9  # W m^-2 m^-1
    photon_flux = irradiance * wavelength_m / (h * c)
    return wavelength_m, photon_flux


def sq_photocurrent(gap_ev: float, wavelength_m, photon_flux) -> float:
    """Ideal step-EQE photocurrent in mA cm^-2, front hemisphere only.

    The tabulated G173 grid is integrated with the trapezoidal rule over all
    tabulated wavelengths not above hc/Eg. No blackbody recombination current
    is subtracted because this is the photocurrent limit, not full device JV.
    """
    cutoff_m = h * c / (gap_ev * elementary_charge)
    selected = wavelength_m <= cutoff_m
    current_a_m2 = elementary_charge * np.trapezoid(
        photon_flux[selected], wavelength_m[selected])
    return current_a_m2 * 0.1  # A/m² -> mA/cm²


def device_table(spectrum_path: str | Path) -> pd.DataFrame:
    wavelength, flux = load_spectrum(spectrum_path)
    ceiling = g_max()
    rows = []
    for name, gap, sq_reference, measured, source in DEVICE_INPUTS:
        f_sc = measured / sq_reference
        g_sc = sq_reference / measured - 1.0
        regime = "A" if g_sc < 0.03 else ("B" if g_sc <= ceiling else "C")
        recalculated = sq_photocurrent(gap, wavelength, flux)
        rows.append({
            "device": name, "gap_eV": gap,
            "jsc_SQ_adopted_mA_cm2": sq_reference,
            "jsc_measured_mA_cm2": measured,
            "jsc_SQ_recalculated_mA_cm2": recalculated,
            "F_SC": f_sc, "G_SC_fraction": g_sc,
            "G_SC_percent": 100.0 * g_sc,
            "arithmetic_regime": regime,
            "margin_above_gmax_points": 100.0 * (g_sc - ceiling),
            "input_source": source,
        })
    return pd.DataFrame(rows)


def gap_shifts(spectrum_path: str | Path) -> pd.DataFrame:
    """Gap increases at which each arithmetic G_SC reaches exact g_max."""
    wavelength, flux = load_spectrum(spectrum_path)
    ceiling = g_max()
    rows = []
    for name, gap, sq_reference, measured, _ in DEVICE_INPUTS:
        base = sq_photocurrent(gap, wavelength, flux)
        use_offset = name in {"CIGS", "CdTe", "GaAs", "c-Si"}

        def adjusted_sq(test_gap):
            recomputed = sq_photocurrent(test_gap, wavelength, flux)
            return sq_reference + recomputed - base if use_offset else recomputed

        def objective(test_gap):
            return adjusted_sq(test_gap) / measured - 1.0 - ceiling

        shift = brentq(objective, gap, gap + 0.2) - gap
        rows.append({"device": name, "gap_shift_to_gmax_meV": 1000.0 * shift})
    return pd.DataFrame(rows)


def alternative_silicon_margin() -> dict[str, float]:
    measured = 41.45
    reference = 43.4
    g_sc = reference / measured - 1.0
    return {"F_SC": measured / reference, "G_SC_percent": 100.0 * g_sc,
            "margin_above_gmax_points": 100.0 * (g_sc - g_max())}


def threshold_gaps(spectrum_path: str | Path) -> dict[str, float]:
    """Gap below which regime C holds for the unassigned v63 records."""
    wavelength, flux = load_spectrum(spectrum_path)
    ceiling = g_max()
    result = {}
    for name, measured in (("perovskite_v63", 26.39), ("organic_v63", 24.24)):
        def objective(gap):
            return sq_photocurrent(gap, wavelength, flux) / measured - 1.0 - ceiling
        result[name] = brentq(objective, 1.0, 2.0)
    return result
