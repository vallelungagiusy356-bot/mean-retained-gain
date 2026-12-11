# Mean Retained Gain — reproduction package

Executable calculations supporting **“From Optical Gain to Retained Energy Benefit: An Identifiability Framework for Photovoltaic Anti-Reflective Coatings”**, prepared as a framework manuscript for Solar Energy.

> **Scope:** this package is the computational reference implementation for an identifiability framework. It checks formulas, implementation and assumption-conditional scenarios. It does not measure the retention curve `r(t)`, validate hypotheses A1–A6, or predict the field life of a coating. Scenario quantiles are not experimental uncertainties or confidence intervals. The observable definition, mathematical bounds and non-identifiability result do not depend on the optional scenarios being physically correct.

## Open in Google Colab

The Colab entry point is [`notebook/Mean_Retained_Gain_Colab.ipynb`](notebook/Mean_Retained_Gain_Colab.ipynb).

After creating the public GitHub repository:

1. replace `YOUR-GITHUB-USERNAME` in the notebook, `CITATION.cff` and this README with the actual GitHub user or organisation;
2. commit and push the change;
3. use this badge/link:

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-GITHUB-USERNAME/mean-retained-gain/blob/main/notebook/Mean_Retained_Gain_Colab.ipynb)
```

Before publication, the notebook can also be uploaded manually to Colab together with a local copy of the repository.

## Local reproduction

Python 3.12 is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The command rewrites every file in `results/`. It returns a non-zero exit code if any of the 23 pass/fail checks fails. Expected summary:

```text
checks_total: 29
pass_criteria: 23
passed: 23
failed: 0
numeric_reports: 6
propagation_rows: 4
propagation_draws_per_row: 40000
```

Run the additional deterministic unit tests with:

```bash
python -m unittest discover -s tests -v
```

Expected result: eight tests run and all pass (`Ran 8 tests` / `OK`).

## What is regenerated

- **29 implementation checks:** 23 pass criteria and six numerical reports.
- **Tables S8 and S9:** the full persistence matrix and the cleaning-frequency comparison, both confined to the Supplementary worked examples.
- **Table S2:** Shockley–Queisser photocurrent margins from the 2002-point ASTM G173 global spectrum.
- **Table S4:** compact summary of the implementation suite.
- **Table S5:** interval-dependent wear scenarios, including continuous cycle counts and the published integer endpoints.
- **Sixteen dynamic-soiling cases:** four coating/cleaning cases × two `κ` values × two soiling dynamics.
- **Four propagation rows:** exactly 40,000 seeded draws per row.
- **Figure 1:** the same `N_f = 36` endpoint interpreted as abrupt step failure or as 10% residual retention for exponential and Weibull curves; `results/Figure_1_Nf_endpoint.csv` reports `φ_dur = 0.120`, `0.052115` and `0.070084` and the corresponding `Y_d` values.
- **Figure S2:** decaying versus constant additional soiling, including the `+0.211` and `−0.866` percentage-point outcomes after rounding.
- **Execution metadata:** package versions, platform, all seeds and the spectrum SHA-256.
- **Bounded external field check:** Nishioka et al. (2019), including the authors' published mean ratio `1.039` and a separately labelled approximate digitisation of Fig. 2c (`results/nishioka_field_check.json` and `results/nishioka_fig2c_digitised_columns.csv`).

## Repository layout

```text
config/
  parameters.json          numerical inputs and scenario definitions
  seeds.json               every random seed
  nishioka_digitisation.json  figure axes, dates and pixel thresholds
mrg/
  core.py                  equations, decay laws and gain metrics
  device.py                ASTM G173 and device-margin calculations
  simulations.py           random checks and dynamic scenarios
  tables.py                manuscript and supplementary tables
  checks.py                the 29-check suite
  field_validation.py      bounded Nishioka figure-trend analysis
  nf_endpoint.py            Figure 2 endpoint-interpretation comparison
notebook/
  Mean_Retained_Gain_Colab.ipynb
data/
  raw/ASTMG173.csv         complete 2002-row spectrum
  raw/nishioka_2019_fig2c.jpg  CC BY source figure for approximate digitisation
  processed/               device inputs and source provenance
results/                   regenerated CSV, JSON and PNG outputs
reproduce.py               single reproduction command
```

## Numerical conventions and audit notes

This repository is a **clean reconstruction from the equations and numerical statements in the manuscript**, not a recovery of an earlier, unavailable author script. Every reconstructed modelling choice is exposed in source code and configuration.

Two conventions were not fully specified in the manuscript and are therefore flagged rather than silently copied:

1. **Table S5 integer endpoints.** The continuous interval-wear equation gives 197.18 and 1080 daily cycles for `α = 0.5` and `α = 1`, whereas the SI displays 198 and 1079. `results/Table_S5.csv` contains both the continuous values and the published integer values; persistence uses the published endpoints. A discrete endpoint convention should be added to the SI, or the two displayed integers should be aligned to a declared rounding rule.
2. **Random seasonal/cloud realisations.** The SI states seasonal irradiation, random daily cloudiness and module degradation but does not specify the original cloud distribution or seeds. This package declares a uniform daily multiplier in `[0.25, 1.75]`, with unit mean, and fixed seeds. `results/weighting_scenarios.csv` reports the resulting values. The previously printed seasonal percentages are not hard-coded as outputs; any residual differences must be resolved by supplying the original generator or updating the SI to this declared implementation.

For the random Property 2 test, “allowed to rise” is explicitly implemented as a sparse reversal scenario with probability 0.015 per curve. The fixed seed reproduces 214 lower-bound failures among 6000 sets. The patch seed reproduces a maximum 1.3% difference. These are implementation scenarios, not physical estimates.

The ASTM integration uses trapezoidal quadrature over tabulated wavelengths up to `hc/Eg`. Small differences from printed reference currents are retained in `Table_S2.csv`; the adopted published currents and recalculated currents are separate columns.

## Data provenance

- ASTM G173-03 (reapproved 2020), global tilted spectrum, 2002 rows from 280 to 4000 nm. The standard is identified by DOI [10.1520/G0173-03R20](https://doi.org/10.1520/G0173-03R20); the numerical table is distributed with pvlib 0.13.1 and saved here as a standalone CSV.
- Device inputs and literature values: see [`data/processed/provenance.csv`](data/processed/provenance.csv) and the manuscript references.
- Nishioka, Moe and Ota, *Coatings* 2019, 9, 49, DOI [10.3390/coatings9010049](https://doi.org/10.3390/coatings9010049), CC BY 4.0. The original Fig. 2c image is included for documented secondary digitisation. The authors' published mean `NPR_C/NPR_B = 1.039` (3.9% gain) is authoritative; the image-derived mean is not a correction.
- No new experimental data are included. Original daily Nishioka data and serial post-cleaning reflectance, EQE or `J_SC` curves are unavailable.

## Interpretation boundary

A cycle count `N_f` does not determine persistence without `r(t)`, a decay law and a declared failure criterion. The field value of 36 cleanings refers to a 10%-remaining-area endpoint, not directly to integral lifetime. The exponents `α = 0.5` and `α = 1`, the dynamic-soiling cases and all propagated ranges are non-calibrated scenarios.

The Nishioka analysis is a **limited field consistency check**, not general physical validation. Its non-negative approximate graphical trend is compatible with high persistence over 3.5 years at one relatively clean site. It does not identify `Λ` or a decay shape, validate A6, establish resistance to abrasive/robotic cleaning, or estimate soiling in a dusty climate. The summary therefore records `physical_validation: limited_field_check` rather than a Boolean claim of universal validation.

## Licence and citation

Code is released under the MIT Licence. See `CITATION.cff` for software citation metadata. Source publications retain their original rights; this repository does not grant a new licence over ASTM standards or third-party publications.
