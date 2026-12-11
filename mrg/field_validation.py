"""Approximate, openly documented digitisation of Nishioka et al. (2019), Fig. 2c.

The authors' published mean NPR_C/NPR_B = 1.039 is authoritative. The image-derived
series is used only to inspect the sign of the post-coating trend. It is not the
original daily dataset and must not replace the published average.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def digitise_nishioka(root: Path):
    config = json.loads((root / "config/nishioka_digitisation.json").read_text())
    image_path = root / "data/raw/nishioka_2019_fig2c.jpg"
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=float)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    threshold = config["red_threshold"]
    mask = ((red > threshold["min_red"]) &
            (red - green > threshold["red_minus_green"]) &
            (red - blue > threshold["red_minus_blue"]))
    ys, xs = np.nonzero(mask)
    axis = config["axes"]
    ratio = axis["ratio_high"] - (ys - axis["y_at_ratio_1_1"]) * (
        (axis["ratio_high"] - axis["ratio_low"]) /
        (axis["y_at_ratio_0_9"] - axis["y_at_ratio_1_1"]))
    start = pd.Timestamp(config["start_date"])
    end = pd.Timestamp(config["end_date"])
    days = (xs - axis["x_start"]) * (end - start).days / (axis["x_end"] - axis["x_start"])
    pixels = pd.DataFrame({
        "x": xs, "ratio": ratio,
        "date": start + pd.to_timedelta(days, unit="D"),
    })
    pixels = pixels[(pixels.x >= axis["x_start"]) & (pixels.x <= axis["x_end"])]
    coating_date = pd.Timestamp(config["coating_date"])
    post = pixels[pixels.x > config["post_coating_min_x"]].copy()
    columns = post.groupby("x", as_index=False).agg(
        ratio=("ratio", "median"), date=("date", "first"), red_pixels=("ratio", "size"))
    columns["years_since_coating"] = (columns.date - coating_date).dt.days / 365.2425
    slope, intercept = np.polyfit(columns.years_since_coating, columns.ratio, 1)
    columns.to_csv(root / "results/nishioka_fig2c_digitised_columns.csv", index=False)
    summary = {
        "source": "Nishioka, Moe and Ota, Coatings 2019, 9, 49, Fig. 2c; DOI 10.3390/coatings9010049",
        "published_mean_ratio": 1.039,
        "published_mean_gain_percent": 3.9,
        "published_observation_end": config["end_date"],
        "coating_date": config["coating_date"],
        "image_derived_post_mean_ratio": float(columns.ratio.mean()),
        "image_derived_post_median_ratio": float(columns.ratio.median()),
        "image_derived_trend_per_year": float(slope),
        "image_derived_intercept": float(intercept),
        "post_coating_pixel_columns": int(len(columns)),
        "scope": "Approximate graphical trend check only; not original daily data, not a correction of the published 3.9% mean, not a fitted decay law, and not validation of A6 or abrasive-cleaning durability.",
        "calibration": config,
    }
    return columns, summary
