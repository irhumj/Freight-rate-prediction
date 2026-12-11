"""Loading and cleaning of the freight load data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TARGET = "posted_rate"
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load_raw(name: str) -> pd.DataFrame:
    """Read a CSV from data/ and parse the date column."""
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) table built from every pickup and delivery seen.

    Each city has exactly one coordinate pair in the data (checked in EDA), so
    this lets us attach coordinates to inputs that lack them (the December chart).
    """
    parts = []
    for f in frames:
        if "pickup_lat" not in f:
            continue
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def prepare_features(df: pd.DataFrame, coords: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    """Fix input-level data-quality issues shared by training and scoring data.

    - weight: negative values are sign errors (|w| follows the normal weight
      distribution) -> absolute value; missing -> training median.
    - coordinates: filled from the city table when absent (December inputs).
    - dow: day of week, the only calendar feature the model uses.
    """
    out = df.copy()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").abs().fillna(weight_fill)
    out["distance"] = pd.to_numeric(out["distance"], errors="coerce").astype(float)
    for side in ["pickup", "delivery"]:
        for axis in ["lat", "lon"]:
            col = f"{side}_{axis}"
            mapped = out[side].map(coords[axis])
            out[col] = out[col].fillna(mapped) if col in out else mapped
    out["dow"] = pd.to_datetime(out["date"]).dt.dayofweek
    out["lane"] = out["pickup"] + ">" + out["delivery"]
    return out
