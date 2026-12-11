"""Exploratory analysis: prints the key data-quality findings and saves figures.

Run:  python -m src.eda      (figures -> reports/figures/)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import TARGET, city_coordinates, load_raw, prepare_features
from .model import LogLinearRateModel, flag_label_outliers

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
INK, ACCENT, MUTED = "#064A56", "#C8553D", "#9DAFB3"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E9EA", linewidth=0.8)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    tr, va = load_raw("train_test.csv"), load_raw("validation.csv")

    print("== Shapes and date ranges ==")
    print(f"train_test : {tr.shape}, {tr.date.min():%Y-%m-%d} -> {tr.date.max():%Y-%m-%d}")
    print(f"validation : {va.shape}, {va.date.min():%Y-%m-%d} -> {va.date.max():%Y-%m-%d}")
    print("\n== Missing values ==")
    print(pd.concat({"train": tr.isna().sum(), "validation": va.isna().sum()}, axis=1).query("train>0 or validation>0"))
    print(f"\nNegative weights: train {(tr.weight < 0).sum()}, validation {(va.weight < 0).sum()}")
    print(f"Duplicate load_ids: train {tr.load_id.duplicated().sum()}, validation {va.load_id.duplicated().sum()}")
    seen = set(tr.pickup) | set(tr.delivery)
    new = sorted((set(va.pickup) | set(va.delivery)) - seen)
    touch = ~(va.pickup.isin(seen) & va.delivery.isin(seen))
    print(f"Cities in validation never seen in training: {new} -> {touch.sum()} loads ({touch.mean():.1%})")

    coords = city_coordinates(tr, va)
    d = prepare_features(tr, coords, tr.weight.abs().median())
    bad = flag_label_outliers(d)
    print(f"Corrupted posted_rate labels flagged: {bad.sum()} ({bad.mean():.1%})")
    m = LogLinearRateModel().fit(d[~bad])
    d["ratio"] = d[TARGET] / m.predict(d)
    print("  flagged rows: actual / expected rate quartiles:", d.loc[bad, "ratio"].quantile([.25, .5, .75]).round(2).tolist())
    d["rpm"] = d[TARGET] / d.distance

    # 1. rate per mile vs distance (shows taper + label outliers)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.scatter(d.loc[~bad, "distance"], d.loc[~bad, "rpm"], s=2, alpha=0.15, color=INK, label="clean")
    ax.scatter(d.loc[bad, "distance"], d.loc[bad, "rpm"], s=6, alpha=0.7, color=ACCENT, label=f"flagged corrupt label (n={bad.sum()})")
    ax.set_yscale("log"); ax.set_xlabel("distance (miles)"); ax.set_ylabel("posted rate per mile ($, log)")
    style(ax, "Rate per mile tapers with distance; ~1.4% of labels are off by 3-4x"); ax.legend(frameon=False, markerscale=3)
    fig.tight_layout(); fig.savefig(FIG / "rpm_vs_distance.png"); plt.close(fig)

    # 2. monthly level vs market_index (why market_index was not used)
    c = d[~bad].copy()
    c["res"] = np.log(c[TARGET]) - m.predict_log(c)
    month = c.groupby(c.date.dt.month).agg(level=("res", "mean"), mi=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.bar(month.index, 100 * month.level, color=INK, alpha=0.85, label="rate level vs model (%)")
    ax2 = ax.twinx(); ax2.plot(month.index, month.mi, color=ACCENT, marker="o", label="mean market_index")
    ax.set_xticks(range(1, 11)); ax.set_xlabel("month of 2025"); ax.set_ylabel("rate level (%)"); ax2.set_ylabel("market_index")
    style(ax, "Rate level and market_index diverge (Jan vs Sep) -> not a stable predictor")
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.86), frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "monthly_level_vs_market_index.png"); plt.close(fig)

    # 3. day-of-week effect
    dow = c.assign(raw=np.log(c.rpm) - np.log(c.groupby(["lane", "equipment"]).rpm.transform("median"))).groupby("dow").raw.mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow - dow.mean(), color=INK)
    ax.set_ylabel("% vs weekly average"); style(ax, "Weekly cycle: Thursday peak, Sunday trough")
    fig.tight_layout(); fig.savefig(FIG / "day_of_week.png"); plt.close(fig)
    print(f"\nFigures written to {FIG}")


if __name__ == "__main__":
    main()
