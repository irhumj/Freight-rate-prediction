"""Train the final model on all labelled data and write both output files.

Run:  python -m src.predict
Writes:
  validation_predictions.csv          (load_id,predicted_rate for all 12,000 loads)
  data/december_chart_inputs.csv      (predicted_rate column filled, other columns untouched)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, city_coordinates, load_raw, prepare_features
from .model import LogLinearRateModel, flag_label_outliers

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    raw_train = load_raw("train_test.csv")
    raw_val = load_raw("validation.csv")
    coords = city_coordinates(raw_train, raw_val)
    weight_fill = raw_train.weight.abs().median()

    train = prepare_features(raw_train, coords, weight_fill)
    bad = flag_label_outliers(train)
    train = train[~bad]
    print(f"Training on {len(train):,} rows ({bad.sum()} corrupted labels removed)")
    model = LogLinearRateModel().fit(train)

    # ---- 12,000 validation loads -> template ----
    val = prepare_features(raw_val, coords, weight_fill)
    pred = pd.Series(model.predict(val), index=val.load_id)
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    template["predicted_rate"] = template.load_id.map(pred).round(2)
    assert len(template) == 12_000 and template.predicted_rate.notna().all() and (template.predicted_rate > 0).all()
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)
    unseen = ~(val.pickup.isin(train.pickup) & val.delivery.isin(train.delivery))
    print(f"Wrote validation_predictions.csv ({len(template):,} rows; {unseen.sum()} use the unseen-city fallback)")

    # ---- fixed December chart inputs ----
    dec_path = DATA_DIR / "december_chart_inputs.csv"
    dec_raw = pd.read_csv(dec_path)
    dec = prepare_features(dec_raw.drop(columns="predicted_rate"), coords, weight_fill)
    dec_raw["predicted_rate"] = np.round(model.predict(dec), 2)
    dec_raw.to_csv(dec_path, index=False)
    print(f"Filled {dec_path.relative_to(ROOT)}: "
          f"${dec_raw.predicted_rate.min():.2f}-${dec_raw.predicted_rate.max():.2f}")


if __name__ == "__main__":
    main()
