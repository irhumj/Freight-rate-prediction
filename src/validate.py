"""Time-based validation of candidate models.

Split design
------------
The scoring set (validation.csv) covers Nov-Dec 2025; the labelled data
covers Jan-Oct 2025. So the task is forecasting 1-2 months past the last
label. A random split would leak future market conditions into training and
overstate accuracy, so we use rolling-origin (expanding window) folds that
each mimic that horizon:

    fold 1: train Jan-Jun  -> test Jul-Aug
    fold 2: train Jan-Jul  -> test Aug-Sep
    fold 3: train Jan-Aug  -> test Sep-Oct

Label outliers are detected using training rows only inside each fold.
Test metrics are reported on clean test rows (corrupted labels are not
predictable by any model) and, for transparency, on all test rows.

Run:  python -m src.validate
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import TARGET, city_coordinates, load_raw, prepare_features
from .model import LogLinearRateModel, flag_label_outliers

REPORTS = Path(__file__).resolve().parents[1] / "reports"
FOLDS = [("2025-07-01", "2025-09-01"), ("2025-08-01", "2025-10-01"), ("2025-09-01", "2025-11-01")]
SEED = 42


# ---------------- candidate models (fit on train df, predict on test df) --------------
def equipment_median(a, b):
    rpm = (a[TARGET] / a.distance).groupby(a.equipment).median()
    return b.equipment.map(rpm).to_numpy() * b.distance.to_numpy()


def lane_median(a, b):
    rpm = a[TARGET] / a.distance
    lane = rpm.groupby([a.lane, a.equipment]).median()
    eq = rpm.groupby(a.equipment).median()
    key = pd.MultiIndex.from_frame(b[["lane", "equipment"]])
    v = lane.reindex(key).to_numpy()
    v = np.where(np.isnan(v), b.equipment.map(eq).to_numpy(), v)
    return v * b.distance.to_numpy()


def _lgbm(features):
    def fit_predict(a, b):
        cols = features + ["eq"]
        A, B = a.assign(eq=a.equipment.astype("category")), b.assign(eq=pd.Categorical(b.equipment, categories=a.equipment.astype("category").cat.categories))
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1)
        m.fit(A[cols], np.log(A[TARGET]))
        return np.exp(m.predict(B[cols]))
    return fit_predict


GEO = ["distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dow"]
CANDIDATES = {
    "Baseline: equipment median $/mile x distance": equipment_median,
    "Baseline: lane x equipment median $/mile x distance": lane_median,
    "LightGBM + market_index + quote_signal + month": _lgbm(GEO + ["market_index", "quote_signal", "month"]),
    "LightGBM (geo, distance, weight, equipment, dow)": _lgbm(GEO),
    "Log-linear ridge, no unseen-city fallback": lambda a, b: LogLinearRateModel(knn_unseen=False).fit(a).predict(b),
    "Log-linear ridge + KNN city fallback (FINAL)": lambda a, b: LogLinearRateModel().fit(a).predict(b),
}


def metrics(y, p):
    ape = np.abs(y - p) / y
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE_%": 100 * ape.mean(), "bias_%": 100 * np.mean(np.log(y / p))}


def main() -> None:
    raw = load_raw("train_test.csv")
    coords = city_coordinates(raw, load_raw("validation.csv"))
    df = prepare_features(raw, coords, weight_fill=raw.weight.abs().median())
    df["month"] = df.date.dt.month
    df["market_index"] = df.market_index.fillna(df.groupby("date").market_index.transform("mean"))

    rows = []
    for k, (cut, end) in enumerate(FOLDS, 1):
        train = df[df.date < cut]
        train = train[~flag_label_outliers(train)]            # cleaning uses training rows only
        test = df[(df.date >= cut) & (df.date < end)]
        test_bad = flag_label_outliers(df[df.date < end]).loc[test.index]  # for reporting only
        print(f"fold {k}: train {train.date.min():%b}-{train.date.max():%b} ({len(train):,}) "
              f"-> test {test.date.min():%b}-{test.date.max():%b} ({len(test):,}, {test_bad.sum()} corrupt labels)")
        for name, fp in CANDIDATES.items():
            p = fp(train, test)
            y = test[TARGET].to_numpy()
            clean = ~test_bad.to_numpy()
            rows.append({"fold": k, "model": name, **metrics(y[clean], p[clean]),
                         "MAE_all_rows": np.mean(np.abs(y - p))})

    res = pd.DataFrame(rows)
    summary = res.groupby("model", sort=False)[["MAE", "RMSE", "MAPE_%", "bias_%", "MAE_all_rows"]].mean().round(2)
    per_fold = res.pivot(index="model", columns="fold", values="MAPE_%").reindex(summary.index).round(2)
    per_fold.columns = [f"MAPE_fold{c}" for c in per_fold.columns]
    summary = summary.join(per_fold)

    # unseen-city stress test: hide 8 cities (as in the real Nov-Dec data) from training
    rng = np.random.default_rng(SEED)
    cities = np.array(sorted(df.pickup.unique()))
    unseen = []
    clean_df = df[~flag_label_outliers(df)]
    for s in range(5):
        hold = set(rng.choice(cities, 8, replace=False))
        touch = clean_df.pickup.isin(hold) | clean_df.delivery.isin(hold)
        a = clean_df[(clean_df.date < "2025-09-01") & ~touch]
        b = clean_df[(clean_df.date >= "2025-09-01") & touch]
        y = b[TARGET].to_numpy()
        for knn in (False, True):
            p = LogLinearRateModel(knn_unseen=knn).fit(a).predict(b)
            unseen.append({"trial": s, "knn_fallback": knn, "MAPE_%": 100 * np.mean(np.abs(y - p) / y)})
    unseen = pd.DataFrame(unseen).groupby("knn_fallback")["MAPE_%"].agg(["mean", "min", "max"]).round(2)

    REPORTS.mkdir(exist_ok=True)
    summary.to_csv(REPORTS / "validation_summary.csv")
    unseen.to_csv(REPORTS / "unseen_city_test.csv")
    pd.set_option("display.width", 200)
    print("\nRolling-origin CV (mean over 3 folds, clean test labels):\n", summary.to_string())
    print("\nUnseen-city stress test (8 cities hidden, Sep-Oct test rows touching them):\n", unseen.to_string())


if __name__ == "__main__":
    main()
