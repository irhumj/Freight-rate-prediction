"""Log-linear freight rate model.

log(rate) = f(distance, equipment) + g(weight) + day-of-week
            + origin-city effect + destination-city effect

Fitted with ridge regression. Cities that were never seen in training get
their effect from the 3 nearest known cities (inverse-distance weighted on
coordinates), so the model degrades gracefully on new cities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import SplineTransformer

from .data import EQUIPMENT, TARGET


def _onehot(values: pd.Series, categories: list[str]) -> sparse.csr_matrix:
    index = {c: i for i, c in enumerate(categories)}
    v = np.asarray(values, dtype=object)
    rows = [i for i, x in enumerate(v) if x in index]
    cols = [index[x] for x in v if x in index]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(v), len(categories)))


class LogLinearRateModel:
    def __init__(self, alpha: float = 0.1, knn_unseen: bool = True, n_neighbors: int = 3):
        self.alpha = alpha
        self.knn_unseen = knn_unseen
        self.n_neighbors = n_neighbors

    # ----- design matrix -------------------------------------------------
    def _dense_block(self, d: pd.DataFrame) -> np.ndarray:
        log_dist = np.log(d[["distance"]].to_numpy())
        weight = d[["weight"]].to_numpy() / 1e4
        eq = np.asarray(d["equipment"], dtype=object)
        E = np.stack([eq == e for e in EQUIPMENT[1:]], axis=1).astype(float)
        dow = np.stack([d["dow"].to_numpy() == k for k in range(1, 7)], axis=1).astype(float)
        return np.hstack([
            self.dist_spline_.transform(log_dist),  # non-linear taper of $/mile with distance
            self.weight_spline_.transform(weight),
            E,                                      # equipment premium
            E * log_dist,                           # premium can vary with distance
            dow,
        ])

    # ----- fit / predict -------------------------------------------------
    def fit(self, d: pd.DataFrame) -> "LogLinearRateModel":
        self.dist_spline_ = SplineTransformer(n_knots=8, degree=3).fit(np.log(d[["distance"]].to_numpy()))
        self.weight_spline_ = SplineTransformer(n_knots=5, degree=3).fit(d[["weight"]].to_numpy() / 1e4)
        self.pickups_ = sorted(d["pickup"].unique())
        self.deliveries_ = sorted(d["delivery"].unique())
        dense = self._dense_block(d)
        X = sparse.hstack([sparse.csr_matrix(dense), _onehot(d["pickup"], self.pickups_),
                           _onehot(d["delivery"], self.deliveries_)]).tocsr()
        self.ridge_ = Ridge(alpha=self.alpha).fit(X, np.log(d[TARGET].to_numpy()))
        nd = dense.shape[1]
        coef = self.ridge_.coef_
        self.n_dense_ = nd
        self.pickup_effect_ = pd.Series(coef[nd:nd + len(self.pickups_)], index=self.pickups_)
        self.delivery_effect_ = pd.Series(coef[nd + len(self.pickups_):], index=self.deliveries_)

        pc = d.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().loc[self.pickups_]
        dc = d.groupby("delivery")[["delivery_lat", "delivery_lon"]].first().loc[self.deliveries_]
        self.knn_pickup_ = KNeighborsRegressor(self.n_neighbors, weights="distance").fit(pc.to_numpy(), self.pickup_effect_.to_numpy())
        self.knn_delivery_ = KNeighborsRegressor(self.n_neighbors, weights="distance").fit(dc.to_numpy(), self.delivery_effect_.to_numpy())
        return self

    def _city_effect(self, d: pd.DataFrame, side: str) -> np.ndarray:
        effects = self.pickup_effect_ if side == "pickup" else self.delivery_effect_
        knn = self.knn_pickup_ if side == "pickup" else self.knn_delivery_
        e = d[side].map(effects).to_numpy(dtype=float, copy=True)
        unseen = np.isnan(e)
        if unseen.any():
            if self.knn_unseen:
                e[unseen] = knn.predict(d.loc[unseen, [f"{side}_lat", f"{side}_lon"]].to_numpy())
            else:
                e[unseen] = 0.0  # average city
        return e

    def predict_log(self, d: pd.DataFrame) -> np.ndarray:
        base = self._dense_block(d) @ self.ridge_.coef_[: self.n_dense_] + self.ridge_.intercept_
        return base + self._city_effect(d, "pickup") + self._city_effect(d, "delivery")

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(d))


def flag_label_outliers(d: pd.DataFrame, threshold: float = 0.4) -> pd.Series:
    """Flag corrupted posted_rate values.

    Fit the model on everything, then flag rows whose log-residual exceeds
    +/-0.4 (rate off by more than ~1.5x from what the lane/equipment/weight
    implies). The corrupted rows in this data sit at ~0.28x and ~3.6x the
    expected rate, so they separate cleanly from normal noise (sd ~0.03).
    """
    m = LogLinearRateModel().fit(d)
    resid = np.log(d[TARGET].to_numpy()) - m.predict_log(d)
    return pd.Series(np.abs(resid) > threshold, index=d.index)
