# Freight Rate Prediction

Predicts `posted_rate` for 12,000 truckload shipments (Nov–Dec 2025) from labelled loads (Jan–Oct 2025).

**Final model:** log-linear ridge regression
`log(rate) = spline(log distance) × equipment + spline(weight) + day-of-week + origin-city effect + destination-city effect`,
with unseen cities given the effect of their 3 nearest known cities (by coordinates).

**Time-based validation (3 rolling folds, 1–2 months ahead):** 1.88% MAPE / $44.5 MAE,
vs 2.01% for LightGBM and 3.98% for a lane-median baseline. Full table: `reports/validation_summary.csv`.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

All commands are run from the repository root.

```bash
python -m src.eda        # data-quality findings + figures in reports/figures/
python -m src.validate   # rolling-origin CV of all candidate models (~30 s)
python -m src.predict    # trains final model, writes validation_predictions.csv
                         # and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`score.py` validates both files and writes `scorer_results/candidate_december.png`.

## Layout

```
data/                 provided inputs (december_chart_inputs.csv is filled by src.predict)
src/data.py           loading, input cleaning (weights, coordinates, day of week)
src/model.py          LogLinearRateModel + corrupted-label detection
src/eda.py            exploratory analysis and figures
src/validate.py       time-based CV, model comparison, unseen-city stress test
src/predict.py        final training and output files
reports/              validation results and figures
score.py              provided scorer (unchanged)
```

## Key decisions

| Issue | Finding | Handling |
|---|---|---|
| Split | Scoring set is Nov–Dec; labels end Oct 31 | Rolling-origin time folds, never random |
| Corrupted labels | 677 rows (1.4%) at ~0.3× or ~3.4× the expected rate | Flagged by model residual \|log\| > 0.4, removed from training (inside each CV fold, using training rows only) |
| Negative weights | 292 train / 145 validation, same magnitude distribution as normal weights | Sign error → absolute value |
| Missing weight | 300 train / 165 validation | Training median |
| Unseen cities | 8 validation cities (Chicago, Charlotte, …) touching 1,447 loads | City effect from 3 nearest known cities; CV stress test 2.37% → 1.82% MAPE |
| `market_index`, `quote_signal`, month | Relationship to rate level is not stable over time; all made CV worse; absent from December inputs | Not used |
| December seasonality | No December in training; no holiday effect detectable in 2025 data | Model predicts recent level + weekly cycle only |
