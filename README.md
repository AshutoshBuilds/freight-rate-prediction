# Freight Rate Prediction: Spotter ML Engineer Assessment

This repo predicts `posted_rate` for 12,000 validation loads (Nov–Dec 2025), using labelled loads from Jan–Oct 2025. It also produces the fixed-input December chart with the provided `score.py`.

**Result (out-of-time validation, clean labels):** 1.54% MAPE (Fold A, test Jul–Aug) and 1.55% MAPE (Fold B, test Sep–Oct). A rate-per-mile-by-equipment baseline gets about 8%. See `reports/report.pdf`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10+
python -m pip install -r requirements.txt

# put the provided CSVs in data/ (train_test.csv, validation.csv,
# validation_predictions_template.csv, december_chart_inputs.csv)

python scripts/validate.py        # time-based validation of all candidate models -> artifacts/validation_results.csv (~1.5 min)
python scripts/train_predict.py   # fit on all data -> validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python scripts/make_report.py     # reports/report.docx (+ report.pdf if LibreOffice is installed)
python -m pytest -q               # unit + integration tests
```

## Layout

```
src/freight_rate/
  data.py        loading, cleaning (weights, market_index imputation), label-outlier flag
  features.py    feature engineering (log distance, coordinates, quarter-end ramp, trend, ...)
  models.py      linear backbone, LightGBM, hybrid model, end-to-end RatePipeline
  evaluation.py  metrics and rolling-origin time splits
scripts/         validate.py, train_predict.py, make_report.py
tests/           pytest suite (includes a check against the official scorer's validators)
score.py         provided scorer (unchanged)
validation_predictions.csv     final submission file (load_id,predicted_rate)
scorer_results/candidate_december.png
reports/report.pdf / report.docx
```

## What I found in the data

- **This is a forecasting problem.** Training data runs from 1 Jan to 31 Oct 2025, and validation from 1 Nov to 31 Dec 2025. So all validation is time-based.
- **Label outliers (~1.4%, 677 rows).** Some prices are about 0.15–0.5× or 2.3–12× what the other features imply, while clean rows have a residual std of about 3.4%. The gap is bimodal, which points to entry errors. A robust Huber baseline flags them inside each training fold, and they are dropped from training.
- **weight.** 300 values are missing and 292 are negative. The negative values mirror the positive distribution, including the 5,000 and 47,500 clip points, so I take the absolute value. Missing values get the equipment median. Missing and at-cap flags are kept as features.
- **market_index.** 374 training values and 249 validation values are missing. It's a market-wide daily level with a strong weekly cycle, so missing values are filled with that day's median. This uses features only, never the label.
- **Unseen cities.** 8 validation cities (1,447 loads) never appear in training. The model uses coordinates instead of city names.
- **Time structure.** Once distance, equipment, weight and market are accounted for, prices still show a steady upward trend (~0.02%/day). They also ramp up about +4% over the last ~3 weeks of each quarter, then reset.

## Model

The model predicts `log(posted_rate)`, because pricing is close to multiplicative. It has two parts:

1. **Linear backbone** (ridge regression). Inputs: splines on log-distance, weight and quote_signal; equipment; coordinates; market_index; a quarter-end ramp; day of week; and a linear time index. This part carries every time-varying effect and extrapolates it into Nov–Dec.
2. **LightGBM on the backbone's residuals.** It uses lane and load attributes only (distance, circuity, weight, equipment, coordinates), so it can't memorise calendar dates.

Why a hybrid: trees can't extrapolate a trend, and a standalone LightGBM got 2.9–3.2% MAPE out of time. When the residual GBM also saw the calendar and market columns, results were less stable across folds, and it partly cancelled the quarter-end effect on December dates.

## Validation

| Fold (rolling origin) | Model | MAPE (clean) | MAE $ (clean) |
|---|---|---|---|
| A: train Jan–Jun → test Jul–Aug | rate-per-mile baseline | 7.96% | 172.3 |
| A | standalone LightGBM | 3.18% | 68.4 |
| A | **final hybrid** | **1.54%** | **36.8** |
| B: train Jan–Aug → test Sep–Oct | rate-per-mile baseline | 8.09% | 175.1 |
| B | standalone LightGBM | 2.89% | 67.6 |
| B | **final hybrid** | **1.55%** | **36.5** |
| B, 8 cities removed from training (unseen-city check) | final hybrid | 1.75% | 42.7 |
| random 5-fold (contrast only; leaks future) | final hybrid | 1.35% | 32.5 |

`artifacts/validation_results.csv` has the full table, including metrics on all labels. With the label outliers included, MAPE for the final hybrid is 3.83% / 4.07%, and those rows dominate RMSE.

## December chart

The chart inputs are fixed: Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb. The chart file has no `market_index` or `quote_signal`, so each date uses that day's median from `validation.csv`. The values used are saved to `artifacts/december_chart_model_inputs.csv`. Predictions run from about $827 to $884. The weekly wave follows the market-index cycle, and the climb into late December is the learned quarter-end ramp plus the trend.

## Limitations

- The trend and quarter-end effects are extrapolated from 10 months and 3 quarter ends. With only 3 months of history they aren't identifiable (train Jan–Mar, test April gives about 12.8% median APE).
- No year-end holiday effect can be learned from Jan–Oct data.
- Both folds show a small level bias (+0.5% / −0.9%), mostly from estimating the trend slope.
