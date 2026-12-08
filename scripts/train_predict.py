"""Fit the final model on all of train_test.csv and write both prediction files.

Outputs:
  validation_predictions.csv              load_id,predicted_rate for the 12,000 validation loads
  data/december_chart_inputs.csv          predicted_rate column filled in place (as the README asks)
  artifacts/december_chart_model_inputs.csv  the market inputs used for each December day
  artifacts/model.pkl                     fitted pipeline
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.data import city_coordinates, daily_feature_medians, load_csv  # noqa: E402
from freight_rate.models import RatePipeline  # noqa: E402


def prepare_chart_rows(chart: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """The chart file only has lane, distance, equipment, weight and date. Coordinates come
    from the city lookup; market_index / quote_signal are left missing so the cleaner fills
    them with that day's median from validation.csv (the same dates, features only)."""
    rows = chart.drop(columns=["predicted_rate"]).copy()
    for side in ("pickup", "delivery"):
        rows[f"{side}_lat"] = rows[side].map(coords["lat"])
        rows[f"{side}_lon"] = rows[side].map(coords["lon"])
    if rows[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("unknown city in December chart inputs")
    rows["market_index"] = float("nan")
    rows["quote_signal"] = float("nan")
    return rows


def main() -> None:
    train = load_csv("train_test.csv")
    validation = load_csv("validation.csv")
    template = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
    chart_path = ROOT / "data" / "december_chart_inputs.csv"
    chart = pd.read_csv(chart_path)

    daily = daily_feature_medians(train, validation)
    pipe = RatePipeline(model_name="hybrid").fit(train, daily)
    print(f"trained on {len(train) - pipe.n_outliers_} rows ({pipe.n_outliers_} label outliers dropped)")

    # validation predictions, in template order
    pred = pd.Series(pipe.predict(validation), index=validation["load_id"])
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(pred).round(2)
    assert out["predicted_rate"].notna().all() and len(out) == 12_000
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    # December chart
    rows = prepare_chart_rows(chart, city_coordinates(train, validation))
    chart["predicted_rate"] = pipe.predict(rows.assign(date=pd.to_datetime(rows["date"]))).round(2)
    chart.to_csv(chart_path, index=False)

    art = ROOT / "artifacts"
    art.mkdir(exist_ok=True)
    used = daily.reindex(pd.to_datetime(chart["date"]))
    pd.DataFrame({"date": chart["date"], "market_index_used": used["market_index"].round(5).values,
                  "quote_signal_used": used["quote_signal"].round(5).values,
                  "predicted_rate": chart["predicted_rate"]}).to_csv(art / "december_chart_model_inputs.csv", index=False)
    with open(art / "model.pkl", "wb") as fh:
        pickle.dump(pipe, fh)
    print(out["predicted_rate"].describe().round(2).to_string())
    print(chart[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
