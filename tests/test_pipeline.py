from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freight_rate.data import Cleaner, city_coordinates, daily_feature_medians, load_csv
from freight_rate.evaluation import metrics, time_splits
from freight_rate.features import build_features, calendar_features, haversine_miles
from freight_rate.models import RatePipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    train = load_csv("train_test.csv")
    validation = load_csv("validation.csv")
    return train, validation, daily_feature_medians(train, validation)


def test_cleaner_fixes_weight_and_market_index(data):
    train, _, daily = data
    cleaner = Cleaner().fit(train, daily)
    out = cleaner.transform(train)
    assert (out["weight"] > 0).all()
    assert out["weight"].notna().all() and out["market_index"].notna().all()
    neg = train["weight"] < 0
    assert np.allclose(out.loc[neg, "weight"], -train.loc[neg, "weight"])
    # imputed market_index equals that day's median
    miss = train["market_index"].isna()
    row = train[miss].iloc[0]
    assert out.loc[row.name, "market_index"] == pytest.approx(daily.loc[row["date"], "market_index"])


def test_calendar_features_quarter_end():
    cal = calendar_features(pd.Series(pd.to_datetime(["2025-12-31", "2025-12-10", "2025-10-01", "2025-09-30"])))
    assert cal["days_to_quarter_end"].tolist() == [0, 21, 91, 0]
    assert cal["qend_ramp"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert cal["day_of_quarter"].tolist()[2] == 0


def test_haversine_known_distance():
    # New York -> Los Angeles is ~2,445 miles great-circle
    assert haversine_miles(40.7128, -74.0060, 34.0522, -118.2437) == pytest.approx(2445, rel=0.01)


def test_city_coordinates_unique(data):
    train, validation, _ = data
    coords = city_coordinates(train, validation)
    assert {"Lexington", "Fort Wayne"}.issubset(coords.index)
    assert coords.index.is_unique


def test_time_splits_never_train_on_future(data):
    train = data[0]
    for _, tr, te in time_splits(train):
        assert train.loc[tr, "date"].max() < train.loc[te, "date"].min()


def test_features_have_no_missing_values(data):
    train, validation, daily = data
    cleaner = Cleaner().fit(train, daily)
    for frame in (train, validation):
        X = build_features(cleaner.transform(frame))
        assert not X.isna().any().any()


def test_pipeline_beats_naive_on_small_time_split(data):
    train, _, daily = data
    tr = train[train["date"] < "2025-06-01"]
    te = train[(train["date"] >= "2025-06-01") & (train["date"] < "2025-07-01")]
    pred = RatePipeline("hybrid").fit(tr, daily).predict(te)
    assert (pred > 0).all()
    rpm = (tr["posted_rate"] / tr["distance"]).median()
    naive = metrics(te["posted_rate"], te["distance"] * rpm)["MedAPE_%"]
    assert metrics(te["posted_rate"], pred)["MedAPE_%"] < naive / 2


def test_submission_files_pass_official_scorer():
    """Requires `python scripts/train_predict.py` to have been run."""
    preds_path = ROOT / "validation_predictions.csv"
    if not preds_path.exists():
        pytest.skip("run scripts/train_predict.py first")
    import score

    preds = pd.read_csv(preds_path)
    score.validate_predictions(preds)
    score.validate_december(pd.read_csv(ROOT / "data" / "december_chart_inputs.csv"))
    template = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
    assert preds["load_id"].tolist() == template["load_id"].tolist()
