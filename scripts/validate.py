"""Time-based validation of all candidate models; writes artifacts/validation_results.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.data import TARGET, Cleaner, daily_feature_medians, flag_label_outliers, load_csv  # noqa: E402
from freight_rate.evaluation import metrics, time_splits  # noqa: E402
from freight_rate.features import build_features  # noqa: E402
from freight_rate.models import LinearModel, RatePipeline  # noqa: E402


def clean_label_mask(train: pd.DataFrame, daily: pd.DataFrame) -> pd.Series:
    """Which rows have plausible labels (used only to *report* metrics on clean rows)."""
    cleaned = Cleaner().fit(train, daily).transform(train)
    X = build_features(cleaned)
    y = np.log(cleaned[TARGET].to_numpy())
    resid = y - LinearModel(robust=True).fit(X, y).predict(X)
    return ~flag_label_outliers(cleaned, resid)


def main() -> None:
    train = load_csv("train_test.csv")
    validation = load_csv("validation.csv")
    daily = daily_feature_medians(train, validation)
    is_clean = clean_label_mask(train, daily)
    print(f"label outliers in train_test.csv: {(~is_clean).sum()} of {len(train)}")

    rows = []
    configs = [
        ("naive: median rate-per-mile by equipment", None),
        ("linear (ridge)", dict(model_name="linear")),
        ("lightgbm", dict(model_name="lightgbm")),
        ("lightgbm, outliers kept", dict(model_name="lightgbm", drop_outliers=False)),
        ("hybrid, residual GBM also sees market+calendar", dict(model_name="hybrid_gbm_all")),
        ("hybrid (final): linear + lane/load GBM residual", dict(model_name="hybrid")),
    ]
    for fold, tr_idx, te_idx in time_splits(train):
        tr, te = train.loc[tr_idx], train.loc[te_idx]
        for label, cfg in configs:
            if cfg is None:
                rpm = (tr[TARGET] / tr["distance"]).groupby(tr["equipment"]).median()
                pred = te["equipment"].map(rpm).to_numpy() * te["distance"].to_numpy()
            else:
                pred = RatePipeline(**cfg).fit(tr, daily).predict(te)
            for subset, mask in (("clean labels", is_clean.loc[te_idx].to_numpy()), ("all labels", np.ones(len(te), bool))):
                rows.append({"fold": fold, "model": label, "subset": subset, "n": int(mask.sum()),
                             **metrics(te[TARGET].to_numpy()[mask], pred[mask])})
            print(fold, "|", label, "| clean MAPE %.2f%%" % rows[-2]["MAPE_%"])

    # Contrast: a random 5-fold split (ignores time, so it is optimistic for this task).
    kf = KFold(5, shuffle=True, random_state=0)
    preds = np.zeros(len(train))
    for tr_idx, te_idx in kf.split(train):
        preds[te_idx] = RatePipeline(model_name="hybrid").fit(train.iloc[tr_idx], daily).predict(train.iloc[te_idx])
    mask = is_clean.to_numpy()
    rows.append({"fold": "random 5-fold (for contrast only)", "model": "hybrid (final): linear + lane/load GBM residual",
                 "subset": "clean labels", "n": int(mask.sum()), **metrics(train[TARGET].to_numpy()[mask], preds[mask])})

    # Unseen-city check: 8 validation cities never appear in train_test.csv. Mimic that in
    # fold B by removing 8 random cities from training and scoring test loads that touch them.
    rng = np.random.default_rng(0)
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    held = set(rng.choice(cities, 8, replace=False))
    _, tr_idx, te_idx = list(time_splits(train))[1]
    tr, te = train.loc[tr_idx], train.loc[te_idx]
    touches = lambda f: f["pickup"].isin(held) | f["delivery"].isin(held)  # noqa: E731
    pred = RatePipeline(model_name="hybrid").fit(tr[~touches(tr)], daily).predict(te[touches(te)])
    mask = is_clean.loc[te[touches(te)].index].to_numpy()
    rows.append({"fold": "B, 8 cities removed from training (unseen-city check)",
                 "model": "hybrid (final): linear + lane/load GBM residual", "subset": "clean labels",
                 "n": int(mask.sum()), **metrics(te[touches(te)][TARGET].to_numpy()[mask], pred[mask])})

    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / "validation_results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
