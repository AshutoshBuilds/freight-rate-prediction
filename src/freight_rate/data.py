"""Loading and cleaning of the freight load data.

All cleaning rules here are derived from exploration of ``train_test.csv``
(see the README / report for the evidence behind each rule).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TARGET = "posted_rate"
WEIGHT_FLOOR = 5_000.0   # values are clipped to [5,000, 47,500] in the raw data
WEIGHT_CAP = 47_500.0


def load_csv(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    frame = pd.read_csv(data_dir / name)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) lookup. Each city has exactly one coordinate pair in the data."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            cols = [side, f"{side}_lat", f"{side}_lon"]
            if set(cols).issubset(frame.columns):
                part = frame[cols].copy()
                part.columns = ["city", "lat", "lon"]
                parts.append(part)
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        raise ValueError("a city appears with more than one coordinate pair")
    return coords.set_index("city")


def daily_feature_medians(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date median of the market-level inputs (features only, never the label).

    ``market_index`` is a market-wide daily level (within-day std ~0.025 against a
    0.68-1.47 range), so the daily median is a good imputation for missing values and
    the natural input for dates where only the date is known (the December chart).
    """
    cols = ["date", "market_index", "quote_signal"]
    stacked = pd.concat([f[cols] for f in frames if set(cols).issubset(f.columns)])
    daily = stacked.groupby("date")[["market_index", "quote_signal"]].median().sort_index()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full).interpolate(limit_direction="both")


@dataclass
class Cleaner:
    """Fit on training rows only; apply identically to train, validation and chart rows."""

    weight_median_by_equipment: dict = field(default_factory=dict)
    daily: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame, daily: pd.DataFrame) -> "Cleaner":
        weight = train["weight"].abs()
        self.weight_median_by_equipment = weight.groupby(train["equipment"]).median().to_dict()
        self.daily = daily
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        # 1) weight: negative values are sign errors (|w| has the same distribution and
        #    the same 5,000/47,500 clip points); missing values get the equipment median.
        out["weight_was_negative"] = (out["weight"] < 0).astype(int)
        out["weight_missing"] = out["weight"].isna().astype(int)
        out["weight"] = out["weight"].abs()
        fill = out["equipment"].map(self.weight_median_by_equipment)
        out["weight"] = out["weight"].fillna(fill)
        out["weight_at_cap"] = (out["weight"] >= WEIGHT_CAP).astype(int)
        out["weight_at_floor"] = (out["weight"] <= WEIGHT_FLOOR).astype(int)
        # 2) market_index: impute from the same day's median; quote_signal likewise if absent.
        out["market_index_missing"] = (
            out["market_index"].isna().astype(int) if "market_index" in out else 1
        )
        daily = self.daily.reindex(out["date"]).reset_index(drop=True)
        daily.index = out.index
        for col in ("market_index", "quote_signal"):
            if col not in out:
                out[col] = np.nan
            out[col] = out[col].fillna(daily[col])
        return out


def flag_label_outliers(train: pd.DataFrame, log_residual: np.ndarray, threshold: float = 0.35) -> pd.Series:
    """Rows whose log price residual vs a robust baseline exceeds ``threshold``.

    Clean rows have a residual std of ~0.034, while ~1.4% of rows sit at roughly
    0.15-0.5x or 2.3-12x the expected price (bimodal, far from the bulk). Those look like
    entry errors (dropped / extra digits, wrong unit) rather than market behaviour.
    """
    return pd.Series(np.abs(log_residual) > threshold, index=train.index)
