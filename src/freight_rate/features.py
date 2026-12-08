"""Feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    period = dates.dt.to_period("Q")
    quarter_end = period.dt.end_time.dt.normalize()
    quarter_start = period.dt.start_time.dt.normalize()
    out = pd.DataFrame(index=dates.index)
    out["days_to_quarter_end"] = (quarter_end - dates).dt.days
    out["day_of_quarter"] = (dates - quarter_start).dt.days
    # piecewise-linear quarter-end ramp: prices climb over the last ~3 weeks of a quarter
    out["qend_ramp"] = np.clip(21 - out["days_to_quarter_end"], 0, None) / 21.0
    out["dow"] = dates.dt.dayofweek
    out["t_days"] = (dates - ORIGIN).dt.days
    return out


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Model inputs. City names are deliberately not used (8 validation cities are unseen);
    location enters through coordinates instead."""
    out = pd.DataFrame(index=frame.index)
    out["distance"] = frame["distance"]
    out["log_distance"] = np.log(frame["distance"])
    hav = haversine_miles(frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"])
    out["haversine"] = hav
    out["circuity"] = frame["distance"] / np.maximum(hav, 1.0)
    out["distance_at_floor"] = (frame["distance"] <= 70).astype(int)
    out["weight"] = frame["weight"]
    for col in ("weight_missing", "weight_at_cap", "weight_at_floor", "market_index_missing"):
        out[col] = frame[col] if col in frame else 0
    for eq in EQUIPMENT[1:]:
        out[f"eq_{eq.lower().replace(' ', '_')}"] = (frame["equipment"] == eq).astype(int)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        out[col] = frame[col]
    out["d_lat"] = frame["delivery_lat"] - frame["pickup_lat"]
    out["d_lon"] = frame["delivery_lon"] - frame["pickup_lon"]
    out["market_index"] = frame["market_index"]
    out["quote_signal"] = frame["quote_signal"]
    out = out.join(calendar_features(frame["date"]))
    return out


# Linear model: smooth, extrapolates the time trend. GBM: everything except the trend.
LINEAR_COLUMNS = [
    "log_distance", "weight", "weight_missing", "weight_at_cap", "eq_reefer", "eq_flatbed",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "market_index", "quote_signal", "qend_ramp", "t_days", "distance_at_floor",
]
# GBM inputs (standalone model): all non-trend features.
GBM_COLUMNS = [
    "distance", "log_distance", "haversine", "circuity", "distance_at_floor", "weight",
    "weight_missing", "weight_at_cap", "weight_at_floor", "eq_reefer", "eq_flatbed",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon",
    "market_index", "quote_signal", "days_to_quarter_end", "day_of_quarter", "dow",
]
# Residual GBM in the hybrid: load/lane attributes only. Time, calendar and market effects
# are left entirely to the linear backbone, which extrapolates them smoothly; when the
# residual GBM also saw calendar/market columns it was less stable across folds and
# partly cancelled the quarter-end effect on December dates (outside its training range).
RESIDUAL_GBM_COLUMNS = [c for c in GBM_COLUMNS if c not in (
    "market_index", "quote_signal", "days_to_quarter_end", "day_of_quarter", "dow")]
