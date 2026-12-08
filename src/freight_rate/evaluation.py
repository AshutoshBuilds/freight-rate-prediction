"""Metrics and time-based validation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "MedAPE_%": float(np.median(np.abs(err) / y_true) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


# Rolling-origin folds that mimic the real task: train on the past, predict the next
# two months. Fold B (Sep-Oct) contains a quarter end, like the Nov-Dec validation set.
TIME_FOLDS = [
    ("A: train Jan-Jun -> test Jul-Aug", "2025-07-01", "2025-08-31"),
    ("B: train Jan-Aug -> test Sep-Oct", "2025-09-01", "2025-10-31"),
]


def time_splits(frame: pd.DataFrame):
    for name, start, end in TIME_FOLDS:
        train_mask = frame["date"] < pd.Timestamp(start)
        test_mask = (frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))
        yield name, frame.index[train_mask], frame.index[test_mask]
