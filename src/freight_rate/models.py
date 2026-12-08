"""Models. All models predict log(posted_rate); predictions are exp()-ed back."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

from .data import TARGET, Cleaner, flag_label_outliers
from .features import GBM_COLUMNS, LINEAR_COLUMNS, RESIDUAL_GBM_COLUMNS, build_features

GBM_PARAMS = dict(
    objective="huber", alpha=0.1,  # robust to any label noise that survives the filter
    learning_rate=0.03, n_estimators=1500, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    verbose=-1, random_state=0,
)


SPLINE_COLUMNS = ["log_distance", "weight", "quote_signal"]


def _linear_pipeline(robust: bool):
    numeric = [c for c in LINEAR_COLUMNS if c not in SPLINE_COLUMNS]
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        # smooth non-linear shapes (rate taper with distance, weight, U-shape in quote_signal);
        # linear extrapolation outside the training range
        ("spl", make_pipeline(SplineTransformer(n_knots=6, degree=3, extrapolation="linear"), StandardScaler()),
         SPLINE_COLUMNS),
        ("dow", OneHotEncoder(drop="first", handle_unknown="ignore"), ["dow"]),
    ])
    reg = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500) if robust else Ridge(alpha=1.0)
    return make_pipeline(pre, reg)


class LinearModel:
    name = "linear"

    def __init__(self, robust: bool = False):
        self.pipe = _linear_pipeline(robust)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.pipe.fit(X[LINEAR_COLUMNS + ["dow"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(X[LINEAR_COLUMNS + ["dow"]])


class GBMModel:
    name = "lightgbm"

    def __init__(self, columns=None, **params):
        self.columns = list(columns or GBM_COLUMNS)
        self.model = lgb.LGBMRegressor(**{**GBM_PARAMS, **params})

    def fit(self, X, y):
        self.model.fit(X[self.columns], y)
        return self

    def predict(self, X):
        return self.model.predict(X[self.columns])


class HybridModel:
    """Linear backbone (captures the smooth effects and the time trend, and extrapolates)
    plus a LightGBM fitted on its residuals (non-linear distance/location/weight effects).
    The GBM never sees the time index, so it cannot memorise calendar dates."""

    name = "hybrid"

    def __init__(self, gbm_columns=None, **gbm_params):
        self.linear = LinearModel()
        self.gbm = GBMModel(columns=gbm_columns or RESIDUAL_GBM_COLUMNS,
                            **{"objective": "huber", "alpha": 0.05, **gbm_params})

    def fit(self, X, y):
        self.linear.fit(X, y)
        self.gbm.fit(X, y - self.linear.predict(X))
        return self

    def predict(self, X):
        return self.linear.predict(X) + self.gbm.predict(X)


MODELS = {
    "linear": LinearModel,
    "lightgbm": GBMModel,
    "hybrid": HybridModel,
    # ablation: residual GBM also sees market + calendar columns
    "hybrid_gbm_all": lambda: HybridModel(gbm_columns=GBM_COLUMNS),
}


@dataclass
class RatePipeline:
    """Cleaning -> label-outlier filtering -> features -> model, fitted on training rows only."""

    model_name: str = "hybrid"
    outlier_threshold: float = 0.35
    drop_outliers: bool = True
    cleaner: Cleaner = field(default_factory=Cleaner)
    n_outliers_: int = 0

    def fit(self, train: pd.DataFrame, daily: pd.DataFrame) -> "RatePipeline":
        self.cleaner.fit(train, daily)
        clean = self.cleaner.transform(train)
        X = build_features(clean)
        y = np.log(clean[TARGET].to_numpy())
        keep = np.ones(len(X), dtype=bool)
        if self.drop_outliers:
            robust = LinearModel(robust=True).fit(X, y)
            outliers = flag_label_outliers(clean, y - robust.predict(X), self.outlier_threshold)
            keep = ~outliers.to_numpy()
            self.n_outliers_ = int(outliers.sum())
        self.model = MODELS[self.model_name]().fit(X[keep], y[keep])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = build_features(self.cleaner.transform(frame))
        return np.exp(self.model.predict(X))
