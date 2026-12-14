"""Refit Josue's saved 500-tree forests as a separate follow-up.

Each feature set has its own settings from the original search. This module
neither repeats that search nor replaces the forest in the main comparison.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .forecast import FEATURES, PREGAME, TARGET, _column, _records

SETTINGS = {
    "X3": {
        "max_depth": 5,
        "min_samples_leaf": 10,
        "max_features": 0.9027450354774449,
        "max_samples": 0.8301227310172377,
    },
    "X4": {
        "max_depth": 6,
        "min_samples_leaf": 60,
        "max_features": 0.762631144454089,
        "max_samples": 0.824611310482645,
    },
    "X7": {
        "max_depth": 11,
        "min_samples_leaf": 50,
        "max_features": 0.6811239176975052,
        "max_samples": 0.7108192358726906,
    },
}


def _predict(training, target):
    predictions = {}
    y = _column(training, TARGET)
    for width, fields in FEATURES.items():
        x = np.column_stack([_column(training, f) for f in fields])
        new_x = np.column_stack([_column(target, f) for f in fields])
        forest = RandomForestRegressor(
            n_estimators=500, random_state=42, n_jobs=1, **SETTINGS[width]
        )
        predictions["tuned", width] = forest.fit(x, y).predict(new_x)
    return predictions


def fit_tuned(history, future):
    """Return validation, later and selection records in the format of forecast.fit."""
    train = [r for r in history if 2013 <= int(r["season"]) <= 2020]
    valid = [r for r in history if r["season"] in ("2021", "2022")]
    if not train or not valid or not future or history != train + valid:
        raise ValueError("Expected training rows followed by validation rows and a future sample")
    if any(r.keys() != set(PREGAME) or not 2023 <= int(r["season"]) <= 2025 for r in future):
        raise ValueError("Expected only pregame fields for 2023–25")

    predictions = _predict(train, valid)
    truth = _column(valid, TARGET)
    errors = {w: float(np.mean(np.abs(truth - predictions["tuned", w]))) for w in FEATURES}
    best = min(FEATURES, key=lambda w: (errors[w], len(FEATURES[w])))
    selection = [
        {"model": "tuned", "configuration": w, "mae": errors[w], "selected": int(w == best)}
        for w in FEATURES
    ]
    order = list(predictions)
    winners = {"tuned": best}
    validation = _records(valid, predictions, order, winners, include_actual=True)
    later = _records(future, _predict(history, future), order, winners, include_actual=False)
    return validation, later, selection
