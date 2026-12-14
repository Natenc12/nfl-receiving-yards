"""Compare yardage forecasts on the same held-out receiver appearances."""

from collections import defaultdict

import numpy as np


def _key(row):
    return row["game_id"], row["team"], row["player_id"]


def _week_draws(test):
    """Resample whole weeks within each season, sharing draws across forecasts."""
    weeks, index = np.unique(
        [(int(r["season"]), int(r["week"])) for r in test], axis=0, return_inverse=True
    )
    seasons = [np.flatnonzero(weeks[:, 0] == year) for year in np.unique(weeks[:, 0])]
    rng = np.random.Generator(np.random.PCG64(42))
    counts = np.zeros((2_000, len(weeks)), dtype=int)
    for draw in counts:
        for slots in seasons:
            n = len(slots)
            draw[slots] = np.bincount(rng.integers(n, size=n), minlength=n)
    return index.ravel(), counts


def accuracy(later, rows):
    """Score every configuration. Positive gains mean fewer yards of error.

    Only this scoring step needs the test membership and outcomes. The forecasts
    may include unscored players and arrive in a different order for each model.
    """
    test = [r for r in rows if r["split"] == "test"]
    keys = [_key(r) for r in test]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected a nonempty test set with unique receiver appearances")

    forecasts = defaultdict(dict)
    for r in later:
        group = (r["model"], r["configuration"])
        key = _key(r)
        if key in forecasts[group]:
            raise ValueError(f"Duplicate forecast for {group} and {key}")
        forecasts[group][key] = float(r["prediction"])

    baseline = ("season", "S")
    if baseline not in forecasts:
        raise ValueError("Missing season average forecasts")
    groups = [baseline] + sorted(forecasts.keys() - {baseline})
    try:
        predictions = np.array([[forecasts[g][k] for g in groups] for k in keys])
    except KeyError as exc:
        raise ValueError(f"Missing forecast for {exc.args[0]}") from exc
    actual = np.array([float(r["receiving_yards"]) for r in test])
    errors = predictions - actual[:, None]
    if not np.isfinite(errors).all():
        raise ValueError("Forecasts and outcomes must be finite")

    index, draws = _week_draws(test)
    # Bigger weeks contribute more players. Divide by the number of appearances
    # in each draw, which can differ from the original test count.
    sizes = draws @ np.bincount(index)
    records = [{"model": m, "configuration": c, "n": len(keys)} for m, c in groups]
    for metric, losses in (("mae", abs(errors)), ("rmse", errors**2)):
        sums = np.zeros((draws.shape[1], len(groups)))
        np.add.at(sums, index, losses)
        means = (draws @ sums) / sizes[:, None]
        point = losses.mean(axis=0)
        if metric == "rmse":
            point, means = np.sqrt(point), np.sqrt(means)
        gains = point[0] - point
        low, high = np.quantile(means[:, :1] - means, [0.025, 0.975], axis=0, method="linear")
        for i, record in enumerate(records):
            record[metric] = float(point[i])
            record[metric + "_gain"] = float(gains[i])
            record[metric + "_gain_lo"] = float(low[i])
            record[metric + "_gain_hi"] = float(high[i])
    return records
