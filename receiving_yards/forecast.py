"""Pregame projections and the fixed three-, four- and seven-input comparison.

Pass the two CSV tables to project(), then only its history and future to fit().
Offers never enter model selection. Future outcomes stay with the caller.
"""

from datetime import date, datetime, timedelta, timezone
from math import isfinite
from operator import itemgetter
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

KEY = ("game_id", "team", "player_id")
ID = ("season", "week", "game_id", "forecast_date", "team", "opponent", "player_id", "player_name")
QUOTE = KEY + (
    "line_yards",
    "over_american",
    "under_american",
    "book",
    "book_id",
    "event_id",
    "snapshot_published_utc",
)
SEASON = "season_to_date_mean_receiving_yards"
CONTEXT = (
    "team_points_per_game_last17",
    "receiver_targets_per_current_team_game_last17",
    "opponent_points_allowed_per_game_last17",
)
RECENT = ("prior_game_1_yards", "prior_game_2_yards", "prior_game_3_yards")
# Preserve feature order, including oldest-to-newest yards followed by the average.
FEATURES = {"X3": CONTEXT, "X4": CONTEXT + (SEASON,), "X7": CONTEXT + RECENT + (SEASON,)}
PREGAME = ID + FEATURES["X7"]
TARGET = "receiving_yards"
FAMILIES = ("linear", "forest", "network")
key = itemgetter(*KEY)


def _check_offer(offer, row):
    for field in ("season", "week", "forecast_date", "player_name"):
        if offer[field] != row[field]:
            raise ValueError(f"Quote and forecast disagree on {field} for {key(row)}")

    stamp = datetime.fromisoformat(offer["snapshot_published_utc"])
    kickoff = datetime.fromisoformat(offer["kickoff_eastern"])
    thursday = date.fromisoformat(row["forecast_date"]) + timedelta(days=1)
    if stamp.tzinfo is None or kickoff.tzinfo is None or stamp >= kickoff:
        raise ValueError(f"Expected a timestamped pre-kickoff quote for {key(row)}")
    if stamp.astimezone(ZoneInfo("America/New_York")).date() != thursday:
        raise ValueError(f"Quote outside the Thursday snapshot for {key(row)}")
    # The source omits its time zone. The study interprets that clock as UTC.
    update = datetime.fromisoformat(offer.get("source_last_updated", ""))
    if update.tzinfo is None:
        update = update.replace(tzinfo=timezone.utc)
    if not timedelta(0) <= stamp - update < timedelta(minutes=15):
        raise ValueError(f"Quote must be less than 15 minutes old at the snapshot for {key(row)}")
    if (offer["book"], offer["book_id"]) != ("bet365", "79") or not offer["event_id"]:
        raise ValueError(f"Unrecognized sportsbook or missing event for {key(row)}")
    if float(offer["line_yards"]) % 1 != 0.5:
        raise ValueError(f"Expected a half-yard line for {key(row)}")
    if min(abs(int(offer[field])) for field in ("over_american", "under_american")) < 100:
        raise ValueError(f"Invalid American odds for {key(row)}")


def project(rows, offers):
    """Validate raw records and return only fields available at each stage.

    Keep all eligible players in 2025, even those who ultimately sat out.
    Sort the future and quote tables by key so row order cannot reveal who played.
    """
    history, future, quotes = [], {}, {}
    seen = set()
    for row in rows:
        k = key(row)
        if k in seen or not all(row[field] for field in ID):
            raise ValueError(f"Duplicate or incomplete forecast identity {k}")
        seen.add(k)
        year = int(row["season"])
        day = date.fromisoformat(row["forecast_date"])
        # The final regular-season week can fall in January of the following year.
        season = day.year - 1 if day.month == 1 else day.year
        if not 2013 <= year <= 2025 or day.weekday() != 2 or season != year:
            raise ValueError(f"Expected a Wednesday forecast in the specified season for {k}")
        expected = "fit" if year <= 2020 else "validation" if year <= 2022 else "test"
        if row["split"] != expected and not (year == 2025 and row["split"] == "pilot_only"):
            raise ValueError(f"Incorrect split for {k}")
        if not all(isfinite(float(row[field])) for field in FEATURES["X7"]):
            raise ValueError(f"Non-finite feature for {k}")
        if year <= 2022:
            if not float(row[TARGET]).is_integer():
                raise ValueError(f"Expected whole receiving yards for {k}")
            history.append({field: row[field] for field in PREGAME + (TARGET,)})
        else:
            future[k] = {field: row[field] for field in PREGAME}

    for offer in offers:
        k = key(offer)
        if k in quotes or k not in future or future[k]["season"] != "2025":
            raise ValueError(f"Duplicate quote or no matching 2025 forecast for {k}")
        _check_offer(offer, future[k])
        quotes[k] = {field: offer[field] for field in QUOTE}

    return {
        "history": history,
        "future": [future[k] for k in sorted(future)],
        "offers": [quotes[k] for k in sorted(quotes)],
    }


def _model(family):
    if family == "linear":
        return LinearRegression()
    if family == "forest":
        return RandomForestRegressor(
            n_estimators=294, max_depth=4, min_samples_leaf=35, random_state=42, n_jobs=1
        )
    if family == "network":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32, 16),
                alpha=0.001,
                batch_size=128,
                max_iter=400,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=42,
            ),
        )
    raise ValueError(f"Unknown model {family}")


def _column(rows, field):
    return np.array([float(row[field]) for row in rows])


def _predict(training, target):
    """Fit each configuration once. Scaling is learned within the network pipeline."""
    predictions = {("season", "S"): _column(target, SEASON)}
    y = _column(training, TARGET)
    with threadpool_limits(limits=1):
        for width, fields in FEATURES.items():
            x = np.column_stack([_column(training, field) for field in fields])
            new_x = np.column_stack([_column(target, field) for field in fields])
            for family in FAMILIES:
                model = _model(family).fit(x, y)
                predictions[family, width] = model.predict(new_x)
    return predictions


def _records(rows, forecasts, order, winners, *, include_actual):
    records = []
    for family, width in order:
        values = forecasts[family, width]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite prediction from {family} {width}")
        for row, value in zip(rows, values, strict=True):
            entry = {field: row[field] for field in ID}
            entry.update(
                model=family,
                configuration=width,
                prediction=float(value),
                selected=int(winners[family] == width),
            )
            if include_actual:
                entry["actual"] = int(float(row[TARGET]))
            records.append(entry)
    return records


def fit(history, future):
    """Return validation records, later forecasts and the validation MAE table.

    Select a width per family on 2021–22 predictions from models fit through
    2020. Refit through 2022 before predicting 2023–25 with all configurations.
    """
    fields = set(PREGAME)
    if any(row.keys() != fields or not 2023 <= int(row["season"]) <= 2025 for row in future):
        raise ValueError("Expected only pregame fields for 2023–25")
    if any(row.keys() != (fields | {TARGET}) for row in history):
        raise ValueError("Expected pregame fields and receiving yards for history")
    train = [row for row in history if 2013 <= int(row["season"]) <= 2020]
    valid = [row for row in history if row["season"] in ("2021", "2022")]
    if not train or not valid or not future or history != train + valid:
        raise ValueError("Expected training rows followed by validation rows and a future sample")

    predictions = _predict(train, valid)
    truth = _column(valid, TARGET)
    errors = {k: float(np.mean(np.abs(truth - p))) for k, p in predictions.items()}
    winners = {"season": "S"}
    for family in FAMILIES:
        # Prefer fewer inputs only on exact ties in unrounded validation MAE.
        winners[family] = min(FEATURES, key=lambda w: (errors[family, w], len(FEATURES[w])))

    order = [("season", "S")] + [(f, w) for f in FAMILIES for w in FEATURES]
    selection = [
        {"model": f, "configuration": w, "mae": errors[f, w], "selected": int(winners[f] == w)}
        for f, w in order
    ]
    validation = _records(valid, predictions, order, winners, include_actual=True)
    # Match the reference export, which also tracked the original three-input forest.
    first = [k for k in order if k[1] == winners[k[0]] or k == ("forest", "X3")]
    later_order = first + [k for k in order if k not in first]
    later = _records(future, _predict(history, future), later_order, winners, include_actual=False)
    return validation, later, selection
