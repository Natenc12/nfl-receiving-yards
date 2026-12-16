"""Replay a probability forecast at any fixed weight using only weekly sums."""

import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass, fields
from itertools import product
from pathlib import Path
from statistics import quantiles

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = ("season", "linear", "forest", "network")
METHODS = ("neighbors", "thirds")


@dataclass(frozen=True)
class Week:
    week: int
    n: int
    overs: int
    inside: int
    width_sum: int
    square_sum: float
    signed_sum: float

    def __post_init__(self):
        # For d = p - 0.5, |d| <= 0.5. Cauchy-Schwarz bounds the signed sum.
        if not (
            self.n > 0
            and 0 <= self.overs <= self.n
            and 0 <= self.inside <= self.n
            and self.width_sum >= 0
            and 0 <= self.square_sum <= self.n / 4
            and abs(self.signed_sum) <= math.sqrt(self.n * self.square_sum + 1e-6)
        ):
            raise ValueError(f"Impossible counts or sums in week {self.week}")


@dataclass(frozen=True)
class Curve:
    square: float
    signed: float

    def loss(self, weight):
        """Mean squared loss of p' = 0.5 + weight * (p - 0.5)."""
        check_weight(weight)
        return 0.25 + weight * (weight * self.square - self.signed)

    @property
    def best_weight(self):
        """In-sample minimum on [0, 1]. Choose zero if the curve is flat."""
        if self.square == 0:
            return 0.0
        return min(1.0, max(0.0, self.signed / (2 * self.square)))


def check_weight(weight):
    if not 0 <= weight <= 1:
        raise ValueError("Use a weight between 0 and 1")


def aggregate(weeks):
    """Pool appearances first. A 60-appearance week carries more weight than a 23."""
    n = sum(w.n for w in weeks)
    return Curve(
        math.fsum(w.square_sum for w in weeks) / n, math.fsum(w.signed_sum for w in weeks) / n
    )


def _records(path, *columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing {', '.join(sorted(missing))}")
        for row in reader:
            if any(row[c] in (None, "") for c in columns):
                raise ValueError(f"Missing value in {path.name} on line {reader.line_num}")
            yield row


def load(results=RESULTS):
    """Validate the eight matched time series and cross-check the original scores."""
    rows = defaultdict(dict)
    match = {}
    for r in _records(results / "weekly.csv", "model", "method", *(f.name for f in fields(Week))):
        key = (r["model"], r["method"])
        w = Week(*(f.type(r[f.name]) for f in fields(Week)))
        if w.week in rows[key]:
            raise ValueError(f"Duplicate week {w.week} for {key}")
        cohort = w.n, w.overs
        if match.setdefault(w.week, cohort) != cohort:
            raise ValueError(f"Inconsistent sample in week {w.week}")
        rows[key][w.week] = w

    original = {}
    for r in _records(results / "calibration.csv", "model", "method", "bin", "n", "overs", "brier"):
        if r["bin"] == "all":
            key = (r["model"], r["method"])
            if key in original:
                raise ValueError(f"Duplicate overall score for {key}")
            original[key] = r
    keys = list(product(MODELS, METHODS))
    if set(rows) != set(keys) or set(original) != set(keys):
        raise ValueError("Expected four forecasts and two probability methods")
    groups = {}
    for key in keys:
        if set(rows[key]) != set(range(4, 19)):
            raise ValueError(f"Expected weeks 4 through 18 for {key}")
        weeks = [rows[key][i] for i in range(4, 19)]
        if (
            sum(w.n for w in weeks) != int(original[key]["n"])
            or sum(w.overs for w in weeks) != int(original[key]["overs"])
            or not math.isclose(
                aggregate(weeks).loss(1), float(original[key]["brier"]), rel_tol=0, abs_tol=1e-8
            )
        ):
            raise ValueError(f"Weekly results do not reproduce calibration.csv for {key}")
        groups[key] = weeks
    return groups


def price_score(results, n, overs):
    """Recover the season benchmark without disclosing individual unequal prices."""
    prices = list(_records(results / "prices.csv", "prices", "n", "overs", "loss_sum"))
    if len(prices) != 2 or {r["prices"] for r in prices} != {"equal", "different"}:
        raise ValueError("Expected equal and different price groups")
    if sum(int(r["n"]) for r in prices) != n or sum(int(r["overs"]) for r in prices) != overs:
        raise ValueError("The price benchmark covers a different sample")
    for r in prices:
        count, loss = int(r["n"]), float(r["loss_sum"])
        if not (0 <= int(r["overs"]) <= count and 0 <= loss <= count):
            raise ValueError("Impossible price counts or loss")
        if r["prices"] == "equal":
            if loss != count / 4:
                raise ValueError("Equal prices must give 50% on each appearance")
            equal = count
    return equal, math.fsum(float(r["loss_sum"]) for r in prices) / n


def rankings(results, groups, draws):
    """Rebuild every AUC and range from week-pair counts and check the saved table."""
    from .ranking import rank_table

    weeks = next(iter(groups.values()))
    sample = {w.week: (w.n, w.overs) for w in weeks}
    rows = _records(
        results / "week_pairs.csv",
        "model",
        "method",
        "over_week",
        "under_week",
        "pairs",
        "higher",
        "ties",
    )
    rebuilt = {(r["model"], r["method"]): r for r in rank_table(rows, sample, draws)}
    if rebuilt.keys() != groups.keys():
        raise ValueError("Expected all eight ranking summaries")

    counts = ("pairs", "higher", "ties", "same_week_pairs")
    scores = ("auc", "low", "high", "same_week_auc")
    seen = set()
    for row in _records(results / "ranking.csv", "model", "method", *counts, *scores):
        key = (row["model"], row["method"])
        if key in seen or key not in rebuilt:
            raise ValueError(f"Unexpected ranking summary for {key}")
        seen.add(key)
        if any(int(row[f]) != rebuilt[key][f] for f in counts) or any(
            not math.isclose(float(row[f]), rebuilt[key][f], rel_tol=0, abs_tol=1e-8)
            for f in scores
        ):
            raise ValueError(f"Week pairs do not reproduce ranking.csv for {key}")
    if seen != rebuilt.keys():
        raise ValueError("Missing ranking summaries")
    return rebuilt


def resamples(count):
    """Reuse the same 2,000 draws of whole weeks across all variants."""
    rng = random.Random(42)
    return [rng.choices(range(count), k=count) for _ in range(2000)]


@dataclass(frozen=True)
class Summary:
    curve: Curve
    low: float
    high: float
    signed_low: float
    signed_high: float
    drop_one: tuple


def summarize(weeks, draws):
    curves = [aggregate([weeks[i] for i in draw]) for draw in draws]
    loss = quantiles((c.loss(1) for c in curves), n=40, method="inclusive")
    signed = quantiles((c.signed for c in curves), n=40, method="inclusive")
    drop = tuple(aggregate(weeks[:i] + weeks[i + 1 :]) for i in range(len(weeks)))
    return Summary(aggregate(weeks), loss[0], loss[-1], signed[0], signed[-1], drop)


def report(weight=0.5, results=RESULTS, *, details=False):
    """Display the full-weight comparison, a user-chosen weight and sensitivity."""
    check_weight(weight)
    groups = load(results)
    weeks = next(iter(groups.values()))
    n = sum(w.n for w in weeks)
    overs = sum(w.overs for w in weeks)
    equal, price = price_score(results, n, overs)
    draws = resamples(len(weeks))
    summaries = {key: summarize(rows, draws) for key, rows in groups.items()}
    if details:
        ranks = rankings(results, groups, draws)

    print(f"{n} appearances  |  {overs} overs  |  {len(weeks)} weeks  |  {equal} equal prices")
    print(f"Brier loss, lower is better. Flat 50% = 0.250000. Normalized prices = {price:.6f}.")
    print(f"Weight {weight:g} moves a 70% forecast to {0.5 + weight * 0.2:.1%}.\n")
    print("Forecast  Method       Original   Weighted   95% range at full weight")
    for (model, method), s in summaries.items():
        print(
            f"{model:<9} {method:<11}  {s.curve.loss(1):.6f}   {s.curve.loss(weight):.6f}"
            f"     {s.low:.6f} to {s.high:.6f}"
        )
    if not details:
        return

    print("\nInside and width refer to 95% yardage intervals. AUC ranks the original forecasts.")
    pairs = next(iter(ranks.values()))["same_week_pairs"]
    print(f"Last column uses the {pairs:,} pairs from the same week only.")
    print("Forecast  Method       Inside   Mean width     AUC    95% AUC range       Same week")
    for key, rows in groups.items():
        inside = sum(w.inside for w in rows) / n
        width = sum(w.width_sum for w in rows) / n
        rank = ranks[key]
        print(
            f"{key[0]:<9} {key[1]:<11}  {inside:5.1%}    {width:6.2f} yd     {rank['auc']:.4f}"
            f"    {rank['low']:.4f} to {rank['high']:.4f}    {rank['same_week_auc']:.4f}"
        )

    print("\nBrier(w) = 0.25 + w² Q - w D. Ranges resample whole weeks.")
    print("Forecast  Method          Q           D         95% range for D")
    fits = []
    for (model, method), s in summaries.items():
        print(
            f"{model:<9} {method:<11}  {s.curve.square:.6f}   {s.curve.signed:+.6f}"
            f"    {s.signed_low:+.6f} to {s.signed_high:+.6f}"
        )
        for week, curve in zip(weeks, s.drop_one, strict=True):
            fits.append((curve.best_weight, model, method, week, curve))
    positive = sum(w > 0 for w, *_ in fits)
    print(f"\nDropping one week gave a positive best weight in {positive} of {len(fits)} refits.")
    if positive:
        best, model, method, week, curve = max(fits, key=lambda fit: fit[0])
        print(f"Largest weight {best:.4f} for {model} / {method} without Week {week.week}.")
        print(
            f"Brier score {curve.loss(best):.6f} on the same {n - week.n} appearances used to fit it."
        )
