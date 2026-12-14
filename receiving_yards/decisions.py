"""Turn a point forecast into two empirical probabilities and compare decisions."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import floor, isfinite
from statistics import quantiles


@dataclass(frozen=True)
class Offer:
    """Half-yard line and the two American prices, independent of the outcome."""

    line: float
    over: int
    under: int

    def __post_init__(self):
        if not isfinite(self.line) or self.line % 1 != 0.5:
            raise ValueError("The study requires a half-yard line")
        if any(type(p) is not int or abs(p) < 100 for p in (self.over, self.under)):
            raise ValueError("Expected integer American odds of ±100 or beyond")

    def profit(self, side):
        """Net profit from a winning one-unit stake."""
        price = {"over": self.over, "under": self.under}[side]
        return Fraction(price, 100) if price > 0 else Fraction(100, -price)

    def break_even(self, side):
        return 1 / (1 + self.profit(side))


class History:
    """One model's validation forecasts paired with observed receiving yards."""

    def __init__(self, pairs):
        self.pairs = list(pairs)
        if len(self.pairs) < 3:
            raise ValueError("Need at least three historical forecasts")
        if any(not isfinite(f) or not isfinite(y) or int(y) != y for f, y in self.pairs):
            raise ValueError("Expected finite forecasts and integer yard totals")
        self.cuts = quantiles([f for f, _ in self.pairs], n=3, method="inclusive")
        self.errors = [[], [], []]
        for forecast, actual in self.pairs:
            self.errors[bisect_right(self.cuts, forecast)].append(actual - forecast)

    def samples(self, prediction, k=150):
        """Return two sets of plausible yard totals for the same prediction."""
        if not isfinite(prediction) or not 1 <= k <= len(self.pairs):
            raise ValueError("Check the forecast and number of neighbors")
        # Stable sort keeps the original validation order at equal distances.
        closest = sorted(self.pairs, key=lambda pair: abs(pair[0] - prediction))[:k]
        errors = self.errors[bisect_right(self.cuts, prediction)]
        if not errors:
            raise ValueError("No historical misses in this forecast range")
        return {
            "neighbors": [int(y) for _, y in closest],
            "thirds": [floor(prediction + error + 0.5) for error in errors],
        }


def direct(prediction, line):
    """Use the unrounded point forecast alone. A tie means no bet."""
    if not isfinite(prediction) or not isfinite(line):
        raise ValueError("Missing prediction or line")
    if prediction == line:
        return "pass"
    return "over" if prediction > line else "under"


def decide(yards, offer):
    """Price both sides exactly so a threshold tie can never become a bet."""
    if not yards or any(not isfinite(y) or int(y) != y for y in yards):
        raise ValueError("Expected a nonempty sample of integer yard totals")
    over_count = sum(y > offer.line for y in yards)
    p = Fraction(over_count, len(yards))
    chance = {"over": p, "under": 1 - p}
    expected = {s: prob * (1 + offer.profit(s)) - 1 for s, prob in chance.items()}
    best = max(expected, key=expected.get)
    primary = strict = "pass"
    if expected[best] > 0 and expected["over"] != expected["under"]:
        primary = best
        if chance[best] > offer.break_even(best) + Fraction(1, 20):
            strict = best
    return {
        "n": len(yards),
        "over_count": over_count,
        "p_over": float(p),
        "primary": primary,
        "strict": strict,
    }
