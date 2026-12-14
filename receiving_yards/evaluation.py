"""Grade saved decisions, including passes and both absence assumptions."""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import fmean

from .decisions import Offer, direct


def settle(side, offer, actual):
    """Return a grade and net units. None means absent, zero means played."""
    if side == "pass":
        return "pass", 0
    if side not in ("under", "over"):
        raise ValueError(f"Unknown side {side}")
    if actual is None:
        return "refund", 0
    if actual == offer.line:
        return "push", 0
    if (actual > offer.line) == (side == "over"):
        return "win", offer.profit(side)
    return "loss", -1


def changes(ledger):
    """Pair methods on the same offer. A pass/pass is an agreement."""
    pairs = defaultdict(dict)
    for r in ledger:
        k = (r["model"], r["game_id"], r["team"], r["player_id"])
        if r["method"] in pairs[k]:
            raise ValueError(f"Duplicate method for {k}")
        pairs[k][r["method"]] = r

    counts = defaultdict(Counter)
    for k, pair in pairs.items():
        if set(pair) != {"neighbors", "thirds"}:
            raise ValueError(f"Incomplete pair for {k}")
        a, b = pair["neighbors"], pair["thirds"]
        fields = ("configuration", "prediction", "line_yards", "over_american", "under_american")
        if any(a[f] != b[f] for f in fields):
            raise ValueError(f"Inputs changed between methods for {k}")
        for rule in ("primary", "strict"):
            if a[rule] == b[rule]:
                category = "same"
            elif "pass" in (a[rule], b[rule]):
                category = "bet_pass"
            else:
                category = "opposite"
            counts[k[0], rule][category] += 1
    return [
        {
            "model": m,
            "rule": r,
            "offers": c.total(),
            "same": c["same"],
            "bet_pass": c["bet_pass"],
            "opposite": c["opposite"],
        }
        for (m, r), c in sorted(counts.items())
    ]


def _returns(model, method, rule, rows, weights):
    """Count one unit per placed bet, including stakes later refunded."""
    import numpy as np

    grades = Counter()
    by_week = defaultdict(lambda: [0, Fraction()])
    probabilities = []
    for r, offer, actual in rows:
        if rule == "direct":
            side = direct(float(r["prediction"]), offer.line)
        else:
            side = r[rule]
        grade, net = settle(side, offer, actual)
        grades[grade] += 1
        weekly = by_week[int(r["week"])]
        weekly[0] += int(side != "pass")
        weekly[1] += net
        if rule != "direct" and grade in ("win", "loss"):
            p = float(r["p_over"])
            probabilities.append(p if side == "over" else 1 - p)

    weeks = [by_week[w] for w in sorted(by_week)]
    stake = sum(w[0] for w in weeks)
    profit = sum(w[1] for w in weeks)
    draws = weights @ np.array([float(w[1]) for w in weeks])
    stakes = weights @ np.array([w[0] for w in weeks])
    ratios = 100 * draws[stakes > 0] / stakes[stakes > 0]
    low, high = np.quantile(ratios, [0.025, 0.975]) if len(ratios) else (None, None)
    settled = grades["win"] + grades["loss"]
    return {
        "model": model,
        "method": method,
        "rule": rule,
        "bets": stake,
        "passes": grades["pass"],
        "wins": grades["win"],
        "losses": grades["loss"],
        "refunds": grades["refund"],
        "pushes": grades["push"],
        "net_units": float(profit),
        "roi_pct": float(100 * profit / stake) if stake else None,
        "roi_lo_pct": low,
        "roi_hi_pct": high,
        "roi_absence_loss_pct": float(100 * (profit - grades["refund"]) / stake) if stake else None,
        "predicted_win_rate": fmean(probabilities) if probabilities else None,
        "win_rate": grades["win"] / settled if settled else None,
    }


def _calibration(model, method, rows):
    """Use all appearances, even when the strategy passed."""
    groups = defaultdict(list)
    for r, offer, actual in rows:
        if actual is None:
            continue
        # A probability exactly on a boundary goes into the upper group.
        i = min(2, 3 * int(r["over_count"]) // int(r["n"]))
        pair = float(r["p_over"]), int(actual > offer.line)
        groups[("low", "middle", "high")[i]].append(pair)
        groups["all"].append(pair)
    for label in ("low", "middle", "high", "all"):
        if values := groups[label]:
            p, y = zip(*values, strict=True)
            yield {
                "model": model,
                "method": method,
                "bin": label,
                "n": len(y),
                "estimated": fmean(p),
                "overs": sum(y),
                "observed": fmean(y),
                "brier": fmean((a - b) ** 2 for a, b in values),
            }


def evaluate(ledger, outcomes):
    """Read participation only after all choices have been written to disk."""
    import numpy as np

    groups = defaultdict(list)
    for r in ledger:
        offer = Offer(float(r["line_yards"]), int(r["over_american"]), int(r["under_american"]))
        actual = outcomes[r["game_id"], r["team"], r["player_id"]]
        groups[r["model"], r["method"]].append((r, offer, actual))

    # All strategies see the same weeks, including weeks with no bets placed.
    n = len({r["week"] for r in ledger})
    rng = np.random.Generator(np.random.PCG64(42))
    weights = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(2000)])
    returns, calibration, market = [], [], []
    for (model, method), rows in sorted(groups.items()):
        for rule in ("primary", "strict"):
            returns.append(_returns(model, method, rule, rows, weights))
        calibration.extend(_calibration(model, method, rows))
        # Use each forecast once for the two comparisons added after grading.
        if method == "neighbors":
            returns.append(_returns(model, "direct", "direct", rows, weights))
            played = [(r, offer, y) for r, offer, y in rows if y is not None]
            market.append(
                {
                    "model": model,
                    "n": len(played),
                    "mae": fmean(abs(float(r["prediction"]) - y) for r, _, y in played),
                    "line_mae": fmean(abs(offer.line - y) for _, offer, y in played),
                }
            )
    return returns, calibration, market


def coverage(ranges, rows):
    """Check nominal 95% ranges against the same 3,499 scored appearances."""
    actual = {
        (r["game_id"], r["team"], r["player_id"]): int(r["receiving_yards"])
        for r in rows
        if r["split"] == "test"
    }
    results = []
    for (model, method), bounds in sorted(ranges.items()):
        inside = sum(bounds[k][0] <= y <= bounds[k][1] for k, y in actual.items())
        width = fmean(bounds[k][1] - bounds[k][0] for k in actual)
        results.append(
            {
                "model": model,
                "method": method,
                "n": len(actual),
                "inside": inside,
                "coverage": inside / len(actual),
                "mean_width": width,
            }
        )
    return results
