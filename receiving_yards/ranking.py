"""Replay ROC AUC and its whole-week bootstrap from counts of over–under pairs."""

from collections import defaultdict
from statistics import quantiles


def rank_table(rows, sample, draws):
    """Sample maps each week to (appearances, overs). Draws index weeks in date order."""
    groups = defaultdict(dict)
    for row in rows:
        key = row["model"], row["method"]
        i, j = int(row["over_week"]), int(row["under_week"])
        if i not in sample or j not in sample or (i, j) in groups[key]:
            raise ValueError(f"Unexpected or duplicate week pair for {key}")
        expected = sample[i][1] * (sample[j][0] - sample[j][1])
        wins, ties = int(row["higher"]), int(row["ties"])
        if int(row["pairs"]) != expected or wins < 0 or ties < 0 or wins + ties > expected:
            raise ValueError(f"Impossible counts for {key}, weeks {i} and {j}")
        groups[key][i, j] = wins, ties

    if not groups or any(len(cells) != len(sample) ** 2 for cells in groups.values()):
        raise ValueError("Expected one cell per over week and under week")
    weeks = sorted(sample)
    overs = [sample[w][1] for w in weeks]
    unders = [sample[w][0] - sample[w][1] for w in weeks]
    pairs = sum(overs) * sum(unders)
    within = sum(n * m for n, m in zip(overs, unders, strict=True))
    if not within:
        raise ValueError("Within-week ranking requires a week with both overs and unders")

    # Repeating a week repeats all its appearances. Counts never treat pairs as independent.
    totals = [sum(overs[i] for i in draw) * sum(unders[i] for i in draw) for draw in draws]
    if any(n == 0 for n in totals):
        raise ValueError("A ranking draw has only one outcome")

    results = []
    for (model, method), cells in sorted(groups.items()):
        credit = [[cells[i, j][0] + 0.5 * cells[i, j][1] for j in weeks] for i in weeks]
        wins = sum(h for h, _ in cells.values())
        ties = sum(t for _, t in cells.values())
        scores = [
            sum(credit[i][j] for i in d for j in d) / n for d, n in zip(draws, totals, strict=True)
        ]
        cuts = quantiles(scores, n=40, method="inclusive")
        results.append(
            {
                "model": model,
                "method": method,
                "pairs": pairs,
                "higher": wins,
                "ties": ties,
                "auc": (wins + 0.5 * ties) / pairs,
                "low": cuts[0],
                "high": cuts[-1],
                "same_week_pairs": within,
                "same_week_auc": sum(row[i] for i, row in enumerate(credit)) / within,
            }
        )
    return results
