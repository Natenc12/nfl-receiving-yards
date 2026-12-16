"""Fit through 2022, record pregame decisions, then evaluate saved decisions."""

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from .confidence import resamples
from .decisions import History, Offer, decide
from .evaluation import changes, coverage, evaluate, prices, week_pairs, weekly
from .ranking import rank_table

RECEIVERS = "receiving-yards-model-inputs.csv"
MARKET = "bet365-receiving-yards-2025.csv"
INPUTS = {
    RECEIVERS: "d7f27355a717ea5704a18d749d2fd8cf5a769e1c407b5f4aba22aedb043bd102",
    MARKET: "1229abf3edb4b60c5733bb554d973c80c7e7e6d68607e962a650694292a330f4",
}
# Digest of sample counts and actions computed independently from the original study.
REFERENCE = "db455440e8494aa4a3b0e652511013b3645018c67786f253de86355614f1c71a"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, *, summary=False):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if summary:
                row = {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()}
            writer.writerow(row)


def histories_from(validation):
    """Reference distributions come exclusively from validation predictions."""
    pairs = defaultdict(list)
    for r in validation:
        if r["season"] not in ("2021", "2022"):
            raise ValueError("Expected 2021–22 reference forecasts")
        if r["selected"]:
            pairs[r["model"], r["configuration"]].append((r["prediction"], r["actual"]))
    return {model: History(sample) for model, sample in pairs.items()}


def decisions(validation, later, quotes, *, include_ranges=True):
    from .forecast import key

    histories = histories_from(validation)
    offers = {key(q): q for q in quotes}
    ledger, ranges = [], defaultdict(dict)
    for r in later:
        if not r["selected"] or (not include_ranges and key(r) not in offers):
            continue
        history = histories[r["model"], r["configuration"]]
        base = {
            field: r[field]
            for field in (
                "game_id",
                "team",
                "player_id",
                "week",
                "model",
                "configuration",
                "prediction",
            )
        }
        for method, sample in history.samples(r["prediction"]).items():
            if include_ranges:
                ordered = sorted(sample)
                # Nearest ranks for 2.5% and 97.5%, inclusive at both ends.
                tail = len(sample) // 40
                lower = ordered[(len(sample) - 1) // 40]
                upper = ordered[-tail - 1]
                ranges[r["model"], method][key(r)] = (lower, upper)
            if key(r) not in offers:
                continue
            q = offers[key(r)]
            offer = Offer(float(q["line_yards"]), int(q["over_american"]), int(q["under_american"]))
            ledger.append(
                dict(
                    base,
                    method=method,
                    line_yards=offer.line,
                    over_american=offer.over,
                    under_american=offer.under,
                    **decide(sample, offer),
                )
            )
    return ledger, ranges


def neighbor_scores(validation, ledger, truth):
    """Post-study sensitivity. Keep each fitted prediction, line and outcome fixed."""
    histories = histories_from(validation)
    losses = defaultdict(list)
    for row in ledger:
        if row["method"] != "neighbors":
            continue
        actual = truth[row["game_id"], row["team"], row["player_id"]]
        if actual is None:
            continue
        model = row["model"]
        line = float(row["line_yards"])
        reference = histories[model, row["configuration"]]
        closest = reference.samples(float(row["prediction"]), k=200)["neighbors"]
        for k in (100, 150, 200):
            p = sum(y > line for y in closest[:k]) / k
            if k == 150 and p != float(row["p_over"]):
                raise ValueError("Nearest 150 do not reproduce the saved probability")
            losses[model, k].append((p - (actual > line)) ** 2)
    return [
        {"model": model, "k": k, "n": len(values), "brier": fmean(values)}
        for (model, k), values in sorted(losses.items())
    ]


def fingerprint(ledger):
    """Ignore row order and floating-point display precision."""
    fields = (
        "game_id",
        "team",
        "player_id",
        "model",
        "configuration",
        "method",
        "n",
        "over_count",
        "primary",
        "strict",
    )
    lines = sorted(",".join(str(r[k]) for k in fields) + "\n" for r in ledger)
    return sha256("".join(lines).encode()).hexdigest()


def outcomes(rows, offers):
    from .forecast import key

    def yards(row):
        value = row["receiving_yards"]
        if type(value) not in (str, int):
            raise ValueError("Expected an integer receiving yard total")
        return int(value)

    scored = {key(r): yards(r) for r in rows if r["split"] == "test"}
    result = {}
    for q in offers:
        k = key(q)
        if q["participation_status"] == "played":
            y = yards(q)
            if scored.get(k) != y:
                raise ValueError(f"Yardage mismatch for {k}")
            result[k] = y
        elif (
            q["participation_status"] == "did_not_play"
            and not q["receiving_yards"]
            and k not in scored
        ):
            result[k] = None
        else:
            raise ValueError(f"Unresolved participation for {k}")
    return result


def follow_up(tables, rows, baseline, truth, out, dest):
    """Keep the later forest study separate from the original 16 strategies."""
    from .metrics import accuracy
    from .tuned import fit_tuned

    print("Refitting the separate 500-tree forests…", flush=True)
    valid, later, selection = fit_tuned(tables["history"], tables["future"])
    proposed, _ = decisions(valid, later, tables["offers"], include_ranges=False)
    write(out / "tuned_decisions.csv", proposed)
    ledger = read(out / "tuned_decisions.csv")
    # The follow-up's original archive recorded actions, without sample counts.
    fields = ("game_id", "team", "player_id", "method")
    actions = sorted(
        ",".join([*(r[k] for k in fields), rule, r[rule]]) + "\n"
        for r in ledger
        for rule in ("primary", "strict")
    )
    if (
        sha256("".join(actions).encode()).hexdigest()
        != "c4e36c66ea88636aae10a29569049db95c4387778aa1079d40af0df662ae007a"
    ):
        raise ValueError("Tuned forest actions differ from the independent follow-up.")
    returns, _, _ = evaluate(ledger, truth)
    dest.mkdir()
    write(dest / "selection.csv", selection, summary=True)
    write(dest / "accuracy.csv", accuracy(baseline + later, rows), summary=True)
    write(dest / "returns.csv", returns, summary=True)


def run(data: Path, out: Path, *, with_tuned=False):
    for name, expected in INPUTS.items():
        if sha256((data / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the study snapshot. Check docs/data.md.")
    if out.exists():
        raise ValueError(f"Choose a new output directory. {out} already exists.")
    try:
        from .forecast import fit, project
        from .metrics import accuracy
    except ModuleNotFoundError as exc:
        raise ValueError("Install the full study dependencies from requirements.txt") from exc

    rows, offers = read(data / RECEIVERS), read(data / MARKET)
    tables = project(rows, offers)
    print("Fitting three model families and comparing them with the season average…", flush=True)
    validation, later, selection = fit(tables["history"], tables["future"])
    proposed, ranges = decisions(validation, later, tables["offers"])
    out.mkdir(parents=True)
    write(out / "forecasts.csv", later)
    write(out / "decisions.csv", proposed)
    ledger = read(out / "decisions.csv")
    if fingerprint(ledger) != REFERENCE:
        raise ValueError(
            "Decisions or counts differ from the reference. Inspect decisions.csv before grading."
        )
    print(f"Matched {2 * len(ledger):,} choices. Grading the saved decisions…", flush=True)
    comparison = changes(ledger)
    truth = outcomes(rows, offers)
    returns, calibration, market = evaluate(ledger, truth)
    weeks = weekly(ledger, truth, ranges)
    sample = {r["week"]: (r["n"], r["overs"]) for r in weeks}
    pairs = week_pairs(ledger, truth)
    reports = {
        "selection": selection,
        "accuracy": accuracy(later, rows),
        "changes": comparison,
        "returns": returns,
        "calibration": calibration,
        "market": market,
        "coverage": coverage(ranges, rows),
        "weekly": weeks,
        "prices": prices(tables["offers"], truth),
        "week_pairs": pairs,
        "ranking": rank_table(pairs, sample, resamples(len(sample))),
        "neighbors": neighbor_scores(validation, ledger, truth),
    }
    dest = out / "results"
    dest.mkdir()
    for name, report in reports.items():
        write(dest / (name + ".csv"), report, summary=True)
    print(f"Wrote {len(reports)} summary tables to {dest}")
    if with_tuned:
        baseline = [r for r in later if r["model"] == "season"]
        follow_up(tables, rows, baseline, truth, out, dest / "tuned")
        print("Matched the separate forest study and wrote three additional tables.")
