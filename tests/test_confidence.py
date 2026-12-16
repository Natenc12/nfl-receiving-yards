"""Checks that the aggregate replay answers the same question as individual losses."""

import csv
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from shutil import copyfile
from statistics import fmean
from tempfile import TemporaryDirectory

from receiving_yards.confidence import Curve, Week, aggregate, load, report, resamples, summarize
from receiving_yards.evaluation import weekly

RESULTS = Path(__file__).resolve().parents[1] / "results"


class CurveTest(unittest.TestCase):
    def test_quadratic_matches_direct_scores_even_for_unequal_weeks(self):
        # One correct, confident call followed by three confident misses.
        rows = [Week(1, 1, 1, 1, 5, 0.16, 0.4), Week(2, 3, 2, 2, 18, 0.27, -0.9)]
        pairs = [(0.9, 1), (0.2, 1), (0.2, 1), (0.8, 0)]
        curve = aggregate(rows)
        for w in (0, 0.1, 0.5, 0.8, 1):
            direct = fmean((0.5 + w * (p - 0.5) - y) ** 2 for p, y in pairs)
            self.assertAlmostEqual(curve.loss(w), direct)
        self.assertAlmostEqual(curve.loss(1), 0.4825)
        self.assertAlmostEqual(curve.best_weight, 0)
        self.assertAlmostEqual(aggregate([rows[0], rows[0]]).loss(1), 0.01)

    def test_best_weight_can_be_interior_or_at_either_boundary(self):
        self.assertAlmostEqual(Curve(0.16, 0.16).best_weight, 0.5)
        self.assertEqual(Curve(0.16, 0.40).best_weight, 1)
        self.assertEqual(Curve(0.16, -0.1).best_weight, 0)
        self.assertEqual(Curve(0, 0).loss(1), 0.25)
        for invalid in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(w=invalid), self.assertRaises(ValueError):
                Curve(0.16, 0.16).loss(invalid)

    def test_weekly_export_includes_passes_and_excludes_absences(self):
        marks = [("a", 75, 60), ("b", 0, 15), ("c", None, 100)]
        truth, ledger, bounds = {}, [], {}
        for name, yards, count in marks:
            key = ("g", "team", name)
            truth[key] = yards
            bounds[key] = (0, 70)
            ledger.append(
                {
                    "game_id": "g",
                    "team": "team",
                    "player_id": name,
                    "week": "4",
                    "model": "linear",
                    "method": "neighbors",
                    "n": 150,
                    "over_count": count,
                    "p_over": count / 150,
                    "primary": "pass",
                    "line_yards": 49.5,
                    "over_american": -110,
                    "under_american": -110,
                }
            )
        (row,) = weekly(ledger, truth, {("linear", "neighbors"): bounds})
        self.assertEqual([row[k] for k in ("n", "overs", "inside", "width_sum")], [2, 1, 1, 140])
        self.assertAlmostEqual(row["square_sum"], 0.17)
        self.assertAlmostEqual(row["signed_sum"], 0.30)
        self.assertFalse(any("price" in k for k in row))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            weekly(ledger + [ledger[0]], truth, {("linear", "neighbors"): bounds})
        with self.assertRaisesRegex(ValueError, "same offers"):
            weekly(ledger[:-1], truth, {("linear", "neighbors"): bounds})
        with self.assertRaisesRegex(ValueError, "same offers"):
            weekly(ledger, {}, {("linear", "neighbors"): bounds})

    def test_invalid_weight_prints_no_partial_results(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(ValueError, "weight"):
            report(float("nan"))
        self.assertEqual(output.getvalue(), "")


class ReleaseTest(unittest.TestCase):
    def test_neighbor_table_agrees_with_original_150_and_the_sensitivity_table(self):
        with (RESULTS / "neighbors.csv").open(newline="") as f:
            scores = list(csv.DictReader(f))
        self.assertEqual(len(scores), 12)
        groups = load(RESULTS)
        expected = {
            "season": (0.2700, 0.2699, 0.2678),
            "linear": (0.2678, 0.2671, 0.2674),
            "forest": (0.2680, 0.2656, 0.2661),
            "network": (0.2639, 0.2640, 0.2635),
        }
        for model, losses in expected.items():
            rows = {int(r["k"]): r for r in scores if r["model"] == model}
            self.assertEqual(set(rows), {100, 150, 200})
            self.assertEqual(tuple(round(float(rows[k]["brier"]), 4) for k in sorted(rows)), losses)
            for r in rows.values():
                self.assertEqual(int(r["n"]), 680)
                self.assertGreater(float(r["brier"]), 0.25)
            self.assertAlmostEqual(
                float(rows[150]["brier"]), aggregate(groups[model, "neighbors"]).loss(1)
            )

    def test_rejects_unpaired_weeks_and_corrupt_scores(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("calibration.csv", "weekly.csv"):
                copyfile(RESULTS / name, folder / name)
            self.assertEqual(load(folder), load(RESULTS))
            for name, column, value, reason in [
                ("weekly", "n", "60", "Inconsistent sample"),
                ("weekly", "overs", "21", "Inconsistent sample"),
                ("weekly", "signed_sum", "nan", "Impossible"),
                ("weekly", "square_sum", "0.1", "do not reproduce"),
                ("calibration", "brier", "nan", "do not reproduce"),
            ]:
                with self.subTest(name=name, column=column):
                    for table in ("weekly", "calibration"):
                        path = RESULTS / (table + ".csv")
                        with path.open(newline="") as stream:
                            rows = list(csv.DictReader(stream))
                        if name == table:
                            row = next(r for r in rows if r.get("bin", "all") == "all")
                            row[column] = value
                        with (folder / path.name).open("w", newline="") as out:
                            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                            writer.writeheader()
                            writer.writerows(rows)
                    with self.assertRaisesRegex(ValueError, reason):
                        load(folder)

    def test_resaved_csv_accepts_a_bom_but_explains_missing_columns(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("calibration.csv", "weekly.csv"):
                data = (RESULTS / name).read_text(encoding="utf-8")
                (folder / name).write_text(data, encoding="utf-8-sig")
            self.assertEqual(load(folder), load(RESULTS))
            (folder / "weekly.csv").write_text(
                data.replace("signed_sum", "wrong"), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "weekly.csv.*signed_sum"):
                load(folder)

    def test_reconstruct_every_published_brier_score(self):
        groups = load(RESULTS)
        self.assertEqual(len(groups), 8)
        with (RESULTS / "calibration.csv").open(newline="") as stream:
            targets = {
                (r["model"], r["method"]): r for r in csv.DictReader(stream) if r["bin"] == "all"
            }
        self.assertEqual(set(groups), set(targets))
        for key, rows in groups.items():
            with self.subTest(variant=key):
                self.assertEqual(sum(r.n for r in rows), 680)
                self.assertEqual(sum(r.overs for r in rows), 324)
                curve = aggregate(rows)
                self.assertAlmostEqual(curve.loss(1), float(targets[key]["brier"]), places=7)
                self.assertEqual(curve.loss(0), 0.25)
                self.assertLess(curve.signed, 0)
                self.assertGreater(curve.square, 0)

    def test_bad_week_sums_cannot_create_a_false_optimum(self):
        good = Week(4, 10, 4, 9, 850, 0.5, 0.21)
        for changes in (
            {"square_sum": float("nan")},
            {"signed_sum": float("nan")},
            {"signed_sum": 2.3},
            {"square_sum": 2.51},
            {"n": 0},
            {"overs": 11},
            {"inside": -1},
            {"width_sum": -1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(good, **changes)

    def test_figure_and_resampling_match_the_published_experiment(self):
        groups = load(RESULTS)
        draws = resamples(15)
        intervals = [
            (0.2621, 0.2786),
            (0.2603, 0.2763),
            (0.2587, 0.2763),
            (0.2560, 0.2735),
            (0.2604, 0.2720),
            (0.2620, 0.2759),
            (0.2569, 0.2719),
            (0.2590, 0.2727),
        ]
        covered = [650, 642, 654, 642, 651, 644, 652, 654]
        widths = [123, 130, 124, 127, 124, 128, 130, 135]
        positive = []
        for (key, rows), interval, count, width in zip(
            groups.items(), intervals, covered, widths, strict=True
        ):
            with self.subTest(variant=key):
                self.assertEqual(sum(w.inside for w in rows), count)
                self.assertEqual(round(sum(w.width_sum for w in rows) / 680), width)
                summary = summarize(rows, draws)
                self.assertEqual((round(summary.low, 4), round(summary.high, 4)), interval)
                self.assertLess(summary.signed_low, 0)
                self.assertGreater(summary.signed_high, 0)
                for w, fit in zip(rows, summary.drop_one, strict=True):
                    if fit.best_weight > 0:
                        positive.append((fit.best_weight, key, w.week, fit.loss(fit.best_weight)))
        self.assertEqual(len(positive), 10)
        self.assertEqual(len({key for _, key, _, _ in positive}), 3)
        weight, key, week, loss = max(positive)
        self.assertEqual((key, week), (("linear", "thirds"), 12))
        self.assertEqual((round(weight, 4), round(loss, 6)), (0.0489, 0.249968))

    def test_details_report_shows_the_matching_benchmarks_and_ranges(self):
        output = StringIO()
        with redirect_stdout(output):
            report(details=True)
        for expected in (
            "661",
            "0.249864",
            "95.9%",
            "-0.007549",
            "0.006094",
            "0.5034",
            "0.0489",
            "10 of 120",
            "Week 12",
            "0.5093",
            "8,006",
        ):
            self.assertIn(expected, output.getvalue())

    def test_ranking_rebuilds_every_range_from_whole_week_pairs(self):
        from receiving_yards.confidence import rankings

        scores = rankings(RESULTS, load(), resamples(15))
        self.assertEqual(len(scores), 8)
        self.assertEqual({s["pairs"] for s in scores.values()}, {324 * 356})
        self.assertEqual({s["same_week_pairs"] for s in scores.values()}, {8006})
        self.assertEqual(sum(s["low"] <= 0.5 <= s["high"] for s in scores.values()), 7)
        self.assertEqual(sum(s["auc"] < 0.5 for s in scores.values()), 7)
        self.assertEqual(round(max(s["auc"] for s in scores.values()), 4), 0.5034)
        self.assertEqual(round(min(s["same_week_auc"] for s in scores.values()), 4), 0.4675)

    def test_ranking_rejects_missing_repeated_or_impossible_cells(self):
        from receiving_yards.ranking import rank_table

        # A single week with two overs and three unders makes exactly six pairs.
        cell = {
            "model": "forest",
            "method": "thirds",
            "over_week": 4,
            "under_week": 4,
            "pairs": 6,
            "higher": 1,
            "ties": 2,
        }
        weeks, draws = {4: (5, 2)}, [[0], [0]]
        self.assertAlmostEqual(rank_table([cell], weeks, draws)[0]["auc"], 1 / 3)
        for cells in (
            [],
            [cell, cell],
            [dict(cell, higher=5)],
            [dict(cell, ties=-1)],
            [dict(cell, pairs=5)],
            [dict(cell, over_week=5)],
        ):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                rank_table(cells, weeks, draws)

    def test_sampling_uses_whole_weeks_with_replacement(self):
        group = next(iter(load(RESULTS).values()))
        draws = resamples(15)
        self.assertEqual(draws, resamples(15))
        self.assertEqual(len(draws), 2000)
        self.assertTrue(all(len(d) == 15 for d in draws))
        self.assertLess(len(set(draws[0])), 15)
        report = summarize(group, [[0] * 15] * 40)
        self.assertAlmostEqual(report.low, aggregate([group[0]]).loss(1))
        self.assertAlmostEqual(report.high, report.low)
