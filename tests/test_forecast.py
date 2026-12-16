import unittest
from unittest.mock import patch

import numpy as np

from receiving_yards.forecast import FEATURES, fit, project


def receiver(year, split, day, player="A"):
    return {
        "season": year,
        "week": "4",
        "game_id": year + "_04_ABC_XYZ",
        "team": "ABC",
        "opponent": "XYZ",
        "forecast_date": year + "-09-" + day,
        "player_id": player,
        "player_name": "Receiver " + player,
        "split": split,
        "receiving_yards": "50",
        **dict.fromkeys(FEATURES["X7"], "45"),
    }


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.row = receiver("2025", "test", "24")
        self.offer = dict(
            self.row,
            book="bet365",
            book_id="79",
            event_id="1",
            participation_status="played",
            snapshot_published_utc="2025-09-25T09:00:00+00:00",
            source_last_updated="2025-09-25T08:59:00",
            kickoff_eastern="2025-09-28T13:00:00-04:00",
            line_yards="44.5",
            over_american="-110",
            under_american="-110",
        )

    def test_later_results_participation_and_row_order_cannot_change_inputs(self):
        other = receiver("2025", "pilot_only", "24", "B")
        tables = project([self.row, other], [self.offer])
        altered = project(
            [dict(other, split="test"), dict(self.row, split="pilot_only", receiving_yards="")],
            [dict(self.offer, participation_status="absent", receiving_yards="")],
        )
        self.assertEqual(tables, altered)
        self.assertEqual(len(tables["future"]), 2)
        self.assertNotIn("receiving_yards", tables["future"][0])
        self.assertNotIn("participation_status", tables["offers"][0])

    def test_snapshot_uses_eastern_time_and_precedes_kickoff(self):
        for change in [
            {"snapshot_published_utc": "2025-09-25T02:00:00+00:00"},  # Wednesday in New York
            {"snapshot_published_utc": "2025-09-25T09:00:00"},  # No time zone
            {"kickoff_eastern": "2025-09-25T05:00:00-04:00"},  # Same instant as snapshot
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                project([self.row], [dict(self.offer, **change)])

    def test_update_time_precedes_snapshot_by_less_than_fifteen_minutes(self):
        for stamp in ["2025-09-25T08:45:00", "2025-09-25T09:00:00.001", ""]:
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                project([self.row], [dict(self.offer, source_last_updated=stamp)])
        for stamp in ["2025-09-25T08:45:00.001", "2025-09-25T09:00:00"]:
            clean = project([self.row], [dict(self.offer, source_last_updated=stamp)])
            self.assertEqual(len(clean["offers"]), 1)

    def test_duplicate_or_invalid_inputs(self):
        for rows, offers in [
            ([self.row] * 2, []),
            ([self.row], [self.offer] * 2),
            ([self.row], [dict(self.offer, player_id="B")]),
            ([self.row], [dict(self.offer, over_american="0")]),
            ([self.row], [dict(self.offer, line_yards="44")]),
            ([dict(self.row, prior_game_1_yards="nan")], []),
            ([dict(self.row, split="fit")], []),
            ([dict(self.row, season="2022", split="validation")], []),
            ([receiver("2022", "test", "28")], []),
        ]:
            with self.subTest(rows=rows, offers=offers), self.assertRaises(ValueError):
                project(rows, offers)


class ModelSelectionTest(unittest.TestCase):
    def setUp(self):
        tables = project(
            [
                receiver("2020", "fit", "23"),
                receiver("2022", "validation", "28"),
                receiver("2023", "test", "27"),
            ],
            [],
        )
        self.history = tables["history"]
        self.future = tables["future"]

    def test_validation_only_full_precision_and_exact_ties(self):
        def forecasts(values):
            result = {("season", "S"): np.array([45.0])}
            for model in ("linear", "forest", "network"):
                for width, value in zip(FEATURES, values, strict=True):
                    result[model, width] = np.array([value])
            return result

        # X4 and X7 tie on validation. X3 loses by less than a displayed decimal.
        # On later data X3 is perfect, which must not affect selection.
        stages = [forecasts([49.99999, 50, 50]), forecasts([50, 40, 42])]
        with patch("receiving_yards.forecast._predict", side_effect=stages) as predict:
            validation, later, selection = fit(self.history, self.future)
        self.assertEqual(predict.call_args_list[0].args, (self.history[:1], self.history[1:]))
        self.assertEqual(predict.call_args_list[1].args, (self.history, self.future))
        for table in (validation, later, selection):
            self.assertEqual(
                [r["configuration"] for r in table if r["selected"]], ["S", "X4", "X4", "X4"]
            )
        self.assertTrue(all(r["actual"] == 50 for r in validation))
        self.assertTrue(all("actual" not in r for r in later))

    def test_real_estimators_run_on_synthetic_history(self):
        train = [
            dict(
                self.history[0],
                player_id=str(i),
                receiving_yards=str(2 * (i % 50)),
                team_points_per_game_last17=str(i % 50),
            )
            for i in range(150)
        ]
        validation, later, selection = fit(train + self.history[1:], self.future)
        for table in (validation, later, selection):
            self.assertEqual(len(table), 10)
            self.assertEqual(sum(r["selected"] for r in table), 4)
        estimates = {(r["model"], r["configuration"]): r["prediction"] for r in validation}
        self.assertEqual(estimates["season", "S"], 45)
        self.assertAlmostEqual(estimates["linear", "X3"], 90)

    def test_reject_target_reintroduced_after_projection(self):
        with self.assertRaises(ValueError):
            fit(self.history, [dict(self.future[0], receiving_yards="5")])
