import math
import unittest

from receiving_yards.metrics import accuracy


class AccuracyTest(unittest.TestCase):
    def setUp(self):
        # Two appearances in one week and one in another season.
        self.rows = [
            {
                "game_id": season,
                "season": season,
                "week": "4",
                "team": "A",
                "player_id": player,
                "receiving_yards": yards,
                "split": "test",
            }
            for season, player, yards in [
                ("2023", "a", "10"),
                ("2023", "b", "20"),
                ("2024", "b", "0"),
            ]
        ]
        self.later = [
            {
                "game_id": r["game_id"],
                "team": r["team"],
                "player_id": r["player_id"],
                "model": model,
                "configuration": config,
                "prediction": pred,
            }
            for model, config, predictions in [
                ("season", "S", [15, 15, 5]),
                ("linear", "X3", [10, 20, 9]),
            ]
            for r, pred in zip(self.rows, predictions, strict=True)
        ]

    def test_same_appearances_scored_in_any_order(self):
        rows = self.rows + [
            dict(self.rows[0], split="pilot_only", player_id="z", receiving_yards="")
        ]
        extra = dict(self.later[0], player_id="z", prediction=100)
        base, model = accuracy([extra, *reversed(self.later)], rows)
        self.assertEqual(base["mae_gain"], 0)
        self.assertEqual(model["n"], 3)
        self.assertEqual(model["mae"], 3)
        self.assertAlmostEqual(model["rmse"], math.sqrt(27))
        # With just one week per season, every resample reproduces all three players.
        for metric, gain in [("mae", 2), ("rmse", 5 - math.sqrt(27))]:
            for suffix in ("", "_lo", "_hi"):
                self.assertAlmostEqual(model[metric + "_gain" + suffix], gain)

    def test_week_resampling_can_reverse_the_result(self):
        self.rows[-1].update(season="2023", week="5")
        _, model = accuracy(self.later, self.rows)
        # Week 4 alone gains five yards, week 5 alone loses four.
        for metric in ("mae", "rmse"):
            self.assertEqual(model[metric + "_gain_lo"], -4)
            self.assertEqual(model[metric + "_gain_hi"], 5)

    def test_shared_draws_keep_identical_forecasts_tied(self):
        self.rows[-1].update(season="2023", week="5")
        self.later[0]["prediction"] = self.later[3]["prediction"] = 80
        self.later[4]["prediction"] = 15
        self.later[5]["prediction"] = 5
        _, model = accuracy(self.later, self.rows)
        for metric in ("mae", "rmse"):
            self.assertEqual(model[metric + "_gain_lo"], 0)
            self.assertEqual(model[metric + "_gain_hi"], 0)

    def test_incomplete_or_duplicate_predictions_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing forecast"):
            accuracy(self.later[:-1], self.rows)
        with self.assertRaisesRegex(ValueError, "Duplicate forecast"):
            accuracy(self.later + self.later[:1], self.rows)
