"""Exercise the full handoff from validation predictions to scored outcomes."""

import unittest

from receiving_yards.evaluation import changes, coverage, evaluate
from receiving_yards.study import decisions, outcomes


class PipelineTest(unittest.TestCase):
    def setUp(self):
        common = {"model": "linear", "configuration": "X7", "selected": 1}
        self.validation = [
            dict(common, season="2021", prediction=i, actual=i + 5) for i in range(150)
        ]
        self.future = [
            dict(
                common,
                season="2025",
                week="4",
                game_id="game",
                player_id=p,
                team="X",
                prediction=75,
            )
            for p in ("played", "sat")
        ]
        self.offers = [
            {
                "game_id": "game",
                "player_id": p,
                "team": "X",
                "line_yards": "74.5",
                "over_american": "-110",
                "under_american": "-110",
            }
            for p in ("played", "sat")
        ]

    def test_freeze_then_grade(self):
        ledger, ranges = decisions(self.validation, self.future, self.offers)
        self.assertEqual(len(ledger), 4)
        self.assertEqual(changes(ledger)[0]["offers"], 2)
        self.assertTrue(all("actual" not in r and "participation_status" not in r for r in ledger))
        # Sorted validation outcomes span 5 to 154. The interval uses ranks 4 and 147.
        self.assertEqual(ranges["linear", "neighbors"]["game", "X", "played"], (8, 151))
        rows = [
            dict(self.future[0], split="test", receiving_yards="80"),
            dict(self.future[1], split="pilot_only", receiving_yards=""),
        ]
        observed = [
            dict(self.offers[0], participation_status="played", receiving_yards="80"),
            dict(self.offers[1], participation_status="did_not_play", receiving_yards=""),
        ]
        returns, calibration, market = evaluate(ledger, outcomes(rows, observed))
        direct = next(r for r in returns if r["rule"] == "direct")
        self.assertEqual((direct["bets"], direct["wins"], direct["refunds"]), (2, 1, 1))
        self.assertAlmostEqual(direct["roi_pct"], 100 * 10 / 11 / 2)
        self.assertAlmostEqual(direct["roi_absence_loss_pct"], 100 * (10 / 11 - 1) / 2)
        self.assertEqual([r["n"] for r in calibration if r["bin"] == "all"], [1, 1])
        self.assertEqual([r["n"] for r in coverage(ranges, rows)], [1, 1])
        self.assertEqual(market[0]["n"], 1)
        with self.assertRaisesRegex(ValueError, "Yardage mismatch"):
            outcomes(rows, [dict(observed[0], receiving_yards="0")])

    def test_later_outcome_cannot_join_the_reference_games(self):
        polluted = self.validation + [dict(self.validation[0], season="2023")]
        with self.assertRaisesRegex(ValueError, "reference forecasts"):
            decisions(polluted, self.future, self.offers)
