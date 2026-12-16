"""Exercise the full handoff from validation predictions to scored outcomes."""

import unittest

from receiving_yards.evaluation import changes, coverage, evaluate
from receiving_yards.study import decisions, neighbor_scores, outcomes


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

    def test_fractional_yards_do_not_silently_match_an_integer_grade(self):
        row = dict(self.future[0], split="test", receiving_yards="80")
        offer = dict(self.offers[0], participation_status="played", receiving_yards="80")
        for value in ("80.9", 80.9):
            with self.subTest(value=value, source="model"), self.assertRaises(ValueError):
                outcomes([dict(row, receiving_yards=value)], [offer])
            with self.subTest(value=value, source="offer"), self.assertRaises(ValueError):
                outcomes([row], [dict(offer, receiving_yards=value)])

    def test_neighbor_sensitivity_uses_nested_samples_and_only_appearances(self):
        # The nearest 100 are overs. Every more distant outcome is an under.
        validation = [
            dict(self.validation[0], prediction=75 + i, actual=80 if i < 100 else 0)
            for i in reversed(range(210))
        ]
        ledger, _ = decisions(validation, self.future, self.offers)
        truth = {("game", "X", "played"): 80, ("game", "X", "sat"): None}
        rows = neighbor_scores(validation, ledger, truth)
        self.assertEqual([(r["k"], r["n"]) for r in rows], [(100, 1), (150, 1), (200, 1)])
        for row, loss in zip(rows, (0, 1 / 9, 1 / 4), strict=True):
            self.assertAlmostEqual(row["brier"], loss)
        row = next(r for r in ledger if r["method"] == "neighbors" and r["player_id"] == "played")
        row["p_over"] = 1
        with self.assertRaisesRegex(ValueError, "150"):
            neighbor_scores(validation, ledger, truth)

    def test_ranking_uses_all_pairs_with_half_credit_for_ties(self):
        from receiving_yards.confidence import resamples
        from receiving_yards.evaluation import week_pairs
        from receiving_yards.ranking import rank_table

        # Week one has a win, week two a tie. Cross-week pairs give a win and a loss.
        scores = [(4, 1, 0.8), (4, 0, 0.5), (5, 1, 0.3), (5, 0, 0.3), (5, None, 0.9)]
        ledger = [
            dict(self.future[0], player_id=i, week=w, method="neighbors", p_over=p, line_yards=0.5)
            for i, (w, y, p) in enumerate(scores)
        ]
        truth = {("game", "X", i): y for i, (w, y, p) in enumerate(scores)}
        counts = week_pairs(ledger, truth)
        (row,) = rank_table(counts, {4: (2, 1), 5: (2, 1)}, resamples(2))
        self.assertEqual((row["pairs"], row["higher"], row["ties"]), (4, 2, 1))
        self.assertEqual(row["auc"], 0.625)
        self.assertEqual((row["low"], row["high"]), (0.5, 1.0))
        self.assertEqual((row["same_week_pairs"], row["same_week_auc"]), (2, 0.75))

    def test_a_push_cannot_enter_binary_probability_scoring(self):
        from receiving_yards.evaluation import weekly

        ledger, ranges = decisions(self.validation, self.future, self.offers)
        ledger[0]["line_yards"] = 75
        truth = {("game", "X", "played"): 75, ("game", "X", "sat"): None}
        with self.assertRaisesRegex(ValueError, "half-yard"):
            weekly(ledger, truth, ranges)

    def test_price_benchmark_normalizes_both_sides_and_skips_absences(self):
        from receiving_yards.evaluation import prices

        offers = self.offers + [
            dict(self.offers[0], player_id="other", over_american="150", under_american="-200")
        ]
        truth = {("game", "X", "played"): 80, ("game", "X", "sat"): None, ("game", "X", "other"): 0}
        rows = {r["prices"]: r for r in prices(offers, truth)}
        self.assertEqual({k: v["n"] for k, v in rows.items()}, {"equal": 1, "different": 1})
        self.assertEqual(rows["equal"]["loss_sum"], 0.25)
        self.assertEqual(rows["different"]["loss_sum"], (3 / 8) ** 2)

    def test_changed_probability_cannot_be_graded_with_unchanged_counts(self):
        ledger, _ = decisions(self.validation, self.future, self.offers)
        ledger[0]["p_over"] = 0.125
        truth = {("game", "X", "played"): 80, ("game", "X", "sat"): None}
        with self.assertRaisesRegex(ValueError, "probability"):
            evaluate(ledger, truth)

    def test_later_outcome_cannot_join_the_reference_games(self):
        polluted = self.validation + [dict(self.validation[0], season="2023")]
        with self.assertRaisesRegex(ValueError, "reference forecasts"):
            decisions(polluted, self.future, self.offers)
