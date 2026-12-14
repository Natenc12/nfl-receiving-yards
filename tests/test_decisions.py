import unittest
from fractions import Fraction

from receiving_yards.decisions import History, Offer, decide, direct
from receiving_yards.demo import EXAMPLE
from receiving_yards.evaluation import changes, settle
from receiving_yards.study import fingerprint


class DecisionsTest(unittest.TestCase):
    def setUp(self):
        self.offer = Offer(49.5, -110, -110)

    def test_demo_hand_calculation(self):
        samples = History(EXAMPLE).samples(51, k=4)
        self.assertEqual(samples["neighbors"], [44, 64, 53, 28])
        self.assertEqual(samples["thirds"], [36, 45, 63, 47])
        self.assertEqual(direct(51, 49.5), "over")
        self.assertEqual(decide(samples["neighbors"], self.offer)["primary"], "pass")
        self.assertEqual(decide(samples["thirds"], self.offer)["primary"], "under")
        self.assertEqual(decide(samples["thirds"], Offer(44.5, -110, -110))["primary"], "over")

    def test_distance_ties_keep_historical_order(self):
        history = History([(52, 18), (48, 60), (91, 100)])
        self.assertEqual(history.samples(50, k=1)["neighbors"], [18])
        with self.assertRaises(ValueError):
            history.samples(50)

    def test_direct_uses_full_precision(self):
        self.assertEqual(direct(49.50001, 49.5), "over")
        self.assertEqual(direct(49.49999, 49.5), "under")
        self.assertEqual(direct(49.5, 49.5), "pass")

    def test_no_bet_at_break_even_or_equal_expected_values(self):
        self.assertEqual(decide([50] * 11 + [0] * 10, self.offer)["primary"], "pass")
        self.assertEqual(decide([0, 50], Offer(49.5, 105, 105))["primary"], "pass")

    def test_strict_margin_is_exclusive(self):
        even = Offer(49.5, 100, 100)
        result = decide([50] * 11 + [5] * 9, even)
        self.assertEqual((result["primary"], result["strict"]), ("over", "pass"))
        self.assertEqual(decide([50] * 12 + [5] * 8, even)["strict"], "over")

    def test_asymmetric_prices_can_change_the_choice(self):
        yards = [0] * 51 + [60] * 49
        self.assertEqual(decide(yards, Offer(49.5, 120, -150))["primary"], "over")

    def test_invalid_or_ambiguous_inputs(self):
        for line, price in [(50, 100), (49.5, 90), (float("nan"), -110)]:
            with self.assertRaises(ValueError):
                Offer(line, price, -110)
        for sample in ([], [49.5], [float("nan")]):
            with self.assertRaises(ValueError):
                decide(sample, self.offer)

    def test_grading_distinguishes_absence_from_zero_yards(self):
        self.assertEqual(settle("under", self.offer, 0), ("win", Fraction(10, 11)))
        self.assertEqual(settle("under", self.offer, None), ("refund", 0))
        self.assertEqual(settle("over", self.offer, 0), ("loss", -1))
        self.assertEqual(settle("pass", self.offer, 60), ("pass", 0))
        self.assertEqual(settle("over", Offer(49.5, 125, -140), 50), ("win", Fraction(5, 4)))

    def test_pair_by_offer_and_keep_inputs_fixed(self):
        base = {
            "model": "linear",
            "configuration": "X7",
            "game_id": "g",
            "player_id": "p",
            "team": "A",
            "prediction": 51,
            "line_yards": 49.5,
            "over_american": -110,
            "under_american": -110,
            "n": 4,
            "over_count": 2,
            "primary": "pass",
            "strict": "pass",
            "method": "neighbors",
        }
        other = dict(base, method="thirds", primary="under", strict="under", over_count=1)
        self.assertEqual(changes([base, other])[0]["bet_pass"], 1)
        self.assertEqual(fingerprint([base, other]), fingerprint([other, base]))
        self.assertNotEqual(fingerprint([base]), fingerprint([dict(base, primary="over")]))
        for broken in ([base], [base, base], [base, dict(other, prediction=50)]):
            with self.assertRaises(ValueError):
                changes(broken)


if __name__ == "__main__":
    unittest.main()
