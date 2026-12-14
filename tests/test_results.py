"""Cross-check headline claims against the small tables shipped with the project."""

import csv
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class FindingsTest(unittest.TestCase):
    def test_changes_partition_the_comparisons(self):
        rows = [r for r in read("changes") if r["rule"] == "primary"]
        self.assertEqual({r["model"] for r in rows}, {"linear", "network", "season", "forest"})
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ("same", "bet_pass", "opposite")), 695)
        self.assertEqual(sum(int(r["bet_pass"]) for r in rows), 557)
        self.assertEqual(sum(int(r["opposite"]) for r in rows), 63)

    def test_compare_each_policy_to_its_own_forecast(self):
        rows = read("returns")
        direct = {r["model"]: float(r["roi_pct"]) for r in rows if r["rule"] == "direct"}
        policies = [r for r in rows if r["rule"] != "direct"]
        self.assertEqual((len(direct), len(policies)), (4, 16))
        self.assertEqual(sum(float(r["roi_pct"]) > direct[r["model"]] for r in policies), 14)
        for r in rows:
            self.assertEqual(int(r["bets"]) + int(r["passes"]), 695)
            self.assertLess(float(r["roi_pct"]), 0)
            self.assertAlmostEqual(
                float(r["roi_pct"]), 100 * float(r["net_units"]) / int(r["bets"])
            )
            self.assertAlmostEqual(
                float(r["roi_absence_loss_pct"]),
                100 * (float(r["net_units"]) - int(r["refunds"])) / int(r["bets"]),
            )

    def test_confidence_on_settled_bets(self):
        primary = [r for r in read("returns") if r["rule"] == "primary"]
        self.assertEqual(len(primary), 8)
        for row in primary:
            wins, losses = int(row["wins"]), int(row["losses"])
            self.assertAlmostEqual(float(row["win_rate"]), wins / (wins + losses))
            self.assertAlmostEqual(float(row["predicted_win_rate"]), 0.61, delta=0.01)
        rates = [round(100 * float(r["win_rate"])) for r in primary]
        self.assertEqual((min(rates), max(rates)), (48, 51))

    def test_expanded_models_show_clearer_gains_for_rmse(self):
        self.assertEqual(len(read("accuracy")), 10)
        for r in read("accuracy"):
            self.assertEqual(int(r["n"]), 3499)
            if r["configuration"] in ("X4", "X7"):
                self.assertLess(float(r["mae_gain_lo"]), 0)
                self.assertGreater(float(r["mae_gain_hi"]), 0)
                self.assertGreater(float(r["rmse_gain_lo"]), 0)

    def test_calibration_includes_passes_and_excludes_absences(self):
        groups = {}
        for r in read("calibration"):
            self.assertAlmostEqual(float(r["observed"]), int(r["overs"]) / int(r["n"]))
            groups.setdefault((r["model"], r["method"]), {})[r["bin"]] = r
        self.assertEqual(len(groups), 8)
        for group in groups.values():
            self.assertEqual(sum(int(group[b]["n"]) for b in ("low", "middle", "high")), 680)
            self.assertLess(float(group["high"]["observed"]), float(group["low"]["observed"]))
