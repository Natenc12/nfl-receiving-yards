[Project](../README.md) · [Team study](study.md) · [Confidence experiment](confidence.md) · [Study inputs](data.md)

# Reproduce the analysis

## With this repository alone

Run these from the repository root using Python 3.10 or newer. The public replay and the [worked example](../examples/one_forecast.ipynb) use only the standard library.

```sh
python3 -m receiving_yards score --weight 0.5 --details
python3 -m receiving_yards demo
python3 -m unittest discover -s tests -p 'test_confidence.py'
python3 -m unittest discover -s tests -p 'test_results.py'
```

**Score** reads the real weekly totals. Expect 680 appearances, 324 overs and 15 weeks. Each of the eight original scores should exceed 0.2500. Changing the weight affects the weighted Brier score only. All ranges and ranking scores describe the original estimates.

With `--details` the command also rebuilds coverage, mean interval widths and ranking scores. It regenerates the Brier and directional ranges from [weekly totals](../results/weekly.csv) and the AUC ranges from [week-pair counts](../results/week_pairs.csv). It checks the results against the saved scores.

**Demo** uses 12 fictional games. Run it again with `--line 44.5`. The third decision changes from under to over. The [notebook](../examples/one_forecast.ipynb) walks through the arithmetic.

The tests check the score formula against individual examples and reconcile the published tables. They cannot establish how the raw data were collected or reproduce the historical training without the two source files.

## With the modeling packages

The reference environment used Python 3.12 on macOS. Install the pinned packages to run all tests, including fitting real estimators on synthetic data, and regenerate the four figures.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tools/figures.py
```

## With the two original CSVs

The [data guide](data.md) identifies the two excluded files, their preparation rules and SHA-256 checksums. Public source files alone omit manual checks on transactions and absences. The runner stops if either prepared file differs from the original snapshot.

With the environment above active, replace the quoted path with the directory containing the two CSVs. Pick a new output directory for each run.

```sh
python -m receiving_yards study --data "/path/to/prepared-csvs" --out runs/replay --with-tuned
diff -r results runs/replay/results
```

A matching run prints `Matched 11,120 choices` and writes 12 top-level tables, seven from the team study and five from the probability follow-up. The tuned forest checks 2,780 additional choices and adds three tables under `tuned/`. Omit `--with-tuned` to skip the separate forest experiment and compare only the top-level CSVs. The summaries use eight decimal places. Investigate any difference before claiming a match.

**What Nathan verified locally.** The December 2026 replay matched both input hashes, reproduced the ten original CSVs byte for byte and matched forecasts, probabilities, outcomes and both actions on all 5,560 rows in the team’s grading file. Separate calculations from the archived grades and validation forecasts confirmed the five new tables, including all eight AUCs and their ranges using [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html).

The [team study](study.md#three-decisions-from-one-forecast) walks through one real offer. The downloadable results are aggregate tables. They cannot establish that the fitted models match the original grades on individual offers.

## What the runner does

1. **Separate information by time.** [Projection](../receiving_yards/forecast.py) strips future yardage, participation and split labels. Sorting later rows by identity prevents input order from revealing which players appeared. The fitting step has no access to sportsbook quotes.
2. **Select the inputs.** Fit on 2013–20. Minimize unrounded 2021–22 mean absolute error within each model family. An exact tie favors fewer inputs. Refit through 2022 and predict the later games without updating model weights. Weekly histories still advance.
3. **Estimate uncertainty.** For each selected forecast, use its own 2,264 validation predictions. Nearby outcomes use the closest 150 by absolute distance. Errors in thirds use empirical one-third and two-thirds cutoffs, putting boundary ties in the higher group. Add each signed error to the new forecast and round to the nearest yard, with half ties rounded upward.
4. **Record decisions.** [Pricing](../receiving_yards/decisions.py) uses both quoted prices and exact fractions. For a one-unit stake, expected profit equals the chance of winning times net winnings, minus the chance of losing. The strict rule adds five percentage points to the break-even probability for the chosen side.
5. **Check and grade.** [The runner](../receiving_yards/study.py) saves predictions and decisions under the output directory, reads back the decisions and compares a SHA-256 digest of the keys, counts and choices to the study reference. Only then does it join outcomes. The digest covers the main and strict actions. The direct benchmark was added after grading. Each placed bet risks one unit. An absence refunds the stake in the primary analysis and costs one unit in the alternative.
6. **Quantify variation.** Draw 2,000 resamples of whole weeks with replacement and seed 42. Yardage comparisons resample weeks within each season, pairing the same weeks across models. Returns use the 15 weeks with quotes. The 2.5th and 97.5th percentiles give the reported intervals. They describe schedule variation with models already fitted. They do not account for trying many alternatives.

The main forest has 294 trees, depth at most four and at least 35 observations per leaf. The network standardizes inputs on the fitting pool and fits three hidden layers of 64, 32 and 16 units. Its early stopping uses a random split within that pool. The later evaluation seasons stay outside fitting. The [optional follow-up](../receiving_yards/tuned.py) refits three 500-tree forests using settings from Josue’s 50 trials per input set. It does not repeat the hyperparameter search.

For context on timing and calibration, see [Kapoor and Narayanan on data leakage](https://doi.org/10.1016/j.patter.2023.100804) and [Walsh and Joshi on choosing models for sports betting](https://doi.org/10.1016/j.mlwa.2024.100539). Their [2025 correction, Table 7](https://doi.org/10.1016/j.mlwa.2025.100627) reports negative average returns under both model-selection approaches in their NBA study.

## Weekly totals

[weekly.csv](../results/weekly.csv) contains 15 weeks for each of eight methods. Use one method at a time. The grouping columns are `model`, `method` and `week`.

| Field | Meaning within one week and method |
|---|---|
| `n`, `overs` | Number of appearances and number above the line. Includes offers the rule declined and excludes absences. |
| `inside`, `width_sum` | Count within the nominal 95% interval, including endpoints, and sum of upper minus lower endpoints in yards. |
| `square_sum`, `signed_sum` | Sum of squared distances from 50%, and sum of signed distances in the direction of the outcome. See the [derivation](confidence.md#what-about-the-weights-in-between). |

Pool sums for a single method and divide by total appearances. Week sizes differ. The [scorer](../receiving_yards/confidence.py) checks the counts and original scores against [calibration.csv](../results/calibration.csv). The raw export also verifies that each method used all the same offers. Readers with only the summaries can verify matching counts, but cannot check individual identities.

## Reading the output

The forecast and decision files contain player-level records. Keep them in the ignored `runs/` directory. The [included results](../results/) contain only summary statistics. The weekly, ranking, week-pair, price and neighbor tables were added after the team study.

| Table | How to read it |
|---|---|
| [Selection](../results/selection.csv) | Validation error in yards. S is the season average. X3, X4 and X7 refer to the three input sets. |
| [Accuracy](../results/accuracy.csv) | Test errors and paired gains over S in yards. A positive gain favors the model. |
| [Coverage](../results/coverage.csv) | Share of the 3,499 verified yard totals inside the nominal 95% range and average width in yards. Endpoints use nearest ranks. |
| [Changes](../results/changes.csv) | Pair the two probability methods for each model, rule and offer. The headline counts only primary decisions. |
| [Calibration](../results/calibration.csv) | Compare estimated with observed over rates. Low is below one third, high is at least two thirds. Brier loss is the mean squared probability error. |
| [Returns](../results/returns.csv) | Net units per 100 units staked, including refunded stakes in the denominator. Intervals assume refunds. Win rates exclude refunds and pushes. |
| [Market](../results/market.csv) | Post-study comparison of each Wednesday forecast with the Thursday line on 680 appearances. |
| [Weekly](../results/weekly.csv) | Rebuild probability scores and uncertainty on the 680 priced appearances. The original coverage table uses all 3,499 appearances. |
| [Ranking](../results/ranking.csv) | Pair each over with each under. Divide `higher` plus half of `ties` by `pairs` for AUC. Low and high use the same 2,000 whole-week draws as the Brier analysis. |
| [Week pairs](../results/week_pairs.csv) | For each method, cross the 15 over weeks with the 15 under weeks. Each row counts pairs, correct rankings and ties. Matching the two week numbers restricts the comparison to the same week. |
| [Prices](../results/prices.csv) | Split equal and different prices across the season. Divide the combined `loss_sum` by appearances for the [price benchmark](confidence.md#two-benchmarks). |
| [Neighbors](../results/neighbors.csv) | Recompute the nearby method with 100, 150 and 200 forecasts. Lower Brier loss is better. |
| [Tuned forest](../results/tuned/) | Separate selection, accuracy and returns using the saved forest settings. |
