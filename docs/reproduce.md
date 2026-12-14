[← Project](../README.md) · [Research article](study.md) · [Input guide](data.md)

# Reproduce the analysis

Run commands from the repository root. There are two ways to use the project, depending on which data you have.

## With this repository alone

The [worked example](../examples/one_forecast.ipynb) and the two commands below use Python’s standard library. The example uses fictional observations. The tests read the real aggregate tables and verify the reported comparisons across models, including the count of 620 changed decisions. They cannot establish that the underlying game data were correct.

```sh
python3 -m receiving_yards demo
python3 -m unittest discover -s tests -p 'test_results.py'
```

To regenerate all three figures from the summary tables in a Python 3.12 virtual environment, run `python -m pip install -r requirements.txt` followed by `python tools/figures.py`. The notebook can be viewed on GitHub or run in a local Jupyter Python kernel with the repository present.

## With the two original CSVs

The [data guide](data.md) identifies the inputs, sources, preparation rules and checksums. The runner checks both files byte for byte. Without the prepared snapshots, you cannot rerun the historical experiment from the public sources alone. Upstream files can change, and the original preparation included manual checks on roster moves and absences.

The reference run used Python 3.12 on macOS. These commands create an isolated environment, run the tests on synthetic cases and aggregate evidence, then fit the models.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m receiving_yards study --data "/path/to/prepared-csvs" --out runs/replay --with-tuned
diff -r results runs/replay/results
```

Replace the quoted directory with the one containing the CSVs. Use a new output directory for each run. Omit `--with-tuned` to skip the separate forest follow-up and compare only the seven top-level CSVs.

A matching run prints `Matched 11,120 choices` and writes seven summaries. The follow-up adds three tables and checks 2,780 more choices. The saved summaries use eight decimal places. Minor numerical differences can occur across platforms. Inspect any difference before claiming reproduction.

## What the runner does

1. **Separate information by time.** [Projection](../receiving_yards/forecast.py) strips future yardage, participation and split labels. Sorting later rows by identity prevents input order from revealing which players appeared. The fitting step has no access to sportsbook quotes.
2. **Select the inputs.** Fit on 2013–20. Minimize unrounded 2021–22 mean absolute error within each model family. An exact tie favors fewer inputs. Refit through 2022 and predict the later games without updating model weights. Weekly histories still advance.
3. **Estimate uncertainty.** For each selected forecast, use its own 2,264 validation predictions. Nearby outcomes use the closest 150 by absolute distance. Errors within thirds use empirical one-third and two-thirds cutoffs, putting boundary ties in the higher group. Add each signed error to the new forecast and round to the nearest yard, with half ties rounded upward.
4. **Record decisions.** [Pricing](../receiving_yards/decisions.py) uses both quoted prices and exact fractions. For a one-unit stake, expected profit equals the chance of winning times net winnings, minus the chance of losing. The strict rule adds five percentage points to the break-even probability for the chosen side.
5. **Check and grade.** [The runner](../receiving_yards/study.py) saves predictions and decisions under the output directory, reads back the decisions and compares a SHA-256 digest of the keys, counts and choices to the study reference. Only then does it join outcomes. Each placed bet risks one unit. An absence refunds the stake in the primary analysis and costs one unit in the alternative.
6. **Quantify variation.** Draw 2,000 resamples of whole weeks with replacement and seed 42. Yardage comparisons resample weeks within each season, pairing the same weeks across models. Returns use the 15 weeks with quotes. The 2.5th and 97.5th percentiles give the reported intervals. They describe schedule variation with models already fitted. They do not account for trying many alternatives.

The main forest has 294 trees, depth at most four and at least 35 observations per leaf. The network standardizes inputs using training statistics and fits three hidden layers of 64, 32 and 16 units with early stopping. The [optional follow-up](../receiving_yards/tuned.py) refits three 500-tree forests using settings from Josue’s 50 trials per input set. It does not repeat the hyperparameter search.

For context on timing and calibration, see [Kapoor and Narayanan on data leakage](https://doi.org/10.1016/j.patter.2023.100804) and [Walsh and Joshi on choosing models for sports betting](https://doi.org/10.1016/j.mlwa.2024.100539). Their [2025 correction, Table 7](https://doi.org/10.1016/j.mlwa.2025.100627) reports negative average returns under both model-selection approaches in their NBA study.

## Reading the output

The forecast and decision files contain player-level records. Keep them in the ignored `runs/` directory. The [included results](../results/) contain only summary statistics.

| Table | How to read it |
|---|---|
| [Selection](../results/selection.csv) | Validation error in yards. S is the season average. X3, X4 and X7 refer to the three input sets. |
| [Accuracy](../results/accuracy.csv) | Test errors and paired gains over S in yards. A positive gain favors the model. |
| [Coverage](../results/coverage.csv) | Share of verified yard totals inside the nominal 95% range and average width in yards. Endpoints use nearest ranks. |
| [Changes](../results/changes.csv) | Pair the two probability methods for each model, rule and offer. The headline counts only primary decisions. |
| [Calibration](../results/calibration.csv) | Compare estimated with observed over rates. Low is below one third, high is at least two thirds. Brier loss is the mean squared probability error. |
| [Returns](../results/returns.csv) | Net units per 100 units staked, including refunded stakes in the denominator. Intervals assume refunds. Win rates exclude refunds and pushes. |
| [Market](../results/market.csv) | Post-study comparison of each Wednesday forecast with the Thursday line on 680 appearances. |
| [Tuned forest](../results/tuned/) | Separate selection, accuracy and returns using the saved forest settings. |
