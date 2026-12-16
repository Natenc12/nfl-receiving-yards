# NFL receiving yards

**We tested eight ways to estimate the chance that a receiver would beat his yardage line. On the same 680 appearances, a constant 50% scored better than all eight.**

If a sportsbook sets the line at 49.5 yards, the receiver needs at least 50 for the over to win. We compared Wednesday forecasts with Thursday lines at bet365 in Weeks 4–18 of 2025.

On those 680 appearances, our 95% prediction intervals covered **94.4–96.2%** of the actual totals. They also averaged **123–135 yards wide**. A range that wide can include both 16 and 100 yards while telling us little about the chance of reaching 50.

[Team study](docs/study.md) · [Probability checks](docs/confidence.md) · [What you can rerun](docs/reproduce.md) · [Tables](results/)

## How the probabilities scored

We used a season average, linear regression, a random forest and a neural network. We turned each forecast into a probability using [similar past forecasts or past errors](docs/study.md#three-decisions-from-one-forecast).

The **Brier score** averages the squared difference between the predicted probability and the outcome, coded 1 for an over and 0 for an under. Lower is better.

A 50% forecast scores **0.2500** either way. Our scores were **0.2640–0.2699**, or 5.6–8.0% worse. Using the [relative prices](docs/confidence.md#two-benchmarks) scored 0.2499. The prices were identical on 661 of 680 scored appearances.

![All eight Brier scores and their week-resampled ranges exceed 0.2500. On the same 680 appearances, the 95% intervals cover 94.4–96.2% of actual yard totals.](assets/confidence.png)

The [Thursday line](results/market.csv) missed by 25.71 yards on average. Our closest Wednesday forecast, linear regression, missed by 26.82. The line could reflect an extra day of news.

## Could we fix this by being less confident?

I’m Nathan Carrillo. On a [team of four](docs/study.md#research-credits), I led the uncertainty analysis, designed the decision rules and integrated the final report. After the study, I ran two checks.

- **Shrink the estimates.** Turning 70% into 60% and 30% into 40% improved all eight scores. On the full sample, [going all the way to 50%](docs/confidence.md#what-about-the-weights-in-between) did best.
- **Check the ranking.** Did the forecasts give higher chances to receivers who actually went over? [Ranking scores](docs/confidence.md#could-the-models-rank-overs-above-unders) ranged from 0.462 to 0.503, where 0.500 is chance. Seven fell below 0.500. All eight methods used the same 15 weeks.

Replay the scores from [weekly totals](results/weekly.csv) with Python 3.10 or newer. No extra packages are needed.

```sh
python3 -m receiving_yards score --weight 0.5
```

Use `--weight 1` for the original probabilities, `--weight 0` for a flat 50%, or `--details` for coverage and rankings. Refitting requires [two excluded input files](docs/data.md).

## Inside the team study

- **Predicting yards** · Across 3,499 appearances in 2023–25, the season average missed by 25.39 yards. The three models selected on earlier seasons saved [0.12–0.25 yards per forecast](docs/study.md#the-number-that-helped-most-was-already-a-good-forecast). All three intervals for the gain included zero.
- **Choosing an action** · Changing only the probability method changed [620 of 2,780 decisions](docs/study.md#how-often-the-method-changed-the-bet) on 695 offers. [Try one forecast three ways](examples/one_forecast.ipynb).
- **Scoring the simulation** · We excluded 15 absences from probability scoring and refunded them in the main simulation. [All 16 strategies lost money in simulation](docs/study.md#every-strategy-lost-money). No live bets were placed.
