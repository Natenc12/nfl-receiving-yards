# One Forecast, Three Decisions

**NFL receiving yards** · [Read the study](docs/study.md) · [Try the example](examples/one_forecast.ipynb) · [Inspect the results](results/)

Our linear regression model predicted **50.9 receiving yards** for Khalil Shakir in Week 14 of 2025. The sportsbook set the line at **49.5**. At the price offered, either side needed to win more than 52.38% of the time to be profitable.

| How we used the forecast | What we saw | Decision |
|---|---|---|
| Follow the forecast directly | 50.9 is above the line | **Over** |
| Look at 150 similar forecasts | 51.3% finished under | **Pass** |
| Replay past errors in the same forecast range | 57.8% landed under | **Under** |

Shakir finished with 16 yards. We picked that example in hindsight. The harder question was whether we could trust those probabilities across a season.

## Where our confidence went wrong

We simulated bets on 695 offers from bet365 over 15 weeks in 2025. Our main rule picked the side with the higher expected profit and passed if neither side looked profitable. On bets where the receiver played, we expected to win **about 61%** of the time. Actual win rates ranged from **48% to 51%**.

Then we included the games we passed on. Across [four forecasts and two probability methods](docs/study.md#confidence-was-the-weak-point), the receivers we rated most likely to go over the line did so **less often** than those we rated least likely.

![For the neural network with nearby outcomes, the high group went over 42.9% of the time against a 72.6% estimate. The low group went over 55.9% of the time against a 28.9% estimate.](assets/calibration.png)

The groups at either extreme were small. We’d need another season to see if the pattern holds. In this simulation, [all 16 strategies lost money](results/returns.csv), even with refunds for absent receivers.

## How much the method mattered

We tested each receiver’s season average, linear regression, a random forest and a neural network on the same 695 offers. For each forecast we held the line, prices and decision rule fixed. Only the way we estimated the probability changed.

The two methods disagreed on [620 of 2,780 decisions](results/changes.csv). In **557** cases, one method would bet and the other would pass. Only **63** switched sides.

![Each bar shows the full 695 offers. Changing the probability method changed 27.2% of decisions for regression, 24.6% for the season average, 21.3% for the forest and 16.1% for the network.](assets/decisions.png)

## My role

I’m Nathan Carrillo. I led the uncertainty and betting analysis and coordinated the paper. I chose the two probability methods, the sample of 150 similar forecasts and the rules for acting on a prediction. After we scored the bets, I asked how those rules compared with simply following the forecast. The [study](docs/study.md#every-strategy-lost-money) shows that comparison.

Andrew Lee developed the baselines and regression, Josue Arias Ramirez led the forest experiments, and Bradley Harrington proposed the project, developed the original data and built the neural network. [Research credits and tools](docs/study.md#research-credits)

## Try it locally

With Python 3.10 or newer, run these from the repository root. No extra packages are needed.

```sh
python3 -m receiving_yards demo
python3 -m receiving_yards demo --line 44.5
```

The [notebook](examples/one_forecast.ipynb) walks through 12 fictional games using the [study’s decision code](receiving_yards/decisions.py). Lowering the line changes the last decision from **under** to **over**.

| Line | Forecast alone | Nearby outcomes | Errors within thirds |
|---:|---|---|---|
| 49.5 | Over | Pass | Under |
| 44.5 | Over | Pass | Over |

The [headline checks](tests/test_results.py) run on the included tables and need no private data. The two original player and sportsbook files are excluded. [Data sources](docs/data.md) and [reproduction steps](docs/reproduce.md) document the full historical run.
