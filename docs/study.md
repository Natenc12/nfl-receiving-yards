[Project](../README.md) · [Confidence experiment](confidence.md) · [Study inputs](data.md) · [Reproduction guide](reproduce.md)

# A forecast of 51 yards can still favor the under

*Nathan Carrillo, Andrew Lee, Josue Arias Ramirez and Bradley Harrington*

Khalil Shakir needed 50 receiving yards against Cincinnati for the over to win. Our linear regression predicted 50.91. Should we have expected him to clear the line?

Imagine replacing a 50-yard game in a receiver’s history with a 100-yard game. His average goes up. The number of times he reached 50 stays the same. Predicting a yardage total and predicting how often it will cross a threshold are different problems.

We worked through both, then simulated what would have happened if we acted on the estimates. We chose Shakir’s example after seeing the result.

[Predicting yards](#the-number-that-helped-most-was-already-a-good-forecast) · [Estimating probabilities](#three-decisions-from-one-forecast) · [Checking confidence](#did-higher-probabilities-mean-more-overs) · [Simulated returns](#every-strategy-lost-money)

## The number that helped most was already a good forecast

We scored 3,499 receiver appearances in the 2023–25 regular seasons. A receiver qualified if he had a target in each of his team’s previous three games that season. Incomplete passes counted. A player who appeared without a catch got zero yards.

Our first three inputs measured team scoring, receiver workload and opponent points allowed. All three models missed by about 26.6 yards on average. Simply using the receiver’s season average missed by **25.39 yards**.

Seeing those scores on the test seasons prompted us to add the season average as a fourth input, then the last three yard totals as well. Here is the mean absolute error in yards. Smaller is better.

| Forecast | Original three | Add season average | Add last three games |
|---|---:|---:|---:|
| Linear regression | 26.60 | 25.16 | 25.14 |
| Random forest | 26.56 | 25.18 | 25.14 |
| Neural network | 26.60 | 25.12 | 25.27 |

Adding the season average saved about 1.4 yards per prediction. **Beating the average itself was harder.** The largest gain with fixed settings was 0.27 yards. Its [paired 95% interval](../results/accuracy.csv) ran from −0.01 to +0.53 yards. All six expanded models had intervals that included zero. Large misses fell more consistently. The seven-input models reduced root mean squared error by about 0.6 yards.

**What we knew when we chose the inputs matters.** We trained through 2020 and picked the lowest [2021–22 validation error](../results/selection.csv) within each model family. Seven inputs won for all three. After refitting through 2022, the seven-input regression saved 0.25 yards per forecast, the forest 0.24 and the network 0.12, relative to the season average. The 0.27-yard gain above came from the four-input network, which validation did not select. Although earlier games chose among the options, seeing the test errors had influenced which options we tried. The expanded comparison is exploratory.

## Three decisions from one forecast

For Shakir’s Week 14 game in 2025, the line was 49.5 yards and both sides cost −110. A win would earn ten dollars for every eleven risked. Each side needed a win probability above **52.38%** for positive expected profit.

| Approach | Evidence | Decision |
|---|---|---|
| Follow the forecast | 50.91 yards exceeds the 49.5 line. | **Over** |
| Nearby outcomes | Of the 150 closest validation forecasts, 77 finished below the line (51.3%). | **Pass** |
| Errors in thirds | Replaying errors from the same forecast range put 436 of 754 totals below the line (57.8%). | **Under** |

**Nearby outcomes** uses the actual yardage after similar predictions. We chose 150 neighbors during development. [Trying 100 or 200](confidence.md#did-150-neighbors-drive-the-result) after the study left the main finding intact.

**Errors in thirds** sorts validation predictions into low, middle and high groups. Shakir’s prediction fell in the middle. If a receiver in that group gained ten yards less than predicted, we subtracted ten from 50.91. We repeated this for every miss and rounded to whole yards.

Both approaches use the same 2,264 validation appearances. They assume errors or outcomes from similar forecasts in 2021–22 still apply after refitting and several seasons of change. Shakir finished with 16 yards. A single example tells us how the methods differ, but it cannot tell us which to trust.

[Try a 12-game fictional example](../examples/one_forecast.ipynb) · [Inspect the decision code](../receiving_yards/decisions.py)

## Did higher probabilities mean more overs?

Our nominal 95% yardage intervals covered [94.4–96.0% of the 3,499 outcomes](../results/coverage.csv). For judging probabilities, we needed a different sample. Only 2025 had matched sportsbook lines.

| Sample | Count | What we used it for |
|---|---:|---|
| Eligible Wednesday forecasts in 2025 | 1,190 | Look for a Thursday offer before checking who played |
| Matched Thursday offers | 695 | Record decisions, including passes |
| Played with a matched offer | 680 | Score probabilities, including games where we passed |
| Absent with a matched offer | 15 | Test refunds and losses separately |

We grouped each method’s 680 estimates by the predicted chance of going over. The low group was below one third, and the high group was at least two thirds. Take the neural network with nearby outcomes. In the high group the average estimate was 72.6%. Only 27 of 63 went over.

![The network’s high group went over 42.9% of the time. Its low group went over 55.9% of the time, compared with an estimate of 28.9%.](../assets/calibration.png)

In [all eight comparisons](../results/calibration.csv), the high group went over less often than the low group. Each extreme group had only 26 to 91 appearances. All methods shared the same outcomes. We would need fresh games to assess whether the apparent reversal persists.

<details>
<summary>Compare the high and low groups for all eight methods</summary>

![Observed over rates were lower in the high group for every method. Each comparison uses a different grouping of the same 680 appearances.](../assets/all-forecasts.png)

</details>

**Follow-up after the team study.** The [confidence experiment](confidence.md) scores individual probabilities against a flat 50%, then tests how much the answer depends on the forecast’s strength, the week and the number of neighbors. It also recalculates interval coverage on these same 680 appearances. On that subset coverage was 94.4–96.2% and mean widths ranged from 123 to 135 yards. Across all 3,499 the widths were 114–124 yards. A separate [ranking check](confidence.md#could-the-models-rank-overs-above-unders) also found little separation between overs and unders.

## How often the method changed the bet

We matched Wednesday forecasts to Thursday bet365 offers. The **primary rule** picked the side with higher positive expected profit. A tie or two nonpositive estimates meant a pass. A **strict rule** required the chosen side’s probability to clear break-even by more than five percentage points.

With the primary rule, changing only the probability method changed [620 of 2,780 decisions](../results/changes.csv). In 557, one method sat out. In 63, the two picked opposite sides. Four forecasts on each of 695 offers gave us those 2,780 comparisons.

![The methods disagreed on 27.2% of regression decisions, 24.6% for the season average, 21.3% for the forest and 16.1% for the network. Most disagreements were a bet versus a pass.](../assets/decisions.png)

## Every strategy lost money

Four forecasts, two probability methods and two rules gave us 16 strategies. We saved their decisions before grading. Afterward we added a simpler benchmark that followed the forecast except on an exact tie.

Each cell is the [simulated return per dollar staked](../results/returns.csv), including stakes refunded for absences.

| Forecast | Direct | Nearby | Thirds | Nearby, strict | Thirds, strict |
|---|---:|---:|---:|---:|---:|
| Season average | −12.86% | −8.57% | −2.17% | −8.81% | −8.10% |
| Linear regression | −7.49% | −7.37% | −3.28% | −4.44% | −0.31% |
| Random forest | −7.49% | −6.25% | −8.97% | −2.86% | −7.89% |
| Neural network | −6.13% | −4.59% | −5.13% | −0.76% | −4.16% |

The primary rule picked bets with an estimated win rate around 61% on appearances. Actual win rates ranged from 48% to 51%. Because selection itself favors high estimates, we also scored all 680 appearances above.

Fourteen strategies lost less per dollar than following their own forecast directly. Both the games and the sides could change, so we cannot credit the improvement to passing alone.

The closest finish came from regression with errors in thirds and the strict rule. It won 177 bets and lost 162. The wins earned just under 161 units, leaving us **1.09 units down**. Resampling whole weeks gave a 95% interval of −8.71% to +8.24% for the return. That uncertainty matters more than the ranking.

## What else we tried

**Tuning the forest.** In a [separate experiment](../results/tuned/), the seven-input 500-tree forest had the lowest average error at 25.05 yards. Its gain over the season average was 0.34 yards, with a paired 95% interval of 0.04 to 0.64. It still lost under all five decision rules. This follow-up reused the same test seasons.

**Comparing the line.** On the 680 priced appearances, the [Thursday line](../results/market.csv) missed by 25.71 yards on average. The best original Wednesday forecast missed by 26.82. The extra day may matter. We do not know what information the sportsbook used.

**What would change our conclusion?** We found no evidence strong enough to justify betting. We simulated one book over 15 weeks after the season ended. Actual settlement of the 15 absences was unverified. Counting them as losses made every strategy worse.

With earlier lines, we could train a classifier to estimate the probability of going over directly. We would compare it with the prices available at the same time, choose its settings on earlier seasons and evaluate once on a new season.

## Research credits

Nathan Carrillo led the uncertainty study, decision rules and report integration. Andrew Lee developed the baselines and regressions. Josue Arias Ramirez designed the forest experiments and tuning search. Bradley Harrington proposed the project, developed the original data and built the neural network.

We used AI tools to help design experiments, prepare data, implement and run the analysis, draft and edit the paper, and check results. This edition presents the team’s research with a new Python implementation and a separate teaching example. Nathan’s follow-up examines the weekly probabilities, the ranking of overs and unders, and how results change with 100, 150 or 200 neighbors. These checks used the original outcomes after the team finished grading.

[Study inputs](data.md) · [Reproduction guide](reproduce.md) · [All results](../results/)
