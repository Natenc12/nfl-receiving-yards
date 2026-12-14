[← Project](../README.md) · [Study inputs](data.md) · [Reproduce the analysis](reproduce.md)

# A forecast of 51 yards can still favor the under

*Nathan Carrillo, Andrew Lee, Josue Arias Ramirez and Bradley Harrington*

Khalil Shakir needed 50 receiving yards for the over to win against Cincinnati. Our linear regression model predicted 50.91. It looked like a close call.

Now imagine that one of Shakir’s past 50-yard games had been a 100-yard game. It would pull his average up. For someone betting over 49.5, the payout on those two games would be identical.

That difference shaped our experiment. First we measured how closely we could predict a receiver’s yardage. Then we asked how often he would cross a particular line, and whether that chance was worth the price.

## The number that helped most was already a good forecast

We scored 3,499 receiver appearances across the 2023–25 NFL regular seasons. To qualify, a receiver needed a pass thrown his way in each of his team’s last three games. An incomplete pass counted. If he played in the next game but caught nothing, we kept the zero.

Our first three inputs described team scoring, the receiver’s workload and the opposing defense. All three models missed by about 26.6 yards on average. Simply using the receiver’s season average missed by **25.39 yards**.

Seeing the 2023–25 results for the first three inputs prompted us to expand the comparison. We added the season average as a fourth input, then included the last three yard totals. Each cell below is the mean absolute error in yards. Smaller is better.

| Forecast | Original three | Add season average | Add last three games |
|---|---:|---:|---:|
| Linear regression | 26.60 | 25.16 | 25.14 |
| Random forest | 26.56 | 25.18 | 25.14 |
| Neural network | 26.60 | 25.12 | 25.27 |

Adding the season average saved about 1.4 yards per prediction. **Beating the average itself was harder.** With settings held fixed, the largest gain was 0.27 yards. A [paired 95% interval](../results/accuracy.csv) for that gain ran from −0.01 to +0.53 yards. All six expanded models had intervals that included zero. The seven-input models did more clearly reduce large misses, improving root mean squared error by about 0.6 yards.

Once we had the three input sets, we used **earlier games** to pick one per model family for betting. We trained through 2020 and picked the lowest average miss within each model family in [2021–22](../results/selection.csv). Seven inputs won for all three. We then refit through 2022. Choosing the four-input network because it looked best in the table above would have let the test results influence the choice.

## Three decisions from one forecast

For Shakir’s Week 14 game in 2025, both sides were priced at −110. A win would earn ten dollars for every eleven risked. We needed to win more than **52.38%** of the time to expect a profit.

| Approach | What the model’s history told us | Decision |
|---|---|---|
| Follow the forecast | 50.91 yards exceeds the 49.5 line. | **Over** |
| Nearby outcomes | Of the 150 earlier games with the closest forecasts, 77 finished below the line. That gave the under 51.3%. | **Pass** |
| Errors within thirds | Replaying earlier misses from the same forecast range put 436 of 754 possible totals below the line. That gave the under 57.8%. | **Under** |

The two probability estimates use the same 2021–22 games differently. The first takes what receivers actually gained after similar forecasts. We chose 150 neighbors because increasing the sample from 100 to 200 barely changed probability error in development, while bringing in less similar games.

The second sorts past predictions into low, middle and high thirds. Shakir’s forecast landed in the middle. When a past receiver gained ten yards less than predicted, we subtracted ten from 50.91. We repeated that calculation for every miss in the middle third and rounded each result to whole yards.

Both approaches assume earlier receivers can tell us something about this particular game. Shakir finished with 16 yards. We picked the example knowing that outcome. The more useful test was what happened across the whole sample.

## How often the method changed the bet

We reconstructed 695 Thursday offers from bet365 and matched them to forecasts using information available through Tuesday night. For each offer we had the three trained models and the season average. The **primary rule** chose the side with the higher positive expected return, passing if neither side qualified or they tied.

Changing only the probability method changed [620 of 2,780 decisions](../results/changes.csv). In 557, one method would sit out. In 63, the two would pick opposite sides. The four forecasts share the same offers, so those comparisons represent 695 opportunities.

We also tried a **strict rule** that kept the chosen side only when its probability cleared break-even by more than five percentage points. This was a sensitivity check. A five-point cushion cannot guarantee that an estimate is accurate.

## Every strategy lost money

Four forecasts, two probability methods and two rules gave us 16 strategies. We saved their decisions before grading them. Afterward we calculated a simpler benchmark that always followed the forecast except on an exact tie.

**Hypothetical return per dollar staked**, including refunds for absences

| Forecast | Direct | Nearby | Thirds | Nearby, strict | Thirds, strict |
|---|---:|---:|---:|---:|---:|
| Season average | −12.86% | −8.57% | −2.17% | −8.81% | −8.10% |
| Linear regression | −7.49% | −7.37% | −3.28% | −4.44% | −0.31% |
| Random forest | −7.49% | −6.25% | −8.97% | −2.86% | −7.89% |
| Neural network | −6.13% | −4.59% | −5.13% | −0.76% | −4.16% |

Fourteen strategies lost less per dollar than following the same forecast directly. Both the games selected and the sides chosen could change, so we cannot credit the improvement to passing alone.

The closest finish came from regression with errors within thirds and the strict rule. It won 177 bets and lost 162. The wins earned just under 161 units, leaving us **1.09 units down**. Resampling whole weeks gave a [95% interval of −8.71% to +8.24%](../results/returns.csv) for its return. A ranking based on 15 weeks is fragile.

## Confidence was the weak point

Our [95% yardage ranges](../results/coverage.csv) contained the actual result about as often as intended. But they averaged 114 to 124 yards wide. A range that contains both 16 and 100 yards offers little guidance about which side of 49.5 will win.

For each method, we grouped all 680 offers where the receiver played by the estimated chance of going over. We included the games we passed on. A low estimate was below one third. A high estimate was at least two thirds. With the neural network and nearby outcomes, we expected the high group to go over about 73% of the time. Only 27 of 63 did.

![Across all four forecasts and both probability methods the high group went over less often than the low group. Each analysis covers the same 680 appearances.](../assets/all-forecasts.png)

In [all eight comparisons](../results/calibration.csv), the high group went over less often than the low group. The small groups at the extremes make the size of the reversal uncertain. Among the bets our primary rule selected, we expected to win about 61% of the time. We won 48% to 51%.

## What would change our conclusion?

In a [separate experiment](../results/tuned/), we tuned a 500-tree forest for each input set. Its seven-input version missed by 25.05 yards, the lowest average error in the wider study. Its gain over the season average was 0.34 yards, with a paired 95% interval from 0.04 to 0.64. It still lost under all five ways of acting on the forecast. In a second follow-up, the [Thursday line](../results/market.csv) itself averaged 25.71 yards of error on the 680 priced appearances. The best of our original Wednesday forecasts missed by 26.82. We recorded the line a day after our forecast cutoff. We do not know what information the sportsbook used.

We found **no evidence strong enough to justify betting**. These results cover one book and 15 weeks. Actual settlement of the 15 absences was unverified. Counting them as losses made every strategy worse. We ran the simulation after the season ended. Saving the decisions before grading kept the scoring step separate, but a live test on a new season would be stronger evidence.

With more historical lines, we would train a classifier to estimate the chance of going over directly. We would check whether a forecast of 60% actually comes true about six times in ten on a new season, using prices available at the same time as the forecasts.

## Research credits

Nathan Carrillo led the uncertainty study, decision rules and report integration. Andrew Lee developed the baselines and regressions. Josue Arias Ramirez designed the forest experiments and tuning search. Bradley Harrington proposed the project, developed the original data and built the neural network.

We used AI tools to help design experiments, prepare data, implement and run the analysis, draft and edit the paper, and check results. This edition presents the team’s research with a new Python implementation and a separate teaching example.

[Data sources and eligibility](data.md) · [Methods and reproduction](reproduce.md) · [All results](../results/)
