# Would less confidence have helped?

*Nathan Carrillo · Follow-up to the team study*

[Project](../README.md) · [Original study](study.md) · [Weekly evidence](../results/weekly.csv) · [Scoring code](../receiving_yards/confidence.py)

Take a forecast of a 70% chance of going over. Move it halfway to 50% and it becomes 60%. A 30% forecast becomes 40%. Each still favors its original side.

**Every method improved when I did this, but all eight still scored worse than a constant 50%.** I ran this check after seeing the season’s results. It measures how the original forecasts behaved with less confidence. A fresh season would be needed to test a correction.

## One sample, two questions

The team matched 695 bet365 offers in Weeks 4–18 of 2025. Removing 15 receivers who did not play left **680 appearances**, including offers on which the rule chose to sit out. The receiver gained more than the line on 324 of them. Every method faced the same outcomes.

For example, take the neural network and its 150 nearest historical forecasts.

- **Did the yardage interval cover the result?** Yes on 652 of 680 appearances (95.9%). These intervals averaged about 130 yards wide.
- **Did high probabilities translate into frequent overs?** Among 63 appearances assigned at least a two-thirds chance, the average estimate was 72.6%. Only 27 went over (42.9%).

That second check describes one group. For the full comparison, I scored every individual probability before averaging. The [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) is the mean of `(probability − outcome)²`, where the outcome is 1 for an over and 0 otherwise. Smaller is better. The score reflects both [calibration and the ability to distinguish outcomes](https://scikit-learn.org/stable/modules/calibration.html). It cannot tell us by itself which went wrong.

## Two benchmarks

**Always say 50%.** This scores 0.2500 on every appearance, regardless of the result. A constant 47.6% (324 of 680) would have scored 0.2494. Choosing that number would use the very outcomes we want to predict.

**Use the prices.** On [661 of 680 scored appearances](../results/prices.csv) both sides cost the same. For each offer I divided the over’s break-even probability by the sum for both sides. Equal prices give 50%. This proportional adjustment for the book’s margin scored **0.249864** overall. Only 19 offers could contribute to the small difference from 0.2500. The adjustment is one way to remove the margin. The actual chances remain unknown.

Every probability estimates the chance of beating Thursday’s line. The yardage forecasts used information through Tuesday night. The prices could reflect later news.

## Score the same forecasts at half strength

The two methods use [similar past predictions or errors in the same third](study.md#three-decisions-from-one-forecast). Each row uses all 680 outcomes. The range shows the middle 95% of resampled scores at **original** strength.

| Yardage forecast | Probability method | Original | Resampled range | Half strength |
|---|---|---:|---:|---:|
| Season average | Nearby outcomes | 0.2699 | 0.2621–0.2786 | 0.2562 |
| Season average | Errors in thirds | 0.2680 | 0.2603–0.2763 | 0.2551 |
| Linear regression | Nearby outcomes | 0.2671 | 0.2587–0.2763 | 0.2550 |
| Linear regression | Errors in thirds | 0.2643 | 0.2560–0.2735 | 0.2537 |
| Random forest | Nearby outcomes | 0.2656 | 0.2604–0.2720 | 0.2542 |
| Random forest | Errors in thirds | 0.2686 | 0.2620–0.2759 | 0.2556 |
| Neural network | Nearby outcomes | 0.2640 | 0.2569–0.2719 | 0.2536 |
| Neural network | Errors in thirds | 0.2657 | 0.2590–0.2727 | 0.2546 |

Run `python3 -m receiving_yards score --weight 0.5 --details` from the repository root. Try any weight from 0 to 1. The command also checks that every original score matches [the team’s summary](../results/calibration.csv) to the precision of the saved tables.

## Could the models rank overs above unders?

Pick one receiver appearance that went over and one that went under. Did the model give the first a higher probability of going over? [ROC AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc) measures how often it gets that order right, with half credit for ties. Chance scores 0.5. Any positive weight preserves the order. At zero all predictions tie and AUC is 0.5. The reported rankings use the original estimates.

Seven AUCs fell below 0.5. The highest was **0.5034**. In the neural network’s nearby method, 57,120 pairs were in the right order and 1,897 tied. That gives `(57,120 + 1,897 / 2) / (324 × 356)`. The 115,344 pairs reuse the same 680 appearances.

| Forecast | Nearby outcomes | Errors in thirds |
|---|---:|---:|
| Season average | 0.4624 | 0.4714 |
| Linear regression | 0.4792 | 0.4931 |
| Random forest | 0.4892 | 0.4745 |
| Neural network | 0.5034 | 0.4908 |

This comparison includes pairs from different weeks. Did changes from week to week mask better rankings within a week? Using just the **8,006 same-week pairs**, AUC ranged from 0.4675 to 0.5093. You can [inspect the pair counts](../results/week_pairs.csv) for each combination of weeks.

Seven of the [eight whole-week resampling ranges](../results/ranking.csv) included 0.5. The remaining one, season average with nearby outcomes, was below it (0.4372–0.4879). These comparisons share one sample. Picking the worst result afterward and reversing it would need a fresh test.

The practical lesson is to check ranking before trying to fix the scale of a probability. A model can improve its Brier score by becoming less confident while staying just as poor at telling the outcomes apart.

## What about the weights in between?

Let `d = p − 0.5` be the original forecast’s distance from 50%, keeping the sign. A weight `w` changes the probability to `0.5 + w × d`. For a binary outcome `y`, expanding the squared error gives

```text
Q = mean(d²)
D = mean((2y − 1) × d)
Brier(w) = 0.25 + w² × Q − w × D
```

Moving away from 50% always costs something in the squared term **Q**. You earn it back through **D** when your predictions lean toward the right outcome. For example, a 70% prediction has a distance of 0.20. At full strength its squared term costs 0.04. If the receiver goes over, the score is 0.25 + 0.04 − 0.20 = 0.09. Otherwise it is 0.49.

Across all 15 weeks **Q was positive and D was slightly negative for every method**. For any positive weight both terms therefore added to the 0.25 benchmark. This covers every weight in the interval, including values between the ones in the table. It applies to a single multiplier shared by all appearances for a given method. It says nothing about fitting a different intercept, a nonlinear calibration curve or a new classifier.

<details>
<summary>Rebuild one row by hand from the weekly sums</summary>

Filter [weekly.csv](../results/weekly.csv) to `linear` and `thirds`. Sum the 15 rows before dividing by the number of appearances. Weeks varied from 23 to 60 appearances.

| Column | Total |
|---|---:|
| `n` | 680 |
| `square_sum` | 9.20045495 |
| `signed_sum` | −0.49234986 |

At full strength the score is `0.25 + (9.20045495 + 0.49234986) / 680 = 0.264254`. At half strength it is `0.25 + (0.25 × 9.20045495 + 0.5 × 0.49234986) / 680 = 0.253745`. Small differences in the last decimal come from rounding.

</details>

## How much does one week matter?

For each method I dropped one week at a time and found the best weight on the remaining 14. The minimum is at `D / (2Q)`, restricted to the interval from 0 to 1.

The best weight stayed at zero in **110 of 120 refits**. The other ten came from three methods. The largest weight was **0.0489** for regression with errors in thirds after dropping Week 12. That turns 70% into about 51%. It scored 0.249968 on the 641 appearances used to choose the weight. This measures sensitivity to leaving a week out. The omitted week did not contribute to that score.

I also drew 15 whole weeks with replacement 2,000 times, using the same draws for every method. For AUC I recomputed the ranking across all appearances in each draw, including comparisons between weeks. The [replay](../receiving_yards/confidence.py) pools appearances within each draw and takes the 2.5th and 97.5th percentiles. It uses Python’s `random.Random(42)`. The original return analysis used a different generator.

Every full-strength score range was above 0.25. Every range for **D** included zero. For example, the forest with nearby outcomes scored 0.0156 worse than a flat 50%. Distance from 50% accounted for 0.0144 of that gap and direction for 0.0012. We have stronger evidence that the probabilities were too extreme than that they consistently pointed the wrong way.

Treat these ranges as approximate. There are only 15 weeks. The weeks share players, all methods reuse the same offers, and resampling holds the fitted models fixed. These ranges cannot measure how another season would turn out.

## Did 150 neighbors drive the result?

I reran the [nearby outcomes calculation](../results/neighbors.csv) with the same fitted predictions, outcomes and lines. Only the number of nearby validation forecasts changed.

| Forecast | 100 neighbors | Original 150 | 200 neighbors |
|---|---:|---:|---:|
| Season average | 0.2700 | 0.2699 | 0.2678 |
| Linear regression | 0.2678 | 0.2671 | 0.2674 |
| Random forest | 0.2680 | 0.2656 | 0.2661 |
| Neural network | 0.2639 | 0.2640 | 0.2635 |

None beat 0.2500 here. This was a sensitivity check after grading. The team’s original choice stayed at 150.

[How to reproduce the results](reproduce.md) · [Back to the original study](study.md#did-higher-probabilities-mean-more-overs)
