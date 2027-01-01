---
title: "When the Calendar Picks the Trade"
summary: "A lunar trading rule had a profitable 2026 replay. Seven rolling tests on Nasdaq-100 futures show what happens when the selection process has to repeat itself."
date: "2027-01-01"
type: paper
mathjax: false
authors:
    - Devanshi Guglani
categories:
    - finance
---

Imagine a manager hands you a trading rule that earned 6,768.75 Nasdaq futures points in 195 sessions. Almost half the profit came on days near a full moon. How much of the lead over buying every morning came from those full-moon days?

**Zero.** On every one of them, the manager and the benchmark made the same trade. The strategy’s biggest source of absolute profit explained none of its advantage.

That distinction matters in a reconstruction of [Yousif’s lunar-phase backtest](https://www.tiktok.com/@hedgeorsink/video/7725182110092283149). The experiment assigns each of eight phases a direction and a time to trade. The creator showed that random calendars could look just as impressive in training, then showed a profitable 2026 replay. A risk committee would have to decide what to fund: those eight specific trades, or the process that selected them.

# What happens if the process has to do it again?

For each year from 2020 through 2026, select the best trade for each phase using only the previous three years. Freeze the eight choices and run them through the following year. The strategy trades one contract. The benchmark buys one at the US equity open and sells it at the close. No overnight exposure enters either series.

![Annual point difference between the rolling strategy and the long-only intraday benchmark, 2020 to October 2026.](annual.png)

Across [1,675 test sessions](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/results/fold_results.csv), the rolling strategy made 3,820 points and the benchmark made 4,794.50. The strategy beat the benchmark in four of seven periods, yet trailed by **974.50 points**. Its strongest period was the last, and the sample stops on 20 October 2026. Through 2025 the strategy itself was down 1,210.25 points.

Before funding a calendar strategy, ask two questions. Could arbitrary labels do as well if they had the same freedom to select trades? And did the trades that differed from the benchmark pay enough to justify the risk?

# What the optimizer gets for free

For each phase the trader may go long or short for the full day, the first hour or the last hour, or stay flat. Seven choices across eight phases give 5,764,801 combinations. That number sounds like a computational obstacle. Here, the entire search fits in a spreadsheet with eight rows and seven columns.

Consider the [first-quarter observations from 2021–23](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/results/phases.csv). The table adds the changes for one long contract across all 98 sessions in the phase. Reverse the sign to see what a short would have made.

| Window, New York time   | Long points | Short points |
| ----------------------- | ----------: | -----------: |
| Full day, 09:30–16:00   |      899.25 |      −899.25 |
| First hour, 09:30–10:30 |      566.00 |      −566.00 |
| Last hour, 15:00–16:00  |     −968.75 |       968.75 |

The best trade was a last-hour short. If every price move had gone the other way, the best trade would have been a last-hour long for exactly the same profit. Choosing the direction after the fact can turn pure noise into a profit.

Call the three long totals D, F and L. The fitted score is **max(0, |D|, |F|, |L|)** before costs. Each session belongs to one phase and no risk constraint links successive days. Adding eight maxima solves the search exactly. Even random labels cannot produce a loss in training.

## Give the placebo the same choices

The [local optimizer](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/research.py) earned 10,549 points on 742 training sessions. Keep prices in their original order and move the entire sequence of phase labels along by one trading date at a time, wrapping at the end. Include the original alignment. The first two rows below use exactly the same dates and prices.

| How the alternative calendar trades      | Median points | At least 10,549 |  Share |
| ---------------------------------------- | ------------: | --------------: | -----: |
| Reuse the original winning rule          |      1,096.50 |         3 / 742 |  0.40% |
| Choose its own rule at every rotation    |     10,381.38 |       346 / 742 | 46.63% |
| Choose its own rule after random shuffle |     11,214.63 |  6,142 / 10,000 | 61.42% |

[Calendar tests.](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/results/references.csv) Rotating retains the order of labels except at the seam. The shuffle preserves counts but breaks runs. These are descriptive ranks, not independent trials or calibrated probabilities.

In the first row only the actual calendar had the privilege of looking at returns before choosing its trades. The second row removes that advantage. This is the selection problem studied by [Sullivan, Timmermann and White (1999)](https://doi.org/10.1111/0022-1082.00163) and [White (2000)](https://doi.org/10.1111/1468-0262.00152). The rotation exercise is a diagnostic, not their formal bootstrap test.

# What the frozen rule actually traded

The [original video](https://www.tiktok.com/@hedgeorsink/video/7725182110092283149) reported $198,165 on 610 simulated trades in 2021–23, then $157,740 on 225 trades in 2026 using Micro E-mini bars scaled to E-mini size. It also reported that 5,645 of 10,000 refitted calendars matched or beat the training result. Here, the same E-mini series supplies both periods: 742 sessions in training and 195 in the 2026 replay. Different price data, filters and dates preclude an exact dollar reconciliation.

For the reconstruction, at 09:30 New York time take the difference between the Moon’s and Sun’s geocentric ecliptic longitudes using [PyEphem](https://rhodesmill.org/pyephem/quick.html). Wrap the angle to 0–360° and round to the nearest 45° sector. New moon is centered on 0°; full moon on 180°. The calendar is knowable in advance. The fitted trades are not.

In sequence from new moon, the video grid specifies: last-hour long, day short, last-hour short, day short, day long, day short, day long and day long. The grid at 00:34 resolves the separate “1H” labels. Both hour trades use 15:00–16:00. This map stays fixed; the rolling experiment on the next page does not use it.

## No advantage on the most profitable days

| 2026 decision        | Sessions | Frozen rule |  Day long | Difference |
| -------------------- | -------: | ----------: | --------: | ---------: |
| Full-moon long       |       23 |    3,166.25 |  3,166.25 |       0.00 |
| Other day longs      |       50 |    1,863.75 |  1,863.75 |       0.00 |
| Short all day        |       76 |    2,055.25 | −2,055.25 |   4,110.50 |
| Last hour only       |       46 |     −316.50 | −1,476.50 |   1,160.00 |
| Total through Oct 20 |      195 |    6,768.75 |  1,498.25 |   5,270.50 |

[Attribution check.](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/attribution_check.py) Gross NQ points. Each row compares the two strategies on the same dates. Totals reconcile exactly to the published phase results.

On the 76 short days the market fell by 2,055.25 points in aggregate. Moving from long to short doubles the difference, contributing 4,110.50 points, or 78% of the lead. The two last-hour rules lost money in aggregate. They still helped because they lost 1,160 points less than a full-day long position would have lost.

In [2024 and 2025 combined](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/results/returns.csv), the same short-day and last-hour decisions cost 857 points relative to the benchmark. The frozen rule lost 2,469.50 points outright. Across all 689 sessions after 2023, its average daily advantage was 6.41 points. A [paired 95% block interval](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/results/uncertainty.csv) spans −17.31 to +30.77.

The positive full-moon subtotal is not a test of the cross-country return pattern studied by [Yuan, Zheng and Zhu (2006)](https://doi.org/10.1016/j.jempfin.2005.06.001). That paper compares windows around two phases. This rule selects a direction and horizon separately for each of eight phases.

# Seven annual investment decisions

At the start of 2020, fit the eight actions on 2017–19. In 2021, drop 2017 and add 2020. Continue through the final fit on 2023–25. Each test date appears once. Training windows overlap, so these are not seven independent trials. Six annual resets changed [25 of 48 phase assignments](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/results/map.csv).

| Test year | Sessions | Rolling rule |  Day long | Difference |
| --------- | -------: | -----------: | --------: | ---------: |
| 2020      |      244 |      −255.50 |    755.00 |  −1,010.50 |
| 2021      |      245 |     2,124.50 |  1,860.25 |     264.25 |
| 2022      |      249 |    −1,897.00 | −2,132.00 |     235.00 |
| 2023      |      248 |     1,680.75 |  4,425.50 |  −2,744.75 |
| 2024      |      249 |    −1,102.50 | −1,540.50 |     438.00 |
| 2025      |      245 |    −1,760.50 |    −72.00 |  −1,688.50 |
| 2026*     |      195 |     5,030.25 |  1,498.25 |   3,532.00 |
| All       |    1,675 |     3,820.00 |  4,794.50 |    −974.50 |

[Annual results.](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/results/fold_results.csv) *Through 20 October. One E-mini contract per session, gross points. The 2024 policy uses the locally fitted 2021–23 training sample, not the video’s fixed actions.

In 2022 and 2024 the model “won” by losing less. In 2023 it earned 1,680.75 points and still missed the benchmark by 2,744.75. A count of winning years discards both the sign of the strategy’s own profit and the size of each relative outcome.

## The benchmark changes the question

Choosing just one action each January from the same seven choices, without using the Moon, lost 557.50 points overall. The phase rule beat that adaptive alternative by 4,377.50 points. This comparison tests whether splitting the data helped this particular optimizer. Buying at the open tests whether the investor needed the optimizer at all.

Against the adaptive alternative the daily lead was 2.61 points, with a [95% interval](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/results/bootstrap.csv) of −7.34 to +12.56. Against day long it was −0.58, with an interval of −11.82 to +10.30. Both intervals resample paired daily differences in 21-session circular blocks, 10,000 times. Block lengths of 5, 42 and 63 sessions also include zero. The intervals condition on the fitted path; they do not repeat model selection.

## Costs leave little room

The rolling strategy made 955 long and 720 short trades. At [20 dollars per NQ point](https://www.cmegroup.com/markets/equities/nasdaq/e-mini-nasdaq-100/specs), its 3,820-point gross result breaks even at 2.28 points per round trip. Charging two points leaves 470, versus 1,444.50 for day long. Equal trade counts preserve the shortfall. The rolling strategy’s maximum gross drawdown at daily exits was 4,785 points, greater than its total gain.

# Could another clock do as well?

Rotate all 2,421 labels, including the initial training years. Each clock learns its own actions in each training window. Prices never move. Ranking the results by gross points or by excess points gives the same order because the benchmark is identical for all clocks.

![Distributions of refitted walk-forward results under 2,421 rotations, in points and in entry-normalized basis points.](rotations.png)

[Rotation distributions.](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/results/null_summary.csv) Orange marks the real calendar. Each panel refits in its own units.

On gross points 21.1% of rotations matched or exceeded the lunar rule. That fraction rose to 48.1% when the optimizer maximized basis points of entry price. The second objective divides each signed price change by the trade’s entry price and multiplies by 10,000. It reduces the influence of higher index levels. These sums are not compounded returns or returns on margin. Continuous contract adjustments can affect the denominator.

Scoring the point-trained trades in those units gives 1,013.51 basis points, versus 5,240.89 for day long. Training directly on basis points gives 161.62. A separate grid uses 23 clock lengths from 24 to 35 days in half-day steps, each with 32 starting angles. Of 736 alternatives, 216 matched or beat the point-based result. Many clocks are correlated or simply rename the phases.

## Data and limits

The [continuous NQ minute archive](https://huggingface.co/datasets/Drece/historical-market-data/tree/e014af6788ee1a53bfd2267e963b3fb2597af70a/data/futures/1m) covers the analysis from 3 January 2017 to 20 October 2026. The [US equity calendar](https://github.com/gerrymanoim/exchange_calendars) excludes 20 short days. Of 2,443 full sessions, [22 lacked required bars](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/results/audit.json). None were filled. Positions enter at the 09:30 or 15:00 minute open and exit at the 10:29 or 15:59 close. The three price changes correlate above 0.9998 with [another archive](https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025) over 729 dates. This does not establish fills, rolls or unadjusted price levels.

A committee could require a prospective test with a locked calendar, dated contract rolls, executable prices and a fixed stopping date. These retrospective results do not support deploying capital. They do support asking every manager who presents a winning backtest what the losing calendars were allowed to learn.

This reproduction extends the [earlier public note](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/Lunar-Nasdaq-Replay.pdf). The [source repository](https://github.com/devannshi/lunar-nasdaq-replay), [walk-forward scripts and tables](https://github.com/devannshi/lunar-nasdaq-replay/tree/main/walkforward) and [regression tests](https://github.com/devannshi/lunar-nasdaq-replay/blob/main/walkforward/test_walkforward.py) document the sample and checks. The project does not redistribute price data.
