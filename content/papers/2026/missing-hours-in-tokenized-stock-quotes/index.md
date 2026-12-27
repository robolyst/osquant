---
title: "Ranking tokenized stocks with incomplete quote data"
summary: "An incomplete panel can give a stable average and an uncertain winner. We count how many of the missing observations would have to go one way to change the result."
date: "2026-12-27"
type: paper
hover_color: "#DCEBFF"
authors:
    - Gonzalo Recio
categories:
    - finance
---

When a buy order grows from $1,000 to $100,000, does a different issuer offer the lowest price for the same tokenized stock? For Intel the answer was yes in 91 of 98 hours. For the ticker SPCX it was yes in 97 of 109. Which had the higher rate?

For the hours we observed, Intel wins easily, 92.86% to 88.99%. For the hours we wanted to compare, the answer depends on eleven missing numbers. Six more changes would give Intel a tie. Seven would put it ahead.

Each change in the figure compares order sizes **within the same hour**. We never compare one hour’s price with the next.

## What went missing?

I co-founded Feel.cash, which collected the [quote data used here](https://feel.cash/tokenized-stock-prices/methodology#order-size-study). Feel offers some of the tokens in the sample and earns trading fees.

The file covers 11 companies selected for quote availability. It has 109 distinct hourly intervals during 19 US trading sessions from 30 November to 24 December 2026. Each column in the figure represents one of those hours. We use only hours represented in the file, so an hour missing for every company would fall outside this exercise.

An issuer qualified for a comparison if it quoted at $1,000, $10,000 and $100,000. A row required at least three qualifying issuers. The set stays fixed across the three amounts within a row and can vary across rows. The prices are indicative, before app and network fees. The snapshots can be minutes apart.

A complete grid would contain 11 × 109 = 1,199 rows. The file has 1,184. Intel accounts for 11 missing rows, MSTR for three and Microsoft for one. The other eight tickers have observations in all 109 hours.

## Four ways to take the average

Suppose you pick a row uniformly from the file. The lowest-priced issuer differs across order sizes in 896 of the 1,184 rows. That gives 75.68%. A stock with more observations has more chances to be picked.

You can instead pick a stock first, giving each stock a one-in-eleven chance, then pick one of its observed hours. The answer is the average of eleven stock-level rates. Reversing the order of selection gives each hour equal weight.

| Sampling rule                          | Change rate |
| -------------------------------------- | ----------: |
| Pick one observed row                  |      75.68% |
| Pick a stock, then an observed hour    |      75.87% |
| Pick an hour, then an observed stock   |      75.63% |
| Use only hours with all 11 stocks      |      76.08% |

The last rule drops a surprising number of valid observations. One hour has nine stocks, 13 hours have ten, and 95 have all eleven. Dropping those 14 incomplete hours to deal with 15 missing rows removes **139 observed rows**.

In those 139 discarded rows the rate was 101/139, or 72.66%. In the remaining grid it was 795/1,045, or 76.08%. This tells us how selection changed the estimate, even though we still know nothing about the values in the holes.

## Which statements survive every completion?

Imagine the missing rows could have been observed under the same rules. Each could contribute either zero or one change. If a target grid has *N* cells, *m* missing and *s* recorded changes, the smallest possible rate is *s/N* and the largest is *(s + m)/N*. Both endpoints can be reached by assigning the same outcome to every missing cell.

For the whole grid the bounds are 896/1,199 and 911/1,199, or **74.73% to 75.98%**. The interval is only 1.25 percentage points wide. Yet a claim that the rate is *at least three quarters* needs at least 900 changes. Four of the 15 missing cells would have to contribute a change.

For a ranking, repeat the calculation within each stock.

| Ticker | Changes | Missing | Lowest rate | Highest rate |
| ------ | ------: | ------: | ----------: | -----------: |
| INTC   |      91 |      11 |      83.49% |       93.58% |
| SPCX   |      97 |       0 |      88.99% |       88.99% |
| MSTR   |      92 |       3 |      84.40% |       87.16% |
| MSFT   |      92 |       1 |      84.40% |       85.32% |

All the remaining stocks have at most 88 changes and complete coverage. Only INTC and SPCX could lead the completed grid. To pass SPCX, Intel would need 98 changes in 109 hours. It already has 91, which explains the seven at the start.

There is also a question we can settle without filling a single hole. In the 98 hours when both stocks qualified, INTC had 91 changes and SPCX had 86. If the question is which changed more often *when both were observable*, Intel leads by five. Requiring data on all eleven companies cuts that lead to three, 88 to 85 in 95 hours.

## Reproduce the calculation

Download the [hourly CSV](https://feel.cash/research/feel-tokenized-stock-gaps-2026-12.csv) or the [archived copy](https://github.com/gonzaloreciog/feel-tokenized-stock-quotes/blob/40068dc764b6431cd568f4c4ee9adfe8e2918de5/feel-tokenized-stock-gaps-2026-12.csv). Run the following in the same directory with Python 3.9 or later. Each row already includes the binary comparison. The underlying issuer quotes are absent, so the code checks the aggregation starting from that indicator.

```python
import csv
from collections import defaultdict
from statistics import mean

stocks = defaultdict(dict)
hours = defaultdict(dict)
with open("feel-tokenized-stock-gaps-2026-12.csv", newline="") as f:
    for row in csv.DictReader(f):
        t, h = row["ticker"], row["hour_utc"]
        changed = int(row["cheapest_changed"])
        assert changed in (0, 1) and h not in stocks[t]
        stocks[t][h] = hours[h][t] = changed

observed = [x for hour in hours.values() for x in hour.values()]
complete = [v for v in hours.values() if len(v) == len(stocks)]
balanced = [x for hour in complete for x in hour.values()]
assert (len(hours), len(stocks), len(complete)) == (109, 11, 95)
assert (sum(observed), len(observed)) == (896, 1184)
assert (sum(balanced), len(balanced)) == (795, 1045)

rates = [
    mean(observed),
    mean(mean(v.values()) for v in stocks.values()),
    mean(mean(v.values()) for v in hours.values()),
    mean(balanced),
]
print([f"{r:.2%}" for r in rates])

def bounds(values, n):
    s, m = sum(values), n - len(values)
    return s, m, f"{s / n:.2%}", f"{(s + m) / n:.2%}"

print("All", bounds(observed, len(hours) * len(stocks)))
for ticker in sorted(stocks):
    print(ticker, bounds(stocks[ticker].values(), len(hours)))

both = stocks["INTC"].keys() & stocks["SPCX"].keys()
print(len(both), [sum(stocks[t][h] for h in both)
                  for t in ("INTC", "SPCX")])
```

## When the comparison is undefined

The bounds describe hypothetical completions of this finite grid. They say nothing about sampling uncertainty, dependence across hours or other companies. They also require a meaningful binary outcome for each missing cell. If too few issuers could quote at the larger size, there may simply be no comparable ranking for that stock and hour.

In that case I would report two numbers together. Intel qualified in 98 of 109 hours. In 91 of those 98 hours the lowest quote came from a different issuer at the larger size. The first fraction tells a reader how often a comparison was possible. The second tells them what happened when it was.

*Author's note. This analysis, code and figure were prepared with AI assistance. The calculations can be checked against the public file above.*
