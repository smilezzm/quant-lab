# How the baseline model works (plain-language guide)

A walk-through of the first experiment, [`studies/baseline-lgbm-alpha158`](../studies/baseline-lgbm-alpha158/README.md),
for people new to quant or to tree models. It needs no prior knowledge. About 15 minutes to read.

**The whole pipeline in one line:**

```
raw prices ─► 158 features ─► 20 trees ─► one score per stock ─► buy top 50 ─► compare with the index
```

---

## 1. The data: a few numbers per stock per day

For every stock and every trading day, the dataset stores only:

| Field | Meaning |
|---|---|
| `open`, `high`, `low`, `close` | first, highest, lowest, last price of the day |
| `volume` | number of shares traded |
| `factor` | adjustment for splits and dividends, so prices stay comparable over time |
| `change` | % change since the previous close |

There's no news and no company financials, just prices and volume. The universe is **CSI300**:
China's 300 biggest stocks, roughly China's S&P 500.

## 2. Features: 7 raw numbers become 158

A **feature** is a formula applied to the recent price history. Qlib's `Alpha158` set computes 158 of them
automatically (formulas in `qlib/contrib/data/loader.py` inside `.venv`). Examples:

| Feature | Formula | Plain meaning |
|---|---|---|
| `KMID` | `(close − open) / open` | did the stock rise during the day? |
| `LOW0` | `low / close` | how far below the close the day's low was |
| `MA20` | `mean(close, last 20 days) / close` | price vs. its 20-day average |
| `STD5` | `std(close, last 5 days) / close` | how jumpy the price was over the last week |
| `MIN60` | `min(close, last 60 days) / close` | how far the price is above its 60-day low |

Most features are one idea at 5 time scales (5, 10, 20, 30 and 60 days):
`9 + 4 + 29 ideas × 5 windows = 158`.

**One row = one stock on one day = 158 numbers.**
Training covers 2008–2014: ~300 stocks × ~1,700 days ≈ **500,000 rows**.

> **Volatility**: how much something bounces around, measured as the standard deviation of its returns.
> `+0.1%, +0.2%, −0.1%` is calm. `+5%, −4%, +6%` is wild. Same average, very different risk.

## 3. The label: what we try to predict

For a row on day *t*:

```
label = close(t+2) / close(t+1) − 1
```

That's the return from **tomorrow's close to the day after**. It skips a day because you only see day *t*'s data after
the market closes, so the earliest you can trade is at tomorrow's close.

Then labels are **standardized per day** (subtract the day's average, divide by the day's spread).
So the label means *"how much better or worse than the other stocks that day"*, not *"up or down"*.
When the whole market crashes, the best label still belongs to the stock that fell least.

## 4. One tree: a flowchart of yes/no questions

```
                 QTLU5 > 1.012 ?
                 /             \
               no               yes
               /                  \
       LOW0 > 0.985 ?        STD20 > 0.025 ?
        /        \             /         \
      no         yes         no          yes
      /            \         /             \
  MIN60 > 0.82?   +0.04    −0.02          −0.09     ← leaf values
    /      \
 +0.11    +0.01
```

- **Input:** one row (158 numbers).
- **Output:** one number, the value of the leaf the row lands in.
- To use it, start at the top, answer each question with the row's numbers, and stop at a leaf. Only the few features on
  the path are ever looked at (at most 8 here). Nothing is added or multiplied along the way.

## 5. Many trees: each one fixes the previous ones' mistakes

This is **gradient boosting**. Trees are built one after another:

```
prediction = 0
repeat:
    error      = label − prediction          (for every row)
    build a tree that predicts `error`
    prediction = prediction + 0.2 × tree's leaf value
```

`0.2` is the **learning rate**: each tree fixes only a fifth of the remaining error, so no single tree overreacts.
The **final score** of a stock is `0.2 × (leaf of tree 1 + leaf of tree 2 + … )`.

The errors are recomputed **only after a tree is finished**. While a tree is being built, it works on one frozen copy of
the errors.

### Toy demo: 6 stocks, 2 features, one question per tree (no learning rate)

| Stock | Momentum (rose last month?) | Volatility | Label |
|---|---|---|---|
| A | Up | Calm | +2 |
| B | Up | Wild | +1 |
| C | Up | Calm | +2 |
| D | Down | Calm | 0 |
| E | Down | Wild | −2 |
| F | Down | Wild | −3 |

**Tree 1.** The errors are the labels (the prediction is 0). Try both questions:

- *Momentum = Up?*: {A,B,C} average **+1.67**, {D,E,F} average **−1.67**. Clean split, **wins**.
- *Volatility = Calm?*: averages ±1.33, more mixed groups. Loses.

New errors: A +0.33, B −0.67, C +0.33, D **+1.67**, E −0.33, F −1.33.

**Tree 2.** Momentum now explains nothing: both its groups average about 0. *Volatility = Calm?* separates the remaining
errors: calm {A,C,D} average **+0.78**, wild {B,E,F} average **−0.78**. It wins.

| Stock | Label | Tree 1 | Tree 2 | Score |
|---|---|---|---|---|
| A | +2 | +1.67 | +0.78 | **+2.44** |
| B | +1 | +1.67 | −0.78 | **+0.89** |
| C | +2 | +1.67 | +0.78 | **+2.44** |
| D | 0 | −1.67 | +0.78 | **−0.89** |
| E | −2 | −1.67 | −0.78 | **−2.44** |
| F | −3 | −1.67 | −0.78 | **−2.44** |

The ranking A, C > B > D > E, F matches reality. Tree 1 found the strongest pattern, and tree 2 found the *next* one
instead of repeating it.

## 6. Building one tree, in detail

**Candidate split** = one feature + one threshold, for example *"STD5 > 0.021?"*. To choose a fork:

1. For each feature, sort the rows by that feature and try cutting at different thresholds. LightGBM rounds each feature into
   at most 255 buckets and only tries the bucket edges.
2. For each cut, compute the **gain**: how much the squared error shrinks if each side predicts its own average.
3. Keep the single best (feature, threshold) out of ~35,000 candidates.
4. Repeat inside whichever new group offers the most gain, until the tree hits its limit (8 levels deep or 210 leaves).

All forks of one tree use the **same frozen errors**. Each fork searches only the rows that reached it,
so the two children of a fork get **their own** best questions, often on different features. LightGBM splits
the leaf with the highest gain anywhere in the tree first, so trees can be lopsided.

**Gain: how good is a split?** (ignoring L1/L2)

```
score(group) = (sum of errors)² / (number of rows)
gain         = score(left) + score(right) − score(parent)
```

`sum² / count` is large when a group has **many rows whose errors point the same way**. Positive or negative doesn't
matter, because knowing which stocks will do badly is as useful as knowing which will do well. Example with errors
`+2 +2 +1 −1 −2 −2` (parent sum 0, so the parent's score is 0):

| Candidate split | Left | Right | Gain |
|---|---|---|---|
| 1 | +2 +2 +1 | −1 −2 −2 | 5²/3 + 5²/3 = **16.7** ← best |
| 2 | +2 | +2 +1 −1 −2 −2 | 2²/1 + 2²/5 = 4.8 |
| 3 | +2 −2 +1 | +2 −1 −2 | 1²/3 + 1²/3 = 0.7 |

This isn't just "the difference of the sums". Dividing by the count means a lone big error, which is weak evidence,
can't win on its own.

**Leaf value** (once the splits are fixed):

```
leaf value = (sum of errors in the leaf, minus L1) / (number of rows in the leaf + L2)
```

Without L1/L2 it's simply the **average error** of the leaf. The baseline uses L1 = 206 and L2 = 581. These **pull small,
noisy leaves toward 0**. Example: 3,000 rows with an average error of +0.15 give `(450 − 206) / (3000 + 581) ≈ +0.068`.

**Gain and leaf value are built from the same pieces.** With the penalties included:

```
leaf value = (sum − L1) / (count + L2)     ← what the leaf predicts
score      = (sum − L1)² / (count + L2)    ← how good the leaf is (= leaf value × (sum − L1))
```

(L1 shrinks the sum toward 0: a negative sum gets L1 added instead, and a sum smaller than L1 becomes 0.)
So a split is good when it creates leaves that would predict confidently, backed by many rows.

**Learned vs. chosen:**

| Learned by training | Chosen by you in the config (hyperparameters) |
|---|---|
| which feature each fork asks about | learning rate (0.2) |
| each threshold | max depth (8), max leaves (210) |
| each leaf value | L1 / L2 strength |
| how many trees to keep | % of rows / features each tree sees (88% / 89%) |

## 7. When to stop: early stopping

There are three time periods:

| Segment | Years | Used for |
|---|---|---|
| train | 2008–2014 | building trees |
| valid | 2015–2016 | deciding when to stop (and comparing variants) |
| test | 2017–2020/08 | final exam; never used for choices |

After each tree, the error on **valid** is checked. It kept falling until tree **20**, then rose: later trees were
memorizing quirks of 2008–2014. Training waited 50 more trees for an improvement that never came,
stopped at **70**, and kept the **best 20**.

## 8. From scores to trading

Every test day, each CSI300 stock gets a score. Only the **ranking** matters. The strategy is **TopK-Dropout**:

- Hold the **50** highest-scored stocks, in equal amounts.
- Each day, sell at most **5** holdings that fell out of favor and buy the 5 best ones not yet held. This limits trading.

The backtest simulates this with realistic rules: 0.05% cost to buy, 0.15% to sell (includes stamp duty),
and no trading of stocks stuck at the ±10% daily limit.

## 9. Reading the results

| Metric | Formula | Baseline | Plain meaning |
|---|---|---|---|
| **IC** | correlation(score, actual label), per day, averaged | 0.046 | do higher scores go with better outcomes? ~0.05 held consistently is useful |
| **Rank IC** | same, using ranks | 0.049 | same idea, robust to outliers |
| **Excess return** | portfolio return − CSI300 return | 10.6%/yr after costs (15.2% before) | how much you beat the index |
| **Information ratio (IR)** | mean(daily excess) / std(daily excess) × √238 | 1.19 | how *steadily* you beat it; > 1 is solid |
| **Max drawdown** | worst fall from a peak in cumulative excess | −10% | the worst stretch you had to sit through |

238 is the number of trading days in a year. Costs ate about 4.6%/yr, because about 20% of the portfolio is traded each day.

## 10. Where things are

| What | Where |
|---|---|
| The full experiment config | [`studies/baseline-lgbm-alpha158/configs/csi300.yaml`](../studies/baseline-lgbm-alpha158/configs/csi300.yaml) |
| Results of the run | [`experiments/README.md`](../experiments/README.md), `experiments/runs/*csi300*.json` and `.csv` |
| Feature formulas | `.venv/lib/python3.12/site-packages/qlib/contrib/data/loader.py` (`Alpha158DL`) |
| Re-run it | `uv run python tools/run_workflow.py studies/baseline-lgbm-alpha158/configs/csi300.yaml --note "re-run"` |
