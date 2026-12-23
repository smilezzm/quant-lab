---
title: "Tuning LightGBM on Alpha158 (CSI300)"
status: done
question: "Do tuned LightGBM hyperparameters beat the baseline, on validation years and then on test?"
started: 2026-12-22
---

# Tuning LightGBM on Alpha158 (CSI300)

## Question and hypothesis

The [baseline](../baseline-lgbm-alpha158/README.md) uses Qlib's published LightGBM settings. Can we find better ones?
Only the hyperparameters change: same data, features, label, strategy and costs.

We expect a small gain at best. Daily stock returns are mostly noise, so settings that learn slowly and simply
(low learning rate, small trees, strong regularization) should do better than large, fast ones.

## How we decide (written before any results)

1. **Search:** 40 random settings, each scored on two periods, so a winner has to work in different markets:
   train 2008-2012 / score 2013-2014, and train 2008-2014 / score 2015-2016.
2. **Metric:** Rank IC averaged over both periods. The strategy only uses the ranking of the scores.
3. **Confirm:** the 5 best settings and the baseline are re-scored with 5 new seeds each. The best of 40 tries is
   partly luck; new seeds remove the part that comes from the seed.
4. **Finalist:** the best setting after step 3, if it beats the baseline by more than the spread between seeds.
5. **Test (2017-2020), once, only for the finalist:** finalist and baseline, 5 seeds each, full backtest.
   The result is reported as it is; no further tuning afterwards.

## Files

- `scripts/tune.py`: `search` and `confirm` (steps 1-4). It never loads test data.
- `scripts/final_test.py`: the one-time test (step 5).
- `configs/slow-small-trees.yaml`: the finalist, for use in other studies.
- `results/search.csv`, `confirm.csv`, `test.csv`: every setting tried, with its scores.

## Attempts

Validation years only. Rank IC is the average of both periods; "+/-" is the spread between 5 seeds.

| Variant | Learning rate | Leaves / depth | Rank IC | 2013-14 | 2015-16 | Trees | Run |
|---|---|---|---|---|---|---|---|
| `random-search` | 40 random settings, 1 seed | | best 0.0757, median 0.0725 | | | | `b9a6b69e` |
| `baseline-settings` | 0.2 | 210 / 8 | 0.0682 +/- 0.0012 | 0.0750 | 0.0613 | 21 | `45eca9a1` |
| **`search-t18`** | 0.038 | 29 / 10 | **0.0750 +/- 0.0006** | 0.0791 | 0.0710 | 173 | `340d1983` |
| `search-t21` | 0.031 | 37 / 4 | 0.0738 +/- 0.0004 | 0.0775 | 0.0701 | 392 | `fb7933f3` |
| `search-t33` | 0.042 | 229 / 4 | 0.0737 +/- 0.0009 | 0.0766 | 0.0709 | 296 | `97fe1293` |
| `search-t40` | 0.068 | 44 / 8 | 0.0733 +/- 0.0012 | 0.0770 | 0.0696 | 70 | `f39bc3cf` |
| `search-t03` | 0.042 | 168 / 4 | 0.0732 +/- 0.0007 | 0.0759 | 0.0706 | 269 | `d86027da` |

All five beat the baseline with every seed. Finalist: `search-t18`, saved as `slow-small-trees`.

**Test, 2017-2020, once** (5 seeds each, same seeds for both, after costs):

| | Baseline settings | `slow-small-trees` | Seeds won |
|---|---|---|---|
| IC | 0.0457 +/- 0.0010 | **0.0547** +/- 0.0006 | 5 of 5 |
| Rank IC | 0.0471 +/- 0.0013 | **0.0534** +/- 0.0009 | 5 of 5 |
| Excess return per year | 10.2% +/- 0.9% | 11.5% +/- 0.9% | 4 of 5 |
| Information ratio | 1.16 +/- 0.11 | 1.36 +/- 0.09 | 4 of 5 |
| Max drawdown | -9.4% | -9.1% | 4 of 5 |

Dashboard run of the finalist (seed 1): `f4178870`.

## Conclusions

- **Predictions improved, and it held up on test:** IC +0.009 (about 20%) and Rank IC +0.006, with every seed.
- **Profit probably improved a little, but this isn't proven.** Excess return rose by 1.3 points per year on average, but
  that is within the noise: it won 4 of 5 seeds (paired t-test p = 0.14; information ratio p = 0.09). The seeds also
  share one market history, so 3.6 years of returns can't settle a gap this small. Comparing one run of each
  (seed 1 against the logged baseline), the daily return difference has a t-statistic of only 0.2.
- **A likely reason better ranking earns so little extra (not tested):** the strategy only holds the top 50 of 300 stocks and swaps at most 5 a
  day, so much of the improved ranking may never be traded. Next idea: the trading rules (a new study).
- **What mattered was the learning rate:** its correlation with the search score is -0.75. 39 of 40 random settings beat
  the baseline's 0.2. The exact winner matters little: the two validation periods ranked the settings differently
  (correlation -0.12).
- The test period has now been used for this question. Don't tune further against it.
