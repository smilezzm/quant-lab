---
title: "Searching for the best realistic A-share policy"
status: done
question: "Which realistic, after-cost stock-picking policy for Chinese A-shares holds up best on years it was never tuned on?"
started: 2026-12-22
---

# Searching for the best realistic A-share policy

A **policy** is the whole recipe: which stocks may be bought, how they are scored, how many are held, when they
are swapped, and what trading costs. A good score with careless trading rules still loses money, so we judge the
complete recipe, after costs.

## Result in short

On 2021-2026, years no recipe was chosen on, after all costs (10 million CNY account):

| Policy | Return a year | Benchmark | Worst drawdown | IR | Good for |
|---|---|---|---|---|---|
| **Large caps**: 30 CSI300 stocks picked by a neural net that reads 60 days of prices (GRU) | **13.5%** | -1.6% (CSI300) | **-21%** | 1.11 | steadier, any size up to 100 million CNY |
| **All market**: 100 stocks picked by trees + nets, mostly small companies | **23.3%** | 7.1% (average stock) | **-46%** | 1.21 | higher return, small accounts, strong nerves |
| Baseline recipe of this project, re-trained the same way | -0.4% | -1.6% (CSI300) | -41% | 0.15 | |

The large-cap recipe is the better all-round choice: similar skill for less than half the drawdown. Neither is proven
for real money. Both made far more in 2013-2020 than in the test, and both were weaker in its second half.

*IR (information ratio)*: yearly return above the benchmark divided by how much it swings. Above 0.5 is decent, 1 is good.

## How we decide (written before any clean result; the leaky first round is described at the end)

**Three time blocks.** The more recipes we try, the more likely the best one is just lucky, so the last block
stays closed until everything is fixed.

| Block | Years | Used for |
|---|---|---|
| Learn | from 2008 up to the year before the one being predicted | training models, re-trained once a year |
| Choose | 2013-2020 | comparing recipes; every number used for a decision comes from here |
| **Lockbox** | **2021-01 to 2026-12** | opened once, for the finalists only; reported whatever it says |

**Two tracks**, because they answer different needs:

1. *Large caps*: buy only CSI300 members. Decided by the information ratio (IR) against the CSI300.
2. *All market*: buy any liquid stock. Decided by the IR against the equal-weighted average of the same stocks,
   so that merely owning small companies does not count as skill. Sharpe ratio and worst drawdown must also hold up.

**Picking the finalists is done by code** (`scripts/finalists.py`), not by eye:

1. A recipe's mark is its IR in its *worse* half (2013-2016 or 2017-2020), so one extraordinary year cannot decide.
2. First the score with the best average mark over all trading rules wins, then the best trading rule for it.
3. Round "tabular" compares trees, neural nets and a linear model. Round "sequence" (long GPU job) asks whether nets
   that read raw 60-day price paths add anything. Its candidates and rule were fixed before the first lockbox opening.

The finalists go to the lockbox next to the baseline recipe, re-trained the same way.

**Trading assumptions** (deliberately stricter than the baseline study):

- Scores use data up to today's close. Orders fill tomorrow at the day's average price (VWAP).
- No buying a stock that opens at its upper limit, no selling at the lower limit, no trading while suspended.
- Costs per side: 0.03% commission and fees, 0.05% slippage, plus market impact that grows with order size
  (10 million CNY account, 100-share lots). Selling adds stamp duty: 0.10% until 2023-08-27, 0.05% after.
  Dividends are taxed at 20%.
- Delisted stocks are included. A failed company (ST or under 2 CNY at the end) loses half its last value; a merged
  one pays out its last price.
- Benchmarks include dividends.
- Excluded: ST stocks, stocks under 2 CNY, listed for under 120 trading days, or trading under 10 million CNY a day.

**Known weakness:** the person (or AI) designing recipes already knows roughly how 2021-2026 went, for example
that small caps did well and then crashed in early 2024. The lockbox protects against tuning, not against that.

## What was tried

Two rounds, each with fixed candidates. A score is the average of the daily ranks given by several models; each
model learns to rank stocks by their return over the next 5, 10 or 20 days. "Mark" is the IR in the worse half of
2013-2020, averaged over 18 trading rules (how many stocks to hold, how eagerly to swap, daily or weekly).

| Track | Score | Average mark | Best mark |
|---|---|---|---|
| All market | **trees + nets** (chosen) | **2.41** | 3.66 |
| All market | trees (LightGBM) | 2.24 | 3.23 |
| All market | nets (plain neural nets, 3 seeds) | 2.13 | 3.37 |
| All market | linear (ridge) | 1.56 | 2.29 |
| All market | *50 smallest stocks, no model (one rule only)* | | *-0.28* |
| Large caps | **nets trained on the 800 largest** (chosen) | **0.22** | 0.67 |
| Large caps | everything together | 0.15 | 0.62 |
| Large caps | trees + nets, both trained on the 800 largest | 0.09 | 0.47 |
| Large caps | trees + nets trained on all stocks | 0.06 | 0.40 |
| Large caps | trees trained on the 800 largest | -0.40 | -0.04 |
| Large caps | *baseline recipe (one rule only)* | | *0.30* |

Full tables: `results/choose-*.csv`. The chosen rules (`results/decision-*.json`):

- *All market*: hold 100 stocks, check daily, sell a stock only when it falls out of the top 1000. That wide band
  keeps trading at about 27x the account a year (buys plus sells), and costs near 5% a year.
- *Large caps*: hold 20 stocks, check weekly, sell when a stock falls out of the top 60.

What the grid says about trading rules (all market, average mark): holding more stocks helps most (30 stocks: 1.6,
100 stocks: 2.6), a wider keep-band helps some (top 3x: 1.8, top 10x: 2.3), and deciding daily beats weekly (2.3 against
1.9). Among large caps no rule stands out.

**Is the 2013-2020 result too good to be true?** The all-market recipe made 44% a year above the average stock, 2015
alone 202 points. We looked for a hidden peek at the future by
delaying every order (`scripts/checks.py delay`). A leak dies after one day; a real,
slow signal fades gently. It faded gently: 44% on time, 34% one day late, 20% five days late, 3% twenty days late.

## Test on the lockbox: 2021-01 to 2026-12, opened once per round

**Round 1 (tables of ready-made inputs).** After all costs, 10 million CNY account:

| Policy | Return a year | Benchmark a year | Above benchmark | IR | Sharpe | Worst drawdown |
|---|---|---|---|---|---|---|
| **All market: trees + nets, 100 stocks** | **23.3%** | 7.1% (average stock) | **+15.1%** | **1.21** | 0.86 | -46% |
| **Large caps: nets, 20 stocks** | **7.8%** | -1.6% (CSI300) | **+9.6%** | 0.70 | 0.52 | -29% |
| Baseline recipe, re-trained | -0.4% | -1.6% (CSI300) | +1.2% | 0.15 | 0.07 | -41% |
| 50 smallest stocks | 5.7% | 7.1% (average stock) | -1.3% | 0.01 | 0.34 | -43% |

Same policies under harsher conditions, return above the benchmark a year:

| | Base | Double costs | One day late | No fills on limit days | 1M CNY | 100M CNY |
|---|---|---|---|---|---|---|
| All market | 15.1% | 10.7% | 12.5% | 14.5% | 16.3% | 9.2% |
| Large caps | 9.6% | 6.2% | 5.4% | 9.3% | 10.2% | 7.8% |

Return above the benchmark by year (percentage points; 2026 until December 21):

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| All market | +15.5 | +24.5 | +24.4 | +0.4 | +32.7 | +5.4 |
| Large caps | +3.0 | +26.4 | +6.4 | +4.0 | -3.3 | +15.1 |

**Round 2 (nets reading raw 60-day price paths).** Six GRUs and four Transformers, with different random starts, re-trained every
year. Two training passes were used because 2 beat 4 and 8 on 2013-2015, before any test was opened: longer training
memorized the past.

| Track | Score | Average mark | Best mark |
|---|---|---|---|
| All market | **trees + nets** (kept from round 1) | **2.41** | 3.66 |
| All market | trees + nets + GRU + Transformer | 2.39 | 3.62 |
| All market | trees + nets + GRU | 2.32 | 3.51 |
| All market | GRU alone | 1.96 | 3.52 |
| Large caps | **GRU alone** (chosen) | **0.94** | 1.54 |
| Large caps | everything + GRU + Transformer | 0.42 | 0.96 |
| Large caps | everything + GRU | 0.42 | 0.89 |
| Large caps | everything from round 1 | 0.15 | 0.62 |

So price paths add nothing for the whole market, but help a lot among large companies. Chosen rule: hold 30 stocks,
check daily, sell when a stock falls out of the top 90. Its test result, return above the CSI300 a year:

| Base | Double costs | One day late | No fills on limit days | 1M CNY | 100M CNY |
|---|---|---|---|---|---|
| 15.4% | 12.4% | 12.5% | 15.4% | 16.2% | 13.7% |

By year (points above the CSI300): 2021 +11.8, 2022 +35.7, 2023 +10.5, 2024 +12.2, **2025 -8.3**, 2026 +23.7.

**Checked a second way** (`scripts/checks.py recompute`), because a trading simulator is easy to get wrong:

| | Simulator | Recomputed from holdings and closing prices | Just owning the top scores, no costs | Largest holding |
|---|---|---|---|---|
| All market | 23.3% | 23.0% | 26.7% | 1.3% |
| Large caps, GRU | 13.5% | 13.3% | 13.2% | 4.7% |

## What to remember

- **Expect much less than the choosing years promise.** The all-market IR fell from 4.9 (2013-2020) to 1.2. Part is
  the luck of being chosen, part is that the market became harder to beat.
- **The edge is shrinking inside the test too:** all-market IR 2.1 in the first half (2021-2023), 0.7 in the second.
- **All market is not just a bet on small companies.** The recipe leans to them (typical size: the smallest fifth), but the 50
  smallest stocks earned nothing extra. Removing that tilt with a regression leaves about 15% a year (t = 3.8).
- **It can hurt badly.** In January-February 2024 small companies crashed. The all-market recipe fell 46% from its peak, and
  fell 26% behind the average stock within a month.
- **The large-cap recipe is defensive.** It moves only 0.68% when the CSI300 moves 1%, so a falling market flatters it.
  Allowing for that, it still earned 14% a year of its own (t = 3.0; 2 is the usual minimum). In rising markets it can
  lag: from June 2025 to June 2026 it fell 26% behind the index. Its IR was 1.8 in the first half and 0.6 in the second.
- **The large-cap track was opened twice** (round 1: IR 0.70, round 2: IR 1.11). Round 2's candidates and rule were
  fixed before the first opening, but two tries still make one good result a bit more likely.
- **The all-market recipe fits small accounts.** Return above the average stock: 16% a year with 1 million CNY, 15% with 10 million, 9% with 100 million.
- **Trading a day late** costs little in both (15.1% to 12.5%, and 15.4% to 12.5%), so there is no need to rush orders.

## What this does not prove

- After June 2023 no free dated ST list was found. ST status is then guessed from prices and can be some days late.
- Fills at the day's average price are an assumption. "Strict limits" (no fill at all on days that close at the
  limit) changes little, but real fills in small stocks will be somewhat worse.
- No live or paper trading was done. A fair next step is to freeze the recipe and record its picks from now on.
- Retraining uses GPUs, so numbers can move slightly between runs.

## How to run it again

Data and panel on any PC; training needs an NVIDIA GPU with 16 GB (about 50 minutes on a server with 10 of them).

```
uv run python studies/a-share-policy-search/scripts/get_data.py     # download, about 600 MB
uv run python studies/a-share-policy-search/scripts/panel.py        # clean tables, 20 s
uv run python studies/a-share-policy-search/scripts/features.py     # 199 inputs per stock and day (GPU)
```

Then `train.py` once per model (names and settings: the comments in `finalists.py` and `results/commands.txt`),
`train_seq.py`, `finalists.py choose`, and `finalists.py lockbox`. PyTorch is not in this project's packages: the GPU
scripts ran with the course-server's own copy. `record_results.py` puts the results in the run log.

## Data

See `datasets.json`: `cn_data_2026` (daily prices, 2000 to 2026-12-21, delisted stocks included) and
`cn_fundamentals_2026` (share counts, ST lists). `scripts/panel.py` merges them.

## The leak we found (worth remembering)

The first round of results looked wonderful: about 45% a year above the market. All of it was thrown away.

- **What went wrong:** the free files with share counts and financial reports cover every company that still exists,
  but only about 5% of those delisted later. So "size unknown" secretly meant "this company will disappear", and the
  models could steer around future failures. This is **survivorship bias**, hidden in *missing values*.
- **How it was found:** an independent code review suspected it; counting missing values for survivors versus
  later-delisted stocks confirmed it (100% versus 5% covered).
- **Fix:** float size for delisted stocks is rebuilt from their turnover (DoltHub), and `features.py` now stops if
  coverage differs. Financial-report features (value, quality) are not used at all, because no free source we found
  covers delisted companies.
- **A second scare:** the check failed again later because an upload to the server was silently cut at 100 KB. Compare
  checksums after copying files.
- BaoStock was tried first. It blocked the course-server's address after we opened 16 connections at once. Do not use
  it for bulk downloads.
