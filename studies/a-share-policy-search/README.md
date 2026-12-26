---
title: "Searching for the best realistic A-share policy"
status: active
question: "Which realistic, after-cost stock-picking policy for Chinese A-shares holds up best on years it was never tuned on?"
started: 2026-12-22
---

# Searching for the best realistic A-share policy

A **policy** is the whole recipe: which stocks may be bought, how they are scored, how many are held, when they
are swapped, and what trading costs. A good score with careless trading rules still loses money, so we judge the
complete recipe, after costs.

## Result in short

**For an account of 100,000 CNY see [small-account.md](small-account.md)** (round 5): 20 to 30 main board stocks, 22% a year after costs,
worst drawdown -26%, IR 1.57. The recipes below were made for 10 million CNY and do badly at that size.

On 2021-2026, after all costs (10 million CNY account). Every recipe was chosen on years before the ones it is judged on, but
these years have been opened in every round, so read them as "probably", not "proven":

| Policy | Return a year | Benchmark | Worst drawdown | IR | Good for |
|---|---|---|---|---|---|
| **Large caps** (round 2, kept): 30 CSI300 stocks picked by a neural net that reads 60 days of prices (GRU) | **13.5%** | -1.6% (CSI300) | **-21%** | 1.11 | steadier, any size up to 100 million CNY |
| **All market, round 4 (newest)**: like the next one, but its nets give recent years much more weight | **about 20%** | 7.1% (average stock) | **-35%** | **about 2.4** | accounts of 10 million CNY and more |
| All market, steadier (round 3): about 290 stocks, weights set by a risk model | 16.9% | 7.1% (average stock) | -35% | 1.80 | accounts of 10 million CNY and more. **Not for small ones** |
| All market, bolder (round 1): 100 stocks picked by trees + nets, mostly small companies | 23.3% | 7.1% (average stock) | -46% | 1.21 | 1 to 10 million CNY, strong nerves; below that see round 5 |
| Baseline recipe of this project, re-trained the same way | -0.4% | -1.6% (CSI300) | -41% | 0.15 | |

**Round 3** made the all-market recipe more reliable, not more profitable. **Round 4** asked whether recent years are used well
enough. They were not: letting a day's weight in training halve every 2 years made the all-market recipe better in five of six
years (2022 is a tie), mostly because it trades a third less. It can still fall by a third when small companies crash
(2024), because it always stays invested.
For large caps nothing new beat the round 2 recipe. Nothing here is proven for real money. The next real evidence comes from
paper trading, which started with 2026-12-24 and runs by itself (round 4's all-market recipe joins on 2026-12-29).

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

## Round 3: rules (written 2026-12-23, before any round 3 model was trained)

Goal: the same skill with fewer accidental bets, and an honest estimate of how much of it is luck.

**What was already known when these rules were written.** The round 1 and 2 results above, and an exploration on
2013-2020 with the *old* scores only: picking weights with a risk model (`scripts/portfolio.py`) instead of "top K,
equal weights" cut the large-cap swings around the CSI300 from 12% to 5% a year at a similar IR. Averaging scores over
several days to trade less destroyed the edge (IR in the worse half fell from about 1.6 to 0.5), so it is dropped.

**New ideas to compare**, all on 2013-2020 and with the same mark as before (IR in the worse half; best average over the
trading rules first, then the best rule):

1. *Net design*, 2 random starts each: (a) the round 2 GRU target, (b) `own`: learn each stock's own move after
   removing shared market movements, (c) `own` + stocks may look at each other, (d) `own` + recent years count more
   (half-life 4 years). Each net also gets a short extra lesson on the 800 largest companies for the large-cap track.
2. *Blend*: the winning design with 6 random starts, alone or averaged with the round 1 trees + nets and the round 2 GRU.
3. *Portfolio*: the old top-K rules against the risk-model rules. A rule may hold at most 300 stocks on average, so it
   stays usable (400-700 stocks looked even better on the old scores, but nobody runs that many with 10 million CNY).
4. *Brake*: hold less when the market has been wild (20-day swings above 20% a year), cash earning nothing. Adopted only
   if it raises the Sharpe ratio in both halves of 2013-2020.
5. *Mix*: half the money in each track. Reported, not chosen by result.

*Change made after seeing step 1, before step 2:* the three `own` designs were tied (average marks 3.2 to 3.3 for large
caps, 5.7 to 6.0 for all market, 2 random starts each), so picking one is mostly luck. Both track winners (`cross`, large
caps; `recent`, all market) get 6 random starts, and "both together" joins the blends as an extra candidate.

*Bug fixed before step 2 was seen:* the account is meant to stay at 10 million CNY, but the risk-model portfolio's own
estimate of trading costs shrank as the account grew, so it traded about twice as much after a 14-fold gain. Costs
were always charged correctly, and rounds 1 and 2 use another simulator without this bug. Step 1 was repeated with the fix.

**2021-2026 is no longer a clean test.** It has been opened for rounds 1 and 2 and its years are known. Round 3 gets one
look, for the finalists only, reported whatever it says and labelled as a second look. A round 3 recipe replaces an old
one only if it is better on 2013-2020; the second look may stop a change, but never pick between round 3 recipes.
**The only clean test left is the future:** the final models are frozen and saved, and days after 2026-12-21 decide.

**Luck check:** every finalist gets a 90% range from re-shuffled blocks of days, a correction for the number of recipes
tried, and the spread between single random starts.

## Round 3: results on 2013-2020

**Step 1, net design** (2 random starts each; average mark over 36 portfolio rules for all market, 18 for large caps):

| What the net learns | Large caps | All market |
|---|---|---|
| (a) raw return rank, as in round 2 | 1.54 | 4.82 |
| (b) `own`: each stock's own move | 3.25 | 5.91 |
| (c) `cross`: own move, stocks look at each other | **3.36** | 6.03 |
| (d) `recent`: own move, recent years count more | 3.33 | **6.15** |

**Learning a stock's own move is the big step; (b), (c) and (d) are tied.** Why it helps: most of a stock's return comes from
movements it shares with others. A net that learns raw returns spends its effort on guessing those, and the
risk-model portfolio then cancels them anyway. The new target asks only for the part the portfolio can keep.

**Too good to be true?** A jump this big is suspicious, so we looked for hidden knowledge of the future:

- `scripts/check_no_future.py` deletes everything after a chosen day and rebuilds all inputs. For 2018-06-29 and
  2020-03-31, all 199 features, the price paths and the risk model came out exactly the same (difference 0).
- The signal fades smoothly over about 15 days, without the spike on one day that a leak would leave.
- It is a **quick** signal that must be traded the next day, unlike the older ones. Points a year above the benchmark, for
  the finalists of step 2:

  | Orders placed | on time | 1 day late | 5 days late | 20 days late |
  |---|---|---|---|---|
  | Large caps | 29.8 | 19.8 | 1.6 | -6.9 |
  | All market | 54.7 | 38.3 | 13.8 | -1.3 |

- The dated CSI300 list has exactly 300 members every day, and holding them all earns no more than the index.

**Step 2, blend and portfolio** (6 random starts; average mark, best in brackets; "own-move" = the step 1 winners):

| Score | Large caps, risk model | Large caps, top K | All market, risk model | All market, top K |
|---|---|---|---|---|
| Round 1 trees + nets | 0.32 (0.73) | 0.22 (0.71) | 4.56 (5.41) | 2.48 (3.76) |
| Round 2 GRU | 1.50 (1.87) | 0.98 (1.53) | 4.88 (5.80) | 2.11 (3.47) |
| Own-move net, track winner | 3.45 (3.77) | 2.63 (3.36) | **6.17 (7.00)** | 2.41 (4.19) |
| Own-move nets, both | **3.52 (3.86)** | 2.67 (3.36) | 6.16 (6.98) | 2.46 (4.29) |
| Own-move nets, both + GRU | 2.96 (3.44) | 2.20 (3.09) | 5.66 (6.43) | 2.35 (4.13) |

Mixing in the old scores made things worse. **Finalists:**

| | Score | Portfolio (`Rule`) | Stocks held | Buys + sells a year |
|---|---|---|---|---|
| Large caps | `cross` + `recent` nets | risk 10, horizon 8 days, at most 2 points above the index weight | 48 | 62x the account |
| All market | `recent` nets | risk 100, horizon 4 days, at most 0.5 points above | 272 | 54x the account |

**Step 3, brake** (Sharpe ratio in 2013-16 / 2017-20): large caps 1.64 / 1.91 without, 2.15 / 1.92 with it, so by the rule it
is **adopted for large caps** (the second half is a tie, the worst fall shrinks from 41% to 21%). All market 2.82 / 1.20
without, 3.61 / 0.93 with it: **not adopted**.

**Fixed before opening 2021-2026** (2026-12-23): a new recipe replaces the old one in its track only if, in the second look,
(1) its IR after costs is at least the old recipe's (large caps 1.11, all market 1.21), and (2) it still beats its benchmark
with double costs. Otherwise the old recipe stays and the new one is only paper traded.

## Round 3: the second look at 2021-2026

| After costs | Return a year | Above the benchmark | Swings around it | Worst drawdown | IR | Old recipe's IR | Verdict |
|---|---|---|---|---|---|---|---|
| All market | 16.9% | +9.1 points | 5% | -35% | **1.80** | 1.21 | **replaces the old one** |
| Large caps | 4.7% | +6.5 points | 8% | -33% | 0.79 | **1.11** | **old one stays**; paper traded only |
| Large caps with the brake | 3.5% | | | -34% | | | the brake did not help |

Points above the benchmark under stress:

| | Base | Double costs | One day late | No fills on limit days | 5 CNY minimum fee | 1M CNY, 5 CNY minimum | 100M CNY |
|---|---|---|---|---|---|---|---|
| All market | 9.1 | 7.2 | 5.6 | 7.2 | 8.8 | **1.7** | 8.0 |
| Large caps | 6.5 | 4.1 | 3.9 | 5.1 | 6.4 | 7.9 | 5.0 |

By year (points above the benchmark):

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| All market | +15.2 | +9.8 | +6.5 | +11.1 | +19.9 | +0.4 |
| Large caps | +5.8 | +4.6 | -0.5 | +10.0 | +3.7 | +14.8 |

**How sure is this?** (`reliability.py look` and `compare`)

- All market: 90% range of the IR 1.1 to 2.6; the six random starts alone gave 1.55 to 1.85. It beat the old recipe in 93% of
  re-shuffled histories, which is likely but not certain.
- Large caps: 90% range 0.2 to 1.4, single starts 0.64 to 1.11. The old recipe was better in 78% of re-shuffles.
- Best IR that pure luck would give after this many tries: about 1.3. The all-market recipe is above that with 87%
  probability, the new large-cap recipe with 12%.
- Half new all market, half old large caps would have made 15.8% a year with a worst drawdown of -23% and an IR of 1.65. Reported, not
  chosen.

**A small account cannot use the new all-market recipe.** With 1 million CNY its many small orders each pay the 5 CNY minimum fee
and must be rounded to 100 shares, which leaves 1.7 points a year. The bolder recipe still earned 15.6 points at that size.

## Round 4: rules (written 2026-12-25, before any round 4 model was trained)

Question: **do we use the recent years well enough?** The market of 2021-2026 is not the market of 2013-2020 (small-company
crash and new exchange rules in 2024, the rally after September 2024).

**What was true before this round.** The *models* already learn from recent years: they are re-trained every year on everything
known by then, and the frozen ones have seen data up to December 2026. But two things lean on old years: the *recipes*
were chosen on 2013-2020 only, and in training a day in 2009 counts as much as a day in 2025.

**Step 1, how fast does a model age?** The `cross` net trained on data up to 2020 only, never updated, scores 2021-2026,
against the same net re-trained every year. Only an explanation; nothing is chosen from it.

**Step 2, new designs.** All start from `cross` (own-move target, stocks look at each other), 3 random starts, years 2016-2026:

| Name | What is different |
|---|---|
| `fresh4`, `fresh2` | a day 4 (or 2) years back is drawn half as often as a recent one |
| `last5` | learns from the last 5 years only |
| `tune` | learns from all years, then a short extra lesson on the last 2 years |
| `twice` | re-trained every January and July instead of every January |
| `quick` | learns the moves over 2, 5 and 10 days instead of 5, 10 and 20 |
| `long` | reads 120 days of prices instead of 60 |
| `state` | is told what the market is like (swings, breadth, small against large companies, ...) and can weigh its inputs by it |
| `top` | extra reward for getting the best-scored stocks right, since we can only buy, not bet against stocks |
| `trees-own`, `mlp-own` | round 1's trees and plain nets, taught the own-move target |

They compete with the old scores (`cross`, `recent`, round 1, round 2 GRU) and three blends: all nets of this family; those
plus `trees-own` and `mlp-own`; everything.

**Step 3, choosing year by year.** For each year from 2021 to 2026 the recipe is chosen with the **five years before it** and
then trades that year: 2021 is traded with the winner of 2016-2020, 2026 with the winner of 2021-2025. First the score with the
best average IR over all portfolio rules, then its best rule (at most 300 stocks), as in round 3. The six years are joined
into one result. Changing the recipe costs a full exchange of the portfolio (0.4%). This judges the *way of choosing*, and
every number in it was made without knowing the year it is judged on. The recipe for 2027 is the winner of 2022-2026.

**Verdict, fixed now:** round 4 is worth its own paper trading account in a track if, over 2021-2026, (1) the joined result's IR
after costs is at least that of the track's best recipe so far (all market 1.80, large caps 1.11), and (2) it still beats its
benchmark with double costs. Choosing on 3 or 4 years instead of 5 is reported, not used.

**Weak spots, known now:** these years have been opened three times, and whoever writes this list knows how they went.
So this can show that a recipe is *not* better, but only future days can prove that one is.

## Round 4: results

**Step 1, how fast does a model age?** Same `cross` nets (3 random starts), same trading rules as round 3. IC = rank correlation
between the scores and each stock's own move over the next 10 days; 0.05 is already useful.

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | IR 2021-2026 |
|---|---|---|---|---|---|---|---|
| All market, re-trained every year | 0.097 | 0.096 | 0.079 | 0.086 | 0.099 | 0.081 | 1.53 |
| All market, stopped in 2020 | 0.097 | 0.090 | 0.072 | 0.079 | 0.089 | 0.064 | 1.36 |
| Large caps, re-trained every year | 0.060 | 0.067 | 0.035 | 0.083 | 0.061 | 0.107 | 0.65 |
| Large caps, stopped in 2020 | 0.060 | 0.064 | 0.017 | 0.072 | 0.054 | 0.081 | 0.63 |

**Recent data matters, but most of what works is old.** A net that saw nothing after 2020 is worse in every later year and loses
22 to 25% of its skill by 2026. Yet it keeps the other three quarters: people's habits, which the signal lives on, change slowly. In
money the difference is small and could be luck.

**Step 2, which design?** (IR after costs, 2021-2026, average over all risk-model rules; nothing was chosen from this table)

| Score | All market | Large caps | | Score | All market | Large caps |
|---|---|---|---|---|---|---|
| `fresh2` | **2.41** | 0.45 | | `twice` | 1.47 | 0.83 |
| `fresh4` | 1.86 | **1.02** | | `long` | 1.19 | 0.72 |
| `recent` (round 3) | 1.72 | 0.98 | | `state` | 1.52 | 0.72 |
| `tune` | 1.67 | 1.01 | | `top` | 0.76 | -0.48 |
| `cross` (round 3, the parent) | 1.40 | 0.70 | | `quick` | 0.55 | 0.02 |
| gru (round 2) | 1.40 | 0.71 | | `trees-own` / `mlp-own` | 0.82 / 0.51 | -0.15 / -0.18 |
| round 1 | 1.38 | -0.10 | | `last5` | 0.69 | 0.03 |
| | | | | blends: nets / + own / everything | 1.32 / 1.21 / 1.11 | 0.67 / 0.45 / 0.54 |

- **Weighing recent years more helps; throwing old years away hurts.** `last5` never sees the older years (and so also trains for
  fewer steps) and is among the worst.
- Cleverer nets (`long`, `state`), re-training twice a year and learning faster moves (`quick`) brought little or nothing. Blending
  everything was no better than the plain parent.

**Step 3, choosing year by year.** Each year was traded with the winner of the five years before it:

| After costs, 2021-2026 | Return a year | Above the benchmark | Worst drawdown | IR | IR with double costs | Needed | Verdict |
|---|---|---|---|---|---|---|---|
| All market | 21.0% | +13.0 points | -34% | **2.59** | 2.25 | 1.80 | **passes** |
| Large caps | 5.9% | +7.6 points | -23% | 0.70 | 0.66 | 1.11 | **fails**, round 2's GRU stays |

| Points above the benchmark | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| All market | +23.1 | +9.6 | +11.1 | +16.4 | +24.2 | +4.4 |
| Large caps | +11.9 | +11.0 | +3.5 | +11.9 | -11.4 | +15.4 |

- All market: `fresh2` won **every** choosing window, already on 2016-2020 alone, with nearly the same portfolio rule. So the gain comes
  from the new training, not from hopping between recipes. Choosing on 3 or 4 years gives 2.65 and 2.63; the same procedure with the old scores only, 1.87.
- Large caps: a different winner every few years, and none keeps its lead. Choosing on recent years did not help there (3 years: 0.83, 4 years: 0.90).
- The recipe for 2027 by the rule: all market `fresh2` with risk 100, horizon 2 days, at most 1 point above the average weight
  (about 280 stocks).

**Trying to break the all-market result** (`round4.py stress` and `compare`, `round4_checks.py`, `check_training.py`)

| Test | Result |
|---|---|
| All prices from January 2023 on scrambled, targets rebuilt, the 2023 net trained again | the same scores (correlation 1.00000): **nothing from the future was used** |
| Three new random starts | IR 2.28 instead of 2.59: the first three were a bit lucky |
| All six starts together | **20.2% a year, IR 2.42**, worst drawdown -35%: the fairest estimate |
| Neighbouring settings, same rule: weight halves never / every 4 / 3 / 2 / 1 years | 1.84 / 2.15 / 2.36 / 2.62 / 2.53: a smooth hill, not a lucky spike |
| Every order one day late | 1.85 (six starts 1.66) |
| No fills on limit days / 100 million CNY | 2.35 / 2.59 |
| 1 million CNY, 5 CNY minimum fee | 7.6 points above the average stock instead of 13: small accounts are still better off with round 1 (15.6) |
| Is the gain bunched in January, where a leak would sit? | no, spread over the year |
| Is it a bet on small companies? | no, it leans on them less than its parent |
| Do a few stocks carry it? | no, without the best 50 it keeps 77% |
| Redrawn histories | 90% range of the IR 1.8 to 3.5; better than round 3 in more than 99% of them; pure luck in 972 tries: about 1.3 |

**Why it works better: mostly because it trades less.** Points a year above the average stock (six starts):

| | Before costs | Trading costs | After costs | Buys + sells a year |
|---|---|---|---|---|
| Round 3 recipe | 16.4 | 7.5 | 8.9 | 52x the account |
| Round 4 recipe | 16.9 | 5.1 | 11.9 | 35x the account |

The new nets' scores change more slowly, and the portfolio rule chosen for 2024 to 2026 is calmer too. Of the 3 points gained, about
2.4 are saved costs and 0.5 better picks. (Simple sums of daily gains, so slightly different from the yearly returns above.)

**What to keep in mind.** Round 3 had already shown on these same years that weighing recent days more looks good, so trying
even more of it was not a blind guess. And the lead shrinks: 2026 was the weakest year (+4 to 5 points). Only new days can settle it.

## Paper trading (from 2026-12-24)

**Paper** means only written down: real prices, pretend orders, no money. Four pretend accounts of 10 million CNY follow the old
and the round 3 recipe of both tracks, with **frozen** models (trained up to 2026-12-21, checksums in
`results/paper/frozen.sha256`, checked before every run). They stay frozen for 2027. The large-cap round 3 account uses the brake.

**A fifth account, "All market, round 4", places its first orders on 2026-12-29** (`STARTS` in `scripts/common.py`): `fresh2`, six random
starts, with the portfolio rule chosen for 2027. It starts later than the others instead of being filled in backwards, so nobody can say
it was added with hindsight. Compare it only with its own benchmark. Rehearsed on a copy before switching it on: the four old accounts
came out byte for byte the same with the new code. The frozen nets agree with the ones tested on 2026 about as well as two
consecutive years' nets of this design agree with each other (rank correlation 0.83; from year to year 0.67 to 0.91).

**A sixth account, "Small account of 100,000 CNY", starts on the same day**: [round 5](small-account.md)'s recipe for 2027 (30 main board
stocks, average of `fresh2` and round 1, decides every fifth trading day). It needs no new models. Its list comes from the backtest's own
simulator, run one pretend day further. Rehearsed in the same way: the other five accounts came out byte for byte the same, and over 19
rehearsed days every planned order was carried out the next day, except one sale that was blocked that day and the purchase it was to pay for.
Its benchmark is the average main board stock.

*An account's first day says little:* it buys at the day's average price, while the benchmark counts the whole day.

**It runs by itself on the GPU server.** cron starts `scripts/paper_auto.py` every two hours. When new prices are out it updates the
accounts and writes the next shopping lists. Each trading day it emails the results, the trades and the next orders (usually
during the night in China, before the opening), and every Saturday a summary. It sends a message if the accounts cannot be brought
up to date for a day. No email by the morning after a trading day means that something is wrong.

**Prices come from two places** (`scripts/backup_days.py`). The main source (one download a day with the whole history) was too late
for the next opening on 16 of the 159 weekdays since May 2026. So each evening the day's prices of all stocks are also saved from a
public quote service. If the main source still lacks a day at 05:00 China time, the saved prices are put behind its last day. Once
it catches up, it is used again, and `backup.csv` records how well the two agreed.
Checked on 2026-12-18 and 2026-12-21, where both exist: all 5,200 stocks were there, with the same prices, trading values and
dividends (apart from rounding). Shopping lists for 2026-12-21 made with two backup days share 96 to 100% of their stocks with the
originals, and 0 to 4% of the money sits elsewhere: rounding in the last digit decides some near-ties. The first list (for
2026-12-24) was made from backup prices nine hours before the opening.

Written down so that nothing can be prettied up later:

- `weights-<date>.csv`: each day's lists, never overwritten. `lists.csv`: when they were made. A list made after the market opened
  could not have been traded in time; the report counts those days.
- `trades-<date>.csv`: what was bought and sold that day, with the price used and the closing price. They add up to the simulator's
  own turnover. `scores-<date>.csv`: score, rank and price move of every stock on that day's lists.
- `backup.csv`: how well backup prices agreed with the main source, one line per day.
- `ledger.csv`: each day's result as first recorded, never changed. `history.csv`: the same from the newest prices. If they drift
  apart, the report says so.

**Two inputs were out of date, fixed before the first pretend order** (`scripts/live_data.py`, paper trading only):

- Since 2026-07-06 ST stocks may move 10% a day, which blinds our price-based ST guess. On 2026-12-21 it missed 71 of the 190 ST
  stocks and wrongly excluded 39 healthy ones. A trial list of the steadier all-market recipe held 16 ST stocks out of 192.
- The share-count file ends in April 2026. For 8.5% of the stocks the company size was more than 10% off.

Names (which say "ST") and share counts now come from a public quote service, saved once a day and used only from that day on. This
is why the start moved from 2026-12-22 to 2026-12-24. The recipes and models did not change.

Rehearsed with the price releases of 2026-12-15, -17 and -21, including a broken-off download: catching up, old lists and
records staying unchanged, ST stocks being sold once the names are known, and the same list as before from the new setup.

Be patient: with a true IR of 1.8 it takes a bit more than a year before luck becomes an unlikely explanation, with 1.1
about three years. Do not tune anything on these days, or they stop being a fair test.

## What to remember

- **Recent years deserve more weight, but old years are still needed** (round 4). Halving a day's weight every 2 years was best; using
  only the last 5 years was among the worst.
- **A better recipe can simply be a calmer one.** Most of round 4's gain is saved trading cost, not better picks.

- **The choosing years flatter, again.** The round 3 all-market IR fell from 7.0 (weaker half of 2013-2020) to 1.8, large caps
  from 3.9 to 0.8. A comparison on past years says which recipe is better far less reliably than its size suggests.
- **A gain on paper can hide in the account size.** The same recipe is good with 10 million CNY and useless with 1 million.

- **Expect much less than the choosing years promise.** The round 1 all-market IR fell from 4.9 (2013-2020) to 1.2. Part is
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
- **Round 1's all-market recipe fits accounts of 1 to 10 million CNY.** Return above the average stock: 16% a year with 1 million CNY, 15% with
  10 million, 9% with 100 million. With 100,000 CNY and minimum fees only 3% is left; use [round 5](small-account.md) there.
- **Trading a day late** costs little in both (15.1% to 12.5%, and 15.4% to 12.5%), so there is no need to rush orders.

## What this does not prove

- After June 2023 no free dated ST list was found. ST status is then guessed from prices and can be some days late. From July
  2026 the guess is poor, and share counts are old from April 2026, so the last months of the 2021-2026 test are less exact.
  How much it matters (measured 2026-12-25): ST is only a filter and sets the price limit, never an input of the models. On the 18 list
  dates of 2019 to 2023-06 the guess alone finds 78% of the ST stocks; the missed ones are 0.5% of all allowed stocks, and 0.2% are
  healthy ones wrongly left out. Round 4 all market, IR by quality of the ST data: official lists (2021 to 2023-06) 3.18, guess (to
  2026-07-03) 2.20, blind guess (since 2026-07-06, 115 days) 3.05. So the result does not rest on the weak months, but a policy
  can hold more missed ST stocks than their share: 16 of 192 in the trial list of 2026-12-21.
- Fills at the day's average price are an assumption. "Strict limits" (no fill at all on days that close at the
  limit) changes little, but real fills in small stocks will be somewhat worse.
- Paper trading has only just begun, and no real money was traded.
- 2021-2026 has been opened for four rounds. It cannot settle anything any more.
- Retraining uses GPUs, so numbers can move slightly between runs.

## How to run it again

Data and panel on any PC; training needs an NVIDIA GPU with 16 GB (about 50 minutes on a server with 10 of them).

```
uv run python studies/a-share-policy-search/scripts/get_data.py     # download, about 600 MB
uv run python studies/a-share-policy-search/scripts/panel.py        # clean tables, 20 s
uv run python studies/a-share-policy-search/scripts/features.py     # 199 inputs per stock and day (GPU)
```

Rounds 1 and 2: `train.py` once per model (names and settings: the comments in `finalists.py` and `results/commands.txt`),
`train_seq.py`, `finalists.py choose`, and `finalists.py lockbox`. PyTorch is not in this project's packages: the GPU
scripts ran with the course-server's own copy. `record_results.py` puts the results in the run log.

Round 3: `targets.py`, `train_net.py` (per design and random start), `round3.py designs`, `choose` and `look`, then
`reliability.py` and `checks.py`. The frozen models are on the course-server in `~/quant-results/frozen-2026-12-21`
and `~/quant-paper` (checksums in `results/paper/frozen.sha256`), not in git.

Round 4: the commands in `results/commands.txt`, then `round4.py age`, `grid`, `walk`, `stress`, `compare`, `round4_checks.py` and
`check_training.py 2023 fresh2 --cross --half-life 2`. The all-market models for 2027 are frozen in `~/quant-results/round4/frozen-2026-12-21`
on the course-server (checksums next to it). The fifth paper trading account uses copies of them.

Paper trading on the course-server, all in `~/quant-paper`:

| What | How |
|---|---|
| see what happened | `auto.log`, and `repo/studies/a-share-policy-search/results/paper/` |
| print the newest daily email | `./mail-setup daily` |
| print the weekly report / send it now | `./mail-setup show` / `./mail-setup report` |
| connect or change the mailbox | `./mail-setup` (typed in by its owner, with an app password; stored in `~/.config`, readable only by them) |
| run it now | `./run` (with `POLICY_HURRY=1` in front: use backup prices at once) |
| stop it | `crontab -e` and delete the `quant-paper` line |
| undo the sixth account | the scripts, lists and records from before it are in `~/quant-results/paper-before-small` |
| undo the fifth account | the scripts, list and records from before it are in `~/quant-results/paper-before-round4` |
| rebuild its Python | `./build-env` (packages: `scripts/paper_requirements.txt`) |

`run`, `build-env`, `mail-setup` and the cron line exist here as copies in `scripts/server/` (they look up the login name, the
server's own copies have it written out). **Copy these three folders from `repo/` to a
PC about once a week**, because they grow every trading day: `studies/a-share-policy-search/results/paper/` (without `auto.*`),
`data/cn_snapshots_live/` (names and share counts; the source only shows today's, so lost days cannot be fetched again) and
`data/cn_days_live/` (backup prices). The two `data/` folders are not in git.

`repo/` there is a copy of `src/qlab` and this study: after changing a script here, copy it over. Large files are in
`/data/course-storage-20261201/<login>/<login>-llamafactory/quant-lab/live`.
If that disk is ever unavailable, `run` uses `/tmp` instead and says so in `auto.log`; the files are then downloaded and rebuilt.
The training files are next to it, in `training/`.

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
