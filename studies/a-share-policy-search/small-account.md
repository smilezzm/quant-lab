# Round 5: the best policy for an account of 100,000 CNY

Rounds 1 to 4 were made for an account of 10 million CNY. This round asks the same question for 100,000 CNY.

## Result in short

After all costs, 2021 to 2026-12-21, 100,000 CNY, main board stocks only. Averages over 30 parallel lives (explained below):

| Policy | Return a year | Average stock / index | Worst drawdown | IR | Verdict |
|---|---|---|---|---|---|
| **New: all main board stocks, recipe chosen every year** | **22%** | 6.7% | **-26%** | **1.57** | **passes all three tests** |
| Same way of choosing, but only with the old scores | 20% | 6.7% | -38% | 1.12 | |
| Round 1's 100 stocks, squeezed into 100,000 CNY | 10% | 6.7% | -41% | 0.37 | too many tiny orders |
| Large caps, newly chosen | 9% | -1.6% (CSI300) | -35% | 0.68 | fails: round 2's is steadier |
| Large caps, round 2 (GRU, 30 stocks) at this size | 9% | -1.6% (CSI300) | -20% | 0.78 | stays, but about 1,200 orders a year |
| Index funds: CSI300 / CSI500 / CSI1000 | -1.8% / 2.0% / 0.1% | | -41% / -40% / -46% | | |

**The recipe for 2027** (winner of 2022-2026, by the rule fixed before):

- **Score:** the average of round 4's `fresh2` nets and round 1's trees + nets. All of them are already frozen and running in paper trading.
- **Hold 30 stocks**, about 3,300 CNY each, main board only. A stock above 45 CNY a share is too expensive: one lot would be more than its place.
- **Decide once a week** (every fifth trading day). Sell a stock only when it falls out of the best 35% of the ranking (about place 1,000 of
  3,000). Spend the money on the best-ranked stocks not yet held.
- About 490 orders a year, all on one day a week, so about 10 on such a day; trading costs about 5% of the account a year.

It is the sixth pretend account in paper trading ("Small account of 100,000 CNY"), with its first orders on 2026-12-29.

**What to expect:** about 14 points a year above the average stock *if the future is like 2021-2026*, with a 90% range of 7 to 20 points, and a
fall of 30% at some point. The same recipe applied to all of 2021-2026 would show 35% a year, but that is hindsight: it was chosen
because it did well in those years. Do not expect it.

**Corrected on 2026-12-25, hours after the first version.** The first version ranked the stocks with a function from round 3 that caps the best
scores, so on a normal day 18 stocks shared the top value and the account bought them in the order of their stock codes. That does not
matter with 100 or more stocks, but it does with 12: only 7 of the best 12 stayed the same without the ties. It was found while
preparing paper trading. Everything after the training was run again with unchanged rules, and all numbers here are from the second run. The
result hardly moved (first version: 22.0% a year, IR 1.59, worst drawdown -29%), and the verdicts are the same. **The recipe for 2027 did
change:** the first version held 12 stocks and checked daily. The old numbers are in the git history (commit `b4f607c`).

## Why a small account needs its own recipe

| | 10 million CNY | 100,000 CNY |
|---|---|---|
| Stocks it may buy | all boards | **main board only**: about 3,000 of 5,000 stocks. STAR (688) needs 500,000 CNY and ChiNext (300, 301) an average of 100,000 CNY over 20 trading days, both also two years of experience |
| Minimum fee of 5 CNY per order | does not matter | matters below about 17,000 CNY per order: 0.05% of a 10,000 CNY order, 0.5% of a 1,000 CNY order |
| Lots of 100 shares | do not matter | one lot of a 90 CNY stock costs 9,000 CNY |
| Moving the price with its own orders | a real cost | nothing |
| 100 to 290 stocks | fine | impossible: 5 to 30 stocks at most, so **luck plays a much bigger part** |

## Rules (written 2026-12-25, before any round 5 model was trained or any small account was simulated)

**What was known.** Everything in the README, including how all older scores did in 2021-2026 with 30, 50 and 100 stocks at 10 million CNY
(`results/round4-grid-all.csv`: `fresh2` was the best of them). So 2021-2026 is not a clean test. It can show that a recipe is
*not* good; only new days can prove that one is.

**Trading assumptions**, stricter than before where a small account is concerned (`scripts/small.py`):

- Main board only, no ST stocks, the same liquidity rules as before. ChiNext is reported as an extra, not chosen.
- 0.03% commission and fees, **at least 5 CNY per order**; stamp duty and 20% dividend tax as before.
- Half a price step (0.005 CNY per share) plus 0.03% slippage. This makes cheap stocks as expensive to trade as they really are.
- Whole lots of 100 shares at the price really paid; a stock whose lot is too big for the account is skipped; leftover cash earns nothing.
- Orders are filled the next day at the average price. Tested as well: at the opening, at the close, one day late.
- The account stays at 100,000 CNY (profits are withdrawn), so the result is about this size and not about a larger one later.

**Against luck: 30 parallel lives.** With 10 stocks, one lucky pick can make a bad recipe look good. So every recipe is traded 30
times. Each life has a different fifth of all stocks hidden from it and does its weekly work on a different weekday. A recipe's mark is the
*average* IR of its 30 lives. The spread between the lives shows how much luck one real account would have.

**Portfolio rules to compare:** number of stocks (5, 8, 12, 20, 30); how far a stock may fall in the ranking before it is sold (`band`); daily
or weekly decisions; `spread`: whether to avoid stocks that move like those already held, using the risk model.
(Its strengths, 0, 3 and 10, were settled after a trial with old scores on 2013-2020.)

**Scores to compare:**

- *Old ones*: round 1, GRU, `cross`, `recent`, `fresh4`, `fresh2`, `tune`.
- *New ones*, all giving recent years much more weight (half-life 2 years), 6 random starts. A small account cannot cancel shared market
  movements with 290 stocks, so perhaps it should learn plain returns again, or slower moves that need less trading:

| Name | Learns | Over the next |
|---|---|---|
| `raw2` | plain return rank | 5, 10, 20 days |
| `slow2` | own move | 10, 20, 40 days |
| `rawslow2` | plain return rank | 10, 20, 40 days |
| `main2` | own move, main board stocks only | 5, 10, 20 days |
| `trees2` | plain return rank (LightGBM) | 5, 10, 20 days |

- *Blends*, fixed now: `fresh2` + round 1; `fresh2` + GRU; `fresh2` + `raw2`; all new nets + `fresh2`; those + `trees2` + round 1.

**Two tracks** as before: all main board stocks (against their average), and CSI300 members on the main board (against the CSI300).

**Choosing, year by year** as in round 4: each year 2021-2026 is traded with the winner of the five years before it. The winner is the
combination of score and rule with the best average mark of *itself and its direct neighbours* (one step in number of stocks, band or spread),
so that a lucky spike cannot win. Changing the recipe costs 0.4%.

**Market brake** (tested last, on the winner only): hold half when the average stock is below its 120-day average, or the volatility brake of
round 3. Adopted only if it raises the Sharpe ratio in 2016-2018 *and* in 2019-2020.

**Verdict, fixed now.** A recipe is worth recommending for paper trading at 100,000 CNY if, over 2021-2026, (1) its average IR beats that of the
old recipes run at this size under the same rules, (2) it still beats its benchmark with double costs, and (3) at least 90% of
its lives beat the benchmark. For comparison also reported: simply holding index funds (CSI300, CSI500, CSI1000), and switching
between them.

## Results

17 scores x 120 rules for all main board stocks and 17 x 90 for large caps, each traded in 30 lives: 107,100 pretend accounts.

**Which score?** (IR, average over all rules / best with its neighbours; nothing was chosen from the right-hand columns)

| Score, all main board stocks | 2016-2020 | 2021-2026 |
|---|---|---|
| `slow2` (new) | 2.81 / 4.11 | **1.73 / 2.17** |
| `fresh2` + round 1 | 2.72 / 3.85 | 1.32 / 2.13 |
| all new nets + `fresh2` | 2.87 / 4.20 | 1.28 / 1.82 |
| `main2` (new) | 2.58 / 3.77 | 1.26 / 1.65 |
| everything new + round 1 | 2.78 / 3.99 | 1.25 / 1.74 |
| `fresh2` (round 4) | 2.81 / 4.14 | 1.17 / 1.49 |
| round 1 | 2.73 / 3.69 | 1.12 / 1.70 |
| GRU | 2.11 / 3.12 | 0.78 / 1.31 |
| `trees2` (new) | 1.88 / 2.86 | 0.78 / 1.19 |
| `rawslow2`, `raw2` (new) | 2.55, 2.50 | 0.57, 0.41 |

- **Slower is better for a small account.** `slow2` learns moves over 10 to 40 days. With daily checks it trades about 17 times the
  account a year, `fresh2` + round 1 about 29 times.
- **Learning plain returns was a dead end**, even though a small account cannot cancel market movements. So was `trees2`.

**Which rule?** All main board stocks, average over all scores:

| | Number of stocks 5 / 8 / 12 / 20 / 30 | Keep while in the best 5% / 10% / 20% / 35% | Daily / weekly |
|---|---|---|---|
| Points a year above the average stock, 2021-2026 | 13 / 13 / 13 / 12 / 9 | 9 / 12 / 13 / **14** | 11 / 13 |
| IR, 2021-2026 | 0.79 / 0.97 / 1.07 / 1.08 / 0.94 | 0.68 / 0.93 / 1.08 / **1.18** | 0.94 / 1.00 |
| Orders a year | 160 / 270 / 430 / 770 / 1,230 | 900 / 640 / 450 / 320 | 730 / 420 |

- **Patience pays:** keeping a stock until it leaves the best third beats swapping eagerly, in both periods and for nearly every score.
- **How many stocks?** With 5, luck rules. With an eager rule, 30 are too many: every order is only 3,300 CNY and the minimum fee takes 0.15%. With
  a patient rule more stocks are steadier: for the 2027 score, checked weekly, the IR rises from 1.59 (5 stocks) to 2.26 (30), while the
  gain falls only from 27 to 25 points. 30 was the largest number tested, so a little more might do as well; that was not tried.
- **Daily or weekly?** For `fresh2` + round 1 with 12 stocks or more, weekly is as good or better in 2021-2026 with 40% fewer orders. For
  `slow2`, daily is slightly better.
- Avoiding stocks that move alike (`spread`) makes the ride a little smoother but costs return. No clear gain.

**Choosing year by year** (all main board stocks):

| Year | Recipe chosen with the five years before | Average stock | Points above it |
|---|---|---|---|
| 2021 | all new nets + `fresh2`, 30 stocks | +22.9% | +8.3 |
| 2022 | `slow2`, 30 stocks | -5.1% | +16.6 |
| 2023 | round 1, 20 stocks | +4.6% | +32.6 |
| 2024 | `slow2`, 30 stocks | +4.6% | +16.4 |
| 2025 | `slow2`, 30 stocks | +32.2% | +3.6 |
| 2026 | `fresh2` + round 1, 30 stocks, weekly | -12.6% | +11.9 |

It beat the average stock in every year, but not always in absolute terms: 2026 ended about 1% down.

**Trying to break it** (points a year above the benchmark)

| | All main board stocks | Large caps, newly chosen |
|---|---|---|
| Base | 14.2 | 10.5 |
| Double costs | 8.5 | 4.8 |
| Every order one day late | 13.6 | 4.2 |
| Filled at the opening / at the close | 16.0 / 14.4 | 14.6 / 8.4 |
| No fills on limit days | 13.6 | 9.6 |
| Allowed to buy ChiNext too | 13.3 | 11.5 |
| 30,000 / 50,000 CNY | 7.1 / 12.0 | 3.2 / 7.2 |
| 200,000 / 500,000 / 1 million CNY | 15.2 / 16.1 / 15.8 | 13.3 / 13.9 / 13.9 |
| Lives that beat the benchmark | 30 of 30 | 30 of 30 |

- **Below 50,000 CNY it stops being worth it.** The 5 CNY minimum fee eats more than half of the gain.
- **Orders at the opening are fine**, so nobody has to trade during the day. "At the close" can also be done after hours: since 2026-07-06 every
  main board stock can be traded at the closing price from 15:05 to 15:30.
- **ChiNext adds nothing**, so there is no need to open that permission for this recipe.

**Was the choice lucky?** (`round5.py trust`) Other ways to choose, all from the same grid:

| Way of choosing | Return a year | Points above | IR | Worst drawdown |
|---|---|---|---|---|
| 5 years before (the rule) | 21.9% | 14.2 | 1.57 | -26% |
| 3 / 4 years before | 27.1% / 29.1% | 19.1 / 21.0 | 1.68 / 2.04 | -30% / -26% |
| all years since 2016 | 22.8% | 15.1 | 1.94 | -25% |
| without looking at neighbours | 23.0% | 15.3 | 1.69 | -26% |
| at most 12 stocks | 25.4% | 17.5 | 1.29 | -41% |
| at most 12 stocks, checked weekly | 23.7% | 16.0 | 1.16 | -39% |

The last two rows and the split below were added after the main result was known. They answer practical questions and chose nothing. Fewer
stocks earned a little more here, but with much deeper falls.

- Redrawn histories (blocks of 40 days): IR 0.85 to 2.37, 7 to 20 points a year above the benchmark, never below zero.
- The best of 2,040 recipes without any skill would show an IR of about 1.4 by pure luck. The joined result is above that, although it is not
  the best of anything: every year was traded with a recipe chosen before it.
- **Marks shrink a lot after the choice:** the winners had an IR of 2.5 to 4.4 in their choosing years and 0.5 to 3.3 in the year they traded.
- **Half the money in the large-cap recipe is a bad idea here:** 8.9% a year. Two halves of 50,000 CNY pay too many minimum fees.

**Market brakes: not adopted.** Holding half below the 120-day average lowered the Sharpe ratio in both test periods (0.89 to 0.79 and 1.63 to
1.23), and so did the volatility brake. On 2021-2026 they would have cost 9 and 6 points a year.

**Is the simulator right, is there a leak?** (`round5_checks.py`)

- A second simulator, written in plain Python with cash and shares, gives the same result on every day of three test years (largest
  difference 0.000004 percentage points).
- Orders 0 / 1 / 2 / 5 / 10 / 20 days late leave 14.5 / 13.2 / 12.5 / 9.7 / 8.7 / 5.0 points: a slow fade, as a real habit shows. A leak would vanish at once.
- Without the 10 best stocks 88% of the gain is left, without the 50 best 60%. For large caps nothing is left without the 50 best, another
  reason not to trust the new large-cap recipe.
- Four price jumps in the data are errors in the adjustment for dividends. None of the 30 lives held one of those stocks on such a day,
  and none held any stock on a day it moved by more than 25%.

## What this does not prove

- 2021-2026 has now been opened in five rounds. Only new days can prove anything.
- Even with 30 stocks, your own account can end away from the average. In one and the same recipe, eight of ten lives ended 12 to 16 points a year above the
  average stock; a single year can be much further off.
- The orders must really be made: about 10 on one day a week, on the day after the list. Skipping the unpleasant ones changes the recipe.
- Dividend tax is always counted at 20%, which is a little too strict. New share lotteries, which favour small accounts, are not counted at all.
- This is a study, not investment advice.

## How to run it again

On the GPU server, after the steps in the README: `targets.py 40`; `train_net.py --cross --half-life 2` for `raw2` (`--target raw`), `slow2`
(`--horizons 10 20 40`), `rawslow2` (both) and `main2` (`--only-main`), each with `--seeds 0 1 2 3 4 5 --years 2016-2026`;
`train.py --name trees2-all-h<5|10|20> --horizon <5|10|20> --half-life 2 --years 2016-2026`. Then `round5.py` with `tables`, `grid`, `walk`,
`stress`, `brakes`, `trust` and `funds`, and `round5_checks.py`. Training takes about an hour on nine GPUs, the rest about ten minutes.
Results: `results/round5-*.csv`, `results/decision-round5.json`. Copies are on the course-server in `~/quant-results/round5`
(the first version: `~/quant-results/round5-first-version`).
