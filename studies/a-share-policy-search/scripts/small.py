"""Trading simulator for a small account (round 5, 100,000 CNY). Notes: ../small-account.md

Same market rules as backtest.py (limits, halts, delistings, stamp duty, dividend tax), plus what
only hurts small accounts: 5 CNY minimum fee, whole lots at the price really paid, half a price
step of slippage, only stocks it is allowed to buy.

Timeline for day t: orders decided at the close of day t-1 fill at day t's average price; the
account is valued at day t's close.
Rule: hold about K stocks. Sell one when it is no longer among the best `band` share of the ranking.
Spend the money on the best-ranked others, 1/K of the account each.

Every recipe is traded in several parallel "lives". Each has its own hidden stocks (it does not
know they exist) and its own weekday for decisions. Their spread shows how much is luck.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

import numba as nb
import numpy as np
import pandas as pd
from backtest import Market
from evaluate import score_matrix
from portfolio import risk_model
from scipy.special import ndtri

LIVES, HIDDEN = 30, 0.20
DEEP = 300  # how many of the best stocks of a day are considered for buying


@dataclass(frozen=True)
class SmallRule:
    K: int = 12
    band: float = 0.20  # keep a stock while it is among the best 20%
    every: int = 1  # days between decisions
    spread: float = 0.0  # how much to avoid stocks that move like those already held


@dataclass(frozen=True)
class SmallCosts:
    account: float = 1e5  # CNY
    fee: float = 0.0003  # commission and exchange fees, each side
    min_fee: float = 5.0  # CNY per order
    slip: float = 0.0003  # slippage, each side
    tick: float = 0.005  # half a price step, CNY per share
    impact: float = 0.5  # as in backtest.py; next to nothing for small orders
    stamp_scale: float = 1.0
    dividend_tax: float = 0.20

    def double(self) -> SmallCosts:
        return replace(
            self, fee=2 * self.fee, min_fee=2 * self.min_fee, slip=2 * self.slip, tick=2 * self.tick
        )


def ranking(groups: tuple[str, ...], member: np.ndarray) -> np.ndarray:
    """Average of several scores (groups count equally) without ties among the best stocks.

    round3.blend caps the values at 2.5 for the risk model, so the best 0.6% of a day share one
    value. That does not matter with 290 stocks, but it does with 12.
    """
    total = 0.0
    for g in groups:
        s = pd.DataFrame(np.where(member, score_matrix(g, member), np.nan))
        n = np.maximum(s.notna().sum(axis=1).to_numpy(), 1)[:, None]
        total = total + ndtri((s.rank(axis=1).to_numpy() - 0.5) / n)
    return total.astype(np.float32)


def prepare(score: np.ndarray, allowed: np.ndarray) -> dict:
    """Daily ranking among the allowed stocks: share from the top (0 = best) and the best ones."""
    s = pd.DataFrame(np.where(allowed & np.isfinite(score), score, np.nan))
    n = s.notna().sum(axis=1).to_numpy()
    # ties are broken by position, so that a day's ranking has no gaps
    rank = s.rank(axis=1, ascending=False, method="first").to_numpy()
    share = ((rank - 0.5) / np.maximum(n, 1)[:, None]).astype(np.float32)
    order = np.argsort(np.where(np.isfinite(rank), rank, np.inf), axis=1)[:, :DEEP]
    return {"share": share, "order": order.astype(np.int32), "n": n.astype(np.int64)}


def hidden_stocks(n_stocks: int, lives: int = LIVES, share: float = HIDDEN) -> np.ndarray:
    return np.random.default_rng(5).random((lives, n_stocks)) < share


def centered_risk(center: np.ndarray, M: Market):
    """Risk model seen from the benchmark: loadings minus the benchmark's own, and a typical size.

    `center` = benchmark weights per day (known at the close).
    """
    start, loads, own = risk_model()
    away, typical = np.empty_like(loads), np.empty(len(start))
    for k, t in enumerate(start):
        w = center[min(t, len(center)) - 1].astype(np.float32)
        away[k] = loads[k] - w @ loads[k]
        full = (loads[k] ** 2).sum(1) + own[k]
        typical[k] = np.median(full[w > 0]) if (w > 0).any() else np.median(full)
    return start, away, own, typical


@nb.njit(cache=True)
def _run(share, order, n_ok, hidden, phase, t0, t1, K, band, entry, every, spread, z_of, start,
         away, own, typical, close, fill, price, can_buy, can_sell, vol, amount, gone, haircut,
         dividend, traded, stamp, fee, min_fee, slip, tick, impact, account,
         tax):  # fmt: skip
    T, F = t1 - t0, away.shape[2]
    nav, turnover, paid = np.empty(T), np.zeros(T), np.zeros(T)
    held_n, orders, invested = np.zeros(T), np.zeros(T), np.zeros(T)
    weights = np.zeros((T, 4 * K + 10), dtype=np.float32)
    names = np.full((T, 4 * K + 10), -1, dtype=np.int32)
    ids = np.full(4 * K + 10, -1, dtype=np.int64)  # stocks held
    units = np.zeros(4 * K + 10)
    leave = np.zeros(4 * K + 10, dtype=np.bool_)  # wants to be sold as soon as possible
    m, cash = 0, 1.0
    tilt = np.zeros(F)
    for i in range(T):
        t = t0 + i
        base = nav[i - 1] if i else 1.0
        money = account / base  # CNY per unit; the account stays at its size, profits leave
        q = 0
        while q < m:
            j = ids[q]
            cash -= tax * dividend[t, j] * units[q] * close[t - 1, j]
            if t >= gone[j]:  # delisted
                cash += units[q] * close[t, j] * (1 - haircut[j])
                m -= 1
                ids[q], units[q], leave[q] = ids[m], units[m], leave[m]
                continue
            q += 1
        work = (i + phase) % every == 0 or i == 0
        worth = cash
        for q in range(m):
            j = ids[q]
            worth += units[q] * fill[t, j]
            if work and traded[t - 1, j]:  # a halted stock keeps its place
                s = share[t - 1, j]
                leave[q] = not (s <= band)  # also true when it has no score any more
        q = 0
        while q < m:
            j = ids[q]
            if not leave[q] or not can_sell[t, j]:
                q += 1
                continue
            value = units[q] * fill[t, j]
            c = max(fee, min_fee / (value * money)) + slip + tick / price[t, j] + stamp[t]
            c += impact * vol[t, j] * np.sqrt(value * money / max(amount[t, j], 1.0))
            cash += value * (1 - c)
            paid[i] += value * c
            turnover[i] += value
            orders[i] += 1
            m -= 1
            ids[q], units[q], leave[q] = ids[m], units[m], leave[m]
        goal = worth / K
        if work and cash > 0.5 * goal and n_ok[t - 1] > 0:
            top = min(order.shape[1], int(max(entry * n_ok[t - 1], 3 * K)), n_ok[t - 1])
            k = min(np.searchsorted(start, t, side="right") - 1, len(start) - 1)
            used = np.zeros(top, dtype=np.bool_)
            for _ in range(top):
                if cash <= 0.5 * goal or m >= len(ids):
                    break
                if spread > 0:
                    tilt[:] = 0.0
                    for q in range(m):
                        for f in range(F):
                            tilt[f] += away[k, ids[q], f] / K
                best, best_r = -1e18, -1
                for r in range(top):
                    if used[r]:
                        continue
                    j = order[t - 1, r]
                    if share[t - 1, j] > band:
                        break
                    bad = hidden[j] or not can_buy[t, j]
                    for q in range(m):
                        bad = bad or ids[q] == j
                    if bad or 100 * price[t, j] / money > 1.35 * goal:  # one lot is too much
                        used[r] = True
                        continue
                    if spread == 0:
                        best_r = r
                        break
                    both, alone = 0.0, own[k, j]
                    for f in range(F):
                        both += tilt[f] * away[k, j, f]
                        alone += away[k, j, f] ** 2
                    gain = z_of[r] - spread * (2 * both + alone / K) / typical[k]
                    if gain > best:
                        best, best_r = gain, r
                if best_r < 0:
                    break
                used[best_r] = True
                j = order[t - 1, best_r]
                lot = 100 * price[t, j] / money
                c = slip + tick / price[t, j]
                c += impact * vol[t, j] * np.sqrt(goal * money / max(amount[t, j], 1.0))
                able = (cash - min_fee / money) / (1 + fee + c)
                n_lots = min(max(np.floor(goal / lot + 0.5), 1.0), np.floor(able / lot + 1e-9))
                if n_lots < 1:
                    continue
                value = n_lots * lot
                if value < 0.4 * goal:
                    continue
                c += max(fee, min_fee / (value * money))
                cash -= value * (1 + c)
                paid[i] += value * c
                turnover[i] += value
                orders[i] += 1
                ids[m], units[m], leave[m] = j, value / fill[t, j], False
                m += 1
        total = cash
        for q in range(m):
            total += units[q] * close[t, ids[q]]
        for q in range(m):
            names[i, q] = ids[q]
            weights[i, q] = units[q] * close[t, ids[q]] / total
        nav[i] = total
        invested[i] = 1 - cash / total
        turnover[i] /= base
        paid[i] /= base
        held_n[i] = m
    return nav, turnover, paid, held_n, orders, invested, names, weights


class SmallMarket(Market):
    """Market plus the price really paid per share on each day."""

    def __init__(self, price: str = "vwap", strict: bool = False):
        super().__init__(price, strict)
        self.price = self.raw * self.fill / self.close
        self.price = np.where(np.isfinite(self.price), self.price, 1e9)


def live(M, ready, risk, rule: SmallRule, start, end, costs=None, hidden=None, phase=0, entry=0.05):
    """One life. Returns a table of daily results, the names held and their weights."""
    c = costs or SmallCosts()
    t0, t1 = M.row(start), int(np.searchsorted(M.days, end, side="right"))
    first, away, own, typical = risk
    N = len(M.gone)
    hidden = np.zeros(N, dtype=bool) if hidden is None else hidden
    # bell-curve value of the r-th best of about 3,000 stocks
    z = ndtri(1 - (np.arange(DEEP) + 0.5) / float(np.median(ready["n"][t0:t1])))
    res = _run(
        ready["share"], ready["order"], ready["n"], hidden, phase, t0, t1, rule.K, rule.band, entry,
        rule.every, rule.spread, z, first, away, own, typical, M.close, M.fill, M.price, M.can_buy,
        M.can_sell, M.vol, M.amount, M.gone, M.haircut, M.dividend, M.traded,
        M.stamp * c.stamp_scale, c.fee, c.min_fee, c.slip, c.tick, c.impact, c.account,
        c.dividend_tax,
    )  # fmt: skip
    out = pd.DataFrame(
        dict(zip(("nav", "turnover", "cost", "held", "orders", "invested"), res[:6], strict=True)),
        index=pd.Index(M.days[t0:t1], name="date"),
    )
    out["ret"] = out["nav"] / out["nav"].shift(1, fill_value=1.0) - 1
    return out, res[6], res[7]


def with_tomorrow(M: SmallMarket) -> SmallMarket:
    """The market plus one pretend day on which every price stays the same.

    Trading that day too shows what the rule wants next (paper.py makes its order list this way).
    """
    out, last = copy(M), len(M.days) - 1
    out.days = np.append(M.days, str(np.busday_offset(M.days[last], 1)))
    for name in ("close", "vol", "amount", "traded", "stamp"):
        a = getattr(M, name)
        setattr(out, name, np.concatenate([a, a[last:]]))
    for name, day in (("fill", M.close), ("price", M.raw)):  # today's closing price
        setattr(out, name, np.concatenate([getattr(M, name), day[last:]]))
    out.can_buy = np.concatenate([M.can_buy, M.traded[last:]])
    out.can_sell = np.concatenate([M.can_sell, M.traded[last:]])
    out.dividend = np.concatenate([M.dividend, np.zeros_like(M.dividend[last:])])
    return out
