"""Day-by-day trading simulator with A-share rules. Used for every number in this study.

Timeline for day t:
  1. orders decided from scores at the close of day t-1 fill at day t's average price (VWAP)
  2. the account is valued at day t's close
Rule ("top-K with a buffer"): hold K stocks. Sell one only when its rank falls below `keep` x K
(or it stops being tradable by our universe rules); refill from the top. `every` = days between
decisions; `max_swap` = most stocks sold per decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
import pandas as pd
from common import days, ffill, load, meta, price_limit, rolling_mean


@dataclass(frozen=True)
class Costs:
    fee: float = 0.0003  # commission and exchange fees, each side
    min_fee: float = 0.0  # CNY per order; many brokers charge at least 5
    slip: float = 0.0005  # half spread / slippage, each side
    impact: float = 0.5  # x daily volatility x sqrt(order / day's turnover)
    stamp_scale: float = 1.0
    account: float = 1e7  # CNY; sets order sizes for the impact and volume limits
    max_share: float = 0.05  # an order may take at most this share of the day's turnover
    dividend_tax: float = 0.20  # private accounts pay 20% if held under a month, 10% under a year


class Market:
    """Prices and trading permissions, loaded once."""

    def __init__(self, price: str = "vwap", strict: bool = False):
        self.days = days()
        close = load("close")
        self.traded = load("traded")
        self.close = ffill(close).astype(np.float64)
        prev = np.full_like(self.close, np.nan)
        prev[1:] = self.close[:-1]
        fill = load(price)
        self.fill = np.where(np.isfinite(fill), fill, self.close).astype(np.float64)
        limit = price_limit()
        open_, high, low = load("open"), load("high"), load("low")
        with np.errstate(all="ignore"):
            r_open, r_fill = open_ / prev - 1, self.fill / prev - 1
        edge = limit - 0.006  # rounding to 0.01 CNY makes limits inexact
        one_price = high == low
        self.can_buy = self.traded & ~(r_open >= edge) & ~(r_fill >= edge)
        self.can_buy &= ~(one_price & (r_fill > 0.045))
        self.can_sell = self.traded & ~(r_open <= -edge) & ~(r_fill <= -edge)
        self.can_sell &= ~(one_price & (r_fill < -0.045))
        if strict:  # no fill at all on days that end locked at the limit
            with np.errstate(all="ignore"):
                r_close = self.close / prev - 1
            self.can_buy &= ~(r_close >= edge)
            self.can_sell &= ~(r_close <= -edge)
        with np.errstate(all="ignore"):
            ret = np.clip(self.close / prev - 1, -0.3, 0.3)
        self.vol = pd.DataFrame(ret).rolling(20, min_periods=5).std().shift(1).to_numpy()
        self.vol = np.nan_to_num(self.vol, nan=0.03)
        amount = np.nan_to_num(load("amount")) * 1000.0
        self.amount = amount.astype(np.float64)
        self.adv = rolling_mean(self.amount, 20, 1).astype(np.float64)
        last = np.array(meta()["last_row"])
        n = len(self.days)
        self.gone = np.where(last < n - 5, last + 1, n + 1).astype(np.int64)  # first day delisted
        # Mergers pay out the last price. Failures (ST or under 2 CNY at the end) lose half of it.
        raw, st = load("raw_close"), load("st")
        failed = (raw[last, np.arange(len(last))] < 2) | st[last, np.arange(len(last))]
        self.haircut = np.where(failed, 0.5, 0.0)
        self.raw = np.nan_to_num(raw, nan=1e9).astype(np.float64)
        self.dividend = load("dividend").astype(np.float64)
        self.stamp = np.where(self.days < "2023-08-28", 0.0010, 0.0005)

    def row(self, day: str) -> int:
        return int(np.searchsorted(self.days, day))


@nb.njit(cache=True)
def _run(score, t0, t1, K, keep, every, max_swap, close, fill, can_buy, can_sell, vol, amount,
         adv, gone, haircut, raw, dividend, traded, stamp, fee, min_fee, slip, impact, account,
         max_share, tax):  # fmt: skip
    T, N = t1 - t0, score.shape[1]
    shares = np.zeros(N)
    cash = 1.0
    nav, turnover, cost_paid = np.empty(T), np.zeros(T), np.zeros(T)
    count = np.zeros(T, dtype=np.int64)
    lost = 0.0
    last_rank = np.full(N, N)
    weights = np.zeros((T, N), dtype=np.float32)
    for i in range(T):
        t = t0 + i
        base = nav[i - 1] if i else 1.0
        money = account / base  # account size stays constant: profits are withdrawn
        for j in np.flatnonzero(shares):
            cash -= tax * dividend[t, j] * shares[j] * close[t - 1, j]
            if t >= gone[j]:  # delisted
                value = shares[j] * close[t, j]
                cash += value * (1 - haircut[j])
                lost += value * haircut[j]
                shares[j] = 0.0
        if i % every == 0:
            s = score[t - 1]
            order = np.argsort(-np.where(np.isfinite(s), s, -np.inf))
            n_ok = 0
            for j in order:
                if not np.isfinite(s[j]):
                    break
                n_ok += 1
            rank = np.full(N, N)
            for r in range(n_ok):
                rank[order[r]] = r
            worth = cash
            for j in np.flatnonzero(shares):
                if not traded[t - 1, j]:  # halted: keep the last rank
                    rank[j] = last_rank[j]
                last_rank[j] = rank[j]
                worth += shares[j] * fill[t, j]
            held = np.flatnonzero(shares)
            held = held[np.argsort(-rank[held])]  # worst first
            sold = 0
            for j in held:
                if rank[j] < keep * K or sold >= max_swap:
                    break
                if not can_sell[t, j]:
                    continue
                value = shares[j] * fill[t, j]
                room = max_share * amount[t, j] / money
                part = min(1.0, room / value) if value > 0 else 1.0
                if part <= 0:
                    continue
                sale = value * part
                c = max(fee, min_fee / (sale * money)) + slip + stamp[t]
                c += impact * vol[t, j] * np.sqrt(sale * money / max(amount[t, j], 1.0))
                cash += sale * (1 - c)
                cost_paid[i] += sale * c
                turnover[i] += sale
                shares[j] *= 1 - part
                if part >= 1.0:
                    shares[j] = 0.0
                sold += 1
            n_held = len(np.flatnonzero(shares))
            goal = worth / K
            for r in range(n_ok):
                if n_held >= K or cash < goal * 0.2:
                    break
                j = order[r]
                if shares[j] > 0 or not can_buy[t, j]:
                    continue
                if r >= keep * K:
                    break
                value = min(goal, cash / (1 + fee + slip + 0.01))
                value = min(value, max_share * min(adv[t - 1, j], amount[t, j]) / money)
                lot = 100 * raw[t - 1, j] / money  # orders are multiples of 100 shares
                value = np.floor(value / lot + 0.2) * lot
                if value <= 0:
                    continue
                c = max(fee, min_fee / (value * money)) + slip
                c += impact * vol[t, j] * np.sqrt(value * money / max(amount[t, j], 1.0))
                shares[j] = value / fill[t, j]
                last_rank[j] = r
                cash -= value * (1 + c)
                cost_paid[i] += value * c
                turnover[i] += value
                n_held += 1
        total = cash
        for j in np.flatnonzero(shares):
            total += shares[j] * close[t, j]
        for j in np.flatnonzero(shares):
            weights[i, j] = shares[j] * close[t, j] / total
        nav[i] = total
        turnover[i] /= base
        cost_paid[i] /= base
        count[i] = len(np.flatnonzero(shares))
    return nav, turnover, cost_paid, count, lost, weights


def simulate(M: Market, score, start, end, K=50, keep=2.0, every=1, max_swap=None, costs=None):
    """Daily net returns of the policy. `score[t]` = scores known at the close of day t."""
    c = costs or Costs()
    t0, t1 = M.row(start), int(np.searchsorted(M.days, end, side="right"))
    nav, turn, cost, count, lost, weights = _run(
        score.astype(np.float64), t0, t1, K, float(keep), every, max_swap or 10**9,
        M.close, M.fill, M.can_buy, M.can_sell, M.vol, M.amount, M.adv, M.gone,
        M.haircut, M.raw, M.dividend, M.traded, M.stamp * c.stamp_scale, c.fee, c.min_fee, c.slip,
        c.impact, c.account, c.max_share, c.dividend_tax,
    )  # fmt: skip
    out = pd.DataFrame({"nav": nav, "turnover": turn, "cost": cost, "held": count})
    out.index = pd.Index(M.days[t0:t1], name="date")
    out["ret"] = out["nav"] / out["nav"].shift(1, fill_value=1.0) - 1
    out.attrs["lost_to_delisting"] = lost
    return out, weights


def average_return(M: Market, member: np.ndarray, start, end, cap=None, every=20) -> pd.Series:
    """Daily return of owning all `member` stocks, equal- or cap-weighted, without costs.

    Weights are reset every `every` days and drift in between. (Resetting daily would earn a
    bounce of about 4% a year that nobody can collect.)
    """
    t0, t1 = M.row(start), int(np.searchsorted(M.days, end, side="right"))
    out = np.empty(t1 - t0)
    for a in range(t0, t1, every):
        b = min(a + every, t1)
        ok = member[a - 1] & np.isfinite(M.close[a - 1])
        w = ok.astype(np.float64) if cap is None else np.where(ok, np.nan_to_num(cap[a - 1]), 0.0)
        growth = np.nan_to_num(M.close[a - 1 : b] / M.close[a - 1])
        value = growth @ (w / w.sum())
        out[a - t0 : b - t0] = value[1:] / value[:-1] - 1
    return pd.Series(out, index=M.days[t0:t1])


def index_return(M: Market, name: str, start, end) -> pd.Series:
    """Index return including dividends: the published price index + its members' dividends."""
    x = load("index_close")[:, meta()["indexes"].index(name)].astype(np.float64)
    t0, t1 = M.row(start), int(np.searchsorted(M.days, end, side="right"))
    w = np.where(load(f"in_{name}"), np.nan_to_num(load("float_cap")), 0.0)[t0 - 1 : t1 - 1]
    dividends = (w * M.dividend[t0:t1]).sum(1) / w.sum(1)
    return pd.Series(x[t0:t1] / x[t0 - 1 : t1 - 1] - 1 + dividends, index=M.days[t0:t1])


def stats(ret: pd.Series, bench: pd.Series | None = None) -> dict:
    """Yearly return, volatility, Sharpe, worst drawdown; and the same for the excess return."""
    nav = (1 + ret).cumprod()
    out = {
        "ann": nav.iloc[-1] ** (242 / len(ret)) - 1,
        "vol": ret.std() * 242**0.5,
        "sharpe": ret.mean() / ret.std() * 242**0.5,
        "max_dd": (nav / nav.cummax().clip(lower=1) - 1).min(),
    }
    if bench is not None:
        x = ret - bench
        wealth = nav / (1 + bench).cumprod()
        out |= {
            "ex_ann": wealth.iloc[-1] ** (242 / len(ret)) - 1,
            "ir": x.mean() / x.std() * 242**0.5,
            "ex_dd": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
        }
    return {k: float(v) for k, v in out.items()}
