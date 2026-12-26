"""Risk-aware portfolios: weigh each stock's score against its risk and its trading cost.

The old rule ("hold the top K, equal weights") ignores that stocks move together, so it makes
accidental bets, e.g. on small or calm companies. Here every decision solves a small problem:

    maximize   expected gain  -  risk_aversion / 2 x (risk relative to the benchmark)^2
               -  trading cost / horizon
    subject to weights >= 0, fully invested, no stock above benchmark weight + max_active

Risk model: the main common movements (principal components) of the last 250 days of returns plus
each stock's own noise, re-estimated every 5 days from past prices only.

Trading (fills, limits, costs, delistings, dividend tax) follows backtest.py exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numba as nb
import numpy as np
import pandas as pd
from backtest import Costs, Market
from common import WORK, load, universe
from scipy.special import ndtri

FACTORS, WINDOW, HALF_LIFE, EVERY = 15, 250, 120, 5


@dataclass(frozen=True)
class Rule:
    risk: float = 100.0  # risk aversion: higher = closer to the benchmark
    horizon: float = 20.0  # days a trade is expected to pay off; higher = more trading
    max_active: float = 0.02  # most weight above the benchmark, per stock
    size_pen: float = 0.0  # extra daily risk per unit of size tilt (0 = only the risk model)
    every: int = 1  # days between decisions
    pool: int = 500  # only the best-scored stocks (and holdings) are considered
    flat: bool = False  # expected gain per unit of score: the same for all stocks, or x own noise


@cache
def risk_model() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(first day each estimate may be used, loadings [k, stocks, factors], own variance)."""
    path = WORK / "risk.npz"
    if path.exists():
        z = np.load(path)
        return z["start"], z["load"], z["own"]
    M = Market()
    ret = np.zeros_like(M.close, dtype=np.float32)
    with np.errstate(all="ignore"):
        ret[1:] = np.clip(M.close[1:] / M.close[:-1] - 1, -0.2, 0.2)
    ret = np.nan_to_num(ret)
    decay = 0.5 ** (np.arange(WINDOW)[::-1] / HALF_LIFE)
    decay = np.sqrt(decay / decay.sum())[:, None].astype(np.float32)
    first = M.row("2006-06-01")
    start = np.arange(first, len(M.days) + 1, EVERY)
    loads = np.zeros((len(start), ret.shape[1], FACTORS), dtype=np.float32)
    own = np.zeros((len(start), ret.shape[1]), dtype=np.float32)
    for k, t in enumerate(start):  # uses returns up to day t-1; first decision uses it on day t
        x = ret[t - WINDOW : t] * decay
        _val, vec = np.linalg.eigh(x @ x.T)
        b = x.T @ vec[:, ::-1][:, :FACTORS]  # loading x factor volatility
        total = (x * x).sum(0)
        loads[k] = b
        seen = total[total > 0]
        own[k] = np.maximum(total - (b * b).sum(1), 0.3 * total)
        own[k][total < 0.2 * np.median(seen)] = np.median(own[k][total > 0])
    np.savez(path, start=start, load=loads, own=own)
    return start, loads, own


def normal_scores(score: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Ranks within each day turned into bell-curve values between about -2.5 and 2.5."""
    s = pd.DataFrame(np.where(member & np.isfinite(score), score, np.nan))
    n = s.notna().sum(axis=1).to_numpy()[:, None]
    p = (s.rank(axis=1).to_numpy() - 0.5) / np.maximum(n, 1)
    return np.clip(ndtri(p), -2.5, 2.5).astype(np.float32)


def smooth(z: np.ndarray, half_life: float) -> np.ndarray:
    """Average of a stock's recent scores, newer ones counting more. Calms down trading."""
    if not half_life:
        return z
    keep = 0.5 ** (1 / half_life)
    out, top, weight = np.full_like(z, np.nan), np.zeros(z.shape[1]), np.zeros(z.shape[1])
    for t in range(len(z)):
        ok = np.isfinite(z[t])
        top, weight = top * keep + np.where(ok, z[t], 0.0), weight * keep + ok
        out[t, ok] = (top / np.maximum(weight, 1e-9))[ok]
    return out


@cache
def benchmark_weights(track: str) -> np.ndarray:
    """Cap weights of an index ("csi300", ...) or equal weights of all tradable stocks ("all")."""
    if track == "all":
        w = universe().astype(np.float64)
    else:
        w = np.where(load(f"in_{track}"), np.nan_to_num(load("float_cap")), 0.0).astype(np.float64)
    return (w / np.maximum(w.sum(1, keepdims=True), 1e-9)).astype(np.float32)


@cache
def size_z() -> np.ndarray:
    U = universe()
    x = np.where(U, np.log(load("float_cap")), np.nan)
    with np.errstate(all="ignore"):
        x = (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True)
    return np.nan_to_num(x).astype(np.float32)


@nb.njit(cache=True, fastmath=True)
def _shrink(v, mu, step_cost, w0, hi, out):
    """Best weights for a given "price of money" mu; returns their sum."""
    s = 0.0
    for i in range(len(v)):
        x = v[i] - mu
        up, down = x - step_cost[i], x + step_cost[i]
        x = up if up > w0[i] else (min(w0[i], down))
        x = min(max(x, 0.0), hi[i])
        out[i] = x
        s += x
    return s


@nb.njit(cache=True)
def _prox(v, step_cost, w0, hi, total, out, mu, width):
    """Closest weights to v with a cost for leaving w0, 0 <= w <= hi, summing to `total`.

    `mu` and `width` say where to look first; the search widens by itself when they are off.
    """
    a, b = mu - width, mu + width
    while _shrink(v, a, step_cost, w0, hi, out) < total and a > -10:
        a -= 4 * (b - a)
    while _shrink(v, b, step_cost, w0, hi, out) > total and b < 10:
        b += 4 * (b - a)
    for _ in range(60):
        mu = 0.5 * (a + b)
        s = _shrink(v, mu, step_cost, w0, hi, out)
        if abs(s - total) < 1e-7:
            break
        if s > total:
            a = mu
        else:
            b = mu
    return mu


@nb.njit(cache=True, fastmath=True)
def optimize(alpha, B, own, gap, bench, w0, hi, cost, risk, total, steps):
    """Accelerated proximal gradient. gap = B' x (benchmark weights of stocks outside the pool)."""
    n = len(alpha)
    BT = np.ascontiguousarray(B.T)
    S = BT @ B  # largest squared exposure, by power iteration
    x = np.ones(len(S))
    for _ in range(30):
        x = S @ x
        x /= np.sqrt((x * x).sum())
    L = risk * (1.05 * (x @ (S @ x)) + own.max())
    w, y, t = w0.copy(), w0.copy(), 1.0
    new = np.empty(n)
    c, mu, width = cost / L, 0.0, 0.01
    for _ in range(steps):
        d = y - bench
        g = risk * (own * d + B @ (BT @ d - gap)) - alpha
        last = mu
        mu = _prox(y - g / L, c, w0, hi, total, new, mu, width)
        width = max(2 * abs(mu - last), 1e-6)
        step = new - w
        if (step * (y - new)).sum() > 0:  # overshooting: drop the momentum
            t = 1.0
        t2 = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = new + (t - 1) / t2 * step
        t = t2
        w[:] = new
        if np.abs(step).max() < 1e-6:
            break
    return w


@nb.njit(cache=True)
def decide(score, now, tradable, bench_w, size, loads, own, vol, adv, stamp, account, risk,
           horizon, max_active, size_pen, pool, flat, fee, slip, impact):  # fmt: skip
    """Target weights for tomorrow from what is known at today's close.

    now = current weights, account = its size in CNY. Returns the target weights; halted holdings
    keep their weight.
    """
    N, K = loads.shape
    out = np.zeros(N)
    order = np.argsort(-np.where(np.isfinite(score), score, -np.inf))
    use = now > 0
    for r in range(min(pool, N)):
        if not np.isfinite(score[order[r]]):
            break
        use[order[r]] = True
    ids = np.flatnonzero(use)
    n = len(ids)
    if n <= 5:
        return now.copy()
    gap = np.zeros(K + 1)  # exposure of the benchmark stocks outside the pool
    for j in range(N):
        if bench_w[j] > 0 and not use[j]:
            for f in range(K):
                gap[f] += loads[j, f] * bench_w[j]
            gap[K] += size_pen * size[j] * bench_w[j]
    B = np.zeros((n, K + 1))
    alpha, o, b0, w0, hi, cost = (
        np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    )  # fmt: skip
    locked = 0.0
    for q in range(n):
        j = ids[q]
        for f in range(K):
            B[q, f] = loads[j, f]
        B[q, K] = size_pen * size[j]
        o[q], b0[q], w0[q] = own[j], bench_w[j], now[j]
        good = np.isfinite(score[j])
        sd = 0.02 if flat else np.sqrt(own[j])
        alpha[q] = 0.03 * sd * (score[j] if good else -2.5)
        hi[q] = b0[q] + max_active if good else 0.0
        order_money = max(abs(b0[q] + 0.5 * max_active), 1e-4) * account
        c = fee + slip + 0.5 * stamp + impact * vol[j] * np.sqrt(order_money / max(adv[j], 1.0))
        cost[q] = c / horizon
        if not tradable[j] and w0[q] > 0:  # halted: cannot be changed
            locked += w0[q]
            hi[q] = w0[q] = alpha[q] = 0.0
    w = optimize(alpha, B, o, gap, b0, w0, hi, cost, risk, 0.985 - locked, 250)
    for q in range(n):
        j = ids[q]
        out[j] = w[q] if tradable[j] else now[j]
    return out


@nb.njit(cache=True)
def _run(z, bench_w, size, start, loads, own, t0, t1, risk, horizon, max_active, size_pen, every,
         pool, flat, close, fill, can_buy, can_sell, vol, amount, adv, gone, haircut, raw, dividend,
         traded, stamp, fee, min_fee, slip, impact, account, max_share, tax):  # fmt: skip
    T, N = t1 - t0, z.shape[1]
    shares = np.zeros(N)
    cash = 1.0
    nav, turnover, paid = np.empty(T), np.zeros(T), np.zeros(T)
    weights = np.zeros((T, N), dtype=np.float32)
    for i in range(T):
        t = t0 + i
        base = nav[i - 1] if i else 1.0
        money = account / base  # account size stays constant: profits are withdrawn
        for j in np.flatnonzero(shares):
            cash -= tax * dividend[t, j] * shares[j] * close[t - 1, j]
            if t >= gone[j]:
                cash += shares[j] * close[t, j] * (1 - haircut[j])
                shares[j] = 0.0
        if i % every == 0:
            m = min(np.searchsorted(start, t, side="right") - 1, len(start) - 1)
            now = np.zeros(N)
            worth = cash
            for j in np.flatnonzero(shares):
                now[j] = shares[j] * close[t - 1, j] / base
                worth += shares[j] * fill[t, j]
            goal = decide(
                z[t - 1], now, traded[t - 1], bench_w[t - 1], size[t - 1], loads[m], own[m],
                vol[t - 1], adv[t - 1], stamp[t], account, risk, horizon, max_active,
                size_pen, pool, flat, fee, slip, impact,
            )  # fmt: skip
            for side in range(2):  # sells first, then buys
                for j in np.flatnonzero((goal > 0) | (now > 0)):
                    if not traded[t - 1, j]:
                        continue
                    have = shares[j] * fill[t, j]
                    d = goal[j] * worth - have
                    lot = 100 * raw[t - 1, j] / money  # orders are multiples of 100 shares
                    if side == 0:
                        if d >= 0 or not can_sell[t, j] or have <= 0:
                            continue
                        sale = have
                        if goal[j] >= 1e-5:
                            if -d < 0.0004 * base:
                                continue
                            sale = np.floor(-d / lot + 0.2) * lot
                        sale = min(sale, have, max_share * amount[t, j] / money)
                        if sale <= 0:
                            continue
                        c = max(fee, min_fee / (sale * money)) + slip + stamp[t]
                        c += impact * vol[t, j] * np.sqrt(sale * money / max(amount[t, j], 1.0))
                        cash += sale * (1 - c)
                        shares[j] -= sale / fill[t, j]
                        if shares[j] * fill[t, j] < 1e-9:
                            shares[j] = 0.0
                        paid[i] += sale * c
                        turnover[i] += sale
                    else:
                        if d <= 0.0004 * base or not can_buy[t, j] or cash <= 0.001 * base:
                            continue
                        buy = min(d, cash / (1 + fee + slip + 0.01))
                        buy = min(buy, max_share * min(adv[t - 1, j], amount[t, j]) / money)
                        buy = np.floor(buy / lot + 0.2) * lot
                        if buy <= 0:
                            continue
                        c = max(fee, min_fee / (buy * money)) + slip
                        c += impact * vol[t, j] * np.sqrt(buy * money / max(amount[t, j], 1.0))
                        cash -= buy * (1 + c)
                        shares[j] += buy / fill[t, j]
                        paid[i] += buy * c
                        turnover[i] += buy
        total = cash
        for j in np.flatnonzero(shares):
            total += shares[j] * close[t, j]
        for j in np.flatnonzero(shares):
            weights[i, j] = shares[j] * close[t, j] / total
        nav[i] = total
        turnover[i] /= base
        paid[i] /= base
    return nav, turnover, paid, weights


def simulate_optimized(M: Market, z, track: str, start, end, rule: Rule | None = None, costs=None):
    """`z` = normal_scores(...) known at each close. Returns daily results and daily weights."""
    r, c = rule or Rule(), costs or Costs()
    t0, t1 = M.row(start), int(np.searchsorted(M.days, end, side="right"))
    first, loads, own = risk_model()
    nav, turn, cost, weights = _run(
        z, benchmark_weights(track), size_z(), first, loads, own, t0, t1, r.risk, r.horizon,
        r.max_active, r.size_pen, r.every, r.pool, r.flat, M.close, M.fill, M.can_buy, M.can_sell, M.vol,
        M.amount, M.adv, M.gone, M.haircut, M.raw, M.dividend, M.traded, M.stamp * c.stamp_scale,
        c.fee, c.min_fee, c.slip, c.impact, c.account, c.max_share, c.dividend_tax,
    )  # fmt: skip
    out = pd.DataFrame({"nav": nav, "turnover": turn, "cost": cost})
    out.index = pd.Index(M.days[t0:t1], name="date")
    out["ret"] = out["nav"] / out["nav"].shift(1, fill_value=1.0) - 1
    out["held"] = (weights > 0).sum(1)
    return out, weights
