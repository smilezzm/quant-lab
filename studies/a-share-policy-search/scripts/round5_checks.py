"""Checks behind the claims of round 5 (../small-account.md).

python round5_checks.py replay   # the simulator against a second, plain one in CNY and shares
python round5_checks.py pieces   # does the result hang on a few lucky days, stocks or errors?
python round5_checks.py delay    # does the edge fade slowly (a habit) or at once (a leak)?
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
import round5 as r5
from backtest import stats
from common import LOCKBOX, RESULTS, days, load, meta, price_limit
from small import SmallCosts, SmallRule, ranking


def plain(track: str, score: np.ndarray, rule: SmallRule, start: str, end: str) -> pd.Series:
    """The same policy written as simply as possible: cash and shares in a dictionary, no tricks.

    Works on the real prices of the day (`raw_close`), not on the adjusted ones.
    """
    D, c = days(), SmallCosts()
    ok = r5.allowed(track)
    raw, close, vwap, open_ = (load(n) for n in ("raw_close", "close", "vwap", "open"))
    traded, amount, high, low = load("traded"), load("amount"), load("high"), load("low")
    dividend, limit, last = load("dividend"), price_limit(), meta()["last_row"]
    full = pd.DataFrame(close).ffill().to_numpy()
    move = pd.DataFrame(full).pct_change(fill_method=None).clip(-0.3, 0.3)
    vol = move.rolling(20, min_periods=5).std().shift(1).to_numpy()
    a, b = np.searchsorted(D, start), np.searchsorted(D, end, side="right")
    cash, own, leaving, out = c.account, {}, set(), {}
    for t in range(a, b):
        nav = cash + sum(n * full[t - 1, j] for j, n in own.items())
        size = c.account / nav  # profits leave, losses are filled up
        cash, own = cash * size, {j: n * size for j, n in own.items()}
        rank = pd.Series(np.where(ok[t - 1], score[t - 1], np.nan)).dropna()
        rank = rank.sort_values(ascending=False, kind="stable")
        # rounded as in the simulator: a stock can sit exactly on the selling line
        place = {j: float(np.float32((i + 0.5) / len(rank))) for i, j in enumerate(rank.index)}
        for j in list(own):
            cash -= c.dividend_tax * dividend[t, j] * own[j] * full[t - 1, j]
            if last[j] < len(D) - 5 and t > last[j]:
                raise SystemExit("a delisting: choose another period for this check")
        fill = {j: vwap[t, j] if np.isfinite(vwap[t, j]) else full[t, j] for j in {*own, *place}}

        def possible(j: int, side: int, t: int = t, fill: dict = fill) -> bool:
            """side +1 = buy, -1 = sell. Nobody sells at the upper limit or buys at the lower."""
            if not traded[t, j]:
                return False
            edge, before = limit[t, j] - 0.006, full[t - 1, j]
            jump, paid = side * (open_[t, j] / before - 1), side * (fill[j] / before - 1)
            return not (jump >= edge or paid >= edge or (high[t, j] == low[t, j] and paid > 0.045))

        def rate(j: int, money: float, t: int = t, fill: dict = fill) -> float:
            real = raw[t, j] * fill[j] / full[t, j]
            v = vol[t, j] if np.isfinite(vol[t, j]) else 0.03
            push = c.impact * v * math.sqrt(money / (amount[t, j] * 1000))
            return c.slip + c.tick / real + push

        worth = cash + sum(n * fill[j] for j, n in own.items())
        work = (t - a) % rule.every == 0
        if work:
            for j in own:
                if traded[t - 1, j]:
                    (leaving.discard if place.get(j, 1) <= rule.band else leaving.add)(j)
        for j in [j for j in own if j in leaving]:
            if possible(j, -1):
                money = own.pop(j) * fill[j]
                stamp = 0.0010 if D[t] < "2023-08-28" else 0.0005
                cash += money * (1 - rate(j, money) - stamp) - max(c.fee * money, c.min_fee)
                leaving.discard(j)
        goal = worth / rule.K
        for j in rank.index[: max(int(0.05 * len(rank)), 3 * rule.K)] if work else ():
            if cash <= goal / 2 or place[j] > rule.band:
                break
            lot = 100 * raw[t, j] * fill[j] / full[t, j]
            if j in own or not possible(j, 1) or lot > 1.35 * goal:
                continue
            cost = rate(j, goal)
            n = min(max(math.floor(goal / lot + 0.5), 1),
                    math.floor((cash - c.min_fee) / (1 + c.fee + cost) / lot + 1e-9))  # fmt: skip
            if n * lot < 0.4 * goal or n < 1:
                continue
            cash -= n * lot * (1 + cost) + max(c.fee * n * lot, c.min_fee)
            own[j] = n * lot / fill[j]
        out[D[t]] = (cash + sum(n * full[t, j] for j, n in own.items())) / c.account - 1
    return pd.Series(out)


def replay() -> None:
    from round3 import member

    r5.warm()
    for track, name, rule, start, end in (
        ("all", "round 1", SmallRule(12, 0.2, 1), "2016-01-04", "2016-12-30"),
        ("all", "recent", SmallRule(20, 0.1, 5), "2023-06-01", "2024-05-31"),
        ("large", "gru", SmallRule(8, 0.3, 1), "2019-01-02", "2019-12-31"),
    ):
        mine = plain(track, ranking(r5.candidates(track)[name], member(track)), rule, start, end)
        sim, _, _ = r5.run_life(track, r5.table(track, name), rule, -1, (start, end))
        gap = (mine - sim["ret"]).abs().max()
        print(
            f"{track} {name}, {rule.K} stocks, {start} to {end}: simulator "
            f"{(1 + sim['ret']).prod() - 1:.4%}, plain {(1 + mine).prod() - 1:.4%}, largest "
            f"difference on one day {gap:.7%}"
        )


def picks_of(track: str) -> dict:
    decision = json.loads((RESULTS / "decision-round5.json").read_text(encoding="utf-8"))
    return decision[track]["by_year"]


def pieces() -> None:
    """Which stocks and days made the money in 2021-2026? Average over the lives."""
    r5.warm()
    M = r5.market()
    for track in ("all", "large"):
        days_part, names, trades = [], {}, []
        for k in range(r5.LIVES):
            for y, w in picks_of(track).items():
                span = (f"{y}-01-01", min(f"{y}-12-31", LOCKBOX[1]))
                ready, rule = r5.table(track, w["candidate"]), SmallRule(**w["rule"])
                d, ids, weights = r5.run_life(track, ready, rule, k, span)
                t0 = M.row(span[0])
                B = r5.bench(track)[d.index].to_numpy()
                for i in range(1, len(d)):
                    has = ids[i - 1] >= 0
                    j, t = ids[i - 1][has], t0 + i
                    part = weights[i - 1][has] * (M.close[t, j] / M.close[t - 1, j] - 1 - B[i])
                    for a, b in zip(j, part, strict=True):
                        names[a] = names.get(a, 0.0) + b / r5.LIVES
                days_part.append(d["ret"] - B)
                trades.append(d["orders"].sum())
        x = pd.concat(days_part).groupby(level=0).mean()
        n = pd.Series(names).sort_values(ascending=False)
        total = n.sum()
        print(
            f"{track}: {len(n)} different stocks held over all lives; excess gain before costs "
            f"{total:.2f}; without the best 10 stocks {n.iloc[10:].sum() / total:.0%}, best 50 "
            f"{n.iloc[50:].sum() / total:.0%} of it left; after costs, without the best 20 days "
            f"{x.sort_values().iloc[:-20].sum() / x.sum():.0%}; orders a month "
            f"{np.sum(trades) / r5.LIVES / 71.7:.0f}"
        )
        jump = [(M.close[1:, j] / M.close[:-1, j] - 1)[M.row("2021-01-01") :] for j in n.index]
        print(
            "   largest one-day move of a stock ever held:",
            f"{np.nanmax(np.concatenate(jump)):.0%}",
        )


def delay() -> None:
    r5.warm()
    for track in ("all", "large"):
        for late in (0, 1, 2, 5, 10, 20):
            parts = []
            for y, w in picks_of(track).items():
                ready = r5.table(track, w["candidate"])
                if late:
                    ready = {n: np.concatenate([v[:late], v[:-late]]) for n, v in ready.items()}
                span = (f"{y}-01-01", min(f"{y}-12-31", LOCKBOX[1]))
                rule = SmallRule(**w["rule"])
                R = [r5.run_life(track, ready, rule, k, span)[0]["ret"] for k in range(10)]
                parts.append(pd.concat(R, axis=1).mean(axis=1))
            x = pd.concat(parts)
            print(
                f"{track} {late:2d} days late: {stats(x, r5.bench(track)[x.index])['ex_ann']:.1%}"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["replay", "pieces", "delay"])
    {"replay": replay, "pieces": pieces, "delay": delay}[p.parse_args().what]()
