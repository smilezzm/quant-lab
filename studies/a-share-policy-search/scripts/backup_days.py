"""Backup for paper trading: whole-market prices of the last days, for when the main source is late.

    python backup_days.py 2026-12-22 2026-12-23    # fetch these days if they are not saved yet

One file per day in data/cn_days_live/, in plain CNY and shares, never changed once written:
  * usually written each evening by live_data.snapshot() from Tencent's quotes (about 70 requests)
  * a missed day is fetched from Tencent's price history, stock by stock: over 5,000 requests, so
    slowly, only when needed, and not again after a refusal (Eastmoney stopped answering after a fast test)
panel.py puts these days behind the main source's last day. Once the main source has them too, it is
used again, and compare() notes how well the two agreed.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event

import numpy as np
import pandas as pd
from common import DAYS, RAW

CHINA = timezone(timedelta(hours=8))
refused = Event()
INDEXES = ["SH000300", "SH000905", "SH000852"]
COLUMNS = ["stock", "open", "high", "low", "close", "prev_close", "shares", "amount"]


def fetch(url: str, timeout: int = 15) -> bytes:
    ask = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(ask, timeout=timeout) as r:
        return r.read()


def release_end() -> str:
    """Last trading day in the main source's newest release that we have."""
    return (RAW / "calendars" / "day.txt").read_text(encoding="utf-8").split()[-1]


def closed_days(after: str) -> list[str]:
    """Finished trading days after a date, from the CSI300's own price history."""
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,{},{},60,"
    now = datetime.now(CHINA)
    data = json.loads(fetch(url.format(after, now.date())))["data"]["sh000300"]
    last = str(now.date() if now.hour >= 16 else now.date() - timedelta(days=1))
    return [row[0] for row in data["day"] if after < row[0] <= last]


def save_day(day: str, rows: list[tuple], stocks: int) -> None:
    """Check one day and write it. Some stocks are always suspended, but never many."""
    x = pd.DataFrame(rows, columns=COLUMNS)
    x = x[(x["shares"] > 0) & (x["amount"] > 0) & (x["prev_close"] > 0)]
    average = x["amount"] / x["shares"]
    wrong_unit = average < 0.5 * x["low"]  # some lines count shares, others lots of 100
    index = x["stock"].isin(INDEXES)
    if (wrong_unit & ~index).any():
        raise SystemExit(
            f"{day}: volume and value do not fit together, e.g. {x[wrong_unit].iloc[0]}"
        )
    good = index | ((average > 0.99 * x["low"]) & (average < 1.01 * x["high"]))
    if index.sum() != len(INDEXES) or good.mean() < 0.995 or len(x) < 0.9 * stocks:
        raise SystemExit(f"backup prices for {day} look incomplete: {len(x)} of {stocks} stocks")
    DAYS.mkdir(parents=True, exist_ok=True)
    part = DAYS / f"{day}.part"
    x[good].to_csv(part, index=False, float_format="%.10g", lineterminator="\n")
    part.replace(DAYS / f"{day}.csv")


def shares_of(volume: float, amount: float, low: float, high: float) -> float:
    """Volume in shares: most stocks are quoted in lots of 100, a few in single shares."""
    return volume if low * 0.99 <= amount / max(volume, 1) <= high * 1.01 else volume * 100


def _rows(stock: str, last: str, count: int, adjusted: bool) -> list[list]:
    """[day, open, close, high, low, volume, dividend or split of that day, _, value in 10k CNY]"""
    url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param="
    url += f"{stock.lower()},day,,{last},{count},{'qfq' if adjusted else ''}"
    for wait in (5, 20, 60):
        if refused.is_set():
            break
        time.sleep(0.1)
        try:
            data = json.loads(fetch(url))["data"][stock.lower()]
            return data.get("qfqday") or data.get("day") or []
        except (OSError, ValueError, KeyError, TypeError):
            time.sleep(wait)
    refused.set()  # all other requests stop as well
    raise SystemExit(f"the price history service does not answer (asked for {stock})")


def _history(stock: str, days: list[str]) -> list[tuple]:
    """(day, row) for one stock. The previous close must be the one after dividends and splits. It
    comes from the adjusted series; plain prices are asked for only if there was a dividend."""
    adjusted = _rows(stock, days[-1], len(days) + 1, True)
    plain = (
        _rows(stock, days[-1], len(days) + 1, False) if any(x[6] for x in adjusted) else adjusted
    )
    out = []
    for before, x, y in zip(adjusted, adjusted[1:], plain[1:], strict=False):
        if y[0] in days:
            o, c, h, low, volume = map(float, y[1:6])
            amount = float(y[8]) * 1e4
            previous = round(float(before[2]) * c / float(x[2]), 3)
            shares = shares_of(volume, amount, low, h)
            out.append((y[0], (stock, o, h, low, c, previous, shares, amount)))
    return out


def fill(days: list[str], stocks: list[str]) -> None:
    """Fetch the days that were not saved in time. Takes about ten minutes."""
    need = [d for d in days if not (DAYS / f"{d}.csv").exists()]
    if not need:
        return
    span = [d for d in days if need[0] <= d <= need[-1]]
    refused.clear()
    with ThreadPoolExecutor(2) as pool:
        answers = pool.map(lambda s: _history(s, span), [*INDEXES, *stocks])
        rows = [x for one in answers for x in one]
    for day in need:
        save_day(day, [r for d, r in rows if d == day], len(stocks))


def extend(cal: list[str], stocks: list[str], P: dict, index: np.ndarray, days: list[str]):
    """Put saved days behind the main source's tables. Returns the longer calendar and index table.

    Everything is chained to the last known day: today's adjusted price = yesterday's adjusted
    price x (close / previous close), as the main source does it.
    """
    col = {s: j for j, s in enumerate(stocks)}
    N, new = len(stocks), {f: [] for f in P}
    close = np.array(pd.DataFrame(P["close"][-300:]).ffill().iloc[-1], dtype=np.float64)
    factor = np.array(pd.DataFrame(P["factor"][-300:]).ffill().iloc[-1], dtype=np.float64)
    index = [*index.astype(np.float64)]
    for day in days:
        x = pd.read_csv(DAYS / f"{day}.csv").set_index("stock")
        move = x["close"] / x["prev_close"]
        index.append(index[-1] * move[INDEXES].to_numpy())
        x = x[x.index.isin(col)]
        j = x.index.map(col).to_numpy()
        x, j = x[np.isfinite(close[j])], j[np.isfinite(close[j])]
        before = np.round(close[j] / factor[j], 2)
        same = np.abs(before - x["prev_close"].to_numpy()) < 0.006
        factor[j] *= np.where(same, 1.0, before / x["prev_close"].to_numpy())
        f = factor[j]
        average = (x["amount"] / x["shares"]).clip(x["low"], x["high"])
        now = {k: x[k].to_numpy() * f for k in ("open", "high", "low", "close")}
        now |= {"vwap": average.to_numpy() * f, "factor": f, "traded": np.ones(len(j), dtype=bool)}
        now |= {"volume": x["shares"].to_numpy() / 100 / f, "amount": x["amount"].to_numpy() / 1000}
        for name, row in new.items():
            full = np.zeros(N, dtype=bool) if name == "traded" else np.full(N, np.nan, np.float32)
            full[j] = now[name]
            row.append(full)
        close[j] = now["close"]
    for name, row in new.items():
        P[name] = np.vstack([P[name], *row])
    return [*cal, *days], np.array(index, dtype=np.float32)


def compare(load, days: np.ndarray, stocks: np.ndarray) -> pd.DataFrame:
    """For saved days that the main source now has: share of stocks with the same numbers."""
    raw, amount, traded, rows = load("raw_close"), load("amount"), load("traded"), []
    for path in sorted(DAYS.glob("*.csv")):
        t = int(np.searchsorted(days, path.stem))
        if path.stem > release_end() or t >= len(days) or days[t] != path.stem:
            continue
        x = pd.read_csv(path).set_index("stock").reindex(stocks)
        both = traded[t] & x["close"].notna().to_numpy()
        price = np.abs(x["close"].to_numpy() / raw[t] - 1)[both] < 0.001
        value = np.abs(x["amount"].to_numpy() / 1000 / amount[t] - 1)[both] < 0.005
        missing = int((traded[t] & ~x["close"].notna().to_numpy()).sum())
        rows.append((path.stem, int(both.sum()), missing, price.mean(), value.mean()))
    return pd.DataFrame(rows, columns=["date", "stocks", "missing", "same_price", "same_value"])


if __name__ == "__main__":
    from live_data import living_stocks

    want = sys.argv[1:]
    if not all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in want):
        raise SystemExit("days look like 2026-12-22")
    fill(sorted(want), living_stocks())
    print("saved days:", ", ".join(p.stem for p in sorted(DAYS.glob("*.csv"))))
