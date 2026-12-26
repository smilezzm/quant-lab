"""Build one clean day x stock panel from the downloaded raw files. Everything later reads this.

    python studies/a-share-policy-search/scripts/panel.py

Input  data/cn_data_2026            Qlib-format daily prices (investment_data release)
       data/cn_fundamentals_2026    share counts (gbbq.parquet), delisted_turnover.csv and
                                    st_lists.csv (get_delisted.py)
Output data/panel_2026/*.npy        float32 arrays of shape (days, stocks) + meta.json

Point-in-time rules (nothing may use information from the future):
  * share counts change on their effective date
  * index membership and ST status come from dated lists
  * every feature must exist for companies that were delisted later, or be dropped. Financial
    statements failed this test (they cover only survivors), so they are not used at all
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from backup_days import extend
from common import LIVE, RAW, SNAPSHOTS
from common import PANEL as OUT

import qlab

FUND = qlab.ROOT / "data" / "cn_fundamentals_2026"
START = "2005-01-04"
PRICE_FIELDS = ["open", "high", "low", "close", "vwap", "volume", "amount", "factor"]
INDEXES = {"csi300": "sh000300", "csi500": "sh000905", "csi1000": "sh000852"}

# Companies that changed their code are listed twice, with identical prices: keep the new code.
OLD_CODES = ["SH601313", "SZ000022", "SZ000043"]


def read_bin(symbol: str, field: str, n_all: int) -> np.ndarray:
    out = np.full(n_all, np.nan, dtype=np.float32)
    path = RAW / "features" / symbol / f"{field}.day.bin"
    if path.exists():
        a = np.fromfile(path, dtype="<f4")
        i = int(a[0])
        out[i : i + len(a) - 1] = a[1:]
    return out


def save(name: str, a: np.ndarray) -> None:
    np.save(OUT / f"{name}.npy", a)


def ffill(a: np.ndarray) -> np.ndarray:
    idx = np.where(np.isfinite(a), np.arange(len(a))[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def build_prices(cal, first, stocks) -> dict[str, np.ndarray]:
    P = {}
    with ThreadPoolExecutor(16) as pool:
        for f in PRICE_FIELDS:
            cols = list(pool.map(lambda s, f=f: read_bin(s.lower(), f, len(cal))[first:], stocks))
            P[f] = np.stack(cols, axis=1)
    traded = np.isfinite(P["close"]) & (np.nan_to_num(P["volume"]) > 0)
    for f in ("open", "high", "low", "close", "vwap", "volume", "amount"):
        P[f][~traded] = np.nan
    inside = (P["vwap"] >= P["low"] * 0.995) & (P["vwap"] <= P["high"] * 1.005)
    assert not (traded & ~inside).any(), "average price outside the day's range: bad source data"
    P["traded"] = traded
    return P


def snapshots(cal, stocks):
    """Paper trading only: (first row it is known, columns, names, float shares) per saved day."""
    col = {s: j for j, s in enumerate(stocks)}
    for path in sorted(SNAPSHOTS.glob("*.csv")) if LIVE else []:
        row = int(np.searchsorted(cal, path.stem))
        if row < len(cal):  # else: prices of that day are not out yet
            x = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
            x = x[x["stock"].isin(col)]
            yield row, x["stock"].map(col).to_numpy(), x["name"], x["float_shares"].to_numpy(float)


def build_size(cal, stocks, factor, close) -> dict[str, np.ndarray]:
    """Float market cap for every stock, plus raw prices and cash-dividend yields.

    Share counts come from gbbq.parquet for living companies and from turnover (volume / float
    shares, half-yearly) for delisted ones. Both must be covered: otherwise "size unknown" would
    reveal which companies disappear later.
    """
    days = np.array([int(d.replace("-", "")) for d in cal])
    col = {s: j for j, s in enumerate(stocks)}
    flt = np.full((len(cal), len(stocks)), np.nan, dtype=np.float64)
    g = pd.read_parquet(FUND / "gbbq.parquet")
    g = g[g["category"].isin([2, 3, 5, 7, 8, 9, 10]) & g["market"].isin([0, 1])]
    g["symbol"] = g["market"].map({0: "SZ", 1: "SH"}) + g["code"].astype(str)
    g = g[g["symbol"].isin(col)].sort_values("datetime", kind="stable")
    row = np.searchsorted(days, g["datetime"].astype(int).to_numpy())
    after = g["songgu_qianzongguben"].to_numpy(float) * 1e4  # float shares after the change
    for r, s, f in zip(row, g["symbol"], after, strict=True):
        if r < len(cal) and f > 0:
            flt[r, col[s]] = f
    exact = np.isfinite(flt).any(0)

    q = pd.read_csv(FUND / "delisted_turnover.csv")
    q = q[(q["turn"] > 0) & (q["volume"] > 0) & q["symbol"].isin(col)]
    for s, d, turn, volume in q[["symbol", "date", "turn", "volume"]].itertuples(index=False):
        if not exact[col[s]]:
            flt[np.searchsorted(cal, d), col[s]] = volume / (turn / 100)

    # A jump of over 8% in the adjustment factor is a split (cash dividends are smaller).
    fac = ffill(factor)
    step = np.ones_like(fac, dtype=np.float64)
    step[1:] = fac[1:] / fac[:-1]
    split = np.cumprod(np.where(step > 1.08, step, 1.0), axis=0)
    last = np.searchsorted(days, int(g["datetime"].max()))
    grow = split.copy()
    grow[: last + 1, exact] = 1.0  # exact counts already step on the split date
    grow[last + 1 :, exact] /= split[last, exact]
    per = flt / grow
    known = ffill(per)
    first = ffill(per[::-1])[::-1]  # before the first observation: use that one
    flt = np.where(np.isfinite(known), known, first) * grow
    # The first snapshot also replaces the outdated counts since gbbq.parquet ends (2026-04), so
    # that turnover does not jump. Those days lie before paper trading starts: nothing leaks.
    begin = last + 1
    for row, j, _names, shares in snapshots(cal, stocks):
        a = min(begin, row)
        flt[a:, j] = shares * split[a:, j] / split[row, j]
        begin = len(cal)
    raw_close = ffill(close / factor)
    # Smaller steps are rounding noise: cheap stocks' factors wobble by up to 0.15% almost daily.
    # Skipping them also skips real dividends below 0.3%, about 0.1% of yield a year.
    dividend = np.where((step > 1.003) & (step <= 1.08), step - 1, 0.0)
    return {
        "float_cap": (flt * raw_close).astype(np.float32),
        "raw_close": raw_close.astype(np.float32),
        "dividend": dividend.astype(np.float32),
    }


def guess_st(stocks, P) -> np.ndarray:
    """ST (special treatment) proxy from prices: such stocks have a 5% daily limit.

    Marked when a stock closed exactly at a 5% limit within 120 days and has not moved more than
    5.2% on any day in the last 60 days. Uses past prices only.
    """
    raw = P["close"] / P["factor"]
    pre = np.full_like(raw, np.nan)
    # previous close on today's share basis
    pre[1:] = ffill(P["close"])[:-1] / P["factor"][1:]
    ret = raw / pre - 1
    at5 = np.zeros(raw.shape, dtype=bool)
    for sign in (1.05, 0.95):
        limit = np.floor(pre * sign * 100 + 0.5 + 1e-4) / 100
        at5 |= np.abs(raw - limit) < 0.0051
    main = np.array([s[:4] in ("SH60", "SZ00") for s in stocks])
    big = pd.DataFrame(np.abs(np.nan_to_num(ret)) > 0.0545).rolling(60, min_periods=1).sum()
    hits = pd.DataFrame(at5).rolling(120, min_periods=1).sum()
    return (hits.to_numpy() >= 3) & (big.to_numpy() == 0) & main


def st_flags(cal, stocks, P) -> np.ndarray:
    """ST status: dated official lists (quarter-end, until 2023-06) or the price-based guess."""
    st = guess_st(stocks, P)
    days, col = np.array(cal), {s: j for j, s in enumerate(stocks)}
    lists = pd.read_csv(FUND / "st_lists.csv")
    dates = sorted(lists["date"].unique())
    for d, following in zip(dates, dates[1:] + ["2023-07-10"], strict=True):
        a, b = np.searchsorted(days, d), np.searchsorted(days, following)
        st[a:b, [col[s] for s in lists.loc[lists["date"] == d, "symbol"] if s in col]] = True
    # From 2026-07-06 ST stocks may move 10% a day, which blinds the guess: keep the last flags.
    a = np.searchsorted(days, "2026-07-06")
    st[a:] |= st[a - 1]
    for row, j, names, _shares in snapshots(cal, stocks):  # names say it: "*ST...", "...delisting"
        st[row:, j] = names.str.contains("ST|\u9000").to_numpy()
    return st


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cal_all = (RAW / "calendars" / "day.txt").read_text(encoding="utf-8").split()
    first = cal_all.index(START)
    cal = cal_all[first:]
    inst = pd.read_csv(
        RAW / "instruments" / "all.txt", sep="\t", header=None, names=["s", "a", "b"]
    )
    inst = inst[inst["s"].map(lambda s: bool(re.match(r"^(SH6|SZ(00|30))", s)))]
    inst = inst[inst["b"] >= START].drop_duplicates("s").sort_values("s")
    inst = inst[~inst["s"].isin(OLD_CODES)]
    stocks = inst["s"].tolist()
    print(len(cal), "days", len(stocks), "stocks", flush=True)

    P = build_prices(cal_all, first, stocks)
    index = np.stack([read_bin(s, "close", len(cal_all))[first:] for s in INDEXES.values()], axis=1)
    end = cal[-1]
    added = [d for d in os.environ.get("POLICY_DAYS", "").split(",") if d and LIVE]
    if added:  # paper trading, main source late: put the saved backup days behind it
        cal, index = extend(cal, stocks, P, index, added)
        inst.loc[inst["b"] == end, "b"] = cal[-1]
    for f, a in P.items():
        save(f, a)
    for f, a in build_size(cal, stocks, P["factor"], P["close"]).items():
        save(f, a)
    save("st", st_flags(cal, stocks, P))
    days = np.array(cal)
    col = {s: j for j, s in enumerate(stocks)}
    for name in INDEXES:
        m = np.zeros((len(cal), len(stocks)), dtype=bool)
        path = RAW / "instruments" / f"{name}.txt"
        for s, a, until in pd.read_csv(path, sep="\t", header=None).itertuples(index=False):
            b = cal[-1] if until == end else until
            if s in col:
                m[np.searchsorted(days, a) : np.searchsorted(days, b, side="right"), col[s]] = True
        save(f"in_{name}", m)
    save("index_close", index)
    first_day = np.searchsorted(days, inst["a"].to_numpy())
    listed_before = inst["a"].to_numpy() <= START
    meta = {
        "days": cal,
        "stocks": stocks,
        "indexes": list(INDEXES),
        "first_row": np.where(listed_before, -250, first_day).tolist(),
        "last_row": (np.searchsorted(days, inst["b"].to_numpy(), side="right") - 1).tolist(),
    }
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8", newline="\n")
    print("panel written to", OUT)


if __name__ == "__main__":
    main()
