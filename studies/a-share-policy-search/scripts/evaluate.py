"""Compare policies on the choosing years (2013-2020). Never touches the lockbox.

    python evaluate.py signals              # how well does each score rank stocks?
    python evaluate.py policies <score> ... # trade each score with a grid of trading rules

A score is a file from train.py, or several joined with "+" (the average of their daily ranks).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
import pandas as pd
from backtest import Costs, Market, average_return, index_return, simulate, stats
from common import CHOOSE, LIVE, WORK, daily_rank_ic, days, forward_return, load, meta, universe


@cache
def market() -> Market:
    return Market()


@cache
def rows() -> np.ndarray:
    return np.load(WORK / "rows.npy")


@cache
def bench(track: str, start: str, end: str) -> pd.Series:
    if track == "large":
        return index_return(market(), "csi300", start, end)
    return average_return(market(), universe(), start, end)


@cache
def raw_scores(part: str) -> np.ndarray:
    """One score per row of rows.npy.

    "seq:gru" = average of all finished seeds of train_seq.py; "net:own-large" = the same for
    train_net.py; "net:own-large@3" = its random start 3 alone.
    """
    if part == "small":  # no model: the smaller the company, the higher the score
        return -load("float_cap")[rows()[:, 0], rows()[:, 1]]
    if LIVE:  # written by paper.py from the frozen models
        return np.load(WORK / "pred" / f"{part.replace(':', '-')}.npy")
    if part[:4] not in ("seq:", "net:"):
        return np.load(WORK / "pred" / f"{part}.npy")
    t, d = rows()[:, 0], days()
    total, count = np.zeros(len(t)), np.zeros(len(t))
    first_year = {}
    name, _, only = part[4:].partition("@")
    files = sorted((WORK / part[:3]).glob(f"{name}-s{only or '*'}-*.npy"))
    if not files:
        raise SystemExit(f"no scores found for {part}")
    for path in files:
        seed, year = path.stem.split("-")[-2:]
        a, b = np.searchsorted(d, [f"{year}-01-01", f"{int(year) + 1}-01-01"])
        lo, hi = np.searchsorted(t, [a - 1, b])
        values = np.load(path)
        skip = 0 if first_year.setdefault(seed, year) == year else np.searchsorted(t, a) - lo
        total[lo + skip : hi] += values[skip:]
        count[lo + skip : hi] += 1
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def score_matrix(name: str, member: np.ndarray | None = None) -> np.ndarray:
    """Scores as a days x stocks table, ranked within each day among `member` stocks."""
    total = None
    for part in name.split("+"):
        r = rows()
        a = np.full((len(days()), len(meta()["stocks"])), np.nan, dtype=np.float32)
        a[r[:, 0], r[:, 1]] = raw_scores(part)
        if member is not None:
            a[~member] = np.nan
        a = pd.DataFrame(a).rank(axis=1, pct=True).to_numpy(np.float32)
        total = a if total is None else total + a
    return total


def signal_quality(name: str) -> dict:
    d = days()
    a, b = np.searchsorted(d, CHOOSE[0]), np.searchsorted(d, CHOOSE[1], side="right")
    s = score_matrix(name)[a:b]
    out = {"score": name}
    for h in (1, 5, 20):
        ret = forward_return(h)[a:b]
        ret[-h - 1 :] = np.nan  # would need prices from the lockbox
        out[f"ic{h}"] = np.nanmean(daily_rank_ic(s, ret, np.isfinite(s)))
        big = load("in_csi300")[a:b] & np.isfinite(s)
        out[f"ic{h}_300"] = np.nanmean(daily_rank_ic(s, ret, big))
    ret = forward_return(20)[a:b]
    ret[-21:] = np.nan
    ic = daily_rank_ic(s, ret, np.isfinite(s))
    out["icir20"] = np.nanmean(ic) / np.nanstd(ic)
    top = np.where(np.isfinite(ret), s, np.nan)
    cut = np.nanquantile(top, 0.98, axis=1, keepdims=True)
    mean = np.nanmean(np.where(np.isfinite(top), ret, np.nan), axis=1)
    out["top2pct_20d"] = np.nanmean(np.nanmean(np.where(top >= cut, ret, np.nan), 1) - mean)
    return out


def trade(job) -> dict:
    name, track, rule, costs, (start, end) = job
    s = cached_score(name, track)
    r, _ = simulate(market(), s, start, end, costs=Costs(**costs), **rule)
    out = {
        "score": name,
        "track": track,
        **rule,
        **costs,
        **stats(r["ret"], bench(track, start, end)),
    }
    return out | {"turn": r["turnover"].mean() * 242, "cost": r["cost"].mean() * 242}


@cache
def cached_score(name: str, track: str) -> np.ndarray:
    member = load("in_csi300") & universe() if track == "large" else None
    return score_matrix(name, member)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["signals", "policies"])
    p.add_argument("scores", nargs="*")
    p.add_argument("--track", choices=["all", "large"], default="all")
    p.add_argument("--K", type=int, nargs="+", default=[30, 50, 100])
    p.add_argument("--keep", type=float, nargs="+", default=[1.5, 3, 6])
    p.add_argument("--every", type=int, nargs="+", default=[1, 5])
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--save", help="CSV name under results/")
    a = p.parse_args()
    pd.set_option("display.width", 220)
    names = a.scores or sorted(f.stem for f in (WORK / "pred").glob("*.npy"))
    with ProcessPoolExecutor(a.jobs) as pool:
        if a.what == "signals":
            table = pd.DataFrame(pool.map(signal_quality, names)).sort_values("ic20")
        else:
            grid = [
                (n, a.track, {"K": k, "keep": q, "every": e}, {}, CHOOSE)
                for n, k, q, e in product(names, a.K, a.keep, a.every)
            ]
            chunk = max(1, len(a.K) * len(a.keep) * len(a.every))
            table = pd.DataFrame(pool.map(trade, grid, chunksize=chunk)).sort_values("ir")
    print(table.round(4).to_string(index=False))
    if a.save:
        from common import RESULTS

        RESULTS.mkdir(exist_ok=True)
        table.to_csv(RESULTS / a.save, index=False, float_format="%.5g", lineterminator="\n")


if __name__ == "__main__":
    main()
