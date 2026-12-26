"""Shared pieces of this study: the panel, the tradable universe, forward returns."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import qlab

# paper.py sets POLICY_LIVE=1: newest data in its own folders, the study's fixed data untouched
LIVE = os.environ.get("POLICY_LIVE") == "1"
RAW = qlab.ROOT / "data" / ("cn_data_live" if LIVE else "cn_data_2026")
PANEL = qlab.ROOT / "data" / ("panel_live" if LIVE else "panel_2026")
STUDY_WORK = qlab.ROOT / "scratch" / "a-share-policy-search"  # big rebuildable files
WORK = STUDY_WORK.with_name("a-share-policy-live") if LIVE else STUDY_WORK
if LIVE and os.environ.get("POLICY_BIG"):  # another disk for the big live files
    RAW, PANEL, WORK = (Path(os.environ["POLICY_BIG"]) / n for n in ("prices", "panel", "work"))
SNAPSHOTS = qlab.ROOT / "data" / "cn_snapshots_live"  # names and share counts, one file a day
DAYS = qlab.ROOT / "data" / "cn_days_live"  # backup prices, one file a day
RESULTS = qlab.STUDIES_DIR / "a-share-policy-search" / "results"

CHOOSE = ("2013-01-01", "2020-12-31")
LOCKBOX = ("2021-01-01", "2026-12-21")
# First day with paper trading orders. POLICY_START: another day, for rehearsals only.
PAPER_START = os.environ.get("POLICY_START", "2026-12-24")
# An account that is added later starts on a later day; the others keep their records.
STARTS = {
    "all round 4": os.environ.get("POLICY_START_ROUND4", "2026-12-29"),
    "small": os.environ.get("POLICY_START_SMALL", "2026-12-29"),
}
MIN_AMOUNT = 1e7  # CNY traded per day, 20-day average


def load(name: str) -> np.ndarray:
    return np.load(PANEL / f"{name}.npy")


def meta() -> dict:
    return json.loads((PANEL / "meta.json").read_text(encoding="utf-8"))


def days() -> np.ndarray:
    return np.array(meta()["days"])


def ffill(a: np.ndarray) -> np.ndarray:
    idx = np.where(np.isfinite(a), np.arange(len(a), dtype=np.int32)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def rolling_mean(a: np.ndarray, w: int, min_periods: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=min_periods).mean().to_numpy(np.float32)


def universe() -> np.ndarray:
    """True where a stock may be scored at the close of day t (known information only)."""
    path = WORK / "universe.npy"
    if path.exists():
        return np.load(path)
    m = meta()
    traded, raw = load("traded"), load("raw_close")
    amount = np.nan_to_num(load("amount")) * 1000.0  # file is in thousand CNY
    age = np.arange(len(m["days"]))[:, None] - np.array(m["first_row"])[None, :]
    ok = traded & (age >= 120) & (raw >= 2) & ~load("st")
    ok &= rolling_mean(amount, 20, 1) >= MIN_AMOUNT
    ok &= rolling_mean(traded.astype(np.float32), 20, 1) >= 0.75
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(path, ok)
    return ok


def price_limit() -> np.ndarray:
    """Largest allowed daily move: 10%; 20% on STAR and (since 2020-08-24) ChiNext; ST 5%."""
    d, code = days(), np.array([s[2:5] for s in meta()["stocks"]])
    lim = np.full((len(d), len(code)), 0.10)
    lim[:, np.isin(code, ["688", "689"])] = 0.20
    lim[np.ix_(d >= "2020-08-24", np.isin(code, ["300", "301", "302"]))] = 0.20
    main = ~np.isin(code, ["688", "689", "300", "301", "302"])
    lim[load("st") & main & (d < "2026-07-06")[:, None]] = 0.05
    return lim


def main_board() -> np.ndarray:
    """True for the stocks everybody may buy; the other boards ask for experience and money."""
    return np.array([s[2:4] in ("60", "00") for s in meta()["stocks"]])


def forward_return(h: int) -> np.ndarray:
    """Return from tomorrow's VWAP to the VWAP h days later.

    NaN if the stock does not trade tomorrow or opens at its upper limit (nobody could buy it).
    """
    vwap, close = load("vwap"), ffill(load("close"))
    price = np.where(np.isfinite(vwap), vwap, close)
    out = np.full_like(price, np.nan)
    out[: -h - 1] = price[h + 1 :] / price[1:-h] - 1
    out[:-1][~load("traded")[1:]] = np.nan
    with np.errstate(all="ignore"):
        jump = load("open")[1:] / close[:-1] - 1
    out[:-1][jump >= price_limit()[1:] - 0.006] = np.nan
    return out


def daily_rank_ic(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rank correlation between scores and later returns, one number per day."""
    p = pd.DataFrame(np.where(mask & np.isfinite(target), pred, np.nan)).rank(axis=1)
    y = pd.DataFrame(np.where(p.notna(), target, np.nan)).rank(axis=1)
    p, y = p.to_numpy(), y.to_numpy()
    with np.errstate(all="ignore"):
        p = p - np.nanmean(p, axis=1, keepdims=True)
        y = y - np.nanmean(y, axis=1, keepdims=True)
        return np.nansum(p * y, 1) / np.sqrt(np.nansum(p * p, 1) * np.nansum(y * y, 1))
