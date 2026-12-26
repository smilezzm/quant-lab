"""What is the market like today? 14 numbers per day for train_net.py --state.

Each is known at the close of its day and compared with the three years before it (a z-score), so
"wild" or "calm" always means: compared with the recent past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import ffill, load, price_limit, universe


def market_state(until: int | None = None) -> np.ndarray:
    """days x 14, values between -3 and 3. `until`: use only that many days (to test for leaks)."""
    close, amount, size = (load(n)[:until] for n in ("close", "amount", "float_cap"))
    traded, U, limit = load("traded")[:until], universe()[:until], price_limit()[:until]
    close = ffill(close)
    ret = np.full_like(close, np.nan)
    with np.errstate(all="ignore"):
        ret[1:] = np.clip(close[1:] / close[:-1] - 1, -0.25, 0.25)
        past = np.full_like(close, np.nan)
        past[20:] = close[20:] / close[:-20] - 1
    ret[~traded] = np.nan
    seen = np.zeros_like(U)
    seen[1:] = U[:-1]  # groups are formed the day before the return
    r = pd.DataFrame(np.where(seen, ret, np.nan))

    def spread(by: np.ndarray) -> pd.Series:
        """Return of the top third minus the bottom third, sorted by yesterday's value."""
        x = np.full_like(by, np.nan)
        x[1:] = by[:-1]
        q = pd.DataFrame(np.where(seen, x, np.nan)).rank(axis=1, pct=True)
        return r.where(q > 2 / 3).mean(axis=1) - r.where(q < 1 / 3).mean(axis=1)

    market = r.mean(axis=1)
    big, winners = spread(size), spread(past)
    up = (r > 0).sum(axis=1) / r.notna().sum(axis=1).clip(lower=1)
    locked = (r >= limit - 0.006).sum(axis=1) / r.notna().sum(axis=1).clip(lower=1)
    money = pd.Series(np.nansum(np.where(U, amount, np.nan), axis=1))

    def total(x: pd.Series, w: int) -> pd.Series:
        return x.rolling(w, min_periods=w // 2).sum()

    out = [total(market, w) for w in (5, 20, 60)]
    out += [market.rolling(w, min_periods=w // 2).std() for w in (20, 60)]
    out += [total(big, w) for w in (5, 20, 60)]
    out += [total(winners, w) for w in (20, 60)]
    out += [up.rolling(5, min_periods=2).mean(), locked.rolling(5, min_periods=2).mean()]
    out += [r.std(axis=1).rolling(20, min_periods=10).mean()]
    with np.errstate(all="ignore"):
        out += [np.log(money.rolling(5).mean() / money.rolling(250, min_periods=60).mean())]
    a = pd.concat(out, axis=1).replace([np.inf, -np.inf], np.nan)
    usual = a.rolling(726, min_periods=120)
    z = (a - usual.mean()) / usual.std().clip(lower=1e-9)
    return z.clip(-3, 3).fillna(0.0).to_numpy(np.float32)


if __name__ == "__main__":
    full = market_state()
    cut = len(full) - 900
    gap = np.abs(market_state(cut) - full[:cut]).max()
    print("days, inputs:", full.shape, "| largest change when the last 900 days are removed:", gap)
