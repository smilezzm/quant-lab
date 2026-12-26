"""Where does round 4's all-market gain come from? Explanations only, nothing is chosen here.

    python round4_checks.py          # writes results/round4-checks.csv

Compares the net that forgets fast (fresh2) with its parent that does not (cross) under one and the
same trading rule (fresh1, fresh3 and three more random starts were trained afterwards, to see whether the
gain depends on hitting the setting exactly): month by month (a leak at New Year would sit in January), by company size, by
single stocks, and after removing what common styles (market, size, swings, ...) explain.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from backtest import stats
from common import LOCKBOX, RESULTS, WORK, daily_rank_ic, days, ffill, load, universe
from evaluate import bench, market, rows
from portfolio import benchmark_weights, risk_model, size_z
from round3 import blend, trade_scores
from round4 import nets

RULE = {"risk": 50, "horizon": 2, "max_active": 0.005, "size_pen": 0.0}
SCORES = {  # half-life of a day's weight in training: endless, 4, 3, 2, 1 years
    "cross": nets("cross", "all"),
    "fresh4": nets("fresh4", "all"),
    "fresh3": nets("fresh3", "all"),
    "fresh2": nets("fresh2", "all"),
    "fresh1": nets("fresh1", "all"),
    "fresh2, new random starts": nets("fresh2", "all", (3, 4, 5)),
}


def run(job) -> dict:
    name, group = job
    z = blend((group,), "all")
    r, w = trade_scores(z, "all", RULE, *LOCKBOX)
    a, b = np.searchsorted(days(), [LOCKBOX[0], LOCKBOX[1]], side="left")
    b = a + len(r)
    B = bench("all", *LOCKBOX)
    gap = r["ret"] - B
    out = {"score": name, "ir": stats(r["ret"], B)["ir"], "turnover": r["turnover"].mean() * 242}
    year = gap.index.str[:4]
    out |= {f"ir_{y}": g.mean() / g.std() * 242**0.5 for y, g in gap.groupby(year)}
    out["held"] = r["held"].mean()

    month = gap.index.str[5:7]
    for m in sorted(set(month)):
        out[f"gain_month_{m}"] = gap[month == m].sum() / 6
    target = np.full(universe().shape, np.nan, dtype=np.float32)
    target[rows()[:, 0], rows()[:, 1]] = np.load(WORK / "own-h10.npy")
    ic = pd.Series(daily_rank_ic(z[a:b], target[a:b], universe()[a:b]), index=gap.index)
    for q in range(4):
        out[f"ic_quarter_{q + 1}"] = ic[(gap.index.str[5:7].astype(int) - 1) // 3 == q].mean()

    # what does it hold, compared with the average stock?
    bw, size = benchmark_weights("all")[a:b], size_z()[a:b]
    out["size_tilt"] = float(((w - bw) * size).sum(1).mean())
    close = ffill(load("close"))
    ret = np.nan_to_num(np.clip(close[a:b] / close[a - 1 : b - 1] - 1, -0.3, 0.3))
    before = np.vstack([np.zeros((1, w.shape[1])), w[:-1] - bw[:-1]])
    each = (before * ret).sum(0)
    order = np.argsort(-each)
    out["gain_sum_simple"] = each.sum()  # before costs, close to close
    for n in (10, 50):
        rest = before.copy()
        rest[:, order[:n]] = 0
        x = (rest * ret).sum(1)
        out[f"without_best_{n}_share_left"] = x.sum() / each.sum()
    out["stocks_gaining"] = float((each[np.abs(each) > 1e-6] > 0).mean())

    # remove what the 15 common movements and size explain, day by day
    start, loads, _own = risk_model()
    U, left = universe(), []
    for t in range(a + 1, b):
        k = np.searchsorted(start, t, side="right") - 1
        s = np.flatnonzero(U[t - 1])
        D = np.column_stack([np.ones(len(s)), size[t - 1 - a, s], size[t - 1 - a, s] ** 2])
        D = np.column_stack([D, loads[k][s] / loads[k][s].std(0)])
        coef = np.linalg.lstsq(D, ret[t - a, s], rcond=None)[0]
        own = ret[t - a, s] - D @ coef
        left.append((before[t - a, s] * own).sum())
    left = np.array(left)
    out["own_moves_gain_a_year"] = left.mean() * 242
    out["own_moves_ir"] = left.mean() / left.std() * 242**0.5
    return out


def main() -> None:
    market(), risk_model()
    with ProcessPoolExecutor(6) as pool:
        table = pd.DataFrame(pool.map(run, SCORES.items()))
    table.to_csv(
        RESULTS / "round4-checks.csv", index=False, float_format="%.4g", lineterminator="\n"
    )
    print(table.set_index("score").T.round(4).to_string())


if __name__ == "__main__":
    main()
