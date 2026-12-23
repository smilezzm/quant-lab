"""Two sanity checks behind the README's claims.

python checks.py delay              # does the edge fade slowly, or die after a day (a leak)?
python checks.py recompute          # lockbox results again, from holdings and closing prices
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from backtest import simulate, stats
from common import CHOOSE, LOCKBOX, RESULTS
from evaluate import bench, cached_score, market


def finalist(tag: str, track: str) -> dict:
    return json.loads((RESULTS / f"decision-{tag}.json").read_text(encoding="utf-8"))[track]


def delay(late: int) -> str:
    """The all-market finalist on 2013-2020 with every score used `late` days too late."""
    f = finalist("tabular", "all")
    s = cached_score(f["score"], "all")
    if late:
        s = np.vstack([np.full_like(s[:late], np.nan), s[:-late]])
    r, _ = simulate(market(), s, *CHOOSE, **f["rule"])
    q = stats(r["ret"], bench("all", *CHOOSE))
    return (
        f"{late:2d} days late: {q['ex_ann']:.1%} a year above the average stock, IR {q['ir']:.2f}"
    )


def recompute(job: tuple[str, str]) -> str:
    tag, track = job
    M, f = market(), finalist(tag, track)
    s = cached_score(f["score"], track)
    r, w = simulate(M, s, *LOCKBOX, **f["rule"])
    a, n = M.row(LOCKBOX[0]), len(w)
    close = M.close[a - 1 : a + n]
    move = np.nan_to_num(close[1:] / close[:-1] - 1)
    # Yesterday's holdings x today's close-to-close move, minus costs.
    held = np.zeros(n)
    held[1:] = (w[:-1] * move[1:]).sum(1)
    held -= r["cost"].to_numpy()
    # No simulator: 20 overlapping books, each owning one day's top K in equal weights, no costs.
    top = np.argsort(-np.where(np.isfinite(s), s, -np.inf), axis=1)[:, : f["rule"]["K"]]
    plain = np.array(
        [np.mean([move[i][top[a + i - 2 - k]].mean() for k in range(20)]) for i in range(n)]
    )
    yearly = [(1 + x).prod() ** (242 / n) - 1 for x in (r["ret"].to_numpy(), held, plain)]
    text = "simulator {:.1%}, from holdings {:.1%}, plain top K without costs {:.1%}".format(
        *yearly
    )
    return f"{tag} {track}: {text}, largest weight {w.max():.1%}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["delay", "recompute"])
    what = p.parse_args().what
    with ProcessPoolExecutor(4) as pool:
        if what == "delay":
            lines = pool.map(delay, (0, 1, 5, 20))
        else:
            lines = pool.map(
                recompute, (("tabular", "all"), ("tabular", "large"), ("sequence", "large"))
            )
        for line in lines:
            print(line, flush=True)


if __name__ == "__main__":
    main()
