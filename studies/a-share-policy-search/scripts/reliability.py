"""How much of a finalist's result could be luck? Also tests the volatility brake and the mix.

    python reliability.py choose    # 2013-2020
    python reliability.py look      # 2021-2026, after `round3.py look`
    python reliability.py compare   # 2021-2026, old finalists against round 3, also as small accounts

Range: re-shuffle blocks of 40 days 5,000 times (blocks keep good and bad spells together).
Luck of trying many recipes: if N recipes had no skill at all, how good would the best one look?
(Bailey and Lopez de Prado, "The Deflated Sharpe Ratio".)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from backtest import stats
from common import CHOOSE, LOCKBOX, RESULTS
from evaluate import bench
from finalists import HALVES
from scipy.stats import kurtosis, norm, skew

BLOCK, DRAWS = 40, 5000


def ir(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x.mean(axis) / x.std(axis) * 242**0.5


def ranges(excess: pd.Series, seed: int = 0) -> dict:
    """90% range of the IR and of the yearly excess return; share of draws at or below zero."""
    x, rng = excess.to_numpy(), np.random.default_rng(seed)
    n = len(x)
    start = rng.integers(0, n, (DRAWS, n // BLOCK + 1))
    pick = (start[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n] % n
    draws = x[pick]
    q, m = ir(draws), draws.mean(1) * 242
    return {
        "ir": ir(x),
        "ir_low": np.quantile(q, 0.05),
        "ir_high": np.quantile(q, 0.95),
        "excess": x.mean() * 242,
        "excess_low": np.quantile(m, 0.05),
        "excess_high": np.quantile(m, 0.95),
        "chance_no_edge": (m <= 0).mean(),
    }


def best_of_luck(n_trials: int, spread: float) -> float:
    """Expected best yearly IR among n unskilled recipes whose IRs scatter by `spread`."""
    g = 0.5772
    return spread * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))


def beats_luck(excess: pd.Series, bar: float) -> float:
    """Probability that the true IR is above `bar`, allowing for fat tails."""
    x = excess.to_numpy()
    s, b = x.mean() / x.std(), bar / 242**0.5
    wide = 1 - skew(x) * s + (kurtosis(x, fisher=False) - 1) / 4 * s * s
    return float(norm.cdf((s - b) * np.sqrt(len(x) - 1) / np.sqrt(wide)))


def brake_share(market: pd.Series, limit: float = 0.20) -> pd.Series:
    """Share to invest, decided at each close: limit / (20-day swings of the market), at most 1.

    Only changes of 10 points or more (or back to fully invested) are made.
    """
    swings = market.rolling(20, min_periods=10).std() * 242**0.5
    want = (limit / swings).clip(upper=1).fillna(1.0).to_numpy()
    share, now = np.empty(len(want)), 1.0
    for i, w in enumerate(want):
        if abs(w - now) >= 0.1 or (w == 1.0 and now < 1.0):
            now = w
        share[i] = now
    return pd.Series(share, index=market.index)


def brake(ret: pd.Series, market: pd.Series) -> pd.Series:
    """Returns with the brake: traded the day after the decision, so in place from the day after
    that, at 0.15% per side. Cash earns nothing."""
    share = brake_share(market).shift(2).fillna(1.0).to_numpy()
    cost = 0.0015 * np.abs(np.diff(share, prepend=1.0))
    return pd.Series(share * ret.to_numpy() - cost, index=ret.index)


def compare() -> None:
    """Old and new finalists on the same days. Describes the second look; chooses nothing."""
    from backtest import Costs, simulate
    from evaluate import cached_score, market

    new = pd.read_csv(RESULTS / "look-round3-daily.csv", index_col=0)
    daily, index = {}, {"all": new["average stock"], "large": new["csi300"]}
    for t, tag in (("all", "tabular"), ("large", "sequence")):
        old = pd.read_csv(RESULTS / f"lockbox-{tag}-daily.csv", index_col=0)
        daily[t] = {"old": old[f"{t} finalist|base"], "new": new[f"{t} round 3|base"]}
        x = {k: (v - index[t]).to_numpy() for k, v in daily[t].items()}
        rng = np.random.default_rng(0)
        n = len(x["old"])
        start = rng.integers(0, n, (DRAWS, n // BLOCK + 1))
        pick = (start[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n] % n
        d = ir(x["new"][pick]) - ir(x["old"][pick])
        low, high = np.quantile(d, (0.05, 0.95))
        print(
            f"{t}: IR old {ir(x['old']):.2f}, new {ir(x['new']):.2f}; difference 90% range "
            f"{low:+.2f} to {high:+.2f}, new better in {(d > 0).mean():.0%} of draws; "
            f"link between their excess returns {np.corrcoef(x['old'], x['new'])[0, 1]:.2f}"
        )
        v = json.loads((RESULTS / f"decision-{tag}.json").read_text(encoding="utf-8"))[t]
        score = cached_score(v["score"], t)
        for name, c in (
            ("10m account", Costs()),
            ("10m account, 5 CNY minimum fee", Costs(min_fee=5.0)),
            ("1m account, 5 CNY minimum fee", Costs(account=1e6, min_fee=5.0)),
        ):
            r, _ = simulate(market(), score, *LOCKBOX, costs=c, **v["rule"])
            q = stats(r["ret"], index[t])
            print(f"   old recipe, {name}: {q['ex_ann']:.1%} above the benchmark, IR {q['ir']:.2f}")
    both = 0.5 * index["all"] + 0.5 * index["large"]
    for a, b in (("old", "old"), ("new", "old"), ("new", "new")):
        r = 0.5 * daily["all"][a] + 0.5 * daily["large"][b]
        q = stats(r, both)
        print(
            f"half {a} all market + half {b} large caps: {q['ann']:.1%} a year, Sharpe "
            f"{q['sharpe']:.2f}, worst fall {q['max_dd']:.1%}, IR {q['ir']:.2f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["choose", "look", "compare"])
    what = p.parse_args().what
    pd.set_option("display.width", 220)
    if what == "compare":
        return compare()
    span = CHOOSE if what == "choose" else LOCKBOX
    index = {t: bench(t, *span) for t in ("all", "large")}
    if what == "choose":
        from round3 import trade  # only here: loads all scores

        decision = json.loads((RESULTS / "decision-round3.json").read_text(encoding="utf-8"))
        daily = {
            t: trade(tuple(v["groups"]), t, v["rule"], *span)[0]["ret"] for t, v in decision.items()
        }
        halves = HALVES
    else:
        table = pd.read_csv(RESULTS / "look-round3-daily.csv", index_col=0)
        daily = {t: table[f"{t} round 3|base"] for t in index}
        halves = (("2021", "2023-12-31"), ("2024", "2026-12-31"))
    daily["mix"], index["mix"] = (0.5 * d["all"] + 0.5 * d["large"] for d in (daily, index))

    tried = pd.concat(
        [pd.read_csv(RESULTS / f"choose-{t}.csv") for t in ("tabular", "sequence")]
        + [pd.read_csv(RESULTS / f"round3-{t}.csv") for t in ("designs", "choose")]
    )
    lines = []
    for t, r in daily.items():
        x = r - index[t]
        years = np.sqrt(len(x) / 242)
        # Scatter of skill-free IRs: at least 1 / sqrt(years), the noise of a single recipe.
        some = tried if t == "mix" else tried[tried["track"] == t]
        bar = best_of_luck(len(some), 1 / years)
        row = {"policy": t, **ranges(x), "tried": len(some), "best_of_luck": bar}
        lines.append(row | {"beats_luck": beats_luck(x, bar)})
        for name, y in (("plain", r), ("brake", brake(r, index[t]))):
            q = [stats(y[a:b]) for a, b in (*halves, span)]
            print(
                f"{t:6s} {name}: Sharpe {q[0]['sharpe']:.2f} / {q[1]['sharpe']:.2f}, all "
                f"{q[2]['sharpe']:.2f}; a year {q[2]['ann']:.1%}; worst fall {q[2]['max_dd']:.1%}"
            )
    out = pd.DataFrame(lines)
    out.to_csv(
        RESULTS / f"reliability-{what}.csv", index=False, float_format="%.4g", lineterminator="\n"
    )
    print(out.round(3).T.to_string())
    print("link between the two tracks' excess returns:", end=" ")
    print(np.corrcoef(daily["all"] - index["all"], daily["large"] - index["large"])[0, 1].round(2))


if __name__ == "__main__":
    main()
