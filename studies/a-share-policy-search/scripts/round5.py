"""Round 5: the best policy for a small account (100,000 CNY). Rules: ../small-account.md

python round5.py ranges   # old scores, 2013-2020 only: which rule settings make sense?
python round5.py tables   # rankings of every score, saved for `grid`
python round5.py grid     # every score x every rule x 30 lives, 2016-2026
python round5.py walk     # each year traded with the winner of the five years before it
python round5.py stress   # the joined result under harsher conditions, and other sizes
python round5.py brakes   # does holding less in bad times help?
python round5.py trust    # other ways to choose, redrawn histories, luck of many tries
python round5.py funds    # what index funds did, for comparison
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
import pandas as pd
from backtest import average_return, index_return, stats
from common import LOCKBOX, RESULTS, WORK, load, main_board, universe
from finalists import GRU
from portfolio import benchmark_weights
from reliability import BLOCK, best_of_luck, brake_share, ir
from round3 import OLD, member
from round4 import SPAN, SWITCH, YEARS, nets
from small import (
    LIVES,
    SmallCosts,
    SmallMarket,
    SmallRule,
    centered_risk,
    hidden_stocks,
    live,
    prepare,
    ranking,
)

LOOK_BACK = 5
FOLDER = WORK / "round5"
GRID = {
    "all": {"K": (5, 8, 12, 20, 30), "band": (0.05, 0.10, 0.20, 0.35), "spread": (0.0, 3.0, 10.0)},
    "large": {"K": (5, 8, 12, 20, 30), "band": (0.15, 0.30, 0.50), "spread": (0.0, 3.0, 10.0)},
}
EVERY = (1, 5)
SIX, THREE = range(6), range(3)


def candidates(track: str) -> dict[str, tuple[str, ...]]:
    """Name -> groups of scores; the groups count equally."""
    new = {d: nets(d, track, SIX) for d in ("raw2", "slow2", "rawslow2", "main2")}
    fresh2 = nets("fresh2", track, SIX)
    trees2 = "+".join(f"trees2-all-h{h}" for h in (5, 10, 20))
    out = {"round 1": (OLD[track],), "gru": (GRU,), "trees2": (trees2,), "fresh2": (fresh2,)}
    out |= {d: (nets(d, track, SIX),) for d in ("cross", "recent")}
    out |= {d: (nets(d, track, THREE),) for d in ("fresh4", "tune")}
    out |= {d: (g,) for d, g in new.items()}
    out["fresh2 + round 1"] = (fresh2, OLD[track])
    out["fresh2 + gru"] = (fresh2, GRU)
    out["fresh2 + raw2"] = (fresh2, new["raw2"])
    out["all new nets"] = (fresh2, *new.values())
    out["everything new + round 1"] = (fresh2, *new.values(), trees2, OLD[track])
    return out


OLD_ONLY = ("round 1", "gru", "cross", "recent", "fresh4", "fresh2", "tune")


def rules(track: str) -> list[SmallRule]:
    g = GRID[track]
    return [
        SmallRule(K=k, band=b, every=e, spread=s)
        for k, b, s, e in product(g["K"], g["band"], g["spread"], EVERY)
    ]


@cache
def market(price: str = "vwap", strict: bool = False) -> SmallMarket:
    return SmallMarket(price, strict)


@cache
def allowed(track: str, chinext: bool = False) -> np.ndarray:
    board = main_board()
    if chinext:
        from common import meta

        board = board | np.array([s[2:4] == "30" for s in meta()["stocks"]])
    ok = universe() & board
    return ok & load("in_csi300") if track == "large" else ok


@cache
def bench(track: str) -> pd.Series:
    span = ("2013-01-01", LOCKBOX[1])
    if track == "large":
        return index_return(market(), "csi300", *span)
    return average_return(market(), allowed("all"), *span)


@cache
def risk(track: str):
    if track == "large":
        center = benchmark_weights("csi300")
    else:
        w = allowed("all").astype(np.float32)
        center = w / np.maximum(w.sum(1, keepdims=True), 1)
    return centered_risk(center, market())


@cache
def lives_hidden() -> np.ndarray:
    return hidden_stocks(len(market().gone))


def table_file(track: str, name: str):
    return FOLDER / f"{track}-{name.replace(' ', '').replace('+', '-')}.npz"


def make_table(job) -> None:
    track, name, groups, *chinext = job
    path = table_file(track, name + (" chinext" if chinext else ""))
    np.savez(path, **prepare(ranking(groups, member(track)), allowed(track, bool(chinext))))


@cache
def table(track: str, name: str) -> dict:
    with np.load(table_file(track, name)) as z:
        return {k: z[k] for k in z.files}


def warm(tracks=("all", "large")) -> None:
    """Load the big arrays once, before the work is spread over processes that share them."""
    market()
    lives_hidden()
    for t in tracks:
        allowed(t)
        bench(t)
        risk(t)


def run_life(track, ready, rule, k, span, costs=None, M=None):
    """Life number k; k = -1 is the account that sees every stock."""
    hidden, phase = (lives_hidden()[k], k % rule.every) if k >= 0 else (None, 0)
    return live(M or market(), ready, risk(track), rule, *span, costs, hidden, phase)


def moments(r: pd.Series, B: pd.Series) -> np.ndarray:
    """Per year: days, sums and squares of the excess return and of the return, growth of both."""
    x, year = r - B[r.index], r.index.str[:4]
    f = pd.DataFrame({"n": 1.0, "x": x, "xx": x**2, "r": r, "rr": r**2, "g": np.log1p(r)})
    f["b"] = np.log1p(B[r.index])
    return f.groupby(year.to_numpy()).sum().to_numpy()


def grid_run(job) -> dict:
    track, name, rule, span, lives = job
    ready, many, extra = table(track, name), [], []
    for k in range(lives):
        d, _, _ = run_life(track, ready, rule, k, span)
        many.append(moments(d["ret"], bench(track)))
        extra.append([d["turnover"].mean() * 242, d["cost"].mean() * 242, d["orders"].mean() * 242,
                      d["held"].mean(), d["invested"].mean()])  # fmt: skip
    q = {"track": track, "candidate": name, **rule.__dict__}
    q |= dict(
        zip(("turn", "cost", "orders", "held", "invested"), np.mean(extra, axis=0), strict=True)
    )
    return {"info": q, "m": np.stack(many)}


def ir_of(m: np.ndarray) -> np.ndarray:
    """Yearly information ratio from moments summed over the year axis (-2)."""
    s = m.sum(-2)
    mean = s[..., 1] / s[..., 0]
    return mean / np.sqrt(s[..., 2] / s[..., 0] - mean**2) * 242**0.5


def spread_out(todo: list, jobs: int, chunk: int = 2) -> list:
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(grid_run, todo, chunksize=chunk))


def ranges(jobs: int) -> None:
    """Old scores on 2013-2020 only: does the simulator behave, and which settings make sense?"""
    FOLDER.mkdir(exist_ok=True)
    span, use = ("2013-01-01", "2020-12-31"), ("round 1", "gru", "cross", "recent")
    todo = [(t, n, g) for t in ("all", "large") for n, g in candidates(t).items() if n in use]
    todo = [j for j in todo if not table_file(*j[:2]).exists()]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(make_table, todo))
    warm()
    done = spread_out(
        [(t, n, r, span, 10) for t in ("all", "large") for n in use for r in rules(t)], jobs
    )
    t = pd.DataFrame([d["info"] for d in done])
    t["ir"] = [ir_of(d["m"]).mean() for d in done]
    t["ex"] = [np.mean(d["m"].sum(1)[:, 1] / d["m"].sum(1)[:, 0]) * 242 for d in done]
    for track, part in t.groupby("track"):
        print(f"\n{track}: average IR and excess return, 2013-2020, old scores")
        print(part.pivot_table(index="candidate", columns="K", values="ir").round(2))
        for a in ("K", "band", "every", "spread"):
            see = ["ir", "ex", "turn", "cost", "orders", "held", "invested"]
            print(part.groupby(a)[see].mean().round(3))


def ready_to_rank(track: str, groups: tuple[str, ...]) -> bool:
    """Are all models of this candidate trained up to the last year?"""
    for part in "+".join(groups).split("+"):
        if part.startswith("net:"):
            name, _, seed = part[4:].partition("@")
            if not (WORK / "net" / f"{name}-s{seed}-2026.npy").exists():
                return False
        elif part[:4] != "seq:" and not (WORK / "pred" / f"{part}.npy").exists():
            return False
    return True


def tables(jobs: int) -> None:
    """Rankings of all candidates whose models are finished."""
    FOLDER.mkdir(exist_ok=True)
    todo = [(t, n, g) for t in ("all", "large") for n, g in candidates(t).items()]
    todo = [j for j in todo if ready_to_rank(j[0], j[2]) and not table_file(*j[:2]).exists()]
    allowed("all"), allowed("large")
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(make_table, todo))
    print(len(todo), "new rankings:", ", ".join(f"{t} {n}" for t, n, _ in todo))


def grid_file(track: str, name: str):
    return table_file(track, name).with_suffix(".grid.pkl")


def grid(jobs: int) -> None:
    """Trades every ranked candidate that has no result yet; joins the files once all are there."""
    every = [(t, n) for t in ("all", "large") for n in candidates(t)]
    todo = [j for j in every if table_file(*j).exists() and not grid_file(*j).exists()]
    warm()
    with ProcessPoolExecutor(jobs) as pool:
        for track, name in todo:
            work = [(track, name, r, SPAN, LIVES) for r in rules(track)]
            pd.to_pickle(list(pool.map(grid_run, work)), grid_file(track, name))
            print(track, name, "traded", flush=True)
    missing = [j for j in every if not grid_file(*j).exists()]
    if missing:
        return print("still missing:", missing)
    done = [d for j in every for d in pd.read_pickle(grid_file(*j))]
    info = pd.DataFrame([d["info"] for d in done])
    m = np.stack([d["m"] for d in done])  # recipe x life x year x moments
    np.save(FOLDER / "grid.npy", m)
    for i in range(m.shape[2]):
        info[f"ir_{2016 + i}"] = ir_of(m[:, :, i : i + 1]).mean(1)
    info.to_csv(RESULTS / "round5-grid.csv", index=False, float_format="%.4g", lineterminator="\n")
    print(len(info), "recipes x", LIVES, "lives saved")


def read() -> tuple[pd.DataFrame, np.ndarray]:
    return pd.read_csv(RESULTS / "round5-grid.csv"), np.load(FOLDER / "grid.npy")


def smooth_marks(info: pd.DataFrame, mark: np.ndarray) -> np.ndarray:
    """Average mark of each recipe and its direct neighbours in the grid of rules."""
    out = np.empty(len(info))
    where = {
        (r.track, r.candidate, r.every, r.K, r.band, r.spread): i
        for i, r in enumerate(info.itertuples())
    }
    for (track, name, every, K, band, spread), i in where.items():
        g, me, near = GRID[track], {"K": K, "band": band, "spread": spread}, [mark[i]]
        for key, v in me.items():
            at = g[key].index(v)
            for other in g[key][max(at - 1, 0) : at + 2]:
                if other != v:
                    n = me | {key: other}
                    near.append(mark[where[track, name, every, n["K"], n["band"], n["spread"]]])
        out[i] = np.mean(near)
    return out


def winner(info, m, track: str, first: int, last: int, only=None) -> int:
    a, b = first - 2016, last - 2016 + 1
    mark = smooth_marks(info, ir_of(m[:, :, a:b]).mean(1))
    ok = (info["track"] == track).to_numpy()
    if only:
        ok = ok & info["candidate"].isin(only).to_numpy()
    return int(np.argmax(np.where(ok, mark, -np.inf)))


def pick_of(info, i: int) -> dict:
    r = info.iloc[i]
    rule = {"K": int(r.K), "band": float(r.band), "every": int(r.every), "spread": float(r.spread)}
    return {"candidate": r.candidate, "rule": rule}


def joined_life(job) -> pd.Series:
    """One life through 2021-2026, each year with its own recipe."""
    track, picks, k, setup = job
    M = market(setup.get("price", "vwap"), setup.get("strict", False))
    costs = SmallCosts(account=setup.get("account", 1e5), min_fee=setup.get("min_fee", 5.0))
    if setup.get("double"):
        costs = costs.double()
    parts, before = [], None
    for y, w in picks.items():
        ready = table(track, w["candidate"] + setup.get("suffix", ""))
        if setup.get("late"):
            ready = {n: np.concatenate([v[:1], v[:-1]]) for n, v in ready.items()}
        span = (f"{int(y) - 1}-07-01", setup.get("until", min(f"{y}-12-31", LOCKBOX[1])))
        d, _, _ = run_life(track, ready, SmallRule(**w["rule"]), k, span, costs, M)
        r = d["ret"][str(y) :].copy()
        if before not in (None, w):
            r.iloc[0] -= SWITCH * (2 if setup.get("double") else 1)
        before = w
        parts.append(r)
    return pd.concat(parts).rename(k)


def describe(R: pd.DataFrame, B: pd.Series) -> dict:
    """Averages over the lives, and how far apart the lives end."""
    each = pd.DataFrame([stats(R[c], B[R.index]) for c in R])
    out = {k: each[k].mean() for k in ("ann", "ex_ann", "ir", "sharpe", "vol", "max_dd")}
    out |= {
        "ex_low": each["ex_ann"].quantile(0.1),
        "ex_high": each["ex_ann"].quantile(0.9),
        "worst_dd": each["max_dd"].min(),
        "beat": (each["ex_ann"] > 0).mean(),
    }
    year = R.index.str[:4]
    gain = (1 + R).groupby(year).prod().sub((1 + B[R.index]).groupby(year).prod(), axis=0)
    return out | {f"ex_{y}": v for y, v in gain.mean(axis=1).items()}


def play(pool, track, picks, setup, lives=LIVES) -> pd.DataFrame:
    return pd.concat(
        pool.map(joined_life, [(track, picks, k, setup) for k in range(lives)]), axis=1
    )


def old_recipe(track: str) -> dict:
    """The recipe of rounds 1 and 2 as it is, in an account that is far too small for it."""
    rule = {"K": 100, "band": 0.25, "every": 1, "spread": 0.0}
    if track == "large":
        rule |= {"K": 30, "band": 0.30}
    w = {"candidate": "round 1" if track == "all" else "gru", "rule": rule}
    return {str(y): w for y in YEARS}


def typical_lives(track: str, R: pd.DataFrame) -> pd.DataFrame:
    """The unlucky, the middle and the lucky life (10%, 50%, 90% by final wealth), and the index."""
    order = (1 + R).prod().sort_values().index
    names = {"unlucky": 0.1, "middle": 0.5, "lucky": 0.9}
    out = {f"{track} {n}": R[order[round(q * (len(order) - 1))]] for n, q in names.items()}
    return pd.DataFrame(out | {f"{track} benchmark": bench(track)[R.index]})


def walk(jobs: int) -> None:
    warm()
    info, m = read()
    lines, decision, daily = [], {}, {}
    with ProcessPoolExecutor(jobs) as pool:
        for track in ("all", "large"):
            picks = {
                str(y): pick_of(info, winner(info, m, track, y - LOOK_BACK, y - 1)) for y in YEARS
            }
            now = pick_of(info, winner(info, m, track, 2022, 2026))
            decision[track] = {"by_year": picks, "2027": now}
            old_way = {
                str(y): pick_of(info, winner(info, m, track, y - LOOK_BACK, y - 1, OLD_ONLY))
                for y in YEARS
            }
            for what, p in (
                ("chosen on 5 years", picks),
                ("same way, old scores only", old_way),
                ("old recipe, unchanged", old_recipe(track)),
            ):
                R = play(pool, track, p, {})
                lines.append({"track": track, "what": what, **describe(R, bench(track))})
                if p is picks:
                    daily[track] = R
                    lines.append(
                        {"track": track, "what": "same, sees every stock"}
                        | describe(joined_life((track, p, -1, {})).to_frame(), bench(track))
                    )
    t = pd.DataFrame(lines)
    t.to_csv(RESULTS / "round5-walk.csv", index=False, float_format="%.4g", lineterminator="\n")
    text = json.dumps(decision, indent=2) + "\n"
    (RESULTS / "decision-round5.json").write_text(text, encoding="utf-8", newline="\n")
    pd.to_pickle(daily, FOLDER / "daily.pkl")
    pd.concat([typical_lives(track, R) for track, R in daily.items()], axis=1).to_csv(
        RESULTS / "round5-daily.csv", float_format="%.6f", lineterminator="\n"
    )
    print(t.round(3).T.to_string())
    for track, v in decision.items():
        for y, w in (*v["by_year"].items(), ("2027", v["2027"])):
            print(track, y, w["candidate"], w["rule"])


SETUPS = [
    {"name": "base"},
    {"name": "double costs", "double": True},
    {"name": "one day late", "late": True},
    {"name": "filled at the opening", "price": "open"},
    {"name": "filled at the close", "price": "close"},
    {"name": "no fills on limit days", "strict": True},
    {"name": "with ChiNext", "suffix": " chinext"},
    {"name": "30,000 CNY", "account": 3e4},
    {"name": "50,000 CNY", "account": 5e4},
    {"name": "200,000 CNY", "account": 2e5},
    {"name": "500,000 CNY", "account": 5e5},
    {"name": "1 million CNY", "account": 1e6},
]


def stress(jobs: int) -> None:
    decision = json.loads((RESULTS / "decision-round5.json").read_text(encoding="utf-8"))
    used = {(t, w["candidate"]) for t, v in decision.items() for w in v["by_year"].values()}
    todo = [(t, n, candidates(t)[n], True) for t, n in sorted(used)]
    todo = [j for j in todo if not table_file(j[0], j[1] + " chinext").exists()]
    allowed("all", True), allowed("large", True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(make_table, todo))
    warm()
    for s in SETUPS:  # loaded once, shared by all processes
        market(s.get("price", "vwap"), s.get("strict", False))
    lines = []
    with ProcessPoolExecutor(jobs) as pool:
        for track, v in decision.items():
            for s in SETUPS:
                R = play(pool, track, v["by_year"], s)
                lines.append({"track": track, "setup": s["name"], **describe(R, bench(track))})
    t = pd.DataFrame(lines)
    t.to_csv(RESULTS / "round5-stress.csv", index=False, float_format="%.4g", lineterminator="\n")
    print(t.round(3).to_string())


def trend_share(index: pd.Series) -> pd.Series:
    """Half invested while the average stock is below its 120-day average."""
    level = (1 + index).cumprod()
    return (level < level.rolling(120, min_periods=60).mean()).map({True: 0.5, False: 1.0})


def braked(R: pd.DataFrame, share: pd.Series) -> pd.DataFrame:
    """Returns with only `share` invested: decided at a close, traded the next day, 0.2% a side."""
    s = share.shift(2).fillna(1.0)
    return R.mul(s, axis=0).sub(0.002 * s.diff().abs().fillna(0.0), axis=0)


def brakes(jobs: int) -> None:
    """Does holding less in bad times help? Judged on 2016-2020 with the recipe chosen there."""
    warm()
    decision = json.loads((RESULTS / "decision-round5.json").read_text(encoding="utf-8"))
    joined, lines = pd.read_pickle(FOLDER / "daily.pkl"), []
    with ProcessPoolExecutor(jobs) as pool:
        for track, v in decision.items():
            w = v["by_year"]["2021"]
            before = play(pool, track, {"2016": w}, {"until": "2020-12-31"})
            shares = {"trend": trend_share(bench(track)), "swings": brake_share(bench(track))}
            for name, share in {"none": None, **shares}.items():
                for R, spans in (
                    (before, (("2016", "2018-12-31"), ("2019", "2020-12-31"))),
                    (joined[track], (("2021", "2026-12-31"),)),
                ):
                    x = R if share is None else braked(R, share[R.index])
                    for a, b in spans:
                        q = describe(x[a:b], bench(track))
                        see = {k: q[k] for k in ("ann", "sharpe", "max_dd")}
                        lines.append({"track": track, "brake": name, "from": a, **see})
    t = pd.DataFrame(lines)
    t.to_csv(RESULTS / "round5-brakes.csv", index=False, float_format="%.4g", lineterminator="\n")
    print(t.round(3).to_string())


def trust(jobs: int) -> None:
    """How sure is the result? Other ways to choose, redrawn histories, luck of many tries."""
    warm()
    info, m = read()
    track, B, lines = "all", bench("all"), []

    def add(what: str, picks: dict, R: pd.DataFrame) -> None:
        seen = " > ".join(
            dict.fromkeys(f"{w['candidate']} {w['rule']['K']}" for w in picks.values())
        )
        lines.append({"what": what, **describe(R, B), "picks": seen})

    def choose(back: int, part: pd.DataFrame, moments_of: np.ndarray, smooth: bool = True) -> dict:
        out = {}
        for y in YEARS:
            a, b = y - back - 2016, y - 2016
            mark = ir_of(moments_of[:, :, max(a, 0) : b]).mean(1)
            if smooth:
                mark = smooth_marks(part, mark)
            out[str(y)] = pick_of(part, int(np.argmax(mark)))
        return out

    mine = (info["track"] == track).to_numpy()
    part, own = info[mine].reset_index(drop=True), m[mine]
    few = (part["K"] <= 12).to_numpy()
    calm = few & (part["every"] == 5).to_numpy()
    ways = {
        "5 years, as planned": choose(5, part, own),
        "3 years": choose(3, part, own),
        "4 years": choose(4, part, own),
        "all years since 2016": choose(99, part, own),
        "5 years, no neighbours": choose(5, part, own, smooth=False),
        "5 years, at most 12 stocks": choose(5, part[few].reset_index(drop=True), own[few], False),
        "5 years, at most 12 stocks, weekly": choose(
            5, part[calm].reset_index(drop=True), own[calm], False
        ),
        "the recipe for 2027 in every year (hindsight)": {
            str(y): pick_of(info, winner(info, m, track, 2022, 2026)) for y in YEARS
        },
    }
    with ProcessPoolExecutor(jobs) as pool:
        plays = {what: play(pool, track, picks, {}) for what, picks in ways.items()}
        half = {"account": 5e4}  # each half pays its own minimum fees
        both = play(pool, "all", ways["5 years, as planned"], half)
        both = 0.5 * both + 0.5 * play(pool, "large", old_recipe("large"), half)
    for what, picks in ways.items():
        add(what, picks, plays[what])
    add("half the money in the large-cap GRU recipe", ways["5 years, as planned"], both)
    t = pd.DataFrame(lines)
    t.to_csv(RESULTS / "round5-trust.csv", index=False, float_format="%.4g", lineterminator="\n")
    print(t.round(3).T.to_string())
    x = plays["5 years, as planned"].sub(B[next(iter(plays.values())).index], axis=0).to_numpy()
    n = len(x)
    rng = np.random.default_rng(0)
    irs, gains = [], []
    for _ in range(1000):  # blocks of 40 days, the same ones for all lives
        at = (rng.integers(0, n, n // BLOCK + 1)[:, None] + np.arange(BLOCK)).ravel()[:n] % n
        irs.append(ir(x[at], 0).mean())
        gains.append(x[at].mean() * 242)
    bar = best_of_luck(len(part), (242 / n) ** 0.5)
    print(
        f"IR {ir(x, 0).mean():.2f}, 90% range {np.quantile(irs, 0.05):.2f} to "
        f"{np.quantile(irs, 0.95):.2f}; excess 90% range {np.quantile(gains, 0.05):.1%} to "
        f"{np.quantile(gains, 0.95):.1%}; below zero in {np.mean(np.array(gains) <= 0):.1%}; best of "
        f"{len(part)} unskilled recipes would show about {bar:.2f}"
    )


def funds() -> None:
    """Index funds: just holding them, or always holding the strongest one (weekly check)."""
    M, fee = market(), 0.002 / 242
    R = pd.DataFrame({n: index_return(M, n, *SPAN) - fee for n in ("csi300", "csi500", "csi1000")})
    out = {n: R[n] for n in R}
    for back in (20, 60, 120):
        level = (1 + R).cumprod()
        gain = level / level.shift(back) - 1
        want = gain.fillna(-1.0).idxmax(axis=1).where(gain.max(axis=1) > 0, "cash")
        want = want.where(np.arange(len(want)) % 5 == 0).ffill()
        have = want.shift(2).fillna("cash")  # decided at a close, bought during the next day
        r = pd.Series([R.at[d, h] if h != "cash" else 0.0 for d, h in have.items()], index=R.index)
        out[f"strongest of {back} days"] = r - 0.0016 * (have != have.shift(1))
    lines = []
    for n, r in out.items():
        for tag, a in (
            ("2016-2020", ("2016", "2020-12-31")),
            ("2021-2026", ("2021", "2026-12-31")),
        ):
            q = stats(r[a[0] : a[1]])
            lines.append({"what": n, "years": tag, **q})
    print(pd.DataFrame(lines).round(3).to_string())
    pd.DataFrame(lines).to_csv(
        RESULTS / "round5-funds.csv", index=False, float_format="%.4g", lineterminator="\n"
    )


STEPS = {
    "ranges": ranges, "tables": tables, "grid": grid, "walk": walk, "stress": stress,
    "brakes": brakes, "trust": trust,
}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=[*STEPS, "funds"])
    p.add_argument("--jobs", type=int, default=30)
    a = p.parse_args()
    pd.set_option("display.width", 220)
    if a.what == "funds":
        funds()
    else:
        STEPS[a.what](a.jobs)


if __name__ == "__main__":
    main()
