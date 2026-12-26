"""Round 3: compare net designs, blends and portfolio rules on 2013-2020, then one second look.

    python round3.py designs                 # which net design? (2 random starts each)
    python round3.py choose                  # which blend and which portfolio rule? (6 starts)
    python round3.py look                    # 2021-2026, finalists only, refuses to run twice

The rules were written into README.md ("Round 3: rules") before any round 3 model was trained.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
import pandas as pd
from backtest import Costs, Market, simulate, stats
from common import CHOOSE, LOCKBOX, RESULTS, load, universe
from evaluate import bench, market, score_matrix
from finalists import GRU, HALVES, TABULAR
from finalists import RULES as TOP_K
from portfolio import Rule, normal_scores, risk_model, simulate_optimized

MAX_STOCKS = 300  # average number held; more is not practical
DESIGNS = ("raw", "own", "cross", "recent")
WINNER = {"all": "recent", "large": "cross"}  # result of `designs`
OLD = {"all": TABULAR["all"]["trees+nets"], "large": TABULAR["large"]["everything"]}
WEIGHTS = {  # settings of the risk-model portfolio; ranges fixed with the OLD scores only
    "all": [
        {"risk": r, "horizon": h, "max_active": m, "size_pen": s}
        for r, h, m, s in product((50, 100, 200), (2, 4, 7), (0.005, 0.01), (0.0, 0.004))
    ],
    "large": [
        {"risk": r, "horizon": h, "max_active": m}
        for r, h, m in product((10, 25, 50), (4, 8, 12), (0.02, 0.04))
    ],
}


def member(track: str) -> np.ndarray:
    return universe() & load("in_csi300") if track == "large" else universe()


@cache
def blend(groups: tuple[str, ...], track: str) -> np.ndarray:
    """Each group is a "+" list of scores; groups count equally. Bell-curve values per day."""
    m = member(track)
    once = {g: normal_scores(score_matrix(g, m), m) for g in dict.fromkeys(groups)}
    parts = [once[g] for g in groups]
    return normal_scores(sum(parts), m) if len(parts) > 1 else parts[0]


def blends(track: str) -> dict[str, tuple[str, ...]]:
    one, two = f"net:{WINNER[track]}-{track}", f"net:cross-{track}+net:recent-{track}"
    out = {"round 1": (OLD[track],), "gru": (GRU,), "round 1 + gru": (OLD[track], GRU)}
    for name, new in (("winner", one), ("both", two)):
        out[name] = (new,)
        out[f"{name} + gru"] = (new, GRU)
        out[f"{name} + round 1"] = (new, OLD[track])
        out[f"{name} + round 1 + gru"] = (new, OLD[track], GRU)
    return out


def trade(groups, track, rule, start, end, M=None, costs=None, late=False):
    """rule has "K" -> old top-K rules, otherwise the risk-model portfolio."""
    return trade_scores(blend(groups, track), track, rule, start, end, M, costs, late)


def trade_scores(z, track, rule, start, end, M=None, costs=None, late=False):
    M = M or market()
    if late:
        z = np.vstack([np.full_like(z[:1], np.nan), z[:-1]])
    if "K" in rule:
        return simulate(M, z, start, end, costs=costs, **rule)
    name = "csi300" if track == "large" else "all"
    return simulate_optimized(M, z, name, start, end, Rule(**rule), costs)


def one(job) -> dict:
    label, groups, track, rule = job
    out = {"track": track, "candidate": label, "kind": "top K" if "K" in rule else "risk", **rule}
    r, _ = trade(groups, track, rule, *CHOOSE)
    B = bench(track, *CHOOSE)
    for tag, (a, b) in zip(("13_16", "17_20"), HALVES, strict=True):
        q = stats(r["ret"][a:b], B[a:b])
        out |= {f"{k}_{tag}": q[k] for k in ("ex_ann", "ir", "ex_dd")}
    q = stats(r["ret"], B)
    out |= {"sharpe": q["sharpe"], "max_dd": q["max_dd"], "turn": r["turnover"].mean() * 242}
    out["swing"] = float((r["ret"] - B).std() * 242**0.5)
    out["stocks"] = r["held"].mean()
    out["mark"] = min(out["ir_13_16"], out["ir_17_20"])
    return out


def run(todo: list, jobs: int, name: str) -> pd.DataFrame:
    risk_model()
    with ProcessPoolExecutor(jobs) as pool:
        table = pd.DataFrame(pool.map(one, todo, chunksize=3))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / name, index=False, float_format="%.4g", lineterminator="\n")
    return table


def designs(jobs: int, seeds: list[int]) -> None:
    todo = []
    for track, d in product(("all", "large"), DESIGNS):
        g = ("+".join(f"net:{d}-{track}@{s}" for s in seeds),)
        todo += [(d, g, track, rule) for rule in WEIGHTS[track]]
    table = run(todo, jobs, "round3-designs.csv")
    table = table[table["stocks"] <= MAX_STOCKS]
    see = table.groupby(["track", "candidate"])[["mark", "ir_13_16", "ir_17_20", "ex_ann_17_20"]]
    print(see.agg("mean").join(table.groupby(["track", "candidate"])["mark"].max(), rsuffix="_max"))


def choose(jobs: int) -> None:
    todo = [
        (label, g, track, rule)
        for track in ("all", "large")
        for label, g in blends(track).items()
        for rule in WEIGHTS[track] + TOP_K[track]
    ]
    table = run(todo, jobs, "round3-choose.csv")
    decision = {}
    for track in ("all", "large"):
        part = table[(table["track"] == track) & (table["stocks"] <= MAX_STOCKS)]
        marks = part.pivot_table(index="candidate", columns="kind", values="mark", aggfunc="mean")
        tops = part.pivot_table(index="candidate", columns="kind", values="mark", aggfunc="max")
        print(f"\n{track}: average mark, then best\n{marks.join(tops, rsuffix=' best').round(2)}")
        candidate, kind = marks.stack().idxmax()
        best = part[(part["candidate"] == candidate) & (part["kind"] == kind)]
        best = best.sort_values("mark").iloc[-1]
        keys = ("K", "keep", "every") if kind == "top K" else tuple(WEIGHTS[track][0])
        rule = {k: int(best[k]) if k in ("K", "every") else float(best[k]) for k in keys}
        groups = blends(track)[candidate]
        decision[track] = {"candidate": candidate, "groups": groups, "rule": rule}
        print(best.dropna().to_string())
    text = json.dumps(decision, indent=2) + "\n"
    (RESULTS / "decision-round3.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def look_run(job) -> tuple[dict, pd.Series]:
    label, groups, track, rule, setup = job
    M = Market(strict=True) if setup.get("strict") else market()
    costs = Costs(**{k: v for k, v in setup.items() if k not in ("strict", "late", "name")})
    r, w = trade(groups, track, rule, *LOCKBOX, M=M, costs=costs, late=setup.get("late", False))
    B = bench(track, *LOCKBOX)
    out = {"policy": label, "track": track, "setup": setup["name"], **stats(r["ret"], B)}
    out["swing"] = float((r["ret"] - B).std() * 242**0.5)
    out |= {"turn": r["turnover"].mean() * 242, "cost": r["cost"].mean() * 242}
    out |= {"stocks": float((w > 0).sum(1).mean()), "largest": float(w.max())}
    for tag, a, b in (("21_23", "2021", "2023-12-31"), ("24_26", "2024", "2026-12-31")):
        out[f"ir_{tag}"] = stats(r["ret"][a:b], B[a:b])["ir"]
    year = r.index.str[:4]
    gain = (1 + r["ret"]).groupby(year).prod() - (1 + B).groupby(year).prod()
    name = f"{label}|{setup['name']}"
    return out | {f"ex_{y}": v for y, v in gain.items()}, r["ret"].rename(name)


def look(jobs: int, seeds: list[int]) -> None:
    path = RESULTS / "look-round3.csv"
    if path.exists():
        raise SystemExit(f"{path.name} exists: round 3 already had its one look")
    decision = json.loads((RESULTS / "decision-round3.json").read_text(encoding="utf-8"))
    setups = [
        {"name": "base"},
        {"name": "double costs", "fee": 0.0006, "slip": 0.001, "impact": 1.0},
        {"name": "one day late", "late": True},
        {"name": "strict limits", "strict": True},
        {"name": "5 CNY minimum fee", "min_fee": 5.0},
        {"name": "1m account, 5 CNY minimum fee", "account": 1e6, "min_fee": 5.0},
        {"name": "100m account", "account": 1e8},
    ]
    todo = []
    for track, v in decision.items():
        g = tuple(v["groups"])
        todo += [(f"{track} round 3", g, track, v["rule"], s) for s in setups]
        for s in seeds:  # the same recipe with one random start of the new net
            alone = tuple(
                "+".join(f"{x}@{s}" if x.startswith("net:") else x for x in q.split("+")) for q in g
            )
            todo.append((f"{track} start {s}", alone, track, v["rule"], setups[0]))
    risk_model()
    with ProcessPoolExecutor(jobs) as pool:
        done = list(pool.map(look_run, todo))
    pd.DataFrame([d[0] for d in done]).to_csv(
        path, index=False, float_format="%.4g", lineterminator="\n"
    )
    daily = pd.concat([d[1] for d in done if d[1].name.endswith("|base")], axis=1)
    daily["csi300"] = bench("large", *LOCKBOX)
    daily["average stock"] = bench("all", *LOCKBOX)
    daily.to_csv(RESULTS / "look-round3-daily.csv", float_format="%.6f", lineterminator="\n")
    print(pd.DataFrame([d[0] for d in done]).round(3).T.to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["designs", "choose", "look"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    pd.set_option("display.width", 220)
    if a.what == "designs":
        designs(a.jobs, a.seeds)
    elif a.what == "choose":
        choose(a.jobs)
    else:
        look(a.jobs, a.seeds)


if __name__ == "__main__":
    main()
