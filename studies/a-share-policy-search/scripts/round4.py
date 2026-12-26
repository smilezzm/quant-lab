"""Round 4: choose recipes year by year, always with the five years before.

    python round4.py age      # how fast does a net age that stopped learning in 2020?
    python round4.py grid     # every score x every portfolio rule, 2016-2026 (daily results)
    python round4.py walk     # the joined result: each year traded with the winner of the 5 before
    python round4.py stress   # the joined result under harsher conditions, and single random starts
    python round4.py compare  # against the recipes of rounds 1 and 3 on the same days

The rules were written into README.md ("Round 4: rules") before any round 4 model was trained.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from backtest import Costs, Market, stats
from common import LOCKBOX, RESULTS, WORK, daily_rank_ic, days, load, universe
from evaluate import bench, market, rows
from finalists import GRU
from finalists import RULES as TOP_K
from portfolio import risk_model
from reliability import BLOCK, DRAWS, beats_luck, best_of_luck, ir, ranges
from round3 import MAX_STOCKS, OLD, WEIGHTS, blend, trade, trade_scores

SPAN = ("2016-01-01", LOCKBOX[1])
YEARS, LOOK_BACK = range(2021, 2027), 5
SWITCH = 0.004  # cost of exchanging the whole portfolio when the recipe changes
NEW = ("fresh4", "fresh2", "last5", "tune", "twice", "quick", "long", "state", "top")
SEEDS = (0, 1, 2)
BEST_SO_FAR = {"all": 1.80, "large": 1.11}
SETUPS = [
    {"name": "base"},
    {"name": "double costs", "fee": 0.0006, "slip": 0.001, "impact": 1.0},
    {"name": "one day late", "late": True},
    {"name": "strict limits", "strict": True},
    {"name": "1m account, 5 CNY minimum fee", "account": 1e6, "min_fee": 5.0},
    {"name": "100m account", "account": 1e8},
]


def nets(name: str, track: str, seeds=SEEDS) -> str:
    return "+".join(f"net:{name}-{track}@{s}" for s in seeds)


def candidates(track: str, seeds=SEEDS) -> dict[str, tuple[str, ...]]:
    """Name -> groups of scores; the groups count equally. The first ones existed before."""
    on = "800" if track == "large" else "all"
    out = {"round 1": (OLD[track],), "gru": (GRU,)}
    family = {d: (nets(d, track, seeds),) for d in ("cross", "recent", *NEW)}
    own = {
        "trees-own": ("+".join(f"trees-own-{on}-h{h}" for h in (5, 10, 20)),),
        "mlp-own": ("+".join(f"mlp-own-{on}-h{h}" for h in (5, 10, 20)),),
    }
    all_nets = tuple(g for v in family.values() for g in v)
    others = tuple(g for v in own.values() for g in v)
    out |= family | own
    out["blend: nets"] = all_nets
    # the nets agree with each other a lot, so together they count like four of the others
    out["blend: nets + own"] = (("+".join(all_nets),) * 4) + others
    out["blend: everything"] = (("+".join(all_nets),) * 4) + others + (OLD[track], GRU)
    return out


def kind(rule: dict) -> str:
    return "top K" if "K" in rule else "risk"


def table_file(track: str, name: str):
    return WORK / "round4" / f"{track}-{name.replace(':', '').replace(' ', '-')}.npy"


def make_table(job) -> None:
    track, name, groups = job
    np.save(table_file(track, name), blend(groups, track))


def grid_run(job) -> dict:
    track, name, rule = job
    r, _ = trade_scores(np.load(table_file(track, name)), track, rule, *SPAN)
    q = {"track": track, "candidate": name, "kind": kind(rule), "rule": json.dumps(rule)}
    return q | {
        "ret": r["ret"].to_numpy(np.float32),
        "held": r["held"].groupby(r.index.str[:4]).mean(),
    }


def grid(jobs: int, tracks: list[str]) -> None:
    risk_model()
    for track in tracks:
        table_file(track, "").parent.mkdir(exist_ok=True)
        rules = WEIGHTS[track] + TOP_K[track]
        todo = [(track, name, rule) for name in candidates(track) for rule in rules]
        with ProcessPoolExecutor(9) as pool:
            list(pool.map(make_table, [(track, n, g) for n, g in candidates(track).items()]))
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(grid_run, todo, chunksize=6))
        info = pd.DataFrame(
            [{k: d[k] for k in ("track", "candidate", "kind", "rule")} for d in done]
        )
        held = pd.DataFrame([d["held"] for d in done]).reset_index(drop=True)
        index = pd.Index(days()[slice(*np.searchsorted(days(), [SPAN[0], "2026-12-22"]))])
        x = pd.DataFrame(np.stack([d["ret"] for d in done], 1), index=index)
        x.to_pickle(WORK / f"round4-{track}.pkl")
        B, year = bench(track, *SPAN), index.str[:4]
        gap = x.sub(B, axis=0)
        ir = (gap.groupby(year).mean() / gap.groupby(year).std() * 242**0.5).T
        info = pd.concat([info, ir.add_prefix("ir_"), held.add_prefix("held_")], axis=1)
        info.to_csv(
            RESULTS / f"round4-grid-{track}.csv",
            index=False,
            float_format="%.3g",
            lineterminator="\n",
        )
        print(track, len(info), "combinations saved", flush=True)


def read(track: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    info = pd.read_csv(RESULTS / f"round4-grid-{track}.csv")
    x = pd.read_pickle(WORK / f"round4-{track}.pkl")
    return info, x, bench(track, *SPAN)


def winner(info, x, B, first: int, last: int, only=None) -> pd.Series:
    """Best recipe judged on the years first..last: best average score first, then best rule."""
    part = x[str(first) : f"{last}-12-31"]
    gap = part.sub(B[part.index], axis=0)
    t = info.assign(ir=(gap.mean() / gap.std() * 242**0.5).to_numpy())
    held = t[[f"held_{y}" for y in range(first, last + 1)]].mean(axis=1)
    t = t[held <= MAX_STOCKS]
    if only:
        t = t[t["candidate"].isin(only)]
    mean = t.groupby(["candidate", "kind"])["ir"].mean()
    c, k = mean.idxmax()
    best = t[(t["candidate"] == c) & (t["kind"] == k)]
    return best.loc[best["ir"].idxmax()].copy()


def join(info, x, B, back: int, only=None) -> tuple[pd.Series, dict]:
    parts, picks, before = [], {}, None
    for y in YEARS:
        w = winner(info, x, B, y - back, y - 1, only)
        r = x.loc[str(y) : f"{y}-12-31", w.name].astype(float).copy()
        if before is not None and before != w.name:
            r.iloc[0] -= SWITCH
        before = w.name
        parts.append(r)
        picks[y] = {
            "candidate": w["candidate"],
            "rule": json.loads(w["rule"]),
            "ir_before": w["ir"],
        }
    return pd.concat(parts), picks


def describe(r: pd.Series, B: pd.Series) -> dict:
    q = stats(r, B[r.index])
    year = r.index.str[:4]
    gain = (1 + r).groupby(year).prod() - (1 + B[r.index]).groupby(year).prod()
    out = {k: q[k] for k in ("ann", "ex_ann", "ir", "sharpe", "max_dd", "ex_dd")}
    return out | {f"ex_{y}": v for y, v in gain.items()}


def walk() -> None:
    lines, decision, daily = [], {}, {}
    for track in ("all", "large"):
        info, x, B = read(track)
        for back in (LOOK_BACK, 3, 4):
            r, picks = join(info, x, B, back)
            lines.append({"track": track, "what": f"chosen on {back} years", **describe(r, B)})
            if back == LOOK_BACK:
                daily[track] = r
                now = winner(info, x, B, 2022, 2026)
                decision[track] = {
                    "by_year": picks,
                    "2027": {"candidate": now["candidate"], "rule": json.loads(now["rule"])},
                    "tried": len(info),
                }
                span = r.index
        old = [c for c in candidates(track) if c in ("round 1", "gru", "cross", "recent")]
        r, _ = join(info, x, B, LOOK_BACK, old)
        lines.append({"track": track, "what": "same way, old scores only", **describe(r, B)})
        for name in candidates(track):  # what each score alone did, average over its risk rules
            pick = info[(info["candidate"] == name) & (info["kind"] == "risk")].index
            each = pd.DataFrame([describe(x.loc[span, i], B) for i in pick]).mean()
            lines.append({"track": track, "what": f"{name}, average rule", **each})
    table = pd.DataFrame(lines)
    table.to_csv(RESULTS / "round4-walk.csv", index=False, float_format="%.4g", lineterminator="\n")
    text = json.dumps(decision, indent=2) + "\n"
    (RESULTS / "decision-round4.json").write_text(text, encoding="utf-8", newline="\n")
    pd.DataFrame(daily).to_csv(
        RESULTS / "round4-daily.csv", float_format="%.6f", lineterminator="\n"
    )
    print(table.round(3).to_string())
    print(text)
    for track, r in daily.items():
        gap = r - bench(track, *SPAN)[r.index]
        bar = best_of_luck(decision[track]["tried"], (242 / len(r)) ** 0.5)
        q = ranges(gap)
        print(
            f"{track}: IR {q['ir']:.2f} (90% range {q['ir_low']:.2f} to {q['ir_high']:.2f}), best so "
            f"far {BEST_SO_FAR[track]}; above pure luck of {decision[track]['tried']} tries "
            f"({bar:.2f}) with {beats_luck(gap, bar):.0%}"
        )


def stress_run(job) -> dict:
    track, label, picks, setup, seeds = job
    M = Market(strict=True) if setup.get("strict") else market()
    costs = Costs(**{k: v for k, v in setup.items() if k not in ("strict", "late", "name")})
    parts, before = [], None
    for y, w in picks.items():
        groups = candidates(track, seeds)[w["candidate"]]
        # start in the autumn before, so that the year begins with a settled portfolio
        r, _ = trade(
            groups, track, w["rule"], f"{int(y) - 1}-10-01", f"{y}-12-31",
            M=M, costs=costs, late=setup.get("late", False),
        )  # fmt: skip
        r = r["ret"][str(y) :].copy()
        now = json.dumps(w)
        if before is not None and before != now:
            r.iloc[0] -= SWITCH * (2 if setup["name"] == "double costs" else 1)
        before = json.dumps(w)
        parts.append(r)
    r = pd.concat(parts)
    return {"track": track, "setup": label, **describe(r, bench(track, *SPAN))}


def stress(jobs: int) -> None:
    decision = json.loads((RESULTS / "decision-round4.json").read_text(encoding="utf-8"))
    todo = []
    for track, v in decision.items():
        picks = {y: {k: w[k] for k in ("candidate", "rule")} for y, w in v["by_year"].items()}
        todo += [(track, s["name"], picks, s, SEEDS) for s in SETUPS]
        todo += [(track, f"random start {s}", picks, SETUPS[0], (s,)) for s in SEEDS]
        if {w["candidate"] for w in picks.values()} == {"fresh2"}:  # trained after the choice
            todo += [(track, "three new random starts", picks, SETUPS[0], (3, 4, 5))]
            todo += [(track, f"six starts, {q['name']}", picks, q, range(6)) for q in SETUPS]
    risk_model()
    with ProcessPoolExecutor(jobs) as pool:
        table = pd.DataFrame(pool.map(stress_run, todo))
    table.to_csv(
        RESULTS / "round4-stress.csv", index=False, float_format="%.4g", lineterminator="\n"
    )
    print(table.round(3).to_string())


def compare() -> None:
    """The joined result next to the older recipes: how often is it better when days are redrawn?"""
    new = pd.read_csv(RESULTS / "round4-daily.csv", index_col=0)
    r3 = pd.read_csv(RESULTS / "look-round3-daily.csv", index_col=0).loc[new.index]
    r1 = pd.read_csv(RESULTS / "lockbox-tabular-daily.csv", index_col=0).loc[new.index]
    r2 = pd.read_csv(RESULTS / "lockbox-sequence-daily.csv", index_col=0).loc[new.index]
    old = {
        "all": {"round 3": r3["all round 3|base"], "round 1": r1["all finalist|base"]},
        "large": {"round 2": r2["large finalist|base"], "round 3": r3["large round 3|base"]},
    }
    index = {"all": r3["average stock"], "large": r3["csi300"]}
    n = len(new)
    start = np.random.default_rng(0).integers(0, n, (DRAWS, n // BLOCK + 1))
    pick = (start[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n] % n
    for track, others in old.items():
        x = (new[track] - index[track]).to_numpy()
        for name, r in others.items():
            y = (r - index[track]).to_numpy()
            d = ir(x[pick]) - ir(y[pick])
            low, high = np.quantile(d, (0.05, 0.95))
            print(
                f"{track}: IR round 4 {ir(x):.2f}, {name} {ir(y):.2f}; difference 90% range "
                f"{low:+.2f} to {high:+.2f}, round 4 better in {(d > 0).mean():.0%} of draws"
            )
    both = 0.5 * index["all"] + 0.5 * index["large"]
    q = stats(0.5 * new["all"] + 0.5 * old["large"]["round 2"], both)
    print(
        f"half round 4 all market + half round 2 large caps: {q['ann']:.1%} a year, Sharpe "
        f"{q['sharpe']:.2f}, worst fall {q['max_dd']:.1%}, IR {q['ir']:.2f}"
    )


def age_run(job) -> dict:
    track, name, label = job
    r, D = rows(), days()
    member = universe() & load("in_csi300") if track == "large" else universe()
    target = np.full(member.shape, np.nan, dtype=np.float32)
    target[r[:, 0], r[:, 1]] = np.load(WORK / "own-h10.npy")
    span = slice(*np.searchsorted(D, ["2021-01-01", "2026-12-22"]))
    g = (nets(name, track),)
    ic = pd.Series(daily_rank_ic(blend(g, track)[span], target[span], member[span]))
    ic = ic.groupby(pd.Index(D[span]).str[:4].to_numpy()).mean()
    rule = json.loads((RESULTS / "decision-round3.json").read_text(encoding="utf-8"))[track]["rule"]
    res, _ = trade(g, track, rule, *LOCKBOX)
    line = {"track": track, "net": label} | {f"ic_{y}": v for y, v in ic.items()}
    return line | describe(res["ret"], bench(track, *LOCKBOX))


def age() -> None:
    """Rank correlation with later own moves, and results after costs, for each year."""
    kinds = (("cross", "re-trained every year"), ("stop2020", "stopped in 2020"))
    risk_model()
    with ProcessPoolExecutor(4) as pool:
        out = pool.map(age_run, [(t, *k) for t in ("all", "large") for k in kinds])
        table = pd.DataFrame(out)
    table.to_csv(RESULTS / "round4-age.csv", index=False, float_format="%.4g", lineterminator="\n")
    print(table.round(4).T.to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["age", "grid", "walk", "stress", "compare"])
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--tracks", nargs="+", default=["all", "large"])
    a = p.parse_args()
    pd.set_option("display.width", 250)
    if a.what == "grid":
        grid(a.jobs, a.tracks)
    elif a.what == "stress":
        stress(a.jobs)
    else:
        {"age": age, "walk": walk, "compare": compare}[a.what]()


if __name__ == "__main__":
    main()
