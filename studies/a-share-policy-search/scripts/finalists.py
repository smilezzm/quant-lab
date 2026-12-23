"""Pick one finalist per track on 2013-2020, then open the lockbox (2021-2026) once.

    python finalists.py choose  --tag tabular  <candidate scores for this round are in ROUNDS>
    python finalists.py lockbox --tag tabular

Selection rule, fixed before any clean result existed:
  1. A recipe's mark is its information ratio in its WORSE half (2013-2016 or 2017-2020), so one
     extraordinary year cannot decide.
  2. First pick the score with the best average mark over all trading rules, then the trading
     rule with the best mark for that score. Averages are harder to win by luck than maxima.
`lockbox` refuses to run twice for the same tag.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from backtest import Costs, Market, simulate, stats
from common import LOCKBOX, RESULTS, load
from evaluate import bench, cached_score, market

HALVES = (("2013-01-01", "2016-12-31"), ("2017-01-01", "2020-12-31"))
LGBM = "lgbm-all-h5+lgbm-all-h10+lgbm-all-h20"
MLP = "mlp-all-h5+mlp-all-h10+mlp-all-h20"
LGBM8 = "lgbm-800-h10+lgbm-800-h20"
MLP8 = "mlp-800-h10+mlp-800-h20"
TABULAR = {
    "all": {"trees": LGBM, "nets": MLP, "linear": "ridge-all-h20", "trees+nets": f"{LGBM}+{MLP}"},
    "large": {
        "trees-800": LGBM8,
        "nets-800": MLP8,
        "trees-800+nets-800": f"{LGBM8}+{MLP8}",
        "trees+nets": f"{LGBM}+{MLP}",
        "everything": f"{LGBM}+{MLP}+{LGBM8}+{MLP8}",
    },
}
GRU, TRF = "seq:gru", "seq:transformer"
SEQUENCE = {  # second round: do nets reading raw 60-day price paths add anything?
    "all": {
        "trees+nets": f"{LGBM}+{MLP}",
        "gru": GRU,
        "trees+nets+gru": f"{LGBM}+{MLP}+{GRU}+{GRU}+{GRU}",
        "trees+nets+gru+transformer": f"{LGBM}+{MLP}+{GRU}+{GRU}+{TRF}+{TRF}",
    },
    "large": {
        "everything": f"{LGBM}+{MLP}+{LGBM8}+{MLP8}",
        "gru": GRU,
        "everything+gru": f"{LGBM}+{MLP}+{LGBM8}+{MLP8}+{GRU}+{GRU}+{GRU}",
        "everything+gru+transformer": f"{LGBM}+{MLP}+{LGBM8}+{MLP8}+{GRU}+{GRU}+{TRF}+{TRF}",
    },
}
ROUNDS = {"tabular": TABULAR, "sequence": SEQUENCE}
RULES = {
    "all": [
        {"K": k, "keep": q, "every": e} for k, q, e in product((30, 50, 100), (3, 6, 10), (1, 5))
    ],
    "large": [
        {"K": k, "keep": q, "every": e} for k, q, e in product((20, 30, 50), (1.5, 3, 5), (1, 5))
    ],
}
# The baseline study's recipe: CSI300, top 50, swap at most 5 a day, next-day target.
# "50 smallest" needs no model at all: a learned score that cannot beat it is not worth having.
REFERENCES = {
    "baseline": ("lgbm-300-a158-h1", "large", {"K": 50, "keep": 1.0, "every": 1, "max_swap": 5}),
    "50 smallest": ("small", "all", {"K": 50, "keep": 3, "every": 5}),
}


def one(job) -> dict:
    label, score, track, rule = job
    out = {"track": track, "candidate": label, **rule}
    s = cached_score(score, track)
    for tag, (a, b) in zip(("13_16", "17_20"), HALVES, strict=True):
        r, _ = simulate(market(), s, a, b, **rule)
        q = stats(r["ret"], bench(track, a, b))
        out |= {f"{k}_{tag}": q[k] for k in ("ex_ann", "ir", "sharpe", "ex_dd")}
        out[f"turn_{tag}"] = r["turnover"].mean() * 242
    return out


def choose(tag: str, jobs: int) -> None:
    todo = [
        (label, score, track, rule)
        for track, options in ROUNDS[tag].items()
        for label, score in options.items()
        for rule in RULES[track]
    ]
    todo += [(label, *recipe) for label, recipe in REFERENCES.items()]
    with ProcessPoolExecutor(jobs) as pool:
        table = pd.DataFrame(pool.map(one, todo, chunksize=6))
    table["mark"] = table[["ir_13_16", "ir_17_20"]].min(axis=1)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(
        RESULTS / f"choose-{tag}.csv", index=False, float_format="%.4g", lineterminator="\n"
    )
    decision = {}
    for track, options in ROUNDS[tag].items():
        part = table[(table["track"] == track) & table["candidate"].isin(options)]
        by_score = part.groupby("candidate")["mark"].agg(["mean", "max"]).sort_values("mean")
        print(f"\n{track}: average and best mark per score\n{by_score.round(2)}")
        winner = by_score.index[-1]
        best = part[part["candidate"] == winner].sort_values("mark").iloc[-1]
        rule = {"K": int(best["K"]), "keep": float(best["keep"]), "every": int(best["every"])}
        decision[track] = {"candidate": winner, "score": options[winner], "rule": rule}
        print(best.to_string())
    print("\nreferences\n", table[table["candidate"].isin(REFERENCES)].round(3).T.to_string())
    text = json.dumps(decision, indent=2) + "\n"
    (RESULTS / f"decision-{tag}.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def lockbox_run(job) -> tuple[dict, pd.Series]:
    label, score, track, rule, setup = job
    a, b = LOCKBOX
    M = market() if not setup.get("strict") else Market(strict=True)
    s = cached_score(score, track)
    if setup.get("late"):
        s = np.vstack([np.full_like(s[:1], np.nan), s[:-1]])
    costs = Costs(**{k: v for k, v in setup.items() if k not in ("strict", "late", "name")})
    r, w = simulate(M, s, a, b, costs=costs, **rule)
    B = bench(track, a, b)
    out = {"policy": label, "track": track, "setup": setup["name"], **stats(r["ret"], B)}
    out |= {"turn": r["turnover"].mean() * 242, "cost": r["cost"].mean() * 242}
    out["in_csi300"] = float((w * load("in_csi300")[M.row(a) : M.row(a) + len(w)]).sum(1).mean())
    year = r.index.str[:4]
    gain = (1 + r["ret"]).groupby(year).prod() - (1 + B).groupby(year).prod()
    return out | {f"ex_{y}": v for y, v in gain.items()}, r["ret"].rename(
        f"{label}|{setup['name']}"
    )


def lockbox(tag: str, jobs: int) -> None:
    path = RESULTS / f"lockbox-{tag}.csv"
    if path.exists():
        raise SystemExit(f"{path.name} exists: the lockbox was already opened for this round")
    decision = json.loads((RESULTS / f"decision-{tag}.json").read_text(encoding="utf-8"))
    setups = [
        {"name": "base"},
        {"name": "double costs", "fee": 0.0006, "slip": 0.001, "impact": 1.0},
        {"name": "one day late", "late": True},
        {"name": "strict limits", "strict": True},
        {"name": "1m account", "account": 1e6},
        {"name": "100m account", "account": 1e8},
    ]
    todo = [
        (f"{track} finalist", v["score"], track, v["rule"], s)
        for track, v in decision.items()
        for s in setups
    ]
    todo += [(label, *recipe, s) for label, recipe in REFERENCES.items() for s in setups[:2]]
    with ProcessPoolExecutor(jobs) as pool:
        done = list(pool.map(lockbox_run, todo))
    table = pd.DataFrame([d[0] for d in done])
    daily = pd.concat([d[1] for d in done if d[1].name.endswith("|base")], axis=1)
    daily["csi300"] = bench("large", *LOCKBOX)
    daily["average stock"] = bench("all", *LOCKBOX)
    marks = [
        {"policy": n, "track": "-", "setup": "base", **stats(daily[n])}
        for n in ("csi300", "average stock")
    ]
    table = pd.concat([table, pd.DataFrame(marks)])
    table.to_csv(path, index=False, float_format="%.4g", lineterminator="\n")
    daily.to_csv(RESULTS / f"lockbox-{tag}-daily.csv", float_format="%.6f", lineterminator="\n")
    print(table.round(3).T.to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["choose", "lockbox"])
    p.add_argument("--tag", choices=list(ROUNDS), default="tabular")
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    (choose if a.what == "choose" else lockbox)(a.tag, a.jobs)


if __name__ == "__main__":
    main()
