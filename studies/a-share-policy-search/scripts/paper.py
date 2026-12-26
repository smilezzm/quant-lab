"""Paper trading: frozen models, new days only, no real money. Run on the GPU server.

    python paper.py            # newest data -> scores -> pretend accounts -> tomorrow's weights
    python paper.py --offline  # same, without looking for newer data

paper_auto.py runs this by itself after every new price release and sends the emails.

The models in scratch/a-share-policy-search/frozen/ were trained on data up to 2026-12-21 and stay
fixed for all of 2027 (the study re-trains once a year). The pretend accounts start with orders
filled on common.PAPER_START, an account added later on its day in common.STARTS. Every run recomputes
them from that day, with the study's simulator.

Writes to results/paper/ (small, meant to be committed):
  weights-<date>.csv  what each policy wants to own after that day's close; never overwritten
  scores-<date>.csv   score, rank and price move that day of the stocks on those lists; never overwritten
  trades-<date>.csv   what was bought and sold on that day, at which price; never overwritten
  lists.csv           when each of those lists was made: before the next market opening?
  ledger.csv          each day's result as first recorded; never changed
  history.csv         the same recomputed from the newest data, to notice corrected prices
  backup.csv          how well backup prices agreed with the main source once it had caught up
"""

from __future__ import annotations

import os

os.environ["POLICY_LIVE"] = "1"  # before importing common: live folders, not the study's

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from backup_days import compare
from common import PAPER_START as START
from common import RAW, RESULTS, STARTS, STUDY_WORK, WORK, days, load, meta
from live_data import get_release, latest_tag
from train import day_edges

FROZEN = STUDY_WORK / "frozen"
BRAKE_FROM = "2026-01-01"  # the brake needs some market history before the start
OUT = RESULTS / "paper"
HERE = Path(__file__).parent


def policies() -> dict[str, dict]:
    """The round 3 finalists next to the old ones, so the change itself is tested too.

    Then the recipe that round 4's rule chose for 2027 (all market only: large caps did not pass),
    and round 5's for an account of 100,000 CNY.
    """
    out = {}
    text = (RESULTS / "decision-round3.json").read_text(encoding="utf-8")
    for track, v in json.loads(text).items():
        out[f"{track} round 3"] = {"track": track, "groups": tuple(v["groups"]), "rule": v["rule"]}
    out["large round 3"]["brake"] = True  # adopted on 2013-2020 for large caps only
    for track, tag in (("all", "tabular"), ("large", "sequence")):
        text = (RESULTS / f"decision-{tag}.json").read_text(encoding="utf-8")
        v = json.loads(text)[track]
        out[f"{track} old"] = {"track": track, "groups": (v["score"],), "rule": v["rule"]}
    v = json.loads((RESULTS / "decision-round4.json").read_text(encoding="utf-8"))["all"]["2027"]
    net = f"net:{v['candidate']}-all"
    out["all round 4"] = {"track": "all", "groups": (net,), "rule": v["rule"]}
    v = json.loads((RESULTS / "decision-round5.json").read_text(encoding="utf-8"))["all"]["2027"]
    old = out["all old"]["groups"][0]  # round 1's score
    parts = [old if x == "round 1" else f"net:{x}-all" for x in v["candidate"].split(" + ")]
    out["small"] = {"track": "all", "groups": tuple(parts), "rule": v["rule"], "small": True}
    return out


def check_frozen() -> None:
    """The models must be byte for byte the ones frozen on 2026-12-21."""
    lines = (OUT / "frozen.sha256").read_text(encoding="utf-8").split("\n")
    want = {name: sha for sha, name in (x.split() for x in lines if x)}
    for name, sha in want.items():
        if hashlib.sha256((FROZEN / name).read_bytes()).hexdigest() != sha:
            raise SystemExit(f"frozen model {name} was changed")
    if {p.name for p in FROZEN.iterdir()} != set(want):
        raise SystemExit("the frozen folder does not hold exactly the listed models")


def check_day() -> None:
    """Stop if the newest day looks half-empty, so a bad data release cannot trigger trades."""
    count = load("traded")[-21:].sum(1)
    if count[-1] < 0.9 * np.median(count[:-1]):
        raise SystemExit(f"only {count[-1]} stocks have prices on {days()[-1]}: data incomplete")


def add_lines(path: Path, table: pd.DataFrame, keys: list[str]) -> None:
    """Add only rows that are not recorded yet. What was once written stays as it was."""
    if path.exists():
        old = pd.read_csv(path, dtype={k: str for k in keys})
        known = set(old[keys].itertuples(index=False, name=None))
        fresh = [r not in known for r in table[keys].itertuples(index=False, name=None)]
        table = table[fresh]
    table.to_csv(
        path, mode="a", header=not path.exists(), index=False, float_format="%.6f",
        lineterminator="\n",
    )  # fmt: skip


def fills(r: pd.DataFrame, w: np.ndarray, M, share: pd.Series | None = None) -> pd.DataFrame:
    """Every pretend order that was carried out, worked out from the daily holdings.

    value = share of the account bought (+) or sold (-), at the day's average price.
    share = the brake: part of the account that may be invested, decided at each close.
    """
    a, b = M.row(r.index[0]), M.row(r.index[-1]) + 1
    nav = r["nav"].to_numpy()
    after = np.nan_to_num(w.astype(np.float64) * nav[:, None] / M.close[a:b])
    before = np.vstack([np.zeros_like(after[:1]), after[:-1]])
    if share is not None:
        p = share.index.get_loc(r.index[0])
        after = after * share.to_numpy()[p - 1 : p - 1 + len(r), None]
        before = before * share.to_numpy()[p - 2 : p - 2 + len(r), None]
    value = (after - before) * M.fill[a:b] / np.r_[1.0, nav[:-1]][:, None]
    i, j = np.nonzero(np.abs(np.nan_to_num(value)) > 1e-6)
    out = pd.DataFrame({"date": r.index[i], "stock": np.array(meta()["stocks"])[j]})
    out["value"], out["close"] = value[i, j], M.raw[a + i, j]
    out["price"] = M.fill[a + i, j] / M.close[a + i, j] * M.raw[a + i, j]
    return out


def small_account(v: dict, begin: str):
    """Round 5's account of 100,000 CNY: main board only, whole lots, few stocks.

    Returns scores, benchmark, daily results, holdings, and what it wants to own tomorrow.
    """
    from backtest import average_return
    from common import main_board, universe
    from round3 import member
    from small import SmallMarket, SmallRule, centered_risk, live, prepare, ranking, with_tomorrow

    ok = universe() & main_board()
    z = np.where(ok, ranking(v["groups"], member("all")), np.nan)
    today = SmallMarket()
    M, ready = with_tomorrow(today), prepare(z, ok)
    ready["n"] = np.append(ready["n"], ready["n"][-1])
    risk = centered_risk((ok / np.maximum(ok.sum(1, keepdims=True), 1)).astype(np.float32), M)
    r, ids, part = live(M, ready, risk, SmallRule(**v["rule"]), begin, M.days[-1])
    w = np.zeros((len(r), len(M.gone)), dtype=np.float32)
    i, q = np.nonzero(ids >= 0)
    w[i, ids[i, q]] = part[i, q]
    nav = np.r_[1.0, r["nav"]]
    goal = w[-1].astype(np.float64) * nav[-1] / nav[-2]  # in shares of today's account
    B = average_return(today, ok, begin, today.days[-1]) if len(r) > 1 else None
    return z, B, r[:-1].copy(), w[:-1], goal


def frozen_scores(part: str, X: np.ndarray, t: np.ndarray, j: np.ndarray, C) -> np.ndarray:
    """Average of a model's random starts, each on the same scale every day (as in training)."""
    from train import mlp
    from train_net import CrossNet
    from train_seq import LENGTH, Net

    kind, _, name = part.rpartition(":")
    files = sorted(FROZEN.glob(f"{name}-s*.*"))
    if not files:
        raise SystemExit(f"no frozen model for {part}")
    total = np.zeros(len(t))
    edges = list(zip(*day_edges(t, len(days())), strict=True))
    x = torch.nan_to_num(torch.tensor(X, device="cuda")).float() * 3
    J = torch.tensor(j.astype(np.int64), device="cuda")
    for path in files:
        if path.suffix == ".txt":
            import lightgbm as lgb

            s = lgb.Booster(model_str=path.read_text(encoding="utf-8")).predict(
                X.astype(np.float32), num_threads=4
            )
            for a, b in edges:
                total[a:b] += (s[a:b] - s[a:b].mean()) / (s[a:b].std() + 1e-12)
            continue
        state = torch.load(path, map_location="cuda", weights_only=True)
        if not kind:
            net = mlp(X.shape[1])
        elif "slots" in state:
            net = CrossNet(C.shape[2], X.shape[1]).cuda()
        else:
            net = Net("gru", C.shape[2], X.shape[1]).cuda()
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            for a, b in edges:
                if not kind:
                    o = net(x[a:b])
                else:
                    seq = C[t[a] - LENGTH + 1 : t[a] + 1][:, J[a:b]].transpose(0, 1).float()
                    o = net(seq, x[a:b])
                total[a:b] += ((o - o.mean(0)) / o.std(0)).mean(1).cpu().numpy()
    return (total / len(files)).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    note = OUT / "status.json"
    status = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    tag = status.get("release") if a.offline else latest_tag()
    added = [x for x in os.environ.get("POLICY_DAYS", "").split(",") if x]  # backup prices
    if not a.offline and not added and tag == status.get("release"):
        print("nothing new since", tag)
        return
    check_frozen()
    if not a.offline:
        if added:  # paper_auto.py has checked what there is
            tag = (RAW / "release.txt").read_text(encoding="utf-8").strip()
        get_release(tag)
        print("data release:", tag, "+ backup for" if added else "", *added, flush=True)
        for name in ("universe.npy", "risk.npz"):  # made from the older data
            (WORK / name).unlink(missing_ok=True)
        for step in ("panel.py", "features.py"):
            subprocess.run([sys.executable, str(HERE / step)], check=True)
    check_day()
    add_lines(OUT / "backup.csv", compare(load, days(), np.array(meta()["stocks"])), ["date"])

    from evaluate import bench, market
    from portfolio import benchmark_weights, decide, risk_model, size_z
    from reliability import brake, brake_share
    from round3 import blend, trade
    from train_seq import channels

    rows, X = np.load(WORK / "rows.npy"), np.load(WORK / "X.npy")
    t, j = rows[:, 0], rows[:, 1]
    d, stocks = days(), np.array(meta()["stocks"])
    new = t >= np.searchsorted(d, START) - 1
    C, want = channels(), policies()
    (WORK / "pred").mkdir(exist_ok=True)
    for part in {q for v in want.values() for g in v["groups"] for q in g.split("+")}:
        s = np.full(len(t), np.nan, dtype=np.float32)
        s[new] = frozen_scores(part, X[new], t[new], j[new], C)
        np.save(WORK / "pred" / f"{part.replace(':', '-')}.npy", s)

    M, today, history, picks, done, marks = market(), len(d) - 1, [], [], [], []
    calm = bench("large", BRAKE_FROM, d[-1])
    for name, v in want.items():
        begin = STARTS.get(name, START)
        if np.busday_offset(d[-1], 1) < np.datetime64(begin):
            print(f"{name}: no list yet, its first orders are for {begin}")
            continue
        track, rule = v["track"], v["rule"]
        if v.get("small"):
            z, average, r, w, goal = small_account(v, begin)
        else:
            z = blend(v["groups"], track)
        now = np.zeros(len(stocks))
        if d[-1] >= begin:
            if v.get("small"):
                r["bench"] = average
            else:
                r, w = trade(v["groups"], track, rule, begin, d[-1])
                r["bench"] = bench(track, begin, d[-1])
            if v.get("brake"):
                whole = pd.Series(0.0, index=calm.index)
                whole.update(r["ret"])
                r["ret"] = brake(whole, calm)[r.index]
            history.append(r[["ret", "bench", "turnover", "cost", "held"]].assign(policy=name))
            limit = brake_share(calm) if v.get("brake") else None
            done.append(fills(r, w, M, limit).assign(policy=name))
            now = w[-1].astype(np.float64)
        if v.get("small"):
            pass  # the simulator has already said what it wants
        elif "K" in rule:  # old rule: keep what is still ranked well, refill from the top
            order = np.argsort(-np.where(np.isfinite(z[today]), z[today], -np.inf))
            rank = np.empty(len(order))
            rank[order] = np.arange(len(order))
            stay = (now > 0) & ((rank < rule["keep"] * rule["K"]) | ~M.traded[today])
            goal = np.where(stay, now, 0.0)
            goal[[i for i in order if not stay[i]][: rule["K"] - int(stay.sum())]] = 1 / rule["K"]
        else:
            start, loads, own = risk_model()
            m = min(np.searchsorted(start, today + 1, side="right"), len(start)) - 1
            goal = decide(
                z[today], now, M.traded[today],
                benchmark_weights("csi300" if track == "large" else "all")[today], size_z()[today],
                loads[m], own[m], M.vol[today], M.adv[today], 0.0005, 1e7, rule["risk"],
                rule["horizon"], rule["max_active"], rule.get("size_pen", 0.0), 500, False, 0.0003,
                0.0005, 0.5,
            )  # fmt: skip
        if v.get("brake"):  # the rest stays in cash
            share = brake_share(calm)
            now = now * (share.iloc[-2] if len(share) > 1 else 1.0)
            goal = goal * share.iloc[-1]
        i = np.flatnonzero((goal > 1e-5) | (now > 0))
        table = {"policy": name, "stock": stocks[i], "now": now[i], "target": goal[i]}
        table["close"] = load("raw_close")[today, i]
        picks.append(pd.DataFrame(table).sort_values("target", ascending=False))
        s = z[today]
        mark = {"policy": name, "stock": stocks[i], "score": s[i]}
        mark["rank"] = [int((s > x).sum()) + 1 if np.isfinite(x) else "" for x in s[i]]
        mark["of"] = int(np.isfinite(s).sum())
        mark["move"] = M.close[today, i] / M.close[today - 1, i] - 1
        marks.append(pd.DataFrame(mark))
        print(f"{name}: wants {(goal > 1e-5).sum()} stocks, invested {goal.sum():.1%}", flush=True)
    path = OUT / f"weights-{d[-1]}.csv"
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if np.busday_offset(d[-1], 1) < np.datetime64(START):
        print("no list written: the next trading day lies before the start", START)
    elif not path.exists():
        pd.concat(picks).to_csv(path, index=False, float_format="%.5g", lineterminator="\n")
        add_lines(OUT / "lists.csv", pd.DataFrame({"date": [d[-1]], "made_at": [now]}), ["date"])
    extra = OUT / f"scores-{d[-1]}.csv"
    if path.exists() and not extra.exists():
        pd.concat(marks).to_csv(extra, index=False, float_format="%.5g", lineterminator="\n")
    if history:
        table = pd.concat(history)
        table.to_csv(OUT / "history.csv", float_format="%.6f", lineterminator="\n")
        first = table.reset_index()[["date", "policy", "ret", "bench"]].assign(recorded_at=now)
        add_lines(OUT / "ledger.csv", first, ["date", "policy"])
        trades = pd.concat(done)[["policy", "date", "stock", "value", "price", "close"]]
        for day in table.index.unique():
            if not (file := OUT / f"trades-{day}.csv").exists():
                x = trades[trades["date"] == day]
                x.to_csv(file, index=False, float_format="%.6g", lineterminator="\n")
        for name, h in table.groupby("policy"):
            both = (1 + h[["ret", "bench"]]).prod() - 1
            print(f"{name}: {len(h)} days, {both['ret']:+.2%}, benchmark {both['bench']:+.2%}")
    status = {"release": tag, "prices_to": d[-1], "finished_at": now, "backup_days": added}
    status["before_start"] = d[min(np.searchsorted(d, START), len(d)) - 1]
    note.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("saved", path.name)


if __name__ == "__main__":
    main()
