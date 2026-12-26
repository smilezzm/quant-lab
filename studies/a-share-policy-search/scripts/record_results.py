"""Put the lockbox results into the project's run log (MLflow), one run per policy.

    uv run python studies/a-share-policy-search/scripts/record_results.py --tag tabular
    uv run python studies/a-share-policy-search/scripts/record_results.py --tag round3 \
        --policies "all round 3" "large round 3"
    uv run python studies/a-share-policy-search/scripts/record_results.py --tag round4
    uv run python studies/a-share-policy-search/scripts/record_results.py --tag round5
    uv run python tools/log_runs.py --note "..."

The models are trained on the course-server, so this PC only sees the small files in results/.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from common import RESULTS
from qlib.workflow import R

import qlab

BENCH = {"large": "csi300", "all": "average stock"}


def round4() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The joined results of round 4 (every year its own recipe) in the shape of the older files."""
    table = pd.read_csv(RESULTS / "round4-walk.csv")
    table = table[table["what"] == "chosen on 5 years"].assign(setup="base")
    table["policy"] = table["track"] + " round 4"
    daily = pd.read_csv(RESULTS / "round4-daily.csv", index_col=0, parse_dates=True)
    daily.columns = [f"{c} round 4|base" for c in daily.columns]
    old = pd.read_csv(RESULTS / "look-round3-daily.csv", index_col=0, parse_dates=True)
    how = {"rule": {"chosen": "every year with the five years before"}}
    return table, daily.join(old[list(BENCH.values())]), {t: how for t in BENCH}


def round5() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The small account: the middle one of its 30 lives. Its benchmark: main board stocks only."""
    daily = pd.read_csv(RESULTS / "round5-daily.csv", index_col=0, parse_dates=True)
    lines, out = [], {}
    for track, bench in BENCH.items():
        r = daily[f"{track} middle"]
        nav = (1 + r).cumprod()
        lines.append(
            {
                "track": track,
                "setup": "base",
                "policy": f"{track} round 5",
                "ann": nav.iloc[-1] ** (242 / len(r)) - 1,
                "sharpe": r.mean() / r.std() * 242**0.5,
                "max_dd": (nav / nav.cummax().clip(lower=1) - 1).min(),
            }
        )
        out |= {f"{track} round 5|base": r, bench: daily[f"{track} benchmark"]}
    how = {"rule": {"account": 100000, "chosen": "every year with the five years before"}}
    return pd.DataFrame(lines), pd.DataFrame(out), {t: how for t in BENCH}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--policies", nargs="+", help="only these (default: all), e.g. 'large finalist'")
    a = p.parse_args()
    tag = a.tag
    if tag in ("round4", "round5"):
        table, daily, decision = round4() if tag == "round4" else round5()
    else:
        kind = "look" if tag == "round3" else "lockbox"  # no longer unseen in round 3
        table = pd.read_csv(RESULTS / f"{kind}-{tag}.csv")
        daily = pd.read_csv(RESULTS / f"{kind}-{tag}-daily.csv", index_col=0, parse_dates=True)
        text = (RESULTS / f"decision-{tag}.json").read_text(encoding="utf-8")
        decision = json.loads(text)
    qlab.init()
    for _, row in table[(table["setup"] == "base") & (table["track"] != "-")].iterrows():
        if a.policies and row["policy"] not in a.policies:
            continue
        ret, bench = daily[f"{row['policy']}|base"], daily[BENCH[row["track"]]]
        # Same definitions as the other studies: excess returns are added up, not compounded.
        x = ret - bench
        path = x.cumsum()
        key = "1day.excess_return_with_cost."
        # "return" is already net of costs, so the cost column is zero.
        report = pd.DataFrame({"return": ret, "bench": bench, "cost": 0.0, "turnover": 0.0})
        words = row["policy"].partition(" round ")[0]
        name = f"{tag}-{words}".replace(" ", "-")
        with R.start(experiment_name="a-share-policy-search", recorder_name=name):
            final = row["policy"].endswith(("finalist", "round 3", "round 4", "round 5"))
            rule = decision[row["track"]]["rule"] if final else {}
            R.log_params(track=row["track"], **rule)
            R.log_metrics(
                **{
                    key + "annualized_return": float(x.mean() * 238),
                    key + "information_ratio": float(x.mean() / x.std() * 238**0.5),
                    key + "max_drawdown": float((path - path.cummax()).min()),
                    "sharpe": float(row["sharpe"]),
                    "return_per_year": float(row["ann"]),
                    "worst_drawdown": float(row["max_dd"]),
                }
            )
            R.save_objects(artifact_path="portfolio_analysis", **{"report_normal_1day.pkl": report})
        print("recorded", name)


if __name__ == "__main__":
    main()
