"""Tune LightGBM on years before the test period. Test data is never loaded here.

    uv run python studies/lightgbm-tuning/scripts/tune.py search --trials 40
    uv run python studies/lightgbm-tuning/scripts/tune.py confirm --top 5 --seeds 1 2 3 4 5

search   random settings, one seed each, plus the baseline's settings for comparison
confirm  re-scores the best trials and the baseline with fresh seeds, to remove lucky draws

Every setting is judged on two folds, so it has to work in two different market periods:
    fold 2013: train 2008-2012, score 2013-2014
    fold 2015: train 2008-2014, score 2015-2016 (the baseline's own train / valid split)
Selection metric: Rank IC averaged over the two folds (the strategy only uses the ranking).
Early stopping uses the same years that are scored, so all scores are somewhat optimistic.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import lightgbm as lgb
import numpy as np
import pandas as pd

import qlab

STUDY = "lightgbm-tuning"
STUDY_DIR = qlab.STUDIES_DIR / STUDY
BASE_CONFIG = qlab.STUDIES_DIR / "baseline-lgbm-alpha158" / "configs" / "csi300.yaml"
CACHE = qlab.ROOT / "scratch" / STUDY  # features as plain arrays; rebuilt when missing
RESULTS = STUDY_DIR / "results"

FOLDS = {
    "2013": (("2008-01-01", "2012-12-31"), ("2013-01-01", "2014-12-31")),
    "2015": (("2008-01-01", "2014-12-31"), ("2015-01-01", "2016-12-31")),
}
# The baseline's settings. Its subsample 0.8789 is left out: LightGBM ignores it unless
# subsample_freq is set, so the baseline really trains on all rows.
BASELINE = {
    "learning_rate": 0.2,
    "num_leaves": 210,
    "max_depth": 8,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "colsample_bytree": 0.8879,
    "subsample": 1.0,
    "min_child_samples": 20,
}
PARAMS = list(BASELINE)
FIXED = {"objective": "mse", "verbosity": -1, "deterministic": True, "force_col_wise": True}
PATIENCE, MAX_TREES = 50, 1000


def draw(rng: np.random.Generator) -> dict:
    """One random setting. Log scale where the useful range spans orders of magnitude."""

    def log_uniform(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    return {
        "learning_rate": round(log_uniform(0.03, 0.2), 4),
        "num_leaves": round(log_uniform(12, 256)),
        "max_depth": int(rng.choice([4, 5, 6, 8, 10])),
        "lambda_l1": round(log_uniform(1, 800), 2),
        "lambda_l2": round(log_uniform(1, 3000), 2),
        "colsample_bytree": round(float(rng.uniform(0.2, 1.0)), 3),
        "subsample": round(float(rng.uniform(0.5, 1.0)), 3),
        "min_child_samples": round(log_uniform(20, 3000)),
    }


def build_cache() -> None:
    """Compute the Alpha158 features for 2008-2016 once and store them as arrays."""
    import yaml
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.utils import init_instance_by_config

    if (CACHE / "index.pkl").exists():
        return
    print("computing features (first time only)", flush=True)
    qlab.init(study=STUDY)
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))["task"]["dataset"]
    cfg["kwargs"]["handler"]["kwargs"]["end_time"] = "2016-12-31"  # keep test data out
    cfg["kwargs"]["segments"] = {"all": ["2008-01-01", "2016-12-31"]}
    df = init_instance_by_config(cfg).prepare(
        "all", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "X.npy", df["feature"].to_numpy(dtype=np.float32))
    np.save(CACHE / "y.npy", df["label"].to_numpy(dtype=np.float32).ravel())
    df.index.to_frame(index=False).to_pickle(CACHE / "index.pkl")  # last: marks it complete


# ---- runs in the worker processes

_folds: dict = {}


def load_folds() -> None:
    """Once per worker: bucket each fold's training data, reused by every trial."""
    X, y = np.load(CACHE / "X.npy", mmap_mode="r"), np.load(CACHE / "y.npy")
    days = pd.read_pickle(CACHE / "index.pkl")["datetime"]
    for name, (train, valid) in FOLDS.items():
        tr, va = (days.between(*period).to_numpy() for period in (train, valid))
        options = {"feature_pre_filter": False, "verbosity": -1}  # min_child_samples varies
        dtrain = lgb.Dataset(X[tr], y[tr], params=options).construct()
        dvalid = lgb.Dataset(X[va], y[va], reference=dtrain, params=options).construct()
        _folds[name] = (dtrain, dvalid, X[va], y[va], days[va].to_numpy())


def daily_ic(pred: np.ndarray, label: np.ndarray, day: np.ndarray) -> tuple[float, float]:
    """IC and Rank IC: correlation within each day, averaged over days."""
    df = pd.DataFrame({"pred": pred, "label": label})
    out = []
    for d in (df, df.groupby(day).rank()):
        z = d - d.groupby(day).transform("mean")
        cov = (z["pred"] * z["label"]).groupby(day).sum()
        norm = np.sqrt((z["pred"] ** 2).groupby(day).sum() * (z["label"] ** 2).groupby(day).sum())
        out.append(float((cov / norm).mean()))
    return out[0], out[1]


def train_one(trial: str, params: dict, fold: str, seed: int, threads: int):
    dtrain, dvalid, X_valid, y_valid, day = _folds[fold]
    settings = {**FIXED, **params, "subsample_freq": 1, "seed": seed, "num_threads": threads}
    model = lgb.train(
        {**settings, "feature_pre_filter": False},
        dtrain,
        num_boost_round=MAX_TREES,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    pred = model.predict(X_valid, num_threads=threads)
    ic, rank_ic = daily_ic(pred, y_valid, day)
    row = {"trial": trial, "fold": fold, "seed": seed, "trees": model.best_iteration}
    return {**row, "ic": ic, "rank_ic": rank_ic}, pred, y_valid, day


# ---- commands


def run_all(trials: dict[str, dict], seeds: list[int], jobs: int, threads: int):
    """Train every trial x fold x seed. Returns one row per model, and IC of averaged seeds."""
    todo = [(t, p, f, s) for t, p in trials.items() for f in FOLDS for s in seeds]
    rows, sums = [], {}
    start = time.time()
    with ProcessPoolExecutor(jobs, initializer=load_folds) as pool:
        futures = [pool.submit(train_one, *job, threads) for job in todo]
        for n, future in enumerate(as_completed(futures), 1):
            row, pred, label, day = future.result()
            rows.append(row)
            key = (row["trial"], row["fold"])
            total = sums[key][0] + pred if key in sums else pred
            sums[key] = (total, label, day)
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} models, {time.time() - start:.0f} s", flush=True)
    team = [{"trial": t, "fold": f, "team_rank_ic": daily_ic(*v)[1]} for (t, f), v in sums.items()]
    return pd.DataFrame(rows), pd.DataFrame(team)


def summarize(rows: pd.DataFrame, team: pd.DataFrame, trials: dict[str, dict]) -> pd.DataFrame:
    """One line per trial, best first. `sd` = spread between seeds of the two-fold average."""
    per_seed = rows.groupby(["trial", "seed"])["rank_ic"].mean().groupby("trial")
    by_fold = rows.pivot_table(index="trial", columns="fold", values="rank_ic")
    out = pd.DataFrame(
        {
            "rank_ic": per_seed.mean(),
            "sd": per_seed.std(),
            "ic": rows.groupby("trial")["ic"].mean(),
            "rank_ic_2013": by_fold["2013"],
            "rank_ic_2015": by_fold["2015"],
            "team_rank_ic": team.groupby("trial")["team_rank_ic"].mean(),
            "trees": rows.groupby("trial")["trees"].mean(),
        }
    ).join(pd.DataFrame(trials).T[PARAMS])
    return out.sort_values("rank_ic", ascending=False)


def log_attempt(variant: str, params: dict, rows: pd.DataFrame, note: str) -> None:
    """Record one attempt in MLflow. valid.* = 2015-2016, the baseline's valid segment."""
    from qlib.workflow import R

    metrics = {}
    for prefix, part in (("valid", rows[rows["fold"] == "2015"]), ("folds", rows)):
        by_seed = part.groupby("seed")[["ic", "rank_ic"]].mean()
        for name, col in (("IC", "ic"), ("Rank IC", "rank_ic")):
            metrics[f"{prefix}.{name}"] = float(by_seed[col].mean())
            if len(by_seed) > 1:
                metrics[f"{prefix}.{name}.std"] = float(by_seed[col].std())
    metrics["trees"] = float(rows["trees"].mean())
    seeds = " ".join(map(str, sorted(set(rows["seed"]))))
    with R.start(experiment_name=STUDY, recorder_name=variant):
        R.log_params(model="lightgbm", seeds=seeds, **params)
        R.log_metrics(**metrics)
    log = [sys.executable, str(qlab.ROOT / "tools" / "log_runs.py"), "--note", note]
    subprocess.run(log, cwd=qlab.ROOT, check=True)


def save(df: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / name, float_format="%.5g", lineterminator="\n")


def cmd_search(a) -> None:
    rng = np.random.default_rng(a.seed)
    trials = {"baseline": BASELINE} | {f"t{i:02d}": draw(rng) for i in range(1, a.trials + 1)}
    rows, team = run_all(trials, [0], a.jobs, a.threads)
    table = summarize(rows, team, trials).drop(columns=["sd", "team_rank_ic"])
    print(table.head(12).round(4).to_string())
    print("baseline is number", table.index.get_loc("baseline") + 1, "of", len(table))
    if not a.no_log:
        save(table, "search.csv")
        qlab.init(study=STUDY)
        best = table.drop(index="baseline").index[0]
        note = f"Random search, {a.trials} settings, 1 seed; best trial shown ({best}). Valid only."
        log_attempt("random-search", trials[best], rows[rows["trial"] == best], note)


def cmd_confirm(a) -> None:
    table = pd.read_csv(RESULTS / "search.csv", index_col=0)
    names = ["baseline", *table.drop(index="baseline").index[: a.top]]
    trials = {n: table.loc[n, PARAMS].to_dict() for n in names}
    for p in trials.values():
        for k in ("num_leaves", "max_depth", "min_child_samples"):
            p[k] = int(p[k])
    rows, team = run_all(trials, a.seeds, a.jobs, a.threads)
    result = summarize(rows, team, trials)
    # Same seeds for everyone, so compare seed by seed with the baseline.
    wide = rows.groupby(["seed", "trial"])["rank_ic"].mean().unstack()
    result.insert(2, "seeds_won", wide.gt(wide["baseline"], axis=0).sum())
    print(result.round(4).to_string())
    if a.no_log:
        return
    save(result, "confirm.csv")
    qlab.init(study=STUDY)
    for name in names:
        variant = "baseline-settings" if name == "baseline" else f"search-{name}"
        note = f"{variant} re-scored with {len(a.seeds)} fresh seeds. Valid only."
        log_attempt(variant, trials[name], rows[rows["trial"] == name], note)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--trials", type=int, default=40)
    s.add_argument("--seed", type=int, default=0, help="for drawing the settings")
    c = sub.add_parser("confirm")
    c.add_argument("--top", type=int, default=5)
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    for p in (s, c):
        p.add_argument("--jobs", type=int, default=3, help="models trained at the same time")
        p.add_argument("--threads", type=int, default=4, help="CPU threads per model")
        p.add_argument("--no-log", action="store_true", help="only for testing this script")
    a = ap.parse_args()
    build_cache()
    (cmd_search if a.cmd == "search" else cmd_confirm)(a)


if __name__ == "__main__":
    main()
