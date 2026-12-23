"""Try one set of GBDT settings: train several seeds, score them on valid, log the attempt.

    uv run python studies/learn-gbdt-from-scratch/scripts/tune.py slow-learning \
        --learning-rate 0.05 --note "smaller steps, more trees"

Settings you don't pass keep the baseline's values (DEFAULTS). Only train and valid are loaded:
the test period stays untouched until we have finalists.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import gbdt
import numpy as np

import qlab

STUDY = "learn-gbdt-from-scratch"
CONFIG = qlab.STUDIES_DIR / STUDY / "configs" / "lightgbm-reference.yaml"  # for its dataset section

DEFAULTS = {
    "learning_rate": 0.2,
    "feature_share": 0.8879,
    "row_share": 1.0,
    "l1": 205.6999,
    "l2": 580.9768,
    "max_leaves": 210,
    "max_depth": 8,
    "min_rows": 20,
    "patience": 50,
    "max_trees": 1000,
}


def load_data():
    """Bucketed train and valid data, plus the valid labels indexed by day and stock."""
    import yaml
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.utils import init_instance_by_config

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    dataset = init_instance_by_config(cfg["task"]["dataset"])
    train, valid = dataset.prepare(
        ["train", "valid"], col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
    )
    bk = gbdt.Bucketizer().fit(train["feature"].to_numpy())  # buckets come from train only
    B, B_valid = (np.asfortranarray(bk.transform(d["feature"].to_numpy())) for d in (train, valid))
    labels = valid["label"].iloc[:, 0]
    return (B, train["label"].to_numpy().ravel(), B_valid, labels.to_numpy()), labels


# ---- runs in the worker processes, one seed each


def keep_data(data):
    """Runs once per worker, so the data is sent once and not again for every seed."""
    global _data
    _data = data


def train_one(settings: dict, seed: int):
    model = gbdt.GBDT(**settings, seed=seed).fit(*_data, log_every=0)
    return model.best_n, model.predict(_data[2])


# ---- scoring


def score(pred: np.ndarray, labels) -> dict[str, float]:
    """IC and Rank IC on valid, and % lower error than predicting 0 (the average label)."""
    import pandas as pd
    from qlib.contrib.eva.alpha import calc_ic

    ic, rank_ic = calc_ic(pd.Series(pred, index=labels.index), labels)
    error = np.mean((labels - pred) ** 2) / np.mean(labels**2)
    return {"IC": ic.mean(), "Rank IC": rank_ic.mean(), "error_drop_pct": 100 * (1 - error)}


def run(settings: dict, seeds: list[int], jobs: int) -> dict[str, float]:
    """Train every seed and return the metrics to log. All names start with "valid."."""
    data, labels = load_data()
    print(f"data ready: {len(data[1]):,} train rows, {len(labels):,} valid rows", flush=True)

    scores, preds, trees = {}, {}, {}
    with ProcessPoolExecutor(jobs, initializer=keep_data, initargs=(data,)) as pool:
        jobs_by_future = {pool.submit(train_one, settings, s): s for s in seeds}
        for future in as_completed(jobs_by_future):
            s = jobs_by_future[future]
            trees[s], preds[s] = future.result()
            scores[s] = score(preds[s], labels)
            print(
                f"seed {s}: {trees[s]:>3} trees  IC {scores[s]['IC']:.4f}  "
                f"Rank IC {scores[s]['Rank IC']:.4f}",
                flush=True,
            )

    metrics = {}
    for name in ("IC", "Rank IC", "error_drop_pct"):
        values = [scores[s][name] for s in seeds]
        metrics[f"valid.{name}"] = np.mean(values)
        if len(seeds) > 1:
            metrics[f"valid.{name}.std"] = np.std(values, ddof=1)  # spread between seeds
    for s in seeds:
        metrics[f"valid.IC.seed{s}"] = scores[s]["IC"]
    metrics["trees"] = np.mean(list(trees.values()))
    # The seeds as a team: average their predictions first, then score once.
    team = score(np.mean([preds[s] for s in seeds], axis=0), labels)
    metrics["valid.IC.team"], metrics["valid.Rank IC.team"] = team["IC"], team["Rank IC"]
    return {k: float(v) for k, v in metrics.items()}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("variant", help="short kebab-case name for this attempt, e.g. slow-learning")
    ap.add_argument("--note", default="", help="what this attempt tests (shown on the dashboard)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3, help="seeds trained at the same time")
    ap.add_argument("--no-log", action="store_true", help="only for testing this script")
    for name, value in DEFAULTS.items():
        flag = "--" + name.replace("_", "-")
        ap.add_argument(flag, type=type(value), default=value, help=f"default {value}")
    args = ap.parse_args()

    qlab.check_slug(args.variant)
    logged = list((qlab.ROOT / "experiments" / "runs").glob(f"*_{STUDY}__{args.variant}_*.json"))
    if logged and not args.no_log:
        print(f"'{args.variant}' is already logged ({logged[0].name}). Pick a new name.")
        return 2

    settings = {name: getattr(args, name) for name in DEFAULTS}
    changed = {k: v for k, v in settings.items() if v != DEFAULTS[k]}
    print(f"{args.variant}: changed from the baseline settings: {changed or 'nothing'}")

    qlab.init(study=STUDY)
    start = time.time()
    if args.no_log:
        metrics = run(settings, args.seeds, args.jobs)
    else:
        from qlib.workflow import R

        with R.start(experiment_name=STUDY, recorder_name=args.variant):
            R.log_params(model="own-gbdt", seeds=" ".join(map(str, args.seeds)), **settings)
            metrics = run(settings, args.seeds, args.jobs)
            R.log_metrics(**metrics)

    print(f"\n{args.variant}, {len(args.seeds)} seeds, {time.time() - start:.0f} s")
    for name in ("valid.IC", "valid.Rank IC"):
        spread = metrics.get(f"{name}.std", float("nan"))
        print(
            f"  {name:14} {metrics[name]:.4f}  (+/- {spread:.4f} between seeds)"
            f"   as a team {metrics[name + '.team']:.4f}"
        )
    print(f"  trees kept     {metrics['trees']:.0f} on average")
    if args.no_log:
        return 0
    log = [sys.executable, str(qlab.ROOT / "tools" / "log_runs.py"), "--note", args.note]
    return subprocess.call(log, cwd=qlab.ROOT)


if __name__ == "__main__":
    sys.exit(main())
