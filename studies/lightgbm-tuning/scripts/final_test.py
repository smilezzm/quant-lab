"""Final check on the test period (2017-2020): the finalist against the baseline, several seeds each.

    uv run python studies/lightgbm-tuning/scripts/final_test.py studies/lightgbm-tuning/configs/<finalist>.yaml

Run this once, after the finalist was chosen on validation years with tune.py. One backtest is a
noisy measurement (the seed alone moves it), so both settings get the same seeds.
Everything except the model settings comes from the baseline config: data, periods, strategy, costs.
As a self-check, the baseline exactly as configured (no seed) must reproduce its logged results.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

import qlab

STUDY = "lightgbm-tuning"
BASE_CONFIG = qlab.STUDIES_DIR / "baseline-lgbm-alpha158" / "configs" / "csi300.yaml"
CACHE = qlab.ROOT / "scratch" / f"{STUDY}-test"
OUT = qlab.STUDIES_DIR / STUDY / "results" / "test.csv"
LOGGED_IR = 1.186658  # baseline runs e688117a (mac) and 24ca9136 (windows)


def read_config(path) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def model_settings(config: dict) -> dict:
    """The model kwargs of a config, in LightGBM's own terms (as Qlib's LGBModel passes them)."""
    kwargs = dict(config["task"]["model"]["kwargs"])
    return {"objective": kwargs.pop("loss"), "verbosity": -1, **kwargs}


def build_cache(config: dict) -> None:
    """Compute the features once; store train / valid / test as plain arrays."""
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.utils import init_instance_by_config

    if (CACHE / "test.pkl").exists():
        return
    print("computing features (first time only)", flush=True)
    qlab.init(study=STUDY)
    dataset = init_instance_by_config(config["task"]["dataset"])
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in ("train", "valid"):
        df = dataset.prepare(name, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        np.save(CACHE / f"{name}_X.npy", df["feature"].to_numpy())
        np.save(CACHE / f"{name}_y.npy", df["label"].to_numpy().ravel())
    test = dataset.prepare("test", col_set="feature", data_key=DataHandlerLP.DK_I)
    np.save(CACHE / "test_X.npy", test.to_numpy())
    label = dataset.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R)
    label.iloc[:, 0].rename("label").reindex(test.index).to_pickle(CACHE / "test.pkl")


# ---- runs in the worker processes


def start_worker() -> None:
    # kernels=1: otherwise every worker starts one data-loading process per CPU core, which
    # together need more memory than a 32 GB machine has.
    qlab.init(study=STUDY, kernels=1)


def run_one(name: str, seed: int | None, settings: dict, backtest: dict, strategy: dict, threads):
    """Train one model and backtest it. Returns one row of results."""
    from qlib.contrib.eva.alpha import calc_ic
    from qlib.contrib.evaluate import backtest_daily, risk_analysis
    from qlib.contrib.strategy import TopkDropoutStrategy

    load = {k: np.load(CACHE / f"{k}.npy") for k in ("train_X", "train_y", "valid_X", "valid_y")}
    dtrain = lgb.Dataset(load["train_X"], load["train_y"])
    dvalid = lgb.Dataset(load["valid_X"], load["valid_y"], reference=dtrain)
    if seed is not None:  # the self-check keeps the configured settings untouched
        settings = {**settings, "num_threads": threads, "seed": seed}
    model = lgb.train(
        settings,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    trees = model.best_iteration
    label = pd.read_pickle(CACHE / "test.pkl")
    pred = pd.Series(model.predict(np.load(CACHE / "test_X.npy")), index=label.index)
    ic, rank_ic = calc_ic(pred, label)
    del load, dtrain, dvalid, model  # free the training data before the backtest

    report, _ = backtest_daily(strategy=TopkDropoutStrategy(signal=pred, **strategy), **backtest)
    risk = risk_analysis(report["return"] - report["bench"] - report["cost"], freq="day")["risk"]
    return {
        "setting": name,
        "seed": "none" if seed is None else seed,
        "trees": trees,
        "ic": ic.mean(),
        "rank_ic": rank_ic.mean(),
        "excess_ann": risk["annualized_return"],
        "ir": risk["information_ratio"],
        "max_dd": risk["max_drawdown"],
        "turnover": report["turnover"].mean(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("finalist", help="studies/lightgbm-tuning/configs/<finalist>.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument(
        "--jobs", type=int, default=3, help="models trained and tested at the same time"
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per model")
    a = ap.parse_args()

    base = read_config(BASE_CONFIG)
    build_cache(base)
    backtest = base["port_analysis_config"]["backtest"]
    strategy = {
        k: v for k, v in base["port_analysis_config"]["strategy"]["kwargs"].items() if k != "signal"
    }
    settings = {
        "baseline": model_settings(base),
        "finalist": model_settings(read_config(a.finalist)),
    }
    todo = [("baseline", None)] + [(name, s) for s in a.seeds for name in settings]

    rows, start = [], time.time()
    with ProcessPoolExecutor(a.jobs, initializer=start_worker) as pool:
        futures = [
            pool.submit(run_one, name, seed, settings[name], backtest, strategy, a.threads)
            for name, seed in todo
        ]
        for future in as_completed(futures):
            rows.append(future.result())
            print(f"{len(rows)}/{len(todo)} done, {time.time() - start:.0f} s", flush=True)

    df = pd.DataFrame(rows).sort_values(["setting", "seed"], key=lambda c: c.astype(str))
    check = df.loc[df["seed"] == "none", "ir"].item()
    print(f"self-check: baseline IR {check:.6f}, logged {LOGGED_IR:.6f}")
    df.to_csv(OUT, index=False, float_format="%.5g", lineterminator="\n")
    print(df.round(4).to_string(index=False))
    seeded = df[df["seed"] != "none"].groupby("setting")[
        ["ic", "rank_ic", "excess_ann", "ir", "max_dd"]
    ]
    print("\nmean over seeds\n", seeded.mean().round(4).to_string())
    print("\nspread between seeds (sd)\n", seeded.std().round(4).to_string())


if __name__ == "__main__":
    main()
