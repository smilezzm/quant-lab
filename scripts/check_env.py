"""Smoke test for the quant-lab environment.

Run with:  uv run python scripts/check_env.py
Checks: interpreter is the project venv, Qlib reads local data, the expression
engine works (incl. compiled Cython ops), and LightGBM trains.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qlib_data" / "cn_data"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # silence MLflow log noise


def main() -> None:
    assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), (
        f"Not running inside the project venv: {sys.prefix}"
    )
    print(f"python   {sys.version.split()[0]}  ({sys.prefix})")

    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    print(f"qlib {qlib.__version__} | numpy {np.__version__} | pandas {pd.__version__} | lightgbm {lgb.__version__}")

    qlib.init(provider_uri=str(DATA), region=REG_CN)

    cal = D.calendar(freq="day")
    print(f"calendar {cal[0].date()} -> {cal[-1].date()} ({len(cal)} days)")

    instruments = D.instruments("csi300")
    fields = [
        "$close",
        "$close / Ref($close, 1) - 1",          # daily return
        "Mean($close, 20) / $close",            # MA ratio
        "Slope($close, 20) / $close",           # Cython rolling op
        "Corr($close, Log($volume + 1), 10)",   # rolling correlation
    ]
    df = D.features(instruments, fields, start_time="2019-01-01", end_time="2019-12-31")
    print(f"features {df.shape} for {df.index.get_level_values('instrument').nunique()} CSI300 names")
    assert len(df) > 10_000 and df.notna().mean().min() > 0.8

    df.columns = ["close", "ret1", "ma20_ratio", "slope20", "corr_pv10"]
    X = df.iloc[:, 1:].dropna()
    y = X.iloc[:, 0].groupby(level="instrument").shift(-1).dropna()
    X = X.loc[y.index]
    model = lgb.train({"objective": "regression", "verbose": -1}, lgb.Dataset(X, y), num_boost_round=20)
    print(f"lightgbm trained {model.num_trees()} trees on {len(X)} rows")
    print("OK: environment is healthy")


if __name__ == "__main__":
    main()
