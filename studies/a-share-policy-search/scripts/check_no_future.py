"""Proof that model inputs contain nothing from the future (needs the GPU).

    python check_no_future.py 2018-06-29

Deletes everything after the given day, rebuilds all inputs from what is left, and compares them
with the inputs the study used for the 60 days before it. Any difference means that later data had
leaked in. Works in the live folders (POLICY_LIVE), so the study's files are only read.
"""

from __future__ import annotations

import os

os.environ["POLICY_LIVE"] = "1"  # before importing common

import json
import subprocess
import sys
from pathlib import Path

import common
import numpy as np
import train_seq
from common import PANEL, STUDY_WORK, WORK
from portfolio import risk_model

import qlab

FULL = qlab.ROOT / "data" / "panel_2026"


def main() -> None:
    meta = json.loads((FULL / "meta.json").read_text(encoding="utf-8"))
    n = int(np.searchsorted(meta["days"], sys.argv[1])) + 1
    PANEL.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    for f in FULL.glob("*.npy"):
        np.save(PANEL / f.name, np.load(f, mmap_mode="r")[:n])
    meta["days"] = meta["days"][:n]
    meta["last_row"] = [min(x, n - 1) for x in meta["last_row"]]
    text = json.dumps(meta)
    (PANEL / "meta.json").write_text(text, encoding="utf-8", newline="\n")
    for name in ("universe.npy", "risk.npz"):
        (WORK / name).unlink(missing_ok=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("features.py"))], check=True)

    rows, old_rows = np.load(WORK / "rows.npy"), np.load(STUDY_WORK / "rows.npy")
    a, b = np.searchsorted(old_rows[:, 0], [rows[0, 0], rows[-1, 0] + 1])
    assert np.array_equal(old_rows[a:b], rows), "different tradable stocks"
    old = np.asarray(np.load(STUDY_WORK / "X.npy", mmap_mode="r")[a:b])
    gap = np.abs(np.nan_to_num(old, nan=9) - np.nan_to_num(np.load(WORK / "X.npy"), nan=9)).max()
    print(f"{old.shape[1]} features, {len(rows):,} rows: largest difference {gap}")

    start, load, own = risk_model()
    z, k = np.load(STUDY_WORK / "risk.npz"), len(start) - 1
    gap = max(np.abs(own[k] - z["own"][k]).max(), np.abs(load[k] - z["load"][k]).max())
    print(f"risk model: largest difference {gap}")

    paths = train_seq.channels()[-60:]
    common.PANEL = FULL
    gap = float((train_seq.channels()[n - 60 : n] - paths).abs().max())
    print(f"price paths: largest difference {gap}")


if __name__ == "__main__":
    main()
