"""Proof that a trained net knew nothing from the year it is judged on (needs the GPU).

    python check_training.py 2023 fresh2 --cross --half-life 2

Scrambles all prices from the first day of the year (every later day's rows are shuffled between
stocks), rebuilds the training targets from them, scrambles the model inputs from the 21st day on,
trains the same net again and compares its scores for the untouched first 20 days with the study's.
If anything from the scrambled days had been used, the scores would differ.
"""

from __future__ import annotations

import shutil
import sys

import common
import numpy as np
import targets
import train_net
import train_seq
from common import PANEL, WORK, days

KEEP = 20  # days of the year whose inputs stay as they are, to have something to compare


def main() -> None:
    year, name, settings = sys.argv[1], sys.argv[2], sys.argv[3:]
    cut = int(np.searchsorted(days(), f"{year}-01-01"))
    rng = np.random.default_rng(0)
    tmp = WORK / "check-training"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()

    def scrambled(first: int):
        def load(field: str) -> np.ndarray:
            a = np.load(PANEL / f"{field}.npy")
            for t in range(first, len(a)):
                a[t] = a[t][rng.permutation(a.shape[1])]
            return a

        return load

    (tmp / "rows.npy").symlink_to(WORK / "rows.npy")
    common.load, targets.WORK = scrambled(cut), tmp
    targets.main()
    t = np.load(WORK / "rows.npy")[:, 0]
    for h in (5, 10, 20):
        a, b = np.load(WORK / f"own-h{h}.npy"), np.load(tmp / f"own-h{h}.npy")
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        used = t < cut - 22
        print(f"targets over {h} days: {same[used].mean():.2%} identical where the net learns, "
              f"{same[t >= cut].mean():.2%} after the cut")  # fmt: skip

    x = np.load(WORK / "X.npy")
    late = np.flatnonzero(t >= cut + KEEP)
    x[late] = x[rng.permutation(late)]
    np.save(tmp / "X.npy", x)
    del x
    train_seq.load, train_net.WORK = scrambled(cut + KEEP), tmp
    sys.argv = ["train_net.py", "--name", name, *settings, "--seeds", "0", "--years"]
    sys.argv += [f"{year}-{year}"]
    train_net.main()

    early = t[(t >= cut - 1) & (t < np.searchsorted(days(), f"{int(year) + 1}-01-01"))] < cut + KEEP
    for w in ("all", "large"):
        a = np.load(WORK / "net" / f"{name}-{w}-s0-{year}.npy")
        b = np.load(tmp / "net" / f"{name}-{w}-s0-{year}.npy")
        for part, label in ((early, "untouched days"), (~early, "scrambled days")):
            r, gap = np.corrcoef(a[part], b[part])[0, 1], np.abs(a[part] - b[part]).max()
            print(f"{w}, {label}: correlation {r:.5f}, largest gap {gap:.4f}")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
