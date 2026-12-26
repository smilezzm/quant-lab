"""Walk-forward training: for each year, learn from earlier years only, then score that year.

    python train.py --name lgbm-all-h10 --model lgbm --features all --horizon 10 --years 2013-2020

Target: a stock's rank (within the day) by its return over the next `horizon` days. Learning ranks
instead of raw returns keeps a few extreme moves from dominating.
Embargo: the last horizon + 2 days before each scored year are dropped from training, because
their returns are only known inside that year.
Output: scratch/a-share-policy-search/pred/<name>.npy, one score per row of rows.npy.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from common import WORK, days, forward_return, load

DEV = "cuda"


def rank_target(ret: np.ndarray, t: np.ndarray, j: np.ndarray, member: np.ndarray, T: int):
    """Rank of the forward return within each day among `member` rows, from -0.5 to 0.5."""
    out = np.full(len(t), np.nan, dtype=np.float32)
    y = ret[t, j]
    for a, b in zip(*day_edges(t, T), strict=True):
        ok = np.isfinite(y[a:b]) & member[a:b]
        n = int(ok.sum())
        if n >= 30:
            r = np.empty(n)
            r[np.argsort(y[a:b][ok], kind="stable")] = np.arange(n)
            out[a:b][ok] = (r + 0.5) / n - 0.5
    return out


def day_edges(t: np.ndarray, T: int):
    a = np.searchsorted(t, np.arange(T))
    b = np.searchsorted(t, np.arange(T), side="right")
    keep = b > a
    return a[keep], b[keep]


def recent_first(t: np.ndarray, half_life: float, max_rows: int, seed: int):
    """Which rows to learn from, and their weights: recent days are kept, old ones thinned out.

    A day's total weight halves every `half_life` years, however many of its rows are kept.
    """
    want = 0.5 ** ((t.max() - t) / (242 * half_life))
    low, high = 0.0, 1e9  # chance to be kept = min(1, c x weight); find c for max_rows rows
    for _ in range(80):
        c = (low + high) / 2
        if np.minimum(1, c * want).sum() > max_rows:
            high = c
        else:
            low = c
    chance = np.minimum(1, low * want)
    keep = np.random.default_rng(seed).random(len(t)) < chance
    w = want[keep] / chance[keep]
    return np.flatnonzero(keep), (w / w.mean()).astype(np.float32)


def fit_lgbm(X, y, seed, a, weight=None):
    import lightgbm as lgb

    params = {
        "objective": "mse", "learning_rate": 0.05, "num_leaves": a.leaves, "max_bin": 63,
        "min_data_in_leaf": 500, "feature_fraction": 0.5, "bagging_fraction": 0.7,
        "bagging_freq": 1, "lambda_l2": 10.0, "seed": seed, "num_threads": a.threads,
        "verbosity": -1, "force_col_wise": True,
    }  # fmt: skip
    data = lgb.Dataset(X, y, weight=weight, params={"max_bin": 63})
    model = lgb.train(params, data, num_boost_round=a.trees)
    if a.keep:
        a.keep.with_suffix(".txt").write_text(
            model.model_to_string(), encoding="utf-8", newline="\n"
        )
    return lambda Z: model.predict(Z, num_threads=a.threads).astype(np.float32)


def fit_ridge(X, y, seed, a):
    Z = torch.nan_to_num(torch.tensor(X, device=DEV).float())
    yy = torch.tensor(y, device=DEV)
    A = Z.T @ Z + len(Z) * 1e-3 * torch.eye(Z.shape[1], device=DEV)
    w = torch.linalg.solve(A.double(), (Z.T @ yy).double()).float()
    return lambda Q: (torch.nan_to_num(torch.tensor(Q, device=DEV).float()) @ w).cpu().numpy()


def mlp(width: int):
    nn, layers, out = torch.nn, [], width
    for w in (512, 256, 128):
        layers += [nn.Linear(out, w), nn.BatchNorm1d(w), nn.SiLU(), nn.Dropout(0.3)]
        out = w
    return nn.Sequential(nn.Dropout(0.1), *layers, nn.Linear(out, 1)).to(DEV)


def fit_mlp(X, y, seed, a, t):
    """Small neural net trained to maximize the within-day correlation with the target."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.nan_to_num(torch.tensor(X, device=DEV))
    y = torch.tensor(y, device=DEV)
    net = mlp(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    edges = list(zip(*day_edges(t, int(t.max()) + 1), strict=True))
    steps = a.epochs * (len(edges) // 4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 1)
    net.train()
    for _ in range(a.epochs):
        order = rng.permutation(len(edges))[: len(edges) // 4 * 4].reshape(-1, 4)
        for group in order:  # four random days per step
            idx = [torch.arange(*edges[g], device=DEV) for g in group]
            out = net(X[torch.cat(idx)].float() * 3).squeeze(1)
            loss, at = 0.0, 0
            for i in idx:
                p, q = out[at : at + len(i)], y[i]
                at += len(i)
                p, q = p - p.mean(), q - q.mean()
                loss = loss - (p * q).mean() / (p.std() * q.std() + 1e-6)
            opt.zero_grad()
            (loss / 4).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    net.eval()
    if a.keep:
        torch.save(net.state_dict(), a.keep.with_suffix(".pt"))

    def predict(Q):
        with torch.no_grad():
            parts = np.array_split(Q, max(1, len(Q) // 200_000))
            go = [net(torch.nan_to_num(torch.tensor(q, device=DEV)).float() * 3) for q in parts]
            return torch.cat(go).squeeze(1).cpu().numpy()

    return predict


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--model", choices=["lgbm", "mlp", "ridge"], default="lgbm")
    p.add_argument("--features", choices=["all", "alpha158", "extras"], default="all")
    p.add_argument("--train-on", choices=["all", "csi300", "csi800"], default="all")
    p.add_argument("--target", choices=["raw", "own"], default="raw", help="own: see targets.py")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--years", default="2013-2020")
    p.add_argument("--lookback", type=int, default=0, help="years of training data; 0 = all")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--trees", type=int, default=300)
    p.add_argument("--leaves", type=int, default=63)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--max-rows", type=int, default=1_500_000)
    p.add_argument(
        "--half-life", type=float, default=0, help="years, lgbm only; 0 = days are equal"
    )
    p.add_argument("--freeze", action="store_true", help="save the models for paper.py")
    a = p.parse_args()
    if a.half_life and a.model != "lgbm":
        p.error("--half-life works with lgbm only")

    start = time.time()
    cols = json.loads((WORK / "columns.json").read_text(encoding="utf-8"))
    use = {"all": slice(None), "alpha158": slice(0, 158), "extras": slice(158, None)}[a.features]
    X = np.load(WORK / "X.npy", mmap_mode="r")
    rows = np.load(WORK / "rows.npy")
    t, j = rows[:, 0], rows[:, 1]
    d = days()
    member = np.ones(len(t), dtype=bool)
    if a.train_on != "all":
        member = load("in_csi300")[t, j]
        if a.train_on == "csi800":
            member = member | load("in_csi500")[t, j]
    if a.target == "own":
        y = np.where(member, np.load(WORK / f"own-h{a.horizon}.npy"), np.nan).astype(np.float32)
    else:
        y = rank_target(forward_return(a.horizon), t, j, member, len(d))
    print(a.name, len(cols), "features, target ready", round(time.time() - start), "s", flush=True)

    pred = np.full(len(t), np.nan, dtype=np.float32)
    first, last = (int(v) for v in a.years.split("-"))
    for year in range(first, last + 1):
        t0, t1 = np.searchsorted(d, f"{year}-01-01"), np.searchsorted(d, f"{year + 1}-01-01")
        begin = np.searchsorted(d, f"{year - a.lookback}-01-01") if a.lookback else 0
        # scores made at the last close of the old year are the first ones traded in the new year
        fit = np.flatnonzero((t >= begin) & (t < t0 - a.horizon - 2) & np.isfinite(y))
        step = max(1, min(a.horizon, int(np.ceil(len(fit) / a.max_rows))))
        go = np.flatnonzero((t >= t0 - 1) & (t < t1))
        total = np.zeros(len(go), dtype=np.float64)
        Q = np.asarray(X[go[0] : go[-1] + 1][:, use])
        for seed in a.seeds:
            a.keep = WORK / "frozen" / f"{a.name}-s{seed}" if a.freeze else None
            if a.keep:
                a.keep.parent.mkdir(exist_ok=True)
            pick, weight = fit[t[fit] % step == seed % step], None
            if a.half_life:
                some, weight = recent_first(t[fit], a.half_life, a.max_rows, seed)
                pick = fit[some]
            Xf, yf = np.asarray(X[pick][:, use]), y[pick]
            if a.model == "lgbm":
                f = fit_lgbm(Xf.astype(np.float32), yf, seed, a, weight)
                s = f(Q.astype(np.float32))
            elif a.model == "ridge":
                s = fit_ridge(Xf, yf, seed, a)(Q)
            else:
                s = fit_mlp(Xf, yf, seed, a, t[pick])(Q)
            for a0, b0 in zip(*day_edges(t[go], len(d)), strict=True):  # same scale every day
                total[a0:b0] += (s[a0:b0] - s[a0:b0].mean()) / (s[a0:b0].std() + 1e-12)
        new = t[go] >= t0  # the overlapping day keeps the old year's score
        fill = new | ~np.isfinite(pred[go])
        pred[go[fill]] = total[fill]
        print(
            f"{year}: {len(pick):,} rows (every {step} days), {time.time() - start:.0f} s",
            flush=True,
        )
    folder = WORK / ("frozen" if a.freeze else "pred")  # freezing must not replace old scores
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{a.name}.npy", pred)
    print("saved", a.name, flush=True)


if __name__ == "__main__":
    main()
