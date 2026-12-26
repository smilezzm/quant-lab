"""Neural nets that read the last 60 days of raw prices, plus the ready-made features. Long job.

    python train_seq.py --arch gru --seeds 0 1 2 --years 2013-2026

Same walk-forward rules as train.py (yearly re-training, same embargo). Three targets are learned
together: the rank of the return over the next 5, 10 and 20 days. The score is their average.
Every finished year is saved at once, so an interrupted job continues where it stopped:
    scratch/a-share-policy-search/seq/<arch>-s<seed>-<year>.npy
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from common import WORK, days, ffill, forward_return, load, rolling_mean
from torch import nn
from train import day_edges, rank_target

DEV = "cuda"
LENGTH = 60
HORIZONS = (5, 10, 20)


def channels() -> torch.Tensor:
    """days x stocks x 9 inputs, each free of price level: moves vs yesterday's close, turnover."""
    close = ffill(load("close"))
    prev = np.full_like(close, np.nan)
    prev[1:] = close[:-1]
    traded = load("traded")
    out = []
    with np.errstate(all="ignore"):
        for f in ("close", "open", "high", "low", "vwap"):
            out.append(np.clip((load(f) / prev - 1) * 20, -5, 5))
        turn = load("amount") * 1000 / load("float_cap")
        usual = rolling_mean(np.nan_to_num(turn), LENGTH, 20)
        out.append(np.clip(np.log(turn / usual), -3, 3))
        out.append(np.clip(np.log(turn) + 4, -4, 4) / 2)
        ret = np.where(traded, np.clip(close / prev - 1, -0.2, 0.2), np.nan)
        market = np.nanmean(ret, axis=1, keepdims=True)
    out.append(np.broadcast_to(np.clip(market * 20, -5, 5), close.shape))
    out.append(traded.astype(np.float32))
    a = np.stack([np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in out], axis=2)
    return torch.tensor(a.astype(np.float16), device=DEV)


class Net(nn.Module):
    def __init__(self, arch: str, n_channels: int, n_static: int, width: int = 128):
        super().__init__()
        self.arch = arch
        self.inp = nn.Sequential(nn.Linear(n_channels, width), nn.LayerNorm(width), nn.SiLU())
        if arch == "gru":
            self.body = nn.GRU(width, width, num_layers=2, batch_first=True, dropout=0.2)
        else:
            layer = nn.TransformerEncoderLayer(
                width, 4, 2 * width, 0.2, activation="gelu", batch_first=True, norm_first=True
            )
            self.body = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
            self.place = nn.Parameter(torch.randn(1, LENGTH, width) * 0.02)
        self.focus = nn.Linear(width, 1)
        self.static = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(n_static, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.3)
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width + 256, 128), nn.SiLU(), nn.Dropout(0.3), nn.Linear(128, 3)
        )

    def forward(self, seq, static):
        z = self.inp(seq)
        z = self.body(z)[0] if self.arch == "gru" else self.body(z + self.place)
        w = self.focus(z).softmax(1)
        return self.head(torch.cat([z[:, -1], (w * z).sum(1), self.static(static)], 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=["gru", "transformer"], default="gru")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--years", default="2013-2026")
    # 2 passes beat 4 and 8 in 2013, 2014 and 2015 (rank IC 0.19 / 0.17 / 0.15): more memorizes.
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--stocks", type=int, default=1000, help="stocks sampled per training day")
    p.add_argument("--days-per-step", type=int, default=4)
    p.add_argument("--folder", default="seq", help="where to save; use another one for trials")
    p.add_argument("--freeze", action="store_true", help="save the models for paper.py")
    a = p.parse_args()

    out = WORK / a.folder
    out.mkdir(exist_ok=True)
    rows = np.load(WORK / "rows.npy")
    t, j = rows[:, 0], rows[:, 1]
    d = days()
    everyone = np.ones(len(t), dtype=bool)
    y = np.stack([rank_target(forward_return(h), t, j, everyone, len(d)) for h in HORIZONS], 1)
    Y = torch.tensor(y, device=DEV)
    X = torch.tensor(np.load(WORK / "X.npy"), device=DEV)
    X = torch.nan_to_num_(X)
    C = channels()
    J = torch.tensor(j.astype(np.int64), device=DEV)
    lo, hi = day_edges(t, len(d))
    day_of = t[lo]
    print("data on GPU", round(torch.cuda.memory_allocated() / 1e9, 1), "GB", flush=True)

    def batch(k: int, pick=None):
        r = torch.arange(lo[k], hi[k], device=DEV) if pick is None else pick
        q = day_of[k]
        seq = C[q - LENGTH + 1 : q + 1][:, J[r]].transpose(0, 1).float()
        return seq, X[r].float() * 3, r

    first, last = (int(v) for v in a.years.split("-"))
    for seed in a.seeds:
        for year in range(first, last + 1):
            path = out / f"{a.arch}-s{seed}-{year}.npy"
            if path.exists():
                continue
            start = time.time()
            torch.manual_seed(1000 * seed + year)
            rng = np.random.default_rng(1000 * seed + year)
            t0 = np.searchsorted(d, f"{year}-01-01")
            t1 = np.searchsorted(d, f"{year + 1}-01-01")
            fit = np.flatnonzero(day_of < t0 - max(HORIZONS) - 2)
            net = Net(a.arch, C.shape[2], X.shape[1]).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
            steps = a.epochs * (len(fit) // a.days_per_step)
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps + 1)
            net.train()
            for _ in range(a.epochs):
                order = rng.permutation(fit)
                for g in range(len(fit) // a.days_per_step):
                    seqs, stats, picks = [], [], []
                    for k in order[g * a.days_per_step : (g + 1) * a.days_per_step]:
                        n = hi[k] - lo[k]
                        pick = torch.randperm(n, device=DEV)[: a.stocks] + int(lo[k])
                        s, x, r = batch(k, pick)
                        seqs.append(s)
                        stats.append(x)
                        picks.append(r)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=False):
                        o = net(torch.cat(seqs), torch.cat(stats))
                    loss, at = 0.0, 0
                    for r in picks:
                        q, z = o[at : at + len(r)], Y[r]
                        at += len(r)
                        ok = torch.isfinite(z).float()
                        z = torch.nan_to_num(z)
                        n = ok.sum(0).clamp(min=1)
                        q = (q - (q * ok).sum(0) / n) * ok
                        z = (z - (z * ok).sum(0) / n) * ok
                        ic = (q * z).sum(0) / ((q * q).sum(0) * (z * z).sum(0) + 1e-6).sqrt()
                        loss = loss - ic.mean()
                    opt.zero_grad()
                    (loss / len(picks)).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    plan.step()
            net.eval()
            if a.freeze:
                (WORK / "frozen").mkdir(exist_ok=True)
                torch.save(net.state_dict(), WORK / "frozen" / f"{a.arch}-s{seed}.pt")
            scores = []
            with torch.no_grad():
                for k in np.flatnonzero((day_of >= t0 - 1) & (day_of < t1)):
                    s, x, _ = batch(k)
                    o = net(s, x)
                    scores.append(((o - o.mean(0)) / o.std(0)).mean(1).cpu().numpy())
            np.save(path, np.concatenate(scores))
            print(
                f"{path.name}: {time.time() - start:.0f} s, last training IC {-float(loss) / len(picks):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
