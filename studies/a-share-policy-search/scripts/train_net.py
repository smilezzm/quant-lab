"""Round 3 nets: 60 days of prices + ready-made features, then a short extra lesson on large caps.

    python train_net.py --name own --target own --seeds 0 1 --years 2013-2020

Differences from train_seq.py (round 2):
  * --target own: learn each stock's own move (targets.py) instead of its raw return rank
  * --half-life 4: a day 4 years back is drawn half as often as a recent one
  * --cross: stocks may look at each other through 32 summary slots (what is the market doing?)
  * the final weights are a running average of the last training steps: less luck of the last step
  * after training on all stocks, a copy trains briefly on CSI800 members only ("large" score)
Same walk-forward rules: re-trained every year, the last 22 days before each year are left out.
Round 4 adds: --last-years, --tune-years, --twice, --stop, --length, --horizons, --state, --top.
Round 5 adds: --only-main (learn from main board stocks only; all stocks still get a score).
Saved per year: scratch/.../net/<name>-<all|large>-s<seed>-<year>.npy, and with --freeze the weights.
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
from common import WORK, days, forward_return, load, main_board
from market_state import market_state
from torch import nn
from train import day_edges, rank_target
from train_seq import HORIZONS, LENGTH, Net, channels

DEV = "cuda"


class CrossNet(Net):
    """The GRU of round 2 plus attention between stocks of the same day."""

    def __init__(self, n_channels: int, n_static: int, width: int = 128, slots: int = 32):
        super().__init__("gru", n_channels, n_static, width)
        d = 2 * width + 256
        self.down = nn.Linear(d, width)
        self.slots = nn.Parameter(torch.randn(1, slots, width) * 0.02)
        self.gather = nn.MultiheadAttention(width, 4, batch_first=True)
        self.spread = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Linear(d + width, 128), nn.SiLU(), nn.Dropout(0.3), nn.Linear(128, 3)
        )

    def read(self, seq, static, sizes=None):
        """What the net knows about each stock before the final answer."""
        z = self.body(self.inp(seq))[0]
        w = self.focus(z).softmax(1)
        h = torch.cat([z[:, -1], (w * z).sum(1), self.static(static)], 1)
        q, parts = self.norm(self.down(h)), []
        for x in q.split(sizes or [len(q)]):  # one day at a time
            x = x[None]
            s = self.gather(self.slots, x, x, need_weights=False)[0]
            parts.append(self.spread(x, s, s, need_weights=False)[0][0])
        return torch.cat([h, torch.cat(parts)], 1)

    def forward(self, seq, static, sizes=None):
        return self.head(self.read(seq, static, sizes))


class StateNet(CrossNet):
    """CrossNet whose inputs and summary are turned up or down by the state of the market."""

    def __init__(self, n_channels: int, n_static: int, n_state: int, width: int = 128):
        super().__init__(n_channels, n_static, width)
        self.n_static = n_static
        self.gate = nn.Sequential(nn.Linear(n_state, 32), nn.SiLU(), nn.Linear(32, n_static))
        nn.init.zeros_(self.gate[2].weight)  # starts as a plain CrossNet
        nn.init.zeros_(self.gate[2].bias)
        self.tone = nn.Sequential(nn.Linear(n_state, 32), nn.SiLU(), nn.Linear(32, 3 * width + 256))
        nn.init.zeros_(self.tone[2].weight)
        nn.init.zeros_(self.tone[2].bias)

    def forward(self, seq, static, sizes=None):
        x, state = static[:, : self.n_static], static[:, self.n_static :]
        known = self.read(seq, x * 2 * torch.sigmoid(self.gate(state)), sizes)
        return self.head(known * 2 * torch.sigmoid(self.tone(state)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--target", choices=["raw", "own"], default="own")
    p.add_argument("--cross", action="store_true")
    p.add_argument("--half-life", type=float, default=0, help="years; 0 = all days count equally")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--years", default="2013-2020")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--stocks", type=int, default=1000)
    p.add_argument("--days-per-step", type=int, default=4)
    p.add_argument("--freeze", action="store_true", help="save the models for paper.py")
    p.add_argument("--last-years", type=float, default=0, help="learn from these years; 0 = all")
    p.add_argument("--tune-years", type=float, default=0, help="extra lesson on the last years")
    p.add_argument("--twice", action="store_true", help="re-train in July too")
    p.add_argument("--stop", type=int, default=0, help="train once, up to the end of this year")
    p.add_argument("--length", type=int, default=LENGTH, help="days of prices to read")
    p.add_argument("--horizons", type=int, nargs=3, default=HORIZONS)
    p.add_argument("--state", action="store_true", help="show it the state of the market")
    p.add_argument("--top", action="store_true", help="extra reward for the best-scored stocks")
    p.add_argument("--only-main", action="store_true", help="learn from main board stocks only")
    a = p.parse_args()
    a.cross |= a.state

    out = WORK / "net"
    out.mkdir(exist_ok=True)
    rows = np.load(WORK / "rows.npy")
    t, j = rows[:, 0], rows[:, 1]
    d = days()
    if a.target == "raw":
        every = np.ones(len(t), dtype=bool)
        y = np.stack([rank_target(forward_return(h), t, j, every, len(d)) for h in a.horizons], 1)
    else:
        y = np.stack([np.load(WORK / f"own-h{h}.npy") for h in a.horizons], 1)
    Y = torch.tensor(y, device=DEV)
    big = torch.tensor((load("in_csi300") | load("in_csi500"))[t, j], device=DEV)
    if a.only_main:
        Y[torch.tensor(~main_board()[j], device=DEV)] = torch.nan
    X = torch.nan_to_num_(torch.tensor(np.load(WORK / "X.npy"), device=DEV))
    C = channels()
    J = torch.tensor(j.astype(np.int64), device=DEV)
    mood = torch.tensor(market_state(), device=DEV) if a.state else None
    lo, hi = day_edges(t, len(d))
    day_of = t[lo]
    print("on GPU:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB", flush=True)

    def inputs(k: int, r):
        q = day_of[k]
        x = X[r].float() * 3
        if a.state:
            x = torch.cat([x, mood[q].expand(len(r), -1)], 1)
        return C[q - a.length + 1 : q + 1][:, J[r]].transpose(0, 1).float(), x

    def call(net, seqs, stats):
        sizes = [len(s) for s in seqs]
        s, x = torch.cat(seqs), torch.cat(stats)
        return net(s, x, sizes) if a.cross else net(s, x)

    def fit(net, days_in, epochs, rate, seed, only_big):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.05)
        per = len(days_in) // a.days_per_step
        steps = epochs * per
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5 * rate, total_steps=steps + 1)
        mean, at, seen = copy.deepcopy(net), 0, []
        net.train()
        chance = None
        if a.half_life:
            chance = 0.5 ** ((days_in.max() - days_in) / (242 * a.half_life))
            chance = chance / chance.sum()
        for _ in range(epochs):
            order = rng.permutation(days_in)
            if chance is not None:  # same number of steps, recent days drawn more often
                order = rng.choice(days_in, len(days_in), p=chance)
            for g in range(per):
                seqs, stats, picks = [], [], []
                for k in order[g * a.days_per_step : (g + 1) * a.days_per_step]:
                    r = torch.arange(lo[k], hi[k], device=DEV)
                    if only_big:
                        r = r[big[r]]
                    r = r[torch.randperm(len(r), device=DEV)[: a.stocks]]
                    if len(r) < 100:
                        continue
                    s, x = inputs(k, r)
                    seqs.append(s)
                    stats.append(x)
                    picks.append(r)
                if not picks:
                    continue
                o = call(net, seqs, stats)
                loss = 0.0
                for q, r in zip(o.split([len(r) for r in picks]), picks, strict=True):
                    z = Y[r]
                    ok = torch.isfinite(z).float()
                    z = torch.nan_to_num(z)
                    n = ok.sum(0).clamp(min=1)
                    q = (q - (q * ok).sum(0) / n) * ok
                    z = (z - (z * ok).sum(0) / n) * ok
                    loss = (
                        loss
                        - ((q * z).sum(0) / ((q * q).sum(0) * (z * z).sum(0) + 1e-6).sqrt()).mean()
                    )
                    if a.top:  # average result of a portfolio that leans to the best scores
                        lean = 2 * q / ((q * q).sum(0) / n + 1e-6).sqrt()
                        lean = lean.masked_fill(ok == 0, -1e9).softmax(0)
                        loss = loss - (lean * z).sum(0).mean()
                loss = loss / len(picks)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                plan.step()
                at += 1
                seen.append(-loss.detach())
                blend = 0.0 if at < steps * 0.5 else 0.995
                with torch.no_grad():
                    for m, v in zip(mean.parameters(), net.parameters(), strict=True):
                        m.lerp_(v, 1 - blend)
        return mean, float(torch.stack(seen[-50:]).mean())

    def score(net, which):
        net.eval()
        parts = []
        with torch.no_grad():
            for k in which:
                r = torch.arange(lo[k], hi[k], device=DEV)
                s, x = inputs(k, r)
                o = call(net, [s], [x])
                parts.append(((o - o.mean(0)) / o.std(0)).mean(1).cpu().numpy())
        return np.concatenate(parts).astype(np.float32)

    first, last = (int(v) for v in a.years.split("-"))
    for seed in a.seeds:
        net = None
        for year in range(first, last + 1):
            paths = {w: out / f"{a.name}-{w}-s{seed}-{year}.npy" for w in ("all", "large")}
            if all(q.exists() for q in paths.values()):
                continue
            begin = time.time()
            t0, half, t1 = np.searchsorted(
                d, [f"{year}-01-01", f"{year}-07-01", f"{year + 1}-01-01"]
            )
            parts = [(t0, t0 - 1, t1)]  # (learn from days before, score from, score until)
            if a.twice and half < len(d):
                parts = [(t0, t0 - 1, half - 1), (half, half - 1, t1)]
            if a.stop:
                parts = [(np.searchsorted(d, f"{a.stop + 1}-01-01"), t0 - 1, t1)]
            saved = {w: [] for w in paths}
            for k, (cut, u0, u1) in enumerate(parts):
                number = 1000 * seed + (a.stop + 1 if a.stop else year) + 500 * k
                if net is None or not a.stop:  # with --stop, later years reuse the same net
                    early = max(a.length, cut - round(242 * a.last_years) if a.last_years else 0)
                    known = np.flatnonzero((day_of < cut - max(a.horizons) - 2) & (day_of >= early))
                    torch.manual_seed(number)
                    size = (C.shape[2], X.shape[1])
                    if a.state:
                        net = StateNet(*size, mood.shape[1])
                    else:
                        net = CrossNet(*size) if a.cross else Net("gru", *size)
                    net, ic = fit(net.to(DEV), known, a.epochs, 1e-3, number, False)
                    special, ic2 = fit(copy.deepcopy(net), known, 1, 3e-4, number + 7, True)
                    if a.tune_years:  # last, or the lesson above would wash it out
                        last_days = known[day_of[known] >= cut - round(242 * a.tune_years)]
                        net, ic = fit(net, last_days, 1, 3e-4, number + 3, False)
                        special, ic2 = fit(special, last_days, 1, 3e-4, number + 3, True)
                new = np.flatnonzero((day_of >= u0) & (day_of < u1))
                saved["all"].append(score(net, new))
                saved["large"].append(score(special, new))
            for w, q in paths.items():
                np.save(q, np.concatenate(saved[w]))
            if a.freeze:
                (WORK / "frozen").mkdir(exist_ok=True)
                for w, m in (("all", net), ("large", special)):
                    torch.save(m.state_dict(), WORK / "frozen" / f"{a.name}-{w}-s{seed}.pt")
            print(
                f"{a.name} s{seed} {year}: {time.time() - begin:.0f} s, training IC "
                f"{ic:.3f} all, {ic2:.3f} large",
                flush=True,
            )


if __name__ == "__main__":
    main()
