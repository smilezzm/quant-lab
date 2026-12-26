"""Round 3 training target: each stock's OWN move, with the shared market movements taken out.

    python targets.py            # writes scratch/.../own-h2.npy, -h5, -h10, -h20 (default days)
    python targets.py 40         # only this one (round 5)

Most of a stock's return comes from moves it shares with others (the market, its sector, its size
group). A risk-controlled portfolio cannot earn those, so the nets should not chase them. For each
day we regress the later returns on what was known that day (15 common factors, size, volatility),
keep the remainder, divide by the stock's usual noise, and rank it from -0.5 to 0.5.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from common import WORK, days, forward_return
from portfolio import risk_model, size_z
from train import day_edges

HORIZONS = tuple(int(h) for h in sys.argv[1:]) or (2, 5, 10, 20)


def main() -> None:
    dev = "cuda"
    rows = np.load(WORK / "rows.npy")
    t, j = rows[:, 0], rows[:, 1]
    start, loads, own = risk_model()
    size = torch.tensor(size_z(), device=dev)
    ahead = {h: torch.tensor(forward_return(h).astype(np.float32), device=dev) for h in HORIZONS}
    out = {h: np.full(len(t), np.nan, dtype=np.float32) for h in HORIZONS}
    for a, b in zip(*day_edges(t, len(days())), strict=True):
        day = t[a]
        k = np.searchsorted(start, day, side="right") - 1
        if k < 0:
            continue
        s = torch.tensor(j[a:b].astype(np.int64), device=dev)
        B = torch.tensor(loads[k][j[a:b]], device=dev)
        noise = torch.tensor(own[k][j[a:b]], device=dev).sqrt().clamp(min=1e-3)
        z = size[day, s]
        v = noise.log()
        v = (v - v.mean()) / v.std()
        B = B / B.std(0).clamp(min=1e-9)
        D = torch.cat([torch.ones_like(z)[:, None], z[:, None], z[:, None] ** 2, v[:, None], B], 1)
        for h in HORIZONS:
            y = ahead[h][day, s]
            ok = torch.isfinite(y)
            if ok.sum() < 200:
                continue
            Y, X = y[ok].clamp(-0.5, 0.5), D[ok]
            W = 1 / noise[ok]  # noisy stocks count less in the regression
            G = (X * W[:, None]).T @ (X * W[:, None]) + 1e-4 * len(X) * torch.eye(
                X.shape[1], device=dev
            )
            w = torch.linalg.solve(G, (X * W[:, None]).T @ (Y * W))
            e = (Y - X @ w) * W
            r = torch.empty_like(e)
            r[e.argsort()] = torch.arange(len(e), device=dev, dtype=e.dtype)
            full = torch.full_like(y, torch.nan)
            full[ok] = (r + 0.5) / len(e) - 0.5
            out[h][a:b] = full.cpu().numpy()
    for h in HORIZONS:
        np.save(WORK / f"own-h{h}.npy", out[h])
        print(h, "covered share of rows:", float(np.isfinite(out[h]).mean()), flush=True)


if __name__ == "__main__":
    main()
