"""Compute all features on the GPU and store them as daily ranks for the tradable universe.

    python studies/a-share-policy-search/scripts/features.py

Part 1: Qlib's Alpha158 (price/volume formulas), so the baseline recipe can be compared fairly.
Part 2: size, turnover, momentum/reversal and risk.
Each feature is turned into a rank between -0.5 and 0.5 within its day: comparable over time,
immune to outliers. Output: X.npy (rows, features) float16, rows.npy (day index, stock index).
"""

from __future__ import annotations

import json

import numpy as np
import torch
from common import LIVE, PAPER_START, WORK, days, load, meta, universe

DEV = "cuda"
EPS = 1e-12
WINDOWS = (5, 10, 20, 30, 60)


def windows(x: torch.Tensor, w: int) -> torch.Tensor:
    pad = torch.full((w - 1, x.shape[1]), float("nan"), device=x.device)
    return torch.cat([pad, x]).unfold(0, w, 1)  # days x stocks x w, last = today


def ref(x: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.full_like(x, float("nan"))
    out[k:] = x[:-k]
    return out


def last_valid(x: torch.Tensor) -> torch.Tensor:
    ok = torch.isfinite(x)
    i = torch.where(ok, torch.arange(len(x), device=x.device)[:, None], 0).cummax(0).values
    return torch.gather(x, 0, i)


class Win:
    """Rolling statistics that skip missing days."""

    def __init__(self, x, w):
        self.v = windows(x, w)
        self.ok = torch.isfinite(self.v)
        self.n = self.ok.sum(-1).float()
        self.z = torch.where(self.ok, self.v, 0.0)
        self.w = w

    def sum(self):
        return self.z.sum(-1)

    def mean(self):
        return self.sum() / self.n

    def std(self):
        d = torch.where(self.ok, self.v - self.mean()[..., None], 0.0)
        return ((d * d).sum(-1) / (self.n - 1).clamp(min=1)).sqrt()

    def max(self):
        return torch.where(self.ok, self.v, -torch.inf).max(-1)

    def min(self):
        return torch.where(self.ok, self.v, torch.inf).min(-1)

    def quantile(self, q):
        s = torch.where(self.ok, self.v, torch.inf).sort(-1).values
        pos = q * (self.n - 1).clamp(min=0)
        lo, hi = pos.floor().long(), pos.ceil().long()
        a, b = (torch.gather(s, -1, i[..., None])[..., 0] for i in (lo, hi))
        return a + (b - a) * (pos - lo)

    def rank_last(self):
        x = self.v[..., -1:]
        less = ((self.v < x) & self.ok).sum(-1).float()
        same = ((self.v == x) & self.ok).sum(-1).float()
        return (less + (same + 1) / 2) / self.n

    def trend(self):
        """Slope, R squared and last residual of a straight line through the window."""
        t = torch.arange(1.0, self.w + 1, device=self.v.device).expand_as(self.v)
        t = torch.where(self.ok, t, 0.0)
        tm, xm = t.sum(-1) / self.n, self.mean()
        dt = torch.where(self.ok, t - tm[..., None], 0.0)
        dx = torch.where(self.ok, self.v - xm[..., None], 0.0)
        sxy, sxx, syy = (dt * dx).sum(-1), (dt * dt).sum(-1), (dx * dx).sum(-1)
        slope = sxy / sxx
        resid = self.v[..., -1] - (xm + slope * (self.w - tm))
        return slope, sxy * sxy / (sxx * syy + EPS), resid


def corr(x, y, w):
    bad = ~(torch.isfinite(x) & torch.isfinite(y))
    a, b = Win(x.masked_fill(bad, torch.nan), w), Win(y.masked_fill(bad, torch.nan), w)
    da = torch.where(a.ok, a.v - a.mean()[..., None], 0.0)
    db = torch.where(b.ok, b.v - b.mean()[..., None], 0.0)
    return (da * db).sum(-1) / ((da * da).sum(-1) * (db * db).sum(-1)).sqrt()


def alpha158(o, h, low, c, vwap, v):
    top, bottom, span = torch.maximum(o, c), torch.minimum(o, c), h - low + EPS
    yield "KMID", (c - o) / o
    yield "KLEN", (h - low) / o
    yield "KMID2", (c - o) / span
    yield "KUP", (h - top) / o
    yield "KUP2", (h - top) / span
    yield "KLOW", (bottom - low) / o
    yield "KLOW2", (bottom - low) / span
    yield "KSFT", (2 * c - h - low) / o
    yield "KSFT2", (2 * c - h - low) / span
    for name, x in (("OPEN0", o), ("HIGH0", h), ("LOW0", low), ("VWAP0", vwap)):
        yield name, x / c
    c1, v1 = ref(c, 1), ref(v, 1)
    dc, dv = c - c1, v - v1
    logv, up = torch.log(v + 1), torch.where(torch.isfinite(dc), (dc > 0).float(), torch.nan)
    down = torch.where(torch.isfinite(dc), (dc < 0).float(), torch.nan)
    rc, rv = c / c1, torch.log(v / v1 + 1)
    move = (c / c1 - 1).abs() * v
    for w in WINDOWS:
        C, V = Win(c, w), Win(v, w)
        yield f"ROC{w}", ref(c, w) / c
        yield f"MA{w}", C.mean() / c
        yield f"STD{w}", C.std() / c
        slope, r2, resid = C.trend()
        yield f"BETA{w}", slope / c
        yield f"RSQR{w}", r2
        yield f"RESI{w}", resid / c
        (hi, ihi), (lo, ilo) = Win(h, w).max(), Win(low, w).min()
        yield f"MAX{w}", hi / c
        yield f"MIN{w}", lo / c
        yield f"QTLU{w}", C.quantile(0.8) / c
        yield f"QTLD{w}", C.quantile(0.2) / c
        yield f"RANK{w}", C.rank_last()
        yield f"RSV{w}", (c - lo) / (hi - lo + EPS)
        yield f"IMAX{w}", (ihi + 1).float() / w
        yield f"IMIN{w}", (ilo + 1).float() / w
        yield f"IMXD{w}", (ihi - ilo).float() / w
        yield f"CORR{w}", corr(c, logv, w)
        yield f"CORD{w}", corr(rc, rv, w)
        p, n = Win(up, w).mean(), Win(down, w).mean()
        yield f"CNTP{w}", p
        yield f"CNTN{w}", n
        yield f"CNTD{w}", p - n
        gain, total = Win(dc.clamp(min=0), w).sum(), Win(dc.abs(), w).sum() + EPS
        yield f"SUMP{w}", gain / total
        yield f"SUMN{w}", 1 - gain / total
        yield f"SUMD{w}", 2 * gain / total - 1
        yield f"VMA{w}", V.mean() / (v + EPS)
        yield f"VSTD{w}", V.std() / (v + EPS)
        M = Win(move, w)
        yield f"WVMA{w}", M.std() / (M.mean() + EPS)
        gain, total = Win(dv.clamp(min=0), w).sum(), Win(dv.abs(), w).sum() + EPS
        yield f"VSUMP{w}", gain / total
        yield f"VSUMN{w}", 1 - gain / total
        yield f"VSUMD{w}", 2 * gain / total - 1


def extras(d, market):
    """`market`: equal-weighted return of the whole universe per day."""
    c, o, h, vwap = d["close"], d["open"], d["high"], d["vwap"]
    cf = last_valid(c)
    r = (c / ref(cf, 1) - 1).clamp(-0.25, 0.25)
    size = d["float_cap"]
    amount = d["amount"] * 1000
    turn = amount / size
    yield "size_float", size
    yield "price_level", d["raw_close"]
    yield "age", d["age"]
    T5, T20, T60, T120 = (Win(turn, w).mean() for w in (5, 20, 60, 120))
    yield "turn5", T5
    yield "turn20", T20
    yield "turn60", T60
    yield "turn120", T120
    yield "turn_ratio5_60", T5 / T60
    yield "turn_ratio20_120", T20 / T120
    yield "turn_cv20", Win(turn, 20).std() / T20
    yield "amount20", Win(amount, 20).mean()
    illiq = r.abs() / amount * 1e9
    yield "illiq20", Win(illiq, 20).mean()
    yield "illiq60", Win(illiq, 60).mean()
    for w in (1, 3, 5, 20, 60, 120, 250):
        yield f"ret{w}", cf / ref(cf, w)
    yield "mom120_20", ref(cf, 20) / ref(cf, 120)
    yield "mom250_20", ref(cf, 20) / ref(cf, 250)
    yield "high250", cf / Win(h, 250).max()[0]
    yield "low250", cf / Win(d["low"], 250).min()[0]
    yield "vol20", Win(r, 20).std()
    yield "vol60", Win(r, 60).std()
    yield "vol120", Win(r, 120).std()
    yield "downvol60", Win(r.clamp(max=0), 60).std()
    m = torch.where(torch.isfinite(r), market[:, None].expand_as(r), torch.nan)
    beta = corr(r, m, 60) * Win(r, 60).std() / Win(m, 60).std()
    yield "beta60", beta
    yield "idiovol20", Win(r - beta * m, 20).std()
    yield "idiovol60", Win(r - beta * m, 60).std()
    R20, R60 = Win(r, 20), Win(r, 60)
    yield "maxret20", R20.max()[0]
    yield "minret20", R20.min()[0]
    z = torch.where(R60.ok, R60.v - R60.mean()[..., None], 0.0)
    yield "skew60", (z**3).mean(-1) / ((z**2).mean(-1) ** 1.5 + EPS)
    night, intraday = o / ref(cf, 1) - 1, c / o - 1
    yield "night20", Win(night, 20).sum()
    yield "intraday20", Win(intraday, 20).sum()
    yield "night_abs20", Win(night.abs(), 20).sum()
    yield "close_vwap5", Win(c / vwap - 1, 5).mean()
    yield "close_vwap20", Win(c / vwap - 1, 20).mean()
    yield "range20", Win((h - d["low"]) / c, 20).mean()
    yield "corr_ret_turn20", corr(r, turn, 20)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    U = universe()
    first = int(np.searchsorted(meta()["days"], "2007-01-01"))
    U[:first] = False
    keep = first
    if LIVE:  # paper trading replays every day since its start, so all of those are needed
        keep = min(len(U) - 60, int(np.searchsorted(days(), PAPER_START)) - 1)
    rows = np.argwhere(U[keep:]).astype(np.int32) + np.array([keep, 0], dtype=np.int32)
    names = ["open", "high", "low", "close", "vwap", "volume", "amount", "raw_close", "float_cap"]
    D = {n: load(n) for n in names}
    T, N = U.shape
    D["age"] = (np.arange(T)[:, None] - np.array(meta()["first_row"])[None]).astype(np.float32)
    cf = last_valid(torch.tensor(D["close"]))
    ret = (torch.tensor(D["close"]) / ref(cf, 1) - 1).clamp(-0.25, 0.25).numpy()
    market = np.nanmean(np.where(U, ret, np.nan)[first:], axis=1)
    market = torch.tensor(np.r_[np.zeros(first), market], dtype=torch.float32, device=DEV)

    blocks, cols, chunk = [], [], 350
    for a in range(0, N, chunk):
        d = {k: torch.tensor(v[:, a : a + chunk], device=DEV) for k, v in D.items()}
        price = (d[k] for k in ("open", "high", "low", "close", "vwap", "volume"))
        block, cols = [], []
        for part in (alpha158(*price), extras(d, market)):
            for name, x in part:
                cols.append(name)
                block.append(torch.where(torch.isfinite(x), x, torch.nan)[keep:].cpu().numpy())
        blocks.append(np.stack(block))
        print(f"features for stocks {a}-{a + chunk}: {len(cols)}", flush=True)

    X = np.empty((len(rows), len(cols)), dtype=np.float16)
    ok = torch.tensor(U[keep:], device=DEV)
    last = np.array(meta()["last_row"])
    for k in ("float_cap", "amount"):  # guard: coverage must not reveal later delistings
        have = np.isfinite(D[k])
        dead = have[:, last < T - 30][U[:, last < T - 30]].mean()
        alive = have[:, last >= T - 30][U[:, last >= T - 30]].mean()
        print(f"coverage of {k}: survivors {alive:.4f}, later delisted {dead:.4f}", flush=True)
        assert dead > 0.99, k
    for k in range(len(cols)):
        x = torch.tensor(np.concatenate([b[k] for b in blocks], axis=1), device=DEV)
        good = ok & torch.isfinite(x)
        x = torch.where(good, x, torch.inf)
        ordered = x.sort(1).values
        below = torch.searchsorted(ordered, x)  # equal values share their average rank
        upto = torch.searchsorted(ordered, x, right=True)
        n = good.sum(1, keepdim=True).clamp(min=1)
        s = torch.where(good, (below + upto).float() / 2 / n - 0.5, torch.nan)
        X[:, k] = s[ok].half().cpu().numpy()
    np.save(WORK / "X.npy", X)
    np.save(WORK / "rows.npy", rows)
    (WORK / "columns.json").write_text(json.dumps(cols), encoding="utf-8", newline="\n")
    print("saved", X.shape, "missing share", float(np.isnan(X[::997]).mean()))


if __name__ == "__main__":
    main()
