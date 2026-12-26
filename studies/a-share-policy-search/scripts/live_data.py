"""Newest data for paper trading: price releases, and an evening snapshot of public quotes.

    python live_data.py            # take today's snapshot if the market has closed

Why snapshots: the study's share-count file ends in April 2026, and since 2026-07-06 the price-based
ST guess is blind. Tencent's public quotes show both, but only for today. So each day is saved once
and never changed, and panel.py uses a snapshot only from its own date on. The same quotes also hold
the day's prices, which are kept as a backup (backup_days.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPException
from pathlib import Path

import pandas as pd
from backup_days import CHINA, INDEXES, fetch, save_day, shares_of
from common import DAYS, RAW, SNAPSHOTS, WORK

RELEASES = "https://github.com/chenditc/investment_data/releases"
QUOTES = "https://qt.gtimg.cn/q="


PIECE = 40_000_000  # bytes


def _open(url: str, timeout: int = 60, **headers):
    ask = urllib.request.Request(url, headers={"User-Agent": "research-script", **headers})
    return urllib.request.urlopen(ask, timeout=timeout)


def _piece(url: str, start: int, stop: int, path: Path) -> None:
    """Bytes start..stop-1 of a file. The line is slow and breaks: continue where it stopped."""
    for attempt in range(10):
        have = path.stat().st_size if path.exists() else 0
        if have == stop - start:
            return
        try:
            with (
                _open(url, 30, Range=f"bytes={start + have}-{stop - 1}") as r,
                open(path, "ab") as f,
            ):
                if r.status != 206:
                    raise SystemExit("the price source no longer sends parts of files")
                shutil.copyfileobj(r, f, 1 << 18)
        except (OSError, HTTPException):
            time.sleep(3 * attempt)
    raise SystemExit(f"download broke off: {path.name}")


def latest_tag() -> str:
    """Date of the newest price release. POLICY_TAG picks an older one, for rehearsals."""
    if os.environ.get("POLICY_TAG"):
        return os.environ["POLICY_TAG"]
    with _open(f"{RELEASES}/latest", 30) as r:
        tag = r.url.rsplit("/", 1)[-1]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", tag):
        raise SystemExit(f"unexpected release name: {tag}")
    return tag


def get_release(tag: str) -> None:
    """Download one release, compare its checksum, then swap it in for the older data."""
    mark = RAW / "release.txt"
    if mark.exists() and mark.read_text(encoding="utf-8").strip() == tag:
        return
    with _open(f"{RELEASES}/download/{tag}/qlib_bin.manifest.json") as r:
        about = json.load(r)
    parts, archive, fresh = WORK / f"parts-{tag}", WORK / "new.tar.gz", WORK / "new"
    for old in WORK.glob("parts-*"):  # left over from a release that is no longer wanted
        if old != parts:
            shutil.rmtree(old)
    parts.mkdir(parents=True, exist_ok=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    url, size = f"{RELEASES}/download/{tag}/qlib_bin.tar.gz", about["archive_size_bytes"]
    jobs = [(a, min(a + PIECE, size), parts / f"{a:012d}") for a in range(0, size, PIECE)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda job: _piece(url, *job), jobs))
    check = hashlib.sha256()
    with open(archive, "wb") as f:
        for _, _, path in jobs:
            data = path.read_bytes()
            check.update(data)
            f.write(data)
    shutil.rmtree(parts)
    if check.hexdigest() != about["archive_sha256"].removeprefix("sha256:"):
        archive.unlink()
        raise SystemExit(f"price release {tag}: checksum differs, download damaged")
    shutil.rmtree(fresh, ignore_errors=True)
    with tarfile.open(archive) as t:
        t.extractall(fresh, filter="data")
    archive.unlink()
    shutil.rmtree(RAW, ignore_errors=True)
    (fresh / "qlib_bin").replace(RAW)
    mark.write_text(tag + "\n", encoding="utf-8", newline="\n")


def living_stocks() -> list[str]:
    names = ["s", "a", "b"]
    inst = pd.read_csv(RAW / "instruments" / "all.txt", sep="\t", header=None, names=names)
    inst = inst[inst["s"].map(lambda s: bool(re.match(r"^(SH6|SZ(00|30))", s)))]
    recent = pd.Timestamp(inst["b"].max()) - pd.Timedelta(days=60)
    return sorted(inst.loc[pd.to_datetime(inst["b"]) >= recent, "s"].unique())


def _quotes(stocks: list[str]) -> dict[str, list[str]]:
    text = fetch(QUOTES + ",".join(s.lower() for s in stocks)).decode("gbk", "replace")
    return {m[1].upper(): m[2].split("~") for m in re.finditer(r'v_(\w+)="([^"]*)"', text)}


def snapshot() -> str | None:
    """Save the finished trading day: names and float share counts, and the day's prices."""
    now = datetime.now(CHINA)
    day = str(pd.Timestamp(_quotes(INDEXES[:1])[INDEXES[0]][30][:8]).date())
    names, prices = SNAPSHOTS / f"{day}.csv", DAYS / f"{day}.csv"
    if (day == str(now.date()) and now.hour < 16) or (names.exists() and prices.exists()):
        return None
    stocks, about, bars = living_stocks(), [], []
    everything = [*INDEXES, *stocks]
    for i in range(0, len(everything), 80):
        for s, f in _quotes(everything[i : i + 80]).items():
            close, low, high = float(f[3] or 0), float(f[34] or 0), float(f[33] or 0)
            price = close or float(f[4] or 0)
            if s not in INDEXES and price > 0 and float(f[44] or 0) > 0:
                # f[44]: float market cap in 100 million CNY
                about.append((s, f[1].replace(" ", ""), float(f[44]) * 1e8 / price))
            if f[30][:8] == day.replace("-", "") and close > 0:
                amount = float(f[35].split("/")[2])
                shares = shares_of(float(f[36]), amount, low, high)
                bars.append((s, float(f[5]), high, low, close, float(f[4]), shares, amount))
        time.sleep(0.15)
    if len(about) < 0.9 * len(stocks):
        raise SystemExit(f"snapshot incomplete: {len(about)} of {len(stocks)} stocks")
    if not prices.exists():
        save_day(day, bars, len(stocks))
    if not names.exists():
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(about, columns=["stock", "name", "float_shares"])
        part = names.with_suffix(".part")
        table.to_csv(part, index=False, float_format="%.0f", encoding="utf-8", lineterminator="\n")
        part.replace(names)
    return day


if __name__ == "__main__":
    print("snapshot:", snapshot() or "nothing new")
