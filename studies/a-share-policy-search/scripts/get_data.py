"""Download everything this study needs (about 600 MB, then a few minutes of small requests).

    uv run python studies/a-share-policy-search/scripts/get_data.py

1. data/cn_data_2026: daily prices from the public "investment_data" project, one fixed release
2. data/cn_fundamentals_2026: share-count history (gbbq.parquet), then get_delisted.py fills in
   the delisted companies it lacks
Both downloads are pinned by checksum, so every PC works on the same bytes.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

import get_delisted
from common import WORK

import qlab

PRICES_URL = (
    "https://github.com/chenditc/investment_data/releases/download/2026-12-21/qlib_bin.tar.gz"
)
PRICES_SHA = "3d90ff535eba8ce16ba46e257d2345ff886cd0d93da5a8a3a4aa6d596e90aa69"
SHARES_URL = (
    "https://huggingface.co/datasets/yifishbossman/financial-analyst-data-full"
    "/resolve/main/parquet/xdxr/gbbq.parquet"
)
SHARES_SHA = "0ca271a5797fd9c1389d76a344aafecfefa64d6d772ef31299361703577e67c9"


def download(url: str, sha: str, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(request, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(path)
    with open(path, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != sha:
        raise SystemExit(f"{path.name}: checksum differs, the upstream file changed ({found})")
    print("ok", path.name, flush=True)


def main() -> None:
    prices = qlab.ROOT / "data" / "cn_data_2026"
    if not (prices / "calendars" / "day.txt").exists():
        archive = WORK / "qlib_bin.tar.gz"
        download(PRICES_URL, PRICES_SHA, archive)
        with tarfile.open(archive) as t:
            t.extractall(WORK, filter="data")
        (WORK / "qlib_bin").replace(prices)
        archive.unlink()
    download(SHARES_URL, SHARES_SHA, get_delisted.OUT / "gbbq.parquet")
    get_delisted.main()


if __name__ == "__main__":
    main()
