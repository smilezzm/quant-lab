"""Fetch what the share-count file lacks: size data for delisted stocks, and dated ST lists.

    python studies/a-share-policy-search/scripts/get_delisted.py

Why: gbbq.parquet covers only companies that still exist. A model could read "no size data" as
"this company will be delisted later", which is knowledge of the future. Turnover (volume / float
shares) from DoltHub's public investment_data table gives everyone's float size back.
That table ends in June 2023; later values are carried forward and adjusted for splits.

Writes data/cn_fundamentals_2026/delisted_turnover.csv and st_lists.csv. Resumable.
Three requests at a time: this is a free public service.
"""

from __future__ import annotations

import csv
import itertools
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import qlab

API = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"
RAW = qlab.ROOT / "data" / "cn_data_2026"
OUT = qlab.ROOT / "data" / "cn_fundamentals_2026"
CACHE = qlab.ROOT / "scratch" / "a-share-policy-search" / "delisted_parts"
FIRST, LAST = "2005-01-01", "2023-06-09"


def query(sql: str) -> list[dict]:
    url = f"{API}?{urllib.parse.urlencode({'q': sql})}"
    request = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                answer = json.load(r)
            if answer["query_execution_status"] == "Success":
                return answer["rows"]
        except OSError:
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"no answer: {sql[:90]}")


def fetch(job: tuple[str, str]) -> str:
    name, sql = job
    path = CACHE / f"{name}.json"
    if not path.exists():
        path.write_text(json.dumps(query(sql)), encoding="utf-8", newline="\n")
    return name


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    cal = (RAW / "calendars" / "day.txt").read_text(encoding="utf-8").split()
    end = cal[-1]
    cal = [d for d in cal if FIRST <= d <= LAST]
    month_ends = [a for a, b in itertools.pairwise(cal) if a[:7] != b[:7]] + [cal[-1]]
    lines = (RAW / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
    dead = [
        s
        for s, _, last in (x.split("\t") for x in lines)
        if FIRST <= last < end and (s.startswith(("SH6", "SZ00", "SZ30")))
    ]
    parts = [dead[i : i + 110] for i in range(0, len(dead), 110)]
    table = "FROM bao_a_stock_eod_info WHERE tradedate"
    quarter_ends = [d for d in month_ends if d[5:7] in ("03", "06", "09", "12")]
    jobs = []
    for d in [d for d in quarter_ends if d[5:7] in ("06", "12")]:
        for k, part in enumerate(parts):
            names = ",".join(f"'{s}'" for s in part)
            sql = f"SELECT symbol, turn, volume {table}='{d}' AND symbol IN ({names})"
            jobs.append((f"turn-{d}-{k}", sql))
    jobs += [(f"st-{d}", f"SELECT symbol {table}='{d}' AND is_st=1") for d in quarter_ends]
    print(len(dead), "delisted stocks,", len(jobs), "requests", flush=True)
    start = time.time()
    with ThreadPoolExecutor(3) as pool:
        for n, _ in enumerate(pool.map(fetch, jobs), 1):
            if n % 50 == 0:
                print(n, f"{time.time() - start:.0f} s", flush=True)
    with (
        open(OUT / "delisted_turnover.csv", "w", encoding="utf-8", newline="\n") as f,
        open(OUT / "st_lists.csv", "w", encoding="utf-8", newline="\n") as g,
    ):
        turn, st = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        turn.writerow(["symbol", "date", "turn", "volume"])
        st.writerow(["date", "symbol"])
        for name, _ in jobs:
            rows = json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))
            if name.startswith("st-"):
                st.writerows([name[3:], r["symbol"]] for r in rows)
            else:
                turn.writerows([r["symbol"], name[5:15], r["turn"], r["volume"]] for r in rows)
    print("done", flush=True)


if __name__ == "__main__":
    main()
