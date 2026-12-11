"""Datasets: verify a machine's local copy against datasets.json, or record a new dataset.

Data never goes into git. datasets.json (tracked) says, for each dataset, how to get it, which
upstream version was used, and a content fingerprint, so both PCs can confirm they hold the
same bytes before comparing results.

    uv run python tools/data.py verify            # all datasets (default command)
    uv run python tools/data.py verify cn_data
    uv run python tools/data.py source cn_data    # has the upstream file changed since recorded?
    uv run python tools/data.py record my_data --path data/my_data --get "<command or script>" \\
        --description "..." [--source URL]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date

import qlab
from log_runs import machine_label  # same machine labels as the run log


def save(manifest: dict) -> None:
    with open(qlab.DATASETS_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def head(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "quant-lab"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return {
            "etag": r.headers.get("ETag"),
            "last_modified": r.headers.get("Last-Modified"),
            "size": int(r.headers.get("Content-Length") or 0),
        }


def cmd_verify(names: list[str]) -> int:
    manifest = qlab.load_datasets()
    bad = 0
    for name in names or list(manifest):
        ds = manifest.get(name)
        if ds is None:
            print(f"{name}: not in datasets.json")
            bad += 1
            continue
        path = qlab.ROOT / ds["path"]
        if not path.exists():
            print(f"MISSING  {name}: {ds['path']} not on this machine. Get it with:\n  {ds['get']}")
            bad += 1
            continue
        fp = qlab.fingerprint(path)
        want = ds["fingerprint"]
        if fp["sha256"] == want["sha256"]:
            print(f"OK       {name}: matches the recorded fingerprint ({fp['files']} files)")
        else:
            bad += 1
            print(
                f"MISMATCH {name}: local data differs from datasets.json (recorded on "
                f"{ds.get('recorded_on')} {ds.get('recorded')})."
            )
            for k in ("files", "bytes", "calendar", "trading_days", "instruments_all"):
                if fp.get(k) != want.get(k):
                    print(f"         {k}: recorded {want.get(k)}  local {fp.get(k)}")
            print(
                "         Results from this machine are not comparable with the other PC's.\n"
                "         See CLAUDE.md > Two-PC playbook > 'Data differs between machines'."
            )
    return 1 if bad else 0


def cmd_source(name: str) -> int:
    ds = qlab.load_datasets()[name]
    if not ds.get("source"):
        print(f"{name}: no upstream URL recorded (built by: {ds['get']})")
        return 0
    now = head(ds["source"])
    rec = ds.get("source_version", {})
    same = now.get("etag") == rec.get("etag") and now.get("size") == rec.get("size")
    print(f"{name}: upstream {'UNCHANGED' if same else 'CHANGED'} since {ds.get('recorded')}")
    print(f"  recorded: {rec}\n  now:      {now}")
    return 0 if same else 1


def cmd_record(a) -> int:
    manifest = qlab.load_datasets()
    qlab.check_slug(a.name.replace("_", "-"))
    path = qlab.ROOT / a.path
    if not path.exists():
        print(f"{a.path} does not exist", file=sys.stderr)
        return 1
    if not path.resolve().is_relative_to((qlab.ROOT / "data").resolve()):
        print("datasets must live under data/ (gitignored)", file=sys.stderr)
        return 1
    entry = manifest.get(a.name, {})
    entry.update(
        {
            "path": path.relative_to(qlab.ROOT).as_posix(),
            "description": a.description or entry.get("description", ""),
            "get": a.get or entry.get("get", ""),
            "source": a.source or entry.get("source"),
            "recorded": date.today().isoformat(),
            "recorded_on": machine_label(),
            "fingerprint": qlab.fingerprint(path),
        }
    )
    if entry.get("source"):
        try:
            entry["source_version"] = head(entry["source"])
        except OSError as e:
            print(f"warning: could not query {entry['source']}: {e}")
    if not entry["get"]:
        print("--get is required: how does the other PC obtain this dataset?", file=sys.stderr)
        return 1
    manifest[a.name] = entry
    save(dict(sorted(manifest.items())))
    print(
        f"recorded {a.name}: {entry['fingerprint']['sha256'][:16]}… "
        f"({entry['fingerprint']['files']} files). Commit datasets.json."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")
    v = sub.add_parser("verify")
    v.add_argument("names", nargs="*")
    s = sub.add_parser("source")
    s.add_argument("name")
    r = sub.add_parser("record")
    r.add_argument("name", help="snake_case or kebab-case id, e.g. cn_data")
    r.add_argument("--path", required=True)
    r.add_argument("--get", help="exact command or committed script that recreates the data")
    r.add_argument("--description")
    r.add_argument("--source", help="upstream URL, if downloaded")
    a = ap.parse_args()
    if a.cmd == "source":
        return cmd_source(a.name)
    if a.cmd == "record":
        return cmd_record(a)
    return cmd_verify(getattr(a, "names", []))


if __name__ == "__main__":
    sys.exit(main())
