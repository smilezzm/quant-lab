"""Paper trading by itself. cron starts this every two hours on the GPU server.

    python paper_auto.py

Each time: is there a new price release? If so, fetch it. Save the finished day's quotes. If the main
source still lacks a day at 05:00 the next morning, use the saved prices instead, so that the list is
ready before the market opens. Then find an idle GPU and run paper.py, and email the day's result and
the next orders. After Saturday noon in China: send the weekly report. If the accounts stay behind for a day: send one message about it. Most runs
find nothing to do and end within seconds.
"""

from __future__ import annotations

import os

os.environ["POLICY_LIVE"] = "1"  # before importing common

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

from backup_days import closed_days, fill, release_end
from common import DAYS, RAW, RESULTS
from live_data import get_release, latest_tag, living_stocks, snapshot
from paper_mail import daily, message, send

OUT = RESULTS / "paper"
STATE = OUT / "auto.json"
CHINA = timezone(timedelta(hours=8))
TRIES = 3  # per price release
PATIENCE = 24  # hours without a working update before a message is sent
BACKUP_HOUR = 5  # in China, the morning after: stop waiting for the main source


def say(*words) -> None:
    print(datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), *words, flush=True)


def idle_gpu() -> str | None:
    """The server is shared: take a GPU only if nobody is using it."""
    ask = "--query-gpu=index,memory.used,utilization.gpu"
    out = subprocess.run(
        ["nvidia-smi", ask, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=60,
    )  # fmt: skip
    rows = [[int(x) for x in line.split(",")] for line in out.stdout.strip().splitlines()]
    free = [i for i, memory, busy in rows if memory < 500 and busy < 5]
    return str(free[-1]) if free else None


def attempt(what: str, step, *args):
    """Run one step; if it fails, say so and go on with what there is."""
    try:
        return step(*args)
    except (Exception, SystemExit) as e:  # noqa: BLE001 (every step has a fallback)
        say(f"{what}: {type(e).__name__}: {e}")
        return None


def after(day: str, hour: float) -> bool:
    """Is it past this hour in China on the day after `day`?"""
    start = datetime.fromisoformat(day).replace(tzinfo=CHINA)
    return datetime.now(CHINA) >= start + timedelta(days=1, hours=hour)


def update(state: dict) -> None:
    note, mark = OUT / "status.json", RAW / "release.txt"
    status = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    tag = attempt("main source", latest_tag)
    if tag and tag != status.get("release"):
        attempt("main source", get_release, tag)  # continues an unfinished download
    if not mark.exists():
        raise SystemExit("no prices yet")
    tag = mark.read_text(encoding="utf-8").strip()
    if saved := attempt("no snapshot", snapshot):
        say("snapshot", saved)
    calendar = attempt("no trading calendar", closed_days, release_end())
    missing = calendar or []
    hurry = os.environ.get("POLICY_HURRY") == "1"
    days = [d for d in missing if hurry or after(d, BACKUP_HOUR)]
    if days:
        attempt("backup", fill, days, living_stocks())
        while days and not all((DAYS / f"{d}.csv").exists() for d in days):
            days.pop()
    until = days[-1] if days else release_end()
    if tag != status.get("release") or until > status.get("prices_to", ""):
        calculate(state, tag, until, days)
        status = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    newest = missing[-1] if missing else release_end()
    if calendar is None:  # we cannot tell whether prices are missing, so do not call it fine
        state.setdefault("behind_since", datetime.now(UTC).isoformat())
        state.setdefault("why", "the quote service with the trading calendar does not answer")
    elif status.get("prices_to", "") >= newest or not after(newest, 9.5):
        for key in ("behind_since", "told"):
            state.pop(key, None)
    else:
        state.setdefault("behind_since", datetime.now(UTC).isoformat())
        state.setdefault("why", "neither the main source nor the backup has the newest prices")


def calculate(state: dict, tag: str, until: str, days: list[str]) -> None:
    job = f"{tag} to {until}"
    tries = state["tries"] if state.get("tried") == job else 0
    if tries >= TRIES:
        return  # wait for newer prices
    gpu = idle_gpu()
    if gpu is None:
        state["why"] = "all GPUs were in use"
        say("no idle GPU, trying again later")
        return
    state |= {"tried": job, "tries": tries + 1, "why": "the calculation took over an hour"}
    env = os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu}
    env |= {"POLICY_TAG": tag, "POLICY_DAYS": ",".join(days)}  # exactly what was checked here
    say("release", tag, "prices to", until, "on GPU", gpu)
    script = str(Path(__file__).with_name("paper.py"))
    run = subprocess.run(
        [sys.executable, script], check=False, env=env, capture_output=True, text=True, timeout=3600
    )
    tail = [x for x in (run.stdout + run.stderr).splitlines() if not x.startswith("features for")]
    print("\n".join(tail[-13:]), flush=True)
    if run.returncode:
        state["why"] = "\n".join(tail[-6:])
        say("failed, attempt", tries + 1)
    else:
        for key in ("tried", "tries", "why"):
            state.pop(key, None)


def daily_mail(state: dict) -> None:
    """Once for every new trading day; after a delay, one email covers all days since the last."""
    note = OUT / "status.json"
    until = json.loads(note.read_text(encoding="utf-8"))["prices_to"] if note.exists() else ""
    since = state.get("daily", "")
    if until > since and list(OUT.glob("weights-*.csv")) and send(daily(since)):
        state["daily"] = until
        say("sent the daily email for", until)


def mails(state: dict) -> None:
    attempt("daily email", daily_mail, state)
    since = state.get("behind_since")
    if since and state.get("told") != since:
        hours = (datetime.now(UTC) - datetime.fromisoformat(since)).total_seconds() / 3600
        m = EmailMessage()
        m["Subject"] = "Paper trading needs attention"
        m.set_content(
            f"For {hours:.0f} hours it has not been possible to bring the accounts up to date. They "
            f"are safe and catch up later.\n\nWhat went wrong last:\n{state['why']}\n\nThe log is "
            "quant-paper/auto.log on the server. If this does not go away, ask Claude to look at it.\n"
        )
        if hours > PATIENCE and send(m):
            state["told"] = since
            say("sent a message about the problem")
    now = datetime.now(CHINA)
    saturday = (now - timedelta(days=(now.weekday() - 5) % 7)).replace(hour=12, minute=0, second=0)
    if saturday > now:
        saturday -= timedelta(days=7)
    if state.setdefault("weekly", now.isoformat()) < saturday.isoformat() and send(message()):
        state["weekly"] = now.isoformat()
        say("sent the weekly report")


def main() -> None:
    import fcntl  # not on Windows; this script only runs on the server

    OUT.mkdir(parents=True, exist_ok=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT / "auto.lock", "w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say("the previous run is still working")
            return
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        for step in (update, mails):
            try:
                step(state)
            except (Exception, SystemExit) as e:  # noqa: BLE001 (the next run tries again)
                say(f"{step.__name__} stopped: {type(e).__name__}: {e}")
        part = STATE.with_suffix(".part")
        part.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
        part.replace(STATE)


if __name__ == "__main__":
    main()
