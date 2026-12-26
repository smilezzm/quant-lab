"""The paper trading emails: one for every trading day, and a summary every Saturday.

    python paper_mail.py show     # print the weekly report, send nothing
    python paper_mail.py daily    # print the newest daily email, send nothing
    python paper_mail.py setup    # ask for the mailbox and its app password, then send a first report
    python paper_mail.py report   # send the report now

`setup` is typed in by the mailbox owner. It writes ~/.config/quant-paper-mail.json, readable only by
them. The address and password are never printed, logged or put into this repository.
"""

from __future__ import annotations

import getpass
import html
import json
import os
import smtplib
import ssl
import sys
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd
from common import PAPER_START, RESULTS, SNAPSHOTS, STARTS

OUT = RESULTS / "paper"
SETTINGS = Path.home() / ".config" / "quant-paper-mail.json"
SERVER = "smtphz.qiye.163.com:994"  # the university's official server for student mailboxes
ACCOUNT = 1e7  # CNY, as in the simulator
SMALL = "small"  # round 5's account
SMALL_ACCOUNT = 1e5
NAMES = {
    "all round 3": "All market, steadier",
    "all old": "All market, bolder",
    "all round 4": "All market, round 4",
    "large old": "Large caps",
    "large round 3": "Large caps, new recipe (only for comparison)",
    SMALL: "Small account of 100,000 CNY",
}


def growth(x: pd.Series) -> float:
    return float((1 + x).prod() - 1)


def size_of(policy: pd.Series) -> pd.Series:
    """CNY in each row's account."""
    return (policy == SMALL).map({True: SMALL_ACCOUNT, False: ACCOUNT}).astype(float)


def newcomers(h: pd.DataFrame) -> list[str]:
    """A sentence about every account that was added later than the others."""
    out = []
    for key, day in STARTS.items():
        if key not in set(h["policy"]):
            out.append(f"{NAMES[key]} joins later: its first orders are for {day}.")
        elif day > h["date"].min():
            out.append(
                f"{NAMES[key]} started on {day}, later than the others. Compare its result since "
                "the start only with the benchmark next to it."
            )
    return out


def on_time(history: pd.DataFrame, before_start: str) -> tuple[int, int]:
    """How many lists existed before the market opened (09:30 in China = 01:30 UTC)?"""
    made = pd.read_csv(OUT / "lists.csv").set_index("date")["made_at"]
    dates = sorted(history["date"].unique())
    pairs = zip([before_start, *dates], dates, strict=False)
    ready = sum(prev in made.index and made[prev] < f"{day}T01:30:00Z" for prev, day in pairs)
    return ready, len(dates)


def company_names() -> dict[str, str]:
    saved = sorted(SNAPSHOTS.glob("*.csv"))
    if not saved:
        return {}
    return pd.read_csv(saved[-1], encoding="utf-8", index_col="stock")["name"].to_dict()


def orders() -> tuple[str, pd.DataFrame] | None:
    """(date, newest lists as a table for people: names, percentages, CNY and shares)"""
    path = max(OUT.glob("weights-*.csv"), default=None)
    if path is None:
        return None
    x, names = pd.read_csv(path), company_names()
    extra = path.with_name(path.name.replace("weights", "scores"))
    if extra.exists():
        x = x.merge(pd.read_csv(extra), on=["policy", "stock"], how="left")
    size = size_of(x["policy"])
    move = (x["target"] - x["now"]) * size
    least = 4000 * size / ACCOUNT  # smaller changes are not worth an order
    move = move.where((move.abs() > least) | (x["target"] == 0), 0.0)
    out = pd.DataFrame({"account": x["policy"].map(NAMES), "stock": x["stock"]})
    out["name"] = x["stock"].map(names)
    if extra.exists():
        out["rank"], out["of"], out["score"] = (
            x["rank"].astype("Int64"),
            x["of"],
            x["score"].round(2),
        )
        out["move that day %"] = (x["move"] * 100).round(2)
    out["owned %"], out["wanted %"] = (x["now"] * 100).round(2), (x["target"] * 100).round(2)
    out["last price"] = x["close"]
    out["buy (+) or sell (-) CNY"] = move.round(-2)
    out["about shares"] = (move / x["close"] / 100).round() * 100
    return path.stem.removeprefix("weights-"), out


def report() -> tuple[str, list[str], pd.DataFrame | None, list[str]]:
    """(subject, opening lines, table, closing lines)"""
    status = json.loads((OUT / "status.json").read_text(encoding="utf-8"))
    until, notes = status["prices_to"], []
    late = (datetime.now(UTC).date() - pd.Timestamp(until).date()).days
    if late > 4:
        notes.append(f"The newest prices are {late} days old: a holiday, or the source is late.")
    saved = sorted(SNAPSHOTS.glob("*.csv"))
    if not saved or (pd.Timestamp(until) - pd.Timestamp(saved[-1].stem)).days > 7:
        notes.append("Names and share counts have not been refreshed for over a week.")
    if status.get("backup_days"):
        notes.append(
            "The main price source is late. From the backup: " + ", ".join(status["backup_days"])
        )
    if (OUT / "backup.csv").exists():
        agree = pd.read_csv(OUT / "backup.csv").tail(20)
        bad = agree.loc[agree[["same_price", "same_value"]].min(axis=1) < 0.98, "date"]
        if len(bad):
            notes.append(
                "Backup and main prices disagreed on " + ", ".join(bad) + "; see backup.csv."
            )
    lists = []
    if newest := orders():
        lists = [
            f"The attached list, from prices up to {newest[0]}, shows what each account wants to own."
        ]
    if not (OUT / "history.csv").exists():
        head = [f"Paper trading is ready. The first pretend orders are for {PAPER_START}."]
        head.append(f"Prices are in up to {until}, so there are no results yet.")
        return f"Paper trading: ready, first orders {PAPER_START}", head, None, lists + notes

    h = pd.read_csv(OUT / "history.csv")
    n = h["date"].nunique()
    week = h["date"] >= str((pd.Timestamp(until) - pd.Timedelta(days=6)).date())
    rows, clear = [], []
    for key, name in NAMES.items():
        x, w = h[h["policy"] == key], h[(h["policy"] == key) & week]
        if x.empty:  # not started yet
            continue
        nav = np.r_[1.0, (1 + x["ret"]).cumprod()]
        gap = x["ret"] - x["bench"]
        rows.append(
            {
                "Account": name,
                "This week": growth(w["ret"]),
                "Benchmark this week": growth(w["bench"]),
                "Since start": growth(x["ret"]),
                "Benchmark since start": growth(x["bench"]),
                "Worst fall": float((nav / np.maximum.accumulate(nav) - 1).min()),
                "Stocks": int(x["held"].iloc[-1]),
            }
        )
        if len(x) >= 60 and abs(gap.mean() / gap.std() * len(x) ** 0.5) > 2:
            clear.append(name)
    table = pd.DataFrame(rows).set_index("Account")
    tiny = NAMES[SMALL] in table.index
    what = f"{len(rows) - tiny} pretend accounts of 10 million CNY each"
    what += " and one of 100,000 CNY" if tiny else ""
    head = [f"{what}, {n} trading days, prices up to {until}."]
    head += newcomers(h)
    if clear:
        head.append(
            "Difference from the benchmark that luck alone rarely explains: " + "; ".join(clear)
        )
    else:
        head.append("It is too early to tell skill from luck. Expect a year or more.")
    ready, total = on_time(h, status["before_start"])
    lists.append(f"Lists ready before the market opened: {ready} of {total} days.")
    first = pd.read_csv(OUT / "ledger.csv")
    both = first.merge(h, on=["date", "policy"], suffixes=("_first", ""))
    drift = both.groupby("policy")[["ret_first", "ret"]].agg(growth)
    if (drift["ret"] - drift["ret_first"]).abs().max() > 0.002:
        notes.append(
            "Corrected prices changed past results by more than 0.2 points; see ledger.csv."
        )
    best = table["Since start"].loc["All market, steadier"]
    subject = f"Paper trading to {until}: steadier {best:+.1%}, "
    subject += f"average stock {table['Benchmark since start'].iloc[0]:+.1%}"
    return subject, head, table, lists + notes


def trades(dates: list[str]) -> pd.DataFrame:
    """What the accounts bought and sold on these days, as a table for people."""
    files = [f for f in (OUT / f"trades-{d}.csv" for d in dates) if f.exists()]
    names = ["policy", "date", "stock", "value", "price", "close"]
    x = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(columns=names)
    out = pd.DataFrame({"date": x["date"], "account": x["policy"].map(NAMES), "stock": x["stock"]})
    out["name"] = x["stock"].map(company_names())
    money = x["value"].astype(float) * size_of(x["policy"])
    out["bought (+) or sold (-) CNY"] = money.round(0)
    out["about shares"] = (money / x["price"].astype(float)).round(0)
    out["price used"], out["closing price"] = x["price"].astype(float).round(3), x["close"]
    return out


def attach(m: EmailMessage, table: pd.DataFrame, name: str) -> None:
    data = table.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")  # for Excel
    m.add_attachment(
        data, maintype="text", subtype="csv", params={"charset": "utf-8"}, filename=name
    )


def html_table(x: pd.DataFrame) -> str:
    page = x.to_html(index=False, border=0, na_rep="")
    page = page.replace("<th>", '<th style="text-align:left;padding:4px 14px 4px 0">')
    return page.replace("<td>", '<td style="padding:4px 14px 4px 0">')


def daily(since: str = "") -> EmailMessage:
    """Results after the day `since`, the trades of those days, and the next orders."""
    status = json.loads((OUT / "status.json").read_text(encoding="utf-8"))
    parts = []  # (heading, sentences, table)
    listed, book = orders()
    files = [(book, f"orders-after-{listed}.csv")]
    path = OUT / "history.csv"
    h = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date"])
    dates = sorted(h.loc[h["date"] > since, "date"].unique())
    m, act = EmailMessage(), "buy (+) or sell (-) CNY"
    if dates:
        when = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
        rows, did, done = [], [], trades(dates)
        for key, name in NAMES.items():
            x = h[h["policy"] == key]
            new = x[x["date"].isin(dates)]
            if new.empty:  # not started yet
                continue
            row = {"Account": name, "Result": new["ret"], "Benchmark": new["bench"]}
            row |= {"Since start": x["ret"], "Benchmark since start": x["bench"]}
            rows.append({k: v if k == "Account" else f"{growth(v):+.2%}" for k, v in row.items()})
            money = done.loc[done["account"] == name, "bought (+) or sold (-) CNY"]
            buy, sell = money[money > 0], money[money < 0]
            did.append(
                f"{name}: bought {len(buy)} stocks for {buy.sum():,.0f} CNY, "
                f"sold {len(sell)} for {abs(sell.sum()):,.0f} CNY."
            )
        parts.append((f"Results for {when}", [], pd.DataFrame(rows)))
        if late := newcomers(h):
            parts.append(("", late, None))
        parts.append(("What the accounts did", did, None))
        a, b = (rows[0][k] for k in ("Result", "Benchmark"))
        m["Subject"] = f"Paper trading {when}: steadier {a}, average stock {b}"
        files.append((done, f"trades-{dates[-1]}.csv"))
    else:
        m["Subject"] = f"Paper trading: first orders, for {PAPER_START}"
    first = f" ({PAPER_START}, the first one)" if not len(h) else ""
    parts.append(
        (f"Orders for the next trading day{first}", [f"Made from prices up to {listed}."], None)
    )
    for name in NAMES.values():
        if name not in set(book["account"]):  # not started yet
            continue
        x = book[(book["account"] == name) & (book[act] != 0)]
        x = (
            x.sort_values("rank", kind="stable") if "rank" in x else x
        )  # equal sizes: best rank first
        show = 40 if name == NAMES[SMALL] else 5  # all orders of the small account
        big = x.reindex(x[act].abs().sort_values(ascending=False, kind="stable").index[:show])
        cols = [c for c in ("stock", "name", "rank", "last price", act) if c in big]
        line = f"{name}: buy {(x[act] > 0).sum()}, sell {(x[act] < 0).sum()} stocks."
        line += " The largest orders:" if len(x) > show else ""
        shown = None
        if len(x):
            shown = big[cols].assign(**{act: big[act].map("{:+,.0f}".format)})
            if "rank" in shown:
                shown["rank"] = shown["rank"].astype(object).where(shown["rank"].notna(), "-")
        parts.append(("", [line], shown))
    notes = []
    made = pd.read_csv(OUT / "lists.csv").set_index("date")["made_at"].get(listed, "")
    if made > f"{np.busday_offset(listed, 1)}T01:30:00Z":
        notes.append(
            "This list may have come too late for the market opening. If so, it counts as late."
        )
    if status.get("backup_days"):
        notes.append("Prices from the backup source: " + ", ".join(status["backup_days"]) + ".")
    notes.append(
        "Single days are mostly luck. The attached tables hold every order, score and price."
    )
    if "rank" in book:
        notes.append(
            "Rank 1 is the best score that day. The very best scores are capped, so some stocks "
            "share it. No rank means excluded, for example an ST stock. "
            "The steadier, the round 4 and the new large-cap account also weigh risk and trading "
            "cost, so they do not simply buy the best ranks."
        )
    if NAMES[SMALL] in set(book["account"]):
        notes.append(
            "The small account decides only on every fifth trading day, so most days have no orders. "
            "It buys main board stocks in whole lots of 100 shares. Its ranks count only those stocks "
            "and have no ties. If a stock cannot be bought, it takes the next one in its ranking."
        )
    notes.append("Simulation only. No real money, not advice on what to buy.")
    parts.append(("", notes, None))
    text = page = ""
    for head, lines, table in parts:
        text += f"\n{head.upper()}\n" if head else "\n"
        page += f"<h3>{html.escape(head)}</h3>" if head else ""
        text += "".join(x + "\n" for x in lines)
        page += "".join(f"<p>{html.escape(x)}</p>" for x in lines)
        if table is not None:
            text += table.to_string(index=False) + "\n"
            page += html_table(table)
    m.set_content(text.lstrip("\n"))
    m.add_alternative(f'<div style="font-family:sans-serif">{page}</div>', subtype="html")
    for table, name in files:
        attach(m, table, name)
    return m


def message() -> EmailMessage:
    subject, head, table, foot = report()
    foot = [*foot, "Simulation only. No real money, not advice on what to buy."]
    m = EmailMessage()
    m["Subject"] = subject
    text, page = "\n".join(head) + "\n\n", "".join(f"<p>{html.escape(x)}</p>" for x in head)
    if table is not None:
        for name, r in table.iterrows():
            text += f"{name}\n"
            text += f"  this week    {r.iloc[0]:+.2%}   benchmark {r.iloc[1]:+.2%}\n"
            text += f"  since start  {r.iloc[2]:+.2%}   benchmark {r.iloc[3]:+.2%}\n"
            text += f"  worst fall   {r.iloc[4]:.1%}   stocks {r.iloc[5]:.0f}\n\n"
        show = {c: "{:+.2%}".format for c in table.columns[:4]} | {"Worst fall": "{:.1%}".format}
        page += table.reset_index().to_html(index=False, border=0, formatters=show)
        page = page.replace("<th>", '<th style="text-align:left;padding:4px 14px 4px 0">')
        page = page.replace("<td>", '<td style="padding:4px 14px 4px 0">')
        what = "Large caps are compared with the CSI300 index, all market with the average stock"
        if NAMES[SMALL] in table.index:
            what += ", the small account with the average main board stock"
        text += f"{what}.\n"
        page += f"<p>{what}.</p>"
    m.set_content(text + "\n".join(foot) + "\n")
    page += "".join(f"<p>{html.escape(x)}</p>" for x in foot)
    m.add_alternative(f'<div style="font-family:sans-serif">{page}</div>', subtype="html")
    if newest := orders():
        attach(m, newest[1], f"lists-{newest[0]}.csv")
    return m


def connect(s: dict) -> smtplib.SMTP_SSL:
    """Signed in to the mail server over a checked, encrypted line."""
    safe = ssl.create_default_context()
    server = smtplib.SMTP_SSL(s["host"], s["port"], timeout=30, context=safe)
    try:
        server.login(s["user"], s["password"])
    except smtplib.SMTPException:
        server.close()
        raise
    return server


def send(m: EmailMessage) -> bool:
    """False if no mailbox is connected yet."""
    if not SETTINGS.exists():
        return False
    s = json.loads(SETTINGS.read_text(encoding="utf-8"))
    m["From"], m["To"] = s["user"], s["to"]
    with connect(s) as server:
        server.send_message(m)
    return True


def setup() -> None:
    print("Connect the mailbox that sends the reports. They go to the same address.")
    print("Use an app password made in the mailbox settings, not your normal password.\n")
    user = input("Email address: ").strip()
    host = input(f"Mail server, Enter for {SERVER}: ").strip() or SERVER
    word = getpass.getpass("App password (stays invisible): ").strip()
    name, _, port = host.partition(":")
    s = {"host": name, "port": int(port or 465), "user": user, "to": user, "password": word}
    try:
        with connect(s):
            pass
    except smtplib.SMTPAuthenticationError:
        raise SystemExit("The mail server did not accept this. Nothing was saved.") from None
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.unlink(missing_ok=True)
    private = os.open(SETTINGS, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(private, "w", encoding="utf-8") as f:
        json.dump(s, f)
    send(message())
    print("Connected. A first report is on its way to you.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "show"
    if what == "setup":
        setup()
    elif what == "report":
        print("sent" if send(message()) else "no mailbox connected yet: run setup")
    else:
        m = daily() if what == "daily" else message()
        print("Subject:", m["Subject"], "\n")
        print(m.get_body(("plain",)).get_content())
