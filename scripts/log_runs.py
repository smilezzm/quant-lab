"""Export Qlib/MLflow runs into the git-tracked experiment log and rebuild the dashboard.

Why: MLflow's store (mlruns.db + mlruns/) is per-machine, binary, holds absolute paths and
MBs of pickles, so it is NOT committed. This script copies the small, useful part of each
run into text files that git can carry between the Mac and the Windows PC:

    experiments/runs/<date>_<config>_<id8>.json   metrics, params, config summary, notes
    experiments/runs/<date>_<config>_<id8>.csv    daily backtest returns + daily IC
    experiments/README.md                         generated dashboard (GitHub renders it)
    experiments/equity_curves.png                 generated chart
    experiments/dashboard.html                    generated interactive dashboard

Usage (from the project root):
    uv run python scripts/log_runs.py                  # export new local runs + rebuild dashboard
    uv run python scripts/log_runs.py --note "why"     # same, attach a note to newly exported runs
    uv run python scripts/log_runs.py --dashboard-only # rebuild dashboard from committed JSON only
                                                       # (use after git pull / merge conflicts)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
RUNS_DIR = EXP_DIR / "runs"
MLFLOW_DB = ROOT / "mlruns.db"
TRAINING_CURVE_METRICS = ("l2.train", "l2.valid", "loss.train", "loss.valid")
CHART_MAX_RUNS = 8  # categorical palette has 8 fixed slots; older runs stay in the table
# Categorical palette (fixed order, colorblind-validated): blue, orange, aqua, yellow,
# magenta, green, violet, red.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def machine_label() -> str:
    """Short, non-identifying label for the PC that produced a run (override: QLAB_MACHINE)."""
    if os.environ.get("QLAB_MACHINE"):
        return os.environ["QLAB_MACHINE"]
    return {"Darwin": "mac", "Windows": "windows", "Linux": "linux"}.get(
        platform.system(), platform.system().lower()
    )


def git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or None
    except OSError:
        return None


def write_text(path: Path, text: str) -> None:
    """UTF-8 + LF everywhere, so files are byte-identical on Mac and Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# --------------------------------------------------------------------------- export


def config_summary(cfg: dict) -> dict:
    """The parts of a qrun config that define the experiment (not the full 100+ KB dump)."""
    task = cfg.get("task", {})
    ds = task.get("dataset", {}).get("kwargs", {})
    handler = ds.get("handler", {})
    port = {}
    for rec in task.get("record", []):
        if rec.get("class") == "PortAnaRecord":
            port = rec.get("kwargs", {}).get("config", {})
    return {
        "market": cfg.get("market"),
        "benchmark": cfg.get("benchmark"),
        "model": task.get("model"),
        "handler": {"class": handler.get("class"), "kwargs": handler.get("kwargs")},
        "segments": ds.get("segments"),
        "strategy": port.get("strategy"),
        "backtest": port.get("backtest"),
    }


def build_curve(art: Path):
    """Daily backtest report + daily IC -> one small DataFrame, or None if not a backtest run."""
    import pandas as pd

    report_f = art / "portfolio_analysis" / "report_normal_1day.pkl"
    cols = {}
    if report_f.exists():
        r = pd.read_pickle(report_f)
        cols["return"] = r["return"]
        cols["bench"] = r["bench"]
        cols["cost"] = r["cost"]
        cols["turnover"] = r["turnover"]
        # Qlib's own convention: excess return is additive (sum), not compounded.
        cols["cum_excess_no_cost"] = (r["return"] - r["bench"]).cumsum()
        cols["cum_excess_with_cost"] = (r["return"] - r["bench"] - r["cost"]).cumsum()
    for name, fname in (("ic", "ic.pkl"), ("rank_ic", "ric.pkl")):
        f = art / "sig_analysis" / fname
        if f.exists():
            cols[name] = pd.read_pickle(f)
    if not cols:
        return None
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).date
    df.index.name = "date"
    return df.round(6)


def export_runs(note: str | None, force: bool) -> list[Path]:
    if not MLFLOW_DB.exists():
        print("No local mlruns.db yet: nothing to export.")
        return []
    from mlflow.artifacts import download_artifacts
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{MLFLOW_DB.as_posix()}"
    client = MlflowClient(tracking_uri=uri)
    written: list[Path] = []
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    for exp in client.search_experiments():
        for run in client.search_runs(
            [exp.experiment_id], filter_string="attributes.status = 'FINISHED'"
        ):
            run_id = run.info.run_id
            existing = sorted(RUNS_DIR.glob(f"*_{run_id[:8]}.json"))
            old = {}
            if existing:
                if not force:
                    continue
                old = json.loads(existing[0].read_text(encoding="utf-8"))

            params = dict(run.data.params)
            argv = params.pop("cmd-sys.argv", "")
            yaml_arg = next((a for a in argv.split() if a.endswith((".yaml", ".yml"))), None)
            config_name = Path(yaml_arg).stem if yaml_arg else exp.name
            config_path = None
            if yaml_arg:
                p = Path(yaml_arg)
                try:
                    config_path = (
                        (p if p.is_absolute() else ROOT / p).resolve().relative_to(ROOT).as_posix()
                    )
                except ValueError:
                    config_path = p.name

            with tempfile.TemporaryDirectory() as tmp:
                art = Path(download_artifacts(run_id=run_id, dst_path=tmp, tracking_uri=uri))
                summary = None
                if (art / "config").exists():
                    with open(art / "config", "rb") as f:
                        summary = config_summary(pickle.load(f))  # our own Qlib run artifact
                curve = build_curve(art)

            started = datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC)
            date = started.astimezone().strftime("%Y-%m-%d")
            stem = f"{date}_{config_name}_{run_id[:8]}"
            metrics = {
                k: round(v, 6)
                for k, v in sorted(run.data.metrics.items())
                if k not in TRAINING_CURVE_METRICS
            }
            record = {
                "id": run_id[:8],
                "run_id": run_id,
                "date": date,
                "started_utc": started.isoformat(timespec="seconds"),
                "duration_s": round((run.info.end_time - run.info.start_time) / 1000)
                if run.info.end_time
                else None,
                "machine": old.get("machine") or machine_label(),
                "config": config_name,
                "config_path": config_path,
                "experiment": exp.name,
                "git_head_at_export": old.get("git_head_at_export") or git_head(),
                "notes": old.get("notes") or note or "",
                "metrics": metrics,
                "params": {k: v for k, v in sorted(params.items()) if len(v) <= 200},
                "config_summary": summary,
                "curve_file": f"{stem}.csv" if curve is not None else None,
            }
            for f in existing:  # --force: replace old files (name may change)
                f.unlink()
                f.with_suffix(".csv").unlink(missing_ok=True)
            write_text(RUNS_DIR / f"{stem}.json", json.dumps(record, indent=2, default=str) + "\n")
            if curve is not None:
                write_text(RUNS_DIR / f"{stem}.csv", curve.to_csv(lineterminator="\n"))
            written.append(RUNS_DIR / f"{stem}.json")
            print(f"exported {stem}")
    return written


# --------------------------------------------------------------------------- dashboard


def load_records() -> list[dict]:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS_DIR.glob("*.json")]
    return sorted(recs, key=lambda r: (r["started_utc"], r["id"]))


def fmt(v, kind="num"):
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    return f"{v:.3f}"


def model_name(r: dict) -> str:
    m = (r.get("config_summary") or {}).get("model") or {}
    return m.get("class") or r.get("params", {}).get("model.class") or "?"


def handler_name(r: dict) -> str:
    h = (r.get("config_summary") or {}).get("handler") or {}
    return h.get("class") or r.get("params", {}).get("dataset.kwargs.handler.class") or "?"


TABLE_COLS = [
    ("IC", "IC", "num"),
    ("Rank IC", "Rank IC", "num"),
    ("ICIR", "ICIR", "num"),
    ("Rank ICIR", "Rank ICIR", "num"),
    ("Excess ann. (cost)", "1day.excess_return_with_cost.annualized_return", "pct"),
    ("IR (cost)", "1day.excess_return_with_cost.information_ratio", "num"),
    ("Max DD (cost)", "1day.excess_return_with_cost.max_drawdown", "pct"),
]


def chart_runs(recs: list[dict]) -> list[tuple[dict, str, object]]:
    """Latest runs that have a curve, oldest first, each with a fixed palette slot."""
    import pandas as pd

    with_curve = [r for r in recs if r.get("curve_file") and (RUNS_DIR / r["curve_file"]).exists()]
    shown = with_curve[-CHART_MAX_RUNS:]
    out = []
    for i, r in enumerate(shown):
        df = pd.read_csv(RUNS_DIR / r["curve_file"], index_col="date", parse_dates=["date"])
        if "cum_excess_with_cost" in df:
            out.append((r, PALETTE[i], df))
    return out


def label(r: dict) -> str:
    return f"{r['config']} · {r['id']}"


def build_png(series) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not series:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for r, color, df in series:
        ax.plot(df.index, df["cum_excess_with_cost"] * 100, color=color, lw=1.4, label=label(r))
    ax.axhline(0, color="#999999", lw=1)
    ax.set_title(
        "Cumulative excess return vs benchmark, after costs (%)",
        loc="left",
        fontsize=11,
        color="#191919",
    )
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.tick_params(colors="#666666", labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    else:  # one series: direct label instead of a legend
        r, _, df = series[0]
        ax.annotate(
            label(r),
            (df.index[-1], df["cum_excess_with_cost"].iloc[-1] * 100),
            xytext=(-4, 8),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color="#191919",
        )
    fig.tight_layout()
    fig.savefig(EXP_DIR / "equity_curves.png", metadata={"Software": None})
    plt.close(fig)
    return True


def build_markdown(recs: list[dict], has_png: bool) -> None:
    lines = [
        "# Experiment dashboard",
        "",
        "<!-- GENERATED by scripts/log_runs.py. Do not edit by hand: edit notes in runs/*.json, then",
        "     run `uv run python scripts/log_runs.py --dashboard-only`. -->",
        "",
        f"{len(recs)} run(s) logged, newest first. Each row links to the full record in `runs/`.",
        "Interactive version: open `experiments/dashboard.html` in a browser.",
        "Progress notes and next steps live in [`../JOURNAL.md`](../JOURNAL.md).",
        "",
    ]
    if has_png:
        lines += ["![Cumulative excess return after costs](equity_curves.png)", ""]
    head = (
        ["Date", "Machine", "Config", "Model / features"] + [c[0] for c in TABLE_COLS] + ["Notes"]
    )
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in reversed(recs):
        m = r.get("metrics", {})
        cells = [
            r["date"],
            r.get("machine", "?"),
            f"[{r['config']}](runs/{r['date']}_{r['config']}_{r['id']}.json)",
            f"{model_name(r)} / {handler_name(r)}",
        ] + [fmt(m.get(key), kind) for _, key, kind in TABLE_COLS]
        cells.append((r.get("notes") or "").replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    if not recs:
        lines.append("| – | – | – | – |" + " – |" * len(TABLE_COLS) + " no runs yet |")
    lines += [
        "",
        (
            "**Reading the columns.** IC = daily correlation between predicted and next-period returns "
            "(Rank IC uses ranks); ICIR = mean IC / std IC. Excess = portfolio minus benchmark return, "
            "annualized; IR = excess return / its volatility; Max DD = worst peak-to-trough of the "
            'cumulative excess return. "(cost)" = after transaction costs.'
        ),
        "",
    ]
    write_text(EXP_DIR / "README.md", "\n".join(lines))


def build_html(recs: list[dict], series) -> None:
    import html

    import plotly.graph_objects as go

    fig = go.Figure()
    for r, color, df in series:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["cum_excess_with_cost"] * 100,
                name=label(r),
                mode="lines",
                line={"color": color, "width": 2},
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f}%<extra>"
                + html.escape(label(r))
                + "</extra>",
            )
        )
    fig.add_hline(y=0, line={"color": "#999999", "width": 1})
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin={"l": 50, "r": 20, "t": 30, "b": 40},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
        yaxis={"title": "% (additive)", "gridcolor": "#e5e5e5"},
        xaxis={"showgrid": False},
    )
    chart = "<p>No backtest curves yet.</p>"
    png = EXP_DIR / "equity_curves.png"
    if series:
        # Interactive chart needs plotly.js from a CDN (bundling it would add ~4.7 MB to git).
        # Offline, fall back to the embedded static PNG so the page still shows the curves.
        b64 = base64.b64encode(png.read_bytes()).decode() if png.exists() else ""
        chart = (
            '<div id="interactive">'
            + fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="curves")
            + "</div>"
            + f'\n<img id="static-chart" alt="Cumulative excess return after costs" '
            f'style="display:none;max-width:100%" src="data:image/png;base64,{b64}">\n'
            "<script>if (typeof Plotly === 'undefined') {"
            "document.getElementById('interactive').style.display = 'none';"
            "document.getElementById('static-chart').style.display = 'block';}</script>"
        )

    head = (
        ["Date", "Machine", "Config", "Model / features"] + [c[0] for c in TABLE_COLS] + ["Notes"]
    )
    rows = []
    for r in reversed(recs):
        m = r.get("metrics", {})
        cells = [
            r["date"],
            r.get("machine", "?"),
            r["config"] + f" · {r['id']}",
            f"{model_name(r)} / {handler_name(r)}",
        ]
        cells += [fmt(m.get(key), kind) for _, key, kind in TABLE_COLS] + [r.get("notes") or ""]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>quant-lab experiments</title>
<style>
  body {{ font: 14px/1.5 -apple-system, "Segoe UI", sans-serif; color: #191919; margin: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  p.sub {{ color: #666666; margin: 0 0 16px; }}
  table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 6px 10px; border-bottom: 1px solid #e5e5e5; text-align: left; }}
  th {{ color: #666666; font-weight: 600; }}
  tr:hover td {{ background: #f5f5f5; }}
  td:not(:last-child) {{ white-space: nowrap; }}
</style></head>
<body>
<h1>quant-lab experiments</h1>
<p class="sub">Generated by scripts/log_runs.py from experiments/runs/*.json · {len(recs)} run(s).
Chart: cumulative excess return vs benchmark after costs, latest {CHART_MAX_RUNS} backtests.</p>
{chart}
<table><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead>
<tbody>{"".join(rows)}</tbody></table>
</body></html>
"""
    write_text(EXP_DIR / "dashboard.html", page)


def build_dashboard() -> None:
    recs = load_records()
    series = chart_runs(recs)
    has_png = build_png(series)
    build_markdown(recs, has_png)
    build_html(recs, series)
    print(
        f"dashboard rebuilt: {len(recs)} run(s) -> experiments/README.md, dashboard.html"
        + (", equity_curves.png" if has_png else "")
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--note", help="note attached to runs exported in this call")
    ap.add_argument(
        "--force", action="store_true", help="re-export runs already logged (keeps notes)"
    )
    ap.add_argument("--dashboard-only", action="store_true", help="skip MLflow; rebuild from JSON")
    args = ap.parse_args()
    if not args.dashboard_only:
        export_runs(args.note, args.force)
    build_dashboard()


if __name__ == "__main__":
    sys.exit(main())
