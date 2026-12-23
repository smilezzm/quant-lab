"""Export Qlib/MLflow runs into the git-tracked experiment log and rebuild the dashboard.

Why: MLflow's store (mlruns.db + mlruns/) is per-machine, binary, holds absolute paths and
MBs of pickles, so it is NOT committed. This script copies the small, useful part of each
run into text files that git can carry between the Mac and the Windows PC:

    experiments/runs/<date>_<study>__<variant>_<id8>.json  metrics, params, config summary, notes
    experiments/runs/<date>_<study>__<variant>_<id8>.csv   daily backtest returns + daily IC
    experiments/README.md                                   generated dashboard, grouped by study
    experiments/charts/<study>.png                          generated chart per study
    experiments/dashboard.html                              generated interactive dashboard
                                                            (LOCAL ONLY, gitignored: rebuild after a
                                                            pull with --dashboard-only)

How a run is filed (study / variant):
    1. qrun config at studies/<study>/configs/<variant>.yaml  -> from the path
    2. otherwise MLflow experiment = study, recorder name = variant (notebooks: qlab.init +
       R.start(experiment_name=<study>, recorder_name=<variant>))
    3. otherwise study "unsorted": fix it by moving the work into a study.

Usage (from the project root):
    uv run python tools/log_runs.py                  # export new local runs + rebuild dashboard
    uv run python tools/log_runs.py --note "why"     # same, attach a note to newly exported runs
    uv run python tools/log_runs.py --dashboard-only # rebuild from committed JSON only
                                                     # (after git pull / merge conflicts)
"""

from __future__ import annotations

import argparse
import html
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import qlab

ROOT = qlab.ROOT
EXP_DIR = ROOT / "experiments"
RUNS_DIR = EXP_DIR / "runs"
CHARTS_DIR = EXP_DIR / "charts"
TRAINING_CURVE_METRICS = ("l2.train", "l2.valid", "loss.train", "loss.valid")
CHART_MAX_RUNS = 8  # categorical palette has 8 fixed slots; older runs stay in the table
# Categorical palette (fixed order, colorblind-validated): blue, orange, aqua, yellow,
# magenta, green, violet, red.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS_ORDER = {"active": 0, "paused": 1, "done": 2, "abandoned": 3}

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


def run_stem(rec: dict) -> str:
    return f"{rec['date']}_{rec['study']}__{rec['variant']}_{rec['id']}"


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


def file_run(exp_name: str, run_name: str | None, config_path: str | None) -> tuple[str, str]:
    """Decide (study, variant) for a run; see module docstring."""
    if config_path:
        found = qlab.study_from_config(config_path)
        if found:
            return found
    if exp_name not in qlab.DEFAULT_EXPERIMENTS and qlab.SLUG_RE.match(exp_name):
        variant = run_name if run_name and qlab.SLUG_RE.match(run_name) else "run"
        return exp_name, variant
    stem = Path(config_path).stem if config_path else (run_name or "run")
    return "unsorted", stem.replace("_", "-").lower()


def export_runs(note: str | None, force: bool) -> list[Path]:
    if not qlab.MLFLOW_DB.exists():
        print("No local mlruns.db yet: nothing to export.")
        return []
    from mlflow.artifacts import download_artifacts
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=qlab.MLFLOW_URI)
    written: list[Path] = []
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    for exp in client.search_experiments():
        runs = client.search_runs(
            [exp.experiment_id], filter_string="attributes.status = 'FINISHED'"
        )
        for run in runs:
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
            config_path = None
            if yaml_arg:
                p = Path(yaml_arg)
                try:
                    config_path = (p if p.is_absolute() else ROOT / p).resolve().relative_to(ROOT)
                    config_path = config_path.as_posix()
                except ValueError:
                    config_path = p.name
            study, variant = file_run(exp.name, run.info.run_name, config_path)
            if old.get("study") and old.get("study") != "unsorted":
                study, variant = old["study"], old["variant"]  # keep manual re-filing

            with tempfile.TemporaryDirectory() as tmp:
                art = Path(
                    download_artifacts(run_id=run_id, dst_path=tmp, tracking_uri=qlab.MLFLOW_URI)
                )
                summary = None
                if (art / "config").exists():
                    with open(art / "config", "rb") as f:
                        summary = config_summary(pickle.load(f))  # our own Qlib run artifact
                curve = build_curve(art)

            started = datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC)
            record = {
                "id": run_id[:8],
                "run_id": run_id,
                "study": study,
                "variant": variant,
                "date": started.astimezone().strftime("%Y-%m-%d"),
                "started_utc": started.isoformat(timespec="seconds"),
                "duration_s": round((run.info.end_time - run.info.start_time) / 1000)
                if run.info.end_time
                else None,
                "machine": old.get("machine") or machine_label(),
                "config_path": old.get("config_path") or config_path,
                "experiment": exp.name,
                "git_head_at_export": old.get("git_head_at_export") or git_head(),
                "notes": old.get("notes") or note or "",
                "metrics": {
                    k: round(v, 6)
                    for k, v in sorted(run.data.metrics.items())
                    if k not in TRAINING_CURVE_METRICS
                },
                "params": {k: v for k, v in sorted(params.items()) if len(v) <= 200},
                "config_summary": summary,
            }
            stem = run_stem(record)
            record["curve_file"] = f"{stem}.csv" if curve is not None else None
            for f in existing:  # --force: replace old files (name may change)
                f.unlink()
                f.with_suffix(".csv").unlink(missing_ok=True)
            write_text(RUNS_DIR / f"{stem}.json", json.dumps(record, indent=2, default=str) + "\n")
            if curve is not None:
                write_text(RUNS_DIR / f"{stem}.csv", curve.to_csv(lineterminator="\n"))
            written.append(RUNS_DIR / f"{stem}.json")
            print(f"exported {stem}")
            if study == "unsorted":
                print(
                    "  WARNING: run is not in a study. Put its config under "
                    "studies/<study>/configs/, or set study/variant in the JSON by hand."
                )
    return written


# --------------------------------------------------------------------------- dashboard


def load_records() -> list[dict]:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS_DIR.glob("*.json")]
    return sorted(recs, key=lambda r: (r["started_utc"], r["id"]))


def load_studies(recs: list[dict]) -> list[dict]:
    """Every study folder plus any study named only in run records, active ones first."""
    names = {
        p.name
        for p in qlab.STUDIES_DIR.iterdir()
        if p.is_dir() and not p.name.startswith(("_", "."))
    }
    names |= {r["study"] for r in recs}
    studies = []
    for name in names:
        meta = qlab.study_meta(name)
        runs = [r for r in recs if r["study"] == name]
        studies.append(
            {
                "name": name,
                "title": meta.get("title") or name,
                "status": meta.get("status") or ("unfiled" if name == "unsorted" else "?"),
                "question": meta.get("question") or "",
                "runs": runs,
                "last": runs[-1]["date"] if runs else str(meta.get("started") or ""),
            }
        )
    # active first, then paused/done/abandoned; most recent activity first within each (stable sort)
    studies.sort(key=lambda s: (s["last"], s["name"]), reverse=True)
    studies.sort(key=lambda s: STATUS_ORDER.get(s["status"], 9))
    return studies


def fmt(v, kind="num"):
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "num4":
        return f"{v:.4f}"
    return f"{v:.3f}"


TABLE_COLS = [
    ("Valid IC", "valid.IC", "num4"),
    ("Valid Rank IC", "valid.Rank IC", "num4"),
    ("Test IC", "IC", "num"),
    ("Test Rank IC", "Rank IC", "num"),
    ("Test Rank ICIR", "Rank ICIR", "num"),
    ("Excess ann. (cost)", "1day.excess_return_with_cost.annualized_return", "pct"),
    ("IR (cost)", "1day.excess_return_with_cost.information_ratio", "num"),
    ("Max DD (cost)", "1day.excess_return_with_cost.max_drawdown", "pct"),
]
IR_KEY = "1day.excess_return_with_cost.information_ratio"


def run_label(r: dict) -> str:
    return f"{r['variant']} · {r['id']}"


def chart_series(runs: list[dict]):
    """Latest runs of one study that have a curve, oldest first, each with a fixed palette slot."""
    import pandas as pd

    with_curve = [r for r in runs if r.get("curve_file") and (RUNS_DIR / r["curve_file"]).exists()]
    out = []
    for i, r in enumerate(with_curve[-CHART_MAX_RUNS:]):
        df = pd.read_csv(RUNS_DIR / r["curve_file"], index_col="date", parse_dates=["date"])
        if "cum_excess_with_cost" in df:
            out.append((r, PALETTE[i], df))
    return out


def build_png(study: str, series) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not series:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=120)
    for r, color, df in series:
        ax.plot(df.index, df["cum_excess_with_cost"] * 100, color=color, lw=1.4, label=run_label(r))
    ax.axhline(0, color="#999999", lw=1)
    ax.set_title(
        f"{study}: cumulative excess return vs benchmark, after costs (%)",
        loc="left",
        fontsize=10.5,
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
            run_label(r),
            (df.index[-1], df["cum_excess_with_cost"].iloc[-1] * 100),
            xytext=(-4, 8),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color="#191919",
        )
    fig.tight_layout()
    path = CHARTS_DIR / f"{study}.png"
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def best_run(runs: list[dict]) -> dict | None:
    scored = [r for r in runs if r.get("metrics", {}).get(IR_KEY) is not None]
    return max(scored, key=lambda r: r["metrics"][IR_KEY]) if scored else None


def run_cells(r: dict) -> list[str]:
    m = r.get("metrics", {})
    return [r["date"], r.get("machine", "?"), r["variant"]] + [
        fmt(m.get(key), kind) for _, key, kind in TABLE_COLS
    ]


def md_escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def build_markdown(studies: list[dict], charts: dict[str, Path]) -> None:
    n_runs = sum(len(s["runs"]) for s in studies)
    lines = [
        "# Experiment dashboard",
        "",
        "<!-- GENERATED by tools/log_runs.py. Do not edit by hand: edit notes in runs/*.json or",
        "     study front matter, then run `uv run python tools/log_runs.py --dashboard-only`. -->",
        "",
        (
            f"{len(studies)} studies, {n_runs} logged runs. Interactive version: open "
            "`experiments/dashboard.html` (built locally, not in git). Progress notes: [`JOURNAL.md`](../JOURNAL.md)."
        ),
        "",
        "## Studies",
        "",
        "| Study | Status | Runs | Last activity | Best test IR (cost) | Question |",
        "|---|---|---|---|---|---|",
    ]
    for s in studies:
        b = best_run(s["runs"])
        best = f"{fmt(b['metrics'][IR_KEY])} ({b['variant']})" if b else "–"
        lines.append(
            f"| [{s['name']}](#{s['name']}) | {s['status']} | {len(s['runs'])} | {s['last'] or '–'} "
            f"| {best} | {md_escape(s['question'])} |"
        )
    for s in studies:
        folder = f"../studies/{s['name']}/README.md"
        lines += ["", f"## {s['name']}", ""]
        if (qlab.STUDIES_DIR / s["name"]).exists():
            lines.append(
                f"**{md_escape(s['title'])}** · status: {s['status']} · [study notes]({folder})"
            )
        else:
            lines.append(f"status: {s['status']} · no study folder")
        lines.append("")
        if s["name"] in charts:
            lines += [f"![{s['name']} cumulative excess return](charts/{s['name']}.png)", ""]
        if not s["runs"]:
            lines.append("_No runs logged yet._")
            continue
        head = ["Date", "Machine", "Variant"] + [c[0] for c in TABLE_COLS] + ["Notes", "Record"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in reversed(s["runs"]):
            cells = run_cells(r) + [
                md_escape(r.get("notes", "")),
                f"[{r['id']}](runs/{run_stem(r)}.json)",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "---",
        "",
        (
            "**Reading the columns.** Valid IC / Valid Rank IC are on the **valid** segment (averaged over "
            "seeds if there are several): use them to choose between variants. All other metrics are on "
            "the **test** segment: a final check, not for choosing. IC = daily correlation between predicted and next-period "
            "returns (Rank IC uses ranks); Rank ICIR = mean / std of daily Rank IC. Excess = "
            "portfolio minus benchmark return, annualized; IR = excess return / its volatility; "
            'Max DD = worst peak-to-trough of the cumulative excess return. "(cost)" = after '
            "transaction costs."
        ),
        "",
    ]
    write_text(EXP_DIR / "README.md", "\n".join(lines))


def html_chart(study: str, series, png: Path | None) -> str:
    import plotly.graph_objects as go

    if not series:
        return ""
    fig = go.Figure()
    for r, color, df in series:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["cum_excess_with_cost"] * 100,
                name=run_label(r),
                mode="lines",
                line={"color": color, "width": 2},
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f}%<extra>"
                + html.escape(run_label(r))
                + "</extra>",
            )
        )
    fig.add_hline(y=0, line={"color": "#999999", "width": 1})
    fig.update_layout(
        template="plotly_white",
        height=360,
        margin={"l": 50, "r": 20, "t": 20, "b": 40},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.18},
        yaxis={"title": "cum. excess after costs, %", "gridcolor": "#e5e5e5"},
        xaxis={"showgrid": False},
    )
    # Interactive chart needs plotly.js from a CDN. Offline, fall back to the static PNG that
    # sits next to this page in charts/ (dashboard.html is local-only, never committed).
    img = (
        f'<img class="static-chart" alt="{study} cumulative excess return" '
        f'src="charts/{png.name}">\n'
        if png
        else ""
    )
    return (
        f'<div class="interactive" id="i-{study}">'
        + fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=f"c-{study}")
        + "</div>\n"
        + img
    )


def build_html(studies: list[dict], series_by: dict, charts: dict[str, Path]) -> None:
    head = ["Date", "Machine", "Variant"] + [c[0] for c in TABLE_COLS] + ["Notes", "Id"]
    summary_rows, sections = [], []
    for s in studies:
        b = best_run(s["runs"])
        best = f"{fmt(b['metrics'][IR_KEY])} ({b['variant']})" if b else "–"
        cells = [s["name"], s["status"], len(s["runs"]), s["last"] or "–", best, s["question"]]
        summary_rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>"
        )
        rows = []
        for r in reversed(s["runs"]):
            cells = run_cells(r) + [r.get("notes") or "", r["id"]]
            rows.append(
                "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>"
            )
        table = (
            f"<table><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            if rows
            else "<p class='sub'>No runs yet.</p>"
        )
        sections.append(
            f'<h2 id="{s["name"]}">{html.escape(s["name"])}</h2>'
            f'<p class="sub">{html.escape(str(s["title"]))} · status: {html.escape(s["status"])}</p>'
            + html_chart(s["name"], series_by.get(s["name"]), charts.get(s["name"]))
            + table
        )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>quant-lab experiments</title>
<style>
  body {{ font: 14px/1.5 -apple-system, "Segoe UI", sans-serif; color: #191919; margin: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; margin: 32px 0 2px; }}
  p.sub {{ color: #666666; margin: 0 0 12px; }}
  table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 6px 10px; border-bottom: 1px solid #e5e5e5; text-align: left; }}
  th {{ color: #666666; font-weight: 600; }}
  tr:hover td {{ background: #f5f5f5; }}
  td:not(:last-child) {{ white-space: nowrap; }}
  img.static-chart {{ display: none; max-width: 100%; }}
  body.offline .interactive {{ display: none; }}
  body.offline img.static-chart {{ display: block; }}
</style></head>
<body>
<script>window.addEventListener("DOMContentLoaded", function () {{
  if (typeof Plotly === "undefined") document.body.classList.add("offline"); }});</script>
<h1>quant-lab experiments</h1>
<p class="sub">Generated by tools/log_runs.py from experiments/runs/*.json and studies/*/README.md.
Charts: cumulative excess return vs benchmark after costs, latest {CHART_MAX_RUNS} runs per study.</p>
<table><thead><tr><th>Study</th><th>Status</th><th>Runs</th><th>Last activity</th>
<th>Best test IR (cost)</th><th>Question</th></tr></thead><tbody>{"".join(summary_rows)}</tbody></table>
{"".join(sections)}
</body></html>
"""
    write_text(EXP_DIR / "dashboard.html", page)


def build_dashboard() -> None:
    recs = load_records()
    studies = load_studies(recs)
    series_by, charts = {}, {}
    for s in studies:
        series = chart_series(s["runs"])
        if series:
            series_by[s["name"]] = series
            charts[s["name"]] = build_png(s["name"], series)
    # drop charts of studies that no longer have curves
    for old in CHARTS_DIR.glob("*.png") if CHARTS_DIR.exists() else []:
        if old.stem not in charts:
            old.unlink()
    build_markdown(studies, charts)
    build_html(studies, series_by, charts)
    print(f"dashboard rebuilt: {len(studies)} studies, {len(recs)} runs -> experiments/")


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
