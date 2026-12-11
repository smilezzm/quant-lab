"""Session check for the two-PC setup: run at the START and the END of every session.

    uv run python tools/sync_check.py            # full check (fetches from GitHub)
    uv run python tools/sync_check.py --offline  # skip the network

Checks: git sync state and per-clone settings, lockfile and venv, Mac LightGBM fix, Windows UTF-8
mode, local data vs datasets.json, MLflow runs not yet exported, packages without wheels for one OS,
layout tests, and whether JOURNAL.md was updated alongside other changes. Each problem comes with
the command that fixes it. Exit code 1 if anything needs attention.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys

import qlab

ROOT = qlab.ROOT
results: list[tuple[str, str, str]] = []  # (status, check, detail/fix)


def ok(check: str, detail: str = "") -> None:
    results.append(("OK", check, detail))


def warn(check: str, detail: str) -> None:
    results.append(("WARN", check, detail))


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False, **kw)


def git(*args: str) -> str:
    return run(["git", *args]).stdout.strip()


def check_git(offline: bool) -> None:
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != "main":
        warn("git branch", f"on '{branch}', the shared branch is main")
    if not offline:
        r = run(["git", "fetch", "--quiet", "origin"])
        if r.returncode != 0:
            warn(
                "git fetch",
                f"could not reach origin ({r.stderr.strip()[:80]}); results below may be stale",
            )
    counts = git("rev-list", "--left-right", "--count", "HEAD...origin/main").split()
    if len(counts) == 2:
        ahead, behind = map(int, counts)
        if behind:
            warn("behind GitHub", f"{behind} commit(s) from the other PC not pulled -> git pull")
        if ahead:
            warn(
                "ahead of GitHub", f"{ahead} commit(s) not pushed -> git push (with the user's OK)"
            )
        if not ahead and not behind:
            ok("in sync with GitHub", "origin/main == HEAD")
    dirty = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    if dirty:
        warn(
            "uncommitted changes",
            f"{len(dirty)} file(s) -> commit (WIP is fine) before leaving this PC",
        )
    else:
        ok("working tree clean")
    for key, want, fix in (
        ("core.hooksPath", ".githooks", "git config core.hooksPath .githooks"),
        ("pull.rebase", "false", "git config pull.rebase false"),
    ):
        if git("config", key) != want:
            warn(f"git {key}", f"not set -> {fix}")
    if platform.system() == "Windows" and git("config", "core.longpaths") != "true":
        warn("git core.longpaths", "not set -> git config core.longpaths true")
    if dirty and not any(line[3:].strip() == "JOURNAL.md" for line in dirty):
        changed = [line[3:] for line in dirty]
        if any(
            p.startswith(("studies/", "experiments/", "src/", "tools/", "datasets.json"))
            for p in changed
        ):
            warn(
                "journal",
                "work changed but JOURNAL.md didn't -> add a dated entry + update Handoff",
            )


def check_env() -> None:
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        warn("uv", "not found on PATH")
        return
    if run([uv, "lock", "--check"]).returncode != 0:
        warn("uv.lock", "out of date with pyproject.toml -> uv lock (then commit uv.lock)")
    elif run([uv, "sync", "--check"]).returncode != 0:
        warn(
            "venv",
            "doesn't match uv.lock (the other PC changed packages?) -> uv sync"
            + (" && ./tools/fix_lightgbm_macos.sh" if platform.system() == "Darwin" else ""),
        )
    else:
        ok("venv matches uv.lock")
    r = run([sys.executable, "-c", "import lightgbm"])
    if r.returncode != 0:
        fix = (
            "./tools/fix_lightgbm_macos.sh"
            if platform.system() == "Darwin"
            else "install the Microsoft Visual C++ Redistributable (x64)"
        )
        warn("lightgbm", f"fails to import -> {fix}")
    if platform.system() == "Windows" and not sys.flags.utf8_mode:
        warn(
            "python utf-8 mode",
            'off -> [Environment]::SetEnvironmentVariable("PYTHONUTF8","1","User")'
            " then reopen the terminal",
        )
    r = run([sys.executable, str(ROOT / "tools" / "check_lock.py")])
    if r.returncode != 0:
        warn("lockfile platforms", r.stdout.strip().replace("\n", "; "))
    else:
        ok("all packages have wheels for mac and windows")


def check_data() -> None:
    for name, ds in qlab.load_datasets().items():
        path = ROOT / ds["path"]
        if not path.exists():
            warn(f"data {name}", f"missing on this machine -> {ds['get']}")
            continue
        if qlab.fingerprint(path)["sha256"] == ds["fingerprint"]["sha256"]:
            ok(f"data {name}", "matches datasets.json")
        else:
            warn(
                f"data {name}",
                "differs from datasets.json -> uv run python tools/data.py verify "
                f"{name} (details); results aren't comparable across PCs",
            )


def check_runs() -> None:
    if not qlab.MLFLOW_DB.exists():
        ok("mlflow runs", "no local runs")
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=qlab.MLFLOW_URI)
    logged = {p.stem.rsplit("_", 1)[-1] for p in (ROOT / "experiments" / "runs").glob("*.json")}
    missing = [
        r.info.run_id[:8]
        for e in client.search_experiments()
        for r in client.search_runs(
            [e.experiment_id], filter_string="attributes.status = 'FINISHED'"
        )
        if r.info.run_id[:8] not in logged
    ]
    if missing:
        warn(
            "unexported runs",
            f"{len(missing)} finished run(s) only in local MLflow "
            f'({", ".join(missing[:5])}) -> uv run python tools/log_runs.py --note "..."',
        )
    else:
        ok("all local runs exported to experiments/")


def check_dashboard() -> None:
    """dashboard.html is local-only; after a pull it lags behind the committed run records."""
    html = ROOT / "experiments" / "dashboard.html"
    sources = list((ROOT / "experiments" / "runs").glob("*.json")) + list(
        qlab.STUDIES_DIR.glob("*/README.md")
    )
    newest = max((p.stat().st_mtime for p in sources), default=0)
    if not html.exists() or html.stat().st_mtime < newest:
        warn(
            "local dashboard",
            "stale or missing -> uv run python tools/log_runs.py --dashboard-only",
        )
    else:
        ok("local dashboard up to date")


def check_tests() -> None:
    r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    tail = (r.stdout.strip().splitlines() or ["?"])[-1]
    if r.returncode != 0:
        warn("tests", f"{tail} -> uv run pytest")
    else:
        ok("tests", tail)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--offline", action="store_true", help="don't fetch from GitHub")
    args = ap.parse_args()

    print(f"quant-lab sync check on {platform.system()} ({qlab.ROOT})")
    check_git(args.offline)
    check_env()
    check_data()
    check_runs()
    check_dashboard()
    check_tests()
    width = max(len(c) for _, c, _ in results)
    for status, check, detail in results:
        print(f"{status:<5}{check:<{width + 2}}{detail}")
    n = sum(s == "WARN" for s, _, _ in results)
    print(f"\n{n} item(s) need attention." if n else "\nAll clear.")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
