"""Run one attempt (a qrun config inside a study), then log it to experiments/.

    uv run python tools/run_workflow.py studies/<study>/configs/<variant>.yaml --note "what it tests"

The MLflow experiment is named after the study, so the run is filed under it on the dashboard.
Equivalent to `qrun` + `tools/log_runs.py`, and works the same on macOS and Windows.
"""

import argparse
import os
import subprocess
import sys

import qlab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="studies/<study>/configs/<variant>.yaml")
    ap.add_argument("--note", default="", help="what this attempt tests (shown on the dashboard)")
    args = ap.parse_args()

    found = qlab.study_from_config(args.config)
    if found is None:
        print(
            "Config must live at studies/<study>/configs/<variant>.yaml "
            "(create a study with tools/new_study.py).",
            file=sys.stderr,
        )
        return 2
    study, variant = found
    if not (qlab.STUDIES_DIR / study / "README.md").exists():
        print(f"studies/{study}/README.md is missing: describe the study first.", file=sys.stderr)
        return 2

    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    # cwd = project root, because configs use root-relative paths (data/, mlruns.db).
    cmd = [
        sys.executable,
        "-m",
        "qlib.cli.run",
        str(qlab.ROOT / args.config),
        "--experiment_name",
        study,
    ]
    print(f"running study={study} variant={variant}")
    rc = subprocess.call(cmd, cwd=qlab.ROOT, env=env)
    if rc != 0:
        print(f"qrun failed (exit {rc}); nothing logged.", file=sys.stderr)
        return rc
    log = [sys.executable, str(qlab.ROOT / "tools" / "log_runs.py")]
    if args.note:
        log += ["--note", args.note]
    return subprocess.call(log, cwd=qlab.ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
