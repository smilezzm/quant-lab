"""Run a Qlib workflow config, then log it to experiments/ in one step.

    uv run python scripts/run_workflow.py workflows/lgbm_alpha158_csi300.yaml --note "baseline"

Equivalent to `uv run qrun <config>` followed by `uv run python scripts/log_runs.py --note ...`.
Works the same on macOS and Windows.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="path to a qrun YAML, e.g. workflows/xxx.yaml")
    ap.add_argument("--note", default="", help="what this run is testing (shown on the dashboard)")
    args = ap.parse_args()

    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    rc = subprocess.call([sys.executable, "-m", "qlib.cli.run", args.config], cwd=ROOT, env=env)
    if rc != 0:
        print(f"qrun failed (exit {rc}); nothing logged.", file=sys.stderr)
        return rc
    log = [sys.executable, str(ROOT / "scripts" / "log_runs.py")]
    if args.note:
        log += ["--note", args.note]
    return subprocess.call(log, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
