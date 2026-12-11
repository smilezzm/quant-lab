# quant-lab

A personal lab for learning quant definitions, strategies and research workflows,
built on [Microsoft Qlib](https://github.com/microsoft/qlib). Worked on from two PCs
(Mac + Windows), synced through this GitHub repo.

| Where to look | What it is |
|---|---|
| [`JOURNAL.md`](JOURNAL.md) | progress log: current status, next steps, dated entries |
| [`experiments/README.md`](experiments/README.md) | dashboard of every logged run (both PCs) |
| `experiments/dashboard.html` | same, interactive (open locally in a browser) |
| [`CLAUDE.md`](CLAUDE.md) | rules for AI agents (two-PC workflow, what never goes in git) |

## Environment rules

Everything lives in one project-local virtual environment managed by
[uv](https://docs.astral.sh/uv/). Nothing is installed system-wide.

| What | Where | In git |
|---|---|---|
| Python 3.12 (pinned in `.python-version`) | uv-managed, not system Python | – |
| Virtual env (prompt name `qlab`) | `.venv/` | no |
| Declared dependencies | `pyproject.toml` | yes |
| Exact resolved versions (all platforms) | `uv.lock` | yes |
| Qlib market data (~320 MB) | `data/qlib_data/cn_data/` | no |
| Raw MLflow runs (per machine) | `mlruns.db`, `mlruns/` | no |
| Exported run results + dashboard | `experiments/` | yes |

- **Add / remove a package:** `uv add <pkg>` / `uv remove <pkg>` (`--dev` for tools). Never `pip install`.
- **Run anything:** `uv run <cmd>`, e.g. `uv run python foo.py`, `uv run jupyter lab`.
- **Rebuild from scratch:** delete `.venv`, then `uv sync` (Mac: then `./scripts/fix_lightgbm_macos.sh`).

## First-time setup on a new machine

macOS / Linux (Terminal):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/smilezzm/quant-lab.git && cd quant-lab
git config core.hooksPath .githooks
uv sync
./scripts/fix_lightgbm_macos.sh   # macOS only
```

Windows (PowerShell; needs [Git for Windows](https://git-scm.com/download/win)):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# open a new PowerShell so `uv` is on PATH
git clone https://github.com/smilezzm/quant-lab.git; cd quant-lab
git config core.hooksPath .githooks
uv sync
```

Then on either OS:

```bash
uv run python -m qlib.cli.data qlib_data --target_dir ./data/qlib_data/cn_data --region cn --interval 1d --delete_zip_file True
uv run python scripts/check_env.py
```

The last command should end with `OK`. On Windows, a DLL error when importing lightgbm/qlib
means the Microsoft Visual C++ Redistributable (x64) needs installing.

## Daily workflow

```bash
git pull                                            # get the other PC's work
uv run python scripts/run_workflow.py workflows/lgbm_alpha158_csi300.yaml --note "what this tests"
uv run python scripts/log_runs.py --note "..."      # log runs made from notebooks / plain qrun
# write a JOURNAL.md entry, then commit + push
```

`run_workflow.py` runs `qrun` and then exports the run to `experiments/runs/` as a small JSON
(metrics, params, config) and a daily CSV (returns, costs, IC), and rebuilds the dashboard.
Raw MLflow runs stay local; browse them with
`uv run mlflow ui --backend-store-uri sqlite:///mlruns.db`.

A shared pre-commit hook (`.githooks/`) rejects data, MLflow stores, pickles and any file over 1 MB.

## macOS + LightGBM

LightGBM's macOS wheel needs the OpenMP runtime (`libomp`), which macOS doesn't ship.
`scripts/fix_lightgbm_macos.sh` points LightGBM at the copy bundled inside scikit-learn's
wheel (all within `.venv`). Re-run it whenever `uv sync` reinstalls lightgbm. Windows doesn't need it.

## Data

`qlib_data_cn_1d` is Qlib's China A-share daily dataset (CSI300/CSI500, prices, volume,
adjustment factors), from Yahoo Finance. It covers **1999-11 → 2020-09** and is for learning
and research, not live trading.

## Layout

```
experiments/  exported run results + generated dashboard   (committed)
notebooks/    learning notebooks
scripts/      check_env, run_workflow, log_runs, setup helpers
workflows/    qrun YAML configs
```
