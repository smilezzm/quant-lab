# quant-lab

A personal lab for learning quant definitions, strategies and research workflows,
built on [Microsoft Qlib](https://github.com/microsoft/qlib). Worked on from two PCs
(Mac + Windows), synced through this GitHub repo.

| Where to look | What it is |
|---|---|
| [`docs/how-the-baseline-works.md`](docs/how-the-baseline-works.md) | **start here if you're new**: plain-language guide to the first model (features, trees, scores, metrics) |
| [`JOURNAL.md`](JOURNAL.md) | progress log: current status, next steps, dated entries |
| [`experiments/README.md`](experiments/README.md) | dashboard of every logged run (both PCs) |
| `experiments/dashboard.html` | same, interactive; built locally by `tools/log_runs.py` (not in git) |
| [`studies/`](studies/README.md) | one folder per research question, with its attempts and conclusions |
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
- **Rebuild from scratch:** delete `.venv`, then `uv sync` (Mac: then `./tools/fix_lightgbm_macos.sh`).

## First-time setup on a new machine

macOS / Linux (Terminal):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/smilezzm/quant-lab.git && cd quant-lab
git config core.hooksPath .githooks
git config pull.rebase false
uv sync
./tools/fix_lightgbm_macos.sh   # macOS only
```

Windows (PowerShell; needs [Git for Windows](https://git-scm.com/download/win)):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
[Environment]::SetEnvironmentVariable("PYTHONUTF8", "1", "User")   # Python UTF-8 mode
# open a new PowerShell so `uv` and PYTHONUTF8 take effect
mkdir C:\dev -Force; cd C:\dev                   # short path: Windows has a 260-char path limit
git clone https://github.com/smilezzm/quant-lab.git; cd quant-lab
git config core.hooksPath .githooks
git config pull.rebase false
git config core.longpaths true
uv sync
```

Then on either OS:

```bash
uv run python -m qlib.cli.data qlib_data --target_dir ./data/qlib_data/cn_data --region cn --interval 1d --delete_zip_file True
uv run python tools/data.py verify      # same bytes as the other PC? (fingerprints in datasets.json)
uv run python tools/check_env.py        # deep check, should end with "OK"
uv run python tools/sync_check.py       # git / venv / data / runs / tests, should end "All clear"
```
 On Windows, a DLL error when importing lightgbm/qlib
means the Microsoft Visual C++ Redistributable (x64) needs installing.

## Daily workflow

```bash
uv run python tools/sync_check.py                   # start + end of every session
git pull                                            # get the other PC's work
uv run python tools/new_study.py my-question --question "..."   # new research question
uv run python tools/run_workflow.py studies/<study>/configs/<variant>.yaml --note "what this tests"
uv run python tools/log_runs.py --note "..."        # log runs made from notebooks / scripts
# write a JOURNAL.md entry, then commit + push
```

Work is organized by **study**: one folder per question under `studies/`, one config per
attempt (see [`studies/README.md`](studies/README.md)). `run_workflow.py` runs `qrun` under the
study's name and exports the run to `experiments/runs/` as a small JSON (metrics, params,
config) and a daily CSV (returns, costs, IC), then rebuilds the dashboard, grouped by study.
Raw MLflow runs stay local; browse them with
`uv run mlflow ui --backend-store-uri sqlite:///mlruns.db`.

A shared pre-commit hook (`.githooks/`) rejects data, MLflow stores, pickles and any file over 1 MB.
Run `uv run python tools/sync_check.py` at the start and end of each session; it reports anything
out of sync between the two PCs and the command that fixes it.

## macOS + LightGBM

LightGBM's macOS wheel needs the OpenMP runtime (`libomp`), which macOS doesn't ship.
`tools/fix_lightgbm_macos.sh` points LightGBM at the copy bundled inside scikit-learn's
wheel (all within `.venv`). Re-run it whenever `uv sync` reinstalls lightgbm. Windows doesn't need it.

## Data

`qlib_data_cn_1d` is Qlib's China A-share daily dataset (CSI300/CSI500, prices, volume,
adjustment factors), from Yahoo Finance. It covers **1999-11 → 2020-09** and is for learning
and research, not live trading.

Data never goes into git. [`datasets.json`](datasets.json) records, per dataset, the command that
recreates it, the upstream version used, and a content fingerprint. `uv run python tools/data.py verify`
confirms a PC holds identical data; `tools/data.py source cn_data` checks whether upstream changed.

## Layout

```
studies/<slug>/  one folder per research question: README, configs/, notebooks/, scripts/
src/qlab/        shared code (`import qlab`): paths, qlab.init(), naming rules
tools/           sync_check, check_env, data, check_lock, new_study, run_workflow, log_runs, mac fix
experiments/     exported run results + generated dashboard
datasets.json    data manifest: how to get each dataset + fingerprint
tests/           layout + cross-platform guards (`uv run pytest`)
scratch/         local throwaway work (gitignored)
```
