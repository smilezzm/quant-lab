# quant-lab: instructions for agents

The user is learning quant definitions, strategies and research workflows with Microsoft Qlib.
Explain concepts as you go; favor small, well-labeled experiments over big frameworks.

## This project lives on TWO computers

| Machine | OS | Notes |
|---|---|---|
| `mac` | macOS, Apple Silicon | original setup; needs `scripts/fix_lightgbm_macos.sh` |
| `windows` | Windows (x64) | second PC; no LightGBM fix needed |

**GitHub (`origin`, branch `main`) is the only channel between them.** Nothing else syncs:
not `.venv/`, not market data, not MLflow runs, and not your agent memory (Claude's memory
folder is per-machine). Anything a future agent on the *other* PC must know goes into a file
in this repo: `JOURNAL.md` for progress, this file for standing rules.

### Start of every session

1. `git pull` (ask the user first if the working tree has uncommitted changes).
2. Read `JOURNAL.md`, the "Current status" and "Next steps" sections at the top.
3. Skim `experiments/README.md` (dashboard of all logged runs, from both machines).
4. If `uv.lock` changed: `uv sync`. On the Mac, run `./scripts/fix_lightgbm_macos.sh` again afterwards.
5. If `data/` is missing on this machine, download it (command in README.md).

### After every experiment

- Prefer `uv run python scripts/run_workflow.py workflows/<cfg>.yaml --note "<what it tests>"`.
  It runs `qrun`, then exports the run to `experiments/`.
- For runs made any other way (notebooks, plain `qrun`): `uv run python scripts/log_runs.py --note "..."`.
  For notebook runs to be picked up, init Qlib with the shared tracking DB:
  ```python
  qlib.init(provider_uri="data/qlib_data/cn_data", region="cn",
            exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                         "kwargs": {"uri": "sqlite:///mlruns.db", "default_exp_name": "Experiment"}})
  ```
- Notes can be edited later in `experiments/runs/*.json` (`"notes"`), then rebuild the dashboard
  with `uv run python scripts/log_runs.py --dashboard-only`.

### End of every session

1. Add a dated entry to `JOURNAL.md` (what was tried, what was learned, the run ids) and update
   "Current status" / "Next steps", so the other machine can pick up cold.
2. Offer to commit and push. Work that isn't pushed doesn't exist on the other PC.
   Only commit and push with the user's OK.

## What goes in git (and what never does)

Committed (small text, or small generated images):
`pyproject.toml`, `uv.lock`, `.python-version`, `scripts/`, `workflows/`, `notebooks/`
(clear large outputs first), `experiments/` (run JSON + daily CSV + dashboard), `JOURNAL.md`, docs.

**Never committed** (gitignored, per-machine, rebuildable):

| Path | What | How to rebuild on another PC |
|---|---|---|
| `.venv/` | virtual env | `uv sync` |
| `data/` | Qlib market data (~320 MB) | download command in README.md |
| `mlruns.db`, `mlruns/` | MLflow store: absolute paths, pickles (~17 MB/run) | re-run the workflow; the JSON in `experiments/runs/` already holds the results |
| `*.pkl`, `*.parquet`, model files, `*.zip` | large artifacts | regenerate |

The shared hook `.githooks/pre-commit` blocks these patterns and any file over 1 MB.
Enable it once per clone with `git config core.hooksPath .githooks` (`scripts/check_env.py` warns if it's off).
Don't bypass it with `--no-verify`. If something big must be shared, ask the user
(options: regenerate it on the other PC, or put it in cloud storage and record the link in `JOURNAL.md`).

## Generated files: don't hand-edit

`experiments/README.md`, `experiments/dashboard.html`, `experiments/equity_curves.png` are
rebuilt from `experiments/runs/*.json`. If a `git pull` conflicts on them, take either side,
then run `uv run python scripts/log_runs.py --dashboard-only` and commit the result.
Per-run files are named `<date>_<config>_<run-id8>`, so the two machines never collide on them.

## Environment rules

- uv only: `uv add <pkg>`, `uv remove <pkg>`, `uv run <cmd>`. Never `pip install`, never global installs.
- Python is pinned to 3.12 (`.python-version`, `requires-python <3.13`) because pyqlib has no 3.13 wheels.
- Keep code cross-platform: `pathlib` for paths, no shell-only scripts for shared tasks (write Python),
  open text files with `encoding="utf-8"`. `.gitattributes` forces LF line endings on both OSes.
- MLflow tracking is a local SQLite DB (`sqlite:///mlruns.db`). MLflow 3.x refuses the old
  `file:mlruns` store, so don't switch configs back to it.
- Health check on either machine: `uv run python scripts/check_env.py`.

## Platform gotchas

- **Mac:** LightGBM needs `libomp`; `scripts/fix_lightgbm_macos.sh` links it to the copy inside
  scikit-learn. Re-run it after any `uv sync` that reinstalls lightgbm.
- **Windows:** if `import lightgbm` or `import qlib` fails with a DLL error, the Microsoft Visual C++
  Redistributable (x64) is missing. Ask the user to install it; it's a system installer.
- **Windows:** Qlib uses multiprocessing (spawn). Scripts that call Qlib must keep work under
  `if __name__ == "__main__":`.
- The bundled CN dataset ends 2020-09-25. Backtests past that date have no data.
