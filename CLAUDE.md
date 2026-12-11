# quant-lab: instructions for agents

The user is learning quant definitions, strategies and research workflows with Microsoft Qlib.
Explain concepts as you go; favor small, well-labeled experiments over big frameworks.

## This project lives on TWO computers

| Machine | OS | Notes |
|---|---|---|
| `mac` | macOS, Apple Silicon | original setup; needs `tools/fix_lightgbm_macos.sh` |
| `windows` | Windows (x64) | second PC; no LightGBM fix needed |

**GitHub (`origin`, branch `main`) is the only channel between them.** Nothing else syncs:
not `.venv/`, not market data, not MLflow runs, and not your agent memory (Claude's memory
folder is per-machine). Anything a future agent on the *other* PC must know goes into a file
in this repo: `JOURNAL.md` for progress, study READMEs for findings, this file for standing rules.

## Where things go

```
src/qlab/          shared Python code, imported as `import qlab` (installed by `uv sync`)
tools/             project tooling only: check_env, run_workflow, log_runs, new_study, mac fix
studies/<slug>/    ONE folder per research question or learning topic, holding all its work:
  README.md          front matter (title, status, question, started) + attempts table + conclusions
  configs/<variant>.yaml   one qrun config per attempt
  notebooks/NN-topic.ipynb
  scripts/*.py       study-specific code
experiments/       GENERATED run log + dashboard (runs/*.json|csv, README.md, charts/, dashboard.html)
tests/             tests for src/qlab and the layout rules
scratch/           gitignored, local-only throwaway work. Never imported by committed code.
data/, .venv/, mlruns*   gitignored, per machine
```

Rules:
- **Every piece of research belongs to a study.** Before writing a new script, notebook or config,
  decide which study it serves. If none fits, create one:
  `uv run python tools/new_study.py <slug> --question "..." [--from <existing config> --variant <name>]`.
  Concept-learning topics are studies too, with a `learn-` prefix (`learn-returns-and-risk`).
- **Same question, new attempt = a new variant in the same study**, not a new study and not an edit:
  copy `configs/<old>.yaml` to `configs/<new-variant>.yaml`. **Never edit a config that already has
  logged runs** (the run records point at it). Add a row to the study's "Attempts" table.
- **Different question = a new study.** Reuse code by moving it into `src/qlab/` once two studies need
  it. Don't import from another study's folder, and don't copy-paste between studies.
- `tools/` is infrastructure, not research. Don't put analysis scripts there.
- **Names:** kebab-case for study slugs and variants (`alpha158-ablation`, `v2-no-volume`), checked by
  `qlab.check_slug`. No numbers in study folder names, so both PCs can create studies without
  colliding. Notebooks inside a study: `NN-topic.ipynb`.
- **Dead ends stay.** Set `status: abandoned` and write why under Conclusions. Don't delete a study
  that has logged runs. Statuses: `active | paused | done | abandoned`.
- Run scripts from the project root (`uv run python studies/<slug>/scripts/x.py`). Use `qlab.ROOT`,
  `qlab.DATA_DIR`, and `qlab.init()` instead of hard-coded or relative paths.
- `uv run pytest` checks the conventions: valid slugs and front matter, and every logged run filed
  under a study.

## Workflow

### Start of every session
1. `git pull` (ask the user first if the working tree has uncommitted changes).
2. Read `JOURNAL.md`, the "Current status" and "Next steps" sections at the top.
3. Skim `experiments/README.md` (all studies, their status and runs, from both machines).
4. If `uv.lock` or `pyproject.toml` changed: `uv sync`. On the Mac, run `./tools/fix_lightgbm_macos.sh` afterwards.
5. If `data/` is missing on this machine, download it (command in README.md).

### Running an attempt
- qrun configs: `uv run python tools/run_workflow.py studies/<slug>/configs/<variant>.yaml --note "<what it tests>"`.
  It names the MLflow experiment after the study, runs qrun, and exports the run to `experiments/`.
- Notebooks and scripts: record under the study, then export:
  ```python
  import qlab
  from qlib.workflow import R
  qlab.init()  # project data + shared MLflow DB, from any working directory
  with R.start(experiment_name="<study-slug>", recorder_name="<variant>"):
      ...  # train / predict / backtest, R.log_metrics(...), etc.
  ```
  then `uv run python tools/log_runs.py --note "..."`.
- A run exported as study `unsorted` was filed wrongly. Fix it by setting `study`/`variant` in its
  JSON and renaming the files to match (`uv run pytest` reports it).
- Notes can be edited later in `experiments/runs/*.json` (`"notes"`), then
  `uv run python tools/log_runs.py --dashboard-only`.

### End of every session
1. Update the study README (attempts table, conclusions, status).
2. Add a dated entry to `JOURNAL.md` (which studies, what was learned, run ids) and update
   "Current status" / "Next steps", so the other machine can pick up cold.
3. Run `uv run pytest`, then offer to commit and push. Work that isn't pushed doesn't exist on the
   other PC. Only commit and push with the user's OK.

## What goes in git (and what never does)

Committed: `pyproject.toml`, `uv.lock`, `.python-version`, `src/`, `tools/`, `tests/`, `studies/`
(clear large notebook outputs first), `experiments/`, `JOURNAL.md`, docs.

**Never committed** (gitignored, per-machine, rebuildable):

| Path | What | How to rebuild on another PC |
|---|---|---|
| `.venv/` | virtual env | `uv sync` |
| `data/` | Qlib market data (~320 MB) | download command in README.md |
| `mlruns.db`, `mlruns/` | MLflow store: absolute paths, pickles (~17 MB/run) | re-run the attempt; `experiments/runs/` already holds the results |
| `scratch/` | throwaway work | promote it into a study if it's worth keeping |
| `*.pkl`, `*.parquet`, model files, `*.zip` | large artifacts | regenerate |

The shared hook `.githooks/pre-commit` blocks these patterns and any file over 1 MB.
Enable it once per clone with `git config core.hooksPath .githooks` (`tools/check_env.py` warns if it's off).
Don't bypass it with `--no-verify`. If something big must be shared, ask the user
(options: regenerate it on the other PC, or put it in cloud storage and record the link in `JOURNAL.md`).

## Generated files: don't hand-edit

Everything in `experiments/` except `runs/*.json` notes is rebuilt from `experiments/runs/*.json`
and the study front matter. If a `git pull` conflicts on `experiments/README.md`, `dashboard.html` or
`charts/*.png`, take either side, then run `uv run python tools/log_runs.py --dashboard-only` and
commit. Run files are named `<date>_<study>__<variant>_<run-id8>`, so the two machines never collide.

## Environment rules

- uv only: `uv add <pkg>`, `uv remove <pkg>`, `uv run <cmd>`. Never `pip install`, never global installs.
- The project is itself an installable package (`src/qlab`, uv_build backend), installed in editable mode by `uv sync`.
- Python is pinned to 3.12 (`.python-version`, `requires-python <3.13`) because pyqlib has no 3.13 wheels.
- Keep code cross-platform: `pathlib` for paths, no shell-only scripts for shared tasks (write Python),
  open text files with `encoding="utf-8"`. `.gitattributes` forces LF line endings on both OSes.
- MLflow tracking is a local SQLite DB (`sqlite:///mlruns.db`). MLflow 3.x refuses the old
  `file:mlruns` store, so don't switch configs back to it.
- Health check on either machine: `uv run python tools/check_env.py`.

## Platform gotchas

- **Mac:** LightGBM needs `libomp`; `tools/fix_lightgbm_macos.sh` links it to the copy inside
  scikit-learn. Re-run it after any `uv sync` that reinstalls lightgbm.
- **Windows:** if `import lightgbm` or `import qlib` fails with a DLL error, the Microsoft Visual C++
  Redistributable (x64) is missing. Ask the user to install it; it's a system installer.
- **Windows:** Qlib uses multiprocessing (spawn). Scripts that call Qlib must keep work under
  `if __name__ == "__main__":`.
- The bundled CN dataset ends 2020-09-25. Backtests past that date have no data.
