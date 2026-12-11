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
in this repo: `JOURNAL.md` for progress and handoff, study READMEs for findings, this file for rules.

## Session routine

**Start:** `uv run python tools/sync_check.py`, then fix what it reports, usually in this order:
1. `git pull` (ask the user first if there are uncommitted changes).
2. Read `JOURNAL.md`: "Handoff", "Current status", "Next steps". If the handoff names unfinished work
   on the other PC in the study you're about to touch, tell the user before changing it.
3. `uv sync` if the venv is out of date (Mac: then `./tools/fix_lightgbm_macos.sh`).
4. Missing or mismatched data: see `tools/data.py verify` and the playbook below.

**End:**
1. Export runs (`tools/log_runs.py`), update the study README (attempts table, conclusions, status).
2. Add a dated `JOURNAL.md` entry, rewrite "Handoff" (machine, date, what's unfinished and where it
   stands) and update "Current status" / "Next steps", so the other PC can pick up cold.
3. `uv run python tools/sync_check.py` until only "uncommitted"/"ahead" remain.
4. Review `git status` and `git diff --cached --stat`: every new tracked file must have a purpose
   (code, config, study notes, run record, docs). Then offer to commit and push. Unpushed work doesn't
   exist on the other PC. Only commit and push with the user's OK.

## Where things go

```
src/qlab/          shared Python code, imported as `import qlab` (installed by `uv sync`)
tools/             project tooling only (check_env, sync_check, data, check_lock, new_study,
                   run_workflow, log_runs, mac fix)
studies/<slug>/    ONE folder per research question or learning topic, holding all its work:
  README.md          front matter (title, status, question, started) + attempts table + conclusions
  configs/<variant>.yaml   one qrun config per attempt
  notebooks/NN-topic.ipynb
  scripts/*.py       study-specific code
experiments/       GENERATED run log + dashboard: runs/*.json|csv, README.md, charts/ are tracked;
                   dashboard.html is built locally and gitignored
datasets.json      tracked manifest: how to get each dataset + its fingerprint
tests/             convention + cross-platform guards (`uv run pytest`)
scratch/           gitignored, local-only throwaway work. Never imported by committed code.
data/, .venv/, mlruns*   gitignored, per machine
```

- **Every piece of research belongs to a study.** If none fits, create one:
  `uv run python tools/new_study.py <slug> --question "..." [--from <existing config> --variant <name>]`.
  Concept-learning topics are studies too, with a `learn-` prefix (`learn-returns-and-risk`).
- **Same question, new attempt = a new variant in the same study**: copy `configs/<old>.yaml` to
  `configs/<new-variant>.yaml`. **Never edit a config that already has logged runs** (the run records
  point at it). Add a row to the study's "Attempts" table.
- **Different question = a new study.** Code that two studies need moves into `src/qlab/`. Don't import
  from another study's folder, and don't copy-paste between studies.
- `tools/` is infrastructure, not research.
- **Names:** kebab-case for study slugs and variants (checked by `qlab.check_slug`). No numbers in study
  folder names, so both PCs can create studies without colliding. Notebooks: `NN-topic.ipynb`.
- **Dead ends stay.** Set `status: abandoned` and write why. Statuses: `active | paused | done | abandoned`.
- Run scripts from the project root. Use `qlab.ROOT`, `qlab.DATA_DIR`, `qlab.init()`, never absolute paths.

## Running an attempt

- qrun configs: `uv run python tools/run_workflow.py studies/<slug>/configs/<variant>.yaml --note "<what it tests>"`.
- Notebooks and scripts: record under the study, then export with `uv run python tools/log_runs.py --note "..."`:
  ```python
  import qlab
  from qlib.workflow import R
  qlab.init()  # project data + shared MLflow DB, from any working directory
  with R.start(experiment_name="<study-slug>", recorder_name="<variant>"):
      ...
  ```
- A run exported as study `unsorted` was filed wrongly: set `study`/`variant` in its JSON and rename its
  files to match (`uv run pytest` reports it). Notes can be edited in `experiments/runs/*.json`, then
  `uv run python tools/log_runs.py --dashboard-only`.

## Two-PC playbook

| Situation | What to do |
|---|---|
| Leaving a PC mid-task | Commit even unfinished work (message starts with `WIP:`), push with the user's OK, and write in "Handoff" exactly what's half-done and the next command to run. |
| `git pull` conflicts | `experiments/README.md`, `charts/*`: take either side, then `uv run python tools/log_runs.py --dashboard-only`. `JOURNAL.md`: keep both entries (newest first) and merge the Handoff/status by hand. `uv.lock`: take theirs, re-run `uv add`/`uv remove` for your change, `uv lock`. Run files never collide. Anything else: ask the user. |
| Both PCs worked on the same study | Expected to be rare. Prefer working on different studies at once. If it happens, merge the study README by hand and keep every run; runs are distinguished by the `machine` field. |
| Adding a package | `uv add <pkg>` (never pip). Then `uv run python tools/check_lock.py`: every package needs a prebuilt wheel for **both** windows and mac, since a source build on Windows usually fails. Commit `pyproject.toml` + `uv.lock` together with a message naming the package and why; note "run `uv sync`" in Handoff. |
| Platform-specific package (GPU torch, CUDA, MPS, Windows-only tools) | Ask the user first. It needs platform markers / per-OS sources in `pyproject.toml`, and code must still run on the other PC without it. |
| Upgrading packages (`uv lock --upgrade`, version bumps) | Only with the user's OK, as its own commit. Afterwards re-run the baseline study on this PC and check the metrics still match; record the result in the journal. |
| New dataset (download, API pull, derived/cleaned data) | Put it under `data/<name>/`. Create it with a committed command or script (in the study's `scripts/` or `src/qlab/`), never by hand. Then `uv run python tools/data.py record <name> --path data/<name> --get "<command>" [--source URL] --description "..."` and commit `datasets.json`. On the other PC: run the `get` command, then `tools/data.py verify`. |
| Data differs between machines (`verify` says MISMATCH) | Don't compare results across PCs. Check the upstream with `tools/data.py source <name>`. Tell the user and record it in the journal. Options: re-download on both, copy the data folder over (USB/cloud, never git), or re-record as a new dataset name. |
| Same config gives different numbers on the two PCs | Record it in the journal (run ids, both machines). Compare attempts using runs from the **same** machine, shown in the dashboard's Machine column. Check data fingerprints first. |
| Need a run's big outputs (predictions, positions) on the other PC | Re-run the attempt there. MLflow artifacts are per machine. For a small derived result (under 1 MB, e.g. a summary CSV) a study script may write it into the study folder and commit it. |
| API keys / tokens (Tushare, brokers, LLM APIs) | Never in git, notebooks or configs. Put them in `.env` (gitignored) on each PC and read them with `os.environ`. When the first key is introduced, create `.env.example` listing the variable *names* only. |
| Committing a notebook | Restart and run all first, so it runs top to bottom on the other PC. Keep it under 1 MB. Clear outputs that show local paths, tracebacks or secrets. |
| Renaming or moving files | `git mv`, never rename by case only (Mac and Windows disks ignore case), update references, run `uv run pytest`. |
| Disk filling up | Local `mlruns/` can be pruned once runs are exported (`tools/sync_check.py` shows unexported ones). Never delete `experiments/` records. |

## Temporary files

- Throwaway work goes in `scratch/` (gitignored) or outside the repo (an agent's own scratchpad).
  Delete trial studies, test runs and planted test files when done, including their MLflow runs.
- Don't commit placeholders "for later" (empty templates, `.gitkeep` in folders nothing uses yet).
- Generated files are tracked only when GitHub readers need them (`experiments/README.md`, `charts/`).
  Anything else regenerable (`dashboard.html`, caches) stays local.
- `.gitignore`, the pre-commit hook and `tests/test_cross_platform.py` block caches, logs, editor
  backups, merge leftovers (`*.orig`), `scratch/`, `.env` and the local dashboard. Never force them in.

## Cross-platform code rules

- `pathlib` for paths, joined from `qlab.ROOT`. No absolute or home-relative paths in committed files.
- Open text files with `encoding="utf-8"` (and `newline="\n"` when writing). Keep YAML configs ASCII-only:
  Qlib reads them with the OS default encoding, which isn't UTF-8 on many Windows setups.
- Shared tasks are Python scripts, not shell scripts. Docs show `uv run python ...` commands, which work
  in zsh, PowerShell and Git Bash alike.
- Scripts that use Qlib keep their work under `if __name__ == "__main__":`. Windows multiprocessing
  re-imports the module.
- File names: lowercase, no spaces, no `<>:"|?*\`, no Windows reserved names (`con`, `nul`, `aux`...),
  no symlinks, repo-relative path under 150 characters.
- `uv run pytest` enforces most of this (`tests/test_cross_platform.py`).

## Research hygiene

- Set seeds explicitly in new configs (e.g. `seed` in LightGBM kwargs), so re-runs are comparable.
- Choose between variants on the **valid** segment. The dashboard shows test-period metrics; treat the
  test period as a final check, not something to tune on, and say so when reporting a "best" variant.
- Log negative and failed attempts too. They're results.
- The bundled CN dataset ends 2020-09-25. Backtests past that date have no data.

## What goes in git (and what never does)

Committed: `pyproject.toml`, `uv.lock`, `.python-version`, `src/`, `tools/`, `tests/`, `studies/`,
`experiments/`, `datasets.json`, `JOURNAL.md`, docs.

**Never committed** (gitignored, per-machine, rebuildable): `.venv/` (`uv sync`), `data/` (`datasets.json`
says how to get it), `mlruns.db` + `mlruns/` (re-run; results are in `experiments/runs/`), `scratch/`,
`.env`, editor settings, `experiments/dashboard.html`, temporary files (see above), `*.pkl` / `*.parquet` /
model files / `*.zip`.

The shared hook `.githooks/pre-commit` blocks these patterns and any file over 1 MB. Don't bypass it with
`--no-verify`. If something big must be shared, ask the user (regenerate on the other PC, or cloud
storage with the link recorded in `JOURNAL.md`).

## Environment rules

- uv only: `uv add`, `uv remove`, `uv run`. Never `pip install`, never global installs.
- The project is an installable package (`src/qlab`, uv_build), installed in editable mode by `uv sync`.
- Python is pinned to 3.12 (pyqlib has no 3.13 wheels). uv must be >= 0.13 (`[tool.uv] required-version`).
- MLflow tracking is a local SQLite DB (`sqlite:///mlruns.db`). MLflow 3.x refuses `file:mlruns`.
- Per-clone git settings (each PC, once): `core.hooksPath .githooks`, `pull.rebase false`, and on
  Windows `core.longpaths true`. `tools/sync_check.py` reports any that are missing.
- Deep environment check (loads Qlib, trains a tiny model): `uv run python tools/check_env.py`.

## Platform gotchas

- **Mac:** LightGBM needs `libomp`; `tools/fix_lightgbm_macos.sh` links it to scikit-learn's copy.
  Re-run it after any `uv sync` that reinstalls lightgbm.
- **Windows:** DLL errors importing lightgbm/qlib mean the Microsoft Visual C++ Redistributable (x64) is
  missing. Ask the user to install it.
- **Windows:** recommend `PYTHONUTF8=1` as a user environment variable (Python UTF-8 mode). Clone to a
  short path such as `C:\dev\quant-lab`.
