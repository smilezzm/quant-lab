# Research journal

Shared log for both machines (mac, windows). Newest entry first. Keep "Handoff", "Current status"
and "Next steps" up to date: they are the first thing read at the start of a session on either PC.
Experiment numbers live in [`experiments/README.md`](experiments/README.md). Reference runs by id.

## Handoff

<!-- Rewrite at the end of every session: which machine, when, and anything left half-done. -->
- Last session: **mac**, 2026-12-11. Ended cleanly: everything committed and pushed.
- Unfinished work: none.
- Next machine should: run `uv run python tools/sync_check.py`.

## Current status

- Environment: uv + Python 3.12 + Qlib 0.9.7, verified on **mac**. **windows not set up yet.**
- Data: Qlib CN daily bundle (1999-11 → 2020-09), local to each machine (not in git). Fingerprint
  recorded on mac in `datasets.json` (upstream version 2024-05-22). Windows copy not verified yet.
- Layout: research lives in `studies/<slug>/` (one folder per question, one config per attempt),
  shared code in `src/qlab/`, tooling in `tools/`. Rules are in CLAUDE.md under "Where things go".
- Studies: `baseline-lgbm-alpha158` (done, run `e688117a`).
- Learning progress: environment only, no concept notebooks yet.

## Next steps

1. Set up the Windows PC (README.md → "First-time setup"), then `tools/data.py verify` (same data?),
   `tools/check_env.py`, `tools/sync_check.py`. Re-run `studies/baseline-lgbm-alpha158/configs/csi300.yaml`
   and compare with `e688117a` (the Mac reproduces it exactly; Windows is unknown).
2. Study `learn-returns-and-risk`: returns, volatility, Sharpe, drawdown on a few CSI300 stocks.
3. Study `learn-signals-and-ic`: what a signal/factor is; IC / Rank IC by hand vs Qlib's numbers.
4. Study `learn-backtest-mechanics`: walk through the baseline backtest (TopkDropout, costs, turnover).

---

## 2026-12-11 · mac · Two-PC safeguards

- `tools/sync_check.py`: one start/end-of-session check (git ahead/behind/dirty + per-clone settings,
  venv vs lock, LightGBM, Windows UTF-8 mode, data fingerprints, unexported runs, tests, journal reminder).
- Data pinned: `datasets.json` + `tools/data.py` (record / verify / source). cn_data fingerprint
  `0ee46a84…`, 27,130 files; upstream ETag recorded so a changed "latest" zip is detectable.
- `tools/check_lock.py` + `tests/test_cross_platform.py`: every package must have wheels for both
  OSes; Windows-safe file names, no case collisions, no symlinks, no absolute home paths, ASCII-only
  YAML (Qlib reads configs with the OS encoding).
- CLAUDE.md: two-PC playbook (WIP handoff, conflict rules per file, adding/upgrading packages,
  new datasets, data mismatch, cross-machine results, secrets, notebooks), cross-platform code rules,
  research hygiene. Windows setup now sets PYTHONUTF8, `core.longpaths`, short clone path.
- Kept the repo lean: `experiments/dashboard.html` is now local-only (it duplicated the PNGs and CSV
  data, ~100 KB per rebuild in git history); temp files (`*.orig`, logs, caches, `scratch/`) are
  blocked by `.gitignore`, the hook and a test. No placeholder files.

## 2026-12-11 · mac · Study-based layout

- Reorganized by research question: `studies/<slug>/` (README with front matter, `configs/<variant>.yaml`,
  `notebooks/`, `scripts/`), shared package `src/qlab` (`import qlab`, `qlab.init()`), tooling moved
  `scripts/` → `tools/`, baseline config moved `workflows/lgbm_alpha158_csi300.yaml` →
  `studies/baseline-lgbm-alpha158/configs/csi300.yaml`. Older entries below use the old paths.
- `tools/new_study.py` scaffolds a study; `run_workflow.py` names the MLflow experiment after the
  study; the dashboard is grouped by study with one chart each; run files are now
  `<date>_<study>__<variant>_<id8>`. `tests/test_layout.py` checks the conventions.
- End-to-end trial (throwaway study, deleted afterwards): the run was filed correctly, and the
  baseline re-ran **bit-identically** on the Mac.

## 2026-12-11 · mac · Cross-PC logging and dashboard

- Added a git-friendly experiment log: `scripts/log_runs.py` exports each MLflow run to
  `experiments/runs/*.json` + daily `*.csv`, and builds `experiments/README.md`,
  `equity_curves.png`, `dashboard.html`. `scripts/run_workflow.py` = qrun + log in one step.
- Added `CLAUDE.md` / `AGENTS.md` (two-PC rules), shared pre-commit hook blocking big files,
  `.gitattributes` (LF everywhere), Windows setup steps in README.
- Exported the baseline run `e688117a`.

## 2026-12-08 · mac · Environment setup + baseline

- Installed uv; project venv with Python 3.12, Qlib 0.9.7, pandas 3.1, numpy 2.5 (all locked in `uv.lock`).
- Fixed LightGBM's missing `libomp` on macOS without Homebrew (`scripts/fix_lightgbm_macos.sh`).
- MLflow 3.18 refuses the old file store, so tracking moved to `sqlite:///mlruns.db`.
- Baseline `e688117a`: Alpha158 → LightGBM → TopK(50)/Dropout(5) on CSI300, test 2017-01 → 2020-08.
  IC 0.046, Rank ICIR 0.40, excess return after costs 10.6%/yr, IR 1.19, max DD −10%.
  In line with Qlib's published benchmark, so pandas 3 / numpy 2 are compatible.
