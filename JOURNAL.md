# Research journal

Shared log for both machines (mac, windows). Newest entry first. Keep "Handoff", "Current status"
and "Next steps" up to date: they are the first thing read at the start of a session on either PC.
Experiment numbers live in [`experiments/README.md`](experiments/README.md). Reference runs by id.

## Handoff

<!-- Rewrite at the end of every session: which machine, when, and anything left half-done. -->
- Last session: **windows**, 2026-12-22.
- Unfinished work: none in `lightgbm-tuning` (done). None in `a-share-policy-search` (done).
- `a-share-policy-search` needs two new datasets on the other PC (`cn_data_2026`, `cn_fundamentals_2026`), but only to
  re-run it: `uv run python studies/a-share-policy-search/scripts/get_data.py`. Its models were trained on the user's
  course-server; the results are in the study's `results/` folder.
- **Mac, once, after pulling:** the study `learn-gbdt-from-scratch` was removed on purpose. Delete its local MLflow
  runs too, or `tools/log_runs.py` will export them again:
  `uv run python -c "import qlab; from mlflow import MlflowClient as C; c = C(tracking_uri=qlab.MLFLOW_URI); e = c.get_experiment_by_name('learn-gbdt-from-scratch'); e and c.delete_experiment(e.experiment_id)"`
- Next machine should: run `uv run python tools/sync_check.py`. No new packages.

## Current status

- Environment: uv + Python 3.12 + Qlib 0.9.7, verified on **mac** and **windows**.
- Data: Qlib CN daily bundle (1999-11 → 2020-09), local to each machine (not in git). Both PCs hold identical
  copies (fingerprint in `datasets.json`), and both reproduce the baseline.
- Layout: research lives in `studies/<slug>/` (one folder per question, one config per attempt),
  shared code in `src/qlab/`, tooling in `tools/`. Rules are in CLAUDE.md under "Where things go".
- Studies: `baseline-lgbm-alpha158` (done, runs `e688117a` mac, `24ca9136` windows);
  `lightgbm-tuning` (done, best settings in its `configs/slow-small-trees.yaml`, run `f4178870`).
- `a-share-policy-search`: done. Test 2021-2026 after costs: large caps (GRU, 30 CSI300 stocks) 13.5% a year with a -21% worst drawdown,
  all market (trees + nets, 100 stocks) 23.3% with -46%; CSI300 -1.6%, baseline recipe -0.4%. Runs `a1ed69ee`, `880dbc21`.
- Learning progress: plain-language guide to the baseline (`docs/how-the-baseline-works.md`), no concept notebooks yet.

## Next steps

1. `a-share-policy-search`: freeze both recipes and record their picks from now on (paper trading). 2021-2026 is
   used up as a test, so only new days can tell us more.
2. New study on the trading rules for CSI300, starting from `slow-small-trees`: better ranking barely reached the returns.
   In `a-share-policy-search` no trading rule stood out for CSI300 stocks. Choose on **valid** years.
3. Study `learn-returns-and-risk`: returns, volatility, Sharpe, drawdown on a few CSI300 stocks.
4. Study `learn-signals-and-ic`: what a signal/factor is; IC / Rank IC by hand vs Qlib's numbers.
5. Study `learn-backtest-mechanics`: walk through the baseline backtest (TopkDropout, costs, turnover).

---

## 2026-12-22 · windows · Policy search on 2013-2026 data

- New study `a-share-policy-search`: new data to 2026-12-21 with delisted companies, own trading simulator with A-share
  rules and costs, yearly re-trained models, chosen on 2013-2020, tested once on 2021-2026.
- Large caps, after costs: a GRU reading 60 days of prices made 13.5% a year against -1.6% for the CSI300 (IR 1.11, worst
  drawdown -21%). Run `a1ed69ee`. The best large-cap recipe without it: 7.8% (IR 0.70).
- All market: trees + nets made 23.3% against 7.1% for the average stock (IR 1.21, worst drawdown -46%). Run `880dbc21`.
- Baseline recipe re-trained every year: -0.4% (IR 0.15).
- Both winners were weaker in 2024-2026 than in 2021-2023. No live or paper trading yet.
- First results (45% a year above the market) were thrown away: missing company sizes revealed which companies would be
  delisted later. Now guarded by a coverage check in `features.py`.
- Copying to the course-server: use `scp` and compare checksums. A redirect through `ssh` cut files at 100 KB.
- BaoStock blocked the course-server's address after too many parallel downloads. Do not use it for bulk downloads.

## 2026-12-22 · windows · LightGBM tuned

- `lightgbm-tuning`: 40 random settings on two validation periods, top 5 confirmed with 5 new seeds, one test.
- `slow-small-trees` (learning rate 0.038, 29 leaves) against the baseline settings on test, 5 seeds each:
  IC 0.0547 vs 0.0457 (5 of 5 seeds), excess return 11.5% vs 10.2% per year and IR 1.36 vs 1.16 (4 of 5 seeds, within noise).
- Lower learning rate is what helps; the other settings matter little.
- Memory: Qlib starts one data-loading process per core. Scripts that run backtests in parallel need
  `qlab.init(kernels=1)`, or a 32 GB PC runs out of memory.

## 2026-12-22 · windows · Windows PC set up, baseline reproduced

- Installed the locked environment (211 packages), downloaded `cn_data`: fingerprint matches the Mac's (27,130 files).
- Baseline re-run `24ca9136` equals the Mac's `e688117a`: same returns, risk and IC to six decimals (Rank ICIR
  differs by 0.000003). It took 4 min here, partly because the data files were read for the first time.
- Network: direct access to pypi.org and GitHub downloads needs Clash TUN on, and no `HTTPS_PROXY` in Claude's settings.

## 2026-12-22 · mac · Baseline guide, dashboard columns

- `docs/how-the-baseline-works.md`: plain-language guide to the baseline (features, trees, scores, metrics).
- Dashboard (`tools/log_runs.py`): new Valid IC / Valid Rank IC columns; the older IC columns are now labelled "Test".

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
