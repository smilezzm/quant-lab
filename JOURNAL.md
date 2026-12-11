# Research journal

Shared log for both machines (mac, windows). Newest entry first. Keep "Current status" and
"Next steps" up to date: they are the first thing read at the start of a session on either PC.
Experiment numbers live in [`experiments/README.md`](experiments/README.md). Reference runs by id.

## Current status

- Environment: uv + Python 3.12 + Qlib 0.9.7, verified on **mac**. **windows not set up yet.**
- Data: Qlib CN daily bundle (1999-11 → 2020-09), local to each machine (not in git).
- Experiments: 1 baseline run (`e688117a`, LightGBM + Alpha158 on CSI300).
- Learning progress: environment only, no concept notebooks yet.

## Next steps

1. Set up the Windows PC (README.md → "First-time setup", Windows column) and run
   `scripts/check_env.py` there. Optionally re-run the baseline to confirm the same metrics.
2. Notebook 01: returns, volatility, Sharpe, drawdown on a few CSI300 stocks.
3. Notebook 02: what a signal/factor is, and IC / Rank IC, computed by hand vs Qlib's numbers.
4. Notebook 03: walk through the baseline backtest (TopkDropout, costs, turnover).

---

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
