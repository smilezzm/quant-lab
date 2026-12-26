# Research journal

Shared log for both machines (mac, windows). Newest entry first. Keep "Handoff", "Current status"
and "Next steps" up to date: they are the first thing read at the start of a session on either PC.
Experiment numbers live in [`experiments/README.md`](experiments/README.md). Reference runs by id.

## Handoff

<!-- Rewrite at the end of every session: which machine, when, and anything left half-done. -->
- Last session: **mac**, 2026-12-25.
- Unfinished work: none. `a-share-policy-search` rounds 4 and 5 are finished. Their recipes are the fifth and sixth paper trading accounts
  ("All market, round 4" and "Small account of 100,000 CNY"), both with first orders on 2026-12-29. To check: the email after Monday
  2026-12-28 should list their first orders (about 30 purchases for the small one), Tuesday's their first result.
- The first version of round 5 (commit `b4f607c`) had a flaw: ties among the best scores. Use only the numbers in `small-account.md` now.
- **Paper trading runs by itself** on the course-server (`~/quant-paper`, cron every two hours) and sends an email for every trading day and a summary every Saturday.
  How to look, stop or change it: the table in the study README, "How to run it again". Now and then copy
  `repo/studies/a-share-policy-search/results/paper/` from there into this repo (without `auto.*`) and commit it, and copy
  `repo/data/cn_snapshots_live/` and `cn_days_live/` too (not in git, on **mac** up to 2026-12-25; lost snapshots cannot be fetched again).
- Large files on that server were moved from `/tmp` to the big disk on 2026-12-25:
  `/data/course-storage-20261201/<login>/<login>-llamafactory/quant-lab`
  (`training/`: data, model inputs, predictions; `live/`: used by paper trading). The odd folder is the only place there we may
  write to; the course staff manage it. The frozen models and all results are also in the server's home, `~/quant-results`
  (checksums in `frozen.sha256`). Rebuilding the rest takes `get_data.py`, `panel.py` and `features.py`.
- **The GitHub repository is public**: no student number, email address, server login or key in any committed file (`<login>` stands
  for the server account).
- `lightgbm-tuning` is done.
- `a-share-policy-search` needs two new datasets on the other PC (`cn_data_2026`, `cn_fundamentals_2026`), but only to
  re-run it: `uv run python studies/a-share-policy-search/scripts/get_data.py`. Its models were trained on the user's
  course-server; the results are in the study's `results/` folder.
- Next machine should: run `uv run python tools/sync_check.py`. No new packages.

## Current status

- Environment: uv + Python 3.12 + Qlib 0.9.7, verified on **mac** and **windows**.
- Data: Qlib CN daily bundle (1999-11 → 2020-09), local to each machine (not in git). Both PCs hold identical
  copies (fingerprint in `datasets.json`), and both reproduce the baseline.
- Layout: research lives in `studies/<slug>/` (one folder per question, one config per attempt),
  shared code in `src/qlab/`, tooling in `tools/`. Rules are in CLAUDE.md under "Where things go".
- Studies: `baseline-lgbm-alpha158` (done, runs `e688117a` mac, `24ca9136` windows);
  `lightgbm-tuning` (done, best settings in its `configs/slow-small-trees.yaml`, run `f4178870`).
- `a-share-policy-search`: automatic paper trading, first orders 2026-12-24 (fifth and sixth account 2026-12-29). Test 2021-2026 after costs: large caps (GRU, 30 CSI300 stocks) 13.5% a year, worst
  drawdown -21%, IR 1.11; all market, new (own-move nets + risk model, about 290 stocks) 16.9%, -35%, IR 1.80, but only for accounts of
  10 million CNY and more; **newest (round 4: the same idea, recent years count much more) about 20%, -35%, IR about 2.4**;
  all market, old (trees + nets, 100 stocks) 23.3%, -46%, IR 1.21. CSI300 -1.6%. Runs `a1ed69ee`, `5b78a192`, `88cb8b7f`, `880dbc21`.
- **Small account (100,000 CNY, main board only), round 5:** 22% a year after costs in 2021-2026 against 6.7% for the average stock, worst
  drawdown -26%, IR 1.57, each year traded with a recipe chosen before it. Recipe for 2027: 30 stocks, `fresh2` + round 1, decided once a
  week, sold when out of the best 35%. In paper trading. Large caps: round 2's GRU stays. Runs `34338a2d`, `4c6dd8fe`.
- Learning progress: plain-language guide to the baseline (`docs/how-the-baseline-works.md`), no concept notebooks yet.

## Next steps

1. `a-share-policy-search`: read the reports; compare the pretend accounts after some months. No more tuning on 2021-2026: after five
   rounds only new days can tell more.
2. New study on the trading rules for CSI300, starting from `slow-small-trees`: better ranking barely reached the returns.
   In `a-share-policy-search` no trading rule stood out for CSI300 stocks. Choose on **valid** years.
3. Study `learn-returns-and-risk`: returns, volatility, Sharpe, drawdown on a few CSI300 stocks.
4. Study `learn-signals-and-ic`: what a signal/factor is; IC / Rank IC by hand vs Qlib's numbers.
5. Study `learn-backtest-mechanics`: walk through the baseline backtest (TopkDropout, costs, turnover).

---

## 2026-12-25 · mac · Small account corrected and added to paper trading

- **Flaw found in round 5 while preparing paper trading:** the ranking used `round3.blend`, which caps the best scores, so about 18 stocks a day
  shared the top value and were bought in the order of their codes. Fixed with `small.ranking`; everything after the training was run again with
  unchanged rules. Rounds 1 to 4 are not affected (they hold far more stocks than are tied).
- The result hardly moved: 21.9% a year, 14.2 points above the average stock, IR 1.57, worst drawdown -26%, all 30 lives ahead, 8.5 points with
  double costs. **The recipe for 2027 changed** from 12 stocks checked daily to 30 stocks decided once a week. Runs `34338a2d`, `4c6dd8fe`.
- The plain second simulator found one more difference: a stock exactly on the selling line, rounded differently. Same rounding, same result.
- Added as the sixth paper trading account, first orders 2026-12-29. Rehearsed on a copy; the other five accounts did not change by a byte.
- Lesson: look at the raw ranking (are there ties?) before trusting a rule that buys only a few stocks.

## 2026-12-25 · mac · Policy search, round 5: an account of 100,000 CNY

*(Numbers of the first version. Corrected in the entry above.)*

- Question (from the user): the recipes were made for 10 million CNY; what is best with only 100,000? Rules and verdict written first.
- What changes: main board only (ChiNext asks for 100,000 CNY on average over 20 days and two years of experience, STAR for 500,000), 5 CNY
  minimum fee per order, lots of 100 shares, 5 to 30 stocks at most. New simulator `scripts/small.py`; a second plain one agrees with it.
- Against luck, every recipe is traded in 30 parallel lives, each with a different fifth of all stocks hidden. Five new kinds of models trained.
- **All main board stocks pass:** 22% a year against 6.7% for the average stock, IR 1.59, worst drawdown -29%, all 30 lives ahead, +8.5
  points with double costs. The old scores chosen the same way: IR 1.03; round 1's recipe as it was: 0.38. Run `ea763892`.
- **Large caps fail:** IR 0.67 against 0.78 for round 2's GRU at this size. Run `12c3ede4`.
- Lessons: patience pays (sell only when a stock leaves the best third); slower targets (`slow2`, 10 to 40 days) are the best new idea; plain
  return targets, market brakes and splitting the money in two do not help. Below 50,000 CNY the minimum fee eats the gain.
- The recipe for 2027 shows 42% a year in hindsight. That is the glow of having been chosen; expect about 14 points above the average stock.
- Paper trading looked at, not changed: running well, two days recorded, all four accounts within about 3 points of their benchmarks.

## 2026-12-25 · mac · Policy search, round 4: recent years count more

- Question (from the user): so much happened in recent years, is it enough to lean on data before 2020? The models were already
  re-trained every year, but every old day counted as much as a recent one, and recipes were chosen on 2013-2020 only.
- A net that stopped learning in 2020 loses 22 to 25% of its skill by 2026, and keeps the rest.
- 11 new designs, and a new way to choose: each year 2021-2026 is traded with the winner of the five years before it. Rules and
  verdict were written before any training.
- **All market passes:** halving a day's weight in training every 2 years gives IR 2.59 with the planned three random starts, 2.42 with
  six (the fairer number), against 1.80. Same worst drawdown (-35%). Most of the gain is saved trading cost. Run `88cb8b7f`.
- **Large caps fail:** IR 0.70 against 1.11 for round 2's GRU, which stays. Run `5773912f`.
- Using *only* the last 5 years was among the worst; so were a bonus for the top stocks and faster targets. Longer price history,
  market-state inputs and re-training twice a year brought little.
- Checks: scrambling all prices after New Year 2023 leaves that year's scores unchanged, so no leak; neighbouring settings form a
  smooth hill; it survives double costs and orders one day late. With 1 million CNY round 1's recipe is still better.
- The course-server is now reached through the VPN only; the detour through the Windows PC is retired.
- Added to paper trading as a fifth account, "All market, round 4", with its own later start (2026-12-29) and in the emails. Rehearsed on
  a copy first; the four old accounts and their records did not change.
- Lesson: two sessions used the same folder. One copied the records from the server while the other had just extended
  `frozen.sha256` here, and the older list came back. Copy `results/paper/` from the server only when nobody is changing it.

## 2026-12-23 · mac · Policy search, round 3: steadier all-market recipe, paper trading

- New: nets that learn each stock's **own move** (without shared market movements), and a portfolio that weighs every score
  against risk and trading cost. Chosen on 2013-2020; the rules for replacing an old recipe were written before the look at 2021-2026.
- All market: IR 1.80 against 1.21 for the old recipe, worst drawdown -35% against -46%, but a lower return (16.9% against
  23.3% a year). It replaces the old one for accounts of 10 million CNY and more. With 1 million, minimum fees and
  100-share lots eat it: 1.7 points above the average stock, the old recipe keeps 15.6. Run `5b78a192`.
- Large caps: IR 0.79 against 1.11, so the old GRU stays. On 2013-2020 the new one had looked twice as good. Run `6995ddbe`.
- Bug found and fixed before choosing: the portfolio's cost estimate shrank as the pretend account grew, so it overtraded.
  `checks.py restart` now guards against it. Rounds 1 and 2 were not affected.
- Checks passed: inputs unchanged when the future is deleted, results recomputed from holdings, signal fades smoothly.
- Paper trading made automatic (`paper_auto.py`, `paper_mail.py`, `live_data.py`). Found on the way: the ST guess had been nearly
  blind since the rule change of July 2026 and share counts were eight months old. Both now come from a daily snapshot of public quotes,
  for paper trading only; the start moved to 2026-12-24.
- Daily email on the user's wish: results, trades with prices, next orders with scores. New files per day: `trades-*`, `scores-*`.
- Second price source for paper trading (`backup_days.py`), because the main one is late on about one day in ten and was stuck
  after 2026-12-21. Same prices on all 5,200 stocks where both exist. The first list, for 2026-12-24, was made with it in time.
  Eastmoney stopped answering the server after a fast test, so the backup uses Tencent, slowly.
- Checked before the start: frozen models give exactly the training scores, and a trial replay of 139 days ran without gaps.
  A trial list held 16 ST stocks, which led to the fix above. The large-cap round 3
  account also uses a volatility brake, which helped on 2013-2020 but not on 2021-2026.
- The Mac reaches the course-server through the university VPN or through the Windows PC. Both can be down at once, so start long jobs
  detached.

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
