---
title: "Learn gbdt from scratch"
status: active          # active | paused | done | abandoned
question: "Try to reproduce the LightGBM baseline (trees and backtest metrics) ourselves."
started: 2026-12-21
---

# Learn gbdt from scratch

## Question and hypothesis

What we expect to see and why. Which metric decides it (e.g. Rank IC, IR after costs).

## Attempts

One line per variant. A variant is one file in `configs/` (or one `recorder_name` for notebook runs).
Results are in the dashboard: `experiments/README.md`, section for this study.

| Variant | What changed vs. the previous attempt | Outcome |
|---|---|---|
| `lightgbm-reference` | starting point | |

## Conclusions

What we learned, including negative results. Fill in when the status becomes done or abandoned.

<!--
Folder layout (create subfolders only when needed):
  configs/<variant>.yaml   qrun configs, one per attempt. Never edit a config that already has
                           logged runs: copy it to a new variant name instead.
  notebooks/NN-topic.ipynb exploration and explanation (clear big outputs before committing)
  scripts/*.py             study-specific code; run from the project root
Shared helpers used by 2+ studies go in src/qlab/, not here.
-->
