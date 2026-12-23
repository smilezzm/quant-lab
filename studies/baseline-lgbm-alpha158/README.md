---
title: "Baseline: LightGBM on Alpha158 (CSI300)"
status: done
question: "Does Qlib's reference pipeline reproduce its published benchmark in our environment?"
started: 2026-12-08
---

# Baseline: LightGBM on Alpha158 (CSI300)

## Question and hypothesis

Qlib publishes benchmark numbers for LightGBM on the Alpha158 feature set (CSI300, test 2017–2020).
If our environment (pandas 3.1, numpy 2.5, MLflow 3.18) is sound, we should land close to them.
Deciding metrics: IC / Rank ICIR and excess return after costs.

## Attempts

| Variant | What changed vs. the previous attempt | Outcome |
|---|---|---|
| `csi300` | Qlib's reference config; MLflow store switched to SQLite | IC 0.046, Rank ICIR 0.40, excess 10.6%/yr after costs, IR 1.19 (Mac run `e688117a`, Windows run `24ca9136`) |

## Conclusions

Matches Qlib's published benchmark, so the environment is trustworthy, and this is the reference
point for later studies. A re-run on the same Mac (2026-12-11) reproduced every metric exactly. Windows
(2026-12-22, run `24ca9136`) gives the same returns, risk and IC to six decimals; only Rank ICIR differs, by
0.000003. Results from the two PCs can be compared.

Pipeline: Alpha158 (158 price/volume factors) → LightGBM regressor predicting next-day return →
TopK-Dropout strategy (hold the top 50, swap at most 5 per day) with A-share costs and limit rules.

New to this? [`docs/how-the-baseline-works.md`](../../docs/how-the-baseline-works.md) explains every step in plain language.
