---
title: "GBDT from scratch, tuned by hand"
status: active          # active | paused | done | abandoned
question: "Can a hand-written, hand-tuned GBDT beat the LightGBM baseline?"
started: 2026-12-21
---

# GBDT from scratch, tuned by hand

## Question and hypothesis

We write gradient-boosted trees ourselves (numpy only, no LightGBM), then tune the settings by hand.
Matching the baseline tree by tree is not a goal; the baseline is only the score to beat.

Everything except the model stays the same as in
[`baseline-lgbm-alpha158`](../baseline-lgbm-alpha158/README.md): Alpha158 features, CSI300, the same
train / valid / test periods and the same backtest. A difference in results then comes from the model.

**How we decide**

1. Tune on **valid** (2015-2016) only, by IC and Rank IC. To beat: IC 0.0620, Rank IC 0.0608
   (the model of run `c1ea90f6`, scored on valid).
2. Early stopping also uses valid, so valid scores are somewhat optimistic. Repeat the best settings
   with several random seeds before calling one better.
   How noisy one run is: `own-baseline` scored valid IC 0.0679, 0.0637 and 0.0624 with seeds 0, 1 and 2.
3. Backtest only the finalists on **test** (2017-2020). To beat: IC 0.046, IR 1.19 after costs.

## Plan

- [x] Data and buckets
- [x] Histograms and the best split
- [x] Grow one full tree
- [x] Boosting: many trees, learning rate, feature/row sampling, early stopping
- [ ] Tune on valid, repeat the best settings with several seeds (started: 4 attempts)
- [ ] Backtest the finalists on test

## Files

- `scripts/gbdt.py`: the model code.
- `notebooks/01-gbdt-from-scratch.ipynb`: runs it step by step.
- `scripts/tune.py`: tries one set of settings with several seeds, scores them on valid and logs the attempt:
  `uv run python studies/learn-gbdt-from-scratch/scripts/tune.py <new-name> --learning-rate 0.05 --note "..."`
- `configs/lightgbm-reference.yaml`: a copy of the baseline config. The notebook and `tune.py`
  read its dataset section.

## Attempts

Results are in the dashboard: `experiments/README.md`, section for this study.

| Variant | What changed vs. the previous attempt | Outcome |
|---|---|---|
| `lightgbm-reference` | Copy of the baseline config, the score to beat | Same as the baseline: IC 0.046, Rank ICIR 0.40, excess 10.6%/yr after costs, IR 1.19 (run `c1ea90f6`) |

Tuning attempts, **valid only** (test not looked at). Each is 3 seeds (0, 1, 2); "+/-" is the spread between
seeds. "Team" averages the three models' predictions, then scores them once.

| Variant | Changed vs. `own-baseline` | Valid IC | Valid Rank IC | Team IC | Trees | Run |
|---|---|---|---|---|---|---|
| `own-baseline` | nothing (the baseline's settings) | 0.0647 +/- 0.0029 | 0.0637 | 0.0680 | 24 | `2295b352` |
| `fewer-features` | `feature_share` 0.4 | 0.0635 +/- 0.0023 | 0.0630 | 0.0673 | 27 | `dbe9b6f4` |
| `strong-l1` | L1 x 3 | 0.0640 +/- 0.0012 | 0.0642 | 0.0658 | 48 | `dd7460ce` |
| `slow-learning` | `learning_rate` 0.05 | 0.0663 +/- 0.0007 | 0.0660 | 0.0671 | 103 | `4cc56021` |

## Conclusions

Preliminary (valid only):

- No setting clearly beats `own-baseline` on average: all four are within 0.003 IC of each other.
- A lower learning rate gives the steadiest results: much less spread between seeds.
- Averaging three seeds helped every setting, more than any change of settings did. The LightGBM number to beat
  is a single model, so a team is not a like-for-like comparison with it.
