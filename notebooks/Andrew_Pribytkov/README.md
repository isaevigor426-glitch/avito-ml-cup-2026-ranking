# Pointwise CatBoost — base9 experiments

**Andrew Pribytkov** · [@AndrewPrib](https://github.com/AndrewPrib)

This workstream evaluates binary pointwise learning as an alternative to the
official CatBoostRanker with YetiRank. `CatBoostClassifier` minimises Logloss;
feed IDs remain available for grouped validation metrics. Predictions use
`RawFormulaVal`, with larger scores ranked first inside a feed.

## Files

| File | Content |
|---|---|
| [catboost_pointwise_base9_grid.ipynb](catboost_pointwise_base9_grid.ipynb) | Original executed Colab notebook, including embedded baseline and pointwise scripts, smoke test, grid search, saved metric tables and plots, and partial larger-scale run. |
| [results.csv](results.csv) | Original metric table for all 13 configurations. |
| [best_run.json](best_run.json) | Selected configuration and metrics. |
| [config.json](config.json) | Original run configuration and dataset counts. |

## Experiment protocol

- Features: `f1`–`f5`, `embedding_dot`, `embedding_cosine`, `embedding_missing`, `category_id`.
- Training: 50,000 feeds, 3,896,275 candidates; validation: 10,000 feeds, 962,187 candidates.
- Search: depths 4/6/8, learning rates 0.05/0.15, L2 3/10, plus the reference (6, 0.4, 5).
- GPU: NVIDIA Tesla T4; seed 666; maximum 1,000 trees; selection by validation NDCG@30.

| Configuration | Depth | Learning rate | L2 | Trees | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| trial_00 | 6 | 0.4 | 5 | 99 | 0.345924 | 0.211424 | 0.281592 |
| trial_11 (selected) | 8 | 0.15 | 3 | 130 | 0.347386 | 0.212542 | 0.283863 |

All 13 runs completed. The selected configuration increased full-list NDCG by
0.001462 and NDCG@30 by 0.002271 relative to trial_00 on the same validation
subset. The standalone public score was **0.33691636124528657**, as reported
by the team after submission. The saved notebook itself ends during data
preparation for the 100k-training-feed experiment; it does not contain a
completed larger-scale run or test submission output.

## Reproduction

Open the notebook in Google Colab, enable a GPU, and place the organisers'
`competition.zip` (or its extracted `competition/` folder) in
`MyDrive/avito_hackathon/`. Follow the notebook's setup and data preparation
sections. The embedded code creates the Python scripts. The original run uses
Python 3.11 and CatBoost 1.2.10. Enable `RUN_GRID` and keep the recorded
50k/10k limits. Set `RUN_FULL` and `RUN_SUBMISSION` to `False` when reproducing
the grid alone; the preserved notebook has these flags enabled for subsequent
experiments.

The dataset, trained checkpoints and candidate-level predictions are not
included in this contribution. The partial validation metrics must not be
compared directly to full-validation results. The later 23-feature pointwise
model and final 63/27/10 blend are documented in
[Igor Isaev's workstream](../Isaev_Igor/README.md).
