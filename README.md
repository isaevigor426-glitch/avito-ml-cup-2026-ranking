# Avito ML Cup 2026 — Personalised Feed Ranking

**Public NDCG 0.356257** · **Validation NDCG 0.364611** · **NDCG@10 0.235665** · **NDCG@30 0.303909**

Our team ranked candidate listings for the [Personalised Ranking track of Avito ML Cup 2026](https://ods.ai/competitions/avitotechrecsys2026). Given a user's recent activity, which listings should appear first in their feed?

We found the largest gain in a small set of features. Six summaries of recent interactions improved a CatBoost ranker by **0.009546 NDCG**. A Transformer scored below the best standalone ranker, yet its predictions helped the ensemble. The best public submission combined **63% YetiRank, 27% History Transformer and 10% pointwise CatBoost**.

[Technical report](REPORT.md) · [Experiment tables](REPORT.md#appendix-experiment-log) · [Notebooks](notebooks/) · [Contributors](AUTHORS.md)

## Task and evaluation

The organisers supplied the candidate set for each feed. We predicted one score per listing and sorted the candidates within their feed. A listing was relevant if the user performed at least one target action.

| Item | Competition setup |
|---|---|
| Data | 3,151,208 training feeds, 14,423 validation feeds and 28,595 test feeds |
| Inputs | Five anonymised attributes, categories, 128-dimensional user and item embeddings, up to 256 past events |
| Evaluation | Chronological split. Validation and test candidates were randomly shuffled before display |
| Objective | Mean full-list NDCG with equal weight per feed |
| Submission | 2,904,806 scores keyed by `(feed_id, item_id)` |

The public score covers roughly the first 30% of test feeds in time order. The results below distinguish the public leaderboard from the labelled validation split. We have no verified private score or final rank.

## Competition progress

![Public NDCG across all 12 recorded submissions, with a running best of 0.356257](docs/img/progress.png)

| Submission | What changed | Public NDCG |
|---:|---|---:|
| 1 | Tuned YetiRank on 10,000 training feeds | 0.343280 |
| 6 | Added six user history features | 0.348267 |
| 7 | Increased training to 100,000 feeds | 0.351095 |
| 8 | Added eight features describing the other candidates in the feed | 0.353074 |
| 10 | Combined YetiRank with a history Transformer using per-feed standardisation | 0.355511 |
| 12 | **Added pointwise CatBoost to the standardised blend** | **0.356257** |

The best submission gained **0.012977 public NDCG** over the first tuned CatBoost run. Several training choices changed between submissions. We measured the contribution of individual feature groups separately on validation.

[All 12 submissions](REPORT.md#public-submissions) · [Source scores](docs/results/submissions.csv)

## Final ensemble

![Three independent models, per-feed standardisation and weighted ranking](docs/img/ensemble.png)

Each model approached the same ranking problem differently.

- **YetiRank** learned to order listings within a feed using 23 engineered features.
- **History Transformer** let each candidate attend to up to 256 past interactions. A second encoder compared candidates within the current feed.
- **Pointwise CatBoost** learned the binary engagement target for individual listings using the same 23 features as YetiRank.

The score scales differed. Within each feed we subtracted each model's mean and divided by its population standard deviation. A constant score vector contributed zero. The final score for candidate $i$ was

$$
S_i=0.63z_{\mathrm{YetiRank},i}
+0.27z_{\mathrm{Transformer},i}
+0.10z_{\mathrm{Pointwise},i}.
$$

We tried pointwise weights of 0%, 10% and 25% on 7,211 validation feeds, keeping the other two weights in a 70/30 ratio. The selected 10% weight also improved NDCG on the other 7,212 feeds, from **0.365043 to 0.365333**. This split checked the weight choice. The underlying models had already used validation data.

[How the final submission was assembled](REPORT.md#7-ensemble-construction) · [Blending notebook](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb)

## How well did the models rank the same feeds?

![Full-validation NDCG for five individual models and the submitted ensemble](docs/img/models.png)

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| YetiRank Base9 | 0.352593 | 0.220146 | 0.289703 |
| Pointwise Context23 | 0.356655 | 0.225107 | 0.294805 |
| History Transformer | 0.357132 | 0.226817 | 0.294698 |
| YetiRank History15 | 0.362139 | 0.231434 | 0.301079 |
| YetiRank Context23 | 0.362840 | 0.232842 | 0.301673 |
| **Final ensemble** | **0.364611** | **0.235665** | **0.303909** |

These scores use all 14,423 validation feeds. The Transformer checkpoint scored 0.359911 on the 5,000-feed development subset used to select its epoch. Rescoring that checkpoint on the complete split gave **0.357132**, the value used here.

Adding the Transformer and pointwise CatBoost improved full-list NDCG, NDCG@10 and NDCG@30 over Context23. The [technical report](REPORT.md#6-neural-ranking-architectures) covers the alternative neural models, including DIN and our adaptation of X-split ARGUS.

## What did user history add?

![Base9, History15 and Context23 feature groups](docs/img/features.png)

**Base9** used the five supplied attributes, category, two user–item similarity measures and a missing-embedding flag. For **History15** we compared each candidate with up to 64 past interactions. We measured average similarity, the strongest match, the mean of the top three matches, recent similarity, category share and item occurrences.

**Context23** placed seven existing scores on a percentile scale within the current feed and added the share of candidates in the same category. This lets the model distinguish an unusually strong match from a candidate surrounded by equally strong alternatives.

### Paired comparisons

For the main ablation, we trained the three YetiRank variants on the same 100,000 feeds. We compared the models feed by feed on validation and resampled the paired NDCG differences 2,000 times.

![Paired NDCG differences with 95% bootstrap intervals for feature groups and the ensemble](docs/img/confidence_intervals.png)

- **History** raised NDCG from 0.352593 to 0.362139. The paired 95% interval for the gain was **[+0.007183, +0.011957]**.
- **Feed context** added 0.000701. The interval **[−0.000869, +0.002284]** includes zero.
- **Ensembling** added 0.001772 over the Context23 ranker, with an interval of **[+0.000556, +0.002998]**.

These intervals measure variation across validation feeds. They exclude training-seed variability. The [ablation notebook](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) also tests the effect of replacing only the YetiRank component within the ensemble.

## Where did the ensemble struggle?

In **10,742 of 14,423 validation feeds**, exactly one listing received a positive label. The ensemble placed that listing in the top ten **46.26%** of the time. Its median rank was 12.

![Ensemble and random Hit@10 by feed length for feeds with one positive](docs/img/hit10.png)

For feeds longer than 200 candidates, Hit@10 fell to **12.57%**, compared with **3.98%** under random ordering. We examined 1,547 feeds with more than 100 candidates where the ensemble placed the only positive below rank 50. In **1,136** of those feeds, all three individual models also missed the top 50.

One clue came from a separate analysis across the full validation set. Listings missed by every model tended to resemble the user's recent history less closely than the negatives ranked in the top ten. The [error analysis](REPORT.md#8-ranking-error-analysis) explains the selection criteria and why this pattern alone cannot establish the cause of the errors.

## Engineering and reproducibility

Training ran on Colab and Kaggle. We processed Parquet files in batches, memory-mapped item embeddings and cached features for repeated experiments. The Transformer used two NVIDIA T4 GPUs. Before blending, the pipeline checked that each model covered the same candidate keys and produced finite scores.

### Where to start

| Question | Code and evidence |
|---|---|
| How were features built? | [Feature preparation](notebooks/Isaev_Igor/context23_feature_preparation.ipynb) · [YetiRank training](notebooks/Isaev_Igor/yetirank_context23_100k.ipynb) |
| How did we test user history? | [Ablation](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) · [History segments](notebooks/Isaev_Igor/history_segment_analysis.ipynb) |
| How was the Transformer trained? | [Streaming training](notebooks/Sergey_Burik/transformer_history_3x3_multigpu_streaming.ipynb) · [Checkpoint scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) |
| How was the pointwise baseline tuned? | [Grid search](notebooks/Andrew_Pribytkov/catboost_pointwise_base9_grid.ipynb) · [13 trials](notebooks/Andrew_Pribytkov/results.csv) |
| How was the submission built? | [Pointwise Context23 and final blend](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) |

### Regenerate the figures

Run these commands from the repository root. The [plotting script](docs/figures.py) uses the [recorded results](docs/results/) and analytical formulas. No model checkpoints are required to render the figures.

```bash
python -m pip install numpy matplotlib
python docs/figures.py
```

The repository includes 19 notebooks. Rebuilding the exact submission requires external competition data, cached features, trained checkpoints and intermediate predictions. The [reproduction guide](REPORT.md#12-conclusions-and-reproducibility) identifies the inputs for each stage.

## Team

| Contributor | Main contributions |
|---|---|
| [Igor Isaev](https://github.com/isaevigor426-glitch) | Feature engineering, YetiRank, neural history experiments, ARGUS, error analysis, statistical evaluation, ensemble construction and final submission |
| [Sergey Burik](https://github.com/SergeyBurik) | History Transformer, cross-attention, pairwise training, multi-GPU support and streaming data processing |
| [Andrew Pribytkov](https://github.com/AndrewPrib) | Pointwise CatBoost baseline, hyperparameter optimisation and standalone submission experiments |

[Individual contributions](AUTHORS.md) · [Technical report](REPORT.md) · [Contribution guidelines](CONTRIBUTING.md)
