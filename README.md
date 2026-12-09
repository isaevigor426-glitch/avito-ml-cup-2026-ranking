# Avito ML Cup 2026 — Personalised feed ranking

Given a user’s recent activity and a feed of candidate listings, which listings should appear first? This project follows the experiments behind a three-model ensemble for the **Personalised Ranking** track of Avito ML Cup 2026.

**The ensemble scored 0.356257 NDCG on the ODS public leaderboard and 0.364611 on the full local validation set of 14,423 feeds.** The largest measured gain for a single ranker came from six features describing how closely each candidate matched the user’s history. Adding a Transformer and a second CatBoost model improved the ranking further.

## Task and evaluation

The organisers supplied the candidate listings for each feed, anonymised candidate features, user and item embeddings, and a sequence of past user events. A listing received a binary positive label if the user performed at least one target action. Each model assigned a score to every candidate, and listings were ranked within their own feed.

The competition used chronological training, validation and test splits. The main metric was **NDCG averaged equally across feeds**. NDCG@10 and NDCG@30 measured ranking quality among the first 10 and 30 listings. The final submission contained **2,904,806** candidate scores keyed by `(feed_id, item_id)`.

## From candidate features to the ensemble

The CatBoost comparison below used 100,000 training feeds and the full validation set. Each feature set builds on the previous one.

| Model | What the model sees | NDCG | NDCG@10 | NDCG@30 |
|---|---|---:|---:|---:|
| YetiRank · 9 features | Candidate attributes and user–item embedding features | 0.352593 | 0.220146 | 0.289703 |
| YetiRank · 15 features | Six additional summaries of the user’s event history | 0.362139 | 0.231434 | 0.301079 |
| YetiRank · 23 features | Eight additional features describing the candidate’s position relative to its feed | 0.362840 | 0.232842 | 0.301673 |
| **Three-model ensemble** | **YetiRank + history Transformer + pointwise CatBoost** | **0.364611** | **0.235665** | **0.303909** |

The six history features added **0.009546 NDCG** over the nine-feature baseline (paired 95% confidence interval **[0.007183, 0.011957]**). The eight feed-context features added **0.000701** more, with an interval spanning zero **[−0.000869, 0.002284]**. Blending the three models improved on the 23-feature YetiRank model by **0.001772** **[0.000556, 0.002998]**.

### How the models were combined

| Weight | Model | How it scores a candidate |
|---:|---|---|
| 63% | CatBoost YetiRank | Learns to order candidates within each feed using the 23 engineered features. |
| 27% | History Transformer | Uses cross-attention to relate candidates to a sequence of up to 256 user events. The scoring notebook loads the epoch-4 checkpoint. |
| 10% | Pointwise CatBoost | Learns the binary target for individual candidates and contributes its raw model score. |

Each model’s scores were standardised **within each feed** before taking the weighted sum. This puts all three models on a common scale for that feed. A model that assigned the same score to every candidate contributed zero.

The pointwise weight was selected on one half of the validation feeds and checked on the other. On the tuning half, adding 10% pointwise CatBoost raised NDCG from **0.363400 to 0.363890**. On the held-out half, it rose from **0.365043 to 0.365333**. The **0.364611** reported above is the score across both halves.

### Public submissions

| Submitted approach | Public NDCG |
|---|---:|
| Tuned CatBoost, 10k training feeds | 0.343280 |
| YetiRank with history features, 100k feeds | 0.351095 |
| YetiRank with history and feed context, 100k feeds | 0.353074 |
| YetiRank + Transformer, standardised within each feed | 0.355511 |
| **YetiRank + Transformer + pointwise CatBoost** | **0.356257** |

## What the other experiments showed

**How much does attention add over averaging?** On 10,000 training feeds and the full validation set, a candidate-only MLP scored **0.325467**. Adding the mean history embedding raised it to **0.326423**. DIN, which weights past events for each candidate, reached **0.326762**. The paired 95% interval for DIN’s gain over averaging was **[−0.000177, 0.000879]**. Most of the observed gain in this comparison came from giving the model access to history in the first place.

**Can a compressed history retain the signal?** The X-split ARGUS experiments kept 16 recent events and summarised older activity with eight history tokens. A later one-epoch fine-tuning run on 100,000 feeds took tuning-set NDCG from **0.325537 to 0.325252**. The experiment log records the checkpoint filename and evaluation details for this unsuccessful run.

**When does history change a ranking?** The error analysis compared the same positive listings across models and grouped feeds by history length and category composition. In feed `1905730`, adding history moved the positive listing from **ninth to first**. A follow-up experiment restricted a candidate’s top-three historical similarity feature to events of type 1. In a separate 10k-feed run, this raised YetiRank NDCG from **0.358060 to 0.360057** (paired gain **+0.001997**, 95% interval **[0.000489, 0.003411]**). Its ensemble scored **0.363124**, below the 23-feature ensemble.

## Notebook guide

To see what improved ranking quality, start with the [feature ablation on 100k training feeds](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb). To follow the submission from model scores to the final Parquet file, open [ensemble weight selection and submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb).

| Experiment | Notebooks |
|---|---|
| First CatBoost and Transformer submissions | [Baseline training and test predictions](notebooks/Isaev_Igor/baseline_catboost_and_transformer.ipynb) |
| Mean pooling and candidate-conditioned attention | [MLP, mean history and DIN comparison](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) |
| History compression in ARGUS | [History compression experiments](notebooks/Isaev_Igor/argus_history_compression.ipynb) · [Fine-tuning on 100k feeds](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb) |
| Building the 23-feature CatBoost ranker | [Feature preparation](notebooks/Isaev_Igor/context23_feature_preparation.ipynb) · [YetiRank training and validation](notebooks/Isaev_Igor/yetirank_context23_100k.ipynb) |
| Pointwise CatBoost and the three-model ensemble | [Pointwise training setup](notebooks/Isaev_Igor/pointwise_context23_setup.ipynb) · [Training, blend weights and final submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) |
| History Transformer architecture and training | [Sergey Burik: baseline, history 3+3, multi-GPU and streaming versions; subset training results](notebooks/Sergey_Burik/README.md) |
| Transformer inference | [Scoring the epoch-4 checkpoint](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) |
| Contribution of user history and feed context | [Paired comparison of the 9-, 15- and 23-feature models](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) |
| Ranking errors and hard feeds | [Feed analysis and reweighting run](notebooks/Isaev_Igor/feed_eda_and_reweighting_run.ipynb) · [Missed positives and reweighting results](notebooks/Isaev_Igor/ranking_errors_and_reweighting.ipynb) |
| Which users benefited from history? | [Results by history length and category composition](notebooks/Isaev_Igor/history_segment_analysis.ipynb) |
| Expanding the training set to 200k feeds | [Subset and feature preparation](notebooks/Isaev_Igor/training_subset_200k_preparation.ipynb) |

The Igor Isaev notebooks preserve their saved Colab outputs. Sergey Burik’s training notebooks are source versions with a separate summary of user-reported Kaggle metrics; they do not contain saved execution outputs. Earlier runs and experiment recipes are in the [notebook archive](notebooks/Isaev_Igor/archive/). Rerunning the experiments requires the competition data or the cached predictions and checkpoints used by the relevant notebook.