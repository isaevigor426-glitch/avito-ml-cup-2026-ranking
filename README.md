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
| Pointwise CatBoost · 9 features, 50k training feeds | 0.336916 |
| Tuned CatBoost, 10k training feeds | 0.343280 |
| YetiRank with history features, 100k feeds | 0.351095 |
| YetiRank with history and feed context, 100k feeds | 0.353074 |
| YetiRank + Transformer, standardised within each feed | 0.355511 |
| **YetiRank + Transformer + pointwise CatBoost** | **0.356257** |

## What the other experiments showed

**How much does attention add over averaging?** On 10,000 training feeds and the full validation set, a candidate-only MLP scored **0.325467**. Adding the mean history embedding raised it to **0.326423**. DIN, which weights past events for each candidate, reached **0.326762**. The paired 95% interval for DIN’s gain over averaging was **[−0.000177, 0.000879]**. Most of the observed gain in this comparison came from giving the model access to history in the first place.

**Can a compressed history retain the signal?** The X-split ARGUS experiments kept 16 recent events and summarised older activity with eight history tokens. A later one-epoch fine-tuning run on 100,000 feeds took tuning-set NDCG from **0.325537 to 0.325252**. The experiment log records the checkpoint filename and evaluation details for this unsuccessful run.

**When does history change a ranking?** The error analysis compared the same positive listings across models and grouped feeds by history length and category composition. In feed `1905730`, adding history moved the positive listing from **ninth to first**. A follow-up experiment restricted a candidate’s top-three historical similarity feature to events of type 1. In a separate 10k-feed run, this raised YetiRank NDCG from **0.358060 to 0.360057** (paired gain **+0.001997**, 95% interval **[0.000489, 0.003411]**). Its ensemble scored **0.363124**, below the 23-feature ensemble.

## Early pointwise CatBoost baseline

Andrew Pribytkov adapted the original nine-feature CatBoost ranker to binary
`Logloss` with `CatBoostClassifier`. A grid search over 13 configurations on
50,000 training feeds (3,896,275 candidates) and 10,000 validation feeds
(962,187 candidates) selected depth 8, learning rate 0.15, L2 regularisation 3
and 130 trees using early stopping on NDCG@30.

| Pointwise base9 | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Initial configuration | 0.345924 | 0.211424 | 0.281592 |
| Selected configuration | 0.347386 | 0.212542 | 0.283863 |

The standalone submission achieved **0.33691636124528657 public NDCG**
(team-reported). These local results use a smaller validation subset, not the
full 14,423-feed validation set, and are not directly comparable to the main
100k-feature ablation above. The later context23 pointwise training and final
blend are documented separately in Igor Isaev's notebooks.

## Notebook guide

| Workstream | Notebooks |
|---|---|
| CatBoost ranking, feature ablations, neural history experiments and final ensemble | [Igor Isaev](notebooks/Isaev_Igor/README.md) |
| History Transformer and multi-GPU / streaming training | [Sergey Burik](notebooks/Sergey_Burik/README.md) |
| Pointwise CatBoost base9 adaptation, grid search and standalone evaluation | [Andrew Pribytkov](notebooks/Andrew_Pribytkov/README.md) · [Executed notebook](notebooks/Andrew_Pribytkov/catboost_pointwise_base9_grid.ipynb) |

See [AUTHORS.md](AUTHORS.md) for individual contributions.
