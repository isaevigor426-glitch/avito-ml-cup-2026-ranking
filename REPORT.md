# Avito ML Cup 2026 · Technical report

This first edition documents the runs available in the original Colab notebooks and the recorded ODS submissions. The competition asked participants to rank a supplied set of listings for each user feed. Two questions guided the experiments. How much does recent user activity tell us beyond user and listing embeddings? Once a tree model has access to that history, does a sequence model still add useful information?

## Data and evaluation

The chronological split contained 3,151,208 training feeds and 14,423 validation feeds. Experiments used subsets ranging from 2,000 feeds for early trials to 100,000 for the main CatBoost comparisons. Each candidate had a binary label indicating whether any target action occurred. Ranking and evaluation were performed within each feed. Overall NDCG gives each feed equal weight. NDCG@10 and NDCG@30 measure quality near the top of the ranking.

Validation sizes differ between runs. Early trials sometimes used 500 feeds. The tables below identify full validation and weight-selection subsets separately. Paired comparisons use metric differences for the same feeds. Validation also informed feature and checkpoint selection, so its intervals describe the observed comparisons on this split. ODS evaluated the submitted test predictions separately.

## Baselines and neural history models

The first CatBoost and Transformer submissions trained on 10,000 feeds scored 0.343280 and 0.322112 public NDCG respectively. To isolate how the representation of history affected neural ranking, three smaller models were evaluated on the same full validation set after training on 10,000 feeds.

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Candidate-only MLP | 0.325467 | 0.184985 | 0.255570 |
| MLP with mean history embedding | 0.326423 | 0.186298 | 0.257056 |
| DIN with candidate-conditioned attention | 0.326762 | 0.186521 | 0.257533 |

Mean pooling improved NDCG by 0.000956 (paired 95% interval 0.000152 to 0.001796). DIN added another 0.000338, with an interval of −0.000177 to 0.000879. The first comparison supports using history even with a simple aggregation. The second leaves the incremental benefit of attention uncertain at this training size.

X-split ARGUS kept 16 recent events and summarised older history with eight tokens. In a separate fine-tuning experiment, one epoch on 100,000 feeds reached training log loss 0.10257. Tuning NDCG moved from 0.325537 to 0.325252. For the larger cross-attention Transformer, the scoring notebook loads a checkpoint labelled epoch 4 with recorded NDCG 0.359911. It scores the candidate listings against up to 256 user events. This model supplied the neural scores for the final blend.

## Which CatBoost features mattered?

The 100k-feed experiment expanded the YetiRank inputs in two steps. The nine starting features were five anonymised listing features, the user–item embedding dot product and cosine similarity, a missing-embedding indicator and the listing category.

The six history features summarised similarity to past listings using the mean, maximum, top three and recent eight events, along with category share and item occurrence count. The eight context features placed seven existing scores on a percentile scale within each feed and measured the share of candidates in the listing’s category. For example, the same history similarity can put one candidate near the top of a weak feed and near the middle of a stronger one.

| Inputs | Full validation NDCG | NDCG@10 | NDCG@30 | Paired NDCG change from previous row (95% interval) |
|---|---:|---:|---:|---|
| 9 base features | 0.352593 | 0.220146 | 0.289703 | — |
| 15 including history | 0.362139 | 0.231434 | 0.301079 | +0.009546 [0.007183, 0.011957] |
| 23 including feed context | 0.362840 | 0.232842 | 0.301673 | +0.000701 [−0.000869, 0.002284] |

History accounted for most of the measured improvement. Context produced a smaller point estimate, with an interval that includes zero. The public scores for the 15- and 23-feature submissions were 0.351095 and 0.353074.

## Building the submitted ensemble

The models produced scores on different scales. For each model and feed, the blending notebook subtracts the mean score and divides by the population standard deviation. Constant scores become zero. Candidate rows are joined one-to-one on the feed and listing IDs. The validation code checks that the models agree on candidate labels.

Starting from a 70/30 YetiRank–Transformer blend, the notebook tested pointwise CatBoost weights of 0%, 10% and 25% on a random half of the validation feeds. It retained the original ratio between the first two models.

| Evaluation subset | Two models | With 10% pointwise |
|---|---:|---:|
| Weight-selection half | 0.363400 | 0.363890 |
| Held-out half | 0.365043 | 0.365333 |

On the tuning half, a 25% pointwise weight scored 0.363162. The selected weights were 63% YetiRank, 27% Transformer and 10% pointwise CatBoost. On all 14,423 feeds the ensemble reached **0.364611 NDCG, 0.235665 NDCG@10 and 0.303909 NDCG@30**. The paired NDCG gain over the 23-feature YetiRank model was 0.001772 [0.000556, 0.002998].

The test notebook reused the saved 70/30 blend and a separate 75/25 YetiRank–pointwise blend. Multiplying these files’ scores by 0.90 and 0.40, then subtracting 0.30 times the standardised YetiRank score, gives the selected 63/27/10 weights. This produced 2,904,806 rows in `submission_yeti63_transformer27_pointwise10.parquet`, scoring **0.356257 public NDCG**.

## Where did history help?

In a separate 10k-training-feed experiment, the paired change from adding history was −0.003708 across 454 feeds with only 1–15 past events (95% interval −0.019061 to 0.011473). For 4,637 feeds where the most frequent category accounted for 5–8 of the last 16 events, the change was +0.012176 [0.008213, 0.016510]. Feed 1905730 illustrates a large individual gain: its positive listing moved from rank 9 to rank 1. Its segment contained only two feeds, making the broader segment estimate unstable.

A follow-up filtered the top-three historical similarity feature to event type 1. On a separate 10k-feed run, full-validation NDCG rose from 0.358060 to 0.360057 (paired gain 0.001997 [0.000489, 0.003411]). The corresponding ensemble reached 0.363124. This was an improvement over the matched history-only ensemble at 0.361865, while the 23-feature ensemble remained ahead at 0.364611. These follow-up figures come from the recorded experiment summary.

Doubling the training weight of hard feeds changed full-validation NDCG by −0.000398 [−0.001806, 0.001056]. The saved EDA outputs preserve this experiment alongside individual errors. The 200k preparation notebook records 100,000 original feeds and 100,000 additional unique feeds. Its saved outputs end after feature preparation, before a final model score.

## Reading the evidence

The README indexes the original runs. For the main numerical comparisons, start with the saved outputs in `avito_history_ablation_100k(1).ipynb`. For weight selection and the exact submission arithmetic, use `avito_pointwise_100k_(1).ipynb`. The available notebooks document the Transformer scoring checkpoint. The original training run and individual contributor credits can be added when the remaining team notebooks arrive.
