# Avito ML Cup 2026 — Technical Report

**Personalised feed ranking with user history, gradient boosting and sequence models**

Igor Isaev · Sergey Burik · Andrew Pribytkov  
[Project overview](README.md) · [Contributions](AUTHORS.md) · [Recorded results](docs/results/)

## Abstract

We studied how recent user activity changes the ranking of a fixed set of listings. Our main comparison used 100,000 training feeds and 14,423 validation feeds. Adding six history features to YetiRank improved mean NDCG from 0.352593 to 0.362139. Eight further features describing the competing listings raised it to 0.362840, with a paired interval for the second gain that included zero. Blending the ranker with a Transformer and a pointwise CatBoost model reached **0.364611 on validation and 0.356257 on the public leaderboard**. Smaller experiments tested mean pooling, candidate-conditioned attention and compressed histories inspired by X-split ARGUS. History was also a clue to a failure mode. Across listings that all three models placed below rank 50, relevant items often resembled past interactions less closely than highly ranked negatives. We examine how that comparison was selected, test several proposed remedies and distinguish observed improvements from hypotheses that need independent evaluation.

## Contents

1. [Problem and evaluation](#1-problem-and-evaluation)
2. [Dataset analysis](#2-dataset-analysis)
3. [Experimental methodology](#3-experimental-methodology)
4. [Gradient boosting for learning to rank](#4-gradient-boosting-for-learning-to-rank)
5. [Feature engineering and ablation](#5-feature-engineering-and-ablation)
6. [Neural ranking architectures](#6-neural-ranking-architectures)
7. [Ensemble construction](#7-ensemble-construction)
8. [Ranking error analysis](#8-ranking-error-analysis)
9. [Engineering and computational constraints](#9-engineering-and-computational-constraints)
10. [What did not work](#10-what-did-not-work)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [Conclusions and reproducibility](#12-conclusions-and-reproducibility)
13. [References](#13-references)

[Appendix experiment log](#appendix-experiment-log)

## 1. Problem and evaluation

### 1.1 Ranking within a feed

The [Avito ML Cup task][ods] supplied a candidate set for each user request. A feed $f$ consists of a user representation $u_f$, an ordered interaction history $H_f$, candidate listings $C_f=(c_1,\ldots,c_n)$ and binary labels $y_i$. A label of one means that the user performed at least one target action on the listing. Additional actions on the same listing do not increase its gain.

We learn scores $s_i=s_\theta(u_f,H_f,C_f,c_i)$. A permutation $\pi_f$ sorts these scores in descending order. Predictions can depend on the other candidates in the feed, so adding a candidate can change the relative scores of two existing listings. Candidate retrieval is fixed by the organisers. This is a supervised [learning-to-rank problem][ltr] with one query group per feed.

### 1.2 The official metric

Let $m=\sum_i y_i$, $d_r=1/\log_2(r+1)$ and $D_j=\sum_{r=1}^j d_r$. For $m>0$ the binary [normalised discounted cumulative gain][ndcg] at cutoff $k$ simplifies to

$$
\mathrm{NDCG}@k(f)=\frac{\sum_{r=1}^{\min(k,n)}y_{\pi_f(r)}d_r}{D_{\min(k,m)}}.
$$

The ideal order places all $m$ relevant items first. The denominator therefore depends only on the count of positives and the cutoff. The competition objective uses the full list and averages over feeds.

$$
J(\theta)=\frac{1}{|\mathcal F|}\sum_{f\in\mathcal F}\mathrm{NDCG}@n_f(f).
$$

A 200-item feed carries exactly as much weight as a 10-item feed. The official scorer sorts negative labels before positive labels on tied predictions and assigns 1 to a feed with no positives. We retained both conventions. The supplied evaluator checks a CatBoost calculation against a separate NumPy calculation. NDCG@10 and NDCG@30 use the truncated ideal denominator and serve as diagnostics for the head of the ranking.

### 1.3 Why position matters

With a single positive at rank $r$, full-list NDCG equals $d_r$. At a cutoff $k$ it equals $d_r$ if $r\le k$ and zero otherwise. Hit@10 records only whether $r\le10$.

![Full-list NDCG as a function of positive rank on a logarithmic rank axis](docs/img/ndcg_rank.png)

Moving the only positive from rank 10 to rank 1 adds **0.7109** to that feed's NDCG. Moving it from rank 100 to rank 50 adds **0.0261**. The first change is roughly 27 times as valuable for the full-list metric, even though it moves the listing by far fewer positions. A move from rank 11 to rank 10 also changes Hit@10 from zero to one. These examples explain why we report multiple cutoffs alongside the primary score.

### 1.4 Expected score of a random permutation

Under a uniformly random ordering of a fixed feed, each position has probability $m/n$ of containing a positive. Positions are dependent, but linearity of expectation suffices. For $m>0$,

$$
\mathbb E[\mathrm{DCG}@k\mid n,m]
=\sum_{r=1}^{\min(k,n)}d_r\,\mathbb E[y_{\pi_f(r)}]
=\frac{m}{n}D_{\min(k,n)}.
$$

The ideal denominator is fixed. Dividing by it gives

$$
\mathbb E[\mathrm{NDCG}@k\mid n,m]
=\frac{m}{n}\frac{D_{\min(k,n)}}{D_{\min(k,m)}}.
$$

For one positive and the full list this becomes $D_n/n$. Random Hit@10 in that case is $\min(10/n,1)$. A random permutation here means drawing an order uniformly, or equivalently using independent continuous scores. Giving all candidates the same score would invoke the pessimistic tie rule.

![Analytical expected NDCG for a random ordering with one positive at varying feed lengths](docs/img/random_ndcg.png)

| Candidates, one positive | Expected NDCG | Expected NDCG@10 | Expected NDCG@30 |
|---:|---:|---:|---:|
| 10 | 0.454356 | 0.454356 | 0.454356 |
| 50 | 0.257955 | 0.090871 | 0.183232 |
| 67 | 0.235511 | 0.067814 | 0.136740 |
| 100 | 0.209387 | 0.045436 | 0.091616 |
| 200 | 0.174090 | 0.022718 | 0.045808 |

These are analytical examples. Computing the population baseline requires averaging the conditional expectation over the observed joint distribution of $(n,m)$. Substituting the median length and one positive would describe just one type of feed.

## 2. Dataset analysis

### 2.1 Inputs and split

Training contained 3,151,208 feeds. The labelled validation split contained 14,423 feeds and the test split contained 28,595. Splits were chronological. Approximately the first 30% of test feeds formed the public leaderboard. The [competition description][ods] documents the time split and the random display order used to collect feedback in validation and test.

Each row represents a feed with aligned candidate arrays. The scorer expects one row per listing. We preserved item IDs when expanding these arrays and used `(feed_id, item_id)` as the join key. The user and item embeddings have 128 coordinates. The five numerical attributes are anonymous, so we refer to them by their supplied names. History includes up to 256 interactions with item, category, event type and source identifiers.

### 2.2 Longer feeds and rarer positives

The [exploratory analysis](notebooks/Isaev_Igor/feed_eda_and_reweighting_run.ipynb) read eight of 512 training parts and all 64 validation parts. The training figures below describe those eight parts. The full training population may have a different mix.

![Feed length distribution](docs/img/feed_length.png)

| Statistic | Training sample | Full validation |
|---|---:|---:|
| Feeds | 49,211 | 14,423 |
| Candidates | 3,827,198 | 1,389,971 |
| Positive candidates | 85,236 | 21,983 |
| Positive candidate rate | 2.227% | 1.582% |
| Median feed length | 48 | 67 |
| 90th percentile of feed length | 212 | 247 |
| 99th percentile of feed length | 281 | 291 |
| Feeds with exactly one positive | 66.27% | 74.48% |
| Feeds with exactly two positives | 18.89% | 15.37% |
| Feeds with three or more positives | 14.84% | 10.15% |
| Missing item embeddings | 0.003% | 0.015% |

![Number of positive listings per feed](docs/img/positives.png)

The median feed contained 19 more candidates in validation than in the training sample. The positive candidate rate fell by 0.645 percentage points. At the same time, the share of feeds with a single positive increased by 8.21 percentage points. The two percentages have different denominators. A long feed contributes many rows to the first calculation and one observation to the second.

This distinction also affects fitting. A row-averaged classification loss gives more influence to long feeds. The competition score gives equal influence to each feed. We tested both row-based classification and objectives that preserve the ranking group. A separate [resampling experiment](#83-matching-the-length-distribution) tested whether matching the histogram of feed lengths would be sufficient.

### 2.3 Data checks and missing values

The audited splits showed no repeated feed IDs, no duplicate candidate items within a feed, no null candidate identifiers and no feeds without positives. The audit found 133 missing candidate embeddings in the training sample and 214 on validation. The tree features use a zero vector and a separate missing flag. The history similarity code ignores invalid or zero-norm historical embeddings. Unknown categories do not enter the denominator of the category match share.

History availability varies. The segment notebook counted 194 empty histories and 454 with 1–15 events. A separate check found no validation feeds containing a candidate with a positive exact-item repeat count in the inspected 64-event window. This limits what the repeat feature can explain on this split. It does not establish a general property of future feeds.

## 3. Experimental methodology

### 3.1 Which runs can be compared?

| Training feeds | Evaluation feeds | Main use |
|---:|---:|---|
| 2,000 | 500 and 14,423 | CPU baselines, learning rate and early implementation checks |
| 10,000 | 500 and 14,423 | Neural representations, feature ideas and short CatBoost runs |
| 50,000 | 10,000 | Initial pointwise Base9 search |
| 100,000 | 14,423 | Main CatBoost ablation, pointwise Context23, reweighting |
| 200,000 | No completed score recorded | Training subset expansion and feature preparation |
| 315,120 | 5,000, then 14,423 | Transformer checkpoint selection and subsequent rescoring |

Validation size alone can change a comparison. The same 2,000-feed YetiRank run at learning rate 0.15 scored **0.347687** on the first 500 feeds and **0.343981** on all 14,423. The remaining 13,923 feeds scored 0.343848. The first 500 were useful for fast development but overstated the full-split result for this model.

We use three levels of evidence throughout this report. A matched comparison changes one modelling choice while keeping the examples and evaluation protocol fixed. A model comparison on a common validation set can involve different training budgets. A public submission records a deployed combination of choices. The interpretation of a score difference depends on which comparison produced it.

### 3.2 Paired uncertainty estimates

We estimated feed-level uncertainty using the [bootstrap][bootstrap]. For models $A$ and $B$, we first aligned predictions by candidate key and checked the labels. Each feed contributes one difference

$$
d_f=\mathrm{NDCG}_A(f)-\mathrm{NDCG}_B(f),
\qquad \widehat\Delta=N^{-1}\sum_{f=1}^N d_f.
$$

For each of 2,000 replicates, draw $N$ feed indices with replacement, average the corresponding differences and retain the result. The 2.5th and 97.5th percentiles give the interval. Pairing keeps both predictions for a difficult feed together, preserving their covariance. Sampling individual candidate rows would break the groups used to calculate NDCG.

The main ablation uses seed 42. The history-segment analysis uses seed 77 within each group. All intervals are conditional on the fitted models and observed evaluation design. A user may contribute multiple feeds, so an independence assumption at feed level can understate uncertainty. The intervals omit training variance, validation reuse and multiplicity across exploratory comparisons.

### 3.3 Selection and reporting

The main YetiRank models used NDCG@30 for early stopping. The history Transformer used full-list NDCG on its development subset. The pointwise weight was selected using 7,211 validation feeds and checked on 7,212 others. Earlier model choices had already used validation information, so this last split only checks weight selection. All published deltas use the recorded unrounded comparisons where available. Subtracting printed values can differ by one unit in the last decimal.

## 4. Gradient boosting for learning to rank

### 4.1 YetiRank

We chose [CatBoost][cat] to combine continuous similarities, missing values and categorical listing IDs. The ranker receives contiguous candidate groups with `feed_id` as the group identifier. [YetiRank][yeti] uses comparisons within a group to give the learning algorithm information about changes in relative order. In this application, a positive listing competes against the other listings in the same feed.

The code sets `loss_function="YetiRank"` and `eval_metric="NDCG:top=30;type=Base"`. The latter controls model selection. These are distinct settings in the [CatBoost ranking documentation][catdocs]. We used the default YetiRank objective without an explicit metric-specific mode. [Lyzhin et al.][tricks] discuss variants of YetiRank that target particular ranking losses.

### 4.2 Pointwise classification

For a candidate with raw score $s$ and binary label $y$, the logistic loss can be written as

$$
\ell(s,y)=\log(1+\exp(s))-ys.
$$

Pointwise CatBoost minimises a sum of such terms over rows. With one positive per feed, a 200-item feed contributes 199 negatives and a 10-item feed contributes nine. The score for averaging with the other models is the raw logit. Applying a sigmoid preserves standalone order in exact arithmetic but changes score spacing and can change the order after blending.

The [early Base9 classifier](notebooks/Andrew_Pribytkov/README.md) evaluated 13 configurations on 3,896,275 training candidates and 962,187 validation candidates. Depth 8, learning rate 0.15, L2 regularisation 3 and 130 trees raised local NDCG from 0.345924 to 0.347386. The standalone public score was 0.336916. The final ensemble used a separately trained Context23 classifier.

### 4.3 Hyperparameters and training scale

![YetiRank NDCG by learning rate and L2 regularisation](docs/img/yetirank_grid.png)

At 10,000 training feeds the best of nine trials combined learning rate 0.15 with L2 regularisation 5. It retained 80 trees and reached **0.350426**. With the same L2 value, learning rate 0.40 stopped after 32 trees and scored 0.348738. The best setting at 10,000 feeds was specific to that feature set and search.

At learning rate 0.15, increasing training from 2,000 to 10,000 feeds moved full-validation NDCG from 0.343981 to 0.350426. A separate History15 comparison on the public leaderboard rose from 0.348267 to 0.351095 between 10,000 and 100,000 training feeds. These observations motivated larger runs. They do not determine a learning curve for the entire 3.15-million-feed population.

| Main run | Objective | Depth | LR | L2 | Retained trees | Selection metric |
|---|---|---:|---:|---:|---:|---|
| Base9 | YetiRank | 6 | 0.15 | 1 | 112 | NDCG@30 |
| History15 | YetiRank | 6 | 0.15 | 1 | 104 | NDCG@30 |
| Context23 | YetiRank | 6 | 0.15 | 1 | 96 | NDCG@30 |
| Pointwise Context23 | Logloss | 8 | 0.15 | 3 | 499 | Logloss |

These runs used 100,000 feeds, a 500-tree cap, a 50-round early stopping window and seed 666. The groupwise feature comparison allows early stopping to choose the tree count independently. The [experiment log](#appendix-experiment-log) also preserves the earlier 130-tree History15 result.

## 5. Feature engineering and ablation

![The three nested feature sets used by the CatBoost models](docs/img/features.png)

### 5.1 Base9

Five anonymised attributes and a categorical listing identifier contribute six features. For user vector $u$ and listing vector $v_i$ we add their dot product, cosine similarity and a flag indicating a missing listing vector. The implementation uses zero when the user–item cosine denominator vanishes. The dot product preserves vector magnitude, while cosine normalises it away.

### 5.2 History15

For each candidate, we considered up to 64 recent user interactions. Given a candidate embedding $v_i$ and a historical item embedding $h_j$, we computed their cosine similarity.

$$
c_{ij}=\frac{v_i^\top h_j}{\lVert v_i\rVert_2\lVert h_j\rVert_2}.
$$

| Feature | Description |
|---|---|
| `hist_cos_mean` | Mean cosine similarity to historical items |
| `hist_cos_max` | Maximum cosine similarity to historical items |
| `hist_cos_top3` | Mean of the three highest available similarities |
| `hist_cos_recent8` | Mean similarity to items from the eight most recent events |
| `hist_category_share` | Fraction of known historical categories matching the candidate category |
| `hist_item_count` | Number of occurrences of the candidate in recent history |

Let $J$ contain positions with valid historical embeddings in the 64-event window. Write $c_{i,(j)}$ for the similarities sorted from highest to lowest, and $k=\min(3,|J|)$. For a candidate with a valid embedding and at least one usable historical item,

$$
\mathrm{top3}_i=\frac{1}{k}\sum_{j=1}^{k}c_{i,(j)},
\qquad
\mathrm{recent8}_i=\frac{1}{|J_8|}\sum_{j\in J_8}c_{ij},
\quad J_8=J\cap\{1,\ldots,8\}.
$$

The recent mean is missing if $J_8$ is empty. It uses the original event positions, so an invalid event within the first eight does not invite a replacement from further back. The global mean captures broad agreement, the maximum isolates one close example and the top-three mean reduces reliance on a single match. Category share and exact-item count can still carry information when vectors are missing.

### 5.3 Context23

We computed within-feed percentile ranks for `f1`–`f5`, `embedding_cosine` and `hist_cos_top3`. Each non-missing value receives its average rank among ties divided by the number of valid values in that column. The eighth feature is the fraction of all candidates in the same category.

For example, similarities of 0.50, 0.70, 0.70 and 0.90 give both middle candidates rank 2.5 and percentile 0.625. The same 0.70 might be the highest score in a different feed. These features depend on the whole candidate set and must be computed before dividing it into inference batches.

[Feature preparation notebook](notebooks/Isaev_Igor/context23_feature_preparation.ipynb)

### 5.4 Matched ablation

We evaluated the three YetiRank feature sets using 100,000 training feeds and all 14,423 validation feeds. In the ensemble comparison, only the YetiRank feature set changed.

![Feature engineering and ensemble performance](docs/img/ablation.png)

| Feature set | YetiRank NDCG | Ensemble NDCG | Ensemble NDCG@10 | Ensemble NDCG@30 |
|---|---:|---:|---:|---:|
| Base9 | 0.352593 | 0.358328 | 0.227896 | 0.296205 |
| History15 | 0.362139 | 0.364010 | 0.234640 | 0.303472 |
| Context23 | 0.362840 | **0.364611** | **0.235665** | **0.303909** |

The pointwise and Transformer components were held fixed when replacing YetiRank. In particular, the pointwise component always used Context23. The Base9 blend therefore still has access to history through two other models.

![Paired NDCG improvements with 95% confidence intervals](docs/img/confidence_intervals.png)

| Comparison | Δ NDCG | Paired 95% confidence interval |
|---|---:|---:|
| History15 − Base9 | +0.009546 | [+0.007183, +0.011957] |
| Context23 − History15 | +0.000701 | [-0.000869, +0.002284] |
| Ensemble − Context23 | +0.001772 | [+0.000556, +0.002998] |
| History15 blend − Base9 blend | +0.005682 | [+0.003874, +0.007748] |
| Context23 blend − History15 blend | +0.000601 | [-0.000582, +0.001800] |

History features improved both standalone and ensemble results. The smaller gains from feed context had intervals spanning zero. The intervals describe variation across the observed validation feeds. They do not account for training-seed variability or repeated model selection on the same split.

[Full feature ablation notebook](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb)

The measured history gain decreased from 0.009546 for a single ranker to 0.005682 inside the blend. The blend already contains historical information and the ranker receives a weight of 0.63. These facts make a smaller gain plausible. The comparison cannot separate how much comes from redundancy and how much comes from the blending weights.

### 5.5 History concentration

For feeds with complete category information in the latest 16 events, we counted occurrences of the most frequent category. The short and empty groups are reported separately.

![NDCG gain from user history by category concentration](docs/img/history_segments.png)

| History segment | Feeds | Base9 | History15 | Δ NDCG |
|---|---:|---:|---:|---:|
| Empty history | 194 | 0.360166 | 0.359469 | −0.000697 |
| 1–15 events | 454 | 0.378858 | 0.375150 | −0.003708 |
| 1–4 of 16 in the dominant category | 390 | 0.329153 | 0.334070 | +0.004916 |
| 5–8 of 16 in the dominant category | 4,637 | 0.339365 | 0.351541 | +0.012176 |
| 9–12 of 16 in the dominant category | 4,435 | 0.351427 | 0.362155 | +0.010728 |
| 13–16 of 16 in the dominant category | 4,311 | 0.367089 | 0.374698 | +0.007609 |

The largest gain among these four groups occurred when the most frequent category accounted for 5–8 of the last 16 events. Across 4,637 feeds, the paired 95% interval was **[+0.008213, +0.016510]**. For feeds with only 1–15 events, the interval included zero.

Two additional feeds had incomplete category information. In feed `1905730`, history moved the relevant listing from rank 9 to rank 1. In feed `2830233`, it moved from rank 53 to rank 26. These individual examples are too few to estimate the effect for that segment.

[History segment analysis](notebooks/Isaev_Igor/history_segment_analysis.ipynb)

The segment notebook also defined a fallback rule. On a discovery half, it looked for a group of at least 200 feeds with a negative mean gain from History15. If one existed, it would mix Base9 and History15 equally for that group. No group met both conditions, so the fallback was never activated. The negative full-split estimate for short histories alone would have been a weak reason to introduce it.

### 5.6 Event-type filtering

We added `hist_cos_top3_type1`, the mean of the three highest similarities to historical items from events of type 1. In a separate 10,000-feed training run, full-validation NDCG rose from **0.358060 to 0.360057**, a gain of **0.001997** with a paired 95% interval of **[+0.000489, +0.003411]**.

| Ensemble | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| History15 blend | 0.361865 | 0.231598 | 0.301152 |
| History16 Type1 blend | 0.363124 | 0.233253 | 0.302387 |
| Context23 blend | **0.364611** | **0.235665** | **0.303909** |

The event-specific blend gained 0.001259 over its matched history-only blend, with a paired interval of [+0.000057, +0.002479]. Its difference from the Context23 blend was −0.001487 [−0.003101, +0.000108]. That second comparison also changes the YetiRank training setup. We retained Context23. The event-type figures come from the team's recorded experiment summary. The available notebooks do not preserve a complete rerun of this branch.


## 6. Neural ranking architectures

### 6.1 Candidate-only MLP and mean pooling

The [small neural comparison](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) uses the same candidate encoder and scoring head across three variants. An item vector and an eight-dimensional category embedding pass through a linear layer and ReLU to produce a 24-dimensional candidate vector $q$. A separate layer maps the user vector to 24 dimensions. The scoring head takes the candidate, user, five numerical features and a 24-dimensional history representation. Its hidden layer has 64 units.

The MLP sets the history representation to zero. The pooling model reuses the item encoder for past listings and concatenates the encoded item with four-dimensional type and source embeddings. Another layer produces event vectors $e_j$. For $T>0$ the pooled representation is

$$
h_u=\frac1T\sum_{j=1}^{T}e_j.
$$

Every candidate receives the same summary. Mean pooling can express broad interests cheaply, but a user who alternates between two unrelated categories may have a mean that represents neither well. Empty histories receive a zero context in all three variants.

### 6.2 Candidate-conditioned interest

Our [DIN-inspired][din] variant uses a different context for each listing. In this implementation a small network scores a candidate–event pair from their representations, difference and elementwise product.

$$
g_{ij}=\mathrm{MLP}([q_i,e_j,q_i-e_j,q_i\odot e_j]),
\qquad
h_i=\sum_{j=1}^T\frac{\exp(g_{ij})}{\sum_{\ell=1}^T\exp(g_{i\ell})}e_j.
$$

The attention network has a 32-unit hidden layer. This softmax-normalised activation is our implementation choice. The three variants used up to 64 events, AdamW with learning rate 0.001 and weight decay 0.0001, and binary cross-entropy over valid candidates. We fixed seed 42 and used 16 feeds per optimisation step.

We trained three models for three epochs on the same 10,000 feeds and evaluated them on the complete validation split.

![Neural history representation](docs/img/neural_history.png)

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| MLP | 0.325467 | 0.184985 | 0.255570 |
| MLP + mean history | 0.326423 | 0.186298 | 0.257056 |
| DIN | 0.326762 | 0.186521 | 0.257533 |

| Comparison | Δ NDCG | Paired 95% confidence interval |
|---|---:|---:|
| Mean pooling − MLP | +0.000956 | [+0.000152, +0.001796] |
| DIN − Mean pooling | +0.000338 | [−0.000177, +0.000879] |

Access to history provided a measurable improvement. The incremental benefit of candidate-conditioned attention remained uncertain at this training scale.

[MLP, mean pooling and DIN experiments](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb)

The separate nine-feature MLP at 0.334071 in the appendix comes from a different run. Substituting it for the 0.325467 control would mix two experimental designs. Likewise, the DIN score of 0.333292 belongs to epoch 2 on 500 feeds. The table above compares final epoch-3 models evaluated on all 14,423 feeds.

### 6.3 Cross-attention

A candidate may be closely related to only a few past events. In [scaled dot-product attention][attention], the candidates provide the queries $Q$ and historical events provide the keys $K$ and values $V$. For one head,

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

The mask $M$ suppresses padded events. With $n$ candidates and $T$ events, the query–key matrix has $nT$ entries per head. The small cross-attention experiment used a 64-event window. It reached 0.326408 full-validation NDCG, very close to the pooled MLP's 0.326423. Architecture and training details also changed, so the pair is a descriptive comparison.

### 6.4 X-split ARGUS and the cost of reading history

[Ploshkin et al. (2026), X-split Argus: Learning Reusable History Tokens for Efficient CTR Prediction, v1][argus] describe a split between reusable summaries of older interactions and a recent window read directly by a candidate ranker. The paper distinguishes work shared across requests from work shared across candidates in a single request. Its teacher has access to uncompressed history.

We adapted the history split to feed ranking. Our notebook computes the tokens in the forward pass and trains against binary candidate labels. It does not implement a production cache, a teacher or an autoregressive click objective. The Avito result therefore measures the behaviour of this simplified architecture on a different task.

| Design choice | Published X-split ARGUS (Table 6 and model description) | Avito experiment |
|---|---|---|
| Maximum retained history | 8,192 events | 64 events |
| Recent events available directly | 240 | Up to 16 |
| Compressed tokens | 8 | 8 |
| Computation reused | Cached summaries across requests, shared context within a request | One history representation for the candidates in a feed |
| Supervision | Autoregressive click feedback and teacher distillation | Binary cross-entropy on candidate labels |

Although both designs use eight tokens, the compression ratios and serving assumptions differ substantially. We used 16 recent positions and eight summaries as an experimental configuration. No sweep established these values as optimal.

![X-split ARGUS history compression](docs/img/argus.png)

The history window is capped at 64. Let $R=16$ and $K=8$. We keep $H_{1:R}$ and let eight learned queries $Q_c$ attend to the older events. The candidate then reads the combined memory.

$$
Z=\mathrm{MHA}(Q_c,H_{R+1:T},H_{R+1:T}),\qquad
H'=[H_{1:R},Z].
$$

For histories of at most 16 events the compressed positions are absent or masked. The implementation opens a dummy key when an entire attention row is masked and zeros that row's output. A small forward and backward pass checks histories of lengths 0, 8 and 20.

**How much work can compression save?** For $T>R$, counting query–key entries per head gives $K(T-R)+n(R+K)$ for compression followed by candidate attention, compared with $nT$ for direct attention. This ignores projections, masks, padding, memory traffic and kernel overhead. With $T=64$ and $n=100$ the counts are **2,784 vs 6,400**. For 17 events, eight tokens replace only one event and the representation expands. Compression can therefore increase work on short histories.

| Architecture | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Cross-attention, 64 historical events | 0.326408 | 0.185222 | 0.256798 |
| X-split ARGUS, dimension 32 | 0.325969 | 0.184623 | 0.256346 |
| X-split ARGUS, dimension 64 | 0.326260 | 0.184786 | 0.256699 |

All three configurations used 10,000 training feeds and three epochs. In a separate experiment, one epoch of fine-tuning on 100,000 feeds reduced tuning NDCG from 0.325537 to 0.325252.

The saved validation timings for direct attention and the 32-dimensional compressed variant were **9.95 s and 10.87 s**, respectively. The comparison is one recorded validation pass for each configuration. It offers no evidence of an end-to-end speedup. It also does not measure reuse across requests, a central motivation of the paper. The displayed notebook source currently loops over the compressed variant only. To compare both branches in a fresh run, enable both values of `compressed` and record each width separately.

The fine-tuning run used a 64-dimensional checkpoint, one additional epoch, batch size 16 and learning rate 0.0003. Training Logloss reached 0.10257. The [blend search](docs/results/argus_blend.csv) also tested ten weights from zero to one after converting YetiRank and ARGUS scores to within-feed percentile ranks. On the tuning half, 0% ARGUS scored **0.362131**, 2.5% scored 0.362005 and 10% scored 0.361012. The selected zero weight left the held-out YetiRank score at 0.363548. This experiment used percentile ranks, while the submitted Transformer ensemble used z-scores.

[ARGUS history compression](notebooks/Isaev_Igor/argus_history_compression.ipynb) · [Fine-tuning on 100k feeds](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb)

### 6.5 History Transformer

The larger network uses self-attention over event sequences, a strategy also explored in [sequential recommendation][sasrec]. Here the output is a ranking of a supplied candidate set. The model encodes the history, reads it with each candidate and compares the resulting candidate representations within the feed.

1. **Encode events.** Each event combines the normalised item vector and its missing flag with embeddings of category, event type and source. A linear projection and learned position encode order. A visible history token prevents an all-masked sequence.
2. **Construct candidate queries.** The input includes five attributes and their missing flags, the normalised item vector, its missing flag, the elementwise user–item product, cosine similarity and a category embedding. The model adds the cross-attention output through a residual connection.
3. **Compare candidates.** A projected user token precedes the updated candidate vectors. Three encoder layers attend over that set. Candidate tokens receive no positional embeddings, so reordering valid candidates should simply reorder their scores in evaluation mode.
4. **Score listings.** The MLP maps each candidate output to a scalar logit. Padding and the user token are excluded from the loss and metrics.

| Component | Configuration |
|---|---|
| History encoder | 3 Transformer layers |
| Candidate encoder | 3 Transformer layers |
| Cross-attention | Candidate queries over historical events |
| Hidden dimension | 128 |
| Attention heads | 4 |
| Feed-forward dimension | 512 |
| Activation and dropout | GELU, 0.1 |
| Maximum history length | 256 events |
| Scoring head | MLP, 128 → 64 → 1 |
| Parameters | Approximately 1.37 million |
| Optimiser | AdamW, learning rate 0.0003, weight decay 0.0001 |
| Global batch size | 64 |
| Training hardware | Two NVIDIA T4 GPUs |
| Training subset | 315,120 feeds |
| Development validation | 5,000 feeds |

### 6.6 Training objective and checkpoint selection

The [streaming implementation](notebooks/Sergey_Burik/transformer_history_3x3_multigpu_streaming.ipynb) uses [AdamW][adamw] and clips the gradient norm at 1. The loss combines per-feed BCE with a [pairwise logistic term][ranknet]. For each eligible feed, the code samples 256 positive–negative pairs with replacement, even when the number of unique pairs is smaller.

$$
B_f=\frac{1}{n_f}\sum_{i\in f}\ell(s_i,y_i),
\qquad
P_f=\frac{1}{256}\sum_{(i,j)\in\mathcal P_f}\log(1+\exp(s_j-s_i)).
$$

Here $i$ is positive and $j$ is negative. If a feed lacks either class, $P_f=0$. The minibatch objective averages over feeds,

$$
\mathcal L=\frac{1}{|\mathcal B|}\sum_{f\in\mathcal B}\left(B_f+0.5P_f\right).
$$

This gives each feed the same outer weight as the competition metric. The pairwise term rewards larger positive–negative margins. It does not directly apply a logarithmic rank discount.

![Training loss, validation Logloss and validation NDCG on independent scales](docs/img/losses.png)

| Epoch | Train loss | Val Logloss | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.502881 | 0.142797 | 0.355083 | 0.222606 | 0.292481 |
| 2 | 0.496407 | 0.142797 | 0.357325 | 0.225878 | 0.295267 |
| 3 | 0.494568 | 0.142445 | 0.358183 | 0.225888 | 0.296072 |
| 4 | 0.492932 | 0.142117 | 0.359911 | 0.227813 | 0.297562 |
| 5 | 0.491029 | 0.142095 | 0.359082 | 0.228928 | 0.297308 |
| 6 | 0.489202 | 0.141990 | 0.359318 | 0.229048 | 0.297888 |

Full-list NDCG peaked at epoch 4. Validation Logloss continued to decrease, and the truncated ranking metrics peaked at epoch 6. We selected the checkpoint using the competition's full-list metric.

| Evaluation dataset | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Development subset, 5,000 feeds | 0.359911 | 0.227813 | 0.297562 |
| Full validation, 14,423 feeds | 0.357132 | 0.226817 | 0.294698 |

The validation loss is BCE alone. Training loss also contains the pairwise term, so their absolute values cannot be interpreted as a generalisation gap. The best observed epoch depends on the metric. In particular, selecting by Logloss would have chosen epoch 6, whose full-list NDCG was 0.000593 below epoch 4.

<details>
<summary>Full-list NDCG by epoch with exact values</summary>

![History Transformer validation NDCG](docs/img/transformer_epochs.png)

</details>

The training notebooks contain source code. The six epochs are transcribed from the team's Kaggle logs in the [training guide](notebooks/Sergey_Burik/README.md). The [scoring notebook](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) identifies the epoch-4 checkpoint. The [joined validation run](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) provides the full-split metrics.

## 7. Ensemble construction

### 7.1 Can a weaker standalone model help?

![Full-validation NDCG](docs/img/models.png)

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| YetiRank Base9 | 0.352593 | 0.220146 | 0.289703 |
| Pointwise Context23 | 0.356655 | 0.225107 | 0.294805 |
| History Transformer | 0.357132 | 0.226817 | 0.294698 |
| YetiRank History15 | 0.362139 | 0.231434 | 0.301079 |
| YetiRank Context23 | 0.362840 | 0.232842 | 0.301673 |
| **Final ensemble** | **0.364611** | **0.235665** | **0.303909** |

The 23-feature YetiRank model led the individual components. A model with a lower mean score can still change useful pairwise decisions. What matters for a blend is which candidates move past each other and how much the resulting discount changes.

The Transformer trailed YetiRank by 0.016876 NDCG on 479 feeds with 1–16 events. The gap narrowed to 0.003082 on 10,148 feeds with 129–256 events. This post hoc breakdown suggests that the relative performance of the two models varies with history length. We did not tune a history-dependent gate.

![Final ensemble architecture](docs/img/ensemble.png)

| Model | Weight | Architecture and objective |
|---|---:|---|
| CatBoost YetiRank | **63%** | Groupwise ranking over 23 engineered features |
| History Transformer | **27%** | Three history layers, candidate-to-history cross-attention, three candidate layers and a combined BCE/pairwise objective |
| CatBoost Pointwise | **10%** | Binary Logloss over the same 23 engineered features |

### 7.2 Per-feed standardisation

The independently trained models produce scores on different scales. A direct average can give too much influence to the model with the largest output variance. For each model $m$ and feed $f$, we computed the mean and population standard deviation of its scores.

$$
\mu_{m,f}=\frac{1}{n_f}\sum_{i\in f}s_{m,i},
\qquad
\sigma_{m,f}=\sqrt{\frac{1}{n_f}\sum_{i\in f}(s_{m,i}-\mu_{m,f})^2}.
$$

$$
z_{m,i}=\frac{s_{m,i}-\mu_{m,f}}{\sigma_{m,f}}.
$$

A model assigning identical scores to every candidate in a feed contributes zero. Pointwise CatBoost contributes its raw output (`RawFormulaVal`) before standardisation.

$$
S_i=0.63z_{\mathrm{YetiRank},i}+0.27z_{\mathrm{Transformer},i}+0.10z_{\mathrm{Pointwise},i}.
$$

Standardisation preserves the within-feed order of any nonconstant model and makes its contribution invariant to a positive affine rescaling of its raw scores. It does change the balance between models relative to averaging raw scores. It can amplify a model with a small but nonzero spread, so the benefit of this choice must be assessed empirically.

### 7.3 Two-model and three-model blends

With the Transformer omitted, the best of five YetiRank–pointwise settings gave the classifier 25% of the weight.

| YetiRank | Pointwise | Full-validation NDCG | NDCG@10 | NDCG@30 |
|---:|---:|---:|---:|---:|
| 100% | 0% | 0.362840 | 0.232842 | 0.301673 |
| 90% | 10% | 0.363221 | 0.233133 | 0.301926 |
| 75% | 25% | **0.363291** | **0.233392** | **0.302156** |
| 50% | 50% | 0.361760 | 0.230843 | 0.300675 |
| 0% | 100% | 0.356655 | 0.225107 | 0.294805 |

Once the Transformer was included, a different pointwise weight was preferred. The two-model reference for this search was YetiRank plus Transformer. Its components retained a fixed 70/30 ratio.

![Selecting the pointwise CatBoost weight](docs/img/weights.png)

| Pointwise | YetiRank | Transformer | Tuning NDCG | Holdout NDCG |
|---:|---:|---:|---:|---:|
| 0% | 70% | 30% | 0.363400 | 0.365043 |
| **10%** | **63%** | **27%** | **0.363890** | **0.365333** |
| 25% | 52.5% | 22.5% | 0.363162 | — |

The selected blend gained **0.000490** on the tuning half and **0.000289** on the held-out half, calculated before rounding. Its score across both halves was **0.364611**.

We used a permutation of unique feed IDs with NumPy seed 42. The first 7,211 feeds formed the tuning set. We evaluated only the zero-weight reference and the selected setting on the remaining 7,212 feeds. This comparison checks the additional contribution of pointwise CatBoost. The paired gain of **0.001772** in Section 5 has a different baseline, the standalone YetiRank model.

### 7.4 Recovering the submitted scores

The notebook assembled test predictions from three files already available on disk. Let $Y,T,P$ denote standardised model scores. The saved two-model files held $B=0.70Y+0.30T$ and $C=0.75Y+0.25P$. The third file contained raw YetiRank scores which we standardised to obtain $Y$. Substitution gives

$$
0.90B+0.40C-0.30Y
=(0.63+0.30-0.30)Y+0.27T+0.10P.
$$

The negative coefficient cancels the duplicated YetiRank contribution. The resulting three weights are all positive. This reconstruction assumes that the same YetiRank predictions and population standardisation were used in the intermediate files. The [submission notebook](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) performs one-to-one outer joins and checks that every key has all three values.

| File | Role |
|---|---|
| `submission_context23_transformer_zscore_70_30.parquet` | Standardised blend $B$ |
| `submission_yetirank75_pointwise25_100k.parquet` | Standardised blend $C$ |
| `submission_context23_100k.parquet` | Raw ranker predictions |
| `submission_yeti63_transformer27_pointwise10.parquet` | Final 2,904,806-row output |

### Public submissions

The bars show all 12 recorded submissions in chronological order. The line tracks the best public NDCG so far.

![Public leaderboard progress](docs/img/progress.png)

| # | Submitted approach | Public NDCG | Gain over previous best |
|---|---:|---:|---:|
| 1 | Tuned YetiRank · 10k | 0.343280 | — |
| 2 | Baseline Transformer · 10k | 0.322112 | — |
| 3 | ARGUS · initial run | 0.317010 | — |
| 4 | Pointwise Base9 · 50k | 0.336916 | — |
| 5 | ARGUS · d64 | 0.317449 | — |
| 6 | YetiRank History15 · 10k | 0.348267 | +0.004987 |
| 7 | YetiRank History15 · 100k | 0.351095 | +0.002828 |
| 8 | YetiRank Context23 · 100k | 0.353074 | +0.001979 |
| 9 | Context23 + Transformer | 0.354135 | +0.001060 |
| 10 | Context23 + Transformer · per-feed z-score | 0.355511 | +0.001376 |
| 11 | YetiRank + Pointwise · 75/25 | 0.354288 | — |
| 12 | YetiRank + Transformer + Pointwise · 63/27/10 | 0.356257 | +0.000746 |

The table follows the recorded ODS submission order. Scores are rounded to six decimals. Improvements use the unrounded [public scores](docs/results/submissions.csv). The public record rose from 0.343280 to 0.356257, a relative gain of about 3.78%. Submission 9 has a truncated file name in the history. We can identify the component models but cannot safely attribute the entire change from submission 9 to 10 to standardisation alone.

The best public score and the local full-validation score describe different time periods. Neither establishes the final private rank. The team records do not identify a verified private score.

## 8. Ranking error analysis

### 8.1 How length changes retrieval

We examined **10,742 validation feeds containing exactly one positive listing**. Hit@10 measures how often the model places that listing in the first ten positions. Under a uniformly random ranking the probability is $\min(10/n_f,1)$.

![Top-10 retrieval by feed length](docs/img/hit10.png)

| Feed length | Feeds | Median positive rank | Ensemble Hit@10 | Random Hit@10 |
|---|---:|---:|---:|---:|
| 1–10 | 1,130 | 2.5 | 100% | 100% |
| 11–30 | 2,462 | 6 | 74.78% | 54.75% |
| 31–60 | 2,147 | 12 | 44.85% | 23.62% |
| 61–100 | 1,684 | 21 | 29.22% | 12.95% |
| 101–200 | 1,983 | 38 | 18.91% | 7.34% |
| 201+ | 1,336 | 64 | 12.57% | 3.98% |

Across all single-positive feeds, the ensemble achieved **46.26% Hit@10** with a median positive rank of **12**. For feeds with more than 200 candidates, the relevant listing reached the top ten about **3.16 times** as often as under random ranking.

### Where do missed positives end up?

Of the 5,773 top-ten misses, almost 48% occurred in feeds containing more than 100 candidates. Among the longest feeds, 39.1% of missed positives ranked below position 100.

![Where missed listings ranked](docs/img/ranking_errors.png)

[Exploratory data analysis](notebooks/Isaev_Igor/feed_eda_and_reweighting_run.ipynb) · [Ranking errors and reweighting](notebooks/Isaev_Igor/ranking_errors_and_reweighting.ipynb)

Among all 5,773 misses, 1,764 positives fell at ranks 11–20 and 1,008 at ranks 21–30. Those 2,772 near misses account for 48.0% of failures. In feeds longer than 200 candidates, 457 of 1,168 misses were below position 100. A reranker restricted to a short list could only recover positives that survived the preceding stage.

### 8.2 Shared errors and the limits of model selection

**Question 1. Could a different component have retrieved the listing?** We restricted the analysis to 1,547 feeds with more than 100 candidates, a single positive and an ensemble rank worse than 50 for that positive. We then looked up the positive's rank under each component.

| Model | Median positive rank | Feeds in top 10 | Feeds in top 30 |
|---|---:|---:|---:|
| YetiRank | 93 | 0 | 6 |
| History Transformer | 91 | 7 | 72 |
| Pointwise CatBoost | 94 | 12 | 60 |

| Best rank achieved by any component | Feeds | Share |
|---|---:|---:|
| 1–10 | 19 | 1.2% |
| 11–30 | 114 | 7.4% |
| 31–50 | 278 | 18.0% |
| 51+ | 1,136 | 73.4% |

Even an oracle choosing one existing model per feed could have recovered only 19 of these positives into the top ten. That bound applies to selecting a complete component ranking on this particular subset. A new combination of scores could create an order produced by none of the components. The same numbers cannot be used to compare unconditional model quality because selection already depends on the ensemble failure.

**Question 2. What distinguishes positives overlooked by all three models?** We now use all validation feeds, including feeds with multiple positives. We found **3,971 of 21,983 positive listings** ranked below position 50 by every component. For each missed listing we computed the mean feature value over negative candidates in the ensemble's top ten in that same feed. Each row below uses only pairs with both feature values available.

![History features of shared misses and top-ten negatives from the same feeds](docs/img/shared_misses.png)

| Feature | Valid pairs | Missed positive | Mean of top-10 negatives |
|---|---:|---:|---:|
| Category share in the latest 16 events | 3,934 | 0.198252 | 0.550513 |
| Mean of three strongest historical similarities | 3,931 | 0.726490 | 0.895338 |
| Mean similarity in the latest eight events | 3,931 | 0.495877 | 0.672130 |
| Exact item count in the latest 64 events | 3,966 | 0 | 0 |

The first row uses a 16-event diagnostic, while the CatBoost feature uses up to 64. A feed with multiple missed positives can contribute multiple pairs. This is a listing-weighted contrast, unlike the feed-weighted competition score.

One plausible explanation is that recent similarity favours familiar listings when users are exploring other categories. There is also a selection effect. The models already use similarity, and we selected one group from their highest scores and the other from their lowest-ranked positives. A difference can arise even when similarity is useful overall. To test the exploration hypothesis, define a novelty group without using predictions and compare matched rankers on fresh feeds.

### 8.3 Matching the length distribution

A separate 10,000-feed experiment replaced 1,021 training feeds to approach the validation length histogram. The number of training candidates rose from 772,638 to 948,157. The matched sample retained the same number of feeds but changed their identities and total row count.

| Feed length | Original train | Matched train | Validation | Δ NDCG |
|---|---:|---:|---:|---:|
| 1–10 | 1,173 | 842 | 1,214 | −0.001213 |
| 11–30 | 2,554 | 1,970 | 2,842 | −0.002339 |
| 31–60 | 2,004 | 1,898 | 2,738 | −0.001193 |
| 61–100 | 1,481 | 1,611 | 2,323 | +0.000969 |
| 101–200 | 1,713 | 2,070 | 2,985 | +0.003496 |
| 201+ | 1,075 | 1,609 | 2,321 | −0.001553 |

The 101–200 segment improved, but shorter feeds and the very longest feeds lost ground. Overall NDCG moved from **0.352501 to 0.352341**. Weighting each segment's change by its validation feed count recovers the overall change of approximately −0.000160. [Segment results](docs/results/resampling.csv)

### 8.4 Reweighting difficult feeds

The training rule required more than 100 candidates and exactly one positive. For both `f1` and `f3`, the positive had to be in the bottom quarter of its feed according to $(\mathrm{average\ rank}-1)/(n_{\mathrm{valid}}-1)$. This identified 1,279 of 100,000 training feeds and 319 validation feeds. The rule uses labels to define training weights and retrospective evaluation groups. It cannot be used directly to route unlabelled test feeds.

We doubled the training weight of feeds classified as difficult and compared the model with an otherwise matched YetiRank configuration.

| Evaluation segment | Original weights | Increased weights | Δ NDCG |
|---|---:|---:|---:|
| Difficult feeds | 0.144270 | 0.147319 | +0.003049 |
| Remaining feeds | 0.367867 | 0.367391 | −0.000476 |
| Full validation | 0.362922 | 0.362524 | −0.000398 |

The difficult segment improved, but the paired 95% interval for the overall difference was **[−0.001806, +0.001056]**.

These two models used 150 trees, depth 6, learning rate 0.15 and seed 42. The 0.362922 control therefore belongs to a separate experiment from the 96-tree Context23 checkpoint used for submission. The 319 targeted feeds represent just 2.2% of validation. Their improvement was too small to offset a slight decline across all other feeds.

### 8.5 Ranking within categories

We tested the percentile rank of each candidate's historical similarity within its own category.

| Configuration | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Context23 | 0.352501 | 0.219663 | 0.289943 |
| Context24 | 0.351376 | 0.217680 | 0.288442 |
| Change | −0.001125 | −0.001982 | −0.001501 |

The paired 95% confidence interval was **[−0.003464, +0.001252]**. We retained the original Context23 configuration.

The extra feature was `hist_cos_top3_category_pct`. We grouped by feed and category, used average ranks for tied values and left the result missing when fewer than two valid similarities existed. This test and the length-matching experiment share the 0.352501 control. The [error notebook](notebooks/Isaev_Igor/ranking_errors_and_reweighting.ipynb) records both interventions.


## 9. Engineering and computational constraints

### 9.1 Moving data through limited memory

The training embedding table has 81,557,944 rows and 128 columns. The file occupies 10,439,416,832 bytes, approximately 9.72 GiB. Reading the entire file into a dense float32 array would require roughly 38.9 GiB before allocating candidate tables, model parameters or intermediate activations. The feature builders open a NumPy memory map in the supplied storage format and convert selected rows to float32.

The [feature preparation notebook](notebooks/Isaev_Igor/context23_feature_preparation.ipynb) reads Parquet in batches, constructs the nine base and six history features and caches them. The pipeline can then derive feed-relative ranks on grouped candidates without repeating the embedding lookups. The 100,000-feed training cache contains 7,789,554 candidates. Selection and sorting must preserve complete feeds because a partial group changes its relative ranks.

### 9.2 Streaming Transformer training

The initial implementation loaded whole tables and exhausted available RAM. The [streaming version](notebooks/Sergey_Burik/transformer_history_3x3_multigpu_streaming.ipynb) reads chunks of 128 feeds, uses training-derived vocabularies and medians, and pads variable-length sequences at batch construction. It shuffles within chunks. This limits the available permutations compared with globally shuffling all feeds.

The recorded Kaggle run used a global batch of 64 on two NVIDIA T4 GPUs. The source defaults to batch 8, uncapped train and validation files, and up to 20 epochs. To target the recorded data scale, set `train_feeds=315120`, `val_feeds=5000` and `batch_size=64`. Six logged epochs are available. The final stopping epoch is unknown. A saved `model.pt` includes weights, preprocessing, configuration, epoch and metrics. It omits optimiser and RNG state, so it is insufficient to resume the identical training trajectory.

### 9.3 Alignment, inference and submission

Some older validation caches lacked `item_id`. The main ablation sorted by feed with stable row order, checked labels and supplied attributes against the source, then verified that rescoring the cached features reproduced the keyed Context23 predictions. New predictions were joined by feed and listing ID. This is important because two files can contain the same number of rows in different orders.

The final output has 28,595 feeds and 2,904,806 candidates. A valid submission contains exactly the keys in the provided template, one finite score per key and no duplicates. Matching the component files to one another is necessary but cannot detect a key that is missing from every file. An independent rerun should also compare the final key set with the supplied template.

## 10. What did not work

| Hypothesis | Observed outcome | Decision |
|---|---|---|
| A learned interest weight should improve on a pooled history | DIN gained 0.000338, with a paired interval spanning zero | Keep mean pooling as the simple neural reference |
| A shorter attention memory should speed up the small model | The compressed 32-dimensional run took 10.87 s on validation versus 9.95 s for direct attention | Make no serving-speed claim from the token count |
| Fine-tuning ARGUS on more feeds should improve ranking | Tuning NDCG moved from 0.325537 to 0.325252 | Exclude the fine-tuned model |
| Every neural ranker should add diversity | A ten-weight search selected zero ARGUS weight | Use the Transformer predictions in the final ensemble |
| A larger pointwise share should help a three-model blend | 25% scored 0.363162 on tuning versus 0.363890 at 10% | Retain the 10% weight |
| Better performance on difficult feeds should improve the aggregate | Targeted feeds gained 0.003049 but overall NDCG fell by 0.000398 | Keep the original training weights |
| Matching the validation length mix should improve transfer | Full-validation NDCG changed by −0.000160 | Keep the original sampling scheme |
| Within-category rank should add context | Full-validation NDCG changed by −0.001125 | Retain 23 features |

These experiments tested specific implementations and budgets. For example, the percentile blend with ARGUS and the z-score blend with the Transformer changed both the neural component and the transformation. Their outcomes alone cannot identify which difference mattered more.

## 11. Limitations and future work

**Validation reuse.** We selected features, epochs, model configurations and weights using the same chronological validation period. A stronger follow-up would reserve a later untouched period, freeze the pipeline and run it once. Where persistent user identifiers are available, a user-level block bootstrap would help assess dependence between feeds.

**Training budget.** The 100,000-feed CatBoost models used roughly 3.2% of available training feeds. The Transformer used about 10%. A useful scaling experiment would keep the validation set, feature definitions, random seeds and stopping protocol fixed across nested 10k, 50k, 100k and 200k training subsets. The [200k notebook](notebooks/Isaev_Igor/training_subset_200k_preparation.ipynb) records preparation of 100,000 original and 100,000 additional unique feeds. We found no completed 200k evaluation in the saved outputs.

**Uncertainty across runs.** Repeating the main ablation across seeds would separate optimisation variance from feed-sampling uncertainty. For small effects such as Context23 versus History15, the change in mean and the distribution of per-seed differences should both be reported. The segment intervals are exploratory and have no correction for multiple comparisons.

**Novelty and changing interests.** A follow-up could define a novel positive as a listing whose category is absent from the previous 16 known events. Evaluation should include both novel and familiar positives and report the fraction of excluded histories. A promising test is whether a candidate-conditioned history model helps the novelty group without hurting the full population. A routing rule at inference would have to rely only on information available before the user acts.

**Compression.** A controlled latency test should hold hidden width, device, batch size and candidate set fixed. It should report compression cost separately from ranking latency and vary the number of requests reusing the same historical summary. Only such a test could show whether the offline reuse mechanism described in [X-split ARGUS][argus] would help this workload.

## 12. Conclusions and reproducibility

The main result was the value of a compact behavioural representation. Six history features improved the matched YetiRank comparison by **0.009546**, including gains for several levels of category concentration. Combining the 23-feature ranker with two other models delivered another **0.001772** over that ranker. The strongest remaining challenge was the group of long feeds in which every model pushed the only relevant listing below the first 50 positions.

### Recreate the figures

Run the following from the repository root. The [plotting script](docs/figures.py) reads the [CSV tables](docs/results/), computes the analytical metric curves and draws the architecture diagrams. No model or competition data are required for these figures.

```bash
python -m pip install numpy matplotlib
python docs/figures.py
```

### Reproduce the experiments

The notebooks preserve intermediate research states. Paths refer to Colab, Google Drive or Kaggle mounts and must be adapted to a local dataset. Start with the original [competition data][ods] and the organisers' baseline code. The main Python dependencies are NumPy, pandas, Polars, PyArrow, PyTorch, CatBoost, Matplotlib and tqdm. Notebook-specific dependencies appear in setup cells.

| Stage | Entry point | Inputs and outputs |
|---|---|---|
| Baselines | [CatBoost and Transformer](notebooks/Isaev_Igor/baseline_catboost_and_transformer.ipynb) | Competition data and baseline scripts → initial checkpoints and full-validation scores |
| History experiments | [MLP and DIN](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) · [ARGUS](notebooks/Isaev_Igor/argus_history_compression.ipynb) | Candidate arrays and histories → small-model comparisons |
| Tree features | [Feature cache](notebooks/Isaev_Igor/context23_feature_preparation.ipynb) · [Ranker](notebooks/Isaev_Igor/yetirank_context23_100k.ipynb) | Parquet and embedding maps → cached features and `context23_100k.cbm` |
| Classifier | [Setup](notebooks/Isaev_Igor/pointwise_context23_setup.ipynb) · [Training](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) | Same feature cache → `pointwise_context23_100k.cbm` and keyed predictions |
| Transformer | [Training](notebooks/Sergey_Burik/README.md) · [Scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) | History model checkpoint and validation data → `val_transformer_epoch4.parquet` |
| Attribution | [Ablation](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) · [Segments](notebooks/Isaev_Igor/history_segment_analysis.ipynb) | Keyed predictions and feature cache → paired comparisons and `val_ablation_scores.parquet` |
| Final predictions | [Submission assembly](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) | Three intermediate test files from Section 7.4 → final Parquet |

The repository includes 19 notebooks, saved outputs for many runs and summaries of other runs. Exact regeneration of the submitted file requires the external competition files, model checkpoints and intermediate predictions. In particular, the assembly cell expects a precomputed 70/30 blend. When those intermediates are unavailable, fresh component scores can be combined directly using Section 7.2. A retrained model may produce different scores.

## 13. References

### Competition, evaluation and statistics

1. Avito and Open Data Science (2026). [Avito ML Cup 2026, Personalised Ranking][ods]. Task, input format, data split and metric. [Leaderboard][leaderboard].
2. K. Järvelin and J. Kekäläinen (2002). [Cumulated gain-based evaluation of IR techniques][ndcg]. *ACM Transactions on Information Systems*, 20(4), 422–446.
3. T.-Y. Liu (2009). [Learning to Rank for Information Retrieval][ltr]. *Foundations and Trends in Information Retrieval*, 3(3), 225–331.
4. B. Efron (1979). [Bootstrap Methods: Another Look at the Jackknife][bootstrap]. *The Annals of Statistics*, 7(1), 1–26.

### Boosting and ranking objectives

5. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush and A. Gulin (2018). [CatBoost: unbiased boosting with categorical features][cat]. *NeurIPS*.
6. A. Gulin, I. Kuralenok and D. Pavlov (2011). [Winning The Transfer Learning Track of Yahoo!’s Learning To Rank Challenge with YetiRank][yeti]. *Proceedings of Machine Learning Research*, 14, 63–76.
7. I. Lyzhin, A. Ustimenko, A. Gulin and L. Prokhorenkova (2022). [Which Tricks Are Important for Learning to Rank?][tricks] arXiv:2204.01500.
8. CatBoost. [Ranking objectives and metrics][catdocs]. Implementation reference for YetiRank and NDCG.
9. C. Burges et al. (2005). [Learning to Rank using Gradient Descent][ranknet]. *ICML*. Pairwise logistic ranking.

### Neural recommendation and sequence modelling

10. G. Zhou et al. (2017). [Deep Interest Network for Click-Through Rate Prediction][din]. arXiv:1706.06978.
11. A. Vaswani et al. (2017). [Attention Is All You Need][attention]. *NeurIPS*.
12. W.-C. Kang and J. McAuley (2018). [Self-Attentive Sequential Recommendation][sasrec]. arXiv:1808.09781.
13. A. Ploshkin, N. Stepanov, A. Pismenny, V. Ovchinnikov and N. Savushkin (2026). [X-split Argus: Learning Reusable History Tokens for Efficient CTR Prediction][argus]. arXiv:2611.24283v1, 18 November 2026. The history split in Section 6.4 draws on this work.
14. I. Loshchilov and F. Hutter (2017). [Decoupled Weight Decay Regularization][adamw]. arXiv:1711.05101.

## Appendix experiment log

The tables below preserve earlier checkpoints, hyperparameter trials and subset results. The main text uses the matched comparisons where available. Rows marked with a dash have an unrecorded value. The team experiment table supplements the saved notebook outputs, including the earlier History15 model, the separate nine-feature MLP and the early two-epoch Transformer. The CPU checkpoint at 0.290315 is labelled epoch 1 in the executed notebook.

<details>
<summary><strong>CatBoost ranking experiments</strong></summary>

| Configuration | Train feeds | Validation feeds | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|---:|---:|
| YetiRank, LR 0.40 | 2,000 | 500 | 0.345183 | 0.211419 | 0.282242 |
| YetiRank, LR 0.15 | 2,000 | 500 | 0.347687 | 0.216214 | 0.282730 |
| YetiRank, LR 0.40 | 2,000 | 14,423 | 0.342370 | 0.206325 | 0.277165 |
| YetiRank, LR 0.15 | 2,000 | 14,423 | 0.343981 | 0.209169 | 0.278328 |
| YetiRank, LR 0.40, L2 5 | 10,000 | 14,423 | 0.348738 | 0.214207 | 0.284728 |
| YetiRank, LR 0.15, L2 1 | 10,000 | 14,423 | 0.349459 | 0.215928 | 0.285661 |
| Base9, 54 trees | 10,000 | 14,423 | 0.349572 | 0.216190 | 0.285909 |
| Tuned YetiRank, 80 trees | 10,000 | 14,423 | 0.350426 | 0.217263 | 0.286496 |
| History15, 36 trees | 10,000 | 14,423 | 0.359722 | 0.227986 | 0.297976 |
| Base9, ablation | 100,000 | 14,423 | 0.352593 | 0.220146 | 0.289703 |
| History15, 104 trees, ablation | 100,000 | 14,423 | 0.362139 | 0.231434 | 0.301079 |
| History15, 130 trees, earlier run | 100,000 | — | 0.362414 | 0.232005 | 0.301658 |
| Context23 | 100,000 | 14,423 | 0.362840 | 0.232842 | 0.301673 |

The 130-tree History15 result belongs to an earlier run. The paired comparisons use the 104-tree model.

**YetiRank hyperparameter search on 10,000 training feeds and full validation**

| Learning rate | L2 | Trees | NDCG | NDCG@10 | NDCG@30 |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 5 | 80 | **0.350426** | 0.217263 | 0.286496 |
| 0.07 | 5 | 187 | 0.349958 | 0.216612 | 0.286329 |
| 0.07 | 20 | 209 | 0.349772 | 0.216328 | 0.285965 |
| 0.15 | 1 | 74 | 0.349459 | 0.215928 | 0.285661 |
| 0.07 | 1 | 81 | 0.349186 | 0.215821 | 0.285491 |
| 0.40 | 20 | 42 | 0.348776 | 0.215163 | 0.284565 |
| 0.40 | 5 | 32 | 0.348738 | 0.214207 | 0.284728 |
| 0.15 | 20 | 47 | 0.347711 | 0.214585 | 0.283257 |
| 0.40 | 1 | 24 | 0.347339 | 0.213640 | 0.282698 |

[Baseline and hyperparameter search](notebooks/Isaev_Igor/baseline_catboost_and_transformer.ipynb)

</details>

<details>
<summary><strong>Pointwise CatBoost experiments</strong></summary>

Andrew Pribytkov adapted the nine-feature baseline to binary classification with Logloss. The grid search evaluated 13 configurations on 50,000 training feeds and 10,000 validation feeds. The selected model used depth 8, learning rate 0.15, L2 regularisation 3 and 130 trees.

| Configuration | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Initial configuration | 0.345924 | 0.211424 | 0.281592 |
| Selected configuration | **0.347386** | **0.212542** | **0.283863** |

The standalone submission achieved 0.336916 public NDCG. The final ensemble used a separate pointwise model trained on 100,000 feeds with Context23 features.

[Pointwise CatBoost notebook](notebooks/Andrew_Pribytkov/catboost_pointwise_base9_grid.ipynb) · [Complete grid search](notebooks/Andrew_Pribytkov/results.csv)

</details>

<details>
<summary><strong>Neural network experiments</strong></summary>

| Architecture | Train feeds | Validation feeds | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|---:|---:|
| Baseline Transformer, epoch 1 | 2,000 | 500 | 0.277632 | 0.126542 | 0.197578 |
| Cross-attention, 64 events | 2,000 | 500 | 0.288427 | 0.138389 | 0.206226 |
| X-split ARGUS | 2,000 | 500 | 0.296716 | 0.149075 | 0.221883 |
| MLP without history | 10,000 | 500 | 0.329712 | 0.197426 | 0.265920 |
| MLP + Mean History | 10,000 | 500 | 0.331759 | — | 0.268222 |
| DIN, epoch 2 | 10,000 | 500 | 0.333292 | — | 0.267528 |
| DIN, epoch 3 | 10,000 | 500 | 0.329634 | — | 0.265157 |
| Baseline Transformer, CPU, epoch 1 | 2,000 | 14,423 | 0.290315 | 0.139939 | 0.209041 |
| Baseline Transformer, CPU, epoch 5 | 2,000 | 14,423 | 0.323650 | 0.182448 | 0.253178 |
| Baseline Transformer, CPU, epoch 5 | 10,000 | 14,423 | 0.329890 | 0.190709 | 0.260708 |
| Candidate-only MLP, nine base features | 10,000 | 14,423 | 0.334071 | 0.196497 | 0.266580 |
| MLP without history, controlled comparison | 10,000 | 14,423 | 0.325467 | 0.184985 | 0.255570 |
| MLP + Mean History | 10,000 | 14,423 | 0.326423 | 0.186298 | 0.257056 |
| DIN | 10,000 | 14,423 | 0.326762 | 0.186521 | 0.257533 |
| Cross-attention, 64 events | 10,000 | 14,423 | 0.326408 | 0.185222 | 0.256798 |
| X-split ARGUS, dimension 32 | 10,000 | 14,423 | 0.325969 | 0.184623 | 0.256346 |
| X-split ARGUS, dimension 64 | 10,000 | 14,423 | 0.326260 | 0.184786 | 0.256699 |
| History Transformer, earlier two-epoch run | 315,120 | 5,000 | 0.356900 | 0.225200 | 0.294400 |
| History Transformer, best of six epochs | 315,120 | 5,000 | 0.359911 | 0.227813 | 0.297562 |
| History Transformer, selected checkpoint | 315,120 | 14,423 | 0.357132 | 0.226817 | 0.294698 |

</details>

[Back to overview](README.md) · [Contents](#contents) · [Contributors](AUTHORS.md)

[ods]: https://ods.ai/competitions/avitotechrecsys2026
[leaderboard]: https://ods.ai/competitions/avitotechrecsys2026/leaderboard
[ndcg]: https://doi.org/10.1145/582415.582418
[ltr]: https://doi.org/10.1561/1500000016
[bootstrap]: https://doi.org/10.1214/aos/1176344552
[cat]: https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html
[yeti]: https://proceedings.mlr.press/v14/gulin11a
[tricks]: https://arxiv.org/abs/2204.01500
[catdocs]: https://catboost.ai/docs/en/concepts/loss-functions-ranking
[ranknet]: https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf
[din]: https://arxiv.org/abs/1706.06978
[attention]: https://arxiv.org/abs/1706.03762
[sasrec]: https://arxiv.org/abs/1808.09781
[argus]: https://arxiv.org/abs/2611.24283v1
[adamw]: https://arxiv.org/abs/1711.05101
