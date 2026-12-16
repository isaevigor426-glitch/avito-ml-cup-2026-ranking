# Avito ML Cup 2026 — Personalised Feed Ranking

Team solution for the **Avito ML Cup 2026** competition, Personalised Ranking track (October–December 2026).

Given a user's recent interactions and a set of candidate listings, which listings should appear first in their recommendation feed?

**Best public NDCG 0.356257** · **Full-validation NDCG 0.364611**

Our best submission combined **CatBoost YetiRank, a history-aware Transformer and pointwise CatBoost**. We standardised each model's scores within each feed and combined them with weights of 63%, 27% and 10%.

The largest measured improvement came from six features describing how closely each candidate matched the user's recent activity. They added **0.009546 NDCG** to the nine-feature CatBoost baseline. The three-model ensemble gained **0.001772** over the 23-feature YetiRank model in the main ablation study.

| Metric | Final ensemble |
|---|---:|
| Public NDCG | **0.356257** |
| Validation NDCG | **0.364611** |
| Validation NDCG@10 | **0.235665** |
| Validation NDCG@30 | **0.303909** |
| Validation feeds | 14,423 |
| Test feeds | 28,595 |
| Test predictions | 2,904,806 |

The leaderboard results refer to the public test split. The final private score and rank are unverified.

[Technical report](REPORT.md) · [Contributors](AUTHORS.md) · [Experiment notebooks](notebooks/) · [Chart data](docs/results/)

## Task and evaluation

The organisers supplied the candidate listings for each feed. A listing received a positive label if the user performed at least one target action.

| Item | Specification |
|---|---|
| Task | Personalised learning to rank |
| Training dataset | 3,151,208 feeds |
| Validation dataset | 14,423 feeds, 1,389,971 candidates |
| Test dataset | 28,595 feeds, 2,904,806 candidates |
| Candidate features | Five anonymised numerical features and category information |
| Embeddings | 128-dimensional user and item representations |
| User history | Up to 256 historical events |
| Target | Binary user engagement |
| Primary metric | Mean per-feed NDCG |
| Additional metrics | NDCG@10 and NDCG@30 |
| Data split | Chronological train, validation and test |
| Public / private split | Approximately 30% / 70% of test feeds |
| Submission format | Parquet containing `feed_id`, `item_id` and `score` |

### Ranking metric

For a feed $f$ with $n_f$ candidates, let $\pi$ sort listings by decreasing predicted relevance. The binary label at position $i$ is $y_{\pi(i)}$.

$$
\mathrm{DCG}(f)=\sum_{i=1}^{n_f}\frac{y_{\pi(i)}}{\log_2(i+1)},
\qquad
\mathrm{NDCG}(f)=\frac{\mathrm{DCG}(f)}{\mathrm{IDCG}(f)}.
$$

IDCG is the DCG of an ideal ranking, with all relevant listings first. The competition averages NDCG over feeds.

$$
\mathrm{NDCG}=\frac{1}{|\mathcal F|}\sum_{f\in\mathcal F}\mathrm{NDCG}(f).
$$

Every feed receives equal weight regardless of length. Scores only need to be comparable within a feed. The official metric breaks ties by placing negative candidates before positive ones and assigns a score of 1 to feeds without positives.

The organisers randomly shuffled validation and test candidates before showing them to users. They withheld the original display positions.

## Results and competition progress

### Public leaderboard progress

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

The best submission gained **0.012977 NDCG** over the first tuned CatBoost submission, a relative improvement of approximately **3.78%**. Training data, features and model configurations changed between submissions. The [paired comparisons](#paired-bootstrap-confidence-intervals) below isolate the effects of individual changes more closely.

### Individual models and ensembles

All six models were evaluated on the same 14,423 validation feeds.

![Full-validation NDCG](docs/img/models.png)

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| YetiRank Base9 | 0.352593 | 0.220146 | 0.289703 |
| Pointwise Context23 | 0.356655 | 0.225107 | 0.294805 |
| History Transformer | 0.357132 | 0.226817 | 0.294698 |
| YetiRank History15 | 0.362139 | 0.231434 | 0.301079 |
| YetiRank Context23 | 0.362840 | 0.232842 | 0.301673 |
| Final ensemble | 0.364611 | 0.235665 | 0.303909 |

The Transformer scored below YetiRank on its own. On the public leaderboard, combining their standardised scores improved NDCG from 0.353074 to 0.355511. Adding pointwise CatBoost raised it to 0.356257.

## Final ensemble

![Final ensemble architecture](docs/img/ensemble.png)

| Model | Weight | Architecture and objective |
|---|---:|---|
| CatBoost YetiRank | **63%** | Groupwise ranking over 23 engineered features |
| History Transformer | **27%** | Three history layers, candidate-to-history cross-attention, three candidate layers and a combined BCE/pairwise objective |
| CatBoost Pointwise | **10%** | Binary Logloss over the same 23 engineered features |

### Score standardisation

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

### Ensemble weight selection

We started with a 70/30 YetiRank–Transformer blend. We varied the weight of pointwise CatBoost on one half of the validation feeds, keeping the other models in their original ratio. We then checked the selected weight against the two-model baseline on the other half.

![Selecting the pointwise CatBoost weight](docs/img/weights.png)

| Pointwise | YetiRank | Transformer | Tuning NDCG | Holdout NDCG |
|---:|---:|---:|---:|---:|
| 0% | 70% | 30% | 0.363400 | 0.365043 |
| **10%** | **63%** | **27%** | **0.363890** | **0.365333** |
| 25% | 52.5% | 22.5% | 0.363162 | — |

The selected blend gained **0.000490** on the tuning half and **0.000289** on the held-out half, calculated before rounding. Its score across both halves was **0.364611**.

[Ensemble selection and submission notebook](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb)

## Data analysis and ranking errors

### Distribution differences between training and validation

The exploratory training sample contained 49,211 feeds. We calculated validation statistics over the entire split.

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

Validation feeds were typically longer and contained a smaller proportion of positive candidates. Nearly three quarters contained exactly one positive listing.

### How does feed length affect ranking quality?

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

## Feature engineering

![From 9 to 23 ranking features](docs/img/features.png)

### Base9 — candidate features

| Feature group | Count | Description |
|---|---:|---|
| Numerical attributes | 5 | Anonymised features `f1`–`f5` |
| Embedding dot product | 1 | User–item dot product |
| Embedding cosine similarity | 1 | Normalised user–item similarity |
| Missing embedding indicator | 1 | Whether the item embedding is missing |
| Category | 1 | Listing category |

### History15 — user behaviour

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

### Context23 — relative candidate features

An identical similarity score can place a candidate near the top of one feed and near the middle of another. We added seven percentile ranks within each feed for `f1`–`f5`, user–item cosine similarity and `hist_cos_top3`. The eighth feature measured the fraction of candidates in the same category.

[Feature preparation notebook](notebooks/Isaev_Igor/context23_feature_preparation.ipynb)

## Feature ablation and statistical evaluation

### Feature set comparison

We evaluated the three YetiRank feature sets using 100,000 training feeds and all 14,423 validation feeds. In the ensemble comparison, only the YetiRank feature set changed.

![Feature engineering and ensemble performance](docs/img/ablation.png)

| Feature set | YetiRank NDCG | Ensemble NDCG | Ensemble NDCG@10 | Ensemble NDCG@30 |
|---|---:|---:|---:|---:|
| Base9 | 0.352593 | 0.358328 | 0.227896 | 0.296205 |
| History15 | 0.362139 | 0.364010 | 0.234640 | 0.303472 |
| Context23 | 0.362840 | **0.364611** | **0.235665** | **0.303909** |

### Paired bootstrap confidence intervals

For each model pair we computed the NDCG difference on the same feeds, $d_f=\mathrm{NDCG}_A(f)-\mathrm{NDCG}_B(f)$. We resampled these differences with replacement 2,000 times and used the 2.5th and 97.5th percentiles of the bootstrap means.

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

### When does user history help?

We counted how often the most frequent category appeared among the latest 16 events. The chart covers feeds with a complete 16-event category window.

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

## Neural ranking experiments

### MLP, mean pooling and DIN

We trained three models for three epochs on the same 10,000 feeds and evaluated them on the complete validation split.

![Neural history representation](docs/img/neural_history.png)

| Model | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| MLP | 0.325467 | 0.184985 | 0.255570 |
| MLP + mean history | 0.326423 | 0.186298 | 0.257056 |
| DIN | 0.326762 | 0.186521 | 0.257533 |

The DIN-style model computes a history representation for each candidate. The learned function $g$ assigns a compatibility score to each candidate and past interaction.

$$
a_{ij}=\operatorname{softmax}_j(g(v_i,h_j)),
\qquad u_i=\sum_j a_{ij}h_j.
$$

| Comparison | Δ NDCG | Paired 95% confidence interval |
|---|---:|---:|
| Mean pooling − MLP | +0.000956 | [+0.000152, +0.001796] |
| DIN − Mean pooling | +0.000338 | [−0.000177, +0.000879] |

Access to history provided a measurable improvement. The incremental benefit of candidate-conditioned attention remained uncertain at this training scale.

[MLP, mean pooling and DIN experiments](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb)

### ARGUS — history compression

Our X-split ARGUS experiments retained the latest 16 events individually and compressed older activity into eight learned tokens. Each candidate attended to this combined sequence.

![X-split ARGUS history compression](docs/img/argus.png)

| Architecture | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Cross-attention, 64 historical events | 0.326408 | 0.185222 | 0.256798 |
| X-split ARGUS, dimension 32 | 0.325969 | 0.184623 | 0.256346 |
| X-split ARGUS, dimension 64 | 0.326260 | 0.184786 | 0.256699 |

All three configurations used 10,000 training feeds and three epochs. In a separate experiment, one epoch of fine-tuning on 100,000 feeds reduced tuning NDCG from 0.325537 to 0.325252.

[ARGUS history compression](notebooks/Isaev_Igor/argus_history_compression.ipynb) · [Fine-tuning on 100k feeds](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb)

### History Transformer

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
| Optimiser | AdamW, learning rate 0.0003, weight decay 0.01 |
| Global batch size | 64 |
| Training hardware | Two NVIDIA T4 GPUs |
| Training subset | 315,120 feeds |
| Development validation | 5,000 feeds |

The loss combines binary cross-entropy and a pairwise logistic term that rewards placing positive listings above sampled negatives. Training used 256 sampled pairs per eligible feed.

$$
\mathcal L=\mathcal L_{\mathrm{BCE}}+
\frac{0.5}{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\log(1+\exp(-(s_i-s_j))).
$$

### Transformer training dynamics

![History Transformer validation NDCG](docs/img/transformer_epochs.png)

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

The full-validation predictions were used to evaluate the ensemble.

[Transformer training notebooks](notebooks/Sergey_Burik/README.md) · [Checkpoint scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb)

## Additional experiments and unsuccessful hypotheses

### Event-type-specific history features

We added `hist_cos_top3_type1`, the mean of the three highest similarities to historical items from events of type 1. In a separate 10,000-feed training run, full-validation NDCG rose from **0.358060 to 0.360057**, a gain of **0.001997** with a paired 95% interval of **[+0.000489, +0.003411]**.

| Ensemble | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| History15 blend | 0.361865 | 0.231598 | 0.301152 |
| History16 Type1 blend | 0.363124 | 0.233253 | 0.302387 |
| Context23 blend | **0.364611** | **0.235665** | **0.303909** |

The event-specific feature improved its matched baseline. The Context23 ensemble still had the highest recorded score.

### Hard-feed reweighting

We doubled the training weight of feeds classified as difficult and compared the model with an otherwise matched YetiRank configuration.

| Evaluation segment | Original weights | Increased weights | Δ NDCG |
|---|---:|---:|---:|
| Difficult feeds | 0.144270 | 0.147319 | +0.003049 |
| Remaining feeds | 0.367867 | 0.367391 | −0.000476 |
| Full validation | 0.362922 | 0.362524 | −0.000398 |

The difficult segment improved, but the paired 95% interval for the overall difference was **[−0.001806, +0.001056]**.

### Category-conditioned similarity ranking

We tested the percentile rank of each candidate's historical similarity within its own category.

| Configuration | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| Context23 | 0.352501 | 0.219663 | 0.289943 |
| Context24 | 0.351376 | 0.217680 | 0.288442 |
| Change | −0.001125 | −0.001982 | −0.001501 |

The paired 95% confidence interval was **[−0.003464, +0.001252]**. We retained the original Context23 configuration.

## Extended experiment results

Each table identifies its own training and evaluation subsets. A dash marks an unrecorded metric.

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

<details>
<summary><strong>YetiRank and pointwise CatBoost blends</strong></summary>

| YetiRank | Pointwise | Full-validation NDCG | NDCG@10 | NDCG@30 |
|---:|---:|---:|---:|---:|
| 100% | 0% | 0.362840 | 0.232842 | 0.301673 |
| 90% | 10% | 0.363221 | 0.233133 | 0.301926 |
| 75% | 25% | **0.363291** | **0.233392** | **0.302156** |
| 50% | 50% | 0.361760 | 0.230843 | 0.300675 |
| 0% | 100% | 0.356655 | 0.225107 | 0.294805 |

</details>

## Engineering and computational constraints

The competition data exceeded the memory limits of several development environments. We ran experiments primarily in Google Colab and Kaggle.

- **Data processing.** We processed Parquet files incrementally and used NumPy memory maps for item embeddings. Feature caches allowed multiple training runs to reuse the same inputs.
- **Training subsets.** Early runs used 2,000 and 10,000 feeds. Selected CatBoost experiments scaled to 50,000 and 100,000 feeds. The [200k preparation notebook](notebooks/Isaev_Igor/training_subset_200k_preparation.ipynb) records data preparation only.
- **Transformer training.** After full-table loading exhausted available RAM, the team implemented streaming Parquet preparation, incremental test prediction writing and support for two GPUs through PyTorch DataParallel.
- **Submission integrity.** We aligned scores using `(feed_id, item_id)`, checked duplicate keys, candidate coverage and finite values, and wrote 2,904,806 predictions to `submission_yeti63_transformer27_pointwise10.parquet`.

## Project structure and reproducibility

| Path | Contents |
|---|---|
| [notebooks/Isaev_Igor/](notebooks/Isaev_Igor/README.md) | Ranking, feature engineering, error analysis, neural experiments and ensemble construction |
| [notebooks/Sergey_Burik/](notebooks/Sergey_Burik/README.md) | History Transformer, multi-GPU and streaming implementations |
| [notebooks/Andrew_Pribytkov/](notebooks/Andrew_Pribytkov/README.md) | Pointwise CatBoost and grid search |
| [docs/results/](docs/results/) | Source tables for the figures |
| [docs/figures.py](docs/figures.py) | Figure generation script |
| [docs/img/](docs/img/) | Rendered charts and architecture diagrams |
| [REPORT.md](REPORT.md) | Technical report |
| [AUTHORS.md](AUTHORS.md) | Team contributions |

### Regenerate the figures

Run the following commands from the repository root. The plotting script reads the included CSV files and needs no competition data or model checkpoints. It uses Inter if installed and falls back to DejaVu Sans.

```bash
python -m pip install numpy matplotlib
python docs/figures.py
```

### Reproduce the experiments

The 19 notebooks use Python, NumPy, pandas, Polars, PyArrow, CatBoost, PyTorch, Matplotlib and tqdm. The notebook guides document the original environments and data paths.

1. Begin with the [baseline models](notebooks/Isaev_Igor/baseline_catboost_and_transformer.ipynb) and [candidate features](notebooks/Isaev_Igor/context23_feature_preparation.ipynb).
2. Follow [YetiRank training](notebooks/Isaev_Igor/yetirank_context23_100k.ipynb), [pointwise setup](notebooks/Isaev_Igor/pointwise_context23_setup.ipynb) and [streaming Transformer training](notebooks/Sergey_Burik/transformer_history_3x3_multigpu_streaming.ipynb).
3. Review [Transformer scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb), [pointwise training and submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) and the [paired ablation](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb).

The original competition data, trained checkpoints, cached feature matrices and complete prediction files are excluded. Rebuilding the exact submission requires those external inputs. Reported metrics come from saved notebook outputs, training logs, team experiment tables and public leaderboard submissions.

## Team

| Contributor | Main contributions |
|---|---|
| [Igor Isaev](https://github.com/isaevigor426-glitch) | Feature engineering, YetiRank, neural history experiments, ARGUS, error analysis, statistical evaluation, ensemble construction and final submission |
| Sergey Burik | History Transformer, cross-attention, pairwise training, multi-GPU support and streaming data processing |
| [Andrew Pribytkov](https://github.com/AndrewPrib) | Pointwise CatBoost baseline, hyperparameter optimisation and standalone submission experiments |

[Individual contributions](AUTHORS.md) · [Technical report](REPORT.md) · [Contribution guidelines](CONTRIBUTING.md)
