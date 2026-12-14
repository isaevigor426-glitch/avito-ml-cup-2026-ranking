# Contributors

**Avito ML Cup 2026 · Personalised Ranking · November–December 2026**

The team's submitted ensemble combined CatBoost YetiRank, a history Transformer and pointwise CatBoost. It scored **0.356257 public NDCG**. The credits below cover the experiments in the current repository.

## Contributions by workstream

| Workstream | Contribution | Contributor |
|---|---|---|
| Feed analysis and validation | Examined where positive listings ranked, compared models on the same feeds and estimated uncertainty in their NDCG differences. | Igor Isaev |
| CatBoost ranking and features | Compared 9 candidate features, 15 features including user history, and 23 features including feed context. Evaluated groupwise and pointwise training. | Igor Isaev |
| Pointwise CatBoost baseline | Adapted the nine-feature CatBoost baseline to binary Logloss, ran a 13-configuration grid search and evaluated a standalone submission. | Andrew Pribytkov |
| Neural history experiments | Compared mean pooling with DIN attention, explored history compression in ARGUS and evaluated the supplied Transformer checkpoint. | Igor Isaev |
| Transformer architecture and training | Developed the history Transformer training notebooks, added cross-attention and BCE/pairwise training, and adapted data loading and inference for limited RAM and up to two GPUs. | Sergey Burik |
| Ensemble and submission | Standardised model scores within each feed, selected blend weights on validation and assembled the test predictions. | Igor Isaev |

## Individual contributions

### Igor Isaev · [@isaevigor426-glitch](https://github.com/isaevigor426-glitch)

- Measured the value of user history in a controlled CatBoost comparison. On 100,000 training feeds, adding six history features raised full-validation NDCG from **0.352593 to 0.362139**. Broke the gain down by history length and category composition to see which feeds benefited. [Feature ablation](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) · [Segment analysis](notebooks/Isaev_Igor/history_segment_analysis.ipynb)
- Tested how neural rankers should use past events. Mean pooling improved on the candidate-only MLP. DIN produced a smaller additional gain whose paired confidence interval included zero. Also tested whether fine-tuning ARGUS on 100,000 feeds improved its compressed-history model. [MLP and DIN comparison](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) · [ARGUS fine-tuning](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb)
- Scored the Transformer checkpoint and tested how much pointwise CatBoost could add to the YetiRank–Transformer blend. Checked the selected **63/27/10** weights on held-out feeds, aligned predictions by feed and listing ID, and assembled the **2,904,806-row** submission. [Transformer scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) · [Ensemble and submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb)

### Sergey Burik

- Contributed the standalone baseline adaptation and the history Transformer training implementation: three history layers, candidate-to-history cross-attention and three candidate layers, with BCE plus pairwise loss. [Training notebooks](notebooks/Sergey_Burik/README.md)
- Ran subset experiments on two T4 GPUs with 315,120 training feeds and 5,000 validation feeds. The best reported checkpoint among six logged epochs was epoch 4: **NDCG 0.359911**, **NDCG@10 0.227813**, **NDCG@30 0.297562**. These are subset-validation results, distinct from Igor Isaev's full-validation scoring and ensemble evaluation.
- Added automatic multi-GPU support and replaced full-table loading after a RAM failure with streaming Parquet preparation and incremental submission writing. [Streaming training notebook](notebooks/Sergey_Burik/transformer_history_3x3_multigpu_streaming.ipynb)

### Andrew Pribytkov · [@AndrewPrib](https://github.com/AndrewPrib)

- Adapted the original CatBoostRanker with YetiRank to pointwise CatBoostClassifier with binary Logloss, retaining the nine original candidate features. Prepared the Colab workflow, grouped NDCG evaluation, GPU training and prediction generation.
- Ran 13 hyperparameter configurations on 50,000 training feeds and 10,000 validation feeds. The selected model (depth 8, learning rate 0.15, L2 3, 130 trees) improved local NDCG from **0.345924 to 0.347386** and NDCG@30 from **0.281592 to 0.283863**.
- Evaluated the standalone pointwise base9 submission, which achieved **0.33691636124528657 public NDCG** (team-reported). The larger-training-set run was interrupted before training completed.
- [Executed notebook and experiment results](notebooks/Andrew_Pribytkov/README.md). These experiments are distinct from the later pointwise context23 training and final ensemble assembly documented by Igor Isaev.

Further individual credits can be added as teammates contribute their work. [Technical report](REPORT.md) · [Project overview](README.md)
