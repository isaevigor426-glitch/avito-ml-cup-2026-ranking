# Contributors

**Avito ML Cup 2026 · Personalised Ranking · November–December 2026**

The team's submitted ensemble combined CatBoost YetiRank, a history Transformer and pointwise CatBoost. It scored **0.356257 public NDCG**. The credits below cover the experiments in the current repository.

## Contributions by workstream

| Workstream | Contribution | Contributor |
|---|---|---|
| Feed analysis and validation | Examined where positive listings ranked, compared models on the same feeds and estimated uncertainty in their NDCG differences. | Igor Isaev |
| CatBoost ranking and features | Compared 9 candidate features, 15 features including user history, and 23 features including feed context. Evaluated groupwise and pointwise training. | Igor Isaev |
| Neural history experiments | Compared mean pooling with DIN attention, explored history compression in ARGUS and evaluated the supplied Transformer checkpoint. | Igor Isaev |
| Ensemble and submission | Standardised model scores within each feed, selected blend weights on validation and assembled the test predictions. | Igor Isaev |

## Individual contributions

### Igor Isaev · [@isaevigor426-glitch](https://github.com/isaevigor426-glitch)

- Measured the value of user history in a controlled CatBoost comparison. On 100,000 training feeds, adding six history features raised full-validation NDCG from **0.352593 to 0.362139**. Broke the gain down by history length and category composition to see which feeds benefited. [Feature ablation](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) · [Segment analysis](notebooks/Isaev_Igor/history_segment_analysis.ipynb)
- Tested how neural rankers should use past events. Mean pooling improved on the candidate-only MLP. DIN produced a smaller additional gain whose paired confidence interval included zero. Also tested whether fine-tuning ARGUS on 100,000 feeds improved its compressed-history model. [MLP and DIN comparison](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) · [ARGUS fine-tuning](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb)
- Scored the Transformer checkpoint and tested how much pointwise CatBoost could add to the YetiRank–Transformer blend. Checked the selected **63/27/10** weights on held-out feeds, aligned predictions by feed and listing ID, and assembled the **2,904,806-row** submission. [Transformer scoring](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) · [Ensemble and submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb)

Additional individual credits, including original Transformer training, will be added when teammates contribute their notebooks and confirm their roles. [Technical report](REPORT.md) · [Project overview](README.md)
