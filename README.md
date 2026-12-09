## Notebook guide

To see what improved ranking quality, start with the [feature ablation on 100k training feeds](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb). To follow the submission from model scores to the final Parquet file, open [ensemble weight selection and submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb).

| Experiment | Notebooks |
|---|---|
| First CatBoost and Transformer submissions | [Baseline training and test predictions](notebooks/Isaev_Igor/baseline_catboost_and_transformer.ipynb) |
| Mean pooling and candidate-conditioned attention | [MLP, mean history and DIN comparison](notebooks/Isaev_Igor/mlp_mean_history_and_din.ipynb) |
| History compression in ARGUS | [History compression experiments](notebooks/Isaev_Igor/argus_history_compression.ipynb) · [Fine-tuning on 100k feeds](notebooks/Isaev_Igor/argus_finetuning_100k.ipynb) |
| Building the 23-feature CatBoost ranker | [Feature preparation](notebooks/Isaev_Igor/context23_feature_preparation.ipynb) · [YetiRank training and validation](notebooks/Isaev_Igor/yetirank_context23_100k.ipynb) |
| Pointwise CatBoost and the three-model ensemble | [Pointwise training setup](notebooks/Isaev_Igor/pointwise_context23_setup.ipynb) · [Training, blend weights and final submission](notebooks/Isaev_Igor/pointwise_training_and_final_submission.ipynb) |
| Transformer inference | [Scoring the epoch-4 checkpoint](notebooks/Isaev_Igor/transformer_checkpoint_scoring.ipynb) |
| Contribution of user history and feed context | [Paired comparison of the 9-, 15- and 23-feature models](notebooks/Isaev_Igor/history_context_ablation_100k.ipynb) |
| Ranking errors and hard feeds | [Feed analysis and reweighting run](notebooks/Isaev_Igor/feed_eda_and_reweighting_run.ipynb) · [Missed positives and reweighting results](notebooks/Isaev_Igor/ranking_errors_and_reweighting.ipynb) |
| Which users benefited from history? | [Results by history length and category composition](notebooks/Isaev_Igor/history_segment_analysis.ipynb) |
| Expanding the training set to 200k feeds | [Subset and feature preparation](notebooks/Isaev_Igor/training_subset_200k_preparation.ipynb) |

The notebooks preserve their saved Colab outputs. Earlier runs and experiment recipes are in the [notebook archive](notebooks/Isaev_Igor/archive/). Rerunning the experiments requires the competition data or the cached predictions and checkpoints used by the relevant notebook.