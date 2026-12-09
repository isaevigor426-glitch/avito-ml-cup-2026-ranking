# Notebook guide

To see what improved ranking quality, start with the [feature ablation on 100k training feeds](history_context_ablation_100k.ipynb). To follow the submission from model scores to the final Parquet file, open [ensemble weight selection and submission](pointwise_training_and_final_submission.ipynb).

| Experiment | Notebooks |
|---|---|
| First CatBoost and Transformer submissions | [Baseline training and test predictions](baseline_catboost_and_transformer.ipynb) |
| Mean pooling and candidate-conditioned attention | [MLP, mean history and DIN comparison](mlp_mean_history_and_din.ipynb) |
| History compression in ARGUS | [History compression experiments](argus_history_compression.ipynb) · [Fine-tuning on 100k feeds](argus_finetuning_100k.ipynb) |
| Building the 23-feature CatBoost ranker | [Feature preparation](context23_feature_preparation.ipynb) · [YetiRank training and validation](yetirank_context23_100k.ipynb) |
| Pointwise CatBoost and the three-model ensemble | [Pointwise training setup](pointwise_context23_setup.ipynb) · [Training, blend weights and final submission](pointwise_training_and_final_submission.ipynb) |
| History Transformer architecture and training | [Sergey Burik: baseline, history 3+3, multi-GPU and streaming versions; subset training results](../Sergey_Burik/README.md) |
| Transformer inference | [Scoring the epoch-4 checkpoint](transformer_checkpoint_scoring.ipynb) |
| Contribution of user history and feed context | [Paired comparison of the 9-, 15- and 23-feature models](history_context_ablation_100k.ipynb) |
| Ranking errors and hard feeds | [Feed analysis and reweighting run](feed_eda_and_reweighting_run.ipynb) · [Missed positives and reweighting results](ranking_errors_and_reweighting.ipynb) |
| Which users benefited from history? | [Results by history length and category composition](history_segment_analysis.ipynb) |
| Expanding the training set to 200k feeds | [Subset and feature preparation](training_subset_200k_preparation.ipynb) |

The Igor Isaev notebooks preserve their saved Colab outputs. Sergey Burik’s training notebooks are source versions with a separate summary of user-reported Kaggle metrics; they do not contain saved execution outputs. Rerunning the experiments requires the competition data or the cached predictions and checkpoints used by the relevant notebook.
