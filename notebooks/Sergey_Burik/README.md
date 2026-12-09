# History Transformer training — Sergey Burik

Training notebooks prepared with Codex assistance for Avito ML Cup 2026. Start with **[the streaming multi-GPU notebook](transformer_history_3x3_multigpu_streaming.ipynb)**. The other files preserve implementation steps, not four independently evaluated models.

| Notebook | Purpose and status |
|---|---|
| [Transformer baseline](transformer_baseline.ipynb) | Standalone notebook adaptation of the organisers' baseline; downloads data and produces a submission. No measured baseline result is included here. |
| [History Transformer 3+3](transformer_history_3x3.ipynb) | Adds history, cross-attention and a combined ranking loss; loads full tables into RAM. Superseded for large runs. |
| [Multi-GPU version](transformer_history_3x3_multigpu.ipynb) | Adds automatic DataParallel on up to two GPUs. Full-data preparation exceeded the user's available RAM. |
| [Streaming multi-GPU version](transformer_history_3x3_multigpu_streaming.ipynb) | Reads Parquet in bounded batches and writes test predictions incrementally. This is the version used for the reported subset experiment. |

## Model and experiment

- History encoder: 3 layers; candidate encoder: 3 layers; one candidate-to-history cross-attention block.
- Width 128, 4 attention heads, FFN 512, GELU, dropout 0.1; scoring MLP 128 → 64 → 1.
- Candidate inputs: f1–f5, missing flags, category, normalised item embeddings, user–item cosine and elementwise product. History includes up to 256 events, their categories, event types/sources and learned positions.
- Loss: per-feed BCE + 0.5 × pairwise logistic loss, with 256 sampled positive/negative pairs per eligible feed.
- AdamW, learning rate 3e-4, weight decay 1e-4, gradient clipping 1.0; global batch 64 on two T4 GPUs in the reported run.
- Reported parameter count: **1,372,569** (depends on train vocabularies).
- Training subset: **315,120 feeds**, approximately 10% of train. Validation: **the first 5,000 feeds**, not the full 14,423-feed split. File paths are sorted before applying limits.
- Checkpoint selection uses full-list NDCG; early stopping patience is 3 epochs. Six completed epochs were supplied in the conversation; the final stop epoch is not documented.

## Reported validation results

These numbers were transcribed from user-supplied Kaggle logs. The committed notebooks are source notebooks with empty execution outputs, not exported executed Kaggle sessions. Checkpoints, datasets and submissions are not included.

| Epoch | Train loss | Val Logloss | NDCG | NDCG@10 | NDCG@30 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.502881 | 0.142797 | 0.355083 | 0.222606 | 0.292481 |
| 2 | 0.496407 | 0.142797 | 0.357325 | 0.225878 | 0.295267 |
| 3 | 0.494568 | 0.142445 | 0.358183 | 0.225888 | 0.296072 |
| **4** | **0.492932** | **0.142117** | **0.359911** | **0.227813** | **0.297562** |
| 5 | 0.491029 | 0.142095 | 0.359082 | 0.228928 | 0.297308 |
| 6 | 0.489202 | 0.141990 | 0.359318 | 0.229048 | 0.297888 |

Epoch 4 is the best among these six epochs by NDCG. Do not compare this 5,000-feed score directly with the root README's full-validation or public leaderboard results. Igor Isaev's [checkpoint-scoring notebook](../Isaev_Igor/transformer_checkpoint_scoring.ipynb) documents the separate evaluation work.

## Running and limitations

1. Install the dependencies listed in the notebook in a compatible Python environment and enable Internet for download. The original dependency recipe targets Python 3.11; the user's Kaggle logs show a different preinstalled environment. No exact Kaggle environment lock is supplied.
2. Run the download/extraction cell; it uses the public competition.zip URL, wget resume, and checks extraction space. Retain the ZIP for later test extraction.
3. Set `train_feeds=315120`, `val_feeds=5000`, `batch_size=64` and `epochs=8` for a new run with the reported subset and a longer epoch ceiling. Defaults in the source notebook are full train/val, batch 8 and at most 20 epochs; they are not the recorded experiment settings.
4. Run preparation, training and validation. Run the final test cell only when a submission is required.

The streaming version uses train means for numeric imputation, train-only vocabularies, memmapped item vectors, 128-feed read chunks and `num_workers=0`. It shuffles within chunks, not globally. Streaming reduces RAM use but does not impose a strict memory ceiling on Parquet decoding or unusually long feeds.

The best `model.pt` contains weights, preprocessing, configuration, epoch and validation metrics. It does **not** contain optimizer/RNG state or an automatic training-resume implementation. Save outputs before ending a remote session. DataParallel supports one GPU/CPU fallback; its throughput advantage was not established by a controlled benchmark.

Local checks covered notebook schema/syntax, synthetic forward/backward, empty histories, candidate permutation and padding invariance, checkpoint compatibility, and a synthetic streaming train/validation/submission cycle on CPU. No full-data or dual-T4 run was executed by Codex locally; the measured results above come from the user's remote logs.
