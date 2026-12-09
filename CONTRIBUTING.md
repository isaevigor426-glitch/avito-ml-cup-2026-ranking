# Adding a competition run

This repository preserves the original Avito ML Cup experiments, including early baselines, unsuccessful runs and partial training logs.

1. Add your original Colab or Jupyter notebook under `notebooks/`. Keep its saved metric tables, plots and training outputs. Check cells and outputs for access tokens or private sharing links before uploading.
2. Describe the run in a sentence. Include the model or hypothesis, training subset, evaluation split and metric. For a partial run, say which step completed.
3. Add a row to the notebook guide in the root README. If a notebook supersedes an earlier version, record what changed. A rerun with new outputs can be useful even when its code is similar.
4. Add your preferred display name, optional GitHub profile, and the work you contributed to [AUTHORS.md](AUTHORS.md). For shared experiments, credit the people who supplied the model, ran the evaluation or assembled the submission as appropriate.

For a result that changes the report, identify the notebook and the output cell by its table heading or submission filename. Distinguish the tuning half, the held-out half, full validation and the ODS public leaderboard. Record which competition data or checkpoints a reader would need to rerun it.
