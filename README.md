# news-ranking-models-comparison

## Experiment reported in the paper

[Methods and verification commands](experiments/news-ranking/README.md) · [Aggregate results](results/news-ranking/) · [Figure](results/news-ranking/figure1.pdf) · [Cross-platform checks](docs/platform-check.md)

All 336 models were trained on a Mac using MIND-small and EB-NeRD Small.
On MIND-small with XGBoost and F0, the ranker's NDCG@5 advantage increased by 0.002348 between 10% and 100% of the training data. The paired 95% user-cluster interval was [0.001266, 0.003414] conditional on the fitted models.
Run `python3 experiments/news-ranking/src/check.py` from the repository root to verify the grid and arithmetic without downloading the datasets.

## Earlier pilot · mind_pilot

The remaining sections describe the earlier pilot and its separate protocol.

The local CPU pilot trains `XGBClassifier(binary:logistic)` and `XGBRanker(rank:ndcg)` on the same 10% sample of complete impressions from **MIND-small train**. Both use a common NDCG@5 calculation on the final day of that split. The official development split remains unused. Parameters are fixed before evaluation. The pilot excludes tuning, early stopping and other budgets.

The [pilot guide](docs/mind-small-pilot-guide.md) covers data requirements, splitting, features, training and reproducibility.

## Literature review

The [review of 19 verified studies](docs/literature-review.md) includes a taxonomy, a matrix of protocols and budgets, the closest comparisons and reproducibility requirements.
The [search log](docs/literature-search-log.md) records queries, sources and coverage limits. The [original brief](docs/01-stage-2-literature.md) is available separately. The search found no exact match using several equal budgets of complete impressions. The [novelty assessment](docs/novelty-assessment.md) explains how the research question differs from earlier work.

The [runner acceptance report](docs/runner-acceptance-report.md) documents successful synthetic tests. The earlier [main experiment protocol](docs/03-main-experiment-protocol.md) remains a draft.

## Pilot results

The [report and reproducibility artifacts](results/mind-small-10pct/README.md) give mean NDCG@5 of **0.247779141316** for the classifier and **0.250704931493** for the ranker, a difference of **+0.002925790177** (`rank − cls`). Two runs produced identical samples, features and metrics, with bitwise identical predictions.

`results/` contains aggregates, configuration, audit results, checks and impression ID lists. Raw user logs and candidate-level artifacts stay in local directories excluded from Git.

## After the pilot

The [post-pilot runner](docs/post-pilot-runner.md) creates nested 10%, 30% and 100% budgets and saves paired results on a common validation set within `train`. It supports a synthetic smoke test. Under that protocol, the full grid requires a finalized design.

## Running the pilot

Install Git and [uv](https://docs.astral.sh/uv/). Installation and the initial download require network access. XGBoost on macOS also requires OpenMP (`brew install libomp` if missing).

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python -m mind_pilot.run --output runs/pilot
```

The command verifies the archive SHA-256, extracts only `news.tsv` and `behaviors.tsv`, and repeats the audit, sampling, feature construction and training of both models from scratch twice. Models run sequentially in separate processes with four threads each. Use a new `--output` directory for each run. Existing directories are never overwritten.

The main report is `runs/pilot/REPORT.md`. Machine-readable outputs include `summary.json`, `environment.json`, `config.json` and `source.json`. Each repeat saves

- `prepared/audit.json`, `exclusions.tsv`, `checks.json` and preparation time
- `train_ids.txt` and `validation_ids.txt`, metadata tables and feature matrices
- models, full configurations, predictions keyed by candidate and per-impression NDCG
- fit, feature loading and prediction times, plus peak process RSS.

## Data and design

See [MIND](https://msnews.github.io/), the [Microsoft Learn format description](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news) and the [Recommenders mirror](https://github.com/recommenders-team/recommenders/blob/main/recommenders/datasets/mind.py).
The MIND link to yjw1029/MIND returned 401 (authentication required) and the old Azure URL returned 409. The pilot uses MINDsmall_train.zip from a pinned revision of the Recommenders mirror with SHA-256 `6ef97a271580b98ccfc4301ada55cc639423cb0576a78b8dcfcf74a4dbcc3194`. The [Microsoft Research License](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf) governs data use.

Validation covers all of 2019-11-14 in log time (time zone unspecified). Training uses only earlier impressions. Each eligible impression contains at least one click and one non-click. Duplicate candidates, malformed records or labels, and duplicate impression IDs exclude the entire impression. Empty histories are valid.
Sample 10% of the earlier eligible pool without replacement within each day, rounding with `floor(n_day * 0.1 + 0.5)` and using `seed=42`. Sort days and numeric IDs before sampling.

The four features are title length in characters and words, supplied history length and the share of history articles in the candidate's category. Only the current record supplies history. Empty histories yield zeros. Missing articles have empty titles and unknown categories. Unknown categories never match, and missing history articles remain in the denominator.
Features exclude IDs, labels, display positions, TF-IDF and popularity. Rows follow numeric impression ID and then article ID.

NDCG@5 is averaged over impressions. Ties use SHA-256 of the UTF-8 JSON string array `[impression_id, news_id]` with separators `,` and `:` and no spaces. The key excludes labels. Checks cover candidate and label alignment, finite scores, identical IDs and features across repeats and bitwise equality of scores and metrics. Diagnostic score tolerances are `atol=1e-12` and `rtol=0`.

Fit time excludes matrix loading. Peak RSS covers each process's entire lifetime, including imports, matrix loading, fitting, prediction and model export. Both models use the same measurement procedure. Feature preparation time is recorded separately.
The ranker uses `lambdarank_pair_method=mean` with four pairs per item. Setting `eval_metric=ndcg@5` does not restrict training to the first five positions.

Git ignores `data/` and `runs/`. Raw logs, row metadata and predictions stay local. Pilot acceptance depends on pipeline reproducibility regardless of the sign of the metric difference.
