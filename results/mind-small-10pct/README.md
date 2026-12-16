# MIND-small pilot with one budget and two models

The local CPU pilot ran twice on the same 10% sample of complete impressions. Both models used the same NDCG@5 calculation on a late validation period within official train. This diagnostic checked the pipeline at a single budget.

| Model | NDCG@5, both runs | Fit time, s, runs 1 / 2 | Peak RSS, MiB, runs 1 / 2 |
|---|---:|---:|---:|
| XGBClassifier | 0.247779141316 | 0.4962 / 0.5035 | 315.67 / 324.14 |
| XGBRanker | 0.250704931493 | 2.2973 / 2.3242 | 313.27 / 313.44 |

The difference `rank − cls` was **+0.002925790177**. Pilot acceptance is independent of its sign.

## Data and sampling

Only **MIND-small train** was used. The pilot never downloaded official dev or used it for training, tuning, evaluation or design selection. See [source and SHA-256](source.json). The MIND page link required authentication (401) and the old Azure URL returned 409. The pilot used a pinned Recommenders mirror revision with SHA-256 verification.

The audit covered 156,965 impressions and 51,282 articles. All impressions qualified under the pilot rules. No impression IDs or within-impression candidates repeated. All article IDs matched news.tsv. Empty histories were allowed and occurred in 3,238 impressions. Abstracts were missing for 2,666 articles and were excluded from features. See the [full audit](audit.json).

Validation covered **2019-11-14** in source time (time zone unspecified). The early pool ended at 2019-11-13 23:59:21 and validation began at 2019-11-14 00:00:00. Impression IDs were disjoint. Users could recur.

| Split | Users | Impressions | Candidates | Clicks |
|---|---:|---:|---:|---:|
| Early eligible pool | 46012 | 126695 | 4621015 | 189519 |
| Training, 10% | 10624 | 12669 | 462158 | 18897 |
| Validation | 20179 | 30270 | 1222429 | 46825 |

The actual fraction was **9.99960535%**. Sampling used NumPy PCG64 without replacement by calendar day, rounding with `floor(n_day × 0.1 + 0.5)` and using `seed=42`. Days and numeric IDs were sorted before sampling. Separate context was unnecessary.

Only selected impression IDs were published for [training](train_ids.txt) and [validation](validation_ids.txt). Lists exclude user IDs, histories, candidates and labels. [checks.json](checks.json) contains their hashes.

## Features and configuration

One shared table contained title length in characters and words, supplied history length and the share of history articles in the candidate's category. Empty histories produced zeros. Unknown articles received empty titles and unknown categories. Unknown categories never match, and unknown history articles remain in the denominator. Features excluded IDs, positions, labels, future statistics, TF-IDF and popularity.

Before inspecting metrics, the pilot fixed `device=cpu`, `tree_method=hist`, 200 trees, depth 4, `learning_rate=0.05`, `random_state=42` and four threads. No tuning or early stopping. The ranker used `rank:ndcg`, `lambdarank_pair_method=mean` and four pairs per item. Setting `eval_metric=ndcg@5` alone does not restrict optimization to the first five ranks. See [full parameters](config.json).

## Repeatability and measurements

Both complete runs produced identical IDs, features, labels and metrics. Scores for both models matched bit for bit with maximum difference 0. Tolerances were `atol=1e-12` and `rtol=0`. NDCG was averaged over impressions. A label-independent SHA-256 hash of the compact UTF-8 JSON string array `[impression_id, news_id]` resolved ties.

Seven tests passed. Adding all future validation impressions preserved selected early features. Candidates and labels matched by `(impression_id, news_id)` and scores were finite. [NDCG verification against scikit-learn](independent_metric_check.json) on 100 impressions per model gave maximum difference `1.11e-16`. Additional checks covered [a fresh download](download_check.json) and [saved model parameters](saved_model_check.json).

The machine used an Apple M4 Pro, 48 GiB RAM, four threads, Python 3.12.12 and XGBoost 3.4.1. Model runs proceeded sequentially in fresh processes. Fit time excluded feature loading. Peak RSS via `resource.getrusage(RUSAGE_SELF).ru_maxrss` covered process lifetime including imports, feature loading, training, prediction and model storage. These are local diagnostic measurements.

Preparation times exclude download and extraction.

- Run 1 took 4.916 s for audit and splitting, 4.904 s for feature construction and storage and 3.047 s for future-event checks.
- Run 2 took 5.046 s, 4.924 s and 3.035 s respectively.

The run used `a1b44c35f2675e0702081b19e84c9b1a150279f1` with a clean working tree. See [dependency versions and source hashes](environment.json) and [all measurements for both runs](summary.json). Publication made the command relative to the repository root without changing results.

The actual command from the repository root was

```bash
.venv/bin/python -m mind_pilot.run --output runs/pilot
```

To reproduce, use `uv sync --frozen` followed by `uv run --frozen python -m mind_pilot.run --output runs/pilot-next`. Supply a new output directory.

Raw logs, candidate tables, features, predictions, models and the local environment remain outside Git. This directory publishes the report, aggregates, configuration, checks and impression ID lists.
