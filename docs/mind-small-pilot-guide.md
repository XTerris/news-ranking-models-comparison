# MIND-small pilot with one budget and two models

## Purpose and scope

Verify the entire pipeline from data download through reproducible evaluation of both models on identical impressions. Either model may score higher. Estimating how the gap changes requires multiple budgets and repeats beyond this pilot.

- **Data.** Use only official `MIND-small train`. Exclude official `dev` from training, tuning, pilot evaluation and design selection.
- **Budget.** Use 10% of eligible training impressions after separating validation and any context and applying filters. Retain the entire candidate list with labels for each impression.
- **Models.** Train `XGBClassifier(objective="binary:logistic")` and `XGBRanker(objective="rank:ndcg")` locally on CPU.
- **Evaluation.** Compute NDCG@5 on a common late validation period within `train`. Defer CatBoost, a second dataset, 30% and 100% budgets and extensive tuning.

## 1. Download data and verify the format

1. Download `MINDsmall_train.zip` from the [MIND page](https://msnews.github.io/). Record the source and archive SHA-256 if possible.
2. Read `behaviors.tsv` for impression ID, user ID, timestamp, click history and candidates labeled `0`/`1`. Read `news.tsv` for article ID, category, title and other fields. See the [format description](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news).
3. Check time range, row count, unique impression IDs, repeated candidates within impressions, valid labels, missing values and the fraction of article IDs missing from `news.tsv`. Distinguish valid empty histories from malformed records. Require a click and a non-click. If parsing fails, exclude the entire impression and record the reason. Never discard individual labeled positions for convenience.

## 2. Split by time and select 10%

1. Reserve a contiguous late validation period within `train`. The last full calendar day is suitable for the first run if it has enough eligible impressions. Require `max(time_train) < min(time_val)` and disjoint impression IDs. Users may recur because the pilot does not target new users.
2. If features require separate context, reserve it before sampling and exclude it from training and validation. Draw approximately 10% of the remaining eligible early impressions without replacement, preserving calendar-day proportions. Record rounding and actual fraction. Fix `seed`, for example `42`, and order IDs consistently before sampling.
3. Save IDs of selected training impressions and all eligible validation impressions. Record the time boundary and user, impression, candidate and click counts per split. Both models receive the same lists.

## 3. Build one feature table

Use one row per candidate per impression. Store `impression_id`, `user_id`, `news_id`, timestamp and label separately from model inputs. Start with compact features such as title length, available history length and the share of history articles in the candidate's category. Specify rules for empty histories and unknown categories.

Exclude labels, original positions, raw IDs and future statistics. Use only history available at display time. TF-IDF and popularity can wait. If included, fit the vocabulary on fixed early context and compute popularity from a separate event stream strictly preceding each impression. Never recompute features from the selected 10%. Test for leakage by adding future events and checking that earlier features remain unchanged.

## 4. Train both models on CPU

- Before examining pilot results, fix Python and XGBoost versions, `random_state`, thread count, tree construction method and common settings such as `n_estimators`, `max_depth` and `learning_rate`. A fixed tree count without early stopping or parameter search simplifies the first run.
- Train `XGBClassifier` on candidate rows and sort by `predict_proba(X_val)[:, 1]`.
- Train `XGBRanker` on identical rows and labels with impression groups. For `qid`, sort by numeric group ID to keep every impression contiguous and `qid` nondecreasing. Verify group lengths and label alignment. Keep `qid` outside the features. Sort by `predict(X_val)` and save pair construction settings where specified. The metric `ndcg@5` alone does not restrict optimization to the first five ranks.

## 5. Compute shared NDCG@5 and verify repeatability

1. Associate both score arrays with `(impression_id, news_id)`. Verify matching candidates and labels and finite scores. Within impressions sort by decreasing score. Resolve ties using a shared deterministic pseudorandom key independent of labels, such as SHA-256 of an unambiguously encoded impression and article ID pair. Avoid Python's built-in `hash()`.
2. For up to five leading candidates per impression compute `DCG@5 = sum(y_k / log2(k+1))` with `k` starting at 1. Divide by `IDCG@5` for the same candidates in ideal order. Average NDCG@5 over impressions. Test a single click at rank one (expected `1`) and rank two (expected `1/log2(3)`).
3. Record both NDCG@5 values and `NDCG@5_rank − NDCG@5_cls` as validation diagnostics only. Repeat with identical data, settings, `seed` and thread count. Check that sample IDs and metrics agree. Document any score differences from bitwise equality and the numeric tolerance.
4. Record CPU, RAM, thread count, training time and peak memory per model. Use separate processes and identical measurement procedures. State whether timing includes feature loading. Measure feature preparation separately.

## Artifacts to retain

- Command, code version and configuration including time boundary, `seed`, library versions, feature list and both models' settings.
- Training and validation IDs and audit report with split sizes, actual fraction and exclusion reasons.
- Short report with both scores, difference, repeatability check, timing and peak memory. Keep candidate predictions local for verification and raw user logs outside public Git.

**Acceptance** requires reproducible training on one shared 10% sample of complete impressions and a common NDCG@5 calculation on the same late validation split. Official `dev` remains unused. The sign of the difference has no bearing on acceptance.

## Running this implementation

From the repository root, run

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python -m mind_pilot.run --output runs/pilot
```

[config/pilot.json](../config/pilot.json) fixes settings and [uv.lock](../uv.lock) pins dependencies. One command performs two complete repeats. Existing output directories are protected. Supply a new `--output` for each invocation.

Data stay local in `data/raw/` and complete artifacts in `runs/`. The [.gitignore rules](../.gitignore) exclude `*.zip` archives, these directories and separately extracted MIND-small directories. The downloader skips official `dev`. See [source.json](../results/mind-small-10pct/source.json) for the mirror, SHA-256 and rationale.

See the completed [pilot report and results](../results/mind-small-10pct/README.md).
