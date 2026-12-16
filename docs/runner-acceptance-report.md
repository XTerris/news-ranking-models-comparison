# Runner acceptance and novelty assessment · December 11, 2026

**Runner accepted for internal validation.** All 15 synthetic tests passed, including 8 new ones. The research decision was to retain the question and strengthen the design. See [novelty assessment and search update](novelty-assessment.md). The full grid stayed idle and official `dev` remained unopened.

## Changes

The [assignment](04-runner-acceptance-and-novelty.md) matched the source file. Starting from `973e55491858ea61f7b41173688b382808d52cc5`, a clean checkout of `test/post-pilot-acceptance` used two existing uncommitted test files. Additional checks covered pretraining rejection, time boundaries, worker parameters and row counts, artifact paths and mean contrast. See the [test commit](https://github.com/XTerris/news-ranking-models-comparison/commit/ddbae0d6345d0d1d6258d62665500af626c84523) and [PR #1](https://github.com/XTerris/news-ranking-models-comparison/pull/1). No runner errors appeared in the tested scenarios. Training code, experimental settings and pilot report stayed unchanged.

## Reproduction

Environment was macOS arm64, CPython 3.12.12 and XGBoost 3.4.1. After `uv sync --frozen` on the base commit, `uv run --frozen pytest -q` returned `7 passed in 7.34s`. With the new tests the output was

```text
$ uv run --frozen pytest -q tests/test_budgets.py tests/test_post_pilot.py
........                                                                 [100%]
8 passed in 17.86s
$ uv run --frozen pytest -q
...............                                                          [100%]
15 passed in 7.20s
$ uv run --frozen pytest -qs tests/test_post_pilot.py::test_paired_workers_and_saved_results
```

A separate run printed aggregates via `1 passed in 7.34s`. Both `git diff --cached --check` and `git diff --check` passed silently. Individual run times were not compared.

## Checks and results

- [Sampling](../tests/test_budgets.py) selected 2 and 3, 5 and 8, then 15 and 25 impressions from days containing 15 and 25. Daily ID sets were nested and unique. Reversing input order preserved selection. Partial subsets differed for seeds 42 and 43 on this fixture.
- [Input and end-to-end testing](../tests/test_post_pilot.py) rejected synthetic TSVs by default. Temporary reference hashes exercised acceptance and rejection after changing each file independently. Explicit permission produced `verified_official_train=false`. Empty seed lists, duplicates and negative seeds failed.
- Temporary data contained 40 early and 3 late impressions for two users. The first late impression fell exactly on the boundary. IDs were disjoint. Before each matrix was deleted all `(qid, news_id, y)` matched source candidates. Each model pair shared a training file. Host and Git metadata checks used stubs while actual workers trained models.
- One end-to-end run produced five manifests and ten worker processes with `random_state=7`, one thread and four trees. Shared `shared/budget_100pct` used `repeat=null` and `sampling_seed=null`. Both models passed manifest SHA-256, validation key, label and finite-score checks. Prediction-based NDCG@5 was recomputed. TSV checks covered unique and complete `impression_id`, matching `user_id` and no missing values. Means weight impressions equally.

| Sampling seed | Budget | Impressions | Classifier NDCG@5 | Ranker NDCG@5 | Δ |
|---|---:|---:|---:|---:|---:|
| 42 | 10% | 5 | 0.587286502381 | 0.687202103882 | +0.099915601501 |
| 42 | 30% | 13 | 0.643558852691 | 0.643558852691 | 0 |
| 43 | 10% | 5 | 0.666666666667 | 0.643558852691 | −0.023107813976 |
| 43 | 30% | 13 | 0.666666666667 | 0.876976584524 | +0.210309917857 |
| Shared pool | 100% | 40 | 0.643558852691 | 0.643558852691 | 0 |

`C₄₂ = −0.099915601501` and `C₄₃ = +0.023107813976` gave mean `C = −0.038403893763`. Impression differences matched aggregate calculations within `1e-12` before rounding. A separate sign check gave `0.01 − 0.03 = −0.02`. **These numbers validate synthetic calculations only.** The curve excludes the old pilot.

## Pending approvals

The [protocol draft](03-main-experiment-protocol.md) moved to separate discussion. Remaining tasks include feature and tuning decisions, approved analysis rules, internal validation of the analyzer and a separate final evaluation path with input audit. Approval and SHA recording must precede the grid. The indexing deadline and documentation remain unknown. The [novelty assessment](novelty-assessment.md#indexing) includes an unsent question for admissions.
