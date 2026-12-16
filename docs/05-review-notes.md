# Stage 05 review notes

Reviewed [main, 16ab199a6e05f773449ff38ee086a9b8936403de](https://github.com/XTerris/news-ranking-models-comparison/tree/16ab199a6e05f773449ff38ee086a9b8936403de) against [assignment 05](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/docs/05-analysis-and-protocol.md) and the [team report](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/docs/analysis-check.md). Static review only. No tests or training were rerun. The following scenarios propose checks, without implying observed MIND failures.

**Verdict.** Accept the contrast and conditional interval calculations. Strengthen artifact validation and record scientific approval before closing the stage. No evidence suggests an error in the reported internal calculation.

## 1. Required distinction between unchanged predictions and identical NDCG

See [analyze.py — `read_scores`, `load_run`](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/mind_pilot/analyze.py) and [post_pilot.py — `fit_pair`](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/mind_pilot/post_pilot.py).

**Issue.** The analyzer verifies filenames, keys, labels, finite scores and reconstructed per-impression NDCG. This checks metric correctness but cannot establish `predictions.npz` identity. Changed scores preserving candidate order produce identical NDCG. The substitution rejection requirement remains partly unmet.

**Regression test.** On a synthetic run copy, replace `score` with `score * 0.5` in one NPZ containing nonzero scores. Preserve keys, labels and path. Confirm changed scores with identical ordering and NDCG. With the original reference hash the analyzer must reject the file by name.

**Fix.** Save the SHA-256 of `predictions.npz` in the corresponding `result.json` at creation and verify before reading scores. Retain NDCG recomputation for correctness. This protects against file mix-ups or corruption without authenticating the entire directory.

**Compatibility.** Version the schema. Flag reduced verification for historical runs without hashes or require an explicit legacy mode. Never present a retroactive hash as original. Avoid mandatory byte-level TSV hashes under current requirements because `test_runner_order_and_reproducibility` deliberately shuffles rows.

## 2. Verify model role against `objective`

See [analyze.py — `load_run`](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/mind_pilot/analyze.py) and [analyzer tests](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/tests/test_analyze.py).

**Issue.** Comparing `result.parameters` to parameters from the same run confirms consistency without establishing that the comparison used `binary:logistic` and `rank:ndcg`. Consistently recording `rank:pairwise` in place of `rank:ndcg` passes this check. The report retains only role `ranker`.

**Fix.** In research mode verify merged parameters `classifier → binary:logistic` and `ranker → rank:ndcg`. Include actual objectives in `analysis.json`. A general analyzer may accept other objectives with an explicit protocol mismatch flag. Allow the intentional reduction from 200 trees and five seeds for `internal_smoke`.

**Regression test.** Replace the ranking objective consistently in a fixture's configuration and all its `result.json`. Require rejection in research mode or an explicit mismatch. This checks metadata without inferring objectives from scores.

## 3. Record protocol approval separately from commits

The [protocol](https://github.com/XTerris/news-ranking-models-comparison/blob/16ab199/docs/03-main-experiment-protocol.md) and report acknowledge pending supervisor approval. This is an open acceptance criterion.

- Request decisions on four baseline features, descriptive Jaccard check, fixed parameters, full pool, seeds, sole primary contrast and conditional interval.
- Record owners, date, approved version link and remaining conditions. Keep pending status until a response. Establish split suitability only after audit.
- Changes reached `main` without the two planned PRs. Preserve history. Prefer a separate PR for fixes and checks.

## Accepted components

- `summarize` uses one shared full-budget point. The mean of the two published `C_s` agrees with `C ≈ 0.02823132`. This is a technical check on 500 impressions only.
- `interval` samples users with replacement, retains multiplicity and divides by impression count. AA, AB, BA and BB checks match the assignment. Interval limits were not independently reproduced.
- The synthetic audit distinguishes local ID collisions from duplicate events. Retain the current protocol's stop on matching IDs.
- Stage 05 technical acceptance excluded final Jaccard integration and official `dev` support. Currently `audit_splits.verify` intentionally accepts only `synthetic`.

## Verifying fixes

```bash
uv sync --frozen
uv run --frozen pytest -q tests/test_analyze.py tests/test_post_pilot.py tests/test_audit_splits.py
uv run --frozen pytest -q
git diff --check
```

Attach SHA and actual output. Show successful synthetic execution, corrupted NPZ detection, correct objective classification and explicit legacy handling. Neither official `dev` nor the full grid is needed.
