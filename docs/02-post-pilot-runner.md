# Post-pilot runner development

## Current scope

Create a separate branch in the [repository](https://github.com/XTerris/news-ranking-models-comparison). Preserve the published pilot report. First add nested sampling, manifests, prediction storage and tests. Use only `train` and its internal validation set. Defer the full grid until the protocol is fixed. Keep the official `dev` out of evaluation.

## 1. Nested budgets

- Separate context (if needed), early training and later tuning periods. Define 100% as the eligible pool after exclusions. Adding context may change pilot counts, so avoid hard-coding them.
- For each repeat and day, sort impression IDs deterministically before a single random permutation. Use prefixes for 10% and 30% and all IDs for 100%. Apply the fixed rounding rule. Never resample candidates within impressions.
- Save `repeat`, `sampling_seed`, fraction, actual count and ID manifest. Share the manifest across objectives. Keep `sampling_seed` separate from `model_seed`. At 100% there is one sample. Repeating deterministic training provides no independent replicate. If varying `model_seed`, prespecify the source of variability and pair settings across budgets.

## 2. Shared inputs and scores

- Build features before subsampling. Both models receive identical candidates, features and labels. Pass sorted `qid` to the ranker outside the feature matrix.
- Save local predictions keyed by `(impression_id, news_id)` and per-impression NDCG@5 with `user_id`. Record `model`, `budget`, `repeat`, configuration, code version and manifest hash for paired comparisons.
- Preserve the pilot metric with equal impression weights and a shared deterministic tie-breaker. Verify identical evaluation impressions and candidates across configurations.

## 3. Acceptance before the full grid

- Test `10% ⊆ 30% ⊆ 100%` within each repeat, correct rounding and complete impressions. On synthetic data, changing `sampling_seed` should affect partial subsets only.
- Check disjoint training and validation impression IDs, `max(time_train) < min(time_val)`, identical keys and labels across models and complete predictions.
- Run a smoke test on synthetic data or a small slice of `train`. Run pilot regression tests (`uv run --frozen pytest -q`). Include commands, aggregate checks and example manifest formats in the PR. Keep raw logs private.

**Acceptance** requires verified nesting and pairing, artifacts sufficient to compute the contrast and a smoke test that never reads official `dev`.
