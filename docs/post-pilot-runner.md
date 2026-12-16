# Post-pilot runner for nested budgets

[Assignment](02-post-pilot-runner.md) · [Published pilot](../results/mind-small-10pct/README.md)

The runner compares the same two XGBoost objectives at 10%, 30% and 100% of eligible impressions. The earlier 10% pilot used different sampling rules and remains separate. **Freeze the protocol before running the full MIND-small grid.**

## Manual smoke test without MIND-small

Prepare synthetic `work/toy-train/news.tsv` and `work/toy-train/behaviors.tsv`. Use different days for early impressions and validation. Include at least five eligible early impressions on one day so 10% rounds above zero. Copy `config/pilot.json` to `work/toy-config.json`. Set `validation_start` to the start of the late day and `min_validation_impressions` to the eligible late count. Reduce `n_estimators` for speed.

From the repository root, run

```bash
uv sync --frozen
uv run --frozen python -m mind_pilot.post_pilot \
    --raw work/toy-train --output runs/post-pilot-toy \
    --config work/toy-config.json --sampling-seeds 42 43 --allow-unverified-input
```

In `summary.json` verify that both repeats reference one 100% entry. Within each repeat, the 10% impression IDs must be a subset of 30%, itself a subset of 100%. In `validation` the `all_predictions_match_candidate_keys_and_labels` field confirms that all prediction keys and labels matched common validation.

## Inputs and samples

```text
python -m mind_pilot.post_pilot --raw TRAIN_TSV_DIR --output NEW_RUN_DIR \
    --config CONFIG_JSON --sampling-seeds SEED [SEED ...]
```

Point `--raw` to extracted **MIND-small train**. The runner reads only `news.tsv` and `behaviors.tsv`, checks SHA-256 against [pilot report hashes](../results/mind-small-10pct/source.json) and skips archive downloads. Use `--allow-unverified-input` only for synthetic data or a known local slice of `train`. Both `source.json` and results distinguish such inputs from verified official `train`. Exclude official `dev`. Set `--output` to a new directory and use `runs/` for local artifacts.

The default validation boundary, minimum validation size and XGBoost parameters come from `config/pilot.json`. Features use only article metadata and the impression's recorded history, so no separate context is necessary. The runner builds features for the entire eligible early pool before sampling. For each `sampling_seed` it sorts IDs within each day, generates one permutation and takes nested prefixes. Daily size is `(n_day * budget_pct + 50) // 100`. Only `sampling_seed` varies. Both models retain `model_seed` (`random_state`).

The 100% budget contains all eligible early impressions. Both models fit once on this pool per run. Each repeat shares the same reference point, which counts as a single fit per method.

## Reading the results

- `summary.json` maps repeats and budgets to entries in `budgets`. Both repeats reference the same 100% entry `shared/budget_100pct`. Within each entry `results` points to `result.json` for classifier and ranker. Paths are relative to the run directory.
- `manifest.json` lists complete impressions for the budget. Its SHA-256 appears in `summary.json` and both models' `result.json`. The shared 100% entry sets `repeat` and `sampling_seed` to `null`.
- `result.json` links budget and repeat to model settings, Git commit, common validation and two files. `predictions.npz` contains `qid` (impression ID), `news_id`, `y` and `score`. `ndcg_per_impression.tsv.gz` contains `impression_id`, `user_id` and `ndcg_at_5`. The root also holds configuration, environment, source details, audit and validation IDs.
- Within a repeat join both models' per-impression NDCG@5 at two budgets by `impression_id`. Subtract `(rank − cls)` at the lower budget from `(rank − cls)` at the higher budget. A user may contribute several impressions, making `user_id` unsuitable as a join key. Keep predictions, validation rows and NDCG@5 with `user_id` local.

Example `manifest.json` from synthetic data

```json
{
  "repeat": 1,
  "sampling_seed": 42,
  "budget_pct": 10,
  "eligible_impressions": 40,
  "selected_impressions": 5,
  "actual_fraction": 0.125,
  "by_day": {
    "2019-11-12": {"eligible_impressions": 15, "selected_impressions": 2},
    "2019-11-13": {"eligible_impressions": 25, "selected_impressions": 3}
  },
  "impression_ids": [7, 8, 24, 34, 39]
}
```
