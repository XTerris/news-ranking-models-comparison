# Runner verification and research contribution

**Decision on December 11, 2026.** Open a small PR testing the new runner. Complete the supervisor's stage 3 in parallel. Defer the MIND-small grid and keep official `dev` closed. This step delivers verifiable code and a research question without new performance estimates.

Review base [main, 973e554](https://github.com/XTerris/news-ranking-models-comparison/tree/973e55491858ea61f7b41173688b382808d52cc5). The two assignments are independent. If working alone, start with A.

## Existing evidence

- The team reports a reproducible [pilot](https://github.com/XTerris/news-ranking-models-comparison/tree/973e554/results/mind-small-10pct). With 12,669 training and 30,270 validation impressions the NDCG@5 gap was `0.250704931493 − 0.247779141316 = +0.002925790177`. The sampling procedure changed. Exclude the old 10% point from the new curve.
- The [review](https://github.com/XTerris/news-ranking-models-comparison/blob/973e554/docs/literature-review.md) covered 19 studies and found no exact match within its scope. Novelty remains unproven. This step did not independently verify every paper.
- **Assessment.** A potential contribution is an empirical estimate of how the gap changes at matched budgets of labeled impressions. Two models on one dataset with limited features support little generalization. Avoid claims of a new algorithm, an online CTR effect or an isolated loss-function effect.

## A. Technical acceptance for the developer

### Static review

Code inspection against the [acceptance criteria](https://github.com/XTerris/news-ranking-models-comparison/blob/973e554/docs/02-post-pilot-runner.md), without local execution, found the following.

- `mind_pilot/budgets.py::budget_manifests` sorts days and IDs and takes two prefixes of one daily permutation. It emits the full pool once outside the repeat loop.
- `mind_pilot/post_pilot.py::run` builds features before sampling, selects rows by impression ID and passes one `train_file` to both models. `worker.py` checks group order and sizes. Only the ranker receives `qid` in `fit`.
- By default `input_provenance` requires both SHA-256 hashes to match `TRAIN_TSV_SHA256`. Values agree with `results/mind-small-10pct/source.json`. This path never downloads `dev` automatically. The `--allow-unverified-input` flag disables input substitution protection without proving provenance. Actual file access during the previous run was not checked.
- `fit_pair` calls `metrics.aligned_scores`, checks keys, labels and finite scores and saves predictions and per-impression NDCG@5. Inspect the files as well as the flag in `summary.json`.
- **Coverage gap.** [tests/test_pilot.py](https://github.com/XTerris/news-ranking-models-comparison/blob/973e554/tests/test_pilot.py) has seven tests. Sampling uses the old `split_and_sample`. Neither `budget_manifests` nor `post_pilot.run` has direct tests. The earlier `7 passed` log therefore falls short of acceptance. Inspection revealed no confirmed sampling bug.

### PR scope

Branch from a clean `main` checkout. Preserve the pilot report and real experiment settings. Require a reproducing test before any algorithm change.

```bash
git rev-parse HEAD
git switch -c test/post-pilot-acceptance
uv sync --frozen
uv run --frozen pytest -q
```

Add `tests/test_budgets.py` and `tests/test_post_pilot.py`. Generate data in `tmp_path` without network access or local MIND archives. A suitable fixture has 15 and 25 eligible impressions on two early days followed by three later impressions from two users. Vary list lengths and include both clicked and unclicked articles in every list. Use `sampling_seeds=[42, 43]`, `random_state=7`, `n_jobs=1`, few trees and `min_validation_impressions=3` for tests only.

1. **Sampling.** Check actual daily ID sets for each repeat against `10% ⊆ 30% ⊆ 100%`. Expect daily counts of 2 and 3, 5 and 8, 15 and 25, totaling 5, 13 and 40. Check uniqueness and full coverage at 100%. Input shuffling must preserve selection for the same seed. Compare IDs directly across fixture seeds. Different seeds need not always produce different samples.
2. **Input protection.** Reject synthetic TSVs before training without explicit permission. With permission, check `verified_official_train=false`. Temporarily substitute fixture hashes via `monkeypatch`, then modify each TSV separately and verify rejection. Preserve source constants. Reject empty seed lists, duplicates and negative seeds.
3. **End-to-end run.** Call `post_pilot.run` with real workers. Verify strict chronology and disjoint training and validation IDs. Before temporary `train.npz` disappears, wrap `fit_pair` and call the original to capture what it reads. Match every `(qid, news_id, y)` against the source candidates of selected impressions. Row counts alone are insufficient.
4. **Pairing and reuse.** Expect five unique budget records and ten fits under `2 × (2 × 2 + 1)`. Count actual worker invocations. Both repeats reference `shared/budget_100pct` with `repeat` and `sampling_seed` equal to `null`. Recompute the manifest SHA-256 and compare it with the value in each `result.json` file. Check shared `model_seed`, validation keys, labels and finite scores across models.
5. **Analysis readiness.** Assemble saved TSV scores by `impression_id`, requiring unique and identical ID sets. Check `user_id` and reject missing values. One user has two impressions, so avoid joining by user. Compare the impression mean to `result.json`. For each repeat the impression mean of gap differences must equal `Δ(100%) − Δ(10%)` from aggregates within `1e-12`. Ignore effect direction. A separate example with known `Δ(10%)=0.03` and `Δ(100%)=0.01` should yield `C=−0.02`.

```bash
uv run --frozen pytest -q tests/test_budgets.py tests/test_post_pilot.py
uv run --frozen pytest -q
git diff --check
```

**Deliverable.** Include SHA, commands, actual test output and end-to-end aggregates in the PR. For failures include a minimal example and a fix in a separate commit. Keep user data, models, predictions and `runs/` private. Successful checks establish runner acceptance for internal validation only.

## B. Stage 3 for the researcher

Prepare `docs/novelty-assessment.md` for discussion with the supervisor. Build on `docs/literature-review.md` and `docs/literature-search-log.md` without repeating the review.

1. Recheck Wu et al. (MIND), Alari et al., GLIMPSE and the nearest search-ranking study varying training volume. Give DOI/URL and page or table. Identify changes in label volume, observation window, candidate sets, features or learning method. Record shared budgets, evaluation set and any direct estimate of the gap change. Separate the authors' conclusions from your interpretation.
2. Update the search as of execution. Try `"news recommendation" "learning curves" pointwise pairwise`, `"learning to rank" "training set size" LambdaMART classification` and `MIND EB-NeRD data efficiency ranking objective subsampling`. Review recent preprints and citing papers. Record dates, queries, close matches and reasons for exclusion. Mark inaccessible sources `[VERIFY]`.
3. Explain in one paragraph whether label availability could affect objective selection. Support relevance with a verifiable source. Identify established gaps and risks from weak features, unequal tuning and reliance on one dataset. Attribute only statements the authors made.
4. Rate novelty on the supervisor's scale and recommend proceeding, strengthening the design or changing the question. If a match exists, propose two or three distinct alternatives such as sensitivity to feature strength or another corpus. State costs and what each would resolve. Defer additional training.

**Acceptance.** The supervisor can verify the closest comparison through links and understand its value even if `C≈0`. Separately confirm the admissions deadline and required indexing evidence with the responsible person. Publication acceptance and indexing are separate milestones.

## Protocol decision after A and B

If retaining the question, move draft `03-main-experiment-protocol.md` to `docs/` and approve it in a separate PR. Before execution, specify the following.

- Define the 100% pool, inclusion of internal validation, features and permitted context. Set tuning rules, repeats and seeds before viewing final metrics.
- Define `Δ(n) = NDCG@5_rank(n) − NDCG@5_cls(n)`. Use the primary two-sided contrast `C = Δ(100%) − mean_s Δ_s(10%)` at one fixed model seed. The 30% point describes curve shape. `C > 0` need not imply higher ranker scores and `C = 0` permits changes at 30%.
- For paired bootstrap, sample users with replacement and retain their impressions with multiplicity. Share draws across models and budgets. Average over impressions. Fix seed, replicate count and interval type. Report training subset variation separately. Count the shared full pool once.
- Justify the practical margin `ε` independently of the pilot or avoid equivalence claims. Separate primary and secondary conclusions and describe multiplicity adjustment.
- Audit official `dev` separately without scoring. Prepare a fallback for an unsuitable split. The current `post_pilot.run` splits a single `train`. Final evaluation requires a verified independent input path. Never replace `--raw` with the `dev` directory or bypass hash checks.

**Stop condition.** A successful test PR alone does not authorize the grid. Agree on the research question, verify analysis on synthetic data and internal validation, approve the protocol and record the SHA. Never use official `dev` for design selection.
