# 05. Verify statistical analysis and prepare the protocol for approval

Base [main, 09ba44d](https://github.com/XTerris/news-ranking-models-comparison/tree/09ba44dc6bb5ca8d61eb4d8ac8cefba1880757f3). The previous step passed internal validation acceptance. Skip the pilot and review. Defer the main grid and any download or reading of official `dev`.

**Deliverables.** Two PRs can proceed in parallel. The first adds reproducible analysis of saved predictions. The second records scientific decisions and prepares a separate evaluation input using synthetic data.

## Accepted work and remaining questions

The [report](https://github.com/XTerris/news-ranking-models-comparison/blob/09ba44d/docs/runner-acceptance-report.md) records 15 passing tests. `tests/test_budgets.py` verifies daily ID sets. `tests/test_post_pilot.py` checks matrices, actual worker calls, the shared full budget and contrast calculation. This completes runner assignment 04. The test helper `contrast` leaves a dedicated analysis module to implement. Synthetic results cannot predict the MIND effect.

The [novelty assessment](https://github.com/XTerris/news-ranking-models-comparison/blob/09ba44d/docs/novelty-assessment.md) supports a narrow empirical question. Prior work has already varied training size. This project estimates the paired gap change at equal budgets of complete impressions without claiming priority. How does the NDCG@5 gap between two fixed XGBoost configurations change with the number of labeled impressions? A change in magnitude need not reverse method ordering.

## PR A. Analyze a saved run

Create `mind_pilot/analyze.py`, `tests/test_analyze.py` and instructions. Preserve NDCG and training. Read the `mind_pilot.post_pilot` format instead of the earlier pilot report.

### 1. Inputs and validation

- Follow references to `summary.json`, configuration, manifests, both `result.json` and `ndcg_per_impression.tsv.gz`. Avoid directory pattern matching. Verify manifest SHA-256 hashes, seeds, models, budgets and shared validation. Require one physical 100% point and complete pairs at 10% and 30%.
- Match IDs to `validation_ids.txt`, users to metadata and mean NDCG@5 to `result.json` (`atol=1e-12`, `rtol=0`). Require one row per impression and finite values in [0, 1]. Explain failures for omissions, duplicates, user mismatches or substituted files. Never drop rows silently via `inner join`.
- Join by `impression_id` instead of `user_id`. Fix impression, user and seed ordering before calculation. Report source verification status and avoid labeling unverified inputs official.

### 2. Calculation

For impression `i` and seed `s` define `d_i,s(b) = NDCG@5_rank − NDCG@5_cls`. The full pool has one `d_i(100)`.

```text
c_i = d_i(100) − mean_s d_i,s(10)
C   = mean_i c_i
C_s = mean_i [d_i(100) − d_i,s(10)]
```

Check `C = mean_s C_s = Δ(100) − mean_s Δ_s(10)` with absolute tolerance `1e-12`. Report both NDCG scores, Δ at each budget, individual `C_s` and their range. The full pool counts once. The 30% point describes curve shape without another confirmatory test.

**Paired cluster bootstrap.** Follow `docs/03-main-experiment-protocol.md` with `numpy.random.default_rng(20261211)` and 10,000 replicates. Store `S_u = sum(c_i)` and `N_u = impression count` per user. Draw U users from U with replacement per replicate. Compute `sum(S_u) / sum(N_u)` with multiplicity, weighting each impression equally. Share draws across models and budgets. Generate batches to avoid storing all indices. Interval `np.quantile(values, [0.025, 0.975], method='linear')` captures evaluation uncertainty conditional on fixed models.

### 3. Required tests

- User A has two impressions with `c_i = 0.1, 0.3` and B has one with `c_i = −0.1`. Expect `C = 0.1` instead of `0.05`. For AA, AB, BA and BB expect `0.2, 0.1, 0.1, −0.1` respectively. Supply explicit indices for exact checks.
- Test two seeds, one shared full pool, negative and zero contrasts and `C > 0` with two negative gaps. Row order must have no effect. Interval limits must reproduce for the same seed.
- Test rejection of each corrupted input in section 1. Add an end-to-end test reading actual synthetic runner output. Reuse fixtures without duplicating analysis logic.

### 4. Internal check without the full grid

```bash
uv sync --frozen
uv run --frozen pytest -q tests/test_analyze.py
uv run --frozen pytest -q
git diff --check
```

After synthetic tests use real data **only within official train**. Prefer a deterministic small slice, for example the first 200 eligible impressions per early day and the first 500 later impressions by `(time, impression_id)`. Verify original TSV hashes first. Record the boundary, selection rules, user counts and slice hashes. Check for users with multiple impressions and document any absence. Use four trees and seeds 42 and 43. Preserve `config/pilot.json`. Allow `--allow-unverified-input` only for a slice traceable to verified train. Label results `internal_smoke` and exclude them from design decisions. Avoid training on the full early pool.

Implement and document the proposed interface.

```bash
uv run --frozen python -m mind_pilot.analyze --run runs/internal-smoke --output runs/internal-analysis
```

Include slice creation, runner and analyzer commands, SHA, test results, impression and user counts, formula agreement and available time and memory measurements in `docs/analysis-check.md`. Publish aggregates only. Leave internal verification open if train is unavailable.

## PR B. Scientific decisions and independent evaluation input

### 1. Consolidate the proposal

Update the [protocol](https://github.com/XTerris/news-ranking-models-comparison/blob/09ba44d/docs/03-main-experiment-protocol.md), separating historical instructions from decisions. Resolve conflicting instructions on ε. Without external justification for ε, omit equivalence testing. An interval containing zero cannot establish absence of an effect.

Submit the following decisions to the supervisor.

- One primary hypothesis `H0: C = 0` versus `C ≠ 0`. Reject when the specified 95% interval excludes zero. Treat everything else descriptively. Limit conclusions to the models, features, corpus and fixed seeds.
- If dev is suitable, include all eligible train impressions in 100%, including former internal validation. Fix `config/pilot.json` and `random_state=42`, use sampling seeds 42–46 and omit tuning and early stopping. Plan 22 fits per feature set. Save configuration hash and code version.
- Use four existing features as the primary set. Prespecify one text similarity sensitivity check. Never choose by dev performance. For TF-IDF define a corpus predating training, tokenization, vocabulary, IDF, history aggregation, empty histories and unseen words. Avoid fitting IDF on all of `news.tsv` without temporal justification. If no safe corpus exists, agree on title-token Jaccard similarity without vocabulary fitting or omit the extension and limit conclusions explicitly. Revisit the full pool for both variants if adding training context.
- Test invariance of past features to future articles and events. Match impressions and candidates across variants. Plan 44 fits for two variants and defer execution.

### 2. Prepare a synthetic structural audit

Create a separate module for two directories with distinct hashes and roles `train` and `dev`. Preserve the runner's `--raw`. Use only synthetic directory pairs. The audit must never fit, predict or score models.

- Check provenance, SHA-256, timestamps, labels, within-split duplicates, article coverage, exclusions by reason and group eligibility. Resolve metadata conflicts before combining catalogs.
- Distinguish local impression numbers from events. Simulate reused IDs for different events across files and genuine duplicates. Stop on overlapping IDs to determine their scope. Compare user, time, history and normalized candidates, then check labels separately. Split prefixes alone cannot prevent leakage. Shared users or articles alone do not prove duplicate impressions.
- Stop on chronology violations, missing labels, duplicate events or ambiguous identity. Never remove overlaps automatically. Prepare failure tests and an aggregate-only report template.

## Stage 05 completion criteria

- [ ] Analyzer and tests merged into main. Synthetic and limited internal checks passed with a reproducible report.
- [ ] Features, tuning, contrast, interval and interpretation approved. Owner and open questions recorded.
- [ ] Two-input audit tested synthetically. Real dev untouched.
- [ ] PR links to commits and reports. Git excludes logs, user IDs and row-level predictions.

**The next authorization covers only structural audit of official dev.** Subsequently approve the split separately, test final training and evaluation on synthetic inputs and record protocol and code hashes before deciding on the full grid. Confirm the admissions deadline and indexing documentation in parallel.
