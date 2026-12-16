# MIND-small. How the NDCG@5 gap changes with the training budget

**Stage 06 status as of December 12, 2026. Execution pending approval.** [Only version submitted for review, 9366be0](https://github.com/XTerris/news-ranking-models-comparison/blob/9366be053b7bcde3ce615d89b9093f0a4fde1890/docs/03-main-experiment-protocol.md). Maxim (XTerris) requests the decision, ensures reproducibility and records the version. The supervisor decides.

| Decision | Status | Date and reviewer | Protocol SHA reviewed |
|---|---|---|---|
| Research design including features, Jaccard similarity, settings, budgets, seeds, primary contrast and interval | Pending | No response | Unconfirmed |
| Official dev access for structural audit only, without scoring models | Separate permission pending | No response | Unconfirmed |

The [technical review](05-review-notes.md) confirms the contrast and interval calculations. [Audit preparation](dev-audit-preparation.md) passed synthetic tests. Supervisor approval and dev suitability remain open.

The [original checklist](https://github.com/XTerris/news-ranking-models-comparison/blob/09ba44d/docs/03-main-experiment-protocol.md) remains in history. This proposal incorporates the [review](novelty-assessment.md) and [analysis checks](analysis-check.md).

**Question.** How does the NDCG@5 gap between two fixed XGBoost configurations change with the number of labeled impressions? Compare `rank:ndcg` with `binary:logistic` on identical impressions at equal budgets. No priority claim is made.

## Data and budget

Use official dev exclusively for evaluation if a separate audit and subsequent approval establish its suitability. The final 100% pool includes all eligible official training impressions **including the former internal validation set**. Exclude internal results from final analysis. See [data.py](../mind_pilot/data.py) for training source, archive version and checksums. Establish dev hashes and boundaries after authorization.

A budget unit is a complete impression with unique candidates, binary labels, at least one click and one non-click. Both objectives and feature sets share impressions, candidates, histories and labels. Use no additional training context. Exclude impressions lacking either class in full and count exclusions by reason. Stop on ambiguous data as specified below.

Apply [budgets.py](../mind_pilot/budgets.py) for seeds 42, 43, 44, 45 and 46. Visit days chronologically, shuffle sorted numeric IDs within each day using one NumPy generator per seed and take nested prefixes of length `(N_day * pct + 50) // 100` for 10% and 30%. All seeds share the 100% point.

## Features and training

1. The primary features are title length in characters and words, supplied history length and the share of history articles in the candidate's category. The [implementation](../mind_pilot/features.py) excludes IDs, candidate order, other impressions' events and their labels from features.
2. One descriptive sensitivity check adds Jaccard similarity. Apply `str.casefold()` to each title and extract a token set using the Python regex `[^\W_]+`. Compare the candidate set to the union of history title sets for that impression. Divide intersection size by union size, ignoring repetitions. Empty histories or titles yield zero. No vocabulary is fitted. New tokens count equally. Unknown articles produce empty sets, but missing catalog entries require investigation during audit. Without a verified corpus predating the first training impression, omit IDF. Never select features using dev performance.
3. Freeze `common_params`, `classifier_params` and `ranker_params` from [config/pilot.json](https://github.com/XTerris/news-ranking-models-comparison/blob/18ab937/config/pilot.json), SHA-256 `632147a34e9e91a7388a7b6f9193c2e51265bea858338f83ba62d9cb839a8214`. Both models use CPU hist, 200 trees of maximum depth 4, learning rate 0.05 and `random_state=42`. Pair sampling uses `mean` with four pairs per item. No tuning or early stopping. Each feature set requires 2 × (5 × 2 + 1) = 22 fits, or 44 in total. Record hashes for code, approved protocol and configuration, dependency versions and manifests before running.

## Single primary test

With four features, test `H0: C = 0` against `H1: C ≠ 0` using a two-sided criterion. Compute [NDCG@5](../mind_pilot/metrics.py) within impressions with the existing tie rule. For impression `i` and seed `s`, define

```text
d_i,s(b) = NDCG@5_rank − NDCG@5_cls     Δ_s(b) = mean_i d_i,s(b)
c_i = d_i(100) − mean_s d_i,s(10)       C_s = mean_i [d_i(100) − d_i,s(10)]
C = mean_i c_i = mean_s C_s = Δ(100) − mean_s Δ_s(10)
```

Sort numeric impression IDs, string user IDs and ascending seeds. For each user `u` store the sum `S_u` of `c_i` and impression count `N_u`. In each of 10,000 replicates with `numpy.random.default_rng(20261211)`, draw U users from U with replacement. Compute `sum(S_u) / sum(N_u)` with multiplicity. This averages over impressions. Share draws across models, budgets and seeds. Use `np.quantile(values, [0.025, 0.975], method='linear')` for the 95% percentile limits. The interval quantifies evaluation uncertainty conditional on fixed models.

Reject H0 only if the interval excludes zero. Otherwise the evidence is insufficient under this criterion. No independent justification exists for a practical equivalence margin, so omit equivalence testing. Positive C with two negative gaps indicates a smaller ranker deficit with unchanged ordering.

Report both NDCG scores, plot Δ against budget and show all five C_s values and their range. Seed variation, individual gaps, curve shape at 30%, changes in ordering and the text feature are descriptive. No secondary confirmatory tests. Conclusions apply only to MIND-small, these configurations, features, split and fixed seeds.

## Approval sequence

- Ask the supervisor to confirm both feature sets, fixed settings, full pool, contrast, interval and interpretation. [Assignment 05](05-analysis-and-protocol.md) alone grants no approval.
- The next permission covers **only the structural audit of official dev**. Until then use [synthetic inputs](audit-template.md). Stop for incomplete labels, chronology failures, catalog conflicts, duplicates, overlapping IDs or ambiguous identity. Never remove overlaps automatically. If the split is unsuitable, obtain written approval for a replacement and redefine 100%.
- After audit, obtain separate split approval, test final training and evaluation on synthetic data and freeze versions, boundaries and exclusions. Decide separately whether to run the grid.
