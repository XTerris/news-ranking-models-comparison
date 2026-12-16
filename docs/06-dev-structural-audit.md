# 06. Protocol approval and structural audit of MIND-small dev

Base [9366be0](https://github.com/XTerris/news-ranking-models-comparison/tree/9366be053b7bcde3ce615d89b9093f0a4fde1890). Assess whether official dev supports independent evaluation. Exclude training, prediction and scoring. This document grants no dev access.

## Two parallel tasks

### Maxim's request to the supervisor

> Please review the [research protocol](https://github.com/XTerris/news-ranking-models-comparison/blob/9366be0/docs/03-main-experiment-protocol.md). XGBClassifier and XGBRanker share nested samples of 10%, 30% and 100% of complete impressions. If dev is suitable, 100% includes all eligible train impressions including former internal validation. Settings remain fixed without tuning, with model seed 42 and sampling seeds 42–46. The primary analysis uses four features. The additional check adds Jaccard similarity. A two-sided 95% user bootstrap interval conditional on fitted models tests the change in the NDCG@5 gap between 10% and 100%. The 30% point describes curve shape. Do you approve this design? Separately, may we audit official dev structurally without evaluating models? Experiment approval will follow the audit.

Record design approval and audit permission separately with date, owner and version in `docs/03-main-experiment-protocol.md`. Keep correspondence private and unanswered decisions pending.

### Developer preparation without real dev

1. Extend `mind_pilot/audit_splits.py` on a separate branch. Preserve the existing `verify` mode accepting only `synthetic` and rejecting reference train. Add explicit verification of both official roles. Avoid `--allow-unverified-input` and never classify official input as synthetic.
2. Require train SHA-256 references from `data.py` and a separate dev manifest with source, version, archive hash and both TSV hashes. Verify provenance separately from byte equality. A hash computed on first read cannot establish origin by itself.
3. Test with temporary fixtures and test references. Cover swapped roles, bad hashes, missing references, identical directories, reused local numbers for different events, duplicate events under different numbers, conflicting labels and equal time boundaries. Retain current tests.
4. Require a nonzero failure exit and an aggregate reason without log rows. Suppress successful reports on failure.

```bash
uv sync --frozen
uv run --frozen pytest -q tests/test_audit_splits.py
uv run --frozen pytest -q
git diff --check
```

Include SHA, actual test output and the new mode command in the PR. Stop here pending authorization.

## Structural audit only after separate permission

1. Obtain MIND-small dev from a documented source in a separate local directory. Record version, URL, size and SHA-256 for the archive and both TSVs. Without an independent reference, agree on provenance verification before execution. Never generate the reference inside the validator.
2. Run the verified audit module. Complete `docs/dev-audit-report.md` using the [template](https://github.com/XTerris/news-ranking-models-comparison/blob/9366be0/docs/audit-template.md). Publish only aggregates and commands. Report time boundaries, users, impressions, eligible groups, exclusions by reason and article coverage for each input.
3. Require strict `max(train.time) < min(dev.time)`. Report shared users, articles, metadata conflicts, local number collisions and repeated events separately. Shared users or articles alone do not establish leakage.
4. Stop on overlapping IDs to determine uniqueness scope. ID equality alone cannot establish duplicate events. Never delete rows automatically. Also stop on chronology violations, catalog conflicts, missing labels, duplicate events or other ambiguity. Mark unmeasured values “unchecked.”

## Review materials

Provide PR link, SHA, test results, approval status and aggregate report or stopping reason. Pending permission, submit code and tests marked “official dev unopened.”

Even a successful audit leaves the 44 fits pending. First approve split suitability separately, test final training and evaluation synthetically and freeze approved versions.
