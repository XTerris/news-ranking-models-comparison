# Stage 06 review of audit preparation

Static review of [changes from 9366be0 to 058ce9b](https://github.com/XTerris/news-ranking-models-comparison/compare/9366be0...058ce9b) covered code, tests, report and protocol edits. The [team report](https://github.com/XTerris/news-ranking-models-comparison/blob/058ce9b/docs/dev-audit-preparation.md) records 38 passing audit tests and 87 passing tests overall. No independent rerun.

**Ready for supervisor review.** These notes leave the scientific design unchanged and need not delay the request. Official dev remains unchecked. Synthetic tests alone cannot establish split suitability.

## 1. Handle TSV read failures without tracebacks before real audit

See [mind_pilot/audit_splits.py](https://github.com/XTerris/news-ranking-models-comparison/blob/058ce9b/mind_pilot/audit_splits.py), `records`, `inspect_split` and `main`.

`csv.reader` can raise `csv.Error` when a field exceeds `csv.field_size_limit()`. Handlers in `main` miss this exception, so the CLI prints a traceback. This implies no metric error or observed MIND issue.

**Fix.** Catch `csv.Error` on every TSV read path. Return a nonzero status and a short reason excluding row contents. Include role and filename where possible. Never skip records or write a success report on failure.

**Test.** Add a synthetic row with a field exceeding `csv.field_size_limit()` in [tests/test_audit_splits.py](https://github.com/XTerris/news-ranking-models-comparison/blob/058ce9b/tests/test_audit_splits.py). Build fixture references so validation reaches parsing. Check nonzero status and absence of `Traceback`, row content and `audit.json`. Similarly test CLI failure for existing `--output`. Currently `mkdir` lies outside `try`. Preserve existing files.

## 2. Identify the version under review unambiguously

The [current protocol](https://github.com/XTerris/news-ranking-models-comparison/blob/058ce9b/docs/03-main-experiment-protocol.md) specifies `9366be0` while its header links to `16ab199`. The latest edit preserved the scientific plan. Send a single link to `9366be0` as specified in assignment 06. Record the SHA actually reviewed by the supervisor in the decision table. Technical auditor fixes alone require no renewed approval of unchanged design.

## Request to the supervisor

> Please review [research protocol 9366be0](https://github.com/XTerris/news-ranking-models-comparison/blob/9366be053b7bcde3ce615d89b9093f0a4fde1890/docs/03-main-experiment-protocol.md). Do you approve the design, including the primary 10% to 100% contrast, conditional user interval and additional Jaccard check? Separately, may we obtain and structurally audit official MIND-small dev without training, prediction or scoring? We will discuss split suitability and execution after the audit.

## Conditions for real audit

`DEV_MANIFEST_SHA256 = None` is expected pending source verification. After separate permission, establish archive origin and record the manifest and hash following the [instructions](https://github.com/XTerris/news-ranking-models-comparison/blob/058ce9b/docs/dev-audit-preparation.md). Without an independent reference, first agree on provenance checks. Preserve the distinction between official and synthetic modes.

Checks after fixes

```bash
uv run --frozen pytest -q tests/test_audit_splits.py
uv run --frozen pytest -q
git diff --check
```
