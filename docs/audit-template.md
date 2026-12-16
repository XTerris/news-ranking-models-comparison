# Two-input structural audit

Use only synthetic files pending separate permission. The [tests](../tests/test_audit_splits.py) generate both directories and a separate manifest, then exercise the CLI and failure paths with `uv run --frozen pytest -q tests/test_audit_splits.py`. To run on a prepared synthetic pair, use

```bash
uv run --frozen python -m mind_pilot.audit_splits \
  --train runs/toy/train --dev runs/toy/dev \
  --manifest runs/toy/manifest.json --output runs/toy-audit
```

Each directory needs MIND-format `news.tsv` and `behaviors.tsv`. Replace the manifest placeholders with SHA-256 references recorded by the generator in advance.

```json
{
  "train": {"role":"train", "origin":"synthetic", "file_sha256":{"news.tsv":"…", "behaviors.tsv":"…"}},
  "dev": {"role":"dev", "origin":"synthetic", "file_sha256":{"news.tsv":"…", "behaviors.tsv":"…"}}
}
```

This manifest covers synthetic inputs only. [Official mode](dev-audit-preparation.md) requires a separately verified dev reference. The modes are mutually exclusive. The audit leaves `post_pilot --raw` intact and performs neither training nor scoring.

## Template for audit.json or a stopping reason

Date, owner, code SHA, source and version for each role …

| Measure | train | dev |
|---|---|---|
| SHA-256 news.tsv / behaviors.tsv | … | … |
| First and last timestamps in source time | … | … |
| Articles / users / impressions | … | … |
| Eligible groups / excluded rows | … | … |
| Exclusions by reason (may overlap) | … | … |
| Missing labels / duplicate IDs, candidates, events | … | … |
| Article references and missing entries separately for candidates and history | … | … |

- Strict `max(train) < min(dev)` …
- Shared users / articles / full metadata conflicts …
- Shared local numbers / how many refer to distinct events …
- Matching events regardless of number / how many differ in labels …
- Outcome and stopping reason if applicable … Mark unmeasured values “unchecked.” Record suitability decision and owner …

Event identity comprises user, timestamp, ordered history and sorted candidates. Compare labels separately by candidate. Shared users or articles are acceptable. Investigate matching numbers even for distinct events. Role prefixes cannot prevent leakage. On failure the module reports the reason and withholds a success report. Publish aggregates only.
