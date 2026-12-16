# Stage 06. Preparing the structural audit

**December 11, 2026. Official dev was neither downloaded nor opened.** Only temporary fixtures were checked. [Design approval and audit authorization](03-main-experiment-protocol.md) remain separately pending. Split suitability is unknown. See the [assignment](06-dev-structural-audit.md). Use the [revised request](06-review-notes.md#request-to-the-supervisor) with one link to protocol `9366be0`.

## After review on December 12, 2026

The CLI reproduced the [review findings](06-review-notes.md) on temporary files. Before the fix all three new tests triggered tracebacks. Exceeding `csv.field_size_limit()` in `train/behaviors.tsv` or `dev/news.tsv` now returns a nonzero status, identifies role and filename, hides row contents and suppresses the report. An existing output directory causes rejection without overwriting `audit.json`.

```text
$ uv run --frozen pytest -q tests/test_audit_splits.py
41 passed in 0.28s
$ uv run --frozen pytest -q
90 passed in 16.18s
$ git diff --check
```

The diff check passed silently. Scientific design and dev access conditions remain unchanged.

## Initial code checks

[Direct main commit](https://github.com/XTerris/news-ranking-models-comparison/commit/d3905c2305b2db94a6993958780b336caa49319d) `d3905c2305b2db94a6993958780b336caa49319d` followed the author's decision to skip a PR.

```text
$ uv sync --frozen
Audited 17 packages in 0.42ms
$ uv run --frozen pytest -q tests/test_audit_splits.py
......................................                                   [100%]
38 passed in 0.19s
$ uv run --frozen pytest -q
........................................................................ [ 82%]
...............                                                          [100%]
87 passed in 15.15s
$ git diff --check
```

`git diff --check` exited silently with code 0. [Audit tests](../tests/test_audit_splits.py) supply test references and create a temporary archive. Cases include success, swapped roles, identical directories, missing or substituted references, changes to the archive and each TSV, and ZIP contents differing from the manifest. Additional checks cover reused IDs for distinct events, the same event under different IDs, conflicting or missing labels and equal time boundaries. Structural failures returned nonzero status without log rows or reports.

The auditor never trains, predicts or evaluates models. The full suite includes earlier synthetic model tests. No MIND experiments ran.

## New mode after authorization only

[Synthetic mode](audit-template.md) remains unchanged. In [official mode](../mind_pilot/audit_splits.py), `--official-dev-manifest` replaces `--manifest`. Training hashes come from `TRAIN_TSV_SHA256` in [data.py](../mind_pilot/data.py) and cannot be set by an external manifest.

1. After approval, document dev source, version, URL, sizes and SHA-256 for the archive and both TSVs. Compare with an independent reference. If unavailable, agree on provenance verification before execution. A local download checksum alone cannot prove origin.
2. After source verification, freeze the reference manifest and pin its exact byte-level SHA-256 in `DEV_MANIFEST_SHA256` through a separately reviewable change. The current value `None` stops the module before reading the manifest or data. Never derive the reference automatically from the input under test.
3. The module checks reference, role, source and version, then archive bytes, exactly one `news.tsv` and `behaviors.tsv` entry each and both extracted files before parsing events. Place `MINDsmall_dev.zip` alongside the extracted dev TSVs.

Separate manifest structure with placeholder values

```json
{
  "role": "dev",
  "origin": "MIND-small",
  "source_url": "https://example.org/MINDsmall_dev.zip",
  "version": "…",
  "archive_sha256": "…",
  "file_sha256": {"news.tsv": "…", "behaviors.tsv": "…"}
}
```

Future audit command, never run on real data

```bash
uv run --frozen python -m mind_pilot.audit_splits \
  --train data/raw --dev data/dev \
  --official-dev-manifest config/dev-reference.json \
  --output runs/dev-audit
```

After approval, complete `docs/dev-audit-report.md` using the [template](audit-template.md). Document stopping reasons and mark unmeasured values “unchecked.” Never remove overlaps automatically. Grid execution still requires separate permission.
