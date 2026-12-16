# Stage 05. Analysis verification and protocol readiness

**December 11, 2026 · `internal_smoke` · Technical checks passed. Scientific decisions pending.** The analyzer read saved results. Three contrast estimates agreed within `1e-12`. Only synthetic files exercised the two-input audit. The team neither downloaded nor opened official dev. It did not repeat the pilot or review or run the main grid.

The [assignment](05-analysis-and-protocol.md) went directly into `main` instead of two PRs. See [analyzer and slice preparation](https://github.com/XTerris/news-ranking-models-comparison/commit/18ab93772771882a7205fc5bb62eb5f8b2522094), [audit, features and protocol](https://github.com/XTerris/news-ranking-models-comparison/commit/8ba5ce8194e204cb823672a5223e98dae9f3a0d7) and [additional input checks](https://github.com/XTerris/news-ranking-models-comparison/commit/b76c5a3e018e29faea39e8acd0c54311fd178179).

## After the December 11, 2026 review

See [review notes](05-review-notes.md) on `16ab199` and [fixes with tests](https://github.com/XTerris/news-ranking-models-comparison/commit/79929b7a64e44ec641e2f48b47f6a9bb48359cd0). The original run below used schema 1. In schema 2 the runner records each `predictions.npz` SHA-256 in its `result.json`. The analyzer verifies the hash before reading scores and still recomputes NDCG. An unchanged reference detects corrupted or substituted NPZ files without authenticating the whole directory. TSV row order remains irrelevant.

Before the fixes three new synthetic tests ended with `DID NOT RAISE ValueError`. The revised analyzer

- accepts a new two-seed, four-tree run and writes `runner_schema_version: 2` and `predictions_sha256_verified: true`
- rejects a file with `score * 0.5` and reports the NPZ path. The test confirmed changed scores with identical keys, labels, ranks and per-impression NDCG
- rejects `rank:pairwise` and `binary:hinge` even when all model results match the configuration. In `analysis.json`, `objectives` records objectives `classifier: binary:logistic` and `ranker: rank:ndcg` verified against final parameters. This is a metadata check.

Actual output for `79929b7a64e44ec641e2f48b47f6a9bb48359cd0`

```text
$ uv sync --frozen
Audited 17 packages in 5ms
$ uv run --frozen pytest -q tests/test_analyze.py tests/test_post_pilot.py tests/test_audit_splits.py
........................................................                 [100%]
56 passed in 15.60s
$ uv run --frozen pytest -q
.................................................................        [100%]
65 passed in 15.58s
$ git diff --check
```

`git diff --check` exited silently with code 0. Without the flag the old `internal_smoke` failed with `Schema 1 lacks prediction SHA-256; use --allow-legacy for limited verification`. To read **only the saved schema 1 run**, use

```bash
uv run --frozen python -m mind_pilot.analyze --run runs/internal-smoke \
  --output runs/legacy-review --allow-legacy
```

All 13 previous JSON fields matched, including contrast and interval endpoints. New fields were `runner_schema_version: 1`, `predictions_sha256_verified: false` and `objectives`. Original prediction hashes remain unknown and were never backfilled. The flag preserves schema 2 verification. No MIND retraining took place.

## Reproduction

Run from the project root with two extracted official train TSVs in `data/raw` and new output directories. For an existing `post_pilot` run, only the last command with its path is necessary. The original pilot format is incompatible.

```bash
uv sync --frozen
uv run --frozen pytest -q tests/test_analyze.py
uv run --frozen pytest -q
git diff --check

/usr/bin/time -l uv run --frozen python -m mind_pilot.smoke_slice \
  --raw data/raw --output runs/internal-slice
/usr/bin/time -l uv run --frozen python -m mind_pilot.post_pilot \
  --raw runs/internal-slice --config runs/internal-slice/config.json \
  --output runs/internal-smoke --sampling-seeds 42 43 --allow-unverified-input
/usr/bin/time -l uv run --frozen python -m mind_pilot.analyze \
  --run runs/internal-smoke --output runs/internal-analysis
```

Omit the macOS-specific `/usr/bin/time -l` when timing is unnecessary. Measurements used Apple M4 Pro, macOS 15.8.3, Python 3.12.12, NumPy 2.5.5, pandas 3.1.2 and XGBoost 3.4.1.

| Command | Time, s | Peak RSS, MiB |
|---|---:|---:|
| Slice preparation | 5.37 | 826.73 |
| Runner, 10 fits | 8.50 | 151.38 |
| Analysis | 0.71 | 92.92 |

`/usr/bin/time` reports RSS without summing across processes. The largest worker peak in `getrusage` was 150.86 MiB. Training and measurements used `18ab937` with a clean tree. After additional checks on `b76c5a3`, rereading the same run with another `--output` yielded a byte-identical `analysis.json` (checked with `cmp`). Its SHA-256 was `373e38ee90de1252b154eedeb90da236dcfe3cd38537f1681453ab478becbe0c`. Training on another version changes at least `runner_commit`.

## Data provenance

The [preparation script](../mind_pilot/smoke_slice.py) verified both source checksums against [project references](../mind_pilot/data.py), sorted eligible impressions by `(time, impression_id)` and selected the first 200 per day on November 9–13, 2019 and the first 500 from `2019-11-14T00:00:00` in source time. It preserved entire impression rows and the article catalog. `runs/internal-slice/slice.json` records source hashes. The `--allow-unverified-input` flag applied only to the derived slice. The runner and analyzer recorded `verified_official_train=false` for it.

| File | SHA-256 |
|---|---|
| Original behaviors.tsv | `a424547c8fa17c9ea4879c2110221c2b2f2709f4f7615ede0b0d8e4765158658` |
| Original and copied news.tsv | `cd49d7da275e9c405f627d75a0de9d4ec6ad43ff8a8db5d23a447591676e09d6` |
| Sliced behaviors.tsv | `b3f8c7fade2a3c2a94172bbb54bf50e3944fb0543add0b21061ce9da7ddec5a8` |
| internal-slice/config.json | `598952fc603bbdf55ba02eb8bd420b935d14e9981894793304533b9bdbeda26b` |
| internal-smoke/config.json | `22ae8320f2860889c8657b7ad96dd8f1a5d84c8bedc54d73ca669e92b24aecdc` |

The early slice contained 1,000 impressions, 841 users and 37,174 candidates. The late slice contained 500 impressions, 459 users and 22,655 candidates. Forty late users had multiple impressions. The configuration copy used four trees and a minimum of 500 validation impressions. `config/pilot.json` stayed unchanged. Budgets of 100, 300 and 1,000 impressions apply only to the early slice.

## Analyzer results

The [module](../mind_pilot/analyze.py) follows run references, checks hashes, models, parameters, budget nesting, common keys and labels, then verifies scores against predictions using the existing NDCG function. It pairs by impression ID and checks means at `atol=1e-12, rtol=0`. See the [interval protocol](03-main-experiment-protocol.md).

| Budget | Sampling seed | Classifier NDCG@5 | Ranker NDCG@5 | Δ (ranker minus classifier) |
|---|---:|---:|---:|---:|
| 10% | 42 | 0.198819196 | 0.200896971 | +0.002077775 |
| 10% | 43 | 0.209302541 | 0.192739994 | −0.016562547 |
| 30% | 42 | 0.205792388 | 0.220117701 | +0.014325313 |
| 30% | 43 | 0.240399953 | 0.236679885 | −0.003720068 |
| 100% | Shared pool | 0.232014080 | 0.253003012 | +0.020988933 |

- `C_42 = 0.01891115748839665` (minimum), `C_43 = 0.03755147979674696` (maximum).
- Impression mean `C = 0.028231318642571807`. Seed mean `0.028231318642571807`. Difference of gaps `0.0282313186425718`.
- Conditional 95% user interval `[0.000547545236, 0.056709397386]` from 10,000 draws with seed 20261211. This interval applies only to these fits and the limited slice. It cannot guide design selection or establish the final effect.

## Checks and open decisions

- `uv sync --frozen` and `git diff --check` passed. The [analyzer](../tests/test_analyze.py) passed 28 tests in 8.74 s. **All 60 tests passed in 17.18 s**. Coverage included explicit AA, AB, BA, BB draws, contrast signs, row permutation, interval reproducibility, corrupted inputs and synthetic outputs from actual workers.
- The [audit](../tests/test_audit_splits.py) had 16 tests. Shared users and articles are allowed. Reused local IDs for different events, duplicate events with shuffled candidates and label conflicts stop execution. See [template and rules](audit-template.md). Adding a future article and event preserved past features in the [feature test](../tests/test_pilot.py). Both variants shared impressions, candidates and labels. Training did not yet use the text variant.
- The project author will freeze the version. The supervisor still needs to approve the [protocol](03-main-experiment-protocol.md), including Jaccard similarity, settings, primary contrast, interval and interpretation. The next permission covers only structural audit of official dev. Final training and evaluation remain untested.
- Indexing deadline and documentation remain unknown. The [admissions question](novelty-assessment.md#indexing) was drafted but never sent.
