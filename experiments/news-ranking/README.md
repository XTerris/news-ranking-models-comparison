# How training set size affects the NDCG@5 gap

On MIND-small with XGBoost and four baseline features (F0), the mean ranker-minus-classifier gap increased from 0.008379 at 10% of training data to 0.010727 at 100%. The change was **+0.002348**, with a paired 95% interval of **[+0.001266, +0.003414]**.
This was the only prespecified confirmatory comparison. The interval reflects user variation within one evaluation period conditional on fixed models. It excludes retraining and changes of period. The gap peaked at 75%, so the data do not support monotonic growth.

[Tables and manifest](../../results/news-ranking/) · [Platform comparison](../../docs/platform-check.md) · [Environment](environment.md) · [Configuration](config.json)

## Design and calculations

All 336 models in the paper were trained on one Mac. For each corpus and training day, sampling seeds 42–46 generated permutations with nested 10%, 25%, 50% and 75% prefixes rounded daily. Each configuration used the full training set once.
The design yielded 42 samples × 2 libraries × 2 feature sets × 2 objectives = 336 fits, or 168 pairs. Each pair received the same complete impressions. MIND dev and EB-NeRD validation were reserved for evaluation and excluded from tuning.

F0 includes title length in characters and words, history length and the fraction of history in the candidate's category. F1 adds Jaccard similarity between candidate title tokens and the union of history title tokens. Ties use a hash of the impression and article IDs, then the string article key.
Average NDCG@5 over impressions and then over five subsets for partial budgets. Each of 10,000 bootstrap replicates samples 50,000 users with replacement and includes all their impressions with multiplicity. The interval uses the 0.025 and 0.975 quantiles.

MIND train retained 156,964 of 156,965 impressions. The single matching pair contributed the record with the smaller ID. Dev retained 73,152 impressions. IDs are local to each split.
EB-NeRD retained 232,887 training and 244,647 validation impressions. Repeated clicks on one article became a single binary label in 514 training and 667 validation impressions. Median training history lengths were 19 and 253 articles for MIND and EB-NeRD respectively, with median list sizes of 24 and 8. Cross-corpus comparisons are descriptive.

## 1. Verification without datasets

Run all commands from the repository root. The first check requires only Python 3.13 and shasum. It verifies files, key membership and ordering, counts, 40 points, 8 contrasts, 40 seed-specific values and identities before rounding with absolute tolerance 1e-12 and zero relative tolerance.

```bash
E=experiments/news-ranking
(cd results/news-ranking && shasum -a 256 -c SHA256SUMS)
python3 "$E/src/check.py"
```

For each configuration, Δ = rank − cls and C = Δ(100%) − Δ(10%) = mean(C_s) = G_rank − G_cls. Each G is the corresponding metric change from 10% to 100%. C can be positive even when the classifier scores higher. Aggregates permit checking the recorded interval limits but cannot reproduce them independently.

Install the [environment](environment.md) for synthetic tests. These run small artificial examples in a temporary directory, checking normalization, nesting, the metric, all eight model variants, restoration and rejection of corrupted predictions. Synthetic data have a distinct hash because the impression pair is fictitious.

```bash
export MPLBACKEND=Agg
PY=.venv-news-ranking/bin/python
"$PY" -m unittest discover -s "$E/tests" -v
```

## 2. Preparing private data

Accept the respective terms and obtain [MIND-small](https://msnews.github.io/#download) and [EB-NeRD Small](https://recsys.eb.dk/#download).
Extract files into a private directory outside version control and set DATA to its absolute path. Set PRIVATE to a new private working directory outside version control. The ignored paths below are suitable.

```bash
DATA="$PWD/data/news-ranking"
PRIVATE="$PWD/runs/news-ranking-review"
umask 077
"$PY" "$E/src/materialize.py" "$DATA" "$PRIVATE/engine"
export PYTHONPATH="$PRIVATE/engine"
```

Expected layout relative to DATA

```text
mind/{train,dev}/{news.tsv,behaviors.tsv}
eb/articles.parquet
eb/{train,validation}/{history.parquet,behaviors.parquet}
```

The [v3.py.in template](src/v3.py.in) contains the engine with two constants replaced by placeholders. The script verifies the MIND train hash, finds the unique pair with matching user, timestamp, history and sorted labeled candidates and inserts the two numeric values. It writes the file only after checking its bytes against the public engine SHA-256. Keep this generated file local because it contains private IDs.
The public version uses a renamed project and protocol code field and English comments. Local execution uses extracted files without mounting Drive.

## 3. Verifying saved predictions without training

This procedure requires the private backup. Set SNAPSHOT to the directory containing protocol.json, audit.json, jobs, samples, verified.json and run_manifest.jsonl. Set ORIGINAL to the archived v3.py. Historical predictions require the original engine because the version name contributes to the protocol hash. The script verifies both versions by SHA-256. Use a new output directory.

```bash
"$PY" "$E/src/materialize.py" "$DATA" "$PRIVATE/archive" --original "$ORIGINAL"
export PYTHONPATH="$PRIVATE/archive"
"$PY" "$E/src/replay.py" "$SNAPSHOT" "$DATA" "$PRIVATE/replay"
"$PY" "$E/src/independent.py" "$SNAPSHOT" "$DATA"
```

After engine preparation, replay reads all predictions, compares the manifest, rebuilds matrices and samples, checks model alignment, exports calculations and compares seven CSV files and the bootstrap JSON with the published files byte for byte.
The independent check recomputes per-impression NDCG and the primary interval from 12 predictions using the shared v3 data parser. Private files remain outside this repository. See the [verification log](../../results/news-ranking/verification.txt).

## 4. Starting a new experiment with explicit training

Use a fresh OUT separate from the historical run. Allow space for matrices and 7.1 GiB of predictions. Run only one controller per directory. Check audit counts and the printed SHA before training.

```bash
export PYTHONPATH="$PRIVATE/engine"
OUT="$PRIVATE/new-run"
"$PY" "$E/src/mac_grid.py" audit "$DATA" "$OUT"
```

Only the train command below requests full training. It accepts the reviewed audit SHA, builds matrices, starts two processes and skips verified jobs. To pause, create `$OUT/pause`, wait for active jobs to finish, remove the file and rerun the command. If an NPY file lacks metadata, preserve and investigate it separately first.

```bash
"$PY" "$E/src/mac_grid.py" train "$DATA" "$OUT" --approve-audit e7620fe928d6bed1b35fa78a21a3a84d59eae1854e17a20abf38f82bab1f29b2
"$PY" "$E/src/mac_grid.py" verify "$DATA" "$OUT"
"$PY" "$E/src/mac_grid.py" analyze "$DATA" "$OUT"
```

Check `$OUT/analysis/*/COMPLETE.json`. The new manifest includes time and memory measurements, so its SHA may differ from the original. The published checksums verify the archived run.
