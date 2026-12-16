# Mac environment for the full rerun

The final run started at 23:53:58 on December 15, 2026 and finished at 01:34:00 on December 16, Moscow time.
All 336 manifest entries identify the Mac platform. Logs and metadata record macOS 15.8.3 arm64, 14 logical CPUs, 51,539,607,552 bytes of memory and CPython 3.13.11 (Clang 21.1.4). A system check identified an Apple M4 Pro.
Two `spawn` processes shared a read-only memory-mapped matrix with four threads per model. The longest CatBoost Ranker jobs ran first.

| Package | Recorded in Mac protocol | Found during review |
|---|---|---|
| numpy | 2.4.6 | 2.4.6 |
| pandas | 2.2.3 | 2.2.3 |
| pyarrow | 23.0.1 | 23.0.1 |
| xgboost | 3.4.1 | 3.4.1 |
| catboost | 1.2.8 | 1.2.8 |
| scikit-learn | 1.6.1 | 1.6.1 |
| matplotlib | 3.10.0 | 3.10.0 |
| psutil | 5.9.5 | 5.9.5 |
| scipy | Unrecorded | 1.16.3 |

Inspection of the original environment confirmed Darwin arm64, macOS 15.8.3 (24H241) and Python 3.13.11.
xgboost.build_info() reported Clang 15.0.0 with OpenMP, BUILTIN_PREFETCH_PRESENT and MM_PREFETCH_PRESENT enabled and CUDA, NCCL, RMM, FEDERATED, DLOPEN_NCCL and DEBUG disabled. libxgboost.dylib links to libc++. Training logs lack checksums for loaded binary libraries.

Reviewers generated requirements-mac.lock using importlib.metadata in the original uv environment. It pins versions without distribution hashes. No separate lock from startup survived.
For a clean Mac environment with uv and OpenMP installed, run the following from the repository root.

```bash
uv venv --python 3.13.11 .venv-news-ranking
uv pip sync --python .venv-news-ranking/bin/python experiments/news-ranking/requirements-mac.lock
export MPLBACKEND=Agg
```

## From the original run to publication

- `start.sh` launched `mac_grid.py` via caffeinate. Core functions from v3 notebook cells became `v3.py` without an automatic main call. `local.py` set local paths, verified the protocol, extracted files and prepared the cache. `eb.py` repeated the audit. Preliminary Colab pilot and scale reports informed the decision to proceed. The paper excludes all cloud predictions.
- In the public v3 template, KEEP_EVENT and DROP_EVENT replace two event IDs. The public version renames the project and code field and translates comments into English. Historical verification uses the original private engine after checking SHA-256. The original protocol hashes function ASTs, settings and versions. Its coverage excludes the launcher.
- The published mac_grid.py adapts the saved local runner. Paths and audit approval pass through the CLI. Training includes cache preparation. The adaptation removes macOS commands, references to the old Colab directory, checks of its two diagnostic files and the diagnostic run from local.py. A lock covers the entire invocation. Sampling, two processes, job priority, resume checks and writes through commit remain intact. Invoke verify and analyze explicitly at the end.
- The check, materialize and replay scripts and tests were prepared for review. The independent script adapts the report verification and rebuilds dev instead of loading the old cache. The compare_saved script compares existing results. Raw logs, original paths, data, IDs and predictions stay private. See [provenance.json](../../results/news-ranking/provenance.json) for source and artifact hashes.
