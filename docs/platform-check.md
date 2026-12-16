# Differences between Colab and Mac

**Model scores differed despite matching reconstructed inputs.** For XGBoost Ranker F0, mean NDCG@5 was 0.002966 higher on the Mac for one shared sample. This diagnostic compares platforms. The paper's primary contrast of +0.002348 compares two budgets on the Mac.

## Conditions

The MIND-small 10% training sample with sampling seed 42 contained 15,696 impressions and 585,642 candidates. Evaluation used 73,152 dev impressions and 2,740,998 candidates. Both platforms used model seed 42 and four threads per fit. Saved XGBoost Ranker configurations confirmed rank:ndcg, mean, four pairs per item and seed 42.

| Environment | Python | CPU | XGBoost / CatBoost |
|---|---|---|---|
| Colab, Linux 6.6.159 x86_64 | 3.13.18, GCC 13.3.0 | 2 logical CPUs | 3.4.1 / 1.2.8 |
| macOS 15.8.3 arm64 | 3.13.11, Clang 21.1.4 | 14 logical CPUs | 3.4.1 / 1.2.8 |

Both protocols pinned library versions. The compilers above refer to Python. Review identified Clang 15.0.0 with OpenMP for XGBoost on the Mac. Exact XGBoost build details on Colab and CatBoost builds on both systems were unavailable from training records. See [environment details](../experiments/news-ranking/environment.md).

## Before training

Checks compared source hashes, full training matrix fingerprint, sampled impression IDs in original order, candidate and click counts, dev fingerprint and prediction lengths. Both runs recorded identical matrix signatures.
Reconstruction built F1 with the four F0 columns followed by Jaccard similarity. F0 uses the first four columns. Within impressions, checks covered candidate uniqueness and ordering, label assignment, group lengths and boundaries. Each key combines corpus, split, numeric impression ID and string article ID.

Both platforms share the following reconstructed input hashes. For each group the SHA-256 input contains compact ASCII JSON with keys and group size followed by binary labels as int32 and the row-major float32 matrix, both little-endian. The canonical copy was sorted independently.

| Split | v3 order | After sorting |
|---|---|---|
| train 10% | `284d932a0b5ace2cc625b2b940249aa39ef95247dd6afaace72c630a9a73576f` | `284d932a0b5ace2cc625b2b940249aa39ef95247dd6afaace72c630a9a73576f` |
| dev | `1372920329b245e20751c6dd9ce53ba6208490866e6633811d7b4c15ff6b312e` | `1372920329b245e20751c6dd9ce53ba6208490866e6633811d7b4c15ff6b312e` |

Reconstruction used the data, code and saved fingerprints. Neither process captured in-memory arrays immediately before fitting.

## During training

With mean sampling, [XGBoost 3.4.1](https://github.com/dmlc/xgboost/blob/v3.4.1/src/objective/lambdarank_obj.h#L239-L277) draws pairs randomly within groups. The impression permutation seed and [pair sampling generator](https://github.com/dmlc/xgboost/blob/v3.4.1/src/objective/lambdarank_obj.cc#L320-L325) serve different purposes. See [reproducibility documentation](https://xgboost.readthedocs.io/en/latest/tutorials/learning_to_rank.html#reproducible-result).

An earlier test using minstd_rand(42) and uniform_int_distribution over 0–22 produced different first four indices on Apple and GNU despite identical underlying sequences. XGBoost Ranker F0 configurations differed in rng_state and base_score. Neither the sampled pairs nor the first divergent iteration was observed. These observations suggest a possible explanation for XGBoost Ranker. The CatBoost Classifier discrepancy remains unexplained. Two-process reruns of XGBoost Ranker F0 and CatBoost Classifier F0 reproduced local Mac predictions byte for byte.

## After prediction

A follow-up check used saved predictions without fitting. Each array received keys from the verified matrix. Full keys and lengths matched across streams before comparison. No missing or extra rows, nonnumeric scores or signature mismatches were found. Any change in the ordered first five positions counts as a top-five change. The final column gives mean Mac NDCG@5 minus mean Colab NDCG@5.

| Model | Features | Top five changed | First article changed | Maximum absolute score difference | NDCG@5 difference |
|---|---|---:|---:|---:|---:|
| XGBoost Classifier | F0 | 0 | 0 | 2.98e-8 | 0 |
| XGBoost Ranker | F0 | 54,689 | 16,688 | 0.865512 | +0.002966290 |
| XGBoost Ranker | F1 | 46,819 | 10,739 | 0.420890 | +0.000084233 |
| CatBoost Classifier | F0 | 49,551 | 11,341 | 0.033965 | +0.000400537 |
| CatBoost Ranker | F1 | 0 | 0 | 1.67e-15 | 0 |

In 24,801 of the 54,689 changed XGBoost Ranker F0 lists, the same five candidates appeared in a different order. For all 336 final Mac jobs, verification rebuilds matrices from source files, recomputes boundaries, labels, order and sample signatures and checks each array against its metadata. NPY predictions contain no keys of their own. These checks detect changed inputs or files but cannot rule out a library error before prediction storage. Conclusions apply only to the configurations checked.

To repeat with two private snapshots, prepare the environment and archived engine following [section 3 of the instructions](../experiments/news-ranking/README.md), then run

```bash
"$PY" "$E/src/compare_saved.py" "$SNAPSHOT" "$COLAB_SNAPSHOT" "$DATA"
```

COLAB_SNAPSHOT must contain v3 metadata, the shared sample and the five file pairs in the table. The paper's final tables use Mac results exclusively.
