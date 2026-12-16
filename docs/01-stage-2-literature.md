# Stage 2. Literature review plan

This preliminary plan predates source verification. The session lacked web search and delegation to Sol 6.1 Extra High. Current state of the art, venue quartiles and recent preprints remain unverified. The following steps assume access to primary sources.

## Research question

Find comparisons of a classifier that sorts candidates by score and a learned ranker using identical candidates, features and tests at several comparable budgets. The closest design measures how the gap changes, beyond the performance of one method. Distinguish complete impressions, individual candidates, pairs, users and window duration as budget units.

## Starting points

1. **Wu et al., ACL 2020**, *MIND: A Large-scale Dataset for News Recommendation*, [DOI](https://doi.org/10.18653/v1/2020.acl-main.331). Check §§3.1 and 5.1 and Table 3 for impression construction, splits, metric implementation and the split underlying each value. Only transfer results to the pilot or official `dev` if protocols match. [VERIFY]
2. **Alari et al., RecSys Challenge 2024**, *Exploiting Contextual Normalizations and Article Endorsement for News Recommendation*, [DOI](https://doi.org/10.1145/3687151.3687154), [PDF](https://recsys.eb.dk/assets/pdf/papers/Alari.pdf#page=4). Check Tables 1–2 and §6.2 for models, metrics, features available at display time and whether the size experiment covers both objectives. The handover suggests paired AUC/MRR results and a CatBoost classifier learning curve. Verify before citing. [VERIFY]
3. For background and citation tracing, see **Liu, Foundations and Trends in Information Retrieval, 2009**, *Learning to Rank for Information Retrieval*, [DOI](https://doi.org/10.1561/1500000016), **Burges, Microsoft Research, 2010**, *From RankNet to LambdaRank to LambdaMART*, [report](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/), and **Joachims, Swaminathan & Schnabel, WSDM 2017**, *Unbiased Learning-to-Rank with Biased Feedback*, [DOI](https://doi.org/10.1145/3018661.3018699). The first two classify objectives. The third explains why clicks need not reflect relevance. Continue searching for a direct comparison. [VERIFY]

## Search and analysis

- Search Google Scholar or Semantic Scholar, ACM DL, ACL Anthology, IEEE Xplore and arXiv. Check Scopus and WoS if available. Trace references and citations of Wu and Alari. Review preprints from the preceding 12 months and work from the last 3–5 years separately.
- Try `"news recommendation" "learning curves"`, `"news recommendation" "training data size" ranking`, `"learning to rank" "training set size" pointwise pairwise`, `"labeled impressions" ranking classification`, `"MIND" XGBoost CatBoost ranking classification`, `"EB-NeRD" CatBoost LambdaMART data size` and `"news ranking" "training data size"` (translated from Russian). If coverage is narrow, replace `training data size` with `data efficiency`, `subsampling` or `label budget`.
- Record date, database, exact query, filters, screening counts and inclusion rationale in `literature-search-log.md`. Deduplicate by DOI or paper version. Record only searches actually conducted.
- For each paper, record authors, year, venue, DOI/URL, dataset, split, candidate lists, budget unit, objectives, features, shared test conditions, metrics and values with sections or tables, gap contrasts and limitations. Cite the source and year of venue rankings or quartiles, or leave `[VERIFY]`.
- Group studies by pointwise click prediction, group-aware ranking, learning curves and data composition, and news benchmark protocols including temporal evaluation and click bias. Categories may overlap.

## Deliverable

Prepare `literature-review.md` with a taxonomy, a matrix of 15–30 verified studies where possible, the closest comparisons, verifiable performance benchmarks and reproducibility requirements. Avoid ranking values across splits or metrics. State any inability to verify the current state of the art. Limit negative findings to the documented search. Defer novelty assessment and journal selection to later stages.
