# Stage 3. Does label availability change the choice of news ranking method?

**December 11, 2026. Retain the question and strengthen the design before execution.** The supervisor's scale ranges from absent through incremental and substantial to breakthrough. The assessment is **incremental**. Published work already compares classifiers and rankers, plots performance against data size and examines pairwise reranking gains at different first-stage strengths. A narrower contribution would estimate the changing gap between two XGBoost objectives using identical complete impressions, features and candidates. No exact match emerged in the verified texts. Priority remains unproven.

## Practical decision

Should a newsroom with limited click logs sort articles by predicted click probability or learn within-impression order directly? Could more impressions change that decision? Computational constraints led Alari et al. (§§5.2, 6.2) to tune on a small sample. Full training improved classifier AUC. Whether the ranker retained its advantage at a lower budget remains unclear. The decision requires both the gaps at individual budgets and their change. Budget counts labeled impressions independently of collection time, pair count, compute cost and user history length.

## Primary sources

The middle column summarizes authors' designs and findings. The right column assesses relevance here. R numbers refer to the [review](literature-review.md).

| Source and location | Authors' comparison | Matched budget and gap change |
|---|---|---|
| R01. [Wu et al., ACL 2020](https://aclanthology.org/2020.acl-main.331.pdf#page=6), §§3.1, 5.1, Table 3 | MIND training in week five, testing in the final week, history from earlier weeks. Architectures shared a test including separate known and new user results. Training sampled negatives. | Common temporal split without multiple whole-impression budgets. History length differs from label volume. The table gives no gap change. |
| R02. [Alari et al., RecSys Challenge 2024](https://recsys.eb.dk/assets/pdf/papers/Alari.pdf#page=4), PDF pp. 4–5, Tables 1–2, §6.2 | EB-NeRD test AUC was 0.8422 for CatBoost Ranker and 0.8362 for Classifier. Table 2 varied features on small validation. In a separate classifier experiment after normalization, full train plus validation added 0.0209 official test AUC. | Closest model pair. Results lack two matched budgets for both methods. Adding validation changes training composition. The tables cannot supply the desired contrast. |
| R13. [Kannen et al., GLIMPSE, EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.723.pdf#page=9), §§4.1, 4.4, Table 3, §7 | MIND-Small train and MIND test. Pointwise training retained 5% or 10% of examples. Pairwise refinement of the first five ranks used all pairwise data. The authors expect limited additional benefit with a strong initial model. | One-pass gains computed from the table in nDCG@5 points are 30.12 − 27.48 = 2.64 versus 35.90 − 34.05 = 1.85. The difference is recoverable for this hybrid with unequal budgets only. |
| R15. [Köppel et al., Machine Learning, March 4, 2025](https://link.springer.com/article/10.1007/s10994-024-06644-6), §§4.6, 5.4, Fig. 5a–b | Synthetic and MSLR-WEB10K experiments varied training examples from 100 to one million (700,000 on MSLR), testing on 10,000 documents. The authors reported a low-volume advantage for RankNet* over RankNet, LambdaRank and ListNet. | Shared size axis for search documents. Equal test sizes cannot establish identical IDs. Several curves but no paired news classifier–ranker contrast. |
| R16. [Seetharaman et al., April 18, 2026, v2](https://arxiv.org/pdf/2603.04816v2#page=2), pp. 2–3, Table 1 | Pointwise, pairwise and listwise cross-encoders varied model size and within-epoch checkpoint. BM25 top-100 reranking used MS MARCO dev and TREC DL NDCG@10. | Related question about training methods. Different batch compositions prevent inferring equal impression budgets from step counts. The study evaluated performance prediction. |

### Closest finding since the review

[Mgbeafulike et al., October 11, 2026](https://doi.org/10.54117/ijps.v3i2.46), [PDF, §4.4, Table 8 and §6.2](https://journals.ipsintelligentsia.com/physical-science/index.php/IJPS/article/download/46/35). The authors describe fixed MIND evaluation with 100%, 10%, 5%, 3% and 1% of training interactions retained for CF, CBF, DNN and a hybrid. Table values permit calculating Precision@10 differences. In §6.2 the authors qualify their preliminary results pending final implementation and analysis of actual data. **The design is documented but the figures remain unconfirmed.** Interaction sampling need not retain complete candidate lists. Architectural comparisons cannot isolate two objectives with common features.

## Defensible conclusions

- **Empirical gap.** The cited experiments lack both objectives on multiple identical subsets of complete news impressions. **Evaluation gap.** They supply no paired interval for this change. These observations follow from the protocols and are not attributed to authors or reviewers. Avoid claims of new theory, method, dataset or a first use of LTR in news.
- Define `Δ(n) = NDCG@5_rank(n) − NDCG@5_cls(n)` and `C = Δ(100%) − mean_s Δ_s(10%)`. Count the shared full pool once. Equal gains imply `C` near zero even with a persistent advantage. A narrow interval near zero bounds the possible change. A wide one leaves the question open. Equivalence requires an independently justified margin. Inspect 30% for intermediate reversals. Positive `C` alone need not reverse the ordering.
- The four [existing features](../mind_pilot/features.py) may constrain both models equally. Identical tree settings need not provide equally good tuning. One corpus and clicks limited to displayed articles constrain generalization. Avoid attributing the difference solely to the loss or extrapolating to online CTR. Future clicks leaking into popularity would invalidate the comparison.

**Improvements in priority order**

1. Repeat with stronger text-to-history similarity features. A second feature set requires temporal checks and roughly twice as many fits. This tests robustness to a stronger signal.
2. Compare fixed settings with equal tuning trials per objective on common internal NDCG@5. Extra fits per trial test sensitivity to parameter choice.
3. Test transfer to EB-NeRD. A data adapter, temporal and candidate audit and separate grid cost more but test whether the effect is specific to MIND.

One corpus with four features gives a weak case for A*/A or Q1. For an applied paper or workshop, proceed after agreeing on at least the first robustness check and tuning rules. This evaluates design without predicting acceptance. None of these extensions ran at this stage.

## Search update on December 11, 2026

This supplements the [stage 2 log](literature-search-log.md). Screening focused on multiple methods at varying training sizes, budget units, test sets and gap estimates.

- OpenAlex full-text query `works?search` returned HTTP 429. Three Crossref queries used `works` and `query.bibliographic` with the first 12 titles per query and no date filter (36 entries before deduplication). `"news recommendation" "learning curves" pointwise pairwise` returned GLIMPSE and [Adaptive Pointwise-Pairwise, 2020](https://doi.org/10.1145/3383313.3412229) [VERIFY], whose record leaves budgets unclear. `"learning to rank" "training set size" LambdaMART classification` included Unbiased LambdaMART, apparently about bias correction. `MIND EB-NeRD data efficiency ranking objective subsampling` mostly returned sampling outside news ranking. Title screening alone cannot verify content.
- Among the first 50 [MIND citations in OpenAlex](https://api.openalex.org/works?filter=cites:W3034503922,from_publication_date:2025-12-11&sort=publication_date:desc&per_page=50&select=title,doi,publication_date), one future-dated record was excluded and 49 titles screened. The Mgbeafulike PDF was checked above. The Crossref abstract of [Benefit or Burden?, December 10, 2026](https://doi.org/10.1145/3874549) describes changing train and test construction for exposure bias. The title of [NewsReX, November 6, 2026](https://doi.org/10.1145/3799682.3840209) suggests comparison infrastructure. Both ACM PDFs returned 403. Additional budget experiments remain [VERIFY]. Dates follow OpenAlex.
- Title searches for `news recommendation`, `news recommender`, `learning to rank` and `EB-NeRD` covered [November arXiv cs.IR](https://arxiv.org/list/cs.IR/2026-11?show=2000) and [recent results](https://arxiv.org/list/cs.IR/recent) (first 50 entries for December 9–11). [Ishihara, November 19, 2026](https://arxiv.org/pdf/2611.25606), abstract and Table II, studies next-title generation and memorization rather than ordering a common list. This pass verified the PDF beyond stage 2. A paper ranking explanations was excluded because of its target. Coverage was selective.

## Indexing

The author's provisional target is a Scopus record for the article by summer 2027. Exact deadline and documentation remain unconfirmed. Ask admissions when the article must appear in Scopus, whether an EID link, database export or certificate suffices, and which reference date and metric determine the quartile. Acceptance and publication on a journal website alone do not confirm indexing.
