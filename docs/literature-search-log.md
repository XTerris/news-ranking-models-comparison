# Stage 2 literature search log

**Search date for all entries** December 11, 2026, Europe/Moscow. See the [review and 19-study matrix](literature-review.md) and [brief](01-stage-2-literature.md).

## Method and counting limits

A lead agent and three subagents covered LTR foundations and bias, news models and benchmarks, and budgets and recent studies. One subagent reviewed the draft. The final synthesis cross-checked bibliography, closest studies and numerical results.

Web searches used the strings below, domain filters and primary texts from ACL Anthology, IJCAI, Microsoft Research, ACM/RecSys Challenge, Springer, arXiv and author or university copies. Domain filters do not constitute native Semantic Scholar, ACM DL or IEEE Xplore searches. Scopus and Web of Science subscription access was unverified, so neither was used. Semantic Scholar and open primary platforms were searched instead of Google Scholar.

The tool provides no stable total hit count. “Screened” counts records actually examined. “Full text” requires opening the paper beyond snippets. Initial counts marked **NR** were unrecorded, left unknown and excluded from totals. A bounded repeat counted records for seven specified queries. Overlapping sources prevent adding block counts to estimate unique publications.

Recent preprints covered **December 11, 2025–December 11, 2026** and contemporary work **2022–2026**. Earlier sources cover methods and metrics. Web date filters are imperfect, so inclusion dates were checked in primary documents. The R15 publisher gives March 4, 2025 despite 2024 in the DOI.

## 1. Repeat of seven assigned queries

Web search without date or platform filters screened the first five results or all available if fewer. Previously read articles did not count as new full texts. Q07 is translated from Russian.

| ID | Query | Records screened | New full texts | Decision |
|---|---|---:|---:|---|
| Q01 | `"news recommendation" "learning curves"` | 5 | 0 | Online/reward curves and general sources. No direct impression budget experiment |
| Q02 | `"news recommendation" "training data size" ranking` | 5 | 0 | R14 Iwai, previously verified single-system curve |
| Q03 | `"learning to rank" "training set size" pointwise pairwise` | 5 | 0 | R15 Köppel and general IR, rankers outside the paired news design |
| Q04 | `"labeled impressions" ranking classification` | 3 | 0 | Three engineering or educational records, none included |
| Q05 | `"MIND" XGBoost CatBoost ranking classification` | 5 | 0 | Social/general GBDT material and documentation, no verified match |
| Q06 | `"EB-NeRD" CatBoost LambdaMART data size` | 5 | 0 | Dataset, challenge and related work, no confirmed matched-budget curve |
| Q07 | `"news ranking" "training data size"` | 5 | 0 | Irrelevant library, educational or news pages, none included |

**Bounded repeat total of 33 records and 0 new full texts.** This counts screened records only. Findings also draw on separately verified texts below.

## 2. Initial search and verification of budget studies

The initial pass also ran Q01–Q07 with counts NR. Inclusion relied on five primary texts R13–R17.

| Web source and query | Filters | Screened / opened | Outcome |
|---|---|---|---|
| Semantic Scholar `site:semanticscholar.org "Towards Minimal Necessary Data" recommender` | Domain | NR, 1 full PDF | R17 for data requirements, indirect comparison |
| arXiv `site:arxiv.org learning to rank training data size pointwise pairwise NDCG` | Domain | NR, 1 full text | R16, later pinned to v2 |
| ACL `site:aclanthology.org ranking training set size pointwise pairwise` | Domain | NR, 1 full PDF and bibliography | R13, §§2, 4.1, 4.4, Table 3, §7 |
| IEEE `site:ieeexplore.ieee.org "learning to rank" "training set size" recommendation` | Domain | NR, 0 included texts | No relevant primary source established |
| ACM `site:dl.acm.org "data requirements" recommender training data size learning curves` | Domain | NR, 0 inclusions | ACM material outside scope |
| ACM `site:dl.acm.org news recommendation "training dataset size" ranking` | Domain | NR, 0 inclusions | R14 verified via official challenge PDF separately |
| arXiv/news `site:arxiv.org/abs ("news recommendation" OR "news recommender") ("training data" OR "data size" OR scaling) after:2025-12-10 before:2026-12-12` | Domain and date | 2 records, 1 full HTML, 1 abstract | Included R16 after reading v2. Excluded arXiv:2611.25606, abstract only and different generative task |
| Semantic Scholar `site:semanticscholar.org "news recommendation" "training data size" learning-to-rank` | Domain | 1 relevant record, 1 full PDF | R17 confirmed, no direct news comparison |

Checks covered R14 official PDF §§2–4, Fig. 2 and Table 1, R15 Springer §5.4 and Fig. 5, and R16 HTML v2 §§3–6 and limitations. R14/R15 charts informed qualitative conclusions without digitization. The search found **[Generative News Recommendation Reproduces Popularity: A Memorization-Based Analysis](https://arxiv.org/abs/2611.25606)** (November 19, 2026) but excluded it pending full experimental verification.

## 3. LTR foundations and click bias

Web searches without date filters led to primary PDFs and section searches. Counts apply to query batches.

| Query batch | Material reviewed | Decision |
|---|---|---|
| `Liu 2009 Learning to Rank for Information Retrieval 10.1561/1500000016 pdf`, `Burges From RankNet to LambdaRank to LambdaMART 2010 Microsoft Research pdf`, `Joachims Swaminathan Schnabel 2017 Unbiased Learning-to-Rank with Biased Feedback 10.1145/3018661.3018699`, `RankNet A Ranking Approach to Learning 2005 Burges Shaked Renshaw Lazier Deeds Hamilton Hull` | NR, 4 texts including two Liu copies, Burges 2010 and Joachims 2017 | 3 unique studies R03–R05 after deduplication |
| `"Learning to Rank using Gradient Descent" RankNet 2005 PDF Burges Shaked Renshaw Lazier Deeds Hamilton Hull`, `"ListNet: Learning to Rank" 2007 PDF Cao Qin Liu Tsai Li SIGIR`, `"Learning to Rank Using Gradient Descent" ICML 2005 DOI RankNet` | NR, 2 texts, ICML RankNet and MSR ListNet | R06–R07, ListNet report and paper counted once |

Verified **5 distinct studies** from 6 full-text copies. Locations include R03 §§2–4, 6.1–6.2 and Tables 6.4–6.11, R04 §§1–4, R05 §§6–7, R06 §§5–6 and R07 report §§6.1–6.2. R05 varies training clicks independently of any claim about impression counts. Secondary DBLP, ResearchGate and Wikipedia entries cannot verify content. Final checks corrected the initial SIGIR assumption for ListNet to **ICML 2007**, DOI **10.1145/1273496.1273513**.

## 4. News architectures and benchmarks

Web searches without time filters led to full IJCAI, ACL and DTU texts.

| Query batch | Screened and opened | Decision |
|---|---|---|
| `NRMS A News Recommendation Model for News Articles with Multi-Head Self-Attention 2019 MIND paper pdf`, `NAML Neural News Recommendation with Attentive Multi-View Learning 2019 PDF MIND`, `LSTUR Long- and Short-term User Representation with Hierarchical Bias 2019 PDF MIND`, `EB-NeRD dataset 2024 paper evaluation split PDF` | 8 relevant records, 4 distinct full texts | R08–R10, R12. Bibliography checked independently of query wording |
| `"EB-NeRD: A Large-Scale Dataset for News Recommendation" RecSys 2024 pdf`, `UNBERT news recommendation MIND SIGIR 2021 paper pdf`, `NAML MIND-small train validation test 2019 Table 2`, `NRMS MIND-small 2019 MIND dataset Table 2` | 8 records, DTU EB-NeRD and IJCAI UNBERT read, early MSN papers rechecked | Added R11 and corrected UNBERT venue to IJCAI |
| `NeurIPS 2023 Revisiting Offline Evaluation for Implicit Recommendation paper authors pdf`, `"Revisiting Offline Evaluation for Implicit Recommendation" NeurIPS 2023` | 6 records, official NeurIPS context and ACM DOI attempt | Title/venue unverified. Related RecSys 2019 DOI 10.1145/3298689.3347069 excluded without ACM full text |

**5 distinct studies included.** Rechecking corrected LSTUR to ACL 2019. R08/R09/R10 use historical MSN periods outside official MIND. R11 calls a subset of large “small.” Its 199,998/50,002/100,000 impressions in Table 1 require ID verification before comparison with the pilot release. EB-NeRD counts follow R12 where team descriptions differ.

## 5. Required sources, tools and citations

The lead agent opened R01 MIND and R02 Alari via the supplied URLs, plus R18 XGBoost and R19 on cumulated gain, for **4 included studies**. The official MIND site, scorer `evaluate.py`, arXiv records and author pages served as supporting sources only.

Initial targeted web queries used no date filter unless specified. Initial record counts were NR.

| Query | Verification or decision |
|---|---|
| `"news recommendation" "pointwise" "pairwise" "training" "data"` | Led to R13 and its official ACL PDF |
| `"news recommendation" "learning curves" Alari` | R02 PDF rechecked, no curves for both objectives |
| `site:ieeexplore.ieee.org "news recommendation" "data efficiency"` | No direct match established. No native IEEE search claimed |
| `site:aclanthology.org "MIND" "training data" "sampling"` | Verified R13. Excluded unrelated psychotherapy Mind-Data |
| `Järvelin Kekäläinen 2002 Cumulated gain-based evaluation IR techniques pdf` | R19 DOI and authors checked via university record, content via PDF |
| `"MIND: A Large-scale Dataset for News Recommendation" "learning" "2026"` | Targeted follow-up without exhaustive citation coverage |
| `"Exploiting Contextual Normalizations and Article Endorsement" citations` | Deduplicated R02 copies and metadata |
| `"MIND: A Large-scale Dataset for News Recommendation" "learning curves"` | Omitted unverified related and irrelevant results |
| `"Exploiting Contextual Normalizations and Article Endorsement" -site:dl.acm.org -site:recsys.eb.dk` | University copies of R02 counted once |
| `"MIND" "classifier" "ranker" "learning curves"` | First 5 screened, 0 full texts. Excluded negation parsing, generic ML/patent, partial parsing, textbook and aggregator |
| `"Learning to Rank: From Pairwise Approach to Listwise Approach" "1277763"` | 0 results. Removed unverified SIGIR DOI from draft |
| `"Cao" "Listwise Approach" "10.1145"`, `"Learning to rank" "129–136" 2007 DOI` | Checked 2 records in ML Anthology and DBLP. Confirmed R07 as ICML 2007 with DOI 10.1145/1273496.1273513 |

Checks covered R01 §§3.1, 5.1 and Table 3, R02 §§4.1.4, 5, 6.2 and Tables 1–2. Tables were also viewed as PDF pages. R18 §6 and Yahoo LTRC Table 4 and R19 §§2–3 were read. The lead agent rechecked R16 title, v2 and batch differences.

### Tracing references and citations of Wu and Alari

- **Wu references.** R01 references and model discussion led to full texts of NAML, NRMS and LSTUR (R08–R10). This was selective tracing.
- **Alari references.** Reference [4] led to **[Learning to Rank with Nonsmooth Cost Functions](https://proceedings.neurips.cc/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html)**, Burges, Ragno and Le, NIPS 2006. Only bibliography and abstract were checked, so the matrix excludes it. R04 provides a later full methodological account. The bibliography was not treated as a corpus of verified papers.
- **Papers citing Wu.** R13 cites MIND (ACL PDF, p. 12). Its experimental protocol was read. The first 5 records for `site:semanticscholar.org/paper "MIND: A Large-scale Dataset for News Recommendation"` yielded 0 new full texts and mostly related work or reviews.
- **Papers citing Alari.** `site:semanticscholar.org "Exploiting Contextual Normalizations and Article Endorsement"` returned no independently verified citing record. The first 5 results for `"Exploiting Contextual Normalizations and Article Endorsement" "2025" citations` yielded 1 additional primary PDF, **[From Sequences to Profiles](https://doi.org/10.1145/3758126.3758133)**. It cites R02 but addresses universal behavioral profiles for RecSys Challenge 2025 and was excluded. Searching R12 for `Alari` returned no match. R12 remains unconfirmed as a citation of R02.

These limited searches traced citations in both directions. No complete citation lists were exported from Google Scholar, Semantic Scholar, Scopus or WoS. The negative finding cannot extend to the entire citation graph.

### Access limitations

- ACM DOI requests for R02, R07 and R19 failed in the web tool. Alternatives were the official challenge PDF, MSR report/ML Anthology and university copy respectively. Tool failures cannot establish universal unavailability.
- `https://dl.acm.org/doi/10.1145/3298689.3347069` failed to open. No substantive conclusions followed.
- No native searches of subscription Scopus/WoS or IEEE Xplore are claimed. Alternatives and domain queries appear above.
- The [MIND leaderboard](https://msnews.github.io/#leaderboard) was read. Reproducible current SOTA remains unknown. Rankings and quartiles **[VERIFY]**. No ranking year was assumed.

## Deduplication and final selection

**19 distinct studies** comprise 5 LTR, 5 news, 5 budget and 4 core papers. DOI was the primary key, with authors, title, year and version ID as fallback. XGBoost preprint and article, ListNet report and ICML paper, and Köppel conference and journal versions each count once. PDF mirrors add no papers.

Inclusion covered objective taxonomy, verified news protocols, primary objective comparisons, data volume, metrics and bias. Exclusions covered snippets or unread texts, aggregator SOTA claims, unrelated tasks without relevant methods, incorrect bibliography and unverified experimental claims. The matrix and study notes identify each contribution.

**No exact match was found within the documented search.** Novelty and journal selection remain open.
