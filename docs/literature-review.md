# Stage 2. Literature review of classification, ranking and training set size

Search and verification date **December 11, 2026**, Europe/Moscow. This targeted review examined the original full texts of **19 distinct studies** for experiment design. See the [original brief](01-stage-2-literature.md) and [search log](literature-search-log.md). Coverage is selective.

## Research question and search findings

How does the performance gap between sorting by predicted click probability and learned ranking change as more training data become available? A direct comparison requires shared features, candidates, held-out evaluation and multiple budgets defined identically for both models.

**The documented search found no exact match using multiple equal budgets of complete news impressions.** The closest papers compare news objectives, measure pairwise reranking gains with a weaker pointwise model, vary training size for one news model or compare objectives and size in search ranking. This finding describes the evidence available and leaves novelty open.

The local [pilot](../results/mind-small-10pct/README.md) checks pipeline reproducibility at 10% only. One point cannot establish budget dependence.

## Taxonomy and units of comparison

**Pointwise** losses evaluate individual candidate labels, for example binary log loss, and predictions determine order. **Pairwise** training uses preferences within groups. **Listwise** methods learn from lists or distributions over lists. The training structure determines the category ([Liu, §§2–4](https://doi.org/10.1561/1500000016)). A single scalar prediction therefore cannot establish that a neural click scorer using softmax across positive and negative candidates is an independent binary classifier.

LambdaMART relates pairwise gradients to ranking metric changes ([Burges, 2010](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf)). In this implementation `rank:ndcg` uses impression groups and pair construction. Setting `eval_metric=ndcg@5` alone does not restrict optimization to the first five ranks. See the [pilot configuration](../config/pilot.json).

Budget units differ across studies.

| Unit | What increases | Relationship to complete impressions |
|---|---|---|
| Impression | Entire candidate list and labels | Experimental unit here. List lengths vary |
| Candidate / row | Training examples | Row sampling may split groups and change click balance |
| Pair | Comparisons | One impression can produce many dependent pairs |
| Click | Positive events | Non-clicks and exposures may follow other rules |
| User | Distinct histories | Changes user mix and frequency of repeated impressions |
| Time window | Available history | Changes volume, recency, catalog and distribution together |
| Steps / exposure / FLOPs | Data reuse and computation | Repetition adds no unique impressions |

Report impressions, candidates, clicks, users, generated pairs and computational costs separately. Matching observation counts and matching training time answer different questions.

## Evidence matrix

**P** denotes pointwise click or relevance prediction, **G** group-aware learning and within-list comparisons, **D** training size or composition and **E** benchmarks, evaluation and biases. Categories indicate relevance only. A contrast is the change in the gap between approaches across budgets.

| ID | Study | Groups | Data or budget axis | Comparison | Matched news impression contrast |
|---|---|---|---|---|---|
| [R01](#r01) | Wu et al., MIND, 2020 | E | Fixed protocol | News architectures on a common test | No |
| [R02](#r02) | Alari et al., 2024 | P G D E | Small → full for one model | Separate classifier/ranker and size comparisons | No |
| [R03](#r03) | Liu, 2009 | P G E | LETOR folds | Taxonomy and benchmarks | No |
| [R04](#r04) | Burges, 2010 | G | None | RankNet → LambdaRank → LambdaMART | No, methods report |
| [R05](#r05) | Joachims et al., 2017 | G D E | Training clicks | Propensity-aware and naive SVM-Rank | No, two rankers |
| [R06](#r06) | Burges et al., RankNet, 2005 | G D | Toy examples and fixed search split | Pairwise training | No |
| [R07](#r07) | Cao et al., ListNet, 2007 | G | Fixed collections/folds | Pairwise and listwise | No |
| [R08](#r08) | Wu et al., NAML, 2019 | G E | Fixed MSN logs | Text and user representations | No |
| [R09](#r09) | Wu et al., NRMS, 2019 | G E | Fixed MSN logs | Self-attention and baselines | No |
| [R10](#r10) | An et al., LSTUR, 2019 | G E | Fixed MSN logs | Long- and short-term interests | No |
| [R11](#r11) | Zhang et al., UNBERT, 2021 | G E | Small/large benchmark | BERT matching and baselines | No |
| [R12](#r12) | Kruse et al., EB-NeRD, 2024 | E | Dataset and challenge splits | Protocol and team solutions | No |
| [R13](#r13) | Kannen et al., GLIMPSE, 2024 | P G D E | Pointwise 5%/10%, full pairwise data | Pairwise reranking gains | No, unequal budgets |
| [R14](#r14) | Iwai et al., 2024 | D E | Candidate rows | Size for one GBDT system | No |
| [R15](#r15) | Köppel et al., 2025 | G D | Training instances | RankNet family and ListNet | No, different domain and objectives |
| [R16](#r16) | Seetharaman et al., 2026 | P G D E | Exposure and model size | BCE, RankNet, ListNet | Different domain and budget axis |
| [R17](#r17) | Larson et al., 2017 | D E | Available interactions | Recommender data requirements | No |
| [R18](#r18) | Chen & Guestrin, XGBoost, 2016 | P G D | Dataset sizes and scaling | Boosting systems | No |
| [R19](#r19) | Järvelin & Kekäläinen, 2002 | E | No training budget | Cumulated gain metrics | No |

DOI, arXiv and author copies count once. R07 uses the technical report as the full conference text. R18 combines the paper and preprint. **All conference rankings and journal quartiles remain [VERIFY]** because rating sources and years were not established.

## Study notes and primary sources

<a id="r01"></a>
### R01. MIND: A Large-scale Dataset for News Recommendation

Fangzhao Wu, Ying Qiao, Jiun-Hung Chen, Chuhan Wu, Tao Qi, Jianxun Lian, Danyang Liu, Xing Xie, Jianfeng Gao, Winnie Wu, Ming Zhou. **ACL 2020**, 3597–3606. [DOI and bibliography](https://doi.org/10.18653/v1/2020.acl-main.331), [PDF](https://aclanthology.org/2020.acl-main.331.pdf).

§3.1 defines impressions with displayed articles, binary clicks and prior history. Weeks 5 and 6 supply training and test data, with the last day of week 5 for validation. Empty histories were excluded. §5.1 trained on half the users and tested on all, mainly using titles, negative sampling, validation tuning and 10 runs. Architectures and representations differed on a common test. Table 3 gives AUC, MRR and nDCG@5/10 without a budget curve. The pilot uses a different train-only holdout.

<a id="r02"></a>
### R02. Exploiting Contextual Normalizations and Article Endorsement for News Recommendation

Andrea Alari, Lorenzo Campana, Federico Giuseppe Ciliberto, Saverio Maggese, Carlo Sgaravatti, Francesco Zanella, Andrea Pisani, Maurizio Ferrari Dacrema. **ACM RecSys Challenge 2024**, 17–21. [DOI](https://doi.org/10.1145/3687151.3687154), [official PDF](https://recsys.eb.dk/assets/pdf/papers/Alari.pdf).

§§3–5 cover EB-NeRD in-view candidates, history, context and content, CatBoost logloss/YetiRank and LightGBM logloss/LambdaRank. Table 1 uses a common official test. Feature and setting parity remains unverified. §§4.1.4 and 6.2 and Table 2 cover future features and small validation with and without them. Only CatBoostClassifier varied from small to full. No matched complete-impression budgets.

<a id="r03"></a>
### R03. Learning to Rank for Information Retrieval

Tie-Yan Liu. **Foundations and Trends in Information Retrieval 3(3), 2009**, 225–331. [DOI](https://doi.org/10.1561/1500000016), [publisher text](https://www.nowpublishers.com/article/DownloadSummary/INR-016).

§§2–4 review pointwise, pairwise and listwise methods. §6 uses LETOR query groups, predefined features, relevance judgments and shared five-fold 3/1/1 train/validation/test splits. Tables 6.5–6.11 compare regression, Ranking SVM/RankBoost/FRank and ListNet/AdaRank/SVM-map using P@k, MAP and NDCG@k. Algorithms and settings vary. No news impressions or varying training fractions. This supports a taxonomy without establishing a universal ordering of objectives.

<a id="r04"></a>
### R04. From RankNet to LambdaRank to LambdaMART: An Overview

Christopher J. C. Burges. **Microsoft Research, MSR-TR-2010-82, 2010**. [report page](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/), [PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf).

§§1–4 describe documents and query-document features grouped by query, pairwise losses, lambda gradients and trees. This methods report provides no new dataset, split, common test, metric tables or budget curve. It explains ranking objectives without measuring data efficiency or an advantage over classification.

<a id="r05"></a>
### R05. Unbiased Learning-to-Rank with Biased Feedback

Thorsten Joachims, Adith Swaminathan, Tobias Schnabel. **WSDM 2017**, 781–789. [DOI](https://doi.org/10.1145/3018661.3018699), [author PDF](https://www.cs.cornell.edu/people/tj/publications/joachims_etal_17a.pdf).

§7.1 uses Yahoo LTR Challenge set 1, original splits, query-document features and binarized judgments. A production ranker and examination model simulate clicks. §7.2, Fig. 1 plots mean rank of relevant documents against training clicks on a common relevance test for Propensity SVM-Rank, naive SVM-Rank and a full-information reference. §7.3 includes a separate real-log study. The budget counts clicks and compares rankers. Simulated bias cannot establish its magnitude on MIND.

<a id="r06"></a>
### R06. Learning to Rank using Gradient Descent

Chris Burges, Tal Shaked, Erin Renshaw, Ari Lazier, Matt Deeds, Nicole Hamilton, Greg Hullender. **ICML 2005**, 89–96. [DOI](https://doi.org/10.1145/1102351.1102363), [PDF proceedings](https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf).

RankNet learns pairwise from query-document features. §6 uses private search data with 17,004 queries, up to 1,000 documents per query, 569 features and manual judgments. Queries were split randomly into 2/3 training, 1/6 validation and 1/6 test. RankNet variants shared a test with NDCG@15 (§6.1) and validation-based epoch selection. §5 varies toy example counts without matched standalone classifier and ranker curves. Private search data and manual judgments limit transfer to news clicks.

<a id="r07"></a>
### R07. Learning to Rank: From Pairwise Approach to Listwise Approach

Zhe Cao, Tao Qin, Tie-Yan Liu, Ming-Feng Tsai, Hang Li. **ICML 2007**, 129–136. [DOI](https://doi.org/10.1145/1273496.1273513), [ML Anthology record](https://mlanthology.org/icml/2007/cao2007icml-learning/), [full report MSR-TR-2007-40](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf).

ListNet uses a list distribution and compares with RankNet/RankSVM/RankBoost on query-document features. Report §§6.1–6.2 use five-fold 3/1/1 splits for TREC Web 2003 and OHSUMED, and random thirds for CSearch training, validation and testing. Models shared tests within collections. RankSVM omitted CSearch. Table 1 reports MAP and NDCG at fixed size. Expert judgments on query-document pairs differ from clicks on impressions. Temporal evaluation is unspecified.

<a id="r08"></a>
### R08. Neural News Recommendation with Attentive Multi-View Learning

Chuhan Wu, Fangzhao Wu, Mingxiao An, Jianqiang Huang, Yongfeng Huang, Xing Xie. **IJCAI 2019**, 3863–3869. [DOI](https://doi.org/10.24963/ijcai.2019/536), [PDF](https://www.ijcai.org/proceedings/2019/0536.pdf).

NAML used private MSN logs from December 13, 2018 to January 12, 2019, testing on the last week and validating on a random 10% of earlier training data (§4.1). Multi-view attention combined titles, bodies, categories and history. Training paired a clicked article with K=4 unclicked articles from the impression (§3.3). Tables 1–2 report common baseline tests, AUC/MRR/nDCG@5/10 and 10 runs. The budget was fixed. These logs differ from official MIND and architectural and feature changes confound objective effects.

<a id="r09"></a>
### R09. Neural News Recommendation with Multi-Head Self-Attention

Chuhan Wu, Fangzhao Wu, Suyu Ge, Tao Qi, Yongfeng Huang, Xing Xie. **EMNLP-IJCNLP 2019**, 6389–6394. [DOI](https://doi.org/10.18653/v1/D19-1671), [PDF](https://aclanthology.org/D19-1671.pdf).

NRMS used private MSN logs from December 13, 2018 to January 12, 2019. The last week supplied testing and a random 10% of the remainder supplied validation (§3.1). Self-attention encoded titles and prior history. Softmax covered a click and K=4 non-clicks from the impression (§2.3). Table 2 reports shared-test AUC/MRR/nDCG@5/10 averaged over 10 runs. No official MIND data, independent binary log loss or impression fraction curve.

<a id="r10"></a>
### R10. Neural News Recommendation with Long- and Short-term User Representations

Mingxiao An, Fangzhao Wu, Chuhan Wu, Kun Zhang, Zheng Liu, Xing Xie. **ACL 2019**, 336–345. [DOI](https://doi.org/10.18653/v1/P19-1033), [PDF](https://aclanthology.org/P19-1033.pdf).

LSTUR used private MSN logs from December 23, 2018 to January 19, 2019, three training weeks, the final test week, random 10% training validation and seven days of prior history (§4.1). Features included titles and categories, a GRU for short-term interest and user ID embeddings for long-term interest. Softmax included K=4 unclicked articles per impression (§3.3). Tables 1–2 report shared baseline tests, AUC/MRR/nDCG and 10 runs. The fixed-budget comparison varies representations on a different MSN period with ID features.

<a id="r11"></a>
### R11. UNBERT: User-News Matching BERT for News Recommendation

Qi Zhang, Jingjie Li, Qinglin Jia, Chuyuan Wang, Jieming Zhu, Zhaowei Wang, Xiuqiang He. **IJCAI 2021**, 3356–3362. [DOI](https://doi.org/10.24963/ijcai.2021/462), [PDF](https://www.ijcai.org/proceedings/2021/0462.pdf).

§4, Tables 1–3 cover MIND large and the authors' small variant. Check IDs before equating it with the pilot release. BERT matches titles and history at word and article levels. Baselines share the title-only corpus but differ in representation. Negative sampling ratio 4, dev tuning and a shared benchmark test yield impression-averaged AUC/MRR/nDCG@5/10. No impression budget or objective contrast variation. Neither dev nor these values informed pilot tuning.

<a id="r12"></a>
### R12. EB-NeRD: a large-scale dataset for news recommendation

Johannes Kruse, Kasper Lindskow, Saikishore Kalloori, Marco Polignano, Claudio Pomo, Abhishek Srivastava, Anshuk Uppal, Michael Riis Andersen, Jes Frellsen. **ACM RecSys Challenge 2024**. [DOI](https://doi.org/10.1145/3687151.3687152), [DTU full text](https://backend.orbit.dtu.dk/ws/portalfiles/portal/380286489/3687151.3687152.pdf).

§2.3.1 describes Danish publisher Ekstra Bladet. Each train/validation/test split has seven days of impression logs and 21 days of preceding history, with in-view articles, metadata, texts and user context. Table 2 reports 37,966,985 impressions, 1,103,602 users and 125,541 articles. §3 covers challenge systems and beyond-accuracy evaluation. AUC determined competition performance. Teams shared evaluation but could vary features and preprocessing. The protocol uses a fixed budget without a controlled head-to-head comparison.

<a id="r13"></a>
### R13. Efficient Pointwise-Pairwise Learning-to-Rank for News Recommendation

Nithish Kannen, Yao Ma, Gerrit J. J. Van Den Burg, Jean Baptiste Faddoul. **Findings of EMNLP 2024**, 12403–12418. [DOI](https://doi.org/10.18653/v1/2024.findings-emnlp.723), [PDF](https://aclanthology.org/2024.findings-emnlp.723.pdf).

GLIMPSE used MIND-Small training, a shared MIND test, history, texts and multitask Flan-T5 (§§2, 4.1). Right-to-left pairwise passes refined pointwise order. §4.4, Table 3 reports unequal pointwise and pairwise budgets (below). Complete impression retention is unclear. AUC/MRR/nDCG@5/10 evaluate hybrid inference. The design lacks independently trained models with matched supervision. §7 qualifies expected gains.

<a id="r14"></a>
### R14. Harnessing Temporal Dynamics and Content: An Ensemble of Gradient Boosting Machines for News Recommendation

Tomomu Iwai, Akihiro Tomita, Tomoyuki Arai, Hiroki Ogawa, Takuma Saito. **ACM RecSys Challenge 2024**. [DOI](https://doi.org/10.1145/3687151.3687159), [official PDF](https://recsys.eb.dk/recsys-eb-dk/assets/pdf/papers/Iwai.pdf).

§§2–4 cover EB-NeRD challenge splits, in-view candidates and LightGBM with temporal, textual and history features. §3.2 trains an ensemble on random table partitions. §4.4, Fig. 2 plots AUC against **candidate rows** without an objective contrast or confirmed whole-impression sampling. Gains slow after roughly 10 million rows. Coordinates were not digitized. Table 1 examines removal of future in-view features. One system and challenge-specific rules limit transfer.

<a id="r15"></a>
### R15. Pairwise learning to rank by neural networks revisited: reconstruction, theoretical analysis and practical performance

Marius Köppel, Alexander Segner, Martin Wagener, Lukas Pensel, Andreas Karwath, Stefan Kramer. **Machine Learning 114, article 112, 2025**, published March 4. [DOI / full text](https://doi.org/10.1007/s10994-024-06644-6).

§§4–5 cover RankNet*, RankNet, LambdaRank and ListNet on synthetic data and MSLR-WEB10K/MQ2007/MQ2008 query-document features. MSLR uses predefined folds and shared testing. §5.4, Fig. 5 varies training instances with NDCG@10 for MSLR and NDCG@20 for synthetic data. Curves were interpreted qualitatively without extracting exact values. No standalone binary news classifier. Documents, pairs and synthetic volume differ from impressions. The prior conference version counts once.

<a id="r16"></a>
### R16. Scaling Laws for Cross-Encoder Reranking

Rahul Seetharaman, Aman Bansal, Hamed Zamani, Kaustubh Dhole. **arXiv:2603.04816v2, 2026**, preprint v1 on March 5, v2 on April 18. [Version v2](https://arxiv.org/abs/2603.04816v2), [full text](https://arxiv.org/html/2603.04816v2).

§§3–6 compare pointwise BCE, pairwise RankNet and listwise ListNet search cross-encoders on MS MARCO. Model size and exposure vary. Evaluation uses shared BM25 top-100 candidates on MSMARCO-dev and TREC DL, including NDCG@10. §5 uses pointwise batches of 128 and pair/list batches of 16 queries with 1 positive and 10 negatives over one epoch. Learned representations, batches and exposure differ. These budgets cannot establish equal unique impressions. The preprint addresses objective scaling in search without establishing current SOTA or the XGBoost/MIND relationship.

<a id="r17"></a>
### R17. Towards Minimal Necessary Data: The Case for Analyzing Training Data Requirements of Recommender Algorithms

Martha Larson, Alessandro Zito, Babak Loni, Paolo Cremonesi. **FATREC 2017**, RecSys workshop. [DOI](https://doi.org/10.18122/B2VX12), [full text](https://pdfs.semanticscholar.org/72ae/9267e1058c8c16dcd30d2c794166d3dbd27c.pdf).

§§4–5 train latent-factor models on MovieLens 10M, Netflix and Amazon interactions. §4.3 uses 11 temporal segments, sliding-window CV, a final test segment and seven preceding training lengths. §5.3 evaluates BPR via recall/MRR on a held-out positive and 1,000 sampled negatives, unlike displayed lists. Rating models use RMSE separately. Within-experiment evaluation is shared but lacks a matched binary classifier and grouped ranker on news features. Temporal truncation changes size and recency together.

<a id="r18"></a>
### R18. XGBoost: A Scalable Tree Boosting System

Tianqi Chen, Carlos Guestrin. **KDD 2016**, 785–794. [DOI](https://doi.org/10.1145/2939672.2939785), [arXiv v3 / PDF](https://arxiv.org/pdf/1603.02754v3).

§6.2 uses random Allstate/Higgs splits, official Yahoo LTRC query groups with predefined features and Criteo CTR with temporal statistics. The system supports classification and ranking. Table 4 compares XGBoost with pGBRT on shared Yahoo test NDCG@10. Dataset scaling uses examples or rows. The paper motivates the tool while configuration files specify the modern parameters separately.

<a id="r19"></a>
### R19. Cumulated Gain-based Evaluation of IR Techniques

Kalervo Järvelin, Jaana Kekäläinen. **ACM Transactions on Information Systems 20(4), 2002**, 422–446. [DOI](https://doi.org/10.1145/582415.582418), [university archive copy](https://www.fi.muni.cz/~xkohout7/Research/clanky_cizi/evaluation/p422-jarvelin.pdf).

§2 defines cumulated gain, discounting and normalization by ideal order. §3 compares TREC-7 retrieval runs on 20 queries with graded relevance 0–3 using CG, DCG and normalized variants. The same judged documents support evaluation without learned features, a training split or budget. Historical discounting differs from some modern NDCG implementations. The pilot's explicit formula and executable checks define its metric.

## Coverage of the closest studies

| Study | Classification and ranking | Multiple sizes | Equal budgets | Shared features and candidates | Gap change |
|---|---|---|---|---|---|
| R02 Alari | Yes | One objective | Unclear | See notes | No |
| R13 GLIMPSE | Hybrid | Yes | No | Shared test | Refinement gain |
| R14 Iwai | One LightGBM system | Yes, rows | No pairing | Within one system | No |
| R15 Köppel | Several rankers | Yes | Different objectives | Search features / synthetic | No classifier vs. ranker |
| R16 Seetharaman | BCE / RankNet / ListNet | Exposure and model scale | Different axis and batches | Shared test, objective-specific training | Objective scaling in another domain |

R02 and R13 cannot attribute published differences solely to the loss at a fixed budget. The next design must check this condition.

The proposed experiment defines `Δ(b) = NDCG@5_rank(b) − NDCG@5_cls(b)` on a common holdout and estimates `Δ(b₂) − Δ(b₁)` with repeated training subset selection. This is a project proposal beyond the completed pilot and the individual papers.

## Verifiable performance benchmarks

These **different** published protocols provide context only. Avoid ranking them or using them as pilot targets. Values retain the original scale, including percentage points in the MIND and GLIMPSE tables.

| Source and split | Model or condition | Published metric | Location |
|---|---|---|---|
| MIND, original paper test, Overall | NRMS | nDCG@5 **35.94**, AUC **67.76** | R01, §5.1, Table 3 |
| EB-NeRD, official test | CatBoost Ranker / Classifier | AUC **0.8422 / 0.8362**, MRR **0.6522 / 0.6401** | R02, Table 1 |
| MIND test, pointwise 5%, pairwise full | GLIMPSE pointwise inference / +1 RTL pair pass / +2 passes | nDCG@5 **27.48 / 30.12 / 30.52** | R13, §4.4, Table 3 |
| MIND test, pointwise 10%, pairwise full | GLIMPSE pointwise inference / +1 RTL pair pass | nDCG@5 **34.05 / 35.90** | R13, §4.4, Table 3 |

R13 compares multitask inference modes. Subtracting the values in Table 3 gives **2.64** and **1.85 percentage points of nDCG@5** after one pass. Budgets differ. Metrics are not interchangeable.

The **train-only** pilot used the November 14, 2019 holdout, four simple features and 12,669 training impressions. Recorded NDCG@5 values were **0.247779141316** and **0.250704931493**, `rank − cls = +0.002925790177` ([pilot report](../results/mind-small-10pct/README.md)). The run tested neither significance nor budget dependence. Official dev played no part in training, tuning or evaluation regardless of protocols reviewed.

**Current SOTA remains unverified.** The [official MIND leaderboard](https://msnews.github.io/#leaderboard) alone cannot establish reproducible team protocols or comparability with this holdout. No listed study is designated the current best method.

## Metrics and reproducibility requirements

The [official MIND scorer](https://github.com/msnews/MIND/blob/master/evaluate.py) averages within-impression NDCG. Gain `2^y−1` equals `y` for binary labels and discount is `log2(rank+1)`. Its `mrr_score` averages reciprocal ranks of **all clicks** within an impression, which may differ from the first click's reciprocal rank. Specify ties and empty or ineligible groups explicitly. R01 names the metrics. Check exact implementation against versioned code.

Requirements for the next experiment

1. **Freeze observations.** Record archive and SHA-256, parser, whole-impression exclusions, shared late holdout and disjoint impression IDs. Distinguish the release archive from authors' small subsets.
2. **Define the budget unit.** Use eligible complete impressions after validation/context separation. Save ID lists, rounding, daily strata, seeds and actual fraction. Prespecify nested samples for future curves. The completed pilot had one budget.
3. **Share features.** Build one table before sampling. Exclude labels, original positions and raw IDs from X. Test context, vocabularies and future-event invariance separately. Shared evaluation candidates do not guarantee identical training features.
4. **Separate objectives and resources.** Save tree parameters, CPU/thread counts, versions and pair construction. Equal tree counts need not equalize compute. Report performance by volume alongside time/RSS.
5. **Pair evaluations.** Require shared `(impression_id, news_id)` keys, finite scores, identical labels, one label-independent SHA-256 tie key and macro NDCG@5 over impressions. Test one click ranked first → 1 and second → `1/log2(3)`.
6. **Distinguish repeat types.** Identical seeds and data test technical repeatability. Different prespecified samples and seeds measure variability. One deterministic repeat cannot establish `Δ(b₂)−Δ(b₁)`.
7. **Report uncertainty.** Keep per-impression results local. Share resampled groups across models for intervals. Justify resampling units and interpretation limits before evaluation given user and temporal dependencies.
8. **Publish verifiable artifacts.** Include commands, commit, configurations, aggregate audit and sample IDs. Keep raw logs, personal histories and candidate artifacts outside public Git. Never choose budgets or parameters using final test results.

A click is a behavioral response under specific exposure. R05 motivates accounting for position and exposure bias. Without propensities, click scores cannot be assumed to represent unbiased true relevance.

## Scope of this stage

The [log](literature-search-log.md) documents primary texts, queries, platforms, access limits and deduplication. Separate checks covered preprints from **December 11, 2025 through December 11, 2026** and recent work from **2022–2026**. Earlier papers supply taxonomy, metrics and protocols. Targeted searches and citation tracing cannot ensure exhaustive Scopus/WoS or citation coverage.

This stage maps verified studies and experimental requirements. Novelty assessment, journal selection, new tuning and additional training budgets remain for later stages.
