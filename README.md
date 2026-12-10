# Neither alone is enough: learned fusion of lexical and semantic retrieval for scientific claim evidence search

Given an English scientific claim, the system returns the abstracts most likely to be relevant to it. It ranks abstracts and stops there. It does not decide whether the claim is true.

Most claim-verification pipelines reach for a dense retriever first, on the assumption that a sentence encoder captures meaning that keyword matching misses. On this corpus the assumption does not hold. Swapping BM25 for a frozen MiniLM encoder moves nDCG@10 from 0.6635 down to 0.6451, well inside the noise band. Combining the two retrievers does work: a four-feature logistic regression over both score lists reaches 0.7236, about six points above BM25.

## 1. Problem

Evidence retrieval comes before claim verification. A claim can only be checked against abstracts that were found in the first place. Two retriever families are available, lexical (BM25) and dense (a pretrained sentence encoder), and the dense one is usually treated as the upgrade.

That treatment is rarely tested on the same corpus, the same queries and the same evaluation code. This repository runs that comparison, and then adds the one thing the comparison suggests: a small trained model that combines the two retrievers.

## 2. Research questions

| | Question |
| --- | --- |
| **RQ1** | Under identical settings, how do BM25 and a frozen sentence encoder compare on nDCG@10? |
| **RQ2** | Does a learned fusion of both score lists beat the better single retriever, and is the gain larger than the smallest difference this benchmark can resolve? |
| **RQ3** | Where does the gain come from? Which queries gain, and which failures remain? |

## 3. Method

Data: [BEIR SciFact](https://github.com/beir-cellar/beir/wiki/Datasets-available), 5,183 abstracts and 1,109 claim queries, with relevance judgements for 809 training queries and 300 held-out queries. Settings are fixed once and then applied unchanged to the held-out queries.

| Arm | Configuration |
| --- | --- |
| BM25 | Okapi BM25, `k1 = 0.9`, `b = 0.4`, the values BEIR uses. Lowercased tokens, English stopwords removed, no stemmer. |
| Dense | `all-MiniLM-L6-v2`, frozen. 384-dimensional mean-pooled embeddings, L2-normalised, scored by cosine similarity. Document vectors are precomputed. |

**Fusion.** The candidate set for a query is the union of the top 100 abstracts from each retriever, which covers 96.5% of the relevant abstracts on the held-out queries. Each candidate gets four features: the z-scored BM25 score, the z-scored cosine similarity, and the two normalised ranks. A class-balanced logistic regression turns them into a relevance score and the candidates are re-ranked. The model is fitted on the 809 training queries only, giving 138,788 candidate rows and 888 positives (0.64%).

**Reference without training.** Reciprocal rank fusion with `k = 60` over the same two ranked lists. It trains nothing, so it also gives a reference point that the train/test overlap cannot inflate.

## 4. Evaluation protocol

- Primary metric nDCG@10. Secondary Recall@100, plus per-query latency reported as median and p95 and measured without the one-off document encoding.
- Every difference comes with a paired bootstrap over queries (5,000 resamples) and the share of tied queries.
- With 300 queries and a per-query difference standard deviation of 0.357, the smallest detectable difference at 95% confidence is about 4.0 nDCG@10 points. Anything below that is not reported as a finding.
- The BM25 arm reproduces the published BEIR magnitude before any comparison is read: 0.6635 against 0.665. That check tests the evaluation code, not the retriever, so a failure there means the metric implementation is wrong rather than the model.

## 5. What the pipeline measures

Produced by `code/evaluate.py`. The numbers below are the contents of
`results/main_table.csv`, not a summary typed into this file. nDCG@10 on the 300
held-out queries:

| Arm | nDCG@10 | Difference vs BM25 | 95% interval | Tied queries |
| --- | --- | --- | --- | --- |
| BM25 | 0.6635 | — | — | — |
| Dense (MiniLM) | 0.6451 | −1.84 pts | [−5.9, +2.2] | 53.7% |
| RRF (`k = 60`) | 0.6897 | +2.62 pts | [+0.3, +4.9] | 70.7% |
| Learned fusion | **0.7236** | **+6.01 pts** | **[+3.7, +8.4]** | 68.3% |

BM25 lands at 0.6635 against the published 0.665, so the metric code behaves. Replacing it with the encoder moves the score 1.84 points in the wrong direction and 54% of the queries tie, which leaves nothing to report. RRF, which trains nothing, adds 2.62 points. The trained fusion adds 6.01. Its weights sit harder on the dense similarity than on the BM25 score, even though the dense arm is the weaker of the two on its own. The two signals carry different information, and only the combination can use both.

Per-query scores for every arm are in `results/per_query.csv`, the fitted
coefficients in `results/fusion_weights.csv`, and the coverage of the candidate
union in `results/candidate_recall.csv`.

## 6. Work packages

| # | Package | State |
| --- | --- | --- |
| 1 | Data: download, checksum, unpack, count | done |
| 2 | Lexical retriever (BM25) | done |
| 3 | Dense retriever, frozen, with a vector cache | done |
| 4 | Fusion head: candidates, features, fitting | done; ablations not yet run |
| 5 | Evaluation: metrics, intervals, latency, self-check | done |
| 6 | Demo: Streamlit page, three columns side by side, offline | planned |
| 7 | Write-up: two-page report, written script, figures | planned |

## 7. Repository layout

```text
README.md                     problem, method, protocol, results, limits
CONTRIBUTING.md               environment, evaluation and commit conventions

code/
  config.py                   paths and the fixed settings
  data.py                     read corpus, queries and qrels
  bm25.py                     BM25 index, k1 = 0.9, b = 0.4, no stemmer
  dense.py                    frozen encoder, mean pooling, vector cache
  fusion.py                   RRF and the four-feature logistic head
  metrics.py                  nDCG@10, Recall@100, MRR@10, paired bootstrap
  evaluate.py                 runs every arm, writes the result files
  requirements.txt            pinned versions, Python 3.12
  scripts/download_data.py    fetch and unpack SciFact
  scripts/download_model.py   fetch all-MiniLM-L6-v2

data/                         corpus, downloaded, not committed
models/                       encoder weights, downloaded, not committed
results/                      result tables, environment, protocol note
poster/                       figures for the report and the script
report/                       two-page report and written script
```

## 8. Reproduction

```bash
python code/scripts/download_data.py    # 2.8 MB archive, checked against its SHA-256
python code/scripts/download_model.py   # 91 MB of weights into models/minilm/
python code/evaluate.py                 # 110 s cold, 17 s with the vector cache
```

Python 3.12, with versions pinned in `code/requirements.txt`. The corpus and the
weights are downloaded rather than committed, and those two scripts are the only
download path: the encoder is loaded from a local directory because the runtime
downloader fails here partway through the first shard.

Most of a cold run is encoding (13 ms per abstract, once). Everything after that
is fast enough to iterate on. `--no-cache` re-encodes the corpus; without it the
vectors are reused from `results/vectors/`.

Unpacking this repository into an empty directory and running the three commands
reproduces `results/main_table.csv` exactly: every metric column matches and
`results/per_query.csv` comes out byte for byte. Only the latency columns move
between runs, which is why they are reported as an order of magnitude.

## 9. Limitations and disclosures

- The held-out split is not untouched. An earlier TF-IDF smoke test, run before any tuning, used the same 300 queries, and the fusion design was fixed after seeing that split. Intervals on those queries are exploratory, not confirmatory.
- Those 300 BEIR `test` queries are the SciFact development claims. The released SciFact test claims have no public labels, so nothing here is a submission to the official test server.
- Train and test share annotated documents: 60.4% of the held-out gold documents also occur as gold documents in the training split. That can inflate the fusion gain, which is why the untrained RRF arm is reported next to it.
- One corpus, one encoder. The results are conditional on SciFact and on one 384-dimensional model.
- The BM25 arm does not stem. It lowercases, removes stopwords and keeps `[a-z][a-z0-9]+` tokens. Several published SciFact pipelines add Snowball stemming and land around 0.676 on these queries, so part of the remaining gap is tokenisation rather than ranking.
- Small benchmark. Under 4 nDCG points, 300 queries cannot separate the methods, and the tables say so.

## 10. References

1. D. Wadden, S. Lin, K. Lo, L. L. Wang, M. van Zuylen, A. Cohan, H. Hajishirzi. "Fact or Fiction: Verifying Scientific Claims." *EMNLP 2020*, pp. 7534–7550. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.609/) · [doi:10.18653/v1/2020.emnlp-main.609](https://doi.org/10.18653/v1/2020.emnlp-main.609)
2. S. Robertson, H. Zaragoza. "The Probabilistic Relevance Framework: BM25 and Beyond." *Foundations and Trends in Information Retrieval*, 4(1–2):1–174, 2009. [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019)
3. N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. "BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models." *NeurIPS 2021 Datasets and Benchmarks Track*. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
4. N. Reimers, I. Gurevych. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." *EMNLP-IJCNLP 2019*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
5. W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, M. Zhou. "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers." *NeurIPS 2020*. [arXiv:2002.10957](https://arxiv.org/abs/2002.10957)
6. G. V. Cormack, C. L. A. Clarke, S. Buettcher. "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods." *SIGIR 2009*, pp. 758–759. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
