# Data

BEIR SciFact, as distributed by BEIR: 5,183 abstracts, 1,109 claim queries, and
relevance judgements for 809 training and 300 held-out queries.

```bash
python code/scripts/download_data.py
```

That fetches `scifact.zip`, checks its SHA-256 against the published archive, and
unpacks it here:

```
data/scifact/corpus.jsonl        one abstract per line: _id, title, text
data/scifact/queries.jsonl       one claim per line: _id, text
data/scifact/qrels/train.tsv     query-id, corpus-id, score
data/scifact/qrels/test.tsv
```

`data/` is ignored by Git apart from this file, so the corpus is never committed.
The script prints the counts above; if they differ, the wrong archive was used.

Two things worth knowing before using the qrels:

- Relevance is binary. The judgements carry no graded relevance, so nDCG is
  computed with binary gains.
- Most queries have a single relevant document (90.5% of the training queries,
  92.3% of the held-out ones). Recall@5 therefore adds almost nothing to
  nDCG@10, which is why Recall@100 is reported instead.
