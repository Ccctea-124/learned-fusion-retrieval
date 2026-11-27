# Code

Three retrievers and one evaluator over the BEIR SciFact corpus.

```
scripts/download_data.py    fetch and unpack the corpus into data/
scripts/download_model.py   fetch the encoder into models/minilm/

config.py                   paths and the fixed settings
data.py                     read corpus / queries / qrels, count them
bm25.py                     BM25 index, k1 = 0.9, b = 0.4, no stemmer
dense.py                    frozen MiniLM encoder, mean pooling, vector cache
fusion.py                   RRF and the four-feature logistic head
metrics.py                  nDCG@10, Recall@100, MRR@10, paired bootstrap
evaluate.py                 runs every arm, writes results/
```

## Order

```bash
python code/scripts/download_data.py
python code/scripts/download_model.py
python code/evaluate.py
```

`evaluate.py` writes the tables quoted in the report and in `README.md`:

| file | contents |
| --- | --- |
| `results/main_table.csv` | per arm and split: nDCG@10 with interval, delta against BM25 with interval, tied queries, Recall@100, p50/p95 latency |
| `results/per_query.csv` | nDCG@10 for each judged query, so the intervals can be recomputed |
| `results/candidate_recall.csv` | share of relevant documents covered by the top-100 union |
| `results/fusion_weights.csv` | fitted coefficients |
| `results/environment.json` | settings, versions, dataset counts |

## Notes

Settings live in `config.py` and are not exposed as flags. The experiment is a
fixed comparison; a flag that changes k1 or the ranking depth would make the
published table mean something different from the committed one.

The document vectors are cached under `results/vectors/`, which Git ignores.
Delete that directory, or pass `--no-cache`, to encode the corpus again.
