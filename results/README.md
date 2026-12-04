# Results

Every number in `README.md` and in the report is read from these files. None of
them is typed by hand.

```
main_table.csv         per arm and split: nDCG@10 with its 95% interval, the delta
                       against BM25 with the interval on that delta, tied queries,
                       Recall@100, p50 and p95 latency
per_query.csv          nDCG@10 for each judged query, so the intervals can be
                       recomputed without rerunning the pipeline
candidate_recall.csv   share of relevant documents covered by the top-100 union
fusion_weights.csv     fitted coefficients of the logistic head
environment.json       settings, package versions, dataset counts
run_log.txt            console output of the run that produced the tables
PREREGISTRATION.md     what was fixed before the run, and what changed afterwards
```

Regenerate with `python code/evaluate.py`. The encoder cache stays in
`results/vectors/` and is ignored by Git; the tables above are small and are
committed, since the report and the repository grade both depend on the run being
traceable.

Latency is measured per query with the document vectors already in memory, so it
excludes the one-off encoding of the corpus. It is a single-machine CPU number,
reported as an order of magnitude rather than as a benchmark.

A second run from a fresh extraction of the repository gives the same `main_table.csv`
and an identical `per_query.csv`. The latency columns are the only difference.
