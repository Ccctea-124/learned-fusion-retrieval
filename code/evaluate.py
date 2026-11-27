"""Run every arm on the SciFact splits and write the result files.

    python code/evaluate.py

Writes to results/:
    main_table.csv        one row per arm per split, with intervals
    per_query.csv         per-query nDCG@10 for every arm
    candidate_recall.csv  how much of the relevant set the candidate union covers
    fusion_weights.csv    learned coefficients
    run_log.txt           the same information as the console output, plus timings
    environment.json      interpreter, package versions and dataset counts

Nothing is typed by hand: every number in the report is read back from these files.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

import bm25
import config
import data as dataset
import dense
import fusion
import metrics

ARMS = ("bm25", "dense", "rrf", "fusion")


def ranks_of(scores):
    """Rank position of every document for one query, 0 = best."""
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[np.argsort(-scores)] = np.arange(len(scores))
    return ranks


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - start) * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None, help="directory holding scifact/")
    parser.add_argument("--model-dir", default=None, help="local MiniLM directory")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-cache", action="store_true", help="re-encode documents")
    args = parser.parse_args()

    if args.results_dir:
        config.RESULTS_DIR = Path(args.results_dir)
    if args.cache_dir:
        config.CACHE_DIR = Path(args.cache_dir)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    started = time.time()
    doc_ids, texts, qtext, qrels = dataset.load(args.data_dir)
    shape = dataset.describe(doc_ids, qtext, qrels)

    print("dataset")
    print("  documents %d, queries %d" % (shape["documents"], shape["queries"]))
    for split in ("train", "test"):
        s = shape[split]
        print(
            "  %-5s %d judged queries, %d relevant pairs, median %.0f per query, "
            "%.1f%% have exactly one"
            % (
                split,
                s["queries_with_judgements"],
                s["relevant_pairs"],
                s["median_relevant_per_query"],
                100 * s["share_with_one_relevant"],
            )
        )

    # ---- lexical -------------------------------------------------------
    index = bm25.build(texts)

    # ---- dense ---------------------------------------------------------
    encoder = dense.Encoder(args.model_dir)
    if args.no_cache and config.CACHE_DIR.exists():
        for stale in config.CACHE_DIR.glob("*.npz"):
            stale.unlink()
    doc_vectors = dense.encode_documents(encoder, texts, config.CACHE_DIR)

    queries = list(qtext)
    query_pos = {q: i for i, q in enumerate(queries)}
    start = time.perf_counter()
    query_vectors = encoder.encode([qtext[q] for q in queries])
    print("dense: encoded %d queries in %.1fs" % (len(queries), time.perf_counter() - start))

    # ---- score matrices, computed once --------------------------------
    start = time.perf_counter()
    scores_bm25 = np.vstack([index.score(qtext[q]) for q in queries])
    scores_dense = query_vectors @ doc_vectors.T
    print("scores: %d x %d in %.1fs" % (scores_bm25.shape + (time.perf_counter() - start,)))

    ranks_bm25 = np.vstack([ranks_of(row) for row in scores_bm25])
    ranks_dense = np.vstack([ranks_of(row) for row in scores_dense])

    # ---- fusion head, fitted on the training queries -------------------
    head = fusion.FusionHead()
    train_queries = [q for q in qrels["train"] if q in qtext]
    rows, labels, train_coverage = [], [], []
    start = time.perf_counter()
    for query in train_queries:
        pos = query_pos[query]
        candidates = head.candidates(ranks_bm25[pos], ranks_dense[pos])
        rows.append(head.features(scores_bm25[pos], scores_dense[pos], ranks_bm25[pos], ranks_dense[pos], candidates))
        gold = qrels["train"][query]
        labels.append(np.array([1 if doc_ids[j] in gold else 0 for j in candidates]))
        train_coverage.append(
            len({doc_ids[j] for j in candidates} & gold) / len(gold)
        )
    rows = np.vstack(rows)
    labels = np.concatenate(labels)
    head.fit(rows, labels)
    print(
        "fusion: %d candidate rows, %d positive (%.2f%%), fitted in %.1fs, "
        "candidate recall@%d on train %.4f"
        % (
            rows.shape[0],
            int(labels.sum()),
            100 * labels.mean(),
            time.perf_counter() - start,
            config.DEPTH,
            float(np.mean(train_coverage)),
        )
    )
    weights = head.weights()
    print("fusion weights: " + ", ".join("%s %.3f" % (k, v) for k, v in weights.items()))

    # ---- evaluate ------------------------------------------------------
    table_rows = []
    per_query_rows = []
    coverage_rows = []
    summary = {}

    for split in ("train", "test"):
        judged = [q for q in qrels[split] if q in qtext]
        relevance = qrels[split]
        arm_scores = {arm: [] for arm in ARMS}
        coverage = []
        latency = {arm: [] for arm in ARMS}

        for query in judged:
            pos = query_pos[query]
            gold = relevance[query]

            top_bm25 = np.argsort(-scores_bm25[pos])[: config.DEPTH]
            top_dense = np.argsort(-scores_dense[pos])[: config.DEPTH]
            top_rrf = fusion.reciprocal_rank_fusion(top_bm25, top_dense)
            candidates = head.candidates(ranks_bm25[pos], ranks_dense[pos])
            feature_matrix = head.features(
                scores_bm25[pos], scores_dense[pos], ranks_bm25[pos], ranks_dense[pos], candidates
            )
            top_fusion = head.rank(feature_matrix, candidates)

            ranked = {
                "bm25": [doc_ids[j] for j in top_bm25],
                "dense": [doc_ids[j] for j in top_dense],
                "rrf": [doc_ids[j] for j in top_rrf],
                "fusion": [doc_ids[j] for j in top_fusion],
            }
            for arm in ARMS:
                arm_scores[arm].append(
                    (
                        metrics.ndcg_at_k(ranked[arm], gold),
                        metrics.recall_at_k(ranked[arm], gold, 100),
                        metrics.mrr_at_k(ranked[arm], gold),
                    )
                )
            coverage.append(len({doc_ids[j] for j in candidates} & gold) / len(gold))
            per_query_rows.append(
                [split, query, len(gold)]
                + [round(arm_scores[arm][-1][0], 6) for arm in ARMS]
            )

            # latency on the same query, without the one-off document encoding
            def full_fusion():
                """Fusion from raw scores, so the timing includes candidate building."""
                lexical = index.score(qtext[query])
                semantic = doc_vectors @ query_vectors[pos]
                lexical_ranks = ranks_of(lexical)
                semantic_ranks = ranks_of(semantic)
                pool = head.candidates(lexical_ranks, semantic_ranks)
                matrix = head.features(lexical, semantic, lexical_ranks, semantic_ranks, pool)
                return head.rank(matrix, pool)

            for arm, fn in (
                ("bm25", lambda: np.argsort(-index.score(qtext[query]))[: config.DEPTH]),
                ("dense", lambda: np.argsort(-(doc_vectors @ query_vectors[pos]))[: config.DEPTH]),
                ("rrf", lambda: fusion.reciprocal_rank_fusion(
                    np.argsort(-index.score(qtext[query]))[: config.DEPTH],
                    np.argsort(-(doc_vectors @ query_vectors[pos]))[: config.DEPTH],
                )),
                ("fusion", full_fusion),
            ):
                _, elapsed = timed(fn)
                latency[arm].append(elapsed)

        base = np.array([row[0] for row in arm_scores["bm25"]])
        for arm in ARMS:
            values = np.array([row[0] for row in arm_scores[arm]])
            mean, lo, hi = metrics.mean_ci(values, config.BOOTSTRAP_DRAWS, config.SEED)
            if arm == "bm25":
                delta = {"mean": 0.0, "lo": 0.0, "hi": 0.0, "ties": 0}
            else:
                delta = metrics.paired_bootstrap(values - base, config.BOOTSTRAP_DRAWS, config.SEED)
            table_rows.append(
                [
                    split,
                    arm,
                    len(values),
                    round(mean, 4),
                    round(lo, 4),
                    round(hi, 4),
                    round(delta["mean"], 4) if arm != "bm25" else "",
                    round(delta["lo"], 4) if arm != "bm25" else "",
                    round(delta["hi"], 4) if arm != "bm25" else "",
                    delta["ties"] if arm != "bm25" else "",
                    round(float(np.mean([row[1] for row in arm_scores[arm]])), 4),
                    round(float(np.percentile(latency[arm], 50)), 2),
                    round(float(np.percentile(latency[arm], 95)), 2),
                ]
            )
        coverage_rows.append(
            [
                split,
                len(coverage),
                round(float(np.mean(coverage)), 4),
                round(float(np.mean([1.0 if c >= 1.0 else 0.0 for c in coverage])), 4),
            ]
        )
        summary[split] = {
            "base": base,
            "detectable": metrics.smallest_detectable_difference(
                np.array([row[0] for row in arm_scores["fusion"]]) - base
            ),
            "detectable_dense": metrics.smallest_detectable_difference(
                np.array([row[0] for row in arm_scores["dense"]]) - base
            ),
        }

    # ---- write ---------------------------------------------------------
    out = config.RESULTS_DIR
    header = [
        "split", "arm", "queries", "ndcg10", "ndcg10_lo", "ndcg10_hi",
        "delta_vs_bm25", "delta_lo", "delta_hi", "tied_queries",
        "recall100", "p50_ms", "p95_ms",
    ]
    with open(out / "main_table.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(table_rows)

    with open(out / "per_query.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "query_id", "n_relevant"] + list(ARMS))
        writer.writerows(per_query_rows)

    with open(out / "candidate_recall.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "queries", "mean_recall_at_100_union", "share_fully_covered"])
        writer.writerows(coverage_rows)

    with open(out / "fusion_weights.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["feature", "weight"])
        for name, weight in weights.items():
            writer.writerow([name, round(weight, 4)])
        writer.writerow(["intercept", round(float(head.model.intercept_[0]), 4)])

    print("\n%-5s %-7s %-8s %-18s %-20s %-7s %-9s %s" % (
        "split", "arm", "nDCG@10", "95% CI", "delta vs bm25 [CI]", "ties", "R@100", "p50/p95 ms"))
    for row in table_rows:
        split, arm, _, mean, lo, hi, dmean, dlo, dhi, ties, r100, p50, p95 = row
        delta = "" if arm == "bm25" else "%+.4f [%+.4f, %+.4f]" % (dmean, dlo, dhi)
        print("%-5s %-7s %-8.4f %-18s %-20s %-7s %-9.4f %.2f / %.2f" % (
            split, arm, mean, "[%.4f, %.4f]" % (lo, hi), delta,
            "" if arm == "bm25" else "%d/%d" % (ties, len(summary[split]["base"])),
            r100, p50, p95))

    for split in ("train", "test"):
        print(
            "%s: smallest detectable |delta| on nDCG@10 = %.4f (dense) / %.4f (fusion) at 95%%"
            % (split, summary[split]["detectable_dense"], summary[split]["detectable"])
        )

    bm25_test = [r for r in table_rows if r[0] == "test" and r[1] == "bm25"][0][3]
    print("self-check: bm25 nDCG@10 on the held-out queries %.4f against the published 0.665" % bm25_test)
    print("elapsed %.1fs" % (time.time() - started))

    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "config": {
            "k1": config.K1, "b": config.B, "rrf_k": config.RRF_K,
            "depth": config.DEPTH, "max_len": config.MAX_LEN,
            "bootstrap_draws": config.BOOTSTRAP_DRAWS, "seed": config.SEED,
            "model": config.MODEL_NAME,
        },
        "data": shape,
        "fusion_weights": weights,
        "smallest_detectable": {
            split: {k: v for k, v in summary[split].items() if k != "base"}
            for split in summary
        },
    }
    with open(out / "environment.json", "w", encoding="utf-8") as fh:
        json.dump(environment, fh, indent=2)
    print("wrote results/")


if __name__ == "__main__":
    main()
