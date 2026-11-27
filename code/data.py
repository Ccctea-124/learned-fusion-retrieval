"""Read the BEIR SciFact files and check their shape.

The archive is the distribution BEIR ships, so the files inside it are
`scifact/corpus.jsonl`, `scifact/queries.jsonl` and `scifact/qrels/{train,test}.tsv`.
Nothing is downloaded here; see scripts/download_data.py.
"""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import config


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_qrels(path):
    """Positive judgements only. BEIR scores are 0 or 1 here."""
    rel = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                rel.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return rel


def load(data_dir=None):
    """Return (doc_ids, texts, queries, qrels).

    texts keeps the title and the abstract in one string, which is what BM25 and
    the encoder both see. The separator is a space, matching the BEIR text field.
    """
    root = Path(data_dir) if data_dir else config.BEIR_ROOT
    missing = [p for p in (root / "corpus.jsonl", root / "queries.jsonl") if not p.exists()]
    if missing:
        raise SystemExit(
            "dataset not found under %s\nrun: python code/scripts/download_data.py" % root
        )

    corpus = read_jsonl(root / "corpus.jsonl")
    queries = read_jsonl(root / "queries.jsonl")
    doc_ids = [d["_id"] for d in corpus]
    texts = [d["title"] + " " + d["text"] for d in corpus]
    qtext = {q["_id"]: q["text"] for q in queries}
    qrels = {split: read_qrels(root / "qrels" / ("%s.tsv" % split)) for split in ("train", "test")}
    return doc_ids, texts, qtext, qrels


def describe(doc_ids, qtext, qrels):
    """Counts quoted in the report, computed rather than recalled."""
    out = {
        "documents": len(doc_ids),
        "queries": len(qtext),
    }
    for split, rel in qrels.items():
        pairs = sum(len(docs) for docs in rel.values())
        sizes = sorted(len(docs) for docs in rel.values())
        out[split] = {
            "queries_with_judgements": len(rel),
            "relevant_pairs": pairs,
            "median_relevant_per_query": sizes[len(sizes) // 2],
            "share_with_one_relevant": round(
                sum(1 for s in sizes if s == 1) / len(sizes), 4
            ),
            "queries_missing_from_queries_file": sum(1 for q in rel if q not in qtext),
        }
    return out


def extract_archive(archive, target):
    """Unpack scifact/* into the data directory, keeping the directory layout."""
    archive, target = Path(archive), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = member.filename.replace("\\", "/")
            if name.startswith("__MACOSX") or name.endswith("/"):
                continue
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest, "wb") as fh:
                fh.write(src.read())
    return target


def from_zip(archive):
    """Read straight from the archive, for environments where unpacking is not wanted."""
    zf = zipfile.ZipFile(archive)
    rows = lambda name: [
        json.loads(line)
        for line in io.TextIOWrapper(zf.open(name), encoding="utf-8")
    ]
    corpus = rows("scifact/corpus.jsonl")
    doc_ids = [d["_id"] for d in corpus]
    texts = [d["title"] + " " + d["text"] for d in corpus]
    qtext = {q["_id"]: q["text"] for q in rows("scifact/queries.jsonl")}
    qrels = {}
    for split in ("train", "test"):
        rel = {}
        for row in csv.DictReader(
            io.TextIOWrapper(zf.open("scifact/qrels/%s.tsv" % split), encoding="utf-8"),
            delimiter="\t",
        ):
            if int(row["score"]) > 0:
                rel.setdefault(row["query-id"], set()).add(row["corpus-id"])
        qrels[split] = rel
    return doc_ids, texts, qtext, qrels
