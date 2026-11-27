"""Download the BEIR SciFact archive and unpack it into data/.

    python code/scripts/download_data.py

The archive is the one BEIR distributes; it holds corpus.jsonl, queries.jsonl and
qrels/{train,test}.tsv under a scifact/ prefix. The checksum below was taken from
that distribution and is checked on every download.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import data as dataset

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and dataset.sha256(target) == SHA256:
        print("archive already present: %s" % target)
        return target
    print("downloading %s" % url)
    request = urllib.request.Request(url, headers={"User-Agent": "scifact-retrieval/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(target, "wb") as fh:
        size = 0
        while True:
            block = response.read(1 << 16)
            if not block:
                break
            fh.write(block)
            size += len(block)
    print("  %d bytes" % size)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()

    archive = config.DATA_DIR / "scifact.zip"
    fetch(args.url, archive)

    digest = dataset.sha256(archive)
    if not args.skip_checksum and digest != SHA256:
        raise SystemExit("checksum mismatch\n  expected %s\n  got      %s" % (SHA256, digest))
    print("sha256 %s" % digest)

    dataset.extract_archive(archive, config.DATA_DIR)
    doc_ids, _, qtext, qrels = dataset.load(config.BEIR_ROOT)
    shape = dataset.describe(doc_ids, qtext, qrels)
    print("extracted to %s" % config.BEIR_ROOT)
    print("  %d documents, %d queries" % (shape["documents"], shape["queries"]))
    for split in ("train", "test"):
        print("  %s: %d judged queries" % (split, shape[split]["queries_with_judgements"]))
    print("\nnext: python code/scripts/download_model.py")


if __name__ == "__main__":
    main()
